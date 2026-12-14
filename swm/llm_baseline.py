"""LLM baselines for H3 (DESIGN §10.7): the same long tasks as §10.5, the same world (true rules, unreliable
executor, people changing things), the same knowledge and the same observations — only *who decides the next
action* changes.

  llm_rag     the knowledge base is given as text (its PDDL domain) and the LLM writes the next action
              itself. An action the rules do not allow does nothing (and still costs a step).
  llm_legal   the same, but the LLM picks from the actions the rules say are applicable now
              ("LLM + legality check").

Both are closed loop like SWM: every step the LLM sees the observed state (all facts, derived ones included),
the goal, and its own previous actions with whether each visibly changed the state. It ends the episode by
answering "done"; a "done" while the goal does not hold is counted as a false claim. Nothing is hidden from
the LLM that SWM gets, so the comparison isolates symbolic planning vs LLM reasoning over the same state graph.

Server: any OpenAI-compatible endpoint (vLLM). Defaults: SWM_LLM_URL=http://127.0.0.1:8300/v1,
SWM_LLM_MODEL=qwen35-4b.  Run:  python -m swm.llm_baseline per_bin=10 think=0 workers=16
"""
from __future__ import annotations

import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional, Sequence, Tuple

from .longhorizon import BINS, OBJECTS, Planner, disturb, execute, knowledge_base, make_tasks, wilson
from .pddl import write_domain
from .prior_domain import PriorDomain
from .repair import satisfied
from .state import SymbolicState

METHODS = ("llm_rag", "llm_legal")
Step = Tuple[str, Tuple[str, ...]]


# ------------------------------------------------------------------------------ client

class LLM:
    """Minimal OpenAI-compatible chat client (stdlib only), temperature 0."""

    def __init__(self, url: Optional[str] = None, model: Optional[str] = None, think: bool = False,
                 max_tokens: Optional[int] = None, timeout: float = 600.0, api_key: Optional[str] = None):
        self.url = (url or os.environ.get("SWM_LLM_URL", "http://127.0.0.1:8300/v1")).rstrip("/")
        self.model = model or os.environ.get("SWM_LLM_MODEL", "qwen35-4b")
        self.api_key = api_key or os.environ.get("SWM_LLM_API_KEY")
        self.think = think
        self.max_tokens = max_tokens or (8192 if think else 512)
        self.timeout = timeout

    def chat(self, system: str, user: str) -> dict:
        """One decision. Thinking mode has a budget (max_tokens): if the reasoning is cut off before any answer,
        a second, non-thinking call gets the reasoning so far and must answer now ("budget forcing"). Without
        it, 97% of Qwen3.5-4B's thinking calls ended in the middle of the reasoning at 8192 tokens and the
        run measured verbosity, not reasoning (2026-12-04)."""
        r = self._call(system, user, self.think, self.max_tokens)
        r["forced"] = False
        if self.think and not r["content"].strip() and r["finish"] == "length":
            follow = (user + "\n\n=== Your reasoning so far (cut off: thinking budget used up) ===\n"
                      + r["reasoning"][-6000:] + "\n\nStop thinking now and give only the final JSON answer.")
            f = self._call(system, follow, False, 256)
            r.update(content=f["content"], finish=f["finish"], forced=True,
                     prompt_tokens=r["prompt_tokens"] + f["prompt_tokens"],
                     completion_tokens=r["completion_tokens"] + f["completion_tokens"],
                     seconds=r["seconds"] + f["seconds"])
        return r

    def _call(self, system: str, user: str, think: bool, max_tokens: int) -> dict:
        body = {"model": self.model, "temperature": 0.0, "max_tokens": max_tokens,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "enable_thinking": think,
                "chat_template_kwargs": {"enable_thinking": think}}
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        data = json.dumps(body).encode()
        for attempt in range(4):                        # retry on server busy / tunnel hiccup
            t0 = time.time()
            try:
                req = urllib.request.Request(self.url + "/chat/completions", data=data, headers=headers)
                r = json.load(urllib.request.urlopen(req, timeout=self.timeout))
                c, u = r["choices"][0], r.get("usage", {})
                m = c["message"]
                reasoning = m.get("reasoning_content") or m.get("reasoning") or ""
                return {"content": m.get("content") or "", "finish": c.get("finish_reason"), "reasoning": reasoning,
                        "reasoning_chars": len(reasoning),
                        "prompt_tokens": u.get("prompt_tokens", 0), "completion_tokens": u.get("completion_tokens", 0),
                        "seconds": time.time() - t0}
            except (urllib.error.URLError, TimeoutError, ConnectionError):
                if attempt == 3:
                    raise
                time.sleep(5 * (attempt + 1))
        raise RuntimeError("unreachable")


# ------------------------------------------------------------------------------ prompts

def fact(a: Sequence[str]) -> str:
    return f"{a[0]}({', '.join(a[1:])})"


def static_predicates(kb: PriorDomain) -> set:
    """Predicates no action changes (and that are not derived): shown once, not every step."""
    changed = {lit[1] if lit[0] == "not" else lit[0] for r in kb.rules() for lit in r.add + r.delete}
    derived = set(kb.pddl().derived_names())
    names = set()
    for r in kb.rules():
        for lit in r.pre:
            names.add(lit[1] if lit[0] == "not" else lit[0])
    return {n for n in names if n not in changed and n not in derived}


def system_prompt(kb: PriorDomain, objects: Dict[str, str], init: SymbolicState, legal: bool) -> str:
    """Identical for every step and every task of a run (same scene statics), so the server can cache it."""
    statics = static_predicates(kb)
    fixed = sorted(fact(a) for a in init.relations if a[0] in statics)
    task = ("Each turn you get the current state, the goal, your previous actions, and a numbered list of the "
            "actions the rules allow right now. Pick one of them by number."
            if legal else
            "Each turn you get the current state, the goal and your previous actions. Write the next action: an "
            "action name from the domain with its arguments, in parameter order. If its preconditions do not hold "
            "it does nothing (and still costs a step).")
    fmt = ('{"choice": <number>}  or  {"choice": "done"}' if legal else
           '{"action": "<name>", "args": ["<arg1>", "..."]}  or  {"action": "done"}')
    return "\n".join([
        "You control a two-armed household robot. The world follows the PDDL domain below (types, predicates, "
        "derived predicates, actions with preconditions and effects). Actions can fail at random (then nothing "
        "changes), and people may change the scene between your actions, so always act on the CURRENT state.",
        task,
        'When every goal fact holds in the current state, answer "done". Answer "done" only then.',
        "Reply with a single JSON object and nothing else:",
        fmt, "",
        "=== PDDL domain ===", write_domain(kb.pddl()), "",
        "=== Objects (name - type) ===", ", ".join(f"{o} - {t}" for o, t in objects.items()), "",
        "=== Fixed facts (never change) ===", " ".join(fixed),
    ])


def user_prompt(statics: set, s: SymbolicState, goal, history: List[str], legal: Optional[List[Step]]) -> str:
    now = sorted(fact(a) for a in s.relations if a[0] not in statics)
    parts = ["=== Goal (all must hold) ===", " ".join(fact(g) for g in goal), "",
             "=== Current state (facts not listed are false; fixed facts as above) ===", " ".join(now), "",
             "=== Your previous actions (oldest first) ===", "\n".join(history[-30:]) or "(none yet)"]
    if legal is not None:
        parts += ["", "=== Actions allowed now ===", "\n".join(f"{i}. {a}({', '.join(args)})"
                                                            for i, (a, args) in enumerate(legal, 1))]
    return "\n".join(parts)


_JSON = re.compile(r"\{[^{}]*\}", re.S)
_CALL = re.compile(r"([A-Za-z_]\w*)\s*\(([^()]*)\)")
_DONE = re.compile(r"[\"']?(choice|action)[\"']?\s*:\s*[\"']?done\b", re.I)


def _calls(text: str) -> List[Step]:
    return [(m.group(1), tuple(x.strip().strip("'\"") for x in m.group(2).split(",") if x.strip()))
            for m in _CALL.finditer(text)]


def parse(content: str, legal: Optional[List[Step]], action_names: Optional[set] = None):
    """-> "done" | (action, args) | None.

    Lenient on *format*, strict on *content*: a format slip must not count as a reasoning error, so besides the
    requested JSON we accept, in this order, a well-formed JSON object anywhere in the reply, then (if no JSON
    parses) an action written as text, e.g. {"choice": "pick_on(left, bowl, table)}"  (seen from the 4B: the
    action instead of its number, with broken quoting). Only the last candidate counts; with a legal list the
    text must name one of the listed actions exactly. Nothing recognisable -> None ("unreadable")."""
    content = content or ""
    for blob in reversed(_JSON.findall(content)):
        try:
            d = json.loads(blob)
        except json.JSONDecodeError:
            continue
        if not isinstance(d, dict):
            continue
        if legal is not None and "choice" in d:
            c = d["choice"]
            if isinstance(c, str) and c.strip().lower() == "done":
                return "done"
            if isinstance(c, (int, float)) or (isinstance(c, str) and c.strip().isdigit()):
                i = int(c)
                return legal[i - 1] if 1 <= i <= len(legal) else None
            if isinstance(c, str):                                 # the action text instead of its number
                calls = [x for x in _calls(c) if x in legal]
                return calls[-1] if calls else None
            return None
        if legal is None and "action" in d:
            a, args = d["action"], d.get("args", [])
            if isinstance(a, str) and a.strip().lower() == "done":
                return "done"
            if isinstance(a, str) and "(" in a and not args:     # {"action": "open(left, drawer)"}
                calls = _calls(a)
                return calls[-1] if calls else None
            if isinstance(a, str) and isinstance(args, list) and all(isinstance(x, str) for x in args):
                return a.strip(), tuple(x.strip() for x in args)
            return None
    if _DONE.search(content):                                     # broken JSON that still says done
        return "done"
    calls = _calls(content)                                       # broken JSON / plain text
    if legal is not None:
        calls = [x for x in calls if x in legal]
    elif action_names is not None:
        calls = [x for x in calls if x[0] in action_names]
    return calls[-1] if calls else None


# ------------------------------------------------------------------------------ episode

def allowed(kb: PriorDomain, objects, s: SymbolicState, a: str, args) -> bool:
    """Whether the true rules (= KB in this world) allow the action now; unknown names / wrong arity -> no."""
    if a not in {x.name for x in kb.actions}:
        return False
    try:
        return kb.step(s, a, args, objects) is not None
    except (KeyError, ValueError, IndexError):
        return False


def not_allowed_reason(kb: PriorDomain, objects, s: SymbolicState, a: str, args) -> str:
    """Why an action is not allowed: unknown name, wrong arity, or the unmet preconditions."""
    names = {x.name: x for x in kb.actions}
    if a not in names:
        return "unknown action"
    r = names[a].rule()
    if len(args) != len(r.params):
        return f"expects {len(r.params)} args"
    try:
        unmet = r.violated_pre(kb.derive(s, objects), args)
    except (KeyError, ValueError, IndexError) as e:
        return f"bad args ({e})"
    return "unmet: " + ", ".join(fact(x) if x[0] != "not" else "not " + fact(x[1:]) for x in unmet) if unmet else "type mismatch"


def run_llm(method: str, llm: LLM, kb: PriorDomain, objects, init: SymbolicState, goal, p: float, q: float,
            rng: random.Random, budget: int, system: str, truth: Optional[PriorDomain] = None) -> dict:
    """`kb` is what the LLM is told (prompt, legal-action list); `truth` is how the world behaves (defaults to
    `kb`: complete knowledge, §10.7). With an incomplete `kb` (§10.7b) the two differ."""
    world = truth or kb
    s = world.derive(init, objects)
    statics = static_predicates(kb)
    names = {x.name for x in kb.actions}
    steps = fails = events = illegal = invalid = 0
    claimed = false_done = ever = False
    history: List[str] = []
    why: List[str] = []                                   # for analysis only (never shown to the LLM)
    calls = ptok = ctok = forced = 0
    secs = 0.0
    while steps < budget:
        ever = ever or satisfied(s, goal)
        legal = kb.applicable(kb.derive(s, objects), objects) if method == "llm_legal" else None
        r = llm.chat(system, user_prompt(statics, s, goal, history, legal))
        calls += 1
        ptok += r["prompt_tokens"]
        ctok += r["completion_tokens"]
        secs += r["seconds"]
        forced += bool(r.get("forced"))
        choice = parse(r["content"], legal, names)
        if choice == "done":
            claimed = True
            false_done = not satisfied(s, goal)
            break
        steps += 1
        if choice is None:
            invalid += 1
            history.append(f"{steps}. (unreadable reply) -> nothing happened")
            why.append(f"{steps}. unreadable: {r['content'][-300:]!r} (finish={r['finish']})")
            s2, ok = s, False
        else:
            a, args = choice
            allowed_now = allowed(world, objects, s, a, args)                # the world decides
            if allowed_now:
                s2, ok = execute(world, objects, s, a, args, p, rng)
            else:
                illegal += 1
                s2, ok = s, False
            changed = s2.relations != s.relations
            history.append(f"{steps}. {a}({', '.join(args)}) -> {'state changed' if changed else 'no visible change'}")
            if not allowed_now:
                why.append(f"{steps}. {a}({', '.join(args)}): {not_allowed_reason(world, objects, s, a, args)}")
        fails += not ok
        if rng.random() < q:                                  # same world process as §10.5 run()
            s3, ev = disturb(world, objects, s2, rng)
            if ev:
                events += 1
                s2 = s3
        s = s2
    return {"success": satisfied(s, goal), "unmet": [fact(g) for g in goal if not satisfied(s, [g])],
            "steps": steps, "fails": fails, "replans": 0, "events": events,
            "illegal": illegal, "invalid": invalid, "claimed_done": claimed, "false_done": false_done,
            "ever_satisfied": ever or satisfied(s, goal), "llm_calls": calls, "prompt_tokens": ptok,
            "completion_tokens": ctok, "llm_seconds": round(secs, 1), "forced_answers": forced, "trace": history,
            "illegal_why": why}


# ------------------------------------------------------------------------------ experiment

def _tasks(seed: int, kb: PriorDomain) -> List[dict]:
    """§10.5's task set (per_bin = 40, same seed), cached: generating it takes ~75 s."""
    import pickle
    path = os.path.join(os.environ.get("TMPDIR", "/tmp"), f"swm-longhorizon-tasks-{seed}.pkl")
    if os.path.exists(path):
        return pickle.load(open(path, "rb"))
    tasks = make_tasks(40, seed, kb, Planner(kb, OBJECTS))
    pickle.dump(tasks, open(path, "wb"))
    return tasks


def experiment(per_bin: int = 10, think: int = 0, workers: int = 16, conditions=((1.0, 0.0), (0.9, 0.1)),
               seed: int = 0, outdir: str = "docs/llm", tag: Optional[str] = None, max_tokens: int = 0) -> dict:
    """The first `per_bin` tasks of each length bin of §10.5's task set (same seed, same ids), so the LLM rows
    line up with the SWM / step-retry / open-loop rows already in docs/longhorizon/curve-v0.json.

    Every finished episode is appended to <outdir>/llm-<tag>.jsonl at once and skipped on a rerun, so a long
    run (thinking mode) survives interruptions; the .json / .md summary is written at the end."""
    import threading
    kb = knowledge_base()
    llm = LLM(think=bool(think), max_tokens=max_tokens or None)
    t0 = time.time()
    tasks = _tasks(seed, kb)
    chosen = [t for b in BINS for t in [x for x in tasks if x["bin"] == b][:per_bin]]
    tag = tag or f"{llm.model}{'-think' if llm.think else ''}"
    os.makedirs(outdir, exist_ok=True)
    log = os.path.join(outdir, f"llm-{tag}.jsonl")
    rows = [json.loads(x) for x in open(log)] if os.path.exists(log) else []
    done = {(r["method"], r["task"], r["p"], r["q"]) for r in rows}
    system = {m: system_prompt(kb, OBJECTS, chosen[0]["init"], m == "llm_legal") for m in METHODS}
    # task-major order, so a partial run already has both methods on the same tasks
    jobs = [(m, t, p, q) for (p, q) in conditions for t in chosen for m in METHODS if (m, t["id"], p, q) not in done]
    print(f"{len(chosen)} tasks, {len(jobs)} episodes to run ({len(done)} already done); model={llm.model} "
          f"think={llm.think} max_tokens={llm.max_tokens}", flush=True)
    lock = threading.Lock()

    def job(j):
        m, t, p, q = j
        rng = random.Random(f"{seed}-{t['id']}-{p}-{q}")                   # = §10.5's stream for (task, p, q)
        r = run_llm(m, llm, kb, OBJECTS, t["init"], t["goal"], p, q, rng, 3 * t["L"] + 10, system[m])
        row = {"method": m, "p": p, "q": q, "task": t["id"], "L": t["L"], "bin": list(t["bin"]), **r}
        with lock:
            with open(log, "a") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            rows.append(row)
            n = len(rows) - len(done)
            if n % 10 == 0 or n == len(jobs):
                print(f"{n}/{len(jobs)} episodes, {time.time() - t0:.0f}s", flush=True)
        return row

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(job, jobs))
    want = {(m, t["id"], p, q) for (p, q) in conditions for t in chosen for m in METHODS}
    out = {"config": {"model": llm.model, "think": llm.think, "max_tokens": llm.max_tokens, "per_bin": per_bin,
                      "seed": seed, "conditions": [list(c) for c in conditions], "bins": BINS,
                      "budget": "3L + 10 steps", "task_ids": [t["id"] for t in chosen]},
           "rows": [r for r in rows if (r["method"], r["task"], r["p"], r["q"]) in want],
           "seconds": round(time.time() - t0)}
    with open(os.path.join(outdir, f"llm-{tag}.json"), "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    with open(os.path.join(outdir, f"llm-{tag}.md"), "w") as f:
        f.write(report(out))
    return out


def report(out: dict, curve: str = "docs/longhorizon/curve-v0.json") -> str:
    """Success per length bin for the LLM methods next to §10.5's methods on the same tasks and conditions."""
    cfg, rows = out["config"], list(out["rows"])
    ids = set(cfg["task_ids"])
    conds = {tuple(c) for c in cfg["conditions"]}
    if os.path.exists(curve):
        rows += [r for r in json.load(open(curve))["rows"] if r["task"] in ids and (r["p"], r["q"]) in conds]
    names = {"swm": "SWM 闭环", "llm_legal": "大模型 + 合法性检查", "llm_rag": "RAG（知识库作上下文）",
             "step_retry": "单步重试", "open_loop": "开环"}
    order = [m for m in names if any(r["method"] == m for r in rows)]
    lines = [f"# 大模型基线（H3）：{cfg['model']}{'（思考模式）' if cfg['think'] else '（非思考）'}", "",
             f"§10.5 的同一批任务（每个步数区间前 {cfg['per_bin']} 个），同一世界、同一随机流；"
             f"步数预算 {cfg['budget']}；用时 {out['seconds']} 秒。成功率后为 95% Wilson 区间。", ""]
    for p, q in cfg["conditions"]:
        lines += [f"## p = {p}，q = {q}", "", "| 步数区间 | " + " | ".join(names[m] for m in order) + " |",
                  "|---|" + "---|" * len(order)]
        for b in cfg["bins"]:
            cells = []
            for m in order:
                xs = [r for r in rows if r["method"] == m and r["p"] == p and r["q"] == q and r["bin"] == list(b)]
                k = sum(r["success"] for r in xs)
                lo, hi = wilson(k, len(xs)) if xs else (0, 0)
                cells.append(f"{100 * k / len(xs):.0f}% [{100 * lo:.0f}, {100 * hi:.0f}]" if xs else "—")
            lines.append(f"| {b[0]}–{b[1]} | " + " | ".join(cells) + " |")
        lines.append("")
        lines += ["| 大模型方法 | 回合 | 非法动作 / 步 | 无法解析 / 步 | 谎报完成 | 平均调用 | 平均每次调用秒数 |", "|---|---|---|---|---|---|---|"]
        for m in METHODS:
            xs = [r for r in out["rows"] if r["method"] == m and r["p"] == p and r["q"] == q]
            if not xs:
                continue
            st = sum(r["steps"] for r in xs) or 1
            calls = sum(r["llm_calls"] for r in xs) or 1
            lines.append(f"| {names[m]} | {len(xs)} | {sum(r['illegal'] for r in xs) / st:.2f} | "
                         f"{sum(r['invalid'] for r in xs) / st:.2f} | {sum(r['false_done'] for r in xs)} | "
                         f"{calls / len(xs):.1f} | {sum(r['llm_seconds'] for r in xs) / calls:.2f} |")
        lines.append("")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":  # pragma: no cover
    kw = {}
    for a in sys.argv[1:]:
        k, v = a.split("=")
        kw[k] = v if k in ("tag", "outdir") else int(v)
    o = experiment(**kw)
    print(report(o))
