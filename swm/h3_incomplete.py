"""H3 with incomplete knowledge (DESIGN §10.7b): §10.7 gave every method the *true* rules, which favours SWM — a
symbolic planner is only as good as its knowledge base, while an LLM may fill a gap from common sense. Here the
knowledge base every method is given lacks two rules the world has: the microwave interlocks that §8.2 learned
from failures ("a running microwave cannot be opened", "it cannot be started with the door open"). Nothing else
is wrong, and nothing is hidden: the tasks are §10.5's own tasks whose plan under the incomplete knowledge base
breaks in the true world.

Methods (same tasks in the same order, same world, same budget 3L + 10; knowledge carries over between tasks
only where a method has a memory):
  swm_none     SWM, knowledge base never changes (replans and retries only)
  swm_repair   SWM with gated self-repair (§8.2): learns the missing preconditions, keeps them for later tasks
  llm_rag      LLM given the incomplete knowledge base as text, decides every step (no memory across tasks)
  llm_legal    same, choosing from the actions the incomplete knowledge base calls legal

    python -m swm.h3_incomplete part=swm            # SWM rows, CPU only
    python -m swm.h3_incomplete part=llm think=0    # LLM rows (OpenAI-compatible server, see swm.llm_baseline)
"""
from __future__ import annotations

import json
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from typing import List

from .longhorizon import OBJECTS, knowledge_base, wilson
from .prior_domain import PriorDomain
from .repair import Agent, World, fd_planner

OUT = "docs/llm"
GAPS = [("open", ("not", "device_on", "?x"), "运行中的设备不能打开（缺失）"),
        ("press_on", ("not", "open", "?dev"), "门开着不能启动（缺失）")]


def truth() -> PriorDomain:
    return knowledge_base()                    # the prior + the two interlocks = how the world behaves


def incomplete() -> PriorDomain:
    kb = PriorDomain()                         # the same prior without them: what every method is told
    have = {(a.name, l.lit) for a in truth().actions for l in a.pre} - {(a.name, l.lit) for a in kb.actions for l in a.pre}
    assert have == {(a, l) for a, l, _ in GAPS}, have
    return kb


def select_tasks(n: int = 30, seed: int = 0) -> List[dict]:
    """§10.5 tasks (same cached set as §10.7) whose plan under the incomplete KB fails in the true world.
    Cached in $TMPDIR (selection needs Fast Downward; the LLM part runs where it may not be installed)."""
    import pickle
    cache = os.path.join(os.environ.get("TMPDIR", "/tmp"), f"swm-incomplete-tasks-{seed}-{n}.pkl")
    if os.path.exists(cache):
        return pickle.load(open(cache, "rb"))
    out = _select(n, seed)
    pickle.dump(out, open(cache, "wb"))
    return out


def _select(n: int, seed: int) -> List[dict]:
    from .llm_baseline import _tasks
    T, K = truth(), incomplete()
    out = []
    for t in _tasks(seed, T):
        if not any(g[0] == "device_on" for g in t["goal"]):
            continue
        plan, _ = fd_planner(K, OBJECTS, t["init"], t["goal"])
        if plan is None:
            continue
        ok, _ = T.validate(t["init"], plan, t["goal"], OBJECTS)
        if not ok:
            out.append({**t, "plan_incomplete": plan})
        if len(out) >= n:
            break
    rng = random.Random(seed)
    rng.shuffle(out)                           # one fixed order for every method
    return out


def run_swm(mode: str, tasks, p: float = 1.0) -> List[dict]:
    T = truth()
    agent = Agent(incomplete(), OBJECTS, mode=mode, planner=fd_planner, truth=T)
    rows = []
    for i, t in enumerate(tasks):
        world = World(T, OBJECTS, eps=1 - p, rng=random.Random(f"{t['id']}-{p}"))
        k0 = len(agent.patches)
        t0 = time.time()
        r = agent.run_episode(world, t["init"], t["goal"], budget=3 * t["L"] + 10)
        rows.append({"method": "swm_none" if mode == "none" else "swm_repair", "p": p, "order": i, "task": t["id"],
                     "L": t["L"], "success": r.success, "steps": r.steps, "failures": r.failures, "outcome": r.outcome,
                     "patches": [x.to_json() for x in agent.patches[k0:]], "kb_distance": r.kb_distance,
                     "seconds": round(time.time() - t0, 1)})
    return rows


def run_llm_rows(method: str, tasks, think: bool, p: float = 1.0, workers: int = 16) -> List[dict]:
    from .llm_baseline import LLM, run_llm, system_prompt
    K, T = incomplete(), truth()
    llm = LLM(think=think)
    system = system_prompt(K, OBJECTS, tasks[0]["init"], method == "llm_legal")

    def job(it):
        i, t = it
        r = run_llm(method, llm, K, OBJECTS, t["init"], t["goal"], p, 0.0, random.Random(f"{t['id']}-{p}"),
                    3 * t["L"] + 10, system, truth=T)
        return {"method": method, "model": llm.model + ("-think" if think else ""), "p": p, "order": i, "task": t["id"],
                "L": t["L"], **r}
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(job, list(enumerate(tasks))))


NOTES_MAX = 12
REFLECT = ("The task above is over. Below is what happened. Update your notes: short lessons about how this world "
           "really works where the knowledge base was wrong or incomplete, and strategies that help. Keep lessons that "
           "are still useful, drop wrong ones, at most {k} lines, one lesson per line starting with '- '. Reply with the "
           "notes only.")


def reflect(llm, system: str, notes: List[str], task: dict, r: dict, think: bool) -> List[str]:
    """Reflexion / ExpeL-style memory (§10.7c): after each task the model rewrites its own notes from the episode."""
    from .llm_baseline import fact
    trace = r["trace"][-40:]
    user = "\n".join([
        "=== Your notes so far ===", "\n".join(notes) or "(none)", "",
        "=== Last task ===", "Goal: " + " ".join(fact(g) for g in task["goal"]),
        f"Result: {'all goal facts hold' if r['success'] else 'FAILED; still false at the end: ' + ' '.join(r['unmet'])}"
        f"; you {'answered done' if r['claimed_done'] else 'ran out of steps'} after {r['steps']} actions.",
        "Your actions (oldest first; 'no visible change' means the action had no effect):", "\n".join(trace), "",
        REFLECT.format(k=NOTES_MAX)])
    out = llm._call(system, user, think, 8192 if think else 1024)
    lines = [ln.strip() for ln in out["content"].splitlines() if ln.strip().startswith(("-", "*", "•"))]
    if not lines:                                    # empty or cut-off reply: keep the old notes
        return notes
    return ["- " + ln.lstrip("-*• ").strip()[:240] for ln in lines[:NOTES_MAX]]


def run_llm_memory(method: str, tasks, think: bool, p: float = 1.0, llm=None) -> List[dict]:
    """The LLM baselines with cross-task memory: tasks in order, the notes carried in the system prompt."""
    from .llm_baseline import LLM, run_llm, system_prompt
    K, T = incomplete(), truth()
    llm = llm or LLM(think=think)
    base = system_prompt(K, OBJECTS, tasks[0]["init"], method == "llm_legal")
    notes: List[str] = []
    rows = []
    for i, t in enumerate(tasks):
        system = base + ("\n\n=== Your notes from earlier tasks (your own lessons; the knowledge base above may be "
                         "incomplete) ===\n" + "\n".join(notes) if notes else "")
        r = run_llm(method, llm, K, OBJECTS, t["init"], t["goal"], p, 0.0, random.Random(f"{t['id']}-{p}"),
                    3 * t["L"] + 10, system, truth=T)
        notes_before = list(notes)
        notes = reflect(llm, base, notes, t, r, think)
        rows.append({"method": method + "_mem", "model": llm.model + ("-think" if think else ""), "p": p, "order": i,
                     "task": t["id"], "L": t["L"], **r, "notes_before": notes_before, "notes_after": notes})
        print(f"{method}_mem{' think' if think else ''} task {i + 1}/{len(tasks)} {'ok' if r['success'] else 'FAIL'} "
              f"steps={r['steps']} notes={len(notes)}", flush=True)
    return rows


def main(part: str = "swm", n: int = 30, think: int = 0, workers: int = 16) -> None:
    tasks = select_tasks(n)
    print(f"{len(tasks)} tasks whose incomplete-KB plan breaks in the true world", flush=True)
    os.makedirs(OUT, exist_ok=True)
    if part == "swm":
        rows = []
        for mode in ("none", "gated"):
            rows += run_swm(mode, tasks)
            print(f"{mode}: {sum(r['success'] for r in rows if r['method'] == ('swm_none' if mode == 'none' else 'swm_repair'))}"
                  f"/{len(tasks)}", flush=True)
        path = os.path.join(OUT, "incomplete-swm.json")
    elif part == "memory":                          # both methods in parallel; each runs its tasks in order
        from .llm_baseline import LLM
        model = LLM(think=bool(think)).model + ("-think" if think else "")
        with ThreadPoolExecutor(2) as ex:
            parts = list(ex.map(lambda m: run_llm_memory(m, tasks, bool(think)), ("llm_rag", "llm_legal")))
        rows = parts[0] + parts[1]
        path = os.path.join(OUT, f"incomplete-{model}-memory.json")
    else:
        from .llm_baseline import LLM
        model = LLM(think=bool(think)).model + ("-think" if think else "")
        rows = []
        for m in ("llm_rag", "llm_legal"):
            rows += run_llm_rows(m, tasks, bool(think), workers=workers)
            print(f"{m}: {sum(r['success'] for r in rows if r['method'] == m)}/{len(tasks)}", flush=True)
        path = os.path.join(OUT, f"incomplete-{model}.json")
    with open(path, "w") as f:
        json.dump({"tasks": [{"order": i, "id": t["id"], "L": t["L"], "goal": [list(g) for g in t["goal"]]}
                             for i, t in enumerate(tasks)], "gaps": [[a, list(l), d] for a, l, d in GAPS], "rows": rows},
                  f, ensure_ascii=False, indent=1)
    print(report(), flush=True)


def summary(outdir: str = OUT) -> List[dict]:
    """One row per method for the H3 page: success overall / per half, steps, patches, and for the LLM rows how
    often the missing interlock was hit and whether the model then found the fix itself (stop, then open)."""
    import glob
    import re
    out = []
    names = {"swm_none": "SWM 不修复", "swm_repair": "SWM 门控修复", "llm_rag": "RAG（知识库作上下文）",
             "llm_legal": "大模型 + 合法性检查", "llm_rag_mem": "RAG + 跨任务记忆", "llm_legal_mem": "合法性检查 + 跨任务记忆"}
    for p in sorted(glob.glob(os.path.join(outdir, "incomplete-*.json"))):
        d = json.load(open(p))
        n = len(d["tasks"])
        for m in sorted({r["method"] for r in d["rows"]}, key=lambda m: list(names).index(m)):
            xs = [r for r in d["rows"] if r["method"] == m]
            k = sum(r["success"] for r in xs)
            lo, hi = wilson(k, len(xs))
            row = {"method": m, "label": names[m] + (f"（{xs[0]['model'].replace('-think', ' · 思考')}）" if "model" in xs[0] else ""),
                   "n": len(xs),
                   "success": k, "ci": [lo, hi], "first": sum(r["success"] for r in xs if r["order"] < n // 2),
                   "second": sum(r["success"] for r in xs if r["order"] >= n // 2), "half": n // 2,
                   "steps": sum(r["steps"] for r in xs) / len(xs)}
            pt = [q for r in xs for q in r.get("patches", [])]
            row["patches"], row["patches_ok"] = len(pt), sum(1 for q in pt if q.get("correct"))
            if m.startswith("llm"):
                pat = re.compile(r"open\(\w+, microwave\).*device_on")
                hit = [r for r in xs if any(pat.search(w) for w in r["illegal_why"])]
                rec = 0
                for r in hit:
                    k0 = int(next(w for w in r["illegal_why"] if pat.search(w)).split(".")[0])
                    later = r["trace"][k0:]
                    rec += any("press_off(" in t and "state changed" in t for t in later) and \
                        any(re.search(r"\. open\(\w+, microwave\) -> state changed", t) for t in later)
                row["gap_hit"], row["gap_fixed"] = len(hit), rec
                row["gap_attempts"] = sum(1 for r in xs for w in r["illegal_why"] if pat.search(w))
            out.append(row)
    order = ["swm_repair", "swm_none", "llm_legal_mem", "llm_rag_mem", "llm_legal", "llm_rag"]
    return sorted(out, key=lambda r: (order.index(r["method"]), r["label"]))


def report(outdir: str = OUT) -> str:
    import glob
    rows = []
    for p in sorted(glob.glob(os.path.join(outdir, "incomplete-*.json"))):
        d = json.load(open(p))
        for r in d["rows"]:
            r["label"] = r["method"] + (f"（{r['model']}）" if "model" in r else "")
        rows += d["rows"]
    if not rows:
        return ""
    names = {"swm_none": "SWM 不修复", "swm_repair": "SWM 门控修复", "llm_rag": "RAG", "llm_legal": "大模型 + 合法性检查",
             "llm_rag_mem": "RAG + 跨任务记忆", "llm_legal_mem": "合法性检查 + 跨任务记忆"}
    labels = []
    for r in rows:
        if r["label"] not in labels:
            labels.append(r["label"])
    n = max(r["order"] for r in rows) + 1
    half = n // 2
    lines = ["# H3（知识不完整）：缺两条微波炉互锁时的表现", "",
             f"{n} 个任务（§10.5 任务集中，按不完整知识库规划会在真实世界失败的那些），所有方法同一顺序；p = 1，q = 0；预算 3L + 10。", "",
             "| 方法 | 总成功 | 前一半任务 | 后一半任务 | 平均步数 | 接受的补丁（正确 / 全部） |", "|---|---|---|---|---|---|"]
    for lab in labels:
        xs = sorted([r for r in rows if r["label"] == lab], key=lambda r: r["order"])
        k = sum(r["success"] for r in xs)
        lo, hi = wilson(k, len(xs))
        first = sum(r["success"] for r in xs if r["order"] < half)
        second = sum(r["success"] for r in xs if r["order"] >= half)
        pt = [p for r in xs for p in r.get("patches", [])]
        name = names.get(xs[0]["method"], xs[0]["method"]) + (f"（{xs[0]['model']}）" if "model" in xs[0] else "")
        lines.append(f"| {name} | {k}/{len(xs)}（{100 * k / len(xs):.0f}% [{100 * lo:.0f}, {100 * hi:.0f}]） | {first}/{half} | "
                     f"{second}/{n - half} | {sum(r['steps'] for r in xs) / len(xs):.1f} | "
                     f"{sum(1 for p in pt if p.get('correct'))}/{len(pt)} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":  # pragma: no cover
    kw = {}
    for a in sys.argv[1:]:
        k, v = a.split("=")
        kw[k] = v if k == "part" else int(v)
    main(**kw)
