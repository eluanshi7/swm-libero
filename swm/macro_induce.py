"""Automatic macro induction from L4 paths (DESIGN §18.2; plan: outputs/experiments/macro-induction/plan.md).

Normalises executed (action, args) n-grams into typed role variables (hands ?h0/?h1, objects ?o0/?o1),
compiles via STRIPS composition + vertical contract, filters by stepwise replay equality on a held-out
validation split, and ranks by support x (length - 1). Train / validation / test seeds are disjoint.

    .venv/Scripts/python -m swm.macro_induce
"""
from __future__ import annotations

import json
import os
import random
import time
from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

from .hier_loop import install_stow
from .macros import Macro, MacroError, compile_macro, install_macro, replay_equal
from .prior_domain import PriorDomain
from .repair import SCENARIOS, Agent, astar_plan, satisfied
from .state import SymbolicState

Step = Tuple[str, Tuple[str, ...]]
DECIDABLE = {"in", "on", "open", "closed", "in_hand", "hand_free", "device_on"}


def normalize(seq: Sequence[Step], objs: Dict[str, str]) -> Tuple[List[Tuple[str, str]], List[Step]]:
    """Concrete args -> typed role variables (per-role type = the concrete object's type in `objs`)."""
    h_map, o_map = {}, {}
    params: List[Tuple[str, str]] = []
    out: List[Step] = []
    for act, args in seq:
        env = {}
        for a in args:
            if objs[a] == "hand":
                if a not in h_map:
                    h_map[a] = f"?h{len(h_map)}"
                    params.append((h_map[a], "hand"))
                env[a] = h_map[a]
            else:
                if a not in o_map:
                    o_map[a] = f"?o{len(o_map)}"
                    params.append((o_map[a], objs[a]))
                env[a] = o_map[a]
        out.append((act, tuple(env[a] for a in args)))
    return params, out


def extract_candidates(traces: Sequence[Tuple[str, Sequence[Step]]], objs: Dict[str, str],
                       min_support: int = 8, max_len: int = 4) -> Dict[tuple, dict]:
    """Count episode support and distinct goal signatures for each normalised n-gram."""
    found: Dict[tuple, dict] = {}
    for ep, (goal_sig, seq) in enumerate(traces):
        for n in range(2, max_len + 1):
            for i in range(len(seq) - n + 1):
                params, body = normalize(seq[i:i + n], objs)
                if sum(1 for _, t in params if t == "hand") > 2:
                    continue
                key = (tuple(params), tuple(body))
                rec = found.setdefault(key, {"support": 0, "goals": set()})
                rec["support"] += 1
                rec["goals"].add(goal_sig)
    return {k: v for k, v in found.items() if v["support"] >= min_support and len(v["goals"]) >= 2}


def compile_candidates(cands: Dict[tuple, dict], dom: PriorDomain,
                       val_states: Sequence[SymbolicState], objs: Dict[str, str],
                       top_k: int = 12, max_replays: int = 20,
                       decidable: Optional[set] = None,
                       derived: Sequence[str] = ("hand_free", "capped", "accessible")) -> Tuple[List[Macro], dict]:
    """STRIPS composition + vertical contract + stepwise equivalence on up to `max_replays` applicable
    validation states per candidate. Returns (top_k macros, audit dict)."""
    compiled, rejected = [], 0
    dec = DECIDABLE if decidable is None else decidable
    for idx, ((params, body), rec) in enumerate(sorted(cands.items(), key=lambda kv: -kv[1]["support"])):
        body_spec = [(a, dict(zip([p for p, _ in dom.action(a).params], vs))) for a, vs in body]
        try:
            m = compile_macro(f"m{idx}_{len(body)}", params, body_spec, dom, decidable=dec, derived=derived)
        except (MacroError, StopIteration):
            rejected += 1
            continue
        install_macro(dom, m)                            # replay_equal dispatches via dom.step
        m.support = rec["support"]                       # type: ignore[attr-defined]
        checked, valid = 0, True
        for st in val_states:
            if checked >= max_replays:
                break
            env = {p: None for p, _ in params}
            if _can_bind(dom, m, st, objs, env):
                args = tuple(env[p] for p, _ in params)
                if not replay_equal(dom, objs, m, args, st):
                    valid = False
                    break
                checked += 1
        if valid and checked >= 1:
            m.checked = checked                          # type: ignore[attr-defined]
            compiled.append(m)
        else:
            rejected += 1
    compiled.sort(key=lambda m: -getattr(m, "support") * (len(m.steps) - 1))
    audit = {"rejected": rejected, "accepted": len(compiled),
             "top_support": [getattr(m, "support") for m in compiled[:top_k]]}
    return compiled[:top_k], audit


def _can_bind(dom: PriorDomain, m: Macro, st: SymbolicState, objs: Dict[str, str], env: dict) -> bool:
    """Find one binding of the macro's object/hand params for which the whole body runs in `st`."""
    names = [p for p, _ in m.params]
    pools = [[o for o, t in objs.items() if dom.is_a(t, ptype)] for ptype in [dict(m.params)[p] for p in names]]

    def rec(k: int, cur: SymbolicState) -> bool:
        if k == len(names):
            for j, (a, sp) in enumerate(m.steps):
                nxt = dom.step(cur, a, tuple(env[p] for p in sp), objs)
                if nxt is None:
                    return False
                cur = nxt
            return True
        for o in pools[k]:
            env[names[k]] = o
            if rec(k + 1, cur):
                return True
        env[names[k]] = None
        return False

    return rec(0, st)


def collect_traces(seeds: Sequence[int], episodes: int = 25) -> List[Tuple[str, List[Step]]]:
    traces = []
    objs, sample = SCENARIOS["F1_interlock"][1]()
    for seed in seeds:
        kb, tr = PriorDomain("generic"), PriorDomain("generic")
        SCENARIOS["F1_interlock"][2](tr)
        tr.invalidate()
        agent = Agent(kb, objs, mode="gated", eps_bound=0.2, truth=tr, planner=astar_plan)
        rng = random.Random(seed)
        for ep in range(episodes):
            init, goal = None, None
            for _ in range(200):
                ci, cg = sample(rng)
                if not satisfied(tr.derive(ci, objs), cg) and astar_plan(tr, objs, ci, cg)[0] is not None:
                    init, goal = ci, cg
                    break
            r = agent.run_episode(tr_world := _SilentWorld(tr, objs, eps=0.1, seed=seed * 100 + ep), init, goal)
            if r.success:
                seq = [(t.action, tuple(t.args)) for t in agent.experience[agent._ep_start:] if t.success]
                traces.append((str(sorted(goal)), seq))
    return traces


class _SilentWorld:
    def __init__(self, dom, objs, eps, seed):
        from .repair import World
        self._w = World(dom, objs, eps, random.Random(seed))

    def execute(self, s, a, args):
        return self._w.execute(s, a, args)


def eval_domain(dom: PriorDomain, objs: Dict[str, str], tasks: Sequence[Tuple],
                nominal_lens: Optional[List[int]] = None) -> dict:
    nodes, steps = [], []
    for init, goal in tasks:
        plan, seen = astar_plan(dom, objs, dom.derive(init, objs), goal)
        nodes.append(len(seen))
        steps.append(len(plan) if plan else 999)
    if nominal_lens is None:
        nominal_lens = [_nominal_len(dom, objs, t[0], t[1]) for t in tasks]
    long = [i for i, n in enumerate(nominal_lens) if n >= 6]
    return {"nodes": round(sum(nodes) / len(nodes), 1),
            "steps": round(sum(steps) / len(steps), 2),
            "long_steps": round(sum(steps[i] for i in long) / max(1, len(long)), 2), "n_long": len(long)}


def _nominal_len(dom, objs, init, goal) -> int:
    p, _ = astar_plan(dom, objs, dom.derive(init, objs), goal)
    return len(p) if p else 999


def report_html(payload: dict) -> str:
    st = """<style>body{font-family:sans-serif;max-width:1000px;margin:20px auto;line-height:1.6}
table{border-collapse:collapse}td,th{border:1px solid #999;padding:4px 10px;text-align:right}th{background:#eef2f7}
pre{background:#f7f7f7;padding:8px}</style>"""
    b = ["<h1>Macro-Induction：子任务层宏自动归纳</h1><p>方案：<a href='plan.md'>plan.md</a>。</p>",
         "<h2>留出评测（500 任务，种子 10–29）</h2><table><tr><th>组</th><th>平均展开节点</th>"
         "<th>平均执行步数</th><th>长任务步数 (≥6 步)</th></tr>"]
    for g in ("G0_none", "G1_stow", "G2_induced"):
        c = payload["eval"][g]
        b.append(f"<tr><td>{g}</td><td>{c['nodes']}</td><td>{c['steps']}</td><td>{c['long_steps']} (n={c['n_long']})</td></tr>")
    b.append("</table><h2>入选宏</h2>")
    for m in payload["macros"]:
        b.append(f"<pre>{m['name']}  support={m['support']} checked={m['checked']}<br>{m['steps']}</pre>")
    b.append("<h2>审计</h2><pre>" + json.dumps(payload["audit"], ensure_ascii=False, indent=1) + "</pre>")
    return "<!doctype html><meta charset='utf-8'>" + st + "\n".join(b)


def save_macros(macros: Sequence[Macro], path: str) -> None:
    import os
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump([{"name": m.name, "params": m.params, "steps": m.steps} for m in macros], f, ensure_ascii=False, indent=1)


def load_macros(path: str, dom: PriorDomain) -> Dict[str, Macro]:
    out = {}
    for rec in json.load(open(path, encoding="utf-8")):
        steps = [(a, tuple(vs)) for a, vs in rec["steps"]]
        spec = [(a, dict(zip([p for p, _ in dom.action(a).params], vs))) for a, vs in steps]
        m = compile_macro(rec["name"], [tuple(p) for p in rec["params"]], spec, dom, decidable=DECIDABLE)
        install_macro(dom, m)
        out[m.name] = m
    return out


def main() -> int:
    t0 = time.time()
    objs, sample = SCENARIOS["F1_interlock"][1]()
    tr = PriorDomain("generic")
    SCENARIOS["F1_interlock"][2](tr)
    tr.invalidate()
    train_traces = collect_traces(range(0, 6))
    val_states = _states_from_traces(range(6, 10), objs, tr)
    cands = extract_candidates(train_traces, objs, min_support=8)
    macros, audit = compile_candidates(cands, tr, val_states, objs, top_k=12)
    # held-out tasks: seeds 10-29
    tasks = []
    for seed in range(10, 30):
        rng = random.Random(seed)
        for _ in range(25):
            for _try in range(200):
                init, goal = sample(rng)
                if not satisfied(tr.derive(init, objs), goal) and astar_plan(tr, objs, init, goal)[0] is not None:
                    tasks.append((init, goal))
                    break
    g0_dom = PriorDomain("generic")
    SCENARIOS["F1_interlock"][2](g0_dom)
    g0_dom.invalidate()
    g1_dom = PriorDomain("generic")
    SCENARIOS["F1_interlock"][2](g1_dom)
    g1_dom.invalidate()
    install_stow(g1_dom)
    g2_dom = PriorDomain("generic")
    SCENARIOS["F1_interlock"][2](g2_dom)
    g2_dom.invalidate()
    for m in macros:
        install_macro(g2_dom, m)
    save_macros(macros, "outputs/experiments/macro-induction/macros.json")
    nominal = [_nominal_len(g0_dom, objs, t[0], t[1]) for t in tasks]
    ev = {"G0_none": eval_domain(g0_dom, objs, tasks, nominal),
          "G1_stow": eval_domain(g1_dom, objs, tasks, nominal),
          "G2_induced": eval_domain(g2_dom, objs, tasks, nominal)}
    payload = {"seconds": round(time.time() - t0, 1),
               "audit": {**audit, "n_candidates": len(cands), "n_train_traces": len(train_traces)},
               "macros": [{"name": m.name, "support": getattr(m, "support"), "checked": getattr(m, "checked"),
                           "steps": m.steps} for m in macros],
               "eval": ev}
    outdir = "outputs/experiments/macro-induction"
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, "results.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=1)
    with open(os.path.join(outdir, "macro-induction.html"), "w", encoding="utf-8") as f:
        f.write(report_html(payload))
    print(json.dumps(payload, ensure_ascii=False, indent=1))
    return 0


def _states_from_traces(seeds, objs, dom) -> List[SymbolicState]:
    out = []
    for seed in seeds:
        tr = PriorDomain("generic")
        SCENARIOS["F1_interlock"][2](tr)
        tr.invalidate()
        agent = Agent(PriorDomain("generic"), objs, mode="gated", eps_bound=0.2, truth=tr, planner=astar_plan)
        w = _SilentWorld(tr, objs, 0.1, seed)
        rng = random.Random(seed)
        for ep in range(25):
            for _ in range(200):
                init, goal = sample_from(objs, rng)
                if not satisfied(tr.derive(init, objs), goal) and astar_plan(tr, objs, init, goal)[0] is not None:
                    break
            agent.run_episode(w, init, goal)
        out.extend([t.s for t in agent.experience] + [t.s_next for t in agent.experience])
    return out


def sample_from(objs, rng):
    return SCENARIOS["F1_interlock"][1]()[1](rng)


if __name__ == "__main__":
    raise SystemExit(main())
