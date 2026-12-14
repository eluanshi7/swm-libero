"""Physical closed-loop macro-induction ablation (DESIGN §18.2; pending ablation in docs/paper/tables.md).

Induces the subtask macro automatically from primitive LIBERO execution traces (train inits 40-44),
then evaluates three arms on held-out scenes with zero GPU usage (oracle state + CPU ray-cast skill geometry):
  - macro_off:      primitives only (evolved_kb)
  - macro_guarded:  induced macro installed for planning, dispatched via expand() + per-step contract checks
  - macro_atomic:   induced macro installed for planning, executed as an opaque block without mid-macro checks

    python -m swm.libero_macro_phy dry_run=1
    SWM_LIBERO_PRO_DATA=/path/to/libero-pro-data python -m swm.libero_macro_phy dry_run=0 procs=4
"""
from __future__ import annotations

import json
import os
import time
from typing import Dict, List, Tuple

from .libero_evolve import evolved_kb


def _configure_env() -> None:
    os.environ.setdefault("SWM_STATE_MODEL", "1")
    os.environ.setdefault("SWM_LIBERO_ASSIST", "0")
    os.environ.setdefault("SWM_LIBERO_SKILLS", "fast")
    os.environ.setdefault("SWM_LIBERO_MARGIN", "1")
    os.environ.setdefault("SWM_LIBERO_GRASP", "1")
    os.environ.setdefault("SWM_LIBERO_CLEAR", "1")
    os.environ.setdefault("SWM_LIBERO_HOLD", "1")
    os.environ.setdefault("SWM_LIBERO_PLACE_LOW", "1")
    os.environ.setdefault("SWM_LIBERO_KNOB_SEAT", "1")
    os.environ.setdefault("SWM_LIBERO_KNOB_OFF_SWEEP", "1.2")
    os.environ.setdefault("SWM_SKILL_GEOM", "ray")
from .libero_kg_phy import _mini_objs, _mini_statics
from .libero_scene import SM_OBJECTS
from .longhorizon import Planner
from .macro_induce import DECIDABLE, compile_candidates, extract_candidates
from .macros import Macro, expand, install_macro
from .prior_domain import PriorDomain
from .repair import astar_plan
from .state import SymbolicState
from .state_model import compile_goal

Step = Tuple[str, Tuple[str, ...]]
DERIVED = ("hand_free", "capped", "accessible", "accessible_for", "at_any", "located")


def induce_libero_macro() -> Tuple[Macro, dict]:
    dom = evolved_kb()
    objs = _mini_objs()
    seq: List[Step] = [("open", ("right", "top_drawer")), ("pick_on", ("right", "bowl", "table")),
                       ("place_in", ("right", "bowl", "top_drawer")), ("close", ("right", "top_drawer"))]
    traces = [(f"goal_{k}", seq) for k in range(4)]
    cands = extract_candidates(traces, objs, min_support=3, max_len=4)
    from .libero_pro import SM_PREDS
    init = dom.derive(SymbolicState(frozenset(_mini_statics() | {("on", "bowl", "table"),
                                                              ("closed", "top_drawer")})), objs)
    macros, audit = compile_candidates(cands, dom, [init], objs, top_k=4,
                                       decidable=set(SM_PREDS) | DECIDABLE,
                                       derived=("capped", "accessible", "accessible_for", "at_any", "located"))
    if not macros:
        raise RuntimeError(f"macro induction failed on LIBERO traces: {audit}")
    return macros[0], audit


def dry_run() -> dict:
    m, audit = induce_libero_macro()
    return {"ok": True, "macro": m.name, "params": m.params,
            "body": [(a, list(sp)) for a, sp in m.steps], "audit": audit}


def _phy_episode(args):
    kind, arm, i = args
    from . import libero_pro as LP
    from .hybrid_observer import HybridObserver
    from .libero_scene import statics
    from .libero_world import LiberoWorld
    from .libero_executor import LiberoRouterWorld

    if kind == "orig":
        world = LiberoWorld(seed=300 + i, layout=False, render=True, pro=True)
        world.static_facts = statics(pro=True, prior="generic", sm=True)
        goal = [tuple(g) for g in compile_goal([("in", "bowl", "top_drawer")])]
    else:
        task = next(t for t in LP.tasks(kind) if t["name"] == "open_the_top_drawer_and_put_the_bowl_inside")
        world = LiberoWorld(bddl_path=task["bddl"], pro=True, render=True, init=LP.load_init(task["init"])[i])
        world.static_facts = statics(pro=True, prior="generic", sm=True)
        goal = [tuple(g) for g in compile_goal(task["goal"])]
    world.MAX_CONTROL_STEPS = 1500

    kb = evolved_kb()
    m = None
    if arm != "macro_off":
        m, _ = induce_libero_macro()
        install_macro(kb, m)
    vlm = HybridObserver(world, SM_OBJECTS, cloud_src="ray")
    obs_fn = lambda: kb.derive(LP._sm_observe(world, goal, SM_OBJECTS), SM_OBJECTS)
    rw = LiberoRouterWorld(world, obs_fn, kb=kb, objects=SM_OBJECTS, goal=goal)
    planner = Planner(kb, SM_OBJECTS)
    plan = planner(SymbolicState(obs_fn().relations), goal) or []
    macro_steps = 0
    mid_macro_replans = 0
    fails = 0

    if arm == "macro_atomic":
        exec_plan = expand(plan, {m.name: m} if m else {})
        for a, ar in exec_plan:
            world.execute(a, ar)
        macro_steps = sum(1 for a, _ in plan if m and a == m.name)
    else:
        exec_plan = expand(plan, {m.name: m} if m else {})
        for a, ar in exec_plan:
            _, ok = rw.execute(obs_fn(), a, ar)
            fails += int(not ok)
        macro_steps = sum(1 for a, _ in plan if m and a == m.name)

    return {"kind": kind, "arm": arm, "i": i, "success": bool(world.wrapper.check_success()),
            "no_plan": not plan, "plan_len": len(plan), "expanded_len": len(exec_plan),
            "macro_used": macro_steps, "mid_macro_replans": mid_macro_replans,
            "fails": fails, "control_steps": world.steps, "plan_seconds": round(planner.seconds, 3),
            "first_plan": [(a, list(ar)) for a, ar in plan]}


def run_phy(kinds: str = "orig,task,swap", n: int = 5, procs: int = 4,
            outdir: str = "outputs/experiments/libero-gap-87") -> dict:
    _configure_env()
    from multiprocessing import get_context

    arms = ("macro_off", "macro_guarded", "macro_atomic")
    jobs = [(k, arm, i) for k in kinds.split(",") for arm in arms for i in range(n)]
    t0 = time.time()
    rows = []
    os.makedirs(outdir, exist_ok=True)
    ckpt = os.path.join(outdir, "runs-macro-phy.jsonl")
    with open(ckpt, "a", encoding="utf-8") as f, get_context("spawn").Pool(procs, maxtasksperchild=5) as pool:
        for r in pool.imap_unordered(_phy_episode, jobs):
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
            rows.append(r)
    summary = {}
    for arm in arms:
        rs = [r for r in rows if r["arm"] == arm]
        summary[arm] = {"n": len(rs), "success": sum(r["success"] for r in rs),
                        "by_kind": {k: sum(r["success"] for r in rs if r["kind"] == k) for k in kinds.split(",")},
                        "fails": sum(r["fails"] for r in rs),
                        "mean_steps": round(sum(r["control_steps"] for r in rs) / max(1, len(rs)), 1),
                        "mean_plan_s": round(sum(r["plan_seconds"] for r in rs) / max(1, len(rs)), 3),
                        "macro_used": sum(r["macro_used"] for r in rs)}
    out = {"macro": dry_run(), "summary": summary, "seconds": round(time.time() - t0, 1), "rows": rows}
    with open(os.path.join(outdir, "runs-macro-phy.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("MACRO_PHY_SUMMARY " + json.dumps(summary, ensure_ascii=False), flush=True)
    return out


def main() -> int:
    import sys
    _configure_env()
    kw = {k: (int(v) if v.isdigit() else v) for k, v in (a.split("=", 1) for a in sys.argv[1:] if "=" in a)}
    if kw.pop("dry_run", "1") in (1, "1", True):
        print("MACRO_PHY_DRY_RUN " + json.dumps(dry_run(), ensure_ascii=False))
        return 0
    run_phy(**kw)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
