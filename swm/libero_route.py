"""G3: online dual-executor routing smoke (DESIGN §18.3 K0 rule on real physics).

Arm "rule"   : G-track RuleExecutor alone.
Arm "routed" : Pi05Executor (openpi π0.5 on :8041) first, switch to G-track RuleExecutor after 2 consecutive
               failures of the same skill (Router switch_after=2, max_attempts=4).

  SWM_LIBERO_ASSIST=0 SWM_STATE_MODEL=1 SWM_VLM_URL=http://127.0.0.1:8300/v1 SWM_VLM_MODEL=qwen35-4b-v6sm \\
    python -m swm.libero_route n=5 procs=5 outdir=outputs/experiments/libero-gap-87
"""
from __future__ import annotations

import json
import os
import time

from .libero_executor import LiberoRouterWorld, OpenPiLiberoPolicy
from .prior_domain import PriorDomain

TASKS = ("put_the_bowl_on_the_plate", "open_the_top_drawer_and_put_the_bowl_inside")


def _episode(args):
    arm, name, i, switch_after = args
    from . import libero_pro as LP
    from .hybrid_observer import HybridObserver
    from .libero_scene import SM_OBJECTS, statics
    from .libero_world import LiberoWorld
    from .longhorizon import Planner
    from .state import SymbolicState
    from .state_model import compile_goal

    task = next(t for t in LP.tasks("orig") if t["name"] == name)
    world = LiberoWorld(bddl_path=task["bddl"], pro=True, render=True, init=LP.load_init(task["init"])[i])
    world.static_facts = statics(pro=True, prior="generic", sm=True)
    kb = PriorDomain(state_model=True)
    goal = [tuple(g) for g in compile_goal(task["goal"])]
    vlm = HybridObserver(world, SM_OBJECTS)
    obs_fn = lambda: kb.derive(LP._vlm_observe(world, vlm, goal, SM_OBJECTS), SM_OBJECTS)
    policy = OpenPiLiberoPolicy(max_steps=150) if arm == "routed" else None
    rw = LiberoRouterWorld(world, obs_fn, kb=kb, policy=policy, objects=SM_OBJECTS, goal=goal,
                           switch_after=switch_after, max_attempts=4 if policy else 1)
    plan = Planner(kb, SM_OBJECTS)(SymbolicState(obs_fn().relations), goal) or []
    trace = []
    for a, ar in plan:
        _, ok = rw.execute(obs_fn(), a, ar)
        trace.append({"action": a, "ok": ok, "executor": rw.last_executor})
    return {"arm": arm, "task": name, "i": i, "success": bool(world.wrapper.check_success()),
            "control_steps": world.steps, "vlm_calls": vlm.vlm.calls, "trace": trace}


def _job(a):
    return _episode(a)


def experiment(n: int = 5, procs: int = 5, outdir: str = "outputs/experiments/libero-gap-87", switch_after: int = 2) -> dict:
    os.environ.setdefault("SWM_STATE_MODEL", "1")
    os.environ.setdefault("SWM_LIBERO_ASSIST", "0")
    from multiprocessing import get_context
    jobs = [(arm, t, i, switch_after) for arm in ("rule", "routed") for t in TASKS for i in range(n)]
    t0 = time.time()
    with get_context("spawn").Pool(procs) as pool:
        rows = list(pool.imap_unordered(_job, jobs))
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, "route-g3.json"), "w", encoding="utf-8") as f:
        json.dump({"n": n, "rows": rows, "seconds": round(time.time() - t0, 1)}, f, ensure_ascii=False, indent=1)
    for arm in ("rule", "routed"):
        rs = [r for r in rows if r["arm"] == arm]
        sw = sum(1 for r in rs for x in r["trace"] if x["executor"] == "rule") if arm == "routed" else 0
        print(f"G3 {arm:6s} success={sum(r['success'] for r in rs)}/{len(rs)} "
              f"ctrl={sum(r['control_steps'] for r in rs)/len(rs):.0f} rule_steps_in_routed={sw}", flush=True)
    print("G3_DONE", round(time.time() - t0, 1), flush=True)
    return {"rows": rows}


if __name__ == "__main__":  # pragma: no cover
    import sys
    kw = {k: int(v) if v.isdigit() else v for k, v in (a.split("=", 1) for a in sys.argv[1:])}
    experiment(**kw)
