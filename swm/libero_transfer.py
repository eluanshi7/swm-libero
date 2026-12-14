"""G1: cross-perturbation self-evolution transfer (DESIGN §18.10 follow-up, pre-registered).

Tests whether the learned open_blocks(top_drawer, bowl, table) rule transfers from original LIBERO-goal to
LIBERO-Pro perturbations without over-generalising, with repair disabled (pure plan -> execute -> BDDL checker):
  swap : same goal (bowl -> top drawer), bowl and cream-cheese initial positions swapped.
  task : same layout, goal changed to cream cheese -> top drawer (cheese is NOT blocked by the open drawer).

  SWM_LIBERO_ASSIST=0 SWM_STATE_MODEL=1 SWM_VLM_URL=http://127.0.0.1:8300/v1 SWM_VLM_MODEL=qwen35-4b-v6sm \\
    SWM_LIBERO_PRO_DATA=/path/to/libero-pro-data \\
    python -m swm.libero_transfer kinds=swap,task n=5 procs=16 outdir=outputs/experiments/libero-gap-87
"""
from __future__ import annotations

import json
import os
import time

from .libero_evolve import evolved_kb
from .libero_executor import LiberoRouterWorld
from .prior_domain import PriorDomain

TASK_NAME = "open_the_top_drawer_and_put_the_bowl_inside"


def _episode(args):
    kind, arm, i, cloud_src = args
    from . import libero_pro as LP
    from .hybrid_observer import HybridObserver
    from .libero_scene import SM_OBJECTS, statics
    from .libero_world import LiberoWorld
    from .longhorizon import Planner
    from .state import SymbolicState
    from .state_model import compile_goal

    task = next(t for t in LP.tasks(kind) if t["name"] == TASK_NAME)
    world = LiberoWorld(bddl_path=task["bddl"], pro=True, render=True, init=LP.load_init(task["init"])[i])
    world.static_facts = statics(pro=True, prior="generic", sm=True)
    kb = PriorDomain(state_model=True) if arm == "prior" else evolved_kb()
    goal = [tuple(g) for g in compile_goal(task["goal"])]
    vlm = HybridObserver(world, SM_OBJECTS, cloud_src=cloud_src)
    obs_fn = lambda: kb.derive(LP._vlm_observe(world, vlm, goal, SM_OBJECTS), SM_OBJECTS)
    rw = LiberoRouterWorld(world, obs_fn, kb=kb, objects=SM_OBJECTS, goal=goal)
    plan = Planner(kb, SM_OBJECTS)(SymbolicState(obs_fn().relations), goal) or []
    first_plan = [(a, list(ar)) for a, ar in plan]
    fails = 0
    for a, ar in plan:
        _, ok = rw.execute(obs_fn(), a, ar)
        fails += int(not ok)
    return {"kind": kind, "arm": arm, "i": i, "cloud_src": cloud_src, "success": bool(world.wrapper.check_success()),
            "no_plan": not plan, "fails": fails, "steps": len(plan), "control_steps": world.steps,
            "vlm_calls": vlm.vlm.calls, "sam3_s": round(vlm.sam3_seconds, 2), "first_plan": first_plan, "goal": goal}


def _job(a):
    return _episode(a)


def experiment(kinds: str = "swap,task", n: int = 5, procs: int = 16,
               outdir: str = "outputs/experiments/libero-gap-87", limit: int = 0,
               cloud_src: str = "ray", out_name: str = "transfer-g1.json") -> dict:
    os.environ.setdefault("SWM_STATE_MODEL", "1")
    os.environ.setdefault("SWM_LIBERO_ASSIST", "0")
    os.environ.setdefault("SWM_LIBERO_PRO_DATA", "/path/to/libero-pro-data")
    from multiprocessing import get_context
    klist = kinds.split(",")
    jobs = [(k, arm, i, cloud_src) for k in klist for arm in ("prior", "evolved") for i in range(n)]
    if limit:
        jobs = jobs[:limit]
    t0 = time.time()
    with get_context("spawn").Pool(procs) as pool:
        rows = list(pool.imap_unordered(_job, jobs))
    os.makedirs(outdir, exist_ok=True)
    out = {"config": {"kinds": klist, "n": n, "task": TASK_NAME, "cloud_src": cloud_src}, "rows": rows, "seconds": round(time.time() - t0, 1)}
    with open(os.path.join(outdir, out_name), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    for k in klist:
        for arm in ("prior", "evolved"):
            rs = [r for r in rows if r["kind"] == k and r["arm"] == arm]
            if not rs:
                continue
            plans = {tuple(x[0] for x in r["first_plan"]) for r in rs}
            sam = sum(r["sam3_s"] for r in rs) / max(1, sum(r["vlm_calls"] for r in rs))
            print(f"H1 {cloud_src} {k:5s} {arm:7s} success={sum(r['success'] for r in rs)}/{len(rs)} "
                  f"fails={sum(r['fails'] for r in rs)} ctrl={sum(r['control_steps'] for r in rs)/len(rs):.0f} "
                  f"sam3_s_per_obs={sam:.2f} plans={sorted(plans)}", flush=True)
    print("H1_DONE", round(time.time() - t0, 1), flush=True)
    return out


if __name__ == "__main__":  # pragma: no cover
    import sys
    kw = {k: int(v) if v.isdigit() else v for k, v in (a.split("=", 1) for a in sys.argv[1:])}
    experiment(**kw)
