"""Self-evolution check (DESIGN §8.7 / §18.9 follow-up): does the learned open_blocks(top_drawer, bowl) rule let
S2 solve NEW same-family tasks in one shot (zero physical failures / interventions) compared with the prior KB?

Both arms run with repair disabled (pure plan -> G-track RuleExecutor -> HybridObserver -> LIBERO checker).

  SWM_LIBERO_ASSIST=0 SWM_STATE_MODEL=1 SWM_VLM_URL=http://127.0.0.1:8300/v1 SWM_VLM_MODEL=qwen35-4b-v6sm \\
    python -m swm.libero_evolve n=5 procs=10 outdir=outputs/experiments/libero-gap-87
"""
from __future__ import annotations

import json
import os
import time
from typing import List

from .libero_executor import LiberoRouterWorld
from .libero_repair import EPISODES
from .prior_domain import Invented, L, PriorDomain


def _configure_env() -> None:
    os.environ.setdefault("SWM_STATE_MODEL", "1")
    os.environ.setdefault("SWM_LIBERO_ASSIST", "0")


def evolved_kb() -> PriorDomain:
    kb = PriorDomain(state_model=True)
    kb.invented.append(Invented("blocked_if_open", "open_blocks", "open", True, ["thing"], ["item", "thing"],
                                guard="in_sweep"))
    kb.learned_facts.add(("open_blocks", "top_drawer", "bowl", "table"))
    kb.action("pick_on").pre.append(L("not", "blocked_if_open", "?x", "?s", s="intervened", src="repair"))
    kb.invalidate()
    return kb


def _episode(args):
    arm, seed = args
    from . import libero_pro as LP
    from .hybrid_observer import HybridObserver
    from .libero_scene import SM_OBJECTS, statics
    from .libero_world import LiberoWorld
    from .longhorizon import Planner
    from .state import SymbolicState
    from .state_model import compile_goal

    world = LiberoWorld(seed=seed, layout=False, render=True, pro=True)
    world.static_facts = statics(pro=True, prior="generic", sm=True)
    kb = PriorDomain(state_model=True) if arm == "prior" else evolved_kb()
    goal = [tuple(g) for g in compile_goal(EPISODES[0]["goal"])]
    vlm = HybridObserver(world, SM_OBJECTS)
    obs_fn = lambda: kb.derive(LP._vlm_observe(world, vlm, goal, SM_OBJECTS), SM_OBJECTS)
    rw = LiberoRouterWorld(world, obs_fn, kb=kb, objects=SM_OBJECTS, goal=goal)
    plan = Planner(kb, SM_OBJECTS)(SymbolicState(obs_fn().relations), goal) or []
    first_plan = [(a, list(ar)) for a, ar in plan]
    fails = 0
    for a, ar in plan:
        _, ok = rw.execute(obs_fn(), a, ar)
        fails += int(not ok)
    from .libero_gap87 import satisfied_libero
    return {"arm": arm, "seed": seed, "success": satisfied_libero(world, EPISODES[0]["goal"]),
            "fails": fails, "steps": len(plan), "control_steps": world.steps,
            "vlm_calls": vlm.vlm.calls, "first_plan": first_plan}


def _job(a):
    return _episode(a)


def run(n: int = 5, procs: int = 10, outdir: str = "outputs/experiments/libero-gap-87") -> dict:
    _configure_env()
    from multiprocessing import get_context
    jobs = [(arm, 200 + i) for arm in ("prior", "evolved") for i in range(n)]
    t0 = time.time()
    with get_context("spawn").Pool(procs) as pool:
        rows = list(pool.imap_unordered(_job, jobs))
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, "evolve-check.json"), "w", encoding="utf-8") as f:
        json.dump({"n": n, "rows": rows}, f, ensure_ascii=False, indent=1)
    for arm in ("prior", "evolved"):
        rs = [r for r in rows if r["arm"] == arm]
        print(f"EVOLVE {arm:7s} success={sum(r['success'] for r in rs)}/{len(rs)} fails={sum(r['fails'] for r in rs)} "
              f"control_steps={sum(r['control_steps'] for r in rs) / max(1, len(rs)):.1f} "
              f"vlm_calls={sum(r['vlm_calls'] for r in rs) / max(1, len(rs)):.1f}", flush=True)
    print("EVOLVE_DONE", round(time.time() - t0, 1), flush=True)
    return {"rows": rows}


if __name__ == "__main__":  # pragma: no cover
    import sys
    kw = {k: int(v) if v.isdigit() else v for k, v in (a.split("=", 1) for a in sys.argv[1:])}
    run(**kw)
