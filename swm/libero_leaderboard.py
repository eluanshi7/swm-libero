"""LIBERO-Pro compliant leaderboard evaluation (Goal / Spatial / Object / 10 x task/swap/object/lan).

Enforces the compliance contract from docs/libero-pro-plan.md §3:
  - goals compiled from natural language (`SWM_GOAL_FROM=language`), never read from BDDL for planning
  - skills estimate geometry from RGB-D + SAM3 (`SWM_SKILL_GEOM=seg`), no simulator pose reads
  - physics assistance disabled (`SWM_LIBERO_ASSIST=0`)
  - every episode audits `world.geom_log["fallback"]`; any silent fallback to simulator poses is reported.

Local dry-run (Windows CPU, no MuJoCo):
    python -m swm.libero_leaderboard dry_run=1
On the 4090 rental:
    PYTHONPATH=/path/to/LIBERO:/path/to/swm-libero SWM_LIBERO_PRO_DATA=/path/to/libero-pro-data \
      python -m swm.libero_leaderboard dry_run=0 kinds=task,swap n=10 procs=6
"""
from __future__ import annotations

import json
import os
import time
from typing import Dict, List, Optional

COMPLIANCE_FLAGS = {
    "SWM_LIBERO_ASSIST": "0",
    "SWM_SKILL_GEOM": "seg",
    "SWM_GOAL_FROM": "language",
    "SWM_STATE_MODEL": "1",
}


def _configure_env() -> None:
    os.environ.setdefault("SWM_STATE_MODEL", "1")
    os.environ.setdefault("SWM_LIBERO_ASSIST", "0")
    os.environ.setdefault("SWM_SKILL_GEOM", "seg")
    os.environ.setdefault("SWM_GOAL_FROM", "language")
    os.environ.setdefault("SWM_LIBERO_PRO_DATA", "/path/to/libero-pro-data")


def check_compliance() -> Dict[str, str]:
    _configure_env()
    current = {k: os.environ.get(k, "") for k in COMPLIANCE_FLAGS}
    bad = {k: v for k, v in current.items() if v != COMPLIANCE_FLAGS[k]}
    if bad:
        raise RuntimeError(f"non-compliant leaderboard flags: {bad}; required {COMPLIANCE_FLAGS}")
    return current


LIBERO_GOAL_LANG = {
    "open_the_middle_drawer_of_the_cabinet": "Open the middle layer of the drawer",
    "push_the_plate_to_the_front_of_the_stove": "Push the plate to the front of the stove",
    "open_the_top_drawer_and_put_the_bowl_inside": "Open the top layer of the drawer and put the bowl inside",
    "put_the_bowl_on_the_plate": "Put the bowl on the plate",
    "put_the_bowl_on_the_stove": "Put the bowl on the stove",
    "put_the_bowl_on_top_of_the_cabinet": "Put the bowl on the top of the drawer",
    "turn_on_the_stove": "Turn on the stove",
    "put_the_cream_cheese_in_the_bowl": "Put the cream cheese on the bowl",
    "put_the_wine_bottle_on_the_rack": "Put the wine bottle on the rack",
    "put_the_wine_bottle_on_top_of_the_cabinet": "Put the wine bottle on the top of the drawer",
}


def dry_run() -> dict:
    """Offline audit: verify flags and natural-language goal translation on the 10 LIBERO-goal tasks."""
    saved_env = dict(os.environ)
    try:
        from .instruct import ground
        from .state_model import compile_goal

        flags = check_compliance()
        from .libero_kg import GOAL_TASKS_10

        translated, mismatches = {}, []
        for task, gold in GOAL_TASKS_10.items():
            got = [tuple(x) for x in compile_goal(ground(LIBERO_GOAL_LANG[task]))]
            translated[task] = got
            if got != gold:
                mismatches.append({"task": task, "expected": gold, "got": got})
        if os.path.isdir(os.environ.get("SWM_LIBERO_PRO_DATA", "")):
            from . import libero_pro as LP
            for kind in ("object", "lan"):
                for t in LP.tasks(kind):
                    if t["name"] not in LIBERO_GOAL_LANG:
                        mismatches.append({"kind": kind, "task": t["name"], "error": "unknown_task"})
                        continue
                    got = [tuple(x) for x in compile_goal(t["goal"])]
                    ref = [tuple(x) for x in compile_goal(ground(LIBERO_GOAL_LANG[t["name"]]))]
                    if got != ref:
                        mismatches.append({"kind": kind, "task": t["name"], "language": t["language"],
                                           "expected": ref, "got": got})
        return {"ok": not mismatches, "flags": flags, "n_tasks": len(translated), "mismatches": mismatches}
    finally:
        os.environ.clear()
        os.environ.update(saved_env)


class EpisodeTimeout(BaseException):
    """BaseException so VLM/SAM3 retry loops' `except Exception` cannot swallow the per-episode deadline."""


def _alarm_handler(signum, frame):
    raise EpisodeTimeout()


def _episode(args):
    kind, task_name, init_i, arm, local_repair, max_repairs, timeout_sec = args[:7]
    max_control_steps = int(args[7]) if len(args) > 7 else 0
    kg_recipe = int(args[8]) if len(args) > 8 else 0
    import signal
    from . import libero_pro as LP
    from .hybrid_observer import HybridObserver
    from .libero_scene import SM_OBJECTS, statics
    from .libero_world import ControlBudgetExceeded, LiberoWorld
    from .prior_domain import PriorDomain
    from .state_model import compile_goal
    from . import gate_matrix as GM
    from .libero_repair import judge
    from .repair import fd_planner

    check_compliance()
    import faulthandler
    faulthandler.enable()
    if hasattr(signal, "SIGUSR1"):
        faulthandler.register(signal.SIGUSR1, chain=False)
    if timeout_sec and hasattr(signal, "SIGALRM"):
        signal.signal(signal.SIGALRM, _alarm_handler)
        signal.setitimer(signal.ITIMER_REAL, float(timeout_sec))
    world = rw = agent = None
    kg_version = None

    def _row(outcome: str):
        patches = list(agent.patches) if agent is not None else []
        ok = bool(world.wrapper.check_success()) if world is not None else False
        fallbacks = dict(world.geom_log.get("fallback", {})) if world is not None else {}
        return {"kind": kind, "task": task_name, "init": init_i, "arm": arm,
                "kg_recipe": int(kg_recipe), "kg_version": kg_version,
                "local_repair": bool(local_repair), "max_control_steps": max_control_steps,
                "success": ok, "within_limit": bool(ok and world.steps <= 300),
                "control_steps": world.steps if world is not None else -1, "outcome": outcome,
                "n_patches": len(patches), "n_wrong_patches": sum(p.correct is False for p in patches),
                "n_unlabeled_patches": sum(p.correct is None for p in patches),
                "geom_perceptions": world.geom_log.get("perceptions", 0) if world is not None else 0,
                "geom_fallbacks": fallbacks, "clean_seg": not fallbacks,
                "repair_attempts": rw.repair_attempts if rw is not None else 0,
                "repair_successes": rw.repair_successes if rw is not None else 0,
                "repair_log": list(rw.repair_log) if rw is not None else []}

    try:
        task = next(t for t in LP.tasks(kind) if t["name"] == task_name)
        world = LiberoWorld(bddl_path=task["bddl"], pro=True, render=True, init=LP.load_init(task["init"])[init_i])
        world.MAX_CONTROL_STEPS = max_control_steps
        if kg_recipe:
            from .knowledge_bundle import apply_recipes_to_world, load_bundle
            kg_bundle = load_bundle()
            apply_recipes_to_world(world, kg_bundle)
            kg_version = kg_bundle["name"]
        if kind.startswith("spatial"):
            from .spatial_ground import ground_spatial_goal, spatial_objects, spatial_statics
            objs = spatial_objects(world)
            world.static_facts = spatial_statics(world)
            goal, _, _ = ground_spatial_goal(world, task)
        else:
            objs = SM_OBJECTS
            world.static_facts = statics(pro=True, prior="generic", sm=True)
            goal = [tuple(g) for g in compile_goal(task["goal"])]
        kb = PriorDomain(state_model=True)
        agent = GM.AGENTS[arm](kb, objs, planner=fd_planner, context=True, exceptions=True,
                               judge=judge, eps_bound=0.2, rm_confirm=2)
        vlm = HybridObserver(world, objs, cloud_src="sam3")
        obs_fn = lambda: kb.derive(LP._vlm_observe(world, vlm, goal, objs), objs)
        from .libero_executor import LiberoRouterWorld
        from .semantic_eval import DEFAULT_URL
        rep_kw = {"url": os.environ.get("SWM_LLM_URL", DEFAULT_URL),
                  "api_key": os.environ.get("SWM_LLM_API_KEY", ""),
                  "model": os.environ.get("SWM_REPAIR_MODEL", "qwen4-35b-a3b"), "max_rounds": 2}
        rw = LiberoRouterWorld(world, obs_fn, kb=kb, objects=objs, goal=goal,
                               local_repair=bool(local_repair), max_repairs=max_repairs,
                               observer=vlm, repair_kwargs=rep_kw)
        r = agent.run_episode(rw, obs_fn(), goal, budget=40)
        return _row(r.outcome)
    except ControlBudgetExceeded:
        return _row("step_budget")
    except EpisodeTimeout:
        return _row("episode_timeout")
    finally:
        if timeout_sec and hasattr(signal, "SIGALRM"):
            signal.setitimer(signal.ITIMER_REAL, 0.0)
        if world is not None:
            try:
                world.env.close()
            except Exception:
                pass


def _job(a):
    return _episode(a)


def run(kinds: str = "task,swap", n: int = 10, procs: int = 6, arm: str = "gated",
        limit_tasks: int = 0, init_start: int = 0, resume: int = 1,
        local_repair: int = 0, max_repairs: int = 2, episode_timeout_sec: int = 900,
        max_control_steps: int = 0, kg_recipe: int = 0, outdir: str = "outputs/experiments/libero-leaderboard") -> dict:
    from multiprocessing import get_context
    import faulthandler
    import signal

    faulthandler.enable()
    if hasattr(signal, "SIGUSR1"):
        faulthandler.register(signal.SIGUSR1, chain=False)
    check_compliance()
    os.makedirs(outdir, exist_ok=True)
    ckpt = os.path.join(outdir, "runs.jsonl")
    done = set()
    if resume and os.path.exists(ckpt):
        with open(ckpt, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    done.add((r["kind"], r["task"], r["init"], r["arm"], bool(r.get("local_repair", False)),
                              int(r.get("max_control_steps", 0)), int(r.get("kg_recipe", 0))))
    jobs = []
    for kind in kinds.split(","):
        tlist = sorted({t["name"] for t in __import__("swm.libero_pro", fromlist=["tasks"]).tasks(kind)})
        if limit_tasks:
            tlist = tlist[:limit_tasks]
        for t in tlist:
            for i in range(init_start, init_start + n):
                if (kind, t, i, arm, bool(local_repair), int(max_control_steps), int(kg_recipe)) not in done:
                    jobs.append((kind, t, i, arm, int(local_repair), int(max_repairs),
                                 int(episode_timeout_sec), int(max_control_steps), int(kg_recipe)))
    t0 = time.time()
    rows = []
    with open(ckpt, "a", encoding="utf-8") as f, get_context("spawn").Pool(
            procs, maxtasksperchild=5) as pool:
        for r in pool.imap_unordered(_job, jobs):
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
            rows.append(r)
    all_rows = list(rows)
    if resume and done:
        with open(ckpt, encoding="utf-8") as f:
            all_rows = [json.loads(line) for line in f if line.strip()]
    summary = {}
    for kind in kinds.split(","):
        rs = [r for r in all_rows if r["kind"] == kind]
        if rs:
            summary[kind] = {
                "n": len(rs), "success": sum(r["success"] for r in rs),
                "within_300": sum(r["within_limit"] for r in rs),
                "clean_seg": sum(r["clean_seg"] for r in rs),
                "wrong_patches": sum(r["n_wrong_patches"] for r in rs),
                "unlabeled_patches": sum(r.get("n_unlabeled_patches", 0) for r in rs),
                "repair_attempts": sum(r.get("repair_attempts", 0) for r in rs),
                "repair_successes": sum(r.get("repair_successes", 0) for r in rs),
                "timeouts": sum(r.get("outcome") == "episode_timeout" for r in rs),
                "step_budget_exceeded": sum(r.get("outcome") == "step_budget" for r in rs),
            }
    out = {"flags": check_compliance(), "seconds": round(time.time() - t0, 1), "summary": summary, "rows": all_rows}
    with open(os.path.join(outdir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("LEADERBOARD_SUMMARY " + json.dumps(summary, ensure_ascii=False), flush=True)
    return out


def main() -> int:
    import sys
    kw = {k: (int(v) if v.isdigit() else v) for k, v in (a.split("=", 1) for a in sys.argv[1:])}
    if kw.pop("dry_run", "1") in (1, "1", True):
        res = dry_run()
        print("LEADERBOARD_DRY_RUN " + json.dumps(res, ensure_ascii=False))
        return 0 if res["ok"] else 1
    run(**kw)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
