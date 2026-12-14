"""§8.7 LIBERO physical-gap repair matrix: G-track RuleExecutor x (oracle | VLM perception) x 5 acceptance rules.

Pre-registered in outputs/experiments/libero-gap-87/plan.md. Reuses libero_repair's registered scenarios A/B/C and
independent patch judge, gate_matrix's acceptance-rule agents unchanged, and libero_executor.LiberoRouterWorld.

  SWM_LIBERO_ASSIST=0 SWM_STATE_MODEL=1 SWM_VLM_URL=http://127.0.0.1:8300/v1 SWM_VLM_MODEL=qwen35-4b-v6sm \\
    python -m swm.libero_gap87 seeds=5 procs=25 outdir=outputs/experiments/libero-gap-87
"""
from __future__ import annotations

import json
import os
import random
import time
from typing import List

from .gate_matrix import AGENTS
from .libero_executor import LiberoRouterWorld
from .libero_repair import EPISODES, SCEN, judge
from .prior_domain import PriorDomain
from .repair import fd_planner


def _setup_world(seed: int, e: dict, kind: str = "orig"):
    from .libero_scene import SM_OBJECTS, statics
    from .libero_world import LiberoWorld
    from .state_model import compile_goal

    if kind == "orig":
        world = LiberoWorld(seed=seed, layout=e["layout"], render=True, pro=True)
    else:
        from . import libero_pro as LP
        name = ("open_the_middle_drawer_of_the_cabinet" if e["scenario"] == "B" else
                "open_the_top_drawer_and_put_the_bowl_inside")
        task = next(t for t in LP.tasks(kind) if t["name"] == name)
        inits = LP.load_init(task["init"])
        world = LiberoWorld(bddl_path=task["bddl"], pro=True, render=True, init=inits[seed % len(inits)])
    world.static_facts = statics(pro=True, prior="generic", sm=True)
    for a, args in e.get("setup", []):
        world.execute(a, args)
    goal = [tuple(g) for g in compile_goal(e["goal"])]
    return world, goal, SM_OBJECTS


def run_one(rule: str, observe: str, seed: int, p: float = 1.0, budget: int = 40,
            kind: str = "orig", init_k1: int = 0) -> dict:
    from .libero_evolve import evolved_kb
    from .libero_scene import SM_OBJECTS
    from .vlm_loop import VlmObserver

    objs = SM_OBJECTS
    kb = evolved_kb() if init_k1 else PriorDomain(state_model=True)
    agent = AGENTS[rule](kb, objs, planner=fd_planner, context=True, exceptions=True,
                         judge=judge, eps_bound=0.2, **({"rm_confirm": 2} if rule in ("gated", "gated_fi") else {}))
    rng = random.Random(f"{seed}-{rule}-{observe}-{p}")
    rows = []
    t0 = time.time()
    for e in EPISODES:
        world, goal, objs = _setup_world(seed * 100 + e["id"], e, kind)
        vlm = None
        if observe in ("vlm", "hybrid"):
            if observe == "hybrid":
                from .hybrid_observer import HybridObserver
                vlm = HybridObserver(world, objs)
            else:
                vlm = VlmObserver(world, objs)
        from . import libero_pro as LP
        observe_fn = (lambda w=world, v=vlm, g=goal, o=objs: kb.derive(LP._vlm_observe(w, v, g, o), o)) if vlm else (
            lambda w=world, g=goal, o=objs: kb.derive(LP._sm_observe(w, g, o), o))
        rw = LiberoRouterWorld(world, observe_fn, kb=kb, objects=objs, goal=goal)
        n0 = len(agent.patches)
        init = observe_fn()
        r = agent.run_episode(rw, init, goal, budget=budget)
        final_ok = satisfied_libero(world, e["goal"])
        rows.append({"rule": rule, "observe": observe, "seed": seed, "episode": e["id"], "scenario": e["scenario"],
                     "kind": kind, "init_k1": init_k1,
                     "success": final_ok, "agent_success": r.success, "outcome": r.outcome, "steps": r.steps,
                     "failures": r.failures, "exp_steps": r.experiment_steps,
                     "patches": [x.to_json() for x in agent.patches[n0:]]})
        print(f"{rule:8s} {observe:6s} s={seed} ep={e['id']}({e['scenario']}) {'ok' if final_ok else 'FAIL'} "
              f"{r.outcome:12s} steps={r.steps:2d} patches={[(x.kind, x.correct) for x in agent.patches[n0:]]}",
              flush=True)
        if observe == "vlm":
            rows[-1]["vlm_calls"] = VlmObserver.calls
            rows[-1]["vlm_failed"] = VlmObserver.failed
    patches = [pt for row in rows for pt in row["patches"]]
    return {"rule": rule, "observe": observe, "seed": seed, "kind": kind, "init_k1": init_k1, "rows": rows,
            "n_patches": len(patches), "n_wrong": sum(pt["correct"] is not True for pt in patches),
            "wrong_accept": any(pt["correct"] is not True for pt in patches),
            "successes": sum(row["success"] for row in rows), "seconds": round(time.time() - t0, 1)}


def satisfied_libero(world, goal) -> bool:
    from .libero_world import OBJECTS
    from .repair import satisfied
    return satisfied(PriorDomain().derive(world.observe(), OBJECTS), goal)


def _job(a):
    return run_one(*a)


def experiment(seeds: int = 5, procs: int = 14, p: float = 1.0, rules: str = "naive,olam,loft,gated,gated_fi",
               observes: str = "oracle,vlm", outdir: str = "outputs/experiments/libero-gap-87", resume: int = 1,
               kind: str = "orig", init_k1: int = 0) -> dict:
    os.environ.setdefault("SWM_STATE_MODEL", "1")
    os.environ.setdefault("SWM_LIBERO_ASSIST", "0")
    from multiprocessing import get_context
    rlist, olist = rules.split(","), observes.split(",")
    os.makedirs(outdir, exist_ok=True)
    ckpt = os.path.join(outdir, "runs.jsonl")
    runs = []
    if resume and os.path.exists(ckpt):
        runs = [json.loads(l) for l in open(ckpt, encoding="utf-8")]
    done = {(r["rule"], r["observe"], r["seed"], r.get("init_k1", 0)) for r in runs}
    jobs = [(r, o, s, p, 40, kind, init_k1) for s in range(seeds) for r in rlist for o in olist
            if (r, o, s, init_k1) not in done]
    t0 = time.time()
    with open(ckpt, "a", encoding="utf-8") as f, get_context("spawn").Pool(procs) as pool:
        for i, r in enumerate(pool.imap_unordered(_job, jobs), 1):
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
            runs.append(r)
            print(f"CHECKPOINT {len(done) + i}/{len(done) + len(jobs)} runs ({time.time() - t0:.0f}s)", flush=True)
    out = {"config": {"seeds": seeds, "p": p, "budget": 40, "rules": rlist, "observes": olist,
                      "scenarios": SCEN, "episodes": EPISODES},
           "runs": sorted(runs, key=lambda r: (r["seed"], r["rule"], r["observe"])), "seconds": round(time.time() - t0, 1)}
    with open(os.path.join(outdir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    for rule in rlist:
        for obs in olist:
            rs = [r for r in runs if r["rule"] == rule and r["observe"] == obs]
            print(f"SUMMARY {rule:8s} {obs:6s} wrong_accept={sum(r['wrong_accept'] for r in rs)}/{len(rs)} "
                  f"patches={sum(r['n_patches'] for r in rs)} success={sum(r['successes'] for r in rs)}/{6*len(rs)}",
                  flush=True)
    print("GAP87_DONE", round(time.time() - t0, 1), flush=True)
    return out


if __name__ == "__main__":  # pragma: no cover
    import sys
    kw = {}
    for a in sys.argv[1:]:
        k, v = a.split("=", 1)
        kw[k] = float(v) if k == "p" else int(v) if v.isdigit() else v
    experiment(**kw)
