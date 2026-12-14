"""E-PHY-1 / E-PHY-2: inject offline-KG / 35B-proposed rules and macros into the LIBERO physical loop.

Offline dry-run (Windows CPU, no MuJoCo):
    python -m swm.libero_kg_phy dry_run=1
On the 4090 rental (LIBERO + vLLM + SAM3 up):
    SWM_LIBERO_PRO_DATA=/path/to/libero-pro-data python -m swm.libero_kg_phy dry_run=0 n=5 procs=6
"""
from __future__ import annotations

import json
import os
import time
from typing import Dict, List, Optional

from .libero_evolve import evolved_kb
from .libero_kg import build_kg as build_libero_kg, validate_coverage
from .macros import Macro, compile_macro, expand, install_macro
from .prior_domain import Invented, L, PriorDomain
from .repair import astar_plan
from .semantic_eval import compile_invention
from .state import SymbolicState

# 35B's manual+KG proposal for LIBERO scene A (matches L1_drawer_sweep_block)
L1_PROPOSAL = {
    "derived": "blocked_if_open", "rel": "open_blocks", "pred": "open", "when_true": True,
    "ctx_types": ["thing"], "var_types": ["item", "thing"], "guard": "in_sweep",
    "add_pre_to": "pick_on", "facts": [["open_blocks", "top_drawer", "bowl", "table"]],
    "reason": "手册+本体 L1：上层抽屉打开且碗在手掌碰撞区时阻挡抓取",
}

STOW_MACRO = {
    "name": "stow_and_close",
    "params": [("?h", "hand"), ("?x", "item"), ("?s", "thing"), ("?d", "thing")],
    "body": [("open", {"?h": "?h", "?x": "?d"}), ("pick_on", {"?h": "?h", "?x": "?x", "?s": "?s"}),
             ("place_in", {"?h": "?h", "?x": "?x", "?d": "?d"}), ("close", {"?h": "?h", "?x": "?d"})],
}


def _mini_objs() -> dict:
    return {"left": "hand", "right": "hand", "bowl": "item", "top_drawer": "fixture", "table": "fixture"}


def _mini_statics() -> set:
    reach = {("in_reach", h, o) for h in ("left", "right") for o in ("bowl", "top_drawer", "table")}
    return reach | {("graspable", "bowl"), ("surface", "table"), ("openable", "top_drawer"),
                    ("containable", "top_drawer"), ("can_place", "bowl", "table"),
                    ("can_place", "bowl", "top_drawer"), ("fits_open", "bowl", "top_drawer")}


def _libero_scene_case() -> dict:
    dom = PriorDomain(state_model=True)
    objs = _mini_objs()
    blocked = dom.derive(SymbolicState(frozenset(_mini_statics() | {("open", "top_drawer"), ("on", "bowl", "table"),
                                                                    ("in_sweep", "bowl", "top_drawer")})), objs)
    return {"dom": dom, "objs": objs, "blocked": blocked,
            "goal": [("in", "bowl", "top_drawer"), ("closed_strict", "top_drawer")],
            "action": "pick_on", "blocked_args": ("right", "bowl", "table")}


def build_kg_kb(proposal: Optional[dict] = None) -> PriorDomain:
    """Compile the manual+KG-proposed L1 rule into a fresh LIBERO PriorDomain."""
    case = _libero_scene_case()
    kb, msg = compile_invention(proposal or L1_PROPOSAL, case)
    if kb is None:
        raise ValueError(f"KG proposal rejected by symbolic gate: {msg}")
    return kb


def build_macro_kb(base: Optional[PriorDomain] = None) -> PriorDomain:
    kb = base or evolved_kb()
    m = compile_macro(STOW_MACRO["name"], STOW_MACRO["params"], STOW_MACRO["body"], kb,
                      derived=("hand_free", "capped", "accessible", "accessible_for", "at_any", "located"))
    install_macro(kb, m)
    return kb


def _scene_state(kb: PriorDomain) -> SymbolicState:
    return kb.derive(SymbolicState(frozenset(_mini_statics() |
                                            {("open", "top_drawer"), ("on", "bowl", "table"),
                                             ("in_sweep", "bowl", "top_drawer")})), _mini_objs())


def dry_run() -> dict:
    cov_errs = validate_coverage(build_libero_kg())
    kbs = {"prior": PriorDomain(state_model=True), "kg_proposed": build_kg_kb(),
           "evolved": evolved_kb(), "macro": build_macro_kb()}
    goal = [("in", "bowl", "top_drawer"), ("closed_strict", "top_drawer")]
    objs = _mini_objs()
    summary = {}
    for name, kb in kbs.items():
        pddl_dom = kb.pddl()
        plan, _ = astar_plan(kb, objs, _scene_state(kb), goal)
        first_action = plan[0][0] if plan else None
        if name in ("kg_proposed", "evolved") and first_action != "close":
            raise AssertionError(f"{name} did not close the open drawer before grasping: {plan}")
        if name == "prior" and first_action != "pick_on":
            raise AssertionError(f"prior should attempt naive grasp first: {plan}")
        if plan is None:
            raise AssertionError(f"{name} failed to plan in dry_run")
        summary[name] = {"n_actions": len(pddl_dom.rules), "plan_len": len(plan),
                         "plan": [(a, list(args)) for a, args in plan]}
    if cov_errs:
        raise AssertionError(f"LIBERO KG coverage errors: {cov_errs}")
    return {"ok": True, "arms": summary}


def _phy_episode(args):
    kind, arm, i = args
    from . import libero_pro as LP
    from .hybrid_observer import HybridObserver
    from .libero_scene import SM_OBJECTS, statics
    from .libero_world import LiberoWorld
    from .longhorizon import Planner
    from .state import SymbolicState
    from .state_model import compile_goal

    if kind == "orig":
        world = LiberoWorld(seed=300 + i, layout=False, render=True, pro=True)
        world.static_facts = statics(pro=True, prior="generic", sm=True)
        goal = [tuple(g) for g in compile_goal([("in", "bowl", "top_drawer")])]
    else:
        task = next(t for t in LP.tasks(kind) if t["name"] == "open_the_top_drawer_and_put_the_bowl_inside")
        world = LiberoWorld(bddl_path=task["bddl"], pro=True, render=True, init=LP.load_init(task["init"])[i])
        world.static_facts = statics(pro=True, prior="generic", sm=True)
        goal = [tuple(g) for g in compile_goal(task["goal"])]
    kb = {"prior": lambda: PriorDomain(state_model=True), "kg_proposed": build_kg_kb,
          "evolved": evolved_kb, "macro": build_macro_kb}[arm]()
    vlm = HybridObserver(world, SM_OBJECTS)
    obs_fn = lambda: kb.derive(LP._vlm_observe(world, vlm, goal, SM_OBJECTS), SM_OBJECTS)
    from .libero_executor import LiberoRouterWorld
    rw = LiberoRouterWorld(world, obs_fn, kb=kb, objects=SM_OBJECTS, goal=goal)
    plan = Planner(kb, SM_OBJECTS)(SymbolicState(obs_fn().relations), goal) or []
    # Expand installed macros back into primitive steps with per-step contract checks
    m_obj = compile_macro(STOW_MACRO["name"], STOW_MACRO["params"], STOW_MACRO["body"], kb,
                          derived=("hand_free", "capped", "accessible", "accessible_for", "at_any", "located")) \
        if arm == "macro" else None
    macro_map = {m_obj.name: m_obj} if m_obj else {}
    exec_plan = expand(plan, macro_map)
    fails = 0
    for a, ar in exec_plan:
        _, ok = rw.execute(obs_fn(), a, ar)
        fails += int(not ok)
    return {"kind": kind, "arm": arm, "i": i, "success": bool(world.wrapper.check_success()),
            "no_plan": not plan, "plan_len": len(plan), "expanded_len": len(exec_plan),
            "fails": fails, "control_steps": world.steps,
            "first_plan": [(a, list(ar)) for a, ar in plan]}


def run_phy(kinds: str = "orig,swap,task", n: int = 5, procs: int = 6,
            outdir: str = "outputs/experiments/libero-gap-87") -> dict:
    os.environ.setdefault("SWM_STATE_MODEL", "1")
    os.environ.setdefault("SWM_LIBERO_ASSIST", "0")
    from multiprocessing import get_context

    arms = ("prior", "kg_proposed", "evolved", "macro")
    jobs = [(k, arm, i) for k in kinds.split(",") for arm in arms for i in range(n)]
    t0 = time.time()
    rows = []
    os.makedirs(outdir, exist_ok=True)
    ckpt = os.path.join(outdir, "runs-kg-phy.jsonl")
    with open(ckpt, "a", encoding="utf-8") as f, get_context("spawn").Pool(procs) as pool:
        for r in pool.imap_unordered(_phy_episode, jobs):
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
            rows.append(r)
    out = {"rows": rows, "seconds": round(time.time() - t0, 1)}
    with open(os.path.join(outdir, "runs-kg-phy.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    for arm in arms:
        rs = [r for r in rows if r["arm"] == arm]
        print(f"PHY {arm:12s} success={sum(r['success'] for r in rs)}/{len(rs)} fails={sum(r['fails'] for r in rs)}",
              flush=True)
    print("PHY_DONE", round(time.time() - t0, 1), flush=True)
    return out


def main() -> int:
    import sys
    os.environ.setdefault("SWM_STATE_MODEL", "1")
    os.environ.setdefault("SWM_LIBERO_ASSIST", "0")
    kw = {k: (int(v) if v.isdigit() else v) for k, v in (a.split("=", 1) for a in sys.argv[1:])}
    if kw.pop("dry_run", "1") in (1, "1", True):
        res = dry_run()
        print("KG_PHY_DRY_RUN_OK " + json.dumps(res, ensure_ascii=False))
        return 0
    run_phy(**kw)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
