"""SAM3 (HF server) vs ray-cast point-cloud consistency + 1-episode closed-loop smoke (DESIGN §18.13).

  SWM_SAM3_SOCK=/tmp/swm-sam3-0.sock python -m swm.sam3_check
"""
from __future__ import annotations

import os

import numpy as np

from . import pc_geom as G


def _centroids(C):
    out = {}
    for x in ("bowl", "cheese", "wine", "plate"):
        e = G.item_of(C, x)
        if e is not None:
            out[x] = (e["c_xy"], e["bottom_z"])
    return out


def run(n_worlds: int = 3) -> dict:
    os.environ.setdefault("SWM_STATE_MODEL", "1")
    os.environ.setdefault("SWM_LIBERO_ASSIST", "0")
    os.environ.setdefault("SWM_SAM3_SOCK", "/tmp/swm-sam3-0.sock")
    from . import libero_pro as LP
    from . import libero_seg as LS
    from .hybrid_observer import HybridObserver
    from .libero_executor import LiberoRouterWorld
    from .libero_scene import SM_OBJECTS, statics
    from .libero_world import LiberoWorld
    from .longhorizon import Planner
    from .prior_domain import PriorDomain
    from .state import SymbolicState
    from .state_model import compile_goal

    cli = LS._client()
    rows = []
    for kind, seed in (("orig", 0), ("orig", 1), ("swap", 0))[:n_worlds]:
        t = next(t for t in LP.tasks(kind) if t["name"] == "put_the_bowl_on_the_plate")
        init = None if kind == "orig" else LP.load_init(t["init"])[seed]
        w = LiberoWorld(bddl_path=t["bddl"], seed=seed, layout=(kind == "orig"), pro=True, render=True, init=init)
        w.static_facts = statics(pro=True, prior="generic", sm=True)
        C_ray = G.ray_clouds(w)
        imgs = [LS.render_rgbd(w.env.sim, cam, LS.SEG_RES)[0] for cam in LS.CAMS]
        prompts = sorted({p for ps in LS.PHRASES.values() for p in ps})
        dets = cli.segment(imgs, prompts)
        C_sam = G.sam3_clouds(w)
        cr, cs = _centroids(C_ray), _centroids(C_sam)
        errs = {x: round(float(np.linalg.norm(cr[x][0] - cs[x][0]) * 100), 2) for x in cr if x in cs}
        ious = {}
        for o, body in LS.KEYS.items():
            if o not in ("bowl", "cheese", "plate"):
                continue
            best = None
            for p, dd in zip(LS.PHRASES[o], dets[0]):
                pass
            best_d = None
            for p in LS.PHRASES[o]:
                if p in dets[0] and dets[0][p]:
                    cand = dets[0][p][0][2]
                    best_d = cand if best_d is None else (best_d | cand)
            if best_d is not None:
                ious[o] = round(float(best_d.sum()), 0)
        kb = PriorDomain(state_model=True)
        goal = [tuple(g) for g in compile_goal(t["goal"])]
        obs = HybridObserver(w, SM_OBJECTS)
        base = obs(w, atoms=sorted({("at", "bowl", "stove_cook"), ("centered", "bowl", "plate"),
                                    ("in_sweep", "bowl", "top_drawer")}))
        with_ray = {a: base.value(a) for a in base.relations | base.unknown}
        G.ray_clouds, orig_fn = G.ray_clouds, G.ray_clouds
        orig_ray = G.ray_clouds
        G.ray_clouds = lambda _w: C_sam
        obs2 = HybridObserver(w, SM_OBJECTS)
        base2 = obs2(w, atoms=sorted(base.relations | base.unknown))
        G.ray_clouds = orig_ray
        with_sam = {a: base2.value(a) for a in base2.relations | base2.unknown}
        agree = {str(k): (with_ray[k], with_sam[k]) for k in with_ray}
        rows.append({"kind": kind, "seed": seed, "centroid_err_cm": errs, "sam_mask_px": ious,
                     "server_ms": round(cli.ms, 1), "pred_agree": agree})
        print("CONSIST", kind, seed, "err_cm=", errs, "agree=", agree, flush=True)

    # 1-episode closed-loop smoke with SAM3 point clouds
    orig_ray = G.ray_clouds
    G.ray_clouds = lambda _w: G.sam3_clouds(_w)
    try:
        t = next(t for t in LP.tasks("orig") if t["name"] == "put_the_bowl_on_the_plate")
        w = LiberoWorld(bddl_path=t["bddl"], seed=42, layout=True, pro=True, render=True)
        w.static_facts = statics(pro=True, prior="generic", sm=True)
        kb = PriorDomain(state_model=True)
        goal = [tuple(g) for g in compile_goal(t["goal"])]
        vlm = HybridObserver(w, SM_OBJECTS)
        obs_fn = lambda: kb.derive(LP._vlm_observe(w, vlm, goal, SM_OBJECTS), SM_OBJECTS)
        rw = LiberoRouterWorld(w, obs_fn, kb=kb, objects=SM_OBJECTS, goal=goal)
        plan = Planner(kb, SM_OBJECTS)(SymbolicState(obs_fn().relations), goal) or []
        for a, ar in plan:
            rw.execute(obs_fn(), a, ar)
        smoke_ok = bool(w.wrapper.check_success())
    finally:
        G.ray_clouds = orig_ray
    print(f"SAM3_CHECK_DONE closed_loop_success={smoke_ok}", flush=True)
    return {"rows": rows, "closed_loop_success": smoke_ok}


if __name__ == "__main__":  # pragma: no cover
    import json
    print(json.dumps(run(), ensure_ascii=False, indent=1))
