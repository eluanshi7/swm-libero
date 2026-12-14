"""Does this code tree still produce the labels a dataset was made with? For a sample of saved states, rebuild the
world, recompute the simulator relations (collect time), visibility, drawer / knob joints and the answers (render
time), and compare with states.jsonl / labels.jsonl bit for bit. Run before switching the geometry-line files
(tools/vlm_runtime.sh) or anything they depend on.

    SWM_VLM_PRO=1 SWM_VLM_V3=1 SWM_VLM_V4=1 SWM_VLM_V6=1 SWM_VLM_SEED0=80000 SWM_VLM_DATA=<dir> \
        python -m swm.vlm_repro check eps=6
"""
from __future__ import annotations

import json
import os
import sys


def check(eps: int = 6) -> dict:
    import mujoco  # noqa: F401 — before robosuite (MUJOCO_GL on macOS)
    import numpy as np
    from . import libero_perception as LP
    from . import vlm_data as D
    from .libero_perception import Perceiver
    from .libero_pro import _drawers_explicit
    from .libero_scene import PRO_OBJECTS, statics
    from .prior_domain import PriorDomain
    LP.RAY_RES = D.VIS_RAY_RES
    lab = {(r["seed"], r["layout"], r["k"], r["aug"]): r for r in map(json.loads, open(os.path.join(D.DATA, "labels.jsonl")))}
    by: dict = {}
    for l in open(os.path.join(D.DATA, "states.jsonl")):
        s = json.loads(l)
        by.setdefault((s["seed"], s["layout"]), []).append(s)
    keys = sorted(by)[::max(1, len(by) // eps)][:eps]
    kb = PriorDomain()
    res = {"frames": 0, "atoms_differ": 0, "vis_differ": 0, "joints_differ": 0, "answers_differ": 0, "examples": []}
    for key in keys:
        w = D.world_for(by[key][0], render=False)
        w.static_facts = statics(pro=True, prior="generic")     # as ProVocabEpisode at collect time
        per = Perceiver(w)
        sim, m = w.env.sim, w.env.sim.model
        for st in by[key]:
            sim.data.qpos[:] = np.asarray(st["qpos"])
            sim.data.qvel[:] = np.asarray(st["qvel"])
            sim.forward()
            w.env._post_process()
            sim.forward()
            atoms = sorted(list(a) for a in kb.derive(_drawers_explicit(w), PRO_OBJECTS).relations if a[0] in D.SHOWN)
            clouds = per.clouds()
            vis = {o: int(len(clouds.get(b, ()))) for o, b in D.VIS_BODIES.items()}
            dq = {d: float(sim.data.qpos[int(m.jnt_qposadr[D._drawer_joint(m, d)])]) for d in D.DRAWERS}
            kq = float(sim.data.qpos[D._qadr(m, "flat_stove_1_button")])
            r = lab[(st["seed"], st["layout"], st["k"], st["aug"])]
            ans = {str(k): v for k, v in D.labels(st["atoms"], vis, dq, kq).items()}
            res["frames"] += 1
            bad = []
            if atoms != st["atoms"]:
                res["atoms_differ"] += 1; bad.append("atoms")
            if vis != r["vis"]:
                res["vis_differ"] += 1; bad.append("vis")
            if dq != r["drawer_q"] or kq != r["knob_q"]:
                res["joints_differ"] += 1; bad.append("joints")
            if ans != r["answers"]:
                res["answers_differ"] += 1; bad.append("answers")
            if bad and len(res["examples"]) < 5:
                res["examples"].append({"key": [st["seed"], st["layout"], st["k"], st["aug"]], "differ": bad})
    print(json.dumps(res))
    return res


if __name__ == "__main__":  # pragma: no cover
    kw = dict(a.split("=", 1) for a in sys.argv[2:])
    kw = {k: int(v) if v.isdigit() else v for k, v in kw.items()}
    {"check": check}[sys.argv[1]](**kw)
