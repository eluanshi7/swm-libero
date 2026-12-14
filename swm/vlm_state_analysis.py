"""How much of the VLM's remaining error sits on states the symbolic vocabulary cannot label cleanly? (DESIGN §10.12,
input to the two-layer state design, scheduler 2026-12-06.)

For every test frame (tier (b) 330 + tier (c) v2 2,934) the saved simulator state is reloaded and its physical layer
computed; each frame then gets the categories (several may apply):

  boundary   an item's centre within 1.5 cm of the stove-front region's border, a drawer within 1.5 cm of the open /
             closed threshold (q = -0.03), or the knob within 0.1 rad of LIBERO's on threshold (0.5)
  transient  some item not in the hand moves faster than 5 mm/s
  nowhere    some item not in the hand rests on / in nothing of the vocabulary (the labels cannot say where it is)
  grasp      holding() and robosuite's _check_grasp disagree on some item (e.g. a bowl pinched by its rim)
  clean      none of the above

  physics  (L20 or PPU, LIBERO-PRO env for the object kind)   → docs/libero/perception/state-categories.jsonl
  report   (anywhere)                                          → per-category frame shares and model errors

    source ~/swm/env-pro.sh; python -m swm.vlm_state_analysis physics procs=16
    python -m swm.vlm_state_analysis report
"""
from __future__ import annotations

import json
import os
import sys
import time
from typing import Dict, List

from .libero_perception import OUT
from .libero_scene import DRAWERS, ITEMS
from .vlm_data import EDGE, STILL, STOVE_FRONT, _edge_dist, _nowhere

KNOB_ON, DRAWER_OPEN_Q = 0.5, -0.03
CATS = ("boundary", "transient", "nowhere", "grasp")


def _physics(w, atoms, pro: bool) -> dict:
    import numpy as np
    m, d = w.env.sim.model, w.env.sim.data
    items = list(ITEMS)
    cats, why = set(), []
    held = {x for x in ITEMS if w.holding(x)}
    grasped = {x for x in ITEMS if w.grasping(x)}
    for x in items:
        j = m.joint_name2id(w.lib[x] + "_joint0")
        a, k = m.jnt_qposadr[j], m.jnt_dofadr[j]
        if x not in held and _edge_dist(float(d.qpos[a]), float(d.qpos[a + 1])) < EDGE:
            cats.add("boundary"); why.append(f"edge:{x}")
        if x not in held and float(np.linalg.norm(d.qvel[k:k + 3])) > STILL:
            cats.add("transient"); why.append(f"moving:{x}")
    for dr in DRAWERS:
        if abs(w.drawer_q(dr) - DRAWER_OPEN_Q) < EDGE:
            cats.add("boundary"); why.append(f"drawer:{dr}")
    knob = m.jnt_qposadr[m.joint_name2id(w.N("flat_stove_1_button"))]
    if abs(float(d.qpos[knob]) - KNOB_ON) < 0.1:
        cats.add("boundary"); why.append("knob")
    for x in _nowhere([tuple(a) for a in atoms]):
        if x not in held:
            cats.add("nowhere"); why.append(f"nowhere:{x}")
    for x in held ^ grasped:
        cats.add("grasp"); why.append(f"grasp:{x}")
    return {"cats": sorted(cats), "why": why}


def _chunk(args) -> List[dict]:
    rows, test = args
    import numpy as np
    from .libero_world import LiberoWorld
    out, w, key0 = [], None, None
    for r in rows:
        if test == "pro2":
            from . import libero_pro as LP
            if r["kind"] not in LP.KINDS:
                LP.KINDS = tuple(LP.KINDS) + tuple(k for k in ("object", "lan") if k not in LP.KINDS)
            key = (r["kind"], r["task"], r["i"])
            if key != key0:
                task = LP.tasks(r["kind"])[r["task"]]
                w, key0 = LiberoWorld(bddl_path=task["bddl"], pro=True, init=LP.load_init(task["init"])[r["i"]]), key
        else:
            key = (r["seed"], r["layout"])
            if key != key0:
                w, key0 = LiberoWorld(seed=r["seed"], layout=r["layout"]), key
        d = w.env.sim.data
        d.qpos[:] = np.asarray(r["qpos"])
        d.qvel[:] = np.asarray(r["qvel"])
        w.env.sim.forward()
        p = _physics(w, r["atoms"], test == "pro2")
        out.append({"test": test, "seed": r["seed"], "k": r["k"], **p})
    return out


def physics(procs: int = 16) -> str:
    """Reload every test frame's simulator state and categorise it."""
    from multiprocessing import get_context
    jobs = []
    tb = json.load(open(os.path.join(OUT, "states-v0.json")))["states"]
    keys = {(r["seed"], r["layout"], r["k"]) for r in json.load(open(os.path.join(OUT, "frames.json")))["rows"]}
    by: Dict[tuple, list] = {}
    for s in tb:
        if (s["seed"], s["layout"], s["k"]) in keys:
            by.setdefault(("b", s["seed"], s["layout"]), []).append(s)
    pro_keys = {(r["seed"], r["k"]) for r in json.load(open(os.path.join(OUT, "frames-pro2.json")))["rows"]}
    for f in ("pro-states-v0.json", "pro-states-object.json", "pro-states-ext-task.json", "pro-states-ext-swap.json",
              "pro-states-ext-object.json"):
        for s in json.load(open(os.path.join(OUT, f)))["states"]:
            if (s["seed"], s["k"]) in pro_keys:
                by.setdefault(("c", s["kind"], s["task"], s["i"]), []).append(s)
    jobs = [(v, "pro2" if k[0] == "c" else "b") for k, v in sorted(by.items(), key=lambda kv: str(kv[0]))]
    t0 = time.time()
    path = os.path.join(OUT, "state-categories.jsonl")
    with get_context("spawn").Pool(procs) as pool, open(path, "w") as f:
        n = 0
        for part in pool.imap_unordered(_chunk, jobs):
            for r in part:
                f.write(json.dumps(r) + "\n")
            n += len(part)
    print(f"{n} frames categorised in {time.time() - t0:.0f}s → {path}", flush=True)
    return path


def report(models: str = "") -> dict:
    """Share of frames per category, and where each model's wrong answers fall (by predicate)."""
    import collections
    from . import vlm_v2_report as V
    from .libero_perception import grounded_atoms
    cats = {}
    for l in open(os.path.join(OUT, "state-categories.jsonl")):
        r = json.loads(l)
        cats[(r["test"], r["seed"], r["k"])] = r["cats"] or ["clean"]
    for test in ("b", "pro2"):
        c = collections.Counter(x for (t, *_), v in cats.items() if t == test for x in v)
        n = sum(1 for k in cats if k[0] == test)
        print(f"{test}: {n} frames; " + ", ".join(f"{k} {c[k]} ({100 * c[k] / n:.1f}%)" for k in CATS + ("clean",)))
    names = models.split(",") if models else [
        "q35-4b-v2-q45", "q35-4b-v2-nounsure-q45", "q35-4b-v3-q45", "q35-4b-v3-nounsure-q45", "q35-4b-v4-nounsure-q45p",
        "q35-4b-v4-nounsure-s1-q45p", "q35-4b-v4-nounsure-s2-q45p", "q35-4b-v4-nounsure-s3-q45p",
        "q35-4b-v5-nounsure-q45p", "q35-4b-v5-nounsure-s1-q45p", "q35-4b-v5-nounsure-s2-q45p", "q35-4b-v5-nounsure-s3-q45p"]
    out = {}
    for m in names:
        p = os.path.join(OUT, f"pro2-vlm-{m}.jsonl")
        if not os.path.exists(p):
            continue
        by_cat, by_pred, tot = collections.Counter(), collections.Counter(), 0
        for r in map(json.loads, open(p)):
            O, T, U = ({tuple(a) for a in r[k]} for k in ("oracle", "true", "unknown"))
            cs = cats.get(("pro2", r["seed"], r["k"]), ["?"])
            for a in grounded_atoms(pro=True):
                if a[0] == "on" and a[2] == "table" and ("on", a[1], "stove_front") in O:
                    continue
                if a in U or (a in T) == (a in O):
                    continue
                tot += 1
                key = "clean" if cs == ["clean"] else "+".join(cs)
                by_cat[key] += 1
                by_pred[(a[0], "clean" if cs == ["clean"] else "flagged")] += 1
        out[m] = {"wrong": tot, "by_category": dict(by_cat), "by_predicate": {f"{k[0]}/{k[1]}": v for k, v in by_pred.items()}}
        flagged = tot - by_cat["clean"]
        print(f"{m:30s} wrong {tot:4d}: on flagged frames {flagged} ({100 * flagged / max(1, tot):.0f}%) | "
              + ", ".join(f"{k} {v}" for k, v in by_cat.most_common(5)))
    json.dump(out, open(os.path.join(OUT, "state-categories-report.json"), "w"), indent=1)
    return out


if __name__ == "__main__":  # pragma: no cover
    kw = dict(a.split("=", 1) for a in sys.argv[2:])
    kw = {k: int(v) if v.isdigit() else v for k, v in kw.items()}
    {"physics": physics, "report": report}[sys.argv[1]](**kw)
