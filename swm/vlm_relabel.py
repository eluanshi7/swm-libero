"""Labels and scoring from the state model's definitions (DESIGN §10.12 task 2, §17; docs/state-model-followups.md
item 7). The images stay as they are — only the answers change, so every saved simulator state is reloaded and judged
by swm/state_model.py (state-model line):

  scene = Scene.from_env(w.env); P = extract(scene)
  old_vocabulary_value(P, scene, atom) → "T" / "F" / "U"       (U: undetermined — boundary band, anomalous item)
  settled(P, scene) → bool                                       (every item not in the hand at rest)

Training (approved rules, 调度 2026-12-06 14:00): undetermined answers are kept in the text but not trained on
(export writes their keys to "loss_mask", vlm_finetune._batch masks the answer word); frames that are not settled are
left out; no "unsure" class. Scoring: the same answers, the undetermined atoms and the non-settled frames excluded.

  python -m swm.vlm_relabel train procs=16            # SWM_VLM_DATA=<data dir> + the data version's flags → labels-sm.jsonl
  python -m swm.vlm_relabel test procs=16             # tier (b) + tier (c) v2 → docs/libero/perception/truth-sm.jsonl
  python -m swm.vlm_relabel score models=a,b test=pro2
"""
from __future__ import annotations

import json
import os
import sys
import time
from typing import Callable, Dict, List

_GL = os.environ.get("MUJOCO_GL")       # robosuite rewrites it on import (cgl on macOS, which has no OpenGL); the
                                        # spawned workers must get the caller's value back (_pool)

from .libero_perception import OUT  # noqa: E402

YES, NO = "yes", "no"


def state_model_judge(pro: bool = True) -> Callable:
    """judge(w, atoms) → ({index: True/False/None}, settled). One Scene per compiled model (cached on the world)."""
    from . import state_model as SM

    def judge(w, atoms):
        sc = getattr(w, "_sm_scene", None)
        if sc is None:
            sc = w._sm_scene = SM.Scene.from_env(w.env)
        P = SM.extract(sc)
        tv = {"T": True, "F": False, "U": None}
        return {i: tv[SM.old_vocabulary_value(P, sc, a)] for i, a in enumerate(atoms)}, bool(SM.settled(P, sc))
    return judge


def answers_from(values: Dict[int, object], fallback: Dict[int, str]) -> tuple:
    """yes/no per question; an undetermined one keeps the old label's word (any word, it is not trained on) and goes
    into the mask. Returns (answers, masked indices)."""
    ans, mask = {}, []
    for i, v in values.items():
        if v is None:
            mask.append(i)
            ans[i] = fallback.get(i) if fallback.get(i) in (YES, NO) else NO
        else:
            ans[i] = YES if v else NO
    return ans, mask


def _pool(procs: int):
    from multiprocessing import get_context
    if _GL is not None:
        os.environ["MUJOCO_GL"] = _GL
    return get_context("spawn").Pool(procs)


# ------------------------------------------------------------------------------ training data


def _train_chunk(args) -> List[dict]:
    states, = args
    import numpy as np
    from . import vlm_data as D
    from .vlm_perception import questions
    atoms = [a for _, a in questions(D.PRO)]
    judge = state_model_judge(bool(D.PRO))
    out, w, key0 = [], None, None
    for st in states:
        key = (st["seed"], st["layout"])
        if key != key0:
            w, key0 = D.world_for(st, render=False), key
        sim = w.env.sim
        sim.data.qpos[:] = np.asarray(st["qpos"])
        sim.data.qvel[:] = np.asarray(st["qvel"])
        sim.forward()
        vals, still = judge(w, atoms)
        out.append({k: st[k] for k in ("seed", "layout", "k", "aug")} |
                   {"values": {str(i): v for i, v in vals.items()}, "settled": still})
    return out


def train(procs: int = 16, eps: int = 0) -> str:
    """labels.jsonl (images, old answers) + states.jsonl (simulator states) → labels-sm.jsonl: the same rows with
    "answers" from the state model, "loss_mask" (question indices) and "settled". eps>0: a trial on every
    (n/eps)-th episode only (→ labels-sm-trial.jsonl)."""
    from . import vlm_data as D
    by_ep: Dict[tuple, list] = {}
    for l in open(os.path.join(D.DATA, "states.jsonl")):
        s = json.loads(l)
        by_ep.setdefault((s["seed"], s["layout"]), []).append(s)
    jobs = [(v,) for _, v in sorted(by_ep.items())]
    if eps:
        jobs = jobs[::max(1, len(jobs) // eps)][:eps]
    t0, judged = time.time(), {}
    with _pool(procs) as pool:
        for part in pool.imap_unordered(_train_chunk, jobs):
            for r in part:
                judged[(r["seed"], r["layout"], r["k"], r["aug"])] = r
    path = os.path.join(D.DATA, "labels-sm-trial.jsonl" if eps else "labels-sm.jsonl")
    n = n_unsettled = n_masked = n_changed = 0
    with open(path, "w") as f:
        for l in open(os.path.join(D.DATA, "labels.jsonl")):
            r = json.loads(l)
            j = judged.get((r["seed"], r["layout"], r["k"], r["aug"]))
            if j is None and eps:
                continue
            old = {int(i): a for i, a in r["answers"].items()}
            ans, mask = answers_from({int(i): v for i, v in j["values"].items()}, old)
            n += 1
            n_unsettled += not j["settled"]
            n_masked += len(mask)
            n_changed += sum(1 for i, a in ans.items() if i not in mask and old.get(i) in (YES, NO) and old[i] != a)
            f.write(json.dumps(r | {"answers_old": r["answers"], "answers": {str(i): a for i, a in ans.items()},
                                    "loss_mask": sorted(mask), "settled": j["settled"]}) + "\n")
    print(f"{n} frames in {time.time() - t0:.0f}s: not settled {n_unsettled} ({100 * n_unsettled / max(1, n):.1f}%), "
          f"masked answers {n_masked}, changed yes/no answers {n_changed} → {path}", flush=True)
    return path


# ------------------------------------------------------------------------------ test sets


def _test_chunk(args) -> List[dict]:
    rows, test = args
    import numpy as np
    from . import libero_perception as LP_
    from .libero_perception import Perceiver
    from .libero_world import LiberoWorld
    from .vlm_data import VIS_BODIES, VIS_RAY_RES, unseen
    from .vlm_perception import questions
    LP_.RAY_RES = VIS_RAY_RES
    atoms = [a for _, a in questions(1)]        # the scored vocabulary: PRO's 45 questions
    judge = state_model_judge(True)
    out, w, key0, per = [], None, None, None
    for r in rows:
        if test == "pro2":
            from . import libero_pro as LP
            if r["kind"] not in LP.KINDS:
                LP.KINDS = tuple(LP.KINDS) + tuple(k for k in ("object", "lan") if k not in LP.KINDS)
            key = (r["kind"], r["task"], r["i"])
            if key != key0:
                task = LP.tasks(r["kind"])[r["task"]]
                w, key0 = LiberoWorld(bddl_path=task["bddl"], pro=True, init=LP.load_init(task["init"])[r["i"]]), key
                per = Perceiver(w)
        else:
            key = (r["seed"], r["layout"])
            if key != key0:
                w, key0 = LiberoWorld(seed=r["seed"], layout=r["layout"]), key
            per = Perceiver(w)
        d = w.env.sim.data
        d.qpos[:] = np.asarray(r["qpos"])
        d.qvel[:] = np.asarray(r["qvel"])
        w.env.sim.forward()
        vals, still = judge(w, atoms)
        vis = _visibility(w, per, VIS_BODIES)  # the same ray-cast visibility the training labels used
        out.append({"test": test, "seed": r["seed"], "k": r["k"], "settled": still, "vis": vis,
                    "unseen": sorted(list(a) for a in atoms if unseen(a, vis)),
                    "true": sorted(list(atoms[i]) for i, v in vals.items() if v is True),
                    "undetermined": sorted(list(atoms[i]) for i, v in vals.items() if v is None)})
    return out


def _visibility(w, per, bodies: Dict[str, str]) -> Dict[str, int]:
    """Ray hits per object over both cameras. A geom counts for the nearest ancestor body that is one of the targets
    (in this scene's naming: LIBERO-PRO renames instances, e.g. wooden_cabinet_1 → yellow_cabinet_1, which the
    Perceiver's owner rule does not know); otherwise for the Perceiver's owner — identical on unrenamed scenes."""
    import numpy as np
    from .vlm_perception import CAMS
    m = w.env.sim.model
    if getattr(per, "_vis_owner", None) is None:
        target = {(w.N(b) if hasattr(w, "N") else b): o for o, b in bodies.items()}
        by_owner = {b: o for o, b in bodies.items()}
        names = [m.body_id2name(i) or "" for i in range(m.nbody)]
        own = []
        for g in range(m.ngeom):
            b, hit = int(m.geom_bodyid[g]), None
            while b > 0 and hit is None:
                hit = target.get(names[b])
                b = int(m.body_parentid[b])
            own.append(hit if hit is not None else by_owner.get(per.geom_owner[g]))
        per._vis_owner = np.array(own, dtype=object)
    vis = {o: 0 for o in bodies}
    for cam in CAMS:
        _, gid = per._raycast(cam)
        for o in per._vis_owner[gid]:
            if o is not None:
                vis[o] += 1
    return vis


def test(procs: int = 16) -> str:
    """Reload every test frame's state (the jobs of vlm_state_analysis.physics) and judge it."""
    by: Dict[tuple, list] = {}
    keys = {(r["seed"], r["layout"], r["k"]) for r in json.load(open(os.path.join(OUT, "frames.json")))["rows"]}
    for s in json.load(open(os.path.join(OUT, "states-v0.json")))["states"]:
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
    path = os.path.join(OUT, "truth-sm.jsonl")
    n = 0
    with _pool(procs) as pool, open(path, "w") as f:
        for part in pool.imap_unordered(_test_chunk, jobs):
            for r in part:
                f.write(json.dumps(r) + "\n")
            n += len(part)
    print(f"{n} test frames judged in {time.time() - t0:.0f}s → {path}", flush=True)
    return path


def score(models: str, test: str = "pro2", truth: str = "") -> dict:
    """All-atom wrong rate against the state model's truth; undetermined atoms, unseen atoms (the cameras do not show
    them: perceptual, counted apart with their own wrong count) and non-settled frames excluded.
    Tier (b) answers of q45 models are scored on the PRO vocabulary as asked (no to_original_vocab here)."""
    from .vlm_perception import TESTS, questions
    atoms = [a for _, a in questions(1)]
    tkey = "b" if test == "" else test
    T = {}
    for l in open(truth or os.path.join(OUT, "truth-sm.jsonl")):
        r = json.loads(l)
        if r["test"] == tkey:
            T[(r["seed"], r["k"])] = r
    res = {}
    for m in models.split(","):
        rows = [json.loads(l) for l in open(os.path.join(OUT, f"{TESTS[test][1]}{m}.jsonl"))]
        n_frames = n_atoms = wrong = unknown = skipped_frames = und = n_unseen = wrong_unseen = 0
        for r in rows:
            t = T.get((r["seed"], r["k"]))
            if t is None or not t["settled"]:
                skipped_frames += 1
                continue
            n_frames += 1
            TRUE, UND = {tuple(a) for a in t["true"]}, {tuple(a) for a in t["undetermined"]}
            UNSEEN = {tuple(a) for a in t.get("unseen", ())}
            ANS, U = {tuple(a) for a in r["true"]}, {tuple(a) for a in r["unknown"]}
            for a in atoms:
                if a in UND:
                    und += 1
                    continue
                if a in UNSEEN:
                    n_unseen += 1
                    wrong_unseen += a not in U and (a in ANS) != (a in TRUE)
                    continue
                n_atoms += 1
                if a in U:
                    unknown += 1
                elif (a in ANS) != (a in TRUE):
                    wrong += 1
        res[m] = {"frames": n_frames, "frames_skipped": skipped_frames, "atoms": n_atoms, "undetermined": und,
                  "wrong": wrong, "unknown": unknown, "wrong_rate": wrong / max(1, n_atoms),
                  "unseen": n_unseen, "wrong_unseen": wrong_unseen}
        print(f"{m:34s} frames {n_frames} (skipped {skipped_frames}) atoms {n_atoms} (undetermined {und}) "
              f"wrong {wrong} ({100 * wrong / max(1, n_atoms):.2f}%) unknown {unknown} | unseen {n_unseen}, "
              f"wrong there {wrong_unseen}")
    return res


if __name__ == "__main__":  # pragma: no cover
    kw = dict(a.split("=", 1) for a in sys.argv[2:])
    kw = {k: int(v) if v.isdigit() else v for k, v in kw.items()}
    {"train": train, "test": test, "score": score}[sys.argv[1]](**kw)
