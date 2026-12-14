"""Two CPU-only analyses for the review (user-approved 2026-12-06; no training, no new data, no GPU).

ensemble   majority vote over seeds (ties → "no") from the existing answers; wrong rate on tier (c) v2 split into clean /
           flagged frames (state-categories.jsonl). How much of the seed-dependent error on clean frames does voting
           remove?
select     per model: validation loss at steps 150/300/450/600 (train logs) against the wrong rate on clean pro2 frames.
           Could a seed be picked without the test set?
wine       why v5 misses on(wine, stove_front): the 11 positive pro2 frames (pose, distance to the region border, what each
           model answered) against the positives of the v4 and v5 training data. Needs the simulator (L20, env-pro).

    python -m swm.vlm_review ensemble ; python -m swm.vlm_review select
    source ~/swm/env-pro.sh; python -m swm.vlm_review wine     (L20; v4 / v5 data under /path/to/workspace/swm)
"""
from __future__ import annotations

import collections
import json
import math
import os
import re
import sys
from typing import Dict, List

from .libero_perception import OUT, grounded_atoms

GROUPS = {
    "v3": ["q35-4b-v3-nounsure-q45", "q35-4b-v3-nounsure-s1-q45"],
    "v4": [f"q35-4b-v4-nounsure{s}-q45p" for s in ("", "-s1", "-s2", "-s3")],
    "v5": [f"q35-4b-v5-nounsure{s}-q45p" for s in ("", "-s1", "-s2", "-s3")],
}
GROUPS["v4+v5"] = GROUPS["v4"] + GROUPS["v5"]
ATOMS = grounded_atoms(pro=True)
WINE_SF = ("on", "wine", "stove_front")


def _load(m: str) -> Dict[tuple, dict]:
    return {(r["seed"], r["k"]): r for r in map(json.loads, open(os.path.join(OUT, f"pro2-vlm-{m}.jsonl")))}


def _cats() -> Dict[tuple, str]:
    out = {}
    for l in open(os.path.join(OUT, "state-categories.jsonl")):
        r = json.loads(l)
        if r["test"] == "pro2":
            out[(r["seed"], r["k"])] = "clean" if not r["cats"] else "flagged"
    return out


def _score(answers: Dict[tuple, set], oracle: Dict[tuple, set], cats: Dict[tuple, str]) -> Dict[str, float]:
    """Wrong atoms / scored atoms per frame class (PRO vocabulary; on(x, table) in front of the stove not scored)."""
    n, w = collections.Counter(), collections.Counter()
    for key, O in oracle.items():
        T = answers[key]
        c = cats.get(key, "clean")
        for a in ATOMS:
            if a[0] == "on" and a[2] == "table" and ("on", a[1], "stove_front") in O:
                continue
            for part in (c, "all"):
                n[part] += 1
                w[part] += (a in T) != (a in O)
    return {p: w[p] / max(1, n[p]) for p in ("all", "clean", "flagged")} | {f"wrong_{p}": w[p] for p in ("clean", "flagged")}


def ensemble() -> dict:
    cats = _cats()
    res = {}
    for g, ms in GROUPS.items():
        data = [_load(m) for m in ms]
        keys = list(data[0])
        oracle = {k: {tuple(a) for a in data[0][k]["oracle"]} for k in keys}
        singles = []
        for d in data:
            singles.append(_score({k: {tuple(a) for a in d[k]["true"]} for k in keys}, oracle, cats))
        votes = {}
        for k in keys:
            cnt = collections.Counter(tuple(a) for d in data for a in d[k]["true"])
            votes[k] = {a for a, c in cnt.items() if c > len(data) / 2}          # tie -> "no"
        v = _score(votes, oracle, cats)
        res[g] = {"singles": singles, "vote": v}
        print(f"== {g} ({len(ms)} models)")
        for m, s in zip(ms, singles):
            print(f"   {m:28s} all {100 * s['all']:.3f}%  clean {100 * s['clean']:.3f}% ({s['wrong_clean']})  "
                  f"flagged {100 * s['flagged']:.2f}% ({s['wrong_flagged']})")
        print(f"   {'VOTE':28s} all {100 * v['all']:.3f}%  clean {100 * v['clean']:.3f}% ({v['wrong_clean']})  "
              f"flagged {100 * v['flagged']:.2f}% ({v['wrong_flagged']})")
    json.dump(res, open(os.path.join(OUT, "review-ensemble.json"), "w"), indent=1)
    return res


def _val_losses(name: str) -> Dict[int, float]:
    for p in (os.path.expanduser(f"~/swm-artifacts/vlm-ft/{name}/train.log"), f"/tmp/l20_{name}.log"):
        if os.path.exists(p):
            return {int(a): float(b) for a, b in re.findall(r"step (\d+) val_loss ([\d.]+)", open(p).read())}
    return {}


def select() -> dict:
    """Validation loss (in-distribution, 64 frames of the model's own data version) vs clean-frame error on pro2."""
    import numpy as np
    cats = _cats()
    rows = []
    for g in ("v3", "v4", "v5"):
        for m in GROUPS[g]:
            name = m.replace("-q45p", "").replace("-q45", "")
            vl = _val_losses(name)
            d = _load(m)
            oracle = {k: {tuple(a) for a in r["oracle"]} for k, r in d.items()}
            s = _score({k: {tuple(a) for a in r["true"]} for k, r in d.items()}, oracle, cats)
            rows.append({"model": m, "group": g, "val": vl, "clean": s["clean"]})
    print(f"{'model':28s} {'val150':>8s} {'val300':>8s} {'val450':>8s} {'val600':>8s} {'clean err':>10s}")
    for r in rows:
        print(f"{r['model']:28s} " + " ".join(f"{r['val'].get(s, float('nan')):8.4f}" for s in (150, 300, 450, 600))
              + f" {100 * r['clean']:9.3f}%")

    def corr(xs, ys):
        xs, ys = np.asarray(xs), np.asarray(ys)
        rk = lambda a: np.argsort(np.argsort(a))
        return float(np.corrcoef(xs, ys)[0, 1]), float(np.corrcoef(rk(xs), rk(ys))[0, 1])
    out = {}
    for scope, rs in (("v4", [r for r in rows if r["group"] == "v4"]), ("v5", [r for r in rows if r["group"] == "v5"]),
                      ("v4+v5", [r for r in rows if r["group"] in ("v4", "v5")])):
        for st in (150, 300, 450, 600):
            pr, sr = corr([r["val"][st] for r in rs], [r["clean"] for r in rs])
            out[f"{scope}@{st}"] = {"pearson": pr, "spearman": sr, "n": len(rs)}
        print(f"{scope:6s} (n={len(rs)}): " + ", ".join(f"step {st}: r={out[f'{scope}@{st}']['pearson']:+.2f} "
                                                       f"ρ={out[f'{scope}@{st}']['spearman']:+.2f}" for st in (150, 300, 450, 600)))
    json.dump({"rows": rows, "corr": out}, open(os.path.join(OUT, "review-select.json"), "w"), indent=1)
    return out


# ------------------------------------------------------------------------------ wine in front of the stove


def _wine_pose(w) -> dict:
    """The wine bottle's tilt (deg from upright), centre, signed distance to the stove-front border (>0 inside)."""
    from .vlm_data import STOVE_FRONT, _edge_dist
    m, d = w.env.sim.model, w.env.sim.data
    a = m.jnt_qposadr[m.joint_name2id(w.lib["wine"] + "_joint0")]
    qw, qx, qy, qz = (float(v) for v in d.qpos[a + 3:a + 7])
    tilt = math.degrees(math.acos(max(-1.0, min(1.0, 1 - 2 * (qx * qx + qy * qy)))))
    x, y = float(d.qpos[a]), float(d.qpos[a + 1])
    x0, x1, y0, y1 = STOVE_FRONT
    inside = x0 <= x <= x1 and y0 <= y <= y1
    return {"tilt": round(tilt, 1), "xy": [round(x, 3), round(y, 3)],
            "edge": round(_edge_dist(x, y) * (1 if inside else -1), 4), "held": bool(w.holding("wine"))}


def wine(max_train: int = 200) -> dict:
    """Pose of the wine in every pro2 frame where on(wine, stove_front) holds, and in (a sample of) the training
    positives of v4 and v5; plus what each v4 / v5 model answered on the pro2 positives."""
    import numpy as np
    from . import libero_pro as LP
    from .libero_world import LiberoWorld
    res = {"test": [], "train": {}}
    pro = {(r["seed"], r["k"]): r for r in json.load(open(os.path.join(OUT, "frames-pro2.json")))["rows"]}
    pos = [k for k, r in pro.items() if list(WINE_SF) in r["oracle"]]
    states = {}
    for f in ("pro-states-v0.json", "pro-states-object.json", "pro-states-ext-task.json", "pro-states-ext-swap.json",
              "pro-states-ext-object.json"):
        for s in json.load(open(os.path.join(OUT, f)))["states"]:
            states[(s["seed"], s["k"])] = s
    answers = {m: _load(m) for m in GROUPS["v4"] + GROUPS["v5"]}
    w, key0 = None, None
    for k in sorted(pos):
        s = states[k]
        if s["kind"] not in LP.KINDS:
            LP.KINDS = tuple(LP.KINDS) + ("object", "lan")
        wk = (s["kind"], s["task"], s["i"])
        if wk != key0:
            task = LP.tasks(s["kind"])[s["task"]]
            w, key0 = LiberoWorld(bddl_path=task["bddl"], pro=True, init=LP.load_init(task["init"])[s["i"]]), wk
        w.env.sim.data.qpos[:] = np.asarray(s["qpos"])
        w.env.sim.forward()
        said = {m: sorted("_".join(a[0:1] + a[2:]) for a in map(tuple, a_["true"]) if "wine" in a)
                for m, a_ in ((m, answers[m][k]) for m in answers)}
        res["test"].append({"key": list(k), "kind": s["kind"], "task": pro[k]["name"], "after": s["after"],
                            "image": pro[k]["images"]["agentview"], **_wine_pose(w), "said": said})
    from libero.libero import get_libero_path
    path = os.path.join(get_libero_path("bddl_files"), "libero_goal", "push_the_plate_to_the_front_of_the_stove.bddl")
    for v in ("v4", "v5"):
        base = f"/path/to/workspace/swm/vlm-data-{v}"
        labels = [json.loads(l) for l in open(f"{base}/labels.jsonl")]
        st = {(r["seed"], r["k"], r["aug"]): r for r in map(json.loads, open(f"{base}/states.jsonl"))}
        P = [r for r in labels if list(WINE_SF) in r["oracle"]]
        rng = np.random.RandomState(0)
        sample = [P[i] for i in rng.choice(len(P), min(max_train, len(P)), replace=False)]
        out = []
        w = None
        for r in sorted(sample, key=lambda r: r["seed"]):
            if v == "v5":
                os.environ["SWM_VLM_V5"] = "1"
            from . import vlm_data as D
            D._SCALES.clear()
            D._SCALES.update(D.item_scales(r["seed"]))
            if w is None or w.seed_ != r["seed"]:
                D._install_scaling()
                w = LiberoWorld(bddl_path=path, seed=r["seed"], layout=r["layout"], pro=True)
                w.seed_ = r["seed"]
            s = st[(r["seed"], r["k"], r["aug"])]
            w.env.sim.data.qpos[:] = np.asarray(s["qpos"])
            w.env.sim.forward()
            out.append({"seed": r["seed"], "aug": r["aug"], "layout": r["layout"], **_wine_pose(w)})
        res["train"][v] = {"positives": len(P), "sampled": len(out), "rows": out}
    json.dump(res, open(os.path.join(OUT, "review-wine.json"), "w"), indent=1)

    def summ(rows):
        t = np.array([r["tilt"] for r in rows]); e = np.array([r["edge"] for r in rows])
        return (f"n={len(rows)} upright(<15°) {np.mean(t < 15):.0%} lying(>45°) {np.mean(t > 45):.0%} | "
                f"edge (m, >0 inside) median {np.median(e):+.3f} [p10 {np.percentile(e, 10):+.3f}, p90 {np.percentile(e, 90):+.3f}]")
    print("pro2 positives:", summ(res["test"]))
    for r in res["test"]:
        print("   ", r["key"], r["task"][:30], r["after"][:28], "tilt", r["tilt"], "edge", r["edge"],
              "| v4:", ",".join(str(len(r["said"][m])) for m in GROUPS["v4"]), "| v5 says:", r["said"][GROUPS["v5"][0]])
    for v in ("v4", "v5"):
        print(f"train {v} positives ({res['train'][v]['positives']}):", summ(res["train"][v]["rows"]),
              "| knocked-over copies", sum(r["aug"] == 9 for r in res["train"][v]["rows"]))
    return res


if __name__ == "__main__":  # pragma: no cover
    kw = dict(a.split("=", 1) for a in sys.argv[2:])
    kw = {k: int(v) if v.isdigit() else v for k, v in kw.items()}
    {"ensemble": ensemble, "select": select, "wine": wine}[sys.argv[1]](**kw)
