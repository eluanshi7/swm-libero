"""Confidence re-evaluation (DESIGN §10.12, user-approved 2026-12-07; docs/state-model.md §12.6): the existing models
re-asked with logprobs, p(yes) saved per question; errors split into the dangerous and the safe side (state model's
table), and "undetermined when the confidence is low" tried with thresholds chosen on the validation set only.
No training, no decision changed.

  build_val   v6's validation split (1,003 frames, never trained on) as a test set: frames-val6.json + its truths
              truth-val6-{sm,sb}.jsonl (labels-sm of state model 81d2387 / 8a2789b: values, loss_mask, settled, vis)
  analyse     per model: answers identical to the earlier run?, p(yes) coverage, dangerous / safe error rates, and
              thresholds (separate for the two sides) chosen on val6, applied unchanged to pro2 and tier (b)

    python -m swm.vlm_conf build_val labels_sm=<labels-sm 81d2387> labels_sb=<labels-sm 8a2789b> data=<v6 dir>
    python -m swm.vlm_conf analyse models=a,b truth=sb
"""
from __future__ import annotations

import json
import math
import os
import sys
from typing import Dict, List, Tuple

from .libero_perception import OUT

FOLD = 10                                     # val6 key: k' = 10 k + aug (seed, layout, k' unique)


def build_val(labels_sm: str, labels_sb: str, data: str, val_every: int = 20, seed0: int = 80000) -> None:
    from .vlm_data import unseen
    from .vlm_perception import CAMS, questions
    qs = [a for _, a in questions(1)]
    rows, truths = [], {"sm": [], "sb": []}
    sb = {(r["seed"], r["layout"], r["k"], r["aug"]): r for r in map(json.loads, open(labels_sb))}
    for r in map(json.loads, open(labels_sm)):
        if (r["seed"] - seed0) % val_every:
            continue
        k = r["k"] * FOLD + r["aug"]
        rows.append({"seed": r["seed"], "layout": r["layout"], "k": k, "after": r["after"], "kind": "val6",
                     "oracle": r["oracle"], "pro": True,
                     "images": {c: os.path.join(data, "frames", r["images"][c]) for c in CAMS}})
        for tag, rr in (("sm", r), ("sb", sb[(r["seed"], r["layout"], r["k"], r["aug"])])):
            m = set(rr["loss_mask"])
            truths[tag].append({"test": "val6", "seed": r["seed"], "k": k, "settled": rr["settled"], "vis": rr["vis"],
                                "true": sorted(list(qs[i]) for i in range(len(qs)) if i not in m and rr["answers"][str(i)] == "yes"),
                                "undetermined": sorted(list(qs[i]) for i in m),
                                "unseen": sorted(list(a) for a in qs if unseen(a, rr["vis"]))})
    json.dump({"rows": rows}, open(os.path.join(OUT, "frames-val6.json"), "w"))
    for tag, t in truths.items():
        with open(os.path.join(OUT, f"truth-val6-{tag}.jsonl"), "w") as f:
            for x in t:
                f.write(json.dumps(x) + "\n")
    print(f"val6: {len(rows)} frames → {OUT}/frames-val6.json, truth-val6-sm.jsonl, truth-val6-sb.jsonl")


# ------------------------------------------------------------------------------ analysis

def goals_for(test: str) -> callable:
    """The task goal(s) a frame's errors are judged against (swm.perception_risk.wrong_side): pro2 frames by their
    LIBERO-PRO task (docs/libero/perception/pro-goals.json, dumped from libero_pro.tasks); tier (b) and val6 frames
    belong to no task, so an error counts as dangerous if it is dangerous for any of the 30 PRO goals (worst case)."""
    G = json.load(open(os.path.join(OUT, "pro-goals.json")))
    allg = [[tuple(x) for x in t["goal"]] for k in G for t in G[k]]
    if test == "pro2":
        fr = {(r["seed"], r["k"]): r for r in json.load(open(os.path.join(OUT, "frames-pro2.json")))["rows"]}
        return lambda key: [[tuple(x) for x in G[fr[key]["kind"]][fr[key]["task"]]["goal"]]]
    return lambda key: allg


def atoms_of(model: str, test: str, truth: Dict[tuple, dict]) -> list:
    """(truth, answer, p_yes, dangerous-if-wrong) for every scored atom: settled frames, determined, seen."""
    from .perception_risk import FN, FP, WRONG, wrong_side
    from .vlm_perception import TESTS, questions
    qs = [a for _, a in questions(1)]
    goals = goals_for(test)
    out = []
    for r in map(json.loads, open(os.path.join(OUT, f"{TESTS[test][1]}{model}-q45p-lp.jsonl"))):
        t = truth.get((r["seed"], r["k"]))
        if t is None or not t["settled"]:
            continue
        gs = goals((r["seed"], r["k"]))
        skip = {tuple(a) for a in t["undetermined"]} | {tuple(a) for a in t["unseen"]}
        T, A = {tuple(a) for a in t["true"]}, {tuple(a) for a in r["true"]}
        p = r.get("p_yes", {})
        for i, a in enumerate(qs):
            if a in skip:
                continue
            ans = a in A
            dang = any(wrong_side(a, FP if ans else FN, g)[0] == WRONG for g in gs)
            py = p.get(f"Q{i + 1}")
            out.append((a in T, ans, float("nan") if py is None else py, dang))
    return out


def rates(items, tau_d: float = 0.5, tau_s: float = 0.5) -> dict:
    """An answer is kept (decided) when its confidence max(p, 1-p) reaches the threshold of the side its error would
    fall on: tau_d if answering it wrong would be dangerous, tau_s otherwise. Errors per side among the kept answers;
    coverage = kept / all."""
    n = kept = dang = safe = 0
    for truth, ans, p, dangerous in items:
        n += 1
        conf = max(p, 1 - p) if p == p else 1.0
        if conf < (tau_d if dangerous else tau_s):
            continue
        kept += 1
        if ans != truth:
            dang += dangerous
            safe += not dangerous
    return {"n": n, "coverage": kept / max(1, n), "danger": dang / max(1, n), "safe": safe / max(1, n),
            "n_danger": dang, "n_safe": safe}


GRID = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 0.999, 0.9999]


def analyse(models: str, truth: str = "sb", truth_test: str = "") -> dict:
    """Thresholds from val6 only (GRID × GRID for the two sides = len(GRID)² settings tried, reported), then pro2 / b."""
    def load(test, path):
        return {(r["seed"], r["k"]): r for r in map(json.loads, open(path)) if r["test"] == ("b" if test == "" else test)}
    tv = load("val6", os.path.join(OUT, f"truth-val6-{truth}.jsonl"))
    tt = {t: load(t, truth_test or os.path.join(OUT, "truth-sm.jsonl")) for t in ("pro2", "")}
    res = {}
    for m in models.split(","):
        v = atoms_of(m, "val6", tv)
        grid = {(d, s): rates(v, d, s) for d in GRID for s in GRID}
        base = grid[(0.5, 0.5)]
        picks = {}
        for cov in (0.99, 0.98, 0.95):              # lowest dangerous-side error at a validation coverage >= cov
            ok = [(x["danger"], -x["coverage"], k) for k, x in grid.items() if x["coverage"] >= cov]
            picks[f"cov>={cov}"] = min(ok)[2] if ok else None
        ok = [(-x["coverage"], k) for k, x in grid.items() if x["danger"] <= base["danger"] / 2]
        picks["danger/2"] = min(ok)[1] if ok else None
        out = {"val6": {"base": base, **{n: (k, grid[k]) for n, k in picks.items() if k}}, "settings_tried": len(grid)}
        for t, tr in tt.items():
            items = atoms_of(m, t, tr)
            out[t or "b"] = {"base": rates(items), **{n: (k, rates(items, *k)) for n, k in picks.items() if k},
                             "curve": [(k, rates(items, k, k)) for k in GRID]}
        res[m] = out
    json.dump(res, open(os.path.join(OUT, f"vlm-conf-{truth}.json"), "w"), indent=1)
    return res


def page(res: dict, path: str = "", verdict: str = "", notes: str = "") -> str:
    """One HTML page from analyse()'s result."""
    from . import vlm_report as R
    ops = ("cov>=0.99", "cov>=0.98", "danger/2")
    head = "".join(f"<th colspan='3'>{o}</th>" for o in ops)
    sub = "".join("<th>τ（危险, 安全）</th><th>pro2 覆盖 / 危险 / 安全</th><th>tier b 覆盖 / 危险</th>" for _ in ops)
    body, agg = [], {}
    for m, r in res.items():
        cells = []
        for o in ops:
            if o not in r["pro2"]:
                cells.append("<td>—</td><td>—</td><td>—</td>")
                continue
            k, x = r["pro2"][o]
            y = r["b"][o][1]
            agg.setdefault(o, []).append((x, y))
            cells.append(f"<td>{k[0]}, {k[1]}</td><td>{100 * x['coverage']:.2f}% / {x['n_danger']} / {x['n_safe']}</td>"
                         f"<td>{100 * y['coverage']:.2f}% / {y['n_danger']}</td>")
        b0, v0, t0 = r["pro2"]["base"], r["val6"]["base"], r["b"]["base"]
        agg.setdefault("base", []).append((b0, t0))
        body.append(f"<tr><td class='l'>{m.replace('q35-4b-', '').replace('-nounsure', '')}</td>"
                    f"<td>{v0['n_danger']} / {v0['n_safe']}</td><td>{b0['n_danger']} / {b0['n_safe']}</td>"
                    f"<td>{t0['n_danger']} / {t0['n_safe']}</td>{''.join(cells)}</tr>")
    def tot(o):
        xs = agg.get(o, [])
        return (f"pro2 平均覆盖 {100 * sum(x['coverage'] for x, _ in xs) / max(1, len(xs)):.2f}%，危险侧合计 "
                f"{sum(x['n_danger'] for x, _ in xs)}，安全侧合计 {sum(x['n_safe'] for x, _ in xs)}；tier b 危险侧合计 "
                f"{sum(y['n_danger'] for _, y in xs)}")
    summary = "".join(f"<li><b>{o}</b>：{tot(o)}</li>" for o in ("base",) + ops)
    table = (f"<table class='small'><thead><tr><th class='l' rowspan='2'>模型</th><th rowspan='2'>val6 危险 / 安全</th>"
             f"<th rowspan='2'>pro2 危险 / 安全</th><th rowspan='2'>tier b 危险 / 安全</th>{head}</tr><tr>{sub}</tr></thead>"
             f"<tbody>{''.join(body)}</tbody></table>")
    html = f"""<!doctype html><html lang="zh"><head><meta charset="utf-8"><title>VLM 置信度重评</title><style>{R.CSS}</style></head><body>
<h1>VLM 感知：带置信度的重评（危险侧与安全侧分开；低置信判未定，阈值只在验证集上选）</h1>
<div class="muted">DESIGN §10.12 · 2026-12-07 · 不训练、不改任何已定的决定，只出数据</div>
<div class="card">{verdict}</div>
<h2>合计（{len(res)} 个模型）</h2><div class="card"><ul>{summary}</ul></div>
<h2>逐个模型（错误个数，覆盖率 = 判定的原子 / 计分的原子）</h2><div class="card">{table}</div>
<h2>说明</h2><div class="card">{notes}</div></body></html>"""
    if path:
        open(path, "w").write(html)
        print(f"{path}  {len(html) / 1024:.0f} KB")
    return html


if __name__ == "__main__":  # pragma: no cover
    kw = dict(a.split("=", 1) for a in sys.argv[2:])
    kw = {k: int(v) if v.isdigit() else v for k, v in kw.items()}
    {"build_val": build_val, "analyse": analyse}[sys.argv[1]](**kw)
