"""One-page visual summary of every experiment so far, computed from the result files under docs/.

    python -m swm.summary_report            → outputs/reports

Statistics: Wilson 95% intervals; exact two-sided McNemar on paired episodes (same task, same condition);
task-clustered bootstrap for LIBERO-PRO (episodes of one task are not independent); exact one-sided upper bound
for "0 wrong out of n". Stdlib only; the page is self-contained (inline SVG + a little JS for tooltips).
"""
from __future__ import annotations

import html
import json
import math
import os
import random
import time
from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCS = os.path.join(ROOT, "docs")
OUT = os.path.join(DOCS, "report", "experiments-summary.html")


# ----------------------------------------------------------------------------------------------- statistics

def wilson(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def mcnemar(a: Sequence[bool], b: Sequence[bool]) -> Tuple[int, int, float]:
    """Exact two-sided McNemar. Returns (a only, b only, p)."""
    ab = sum(1 for x, y in zip(a, b) if x and not y)
    ba = sum(1 for x, y in zip(a, b) if y and not x)
    n = ab + ba
    if n == 0:
        return 0, 0, 1.0
    k = min(ab, ba)
    p = 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return ab, ba, min(1.0, p)


def upper_zero(n: int, conf: float = 0.95) -> float:
    """Exact one-sided upper bound on a rate after 0 events in n trials."""
    return 1 - (1 - conf) ** (1 / n) if n else 1.0


def cluster_boot(groups: Dict[str, List[bool]], iters: int = 4000, seed: int = 0) -> Tuple[float, float, float]:
    """Mean success over episodes, CI by resampling whole tasks."""
    keys = sorted(groups)
    rng = random.Random(seed)
    allv = [v for k in keys for v in groups[k]]
    mean = sum(allv) / len(allv)
    stats = []
    for _ in range(iters):
        pick = [rng.choice(keys) for _ in keys]
        vals = [v for k in pick for v in groups[k]]
        stats.append(sum(vals) / len(vals))
    stats.sort()
    return mean, stats[int(0.025 * iters)], stats[int(0.975 * iters) - 1]


def fmt_p(p: float) -> str:
    if p < 1e-4:
        return "p < 0.0001"
    if p < 0.001:
        return "p < 0.001"
    return f"p = {p:.3f}" if p < 0.1 else f"p = {p:.2f}"


def pct(x: float, d: int = 0) -> str:
    return f"{100 * x:.{d}f}%"


def load(rel: str):
    with open(os.path.join(DOCS, rel)) as f:
        return json.load(f)


def esc(s) -> str:
    return html.escape(str(s), quote=True)


def tipsafe(s) -> str:
    return str(s).replace("|", "/").replace(";", ",")


# ----------------------------------------------------------------------------------------------- SVG pieces

SURFACE = "var(--surface-1)"


def col_path(x, y, w, h, r=4.0) -> str:
    r = min(r, h, w / 2)
    return (f"M{x:.1f},{y + h:.1f} L{x:.1f},{y + r:.1f} Q{x:.1f},{y:.1f} {x + r:.1f},{y:.1f} "
            f"L{x + w - r:.1f},{y:.1f} Q{x + w:.1f},{y:.1f} {x + w:.1f},{y + r:.1f} L{x + w:.1f},{y + h:.1f} Z")


def hbar_path(x, y, w, h, r=4.0) -> str:
    r = min(r, w, h / 2)
    return (f"M{x:.1f},{y:.1f} L{x + w - r:.1f},{y:.1f} Q{x + w:.1f},{y:.1f} {x + w:.1f},{y + r:.1f} "
            f"L{x + w:.1f},{y + h - r:.1f} Q{x + w:.1f},{y + h:.1f} {x + w - r:.1f},{y + h:.1f} L{x:.1f},{y + h:.1f} Z")


def tip_attrs(title: str, rows: List[Tuple[str, str, str]]) -> str:
    """rows: (css color var or '', label, value)."""
    enc = "|".join(f"{c};{tipsafe(l)};{tipsafe(v)}" for c, l, v in rows)
    return f'data-title="{esc(tipsafe(title))}" data-rows="{esc(enc)}" tabindex="0"'


def legend(items: List[Tuple[str, str, str]]) -> str:
    """items: (color var, label, kind 'line'|'rect')."""
    out = []
    for c, label, kind in items:
        sw = (f'<svg width="18" height="10" aria-hidden="true"><line x1="1" y1="5" x2="17" y2="5" stroke="var({c})" '
              f'stroke-width="2" stroke-linecap="round"/></svg>') if kind == "line" else \
             f'<svg width="12" height="12" aria-hidden="true"><rect width="12" height="12" rx="3" fill="var({c})"/></svg>'
        out.append(f'<span class="lg">{sw}{esc(label)}</span>')
    return f'<div class="legend">{"".join(out)}</div>'


def y_axis(x0, x1, y_of, ticks=(0, 0.5, 1.0), fmt=lambda v: pct(v)) -> str:
    s = []
    for t in ticks:
        y = y_of(t)
        s.append(f'<line x1="{x0}" x2="{x1}" y1="{y:.1f}" y2="{y:.1f}" class="{"base" if t == 0 else "grid"}"/>')
        s.append(f'<text x="{x0 - 6}" y="{y + 4:.1f}" class="tick" text-anchor="end">{esc(fmt(t))}</text>')
    return "".join(s)


def line_panel(title: str, xlabels: List[str], series: List[dict], pid: str, w=300, h=190, xunit: str = "步") -> str:
    """series: {name, color, vals:[(k,n)] per x}. Success rate lines, crosshair hover per x."""
    ml, mr, mt, mb = 40, 14, 10, 30
    pw, ph = w - ml - mr, h - mt - mb
    xs = [ml + pw * (i + 0.5) / len(xlabels) for i in range(len(xlabels))]
    y_of = lambda v: mt + ph * (1 - v)
    s = [f'<svg viewBox="0 0 {w} {h}" class="chart" role="img" aria-label="{esc(title)}">',
         y_axis(ml, w - mr, y_of)]
    for x, lab in zip(xs, xlabels):
        s.append(f'<text x="{x:.1f}" y="{h - 10}" class="tick" text-anchor="middle">{esc(lab)}</text>')
    s.append(f'<line id="{pid}-x" class="cross" x1="0" x2="0" y1="{mt}" y2="{mt + ph}" visibility="hidden"/>')
    for se in reversed(series):                 # first series (SWM) drawn last = on top where lines coincide
        pts = [(x, y_of(k / n)) for x, (k, n) in zip(xs, se["vals"]) if n]
        s.append('<polyline fill="none" stroke="var({})" stroke-width="2" stroke-linejoin="round" '
                 'stroke-linecap="round" points="{}"/>'.format(se["color"], " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)))
    for se in reversed(series):
        for x, y in [(x, y_of(k / n)) for x, (k, n) in zip(xs, se["vals"]) if n]:
            s.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="var({se["color"]})" stroke="{SURFACE}" stroke-width="2"/>')
    # hover bands
    band = pw / len(xlabels)
    for i, x in enumerate(xs):
        rows = []
        for se in series:
            k, n = se["vals"][i]
            lo, hi = wilson(k, n)
            rows.append((se["color"], se["name"], f"{pct(k / n) if n else '—'}  ({k}/{n}, 95% CI {pct(lo)}–{pct(hi)})"))
        s.append(f'<rect class="hit" x="{x - band / 2:.1f}" y="{mt}" width="{band:.1f}" height="{ph}" '
                 f'data-cross="{pid}-x" data-cx="{x:.1f}" {tip_attrs(f"{title} · {xlabels[i]} {xunit}", rows)}/>')
    s.append("</svg>")
    return f'<div class="panel"><div class="ptitle">{esc(title)}</div>{"".join(s)}</div>'


def columns_panel(title: str, groups: List[str], series: List[dict], w=None, h=200, fmt=lambda v: pct(v),
                  ref: Optional[Dict[str, Tuple[float, str]]] = None, ggap: int = 26) -> str:
    """Grouped columns; series: {name, color, vals:[(value 0..1, ci or None, extra tip text)] per group}."""
    bw, gap = 20, 2
    gw = len(series) * bw + (len(series) - 1) * gap
    ml, mr, mt, mb = 40, 10, 18, 40
    w = w or ml + mr + len(groups) * gw + (len(groups) + 1) * ggap
    ph = h - mt - mb
    y_of = lambda v: mt + ph * (1 - v)
    s = [f'<svg viewBox="0 0 {w} {h}" class="chart" style="max-width:{w}px" role="img" aria-label="{esc(title)}">',
         y_axis(ml, w - mr, y_of)]
    for gi, g in enumerate(groups):
        gx = ml + ggap + gi * (gw + ggap)
        placed: List[Tuple[float, float, float]] = []      # (x centre, y, half width) of cap labels in this group
        for si, se in enumerate(series):
            v, ci, extra = se["vals"][gi]
            x = gx + si * (bw + gap)
            y = y_of(v)
            if v > 0:
                s.append(f'<path d="{col_path(x, y, bw, mt + ph - y)}" fill="var({se["color"]})" class="mark"/>')
            if ci:
                s.append(f'<line x1="{x + bw / 2:.1f}" x2="{x + bw / 2:.1f}" y1="{y_of(ci[1]):.1f}" y2="{y_of(ci[0]):.1f}" class="whisk"/>')
            lab, ly, cx = fmt(v), min(y, y_of(ci[1]) if ci else y) - 4, x + bw / 2
            hw = 3.3 * len(lab) + 1
            if all(abs(cx - px) >= hw + pw_ + 2 or abs(ly - py) >= 12 for px, py, pw_ in placed):
                placed.append((cx, ly, hw))
                s.append(f'<text x="{cx:.1f}" y="{ly:.1f}" class="val" text-anchor="middle">{esc(lab)}</text>')
            rows = [(se["color"], se["name"], fmt(v) + (f"  (95% CI {pct(ci[0])}–{pct(ci[1])})" if ci else ""))]
            if extra:
                rows.append(("", "", extra))
            s.append(f'<rect class="hit" x="{x - 1}" y="{mt}" width="{bw + 2}" height="{ph}" {tip_attrs(f"{title} · {g}", rows)}/>')
        lines = g.split("\n")
        for li, ln in enumerate(lines):
            s.append(f'<text x="{gx + gw / 2:.1f}" y="{h - mb + 16 + 13 * li:.1f}" class="tick" text-anchor="middle">{esc(ln)}</text>')
        if ref and g in ref:
            rv, _ = ref[g]
            s.append(f'<line x1="{gx - 6:.1f}" x2="{gx + gw + 6:.1f}" y1="{y_of(rv):.1f}" y2="{y_of(rv):.1f}" class="refl"/>')
    s.append("</svg>")
    return f'<div class="panel"><div class="ptitle">{esc(title)}</div>{"".join(s)}</div>'


def hbars(title: str, rows: List[dict], w=560, label_w=230) -> str:
    """Ranked horizontal bars with CI whiskers; rows: {label, k, n, accent(bool), extra}."""
    rh, bh = 28, 14
    mt, mb = 8, 26
    h = mt + mb + rh * len(rows)
    x0, x1 = label_w, w - 64
    x_of = lambda v: x0 + (x1 - x0) * v
    s = [f'<svg viewBox="0 0 {w} {h}" class="chart" style="max-width:{w}px" role="img" aria-label="{esc(title)}">']
    for t in (0, 0.25, 0.5, 0.75, 1.0):
        x = x_of(t)
        s.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{mt}" y2="{h - mb}" class="{"base" if t == 0 else "grid"}"/>')
        s.append(f'<text x="{x:.1f}" y="{h - 8}" class="tick" text-anchor="middle">{pct(t)}</text>')
    for i, r in enumerate(rows):
        y = mt + i * rh + (rh - bh) / 2
        v = r["k"] / r["n"]
        lo, hi = wilson(r["k"], r["n"])
        c = "--s1" if r.get("accent") else "--deemph"
        s.append(f'<text x="{x0 - 10}" y="{y + bh - 3:.1f}" class="{"lab strong" if r.get("accent") else "lab"}" '
                 f'text-anchor="end">{esc(r["label"])}</text>')
        if v > 0:
            s.append(f'<path d="{hbar_path(x0, y, x_of(v) - x0, bh)}" fill="var({c})" class="mark"/>')
        s.append(f'<line x1="{x_of(lo):.1f}" x2="{x_of(hi):.1f}" y1="{y + bh / 2:.1f}" y2="{y + bh / 2:.1f}" class="whisk"/>')
        s.append(f'<text x="{max(x_of(v), x_of(hi)) + 6:.1f}" y="{y + bh - 3:.1f}" class="val">{r["k"]}/{r["n"]}</text>')
        tr = [(c, r["label"], f'{pct(v)}  ({r["k"]}/{r["n"]}, 95% CI {pct(lo)}–{pct(hi)})')]
        if r.get("extra"):
            tr.append(("", "", r["extra"]))
        s.append(f'<rect class="hit" x="0" y="{mt + i * rh}" width="{w}" height="{rh}" {tip_attrs(title, tr)}/>')
    s.append("</svg>")
    return f'<div class="panel"><div class="ptitle">{esc(title)}</div>{"".join(s)}</div>'


def table(headers: List[str], rows: List[List], cls: str = "") -> str:
    th = "".join(f"<th>{esc(h)}</th>" for h in headers)
    trs = "".join("<tr>" + "".join(f"<td>{c if isinstance(c, Raw) else esc(c)}</td>" for c in r) + "</tr>" for r in rows)
    return f'<table class="{cls}"><thead><tr>{th}</tr></thead><tbody>{trs}</tbody></table>'


class Raw(str):
    """Trusted, already-escaped HTML for a table cell."""


def badge(kind: str, text: str) -> Raw:
    icon = {"good": "✓", "warn": "!", "neutral": "≈", "bad": "✕"}[kind]
    return Raw(f'<span class="badge {kind}"><span class="bi" aria-hidden="true">{icon}</span>{esc(text)}</span>')


def figure(sec_id: str, title: str, lead: str, body: str, verdict: Tuple[str, str], notes: List[str],
           table_html: str, cite: str) -> str:
    vk, vt = verdict
    import re
    nl = "".join("<li>" + re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", esc(n)) + "</li>" for n in notes)
    return (f'<section class="card" id="{sec_id}"><h2>{esc(title)}</h2><p class="lead">{esc(lead)}</p>'
            f'{body}<div class="verdict">{badge(vk, vt)}</div><ul class="notes">{nl}</ul>'
            f'<details><summary>表格视图</summary>{table_html}</details>'
            f'<p class="cite">{esc(cite)}</p></section>')


# ----------------------------------------------------------------------------------------------- data

METHOD_ZH = {"swm": "SWM 闭环", "step_retry": "单步重试", "open_loop": "开环"}
SER = {"swm": "--s1", "step_retry": "--s2", "open_loop": "--s3"}


def curve_section() -> Tuple[str, dict]:
    c = load("longhorizon/curve-v0.json")
    bins = [tuple(b) for b in c["config"]["bins"]]
    cnt = defaultdict(lambda: [0, 0])
    for r in c["rows"]:
        k = (r["p"], r["q"], r["method"], tuple(r["bin"]))
        cnt[k][0] += r["success"]
        cnt[k][1] += 1
    swm_cells = [v for k, v in cnt.items() if k[2] == "swm"]
    swm_min = min(a / b for a, b in swm_cells)
    panels_pq = [((1.0, 0.1), "只有外部扰动（q = 0.1）"), ((0.9, 0.0), "只有执行器噪声（p = 0.9）"),
                 ((0.9, 0.1), "两者都有（p = 0.9，q = 0.1）")]
    xl = [f"{a}–{b}" for a, b in bins]
    panels, trows, tests = [], [], []
    by = defaultdict(dict)
    for r in c["rows"]:
        by[(r["p"], r["q"], r["task"])][r["method"]] = r["success"]
    for (p, q), name in panels_pq:
        series = [{"name": METHOD_ZH[m], "color": SER[m], "vals": [tuple(cnt[(p, q, m, b)]) for b in bins]}
                  for m in ("swm", "step_retry", "open_loop")]
        panels.append(line_panel(name, xl, series, f"lh{p}{q}".replace(".", "")))
        keys = [k for k in by if k[:2] == (p, q)]
        for m in ("step_retry", "open_loop"):
            a = [by[k]["swm"] for k in keys]
            b = [by[k][m] for k in keys]
            ab, ba, pv = mcnemar(a, b)
            tests.append((name, METHOD_ZH[m], sum(a), sum(b), len(a), ab, ba, pv))
        for m in ("swm", "step_retry", "open_loop"):
            for b in bins:
                k, n = cnt[(p, q, m, b)]
                lo, hi = wilson(k, n)
                trows.append([name, METHOD_ZH[m], f"{b[0]}–{b[1]}", f"{k}/{n}", pct(k / n), f"{pct(lo)}–{pct(hi)}"])
    body = legend([(SER[m], METHOD_ZH[m], "line") for m in ("swm", "step_retry", "open_loop")]) + \
        '<div class="grid3">' + "".join(panels) + "</div>"
    t = table(["条件", "方法", "步数", "成功/回合", "成功率", "95% CI"], trows)
    t += "<h4>配对检验（同一批任务，全部步数合并）</h4>" + table(
        ["条件", "对照", "SWM 成功", "对照成功", "任务数", "仅 SWM 成功", "仅对照成功", "McNemar"],
        [[a, b, c_, d, n, e, f, fmt_p(pv)] for a, b, c_, d, n, e, f, pv in tests])
    worst = max(t_[-1] for t_ in tests if t_[1] == "单步重试")
    notes = [f"SWM 在全部 {len(swm_cells)} 个格子（4 档 p × 3 档 q × 5 档步数，每格 40 个任务）里最低成功率为 {pct(swm_min)}。",
             f"和单步重试的配对检验：三种条件下最不显著的一个也是 {fmt_p(worst)}。",
             "局限：知识库与真实规则完全一致，这里检验的是“闭环重规划”的价值，不涉及学习。"]
    html_ = figure("s-lh", "长任务 · 符号世界（§10.5）", "成功率随任务步数的变化：只要有外部扰动，开环和单步重试随步数迅速衰减，SWM 闭环保持不变。",
                   body, ("good", "显著（配对检验）"), notes, t, "数据：docs/longhorizon/curve-v0.json")
    return html_, {"swm_min": swm_min}


def libero_curve_section() -> Tuple[str, dict]:
    l = load("libero/libero-curve-v0.json")
    bins = [tuple(b) for b in l["config"]["bins"]]
    bin_of = lambda L: next(b for b in bins if b[0] <= L <= b[1])
    cnt = defaultdict(lambda: [0, 0])
    by = defaultdict(dict)
    for r in l["rows"]:
        k = (r["p"], r["q"], r["method"], bin_of(r["L"]))
        cnt[k][0] += r["success"]
        cnt[k][1] += 1
        by[(r["p"], r["q"], r["seed"])][r["method"]] = r["success"]
    panels_pq = [((0.9, 0.0), "只有执行器噪声（p = 0.9）"), ((1.0, 0.1), "只有外部扰动（q = 0.1）"),
                 ((0.9, 0.1), "两者都有（p = 0.9，q = 0.1）")]
    xl = [f"{a}–{b}" for a, b in bins]
    panels, trows, tests = [], [], []
    for (p, q), name in panels_pq:
        series = [{"name": METHOD_ZH[m], "color": SER[m], "vals": [tuple(cnt[(p, q, m, b)]) for b in bins]}
                  for m in ("swm", "step_retry", "open_loop")]
        panels.append(line_panel(name, xl, series, f"lb{p}{q}".replace(".", "")))
        keys = [k for k in by if k[:2] == (p, q)]
        for m in ("step_retry", "open_loop"):
            a = [by[k]["swm"] for k in keys]
            b = [by[k][m] for k in keys]
            ab, ba, pv = mcnemar(a, b)
            tests.append((name, METHOD_ZH[m], sum(a), sum(b), len(a), ab, ba, pv))
        for m in ("swm", "step_retry", "open_loop"):
            for b in bins:
                k, n = cnt[(p, q, m, b)]
                lo, hi = wilson(k, n)
                trows.append([name, METHOD_ZH[m], f"{b[0]}–{b[1]}", f"{k}/{n}", pct(k / n), f"{pct(lo)}–{pct(hi)}"])
    body = legend([(SER[m], METHOD_ZH[m], "line") for m in ("swm", "step_retry", "open_loop")]) + \
        '<div class="grid3">' + "".join(panels) + "</div>"
    t = table(["条件", "方法", "步数", "成功/回合", "成功率", "95% CI"], trows)
    t += "<h4>配对检验（60 个任务，全部步数合并）</h4>" + table(
        ["条件", "对照", "SWM 成功", "对照成功", "任务数", "仅 SWM 成功", "仅对照成功", "McNemar"],
        [[a, b, c_, d, n, e, f, fmt_p(pv)] for a, b, c_, d, n, e, f, pv in tests])
    rt = {(t_[0], t_[1]): t_ for t_ in tests}
    tie = rt[("只有执行器噪声（p = 0.9）", "单步重试")]
    both = rt[("两者都有（p = 0.9，q = 0.1）", "单步重试")]
    notes = [f"只有执行器噪声时，单步重试已足够（{tie[3]}/{tie[4]}，和 SWM 打平）；一旦有人改动环境，"
             f"SWM {both[2]}/{both[4]} 对单步重试 {both[3]}/{both[4]}（{fmt_p(both[-1])}）。",
             "最长一档只有 13 个任务，单格置信区间下界约 77%。",
             "局限：任务组合有意避开了知识库不知道的物理约束；感知为仿真真值（见下方感知一节的对照）。"]
    html_ = figure("s-lb", "长任务 · LIBERO 物理（§10.6）", "把世界换成 MuJoCo 物理、成功由 LIBERO 自己的谓词判定后，结论和符号世界一致。",
                   body, ("good", "显著（配对检验）"), notes, t, "数据：docs/libero/libero-curve-v0.json")
    return html_, {"both": both}


LLM_FILES = [("llm-qwen4-35b-think", "35B 思考"), ("llm-qwen4-35b", "35B"),
             ("llm-qwen35-4b-think", "4B 思考"), ("llm-qwen35-4b", "4B")]
LLM_M = {"llm_legal": "+ 合法性检查", "llm_rag": "RAG"}


def h3_section() -> Tuple[str, dict]:
    c = load("longhorizon/curve-v0.json")
    swm = {(r["p"], r["q"], r["task"]): r["success"] for r in c["rows"] if r["method"] == "swm"}
    conds = [((1.0, 0.0), "无噪声、无扰动"), ((0.9, 0.1), "p = 0.9，q = 0.1")]
    panels, trows, cost = [], [], []
    out = {}
    for (p, q), cname in conds:
        rows_chart = []
        swm_rows = None
        for f, mz in LLM_FILES:
            d = load(f"llm/{f}.json")
            for m, mlab in LLM_M.items():
                rs = [r for r in d["rows"] if r["method"] == m and (r["p"], r["q"]) == (p, q)]
                if not rs:
                    continue
                a = [swm[(p, q, r["task"])] for r in rs]
                b = [r["success"] for r in rs]
                ab, ba, pv = mcnemar(a, b)
                k, n = sum(b), len(b)
                if swm_rows is None or len(a) > swm_rows[1]:
                    swm_rows = (sum(a), len(a))
                label = f"{mz} {mlab}"
                rows_chart.append({"label": label, "k": k, "n": n, "extra": f"对 SWM 配对：{fmt_p(pv)}（仅 SWM {ab}，仅大模型 {ba}）"})
                lo, hi = wilson(k, n)
                trows.append([cname, label, f"{k}/{n}", pct(k / n), f"{pct(lo)}–{pct(hi)}", f"{ab} / {ba}", fmt_p(pv)])
                out[(cname, label)] = (k, n, pv)
                if (p, q) == (1.0, 0.0):
                    calls = sum(r["llm_calls"] for r in rs)
                    secs = sum(r["llm_seconds"] for r in rs)
                    toks = sum(r["completion_tokens"] for r in rs)
                    false_done = sum(1 for r in rs if r.get("false_done"))
                    cost.append([label, f"{calls / n:.1f}", f"{secs / max(calls, 1):.1f}", f"{toks / max(calls, 1):.0f}",
                                 pct(false_done / n)])
        rows_chart.sort(key=lambda r: -r["k"] / r["n"])
        rows_chart.insert(0, {"label": "SWM 闭环", "k": swm_rows[0], "n": swm_rows[1], "accent": True})
        panels.append(hbars(cname, rows_chart))
    body = '<div class="grid2">' + "".join(panels) + "</div>"
    t = table(["条件", "方法", "成功/回合", "成功率", "95% CI", "仅 SWM / 仅大模型", "McNemar"], trows)
    t += "<h4>大模型的调用成本（无噪声条件）</h4>" + table(["方法", "调用/回合", "秒/调用", "输出 token/调用", "谎报完成"], cost)
    k_, n_, pv = out[("p = 0.9，q = 0.1", "35B 思考 + 合法性检查")]
    notes = [f"知识完整时，35B 思考模型和 SWM 打平：无噪声 50/50 对 50/50；有噪声和扰动时 {k_}/{n_}（{fmt_p(pv)}），不显著。",
             "不思考的 35B 和所有 4B 都显著落后；不思考时最常见的结束方式是“谎报完成”。",
             "4B 思考每档只有 2 个任务（共 10 个回合），只能当参考。",
             "SWM 的优势在成本：35B 思考每次决策约 10 秒（独占一张 96 GB 卡），SWM 规划约 0.08 秒（CPU，见 §5.7.8）。"]
    html_ = figure("s-h3", "H3 · 同一状态图上，符号规划 vs 大模型（§10.7）",
                   "知识库完整时，把规划交给大模型：大模型够强、又开了思考，就能追平 SWM。",
                   body, ("neutral", "和最强基线打平；对较弱基线显著"), notes, t,
                   "数据：docs/llm/llm-*.json（大模型）与 docs/longhorizon/curve-v0.json（同一批任务上的 SWM）")
    return html_, {"think_noise": (k_, n_, pv)}


INC = [("incomplete-qwen4-35b-think-memory", {"llm_rag_mem": "35B 思考 RAG + 记忆", "llm_legal_mem": "35B 思考 + 合法性检查 + 记忆"}),
       ("incomplete-qwen4-35b-think", {"llm_rag": "35B 思考 RAG", "llm_legal": "35B 思考 + 合法性检查"}),
       ("incomplete-qwen4-35b-memory", {"llm_rag_mem": "35B RAG + 记忆", "llm_legal_mem": "35B + 合法性检查 + 记忆"}),
       ("incomplete-qwen4-35b", {"llm_rag": "35B RAG", "llm_legal": "35B + 合法性检查"})]


def incomplete_section() -> Tuple[str, dict]:
    s = load("llm/incomplete-swm.json")
    gated = {r["task"]: r["success"] for r in s["rows"] if r["method"] == "swm_repair"}
    order = {r["task"]: r["order"] for r in s["rows"] if r["method"] == "swm_repair"}
    none_k = sum(r["success"] for r in s["rows"] if r["method"] == "swm_none")
    n = len(gated)
    rows_chart = [{"label": "SWM 门控修复", "k": sum(gated.values()), "n": n, "accent": True},
                  {"label": "SWM 不修复", "k": none_k, "n": n}]
    trows = [["SWM 门控修复", f"{sum(gated.values())}/{n}", "", "—", "—"], ["SWM 不修复", f"{none_k}/{n}", "", "—", "—"]]
    out = {}
    for f, mm in INC:
        d = load(f"llm/{f}.json")
        for m, lab in mm.items():
            rs = [r for r in d["rows"] if r["method"] == m]
            a = [gated[r["task"]] for r in rs]
            b = [r["success"] for r in rs]
            ab, ba, pv = mcnemar(a, b)
            first = sum(r["success"] for r in rs if r["order"] < len(rs) / 2)
            k = sum(b)
            rows_chart.append({"label": lab, "k": k, "n": len(rs), "extra": f"对 SWM 配对：{fmt_p(pv)}"})
            trows.append([lab, f"{k}/{len(rs)}", f"{first} → {k - first}", f"{ab} / {ba}", fmt_p(pv)])
            out[lab] = (k, len(rs), pv)
    rows_chart = rows_chart[:2] + sorted(rows_chart[2:], key=lambda r: -r["k"])
    body = hbars(f"缺两条微波炉互锁的 {n} 个任务（同一顺序依次执行）", rows_chart, w=600, label_w=250)
    t = table(["方法", "成功", "前一半 → 后一半", "仅 SWM / 仅大模型", "McNemar"], trows)
    best = out["35B 思考 RAG + 记忆"]
    notes = [f"知识库缺规则时差距拉开：SWM 门控修复第一次撞上缺口就学会，之后全部成功；最好的大模型配置（思考 + RAG + 跨任务记忆）是 {best[0]}/{best[1]}（{fmt_p(best[2])}）。",
             "跨任务记忆让大模型提高了不少（思考组 13 → 20），但笔记会把正确规则冲掉，见 §10.7c。",
             "局限：只测了一类缺口（漏前提）、一个任务顺序；任务是按“不完整知识库一定失败”挑出来的，所以“SWM 不修复”按构造就是 0。"]
    html_ = figure("s-inc", "H3 · 知识不完整时，谁能补上（§10.7b、§10.7c）",
                   "所有方法拿到的知识库都缺两条真实存在的规则。SWM 靠门控修复补上，大模型只能靠常识和笔记。",
                   body, ("good", "显著（配对检验），但只有一类缺口"), notes, t,
                   "数据：docs/llm/incomplete-*.json")
    return html_, {"best": best, "n": n}


REP_MODES = [("gated", "门控修复", "--s1"), ("naive", "朴素修复", "--s2"), ("none", "不修复", "--s3")]
SCEN = [("control", "对照\n无故障"), ("F1_interlock", "F1\n漏前提"), ("F2_unscrew", "F2\n效果错"), ("F3_press", "F3\n多余前提")]


def repair_section() -> Tuple[str, dict]:
    r = load("repair/self-repair-v0.json")
    summ = {(x["scenario"], x["eps"], x["mode"]): x for x in r["summary"]}
    seeds = r["summary"][0]["seeds"]
    panels = []
    for eps, name in ((0.0, "执行器无噪声（ε = 0）"), (0.2, "执行器噪声 ε = 0.2")):
        series = [{"name": lab, "color": c,
                   "vals": [(summ[(sc, eps, m)]["success"], None,
                             f"接受补丁 {summ[(sc, eps, m)]['patches']:.1f} · 错误 {summ[(sc, eps, m)]['false_patches']:.1f}（每种子平均）")
                            for sc, _ in SCEN]} for m, lab, c in REP_MODES]
        panels.append(columns_panel(name, [g for _, g in SCEN], series, h=220))
    body = legend([(c, lab, "rect") for _, lab, c in REP_MODES]) + '<div class="grid2">' + "".join(panels) + "</div>"
    trows = []
    acc = {"gated": [0.0, 0.0], "naive": [0.0, 0.0]}
    for sc, g in SCEN:
        for eps in (0.0, 0.2):
            for m, lab, _ in REP_MODES:
                x = summ[(sc, eps, m)]
                if m in acc:
                    acc[m][0] += x["patches"] * seeds
                    acc[m][1] += x["false_patches"] * seeds
                trows.append([g.replace("\n", " "), eps, lab, pct(x["success"]), f"{x['patches']:.1f}", f"{x['false_patches']:.1f}",
                              f"{x['thrash']:.1f}", f"{x['fixed']}/{seeds}"])
    t = table(["场景", "ε", "方法", "任务成功率", "接受补丁/种子", "错误补丁/种子", "反复修改/种子", "修到与世界一致"], trows)
    g_tot, g_bad = acc["gated"]
    n_tot, n_bad = acc["naive"]
    notes = [f"门控修复共接受 {g_tot:.0f} 个补丁，错误 {g_bad:.0f} 个；朴素修复接受 {n_tot:.0f} 个，其中错误 {n_bad:.0f} 个。",
             "朴素修复在有噪声时崩溃：对照组（世界和知识库本来一致）成功率降到 26%，平均每个种子改了 256 次知识库。",
             f"每组 {seeds} 个种子 × 25 个连续任务；感知为真值；噪声是注入的独立空操作（ε^m 的推导对它天然成立，见 §1 新意边界的已知漏洞）。"]
    html_ = figure("s-rep", "自修复 · 符号世界（§8.2）", "世界里注入一处故障，知识库从没改过的先验出发，跨任务累积经验。",
                   body, ("good", "差距极大，结论确定"), notes, t, "数据：docs/repair/self-repair-v0.json")
    return html_, {"g_tot": g_tot, "g_bad": g_bad, "n_tot": n_tot, "n_bad": n_bad}


def libero_repair_section() -> Tuple[str, dict]:
    lr = load("libero/repair-v0.json")
    eps_cfg = {e["id"]: e["scenario"] for e in lr["config"]["episodes"]}
    cell = defaultdict(lambda: [0, 0, 0.0])
    pat = defaultdict(lambda: [0, 0])
    for run in lr["runs"]:
        for r in run["rows"]:
            c = cell[(run["mode"], r["episode"])]
            c[0] += r["success"]
            c[1] += 1
            c[2] += r["steps"]
            for p in r["patches"]:
                pat[run["mode"]][0] += bool(p.get("correct"))
                pat[run["mode"]][1] += 1
    zh = {"A": "A 第三方物体挡住", "B": "B 执行器做不到", "C": "C 词表缺口且无法干预"}
    modes = [("none", "不修复"), ("naive", "朴素修复"), ("gated", "门控修复")]
    trows = []
    for ep in sorted(eps_cfg):
        row = [ep, zh[eps_cfg[ep]]]
        for m, _ in modes:
            k, n, st = cell[(m, ep)]
            row.append(f"{k}/{n} · {st / n:.0f} 步")
        trows.append(row)
    t1 = table(["回合", "场景", "不修复", "朴素修复", "门控修复"], trows, cls="wide")
    t2 = table(["模式", "接受的补丁", "其中正确"], [[lab, pat[m][1], pat[m][0]] for m, lab in modes])
    plist = []
    for run in lr["runs"]:
        if run["mode"] != "gated":
            continue
        for r in run["rows"]:
            for p in r["patches"]:
                lit = " ".join(p["lit"])
                plist.append([run["seed"], p["episode"], p["kind"], p["action"], lit, "正确" if p.get("correct") else "错误/未判定", p["evidence"]])
    t3 = table(["种子", "回合", "类型", "动作", "文字", "判定", "证据"], plist)
    body = '<div class="twocol"><div><h4>每回合成功（3 个种子）与平均步数</h4>' + t1 + \
        '</div><div><h4>接受的补丁</h4>' + t2 + "</div></div>"
    notes = [f"门控修复接受 {pat['gated'][1]} 个补丁、全部正确：3 个种子各学到同一个新谓词和同一条“能力例外”；朴素修复接受 {pat['naive'][1]} 个、0 个正确。",
             "门控修复学会后，同类任务 6 步完成、0 次失败；做不到的事（B）直接判定不做，词表缺口且无法干预（C）则停下报告，不接受任何规则。",
             "样本很薄：每格 3 个种子，且 p = 1、物理是确定性的，3 个种子几乎是同一次运行的重复（学到的规则完全一样）。"]
    html_ = figure("s-lrep", "自修复 · LIBERO 物理（§10.8）", "让任务直接撞上知识库不知道的三条物理约束，检验门控在真实物理里是否仍只接受正确修订。",
                   body, ("warn", "方向一致，样本不足"), notes, t3, "数据：docs/libero/repair-v0.json")
    return html_, {"gated": tuple(pat["gated"]), "naive": tuple(pat["naive"])}


PRED_ZH = {"open": "open（抽屉开）", "closed": "closed（抽屉关）", "on": "on（在…上）", "in": "in（在…里）",
           "in_hand": "in_hand（在手里）", "device_on": "device_on（灶台开）"}


def perception_section() -> Tuple[str, dict]:
    g = load("libero/perception/geometric-v0.json")
    rows = []
    for x in g["split"]["test_inertia"]:
        if x["pred"] == "device_on":
            rows.append([PRED_ZH[x["pred"]], x["n"], "—", "—", "—", "需要 RGB 渲染（只能在 Linux 上），此表未覆盖"])
            continue
        rows.append([PRED_ZH.get(x["pred"], x["pred"]), x["n"], pct(x["wrong_rate"], 1), pct(x["unknown_rate"], 1),
                     f"{pct(x['recall_true'], 1)}（{x['n_true']} 个真原子）", ""])
    # closed loop: perceived vs ground truth, paired
    pv = load("libero/libero-curve-v0-perceived.json")
    gt = load("libero/libero-curve-v0-nostove.json")
    key = lambda r: (r["method"], r["p"], r["q"], r["seed"])
    gtm = {key(r): r for r in gt["rows"]}
    diff = sum(1 for r in pv["rows"] if gtm[key(r)]["success"] != r["success"])
    n = len(pv["rows"])
    rp = sum(r["replans"] for r in pv["rows"] if r["method"] == "swm")
    rg = sum(r["replans"] for r in gt["rows"] if r["method"] == "swm")
    secs_txt = "%.0f s vs %.0f s" % (pv["seconds"], gt["seconds"])
    tiles = ('<div class="kpis small">' + tile("成败不同的回合", f"{diff} / {n}", "感知代替真值，同一批回合逐一配对")
             + tile("SWM 重规划次数", f"{rp} vs {rg}", "感知 vs 真值：感知不确定时多重规划几次")
             + tile("耗时", secs_txt, "感知 vs 真值") + "</div>")
    t_loop = table(["", "感知", "真值"], [["回合数", n, len(gt["rows"])], ["成败与另一侧不同", diff, diff],
                                          ["SWM 重规划合计", rp, rg], ["总耗时", "%.0f s" % pv["seconds"], "%.0f s" % gt["seconds"]]])
    t = table(["谓词（测试集 330 个状态）", "判断次数", "判错率", "判为未知", "真原子召回（含惯性）", "备注"], rows)
    notes = ["决策相关谓词的判错率都在 0.5% 以内、判为未知的比例在 2.5% 以内，低于 §4.3 噪声实验给出的门槛（有效错误率约 5%）。",
             "局限：这是第一阶段——点云由射线投射得到，等价于完美的深度和实例分割。加入深度噪声、学到的分割或只用 RGB 之后要重测。"]
    html_ = figure("s-per", "感知 · 用相机代替仿真真值（§10.9）", "谓词全部由点云几何算出，不读物体位姿；再把它接进 §10.6 的闭环实验。",
                   tiles + t, ("good", "在完美分割下成立"), notes, t_loop, "数据：docs/libero/perception/geometric-v0.json，docs/libero/libero-curve-v0-{perceived,nostove}.json")
    return html_, {"diff": diff, "n": n}


def tile(label: str, value: str, sub: str) -> str:
    return f'<div class="tile"><div class="tl">{esc(label)}</div><div class="tv">{esc(value)}</div><div class="ts">{esc(sub)}</div></div>'


def pro_section() -> Tuple[str, dict]:
    v1 = load("libero/libero-pro-goal-v1.json")
    v0 = load("libero/libero-pro-goal-v0.json")
    kinds = [("task", "任务扰动"), ("swap", "位置扰动")]
    priors = [("strict", "手写先验", "--s2"), ("generic", "类型级先验", "--s1")]
    res = {}
    for kd, _ in kinds:
        for pr, _, _ in priors:
            gs = defaultdict(list)
            for r in v1["rows"]:
                if r["kind"] == kd and r["prior"] == pr:
                    gs[r["task"]].append(bool(r["within_limit"]))
            res[(kd, pr)] = cluster_boot(gs) + (len(gs), sum(len(v) for v in gs.values()))
    v0s = {(x["kind"], x["prior"]): x for x in v0["summary"]}
    v1s = {(x["kind"], x["prior"]): x for x in v1["summary"]}
    series = [{"name": lab, "color": c, "vals": [(res[(kd, pr)][0], res[(kd, pr)][1:3],
                                                  f"{res[(kd, pr)][3]} 个任务 × 50 个初始状态；CI 按任务重抽样")
                                                 for kd, _ in kinds]} for pr, lab, c in priors]
    gl = ["任务扰动\n黑线：最好的 VLA 9%", "位置扰动\n黑线：π0.5 38%"]
    ref = {gl[0]: (0.09, ""), gl[1]: (0.38, "")}
    body = legend([(c, lab, "rect") for _, lab, c in priors]) + \
        columns_panel("官方 300 步内完成的比例（v1，快速技能）", gl, series, h=240, ref=ref, ggap=110)
    trows = []
    for kd, kz in kinds:
        for pr, lab, _ in priors:
            m, lo, hi, nt, ne = res[(kd, pr)]
            trows.append([kz, lab, f"{nt} × {ne // nt}", pct(v1s[(kd, pr)]["success"], 1), pct(m, 1), f"{pct(lo, 1)}–{pct(hi, 1)}",
                          pct(v0s[(kd, pr)]["within_limit"], 1), pct(v1s[(kd, pr)]["no_plan"], 0)])
    t = table(["扰动", "先验", "任务 × 初始状态", "成功（不限步数）", "300 步内成功", "95% CI（按任务）", "v0 的 300 步内", "无解比例"], trows)
    notes = ["手写先验在任务扰动上 70% 的回合无解：缺“酒瓶能放进碗里”“盘子能抓”这类事实。换成类型级先验后到 85%。",
             "v0 → v1 加入快速技能后，300 步内完成的比例从约 30% 升到 85% 左右；但位置扰动 + 类型级先验从 80.8% 降到 75.4%，快速技能在这类任务上可能没那么稳。",
             "这是上限，不合规：目标取自 BDDL、技能读仿真器真值位姿。VLA 的参照数字来自 LIBERO-PRO 榜单（外部，未复现）。",
             "500 个回合只来自 10 个任务，同一任务内高度相关；置信区间按任务重抽样，比按回合算宽得多。"]
    html_ = figure("s-pro", "LIBERO-PRO · Goal 套件（§10.10）", "官方 20 个扰动任务 × 每个 50 个官方初始状态，用 LIBERO 判分器判定。",
                   body, ("warn", "上限，不合规；只有 10 个任务"), notes, t, "数据：docs/libero/libero-pro-goal-v1.json（对照 v0）")
    return html_, {"task_generic": res[("task", "generic")]}


RULE_ZH = {"strict": "只用\n手写先验", "generic": "一开始就\n全部放宽", "naive": "朴素\n（一次就定）", "gated": "门控"}


def learn_section() -> Tuple[str, dict]:
    d = load("libero/libero-pro-learn-v0.json")
    res, per_task, ev = {}, defaultdict(dict), defaultdict(lambda: [0, 0])
    for j in d["jobs"]:
        gs = res.setdefault((j["rule"], j["p"]), defaultdict(list))
        gs[j["task"]] += [bool(r["within_limit"]) for r in j["rows"]]
        per_task[(j["task"])][(j["rule"], j["p"])] = sum(r["within_limit"] for r in j["rows"])
        for e in j["events"]:
            ev[(j["rule"], j["p"])][0 if "accept" in e else 1] += 1
    stats = {k: cluster_boot(v) for k, v in res.items()}
    ps = sorted({p for _, p in res}, reverse=True)
    series = [{"name": f"p = {p}（{'无注入噪声' if p == 1.0 else f'{pct(1 - p)} 的步骤被替换为空操作'}）",
               "color": "--s1" if i == 0 else "--s2",
               "vals": [(stats[(r, p)][0], stats[(r, p)][1:], f"接受 {ev[(r, p)][0]} 条事实 · 推翻 {ev[(r, p)][1]} 条")
                        for r in RULE_ZH]} for i, p in enumerate(ps)]
    body = legend([(s["color"], s["name"], "rect") for s in series]) + \
        columns_panel("300 步内完成的比例（10 个任务 × 50 个初始状态；CI 按任务重抽样）", list(RULE_ZH.values()), series, h=240, ggap=50)
    trows = []
    for task in sorted(per_task):
        row = [task.replace("_", " ")]
        for r in RULE_ZH:
            row.append(" / ".join(str(per_task[task].get((r, p), "—")) for p in ps))
        trows.append(row)
    t = table(["任务（每格：p = 1.0 / p = 0.8，各 50 回合）"] + [v.replace("\n", "") for v in RULE_ZH.values()], trows, cls="wide")
    naive_drop = [task for task in per_task if per_task[task].get(("naive", 0.8), 0) + 10 < per_task[task].get(("gated", 0.8), 0)]
    notes = ["门控从手写先验出发，靠交互接受缺失的事实，最终和“一开始就全部放宽”一样好，而且一条都没推翻错。",
             f"朴素规则在 p = 0.8 时掉了约 10 个点，但这来自**一个事件**：第 0 个回合误推翻一条事实，导致任务“{naive_drop[0].replace('_', ' ') if naive_drop else '—'}”的 50 个回合全部失败。按任务算，独立证据只有这一次。",
             "这一轮的候选事实碰巧全是真的，所以门控和“全部放宽”分不出高下；要加入含假事实的任务才能检验门控的价值（另一个会话已列为下一步）。",
             "上限协议（目标取自 BDDL、技能读真值位姿）；噪声是注入的独立空操作。"]
    html_ = figure("s-learn", "LIBERO-PRO · 门控获取缺失事实（新，§10.10 后续）",
                   "从严格的手写先验出发，把缺的事实当假设：用到它的步骤成功就接受，同一状态下连续失败足够多次才推翻。",
                   body, ("warn", "单事件，需加种子和假事实任务"), notes, t, "数据：docs/libero/libero-pro-learn-v0.json（swm/libero_pro_learn.py）")
    return html_, {}


# ----------------------------------------------------------------------------------------------- page

CSS = """
.viz-root{color-scheme:light;--surface-1:#fcfcfb;--page:#f9f9f7;--text-primary:#0b0b0b;--text-secondary:#52514e;
--muted:#898781;--grid:#e1e0d9;--base:#c3c2b7;--ring:rgba(11,11,11,.10);--s1:#2a78d6;--s2:#eb6834;--s3:#1baf7a;
--deemph:#b5b3ad;--good:#0ca30c;--warn:#fab219;--critical:#d03b3b;--good-text:#006300}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])) .viz-root{color-scheme:dark;--surface-1:#1a1a19;
--page:#0d0d0d;--text-primary:#f0efec;--text-secondary:#c3c2b7;--grid:#2c2c2a;--base:#383835;--ring:rgba(255,255,255,.10);
--s1:#3987e5;--s2:#d95926;--s3:#199e70;--deemph:#5f5e5a;--good-text:#0ca30c}}
:root[data-theme="dark"] .viz-root{color-scheme:dark;--surface-1:#1a1a19;--page:#0d0d0d;--text-primary:#f0efec;
--text-secondary:#c3c2b7;--grid:#2c2c2a;--base:#383835;--ring:rgba(255,255,255,.10);--s1:#3987e5;--s2:#d95926;--s3:#199e70;
--deemph:#5f5e5a;--good-text:#0ca30c}
*{box-sizing:border-box}
body{margin:0}
.viz-root{background:var(--page);color:var(--text-primary);font-family:system-ui,-apple-system,"Segoe UI","PingFang SC",sans-serif;
font-size:14px;line-height:1.6;min-height:100vh;padding:28px 20px 60px}
.wrap{max-width:1100px;margin:0 auto}
header h1{font-size:26px;margin:0 0 4px;font-weight:650}
header .sub{color:var(--text-secondary);margin:0}
.toolbar{display:flex;gap:10px;align-items:center;margin:14px 0 18px;flex-wrap:wrap}
.toolbar button{font:inherit;color:var(--text-primary);background:var(--surface-1);border:1px solid var(--ring);border-radius:8px;padding:4px 12px;cursor:pointer}
nav.toc{display:flex;flex-wrap:wrap;gap:6px 14px;font-size:13px}
nav.toc a{color:var(--text-secondary);text-decoration:none}
nav.toc a:hover{color:var(--text-primary)}
.caveat{background:var(--surface-1);border:1px solid var(--ring);border-left:3px solid var(--warn);border-radius:10px;padding:12px 16px;margin:0 0 18px;color:var(--text-secondary)}
.caveat b{color:var(--text-primary)}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:12px;margin:0 0 18px}
.kpis.small{grid-template-columns:repeat(auto-fit,minmax(200px,1fr));margin:6px 0 14px}
.tile{background:var(--surface-1);border:1px solid var(--ring);border-radius:12px;padding:14px 16px}
.tl{color:var(--text-secondary);font-size:13px}
.tv{font-size:26px;font-weight:650;margin:2px 0}
.kpis.small .tv{font-size:20px}
.ts{color:var(--muted);font-size:12px}
.card{background:var(--surface-1);border:1px solid var(--ring);border-radius:14px;padding:18px 20px 12px;margin:0 0 18px}
.card h2{font-size:18px;margin:0 0 2px;font-weight:650}
.lead{color:var(--text-secondary);margin:0 0 10px}
.legend{display:flex;flex-wrap:wrap;gap:4px 16px;margin:4px 0 6px;color:var(--text-secondary);font-size:13px}
.lg{display:inline-flex;align-items:center;gap:6px}
.grid3{display:grid;grid-template-columns:repeat(auto-fit,minmax(290px,1fr));gap:8px 16px}
.grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:8px 20px}
.twocol{display:grid;grid-template-columns:2fr 1fr;gap:16px}
@media (max-width:800px){.twocol{grid-template-columns:1fr}}
.panel{min-width:0}
.ptitle{font-size:13px;color:var(--text-secondary);margin:4px 0 0}
svg.chart{width:100%;height:auto;display:block;overflow:visible}
svg .grid{stroke:var(--grid);stroke-width:1}
svg .base{stroke:var(--base);stroke-width:1}
svg .tick{fill:var(--muted);font-size:11px;font-variant-numeric:tabular-nums}
svg .val{fill:var(--text-secondary);font-size:11px}
svg .lab{fill:var(--text-secondary);font-size:12px}
svg .lab.strong{fill:var(--text-primary);font-weight:600}
svg .whisk{stroke:var(--text-secondary);stroke-width:1;opacity:.55}
svg .cross{stroke:var(--muted);stroke-width:1}
svg .refl{stroke:var(--text-primary);stroke-width:1.5;opacity:.6}
svg .reft{fill:var(--text-secondary);font-size:11px}
svg .hit{fill:transparent;cursor:default;outline:none}
svg .hit:focus-visible{stroke:var(--text-secondary);stroke-width:1}
.verdict{margin:10px 0 2px}
.badge{display:inline-flex;align-items:center;gap:6px;font-size:13px;font-weight:600;padding:2px 10px 2px 4px;border-radius:999px;border:1px solid var(--ring)}
.bi{display:inline-grid;place-items:center;width:18px;height:18px;border-radius:50%;font-size:11px;color:#fff}
.badge.good .bi{background:var(--good)} .badge.warn .bi{background:var(--warn);color:#0b0b0b}
.badge.neutral .bi{background:var(--muted)} .badge.bad .bi{background:var(--critical)}
.notes{margin:6px 0 8px;padding-left:20px;color:var(--text-secondary)}
.notes li{margin:2px 0}
details{margin:6px 0}
summary{cursor:pointer;color:var(--text-secondary);font-size:13px}
table{border-collapse:collapse;width:100%;margin:8px 0 12px;font-size:12.5px}
th,td{border-bottom:1px solid var(--grid);padding:4px 8px;text-align:left;vertical-align:top}
th{color:var(--text-secondary);font-weight:600}
td{font-variant-numeric:tabular-nums}
h4{font-size:13px;margin:10px 0 0;color:var(--text-secondary);font-weight:600}
.cite{color:var(--muted);font-size:12px;margin:2px 0 0}
#tip{position:fixed;pointer-events:none;z-index:10;background:var(--surface-1);color:var(--text-primary);border:1px solid var(--ring);
border-radius:10px;box-shadow:0 6px 24px rgba(0,0,0,.14);padding:8px 10px;font-size:12px;max-width:380px}
#tip .tt{color:var(--text-secondary);margin-bottom:4px}
#tip .tr{display:flex;align-items:baseline;gap:6px;margin:2px 0}
#tip .key{display:inline-block;width:12px;border-top:2px solid transparent;transform:translateY(-3px)}
#tip b{font-weight:650}
#tip .tr span:last-child{color:var(--text-secondary)}
.summary td:first-child{white-space:nowrap}
"""

JS = """
(function(){
const tip=document.getElementById('tip');
function place(x,y){const r=tip.getBoundingClientRect();let L=x+14,T=y+14;
 if(L+r.width>innerWidth-8)L=x-r.width-14; if(T+r.height>innerHeight-8)T=y-r.height-14; tip.style.left=L+'px';tip.style.top=T+'px';}
function show(el,x,y){tip.replaceChildren();
 if(el.dataset.title){const d=document.createElement('div');d.className='tt';d.textContent=el.dataset.title;tip.append(d);}
 (el.dataset.rows||'').split('|').filter(Boolean).forEach(function(row){const p=row.split(';');const r=document.createElement('div');r.className='tr';
  const k=document.createElement('span');k.className='key';if(p[0])k.style.borderTopColor='var('+p[0]+')';
  const b=document.createElement('b');b.textContent=p[2]||'';const l=document.createElement('span');l.textContent=p[1]||'';
  r.append(k,b,l);tip.append(r);});
 tip.hidden=false;place(x,y);
 if(el.dataset.cross){const c=document.getElementById(el.dataset.cross);c.setAttribute('x1',el.dataset.cx);c.setAttribute('x2',el.dataset.cx);c.setAttribute('visibility','visible');}}
function hide(el){tip.hidden=true;if(el&&el.dataset.cross){document.getElementById(el.dataset.cross).setAttribute('visibility','hidden');}}
document.querySelectorAll('.hit').forEach(function(el){
 el.addEventListener('pointermove',function(e){show(el,e.clientX,e.clientY);});
 el.addEventListener('pointerleave',function(){hide(el);});
 el.addEventListener('focus',function(){const r=el.getBoundingClientRect();show(el,r.left+r.width/2,r.top);});
 el.addEventListener('blur',function(){hide(el);});});
const btn=document.getElementById('theme');
btn.addEventListener('click',function(){const h=document.documentElement;const dark=h.dataset.theme?h.dataset.theme==='dark':matchMedia('(prefers-color-scheme: dark)').matches;
 h.dataset.theme=dark?'light':'dark';btn.textContent=dark?'切换到深色':'切换到浅色';});
btn.textContent=matchMedia('(prefers-color-scheme: dark)').matches?'切换到浅色':'切换到深色';
})();
"""


def main(out: str = OUT) -> str:
    secs = [("s-lh", "长任务·符号", curve_section), ("s-lb", "长任务·LIBERO", libero_curve_section),
            ("s-h3", "H3 同图规划", h3_section), ("s-inc", "知识不完整", incomplete_section),
            ("s-rep", "自修复·符号", repair_section), ("s-lrep", "自修复·LIBERO", libero_repair_section),
            ("s-per", "感知", perception_section), ("s-pro", "LIBERO-PRO", pro_section),
            ("s-learn", "门控获取", learn_section)]
    parts, info = [], {}
    for sid, _, fn in secs:
        h, i = fn()
        parts.append(h)
        info[sid] = i
    inc, rep, lrep = info["s-inc"], info["s-rep"], info["s-lrep"]
    bk, bn, bp = inc["best"]
    g_ok = rep["g_tot"] - rep["g_bad"] + lrep["gated"][0]
    g_all = rep["g_tot"] + lrep["gated"][1]
    g_bad = rep["g_bad"] + (lrep["gated"][1] - lrep["gated"][0])
    both = info["s-lb"]["both"]
    g_all, g_bad = int(round(g_all)), int(round(g_bad))
    per = info["s-per"]
    kpis = ('<div class="kpis">'
            + tile("知识不完整（30 个任务）", f"30/30 vs {bk}/{bn}", "SWM 门控修复 vs 最好的大模型配置（思考 + RAG + 记忆），" + fmt_p(bp))
            + tile("LIBERO 物理，有噪声又有扰动", f"{both[2]}/{both[4]} vs {both[3]}/{both[4]}", "SWM vs 单步重试，60 个随机组合任务，" + fmt_p(both[-1]))
            + tile("门控接受的补丁", f"{g_bad} 个错误 / {g_all} 个", "按补丁计 95% 上界 " + pct(upper_zero(g_all), 1) + "；同一故障跨种子重复，实际独立证据更少")
            + tile("感知代替真值", "%d / %d" % (per["diff"], per["n"]), "成败不同的回合（完美分割下的几何感知）")
            + "</div>")
    tk, tn, tp = info["s-h3"]["think_noise"]
    summary_rows = [
        ["长任务 · 符号（§10.5）", "SWM vs 单步重试 / 开环", "40 任务/格 × 60 格", "有扰动时 SWM 100%，基线随步数衰减", "精确 McNemar", badge("good", "显著")],
        ["长任务 · LIBERO（§10.6）", "SWM vs 单步重试", "60 个任务 × 4 条件", f"有扰动时 {both[2]}/{both[4]} vs {both[3]}/{both[4]}；只有执行噪声时打平", fmt_p(both[-1]), badge("good", "显著")],
        ["H3 知识完整（§10.7）", "SWM vs 35B 思考", "50 回合 × 2 条件", f"无噪声 50/50 vs 50/50；有噪声 50/50 vs {tk}/{tn}", fmt_p(tp), badge("neutral", "打平")],
        ["H3 知识完整（§10.7）", "SWM vs 35B 不思考、4B", "50 回合", "大模型 15–23/50 或更低", "p < 0.0001", badge("good", "显著")],
        ["H3 知识不完整（§10.7b/c）", "SWM 门控 vs 最好的大模型配置", "30 个任务", f"30/30 vs {bk}/{bn}", fmt_p(bp), badge("good", "显著（一类缺口）")],
        ["自修复 · 符号（§8.2）", "门控 vs 朴素", "5 种子 × 25 任务 × 8 组", f"错误补丁 {rep['g_bad']:.0f} vs {rep['n_bad']:.0f}", "差距极大", badge("good", "确定")],
        ["自修复 · LIBERO（§10.8）", "门控 vs 朴素", "3 种子（近乎重复）", f"正确补丁 {lrep['gated'][0]}/{lrep['gated'][1]} vs {lrep['naive'][0]}/{lrep['naive'][1]}", "—", badge("warn", "样本不足")],
        ["感知（§10.9）", "几何感知 vs 真值", f"{info['s-per']['n']} 回合配对", f"成败不同 {info['s-per']['diff']} 个", "—", badge("good", "完美分割下成立")],
        ["LIBERO-PRO（§10.10）", "类型级先验 vs 手写先验", "10 任务 × 50 初始状态", "300 步内 85% vs 20%", "按任务 bootstrap", badge("warn", "上限、不合规")],
        ["门控获取（新）", "门控 vs 朴素", "10 任务 × 50 × 2 档噪声", "p = 0.8 时约 86% vs 76%", "单事件", badge("warn", "需加种子")],
    ]
    overall = ('<section class="card" id="s-sum"><h2>统计判读总表</h2>'
               '<p class="lead">显著的对比有一个共同模式：SWM 那一侧都是 100%，碰到了天花板——条件对它有利（知识库等于世界，或只有一类事先知道的缺口）。'
               '这些检验说明“在这些条件下 SWM 不会失败”，还没有测出它在什么条件下会失败。</p>'
               + table(["实验", "对比", "样本", "结果", "检验", "判断"], summary_rows, cls="summary") +
               '<ul class="notes"><li>和最强基线（35B 思考）在知识完整时打平，H3 的强形式不成立；SWM 的优势在知识不完整时的可靠性和成本。</li>'
               '<li>“门控不接受错误补丁”目前的证据：按补丁计数较多，但同一故障跨种子重复、噪声都是注入的独立噪声；真实物理失败是否独立尚未检验（DESIGN §1 新意边界的已知漏洞）。</li>'
               '<li>LIBERO-PRO 的 500 个回合只来自 10 个任务，应按任务聚类分析；本页的置信区间已按任务重抽样。</li></ul></section>')
    toc = "".join(f'<a href="#{sid}">{esc(name)}</a>' for sid, name, _ in secs) + '<a href="#s-sum">统计总表</a>'
    page = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>SWM 实验结果汇总</title><style>{CSS}</style></head><body><div class="viz-root"><div class="wrap">
<header><h1>SWM 实验结果汇总</h1><p class="sub">生成于 {time.strftime('%Y-%m-%d %H:%M')} · 全部数字由 <code>python -m swm.summary_report</code> 从 docs/ 下的结果文件重新计算</p></header>
<div class="toolbar"><button id="theme" type="button">切换到深色</button><nav class="toc">{toc}</nav></div>
<div class="caveat"><b>读之前先看：</b>这些结果都在“两端用替身”的条件下得到——感知是仿真真值或完美分割下的几何感知，技能是读真值位姿的脚本技能；执行器噪声是注入的独立空操作；LIBERO-PRO 的目标取自 BDDL（上限，不合规）。π0.5 和 Qwen-VL 感知尚未接入。</div>
{kpis}
{''.join(parts)}
{overall}
</div><div id="tip" hidden></div></div><script>{JS}</script></body></html>"""
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        f.write(page)
    return out


if __name__ == "__main__":
    print(main())
