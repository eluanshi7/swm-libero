"""H3 report page (DESIGN §10.7): success vs task length for SWM and the LLM baselines on the same tasks,
plus how the LLM episodes end. Reads docs/llm/llm-*.json (swm.llm_baseline) and the matching SWM /
step-retry / open-loop rows of docs/longhorizon/curve-v0.json (§10.5). No LLM or planner needed.

    python3 -m swm.h3_report            # -> docs/llm/h3.html, docs/llm/h3.md

Colour follows the method (validated palette, all-pairs, light + dark): SWM blue, LLM + legality magenta,
RAG green; thinking mode = same hue, dashed line, hollow markers. Step retry and open loop are grey
references (dash patterns), so only three hues are in play.
"""
from __future__ import annotations

import glob
import json
import os
from typing import Dict, List

from .longhorizon import wilson

CURVE = "docs/longhorizon/curve-v0.json"
NAMES = {"swm": "SWM 闭环", "llm_legal": "大模型 + 合法性检查", "llm_rag": "RAG（知识库作上下文）",
         "step_retry": "单步重试", "open_loop": "开环"}


def load(outdir: str = "docs/llm", curve: str = CURVE) -> dict:
    """Rows tagged with a `variant` (model + thinking) and the union of tasks / conditions they cover."""
    rows: List[dict] = []
    runs = []
    for path in sorted(glob.glob(os.path.join(outdir, "llm-*.json"))):
        out = json.load(open(path))
        cfg = out["config"]
        v = f"{cfg['model']}{' · 思考' if cfg['think'] else ''}"
        runs.append({"variant": v, "model": cfg["model"], "think": cfg["think"], "per_bin": cfg["per_bin"],
                     "tasks": len(cfg["task_ids"]), "episodes": len(out["rows"]), "seconds": out["seconds"],
                     "conditions": cfg["conditions"], "task_ids": cfg["task_ids"]})
        rows += [{**r, "variant": v, "think": cfg["think"]} for r in out["rows"]]
    ids = set().union(*[set(r["task_ids"]) for r in runs]) if runs else set()
    conds = sorted({tuple(c) for r in runs for c in r["conditions"]}, key=lambda c: (-c[0], c[1]))
    if os.path.exists(curve):
        rows += [{**r, "variant": "", "think": False} for r in json.load(open(curve))["rows"]
                 if r["task"] in ids and (r["p"], r["q"]) in set(conds)]
    return {"rows": rows, "runs": runs, "conditions": [list(c) for c in conds]}


def summarize(rows: List[dict]) -> List[dict]:
    groups: Dict[tuple, List[dict]] = {}
    for r in rows:
        groups.setdefault((r["method"], r["variant"], r["p"], r["q"], tuple(r["bin"])), []).append(r)
    out = []
    for (m, v, p, q, b), xs in sorted(groups.items()):
        k = sum(r["success"] for r in xs)
        lo, hi = wilson(k, len(xs))
        out.append({"method": m, "variant": v, "p": p, "q": q, "bin": list(b), "n": len(xs), "success": k / len(xs),
                    "ci": [lo, hi], "mean_L": sum(r["L"] for r in xs) / len(xs)})
    return out


def outcomes(rows: List[dict]) -> List[dict]:
    """How LLM episodes end, per method / variant / condition."""
    groups: Dict[tuple, List[dict]] = {}
    for r in rows:
        if r["method"].startswith("llm_"):
            groups.setdefault((r["method"], r["variant"], r["p"], r["q"]), []).append(r)
    out = []
    morder = list(NAMES)
    for (m, v, p, q), xs in sorted(groups.items(), key=lambda kv: (-kv[0][2], kv[0][3], morder.index(kv[0][0]), kv[0][1])):
        n, st, calls = len(xs), sum(r["steps"] for r in xs) or 1, sum(r["llm_calls"] for r in xs) or 1
        out.append({"method": m, "variant": v, "p": p, "q": q, "n": n,
                    "success": sum(r["success"] for r in xs) / n,
                    "false_done": sum(r["false_done"] for r in xs) / n,
                    "budget": sum((not r["claimed_done"]) and (not r["success"]) for r in xs) / n,
                    "illegal_per_step": sum(r["illegal"] for r in xs) / st,
                    "unread_per_step": sum(r["invalid"] for r in xs) / st,
                    "calls": calls / n, "s_per_call": sum(r["llm_seconds"] for r in xs) / calls,
                    "forced_per_call": sum(r.get("forced_answers", 0) for r in xs) / calls,
                    "out_tok_per_call": sum(r["completion_tokens"] for r in xs) / calls})
    return out


TEMPLATE = r"""<!doctype html>
<html lang="zh"><head><meta charset="utf-8"><title>H3：符号规划 vs 大模型（同一状态图）</title>
<style>
:root{color-scheme:light dark}
.viz-root{--s-swm:light-dark(#2a78d6,#3987e5);--s-legal:light-dark(#e87ba4,#d55181);--s-rag:light-dark(#008300,#008300);
  --ref:light-dark(#898781,#8a8984);--grid:light-dark(#e1e0d9,#2c2c2a);--axis:light-dark(#c3c2b7,#383835);
  --ink:light-dark(#0b0b0b,#ecebe7);--ink2:light-dark(#52514e,#a9a8a2);--surface:light-dark(#fcfcfb,#1a1a19);
  --border:light-dark(#e1e0d9,#2c2c2a);
  font-family:system-ui,-apple-system,"PingFang SC",sans-serif;color:var(--ink);background:var(--surface);padding:14px 16px 12px;font-size:13px}
body{margin:0;background:light-dark(#fcfcfb,#1a1a19)}
h1{font-size:15px;margin:0 0 4px;font-weight:600}h2{font-size:13.5px;margin:16px 0 4px;font-weight:600}
.sub{color:var(--ink2);margin:0 0 10px;line-height:1.55;max-width:1100px}
.legend{display:flex;gap:16px;flex-wrap:wrap;margin:0 0 8px}.legend span{display:inline-flex;align-items:center;gap:6px}
.grid{display:grid;gap:10px 14px}
.panel{border:1px solid var(--border);border-radius:8px;padding:6px 6px 2px;position:relative}
.panel .t{font-size:12px;color:var(--ink2);margin:0 0 2px 4px}
svg text{fill:var(--ink2);font-size:10.5px}
.tip{position:absolute;pointer-events:none;background:var(--surface);color:var(--ink);border:1px solid var(--border);border-radius:6px;
  padding:6px 8px;font-size:12px;line-height:1.5;box-shadow:0 2px 8px rgba(0,0,0,.15);display:none;z-index:2;white-space:nowrap}
details{margin-top:10px}summary{cursor:pointer;color:var(--ink2)}
table{border-collapse:collapse;margin-top:6px;font-size:12px}th,td{border-bottom:1px solid var(--border);padding:3px 8px;text-align:right}
th:first-child,td:first-child,td.l,th.l{text-align:left}th{color:var(--ink2);font-weight:500}
.sw{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:6px;vertical-align:-1px}
.note{color:var(--ink2);font-size:12px;margin-top:6px;max-width:1100px;line-height:1.5}
</style></head>
<body><div class="viz-root">
<h1>H3：同一状态图上，符号规划（SWM）vs 大模型 —— 任务成功率随任务步数</h1>
<p class="sub">__SUB__</p>
<div class="legend" id="legend"></div>
<div class="grid" id="grid"></div>
<details open><summary>数据表（成功率 [95% 置信区间] · n = 回合数）</summary><div id="table"></div></details>
<h2>知识不完整时（§10.7b）：知识库缺两条微波炉互锁</h2>
<p class="note" style="margin-top:0">给所有方法的知识库都缺“运行中的微波炉不能打开”“门开着不能启动”（§8.2 从失败中学到的两条）；
30 个任务都会撞上缺口，所有方法同一顺序，p = 1，q = 0。SWM 门控修复在任务之间保留学到的知识；大模型没有跨任务记忆。</p>
<div id="incomplete"></div>
<h2>大模型回合是怎么结束的</h2>
<div id="outcomes"></div>
<p class="note">成功 = 结束时目标全部成立；谎报完成 = 回答 done 时目标并不成立；步数用尽 = 预算 3L + 10 步耗完仍未完成。
非法动作只出现在 RAG（合法性检查方式只能从合法列表里选）；无法解析 = 回复里认不出任何动作意图（格式宽松，见 DESIGN §10.7）；
强制作答 = 思考超出预算（8192 token）被截断后，把已有思考交给模型、要求立即作答（思考模式才有）。</p>
</div>
<script>
const SUMMARY = __SUMMARY__, OUTCOMES = __OUTCOMES__, CONDS = __CONDS__, INCOMPLETE = __INCOMPLETE__;
const NAMES = __NAMES__;
const COLOR = {swm: "--s-swm", llm_legal: "--s-legal", llm_rag: "--s-rag", step_retry: "--ref", open_loop: "--ref"};
const SHAPE = {swm: "circle", llm_legal: "square", llm_rag: "triangle", step_retry: "none", open_loop: "none"};
const REFDASH = {step_retry: "6 3", open_loop: "2 3"};
const keyOf = r => r.method + "|" + r.variant;
const SERIES = [...new Map(SUMMARY.map(r => [keyOf(r), r])).values()]
  .sort((a, b) => ["swm","llm_legal","llm_rag","step_retry","open_loop"].indexOf(a.method) - ["swm","llm_legal","llm_rag","step_retry","open_loop"].indexOf(b.method) || (a.variant > b.variant ? 1 : -1))
  .map(r => ({key: keyOf(r), method: r.method, variant: r.variant, think: r.variant.includes("思考"),
              label: NAMES[r.method] + (r.variant ? `（${r.variant}）` : "")}));
const W = 420, H = 240, M = {l: 36, r: 12, t: 10, b: 38}, XMAX = 30;
const ns = "http://www.w3.org/2000/svg";
const el = (n, a, p) => { const e = document.createElementNS(ns, n); for (const k in a) e.setAttribute(k, a[k]); p && p.appendChild(e); return e; };
const X = v => M.l + (W - M.l - M.r) * v / XMAX, Y = v => M.t + (H - M.t - M.b) * (1 - v);
const pts = (s, p, q) => SUMMARY.filter(r => keyOf(r) === s.key && r.p === p && r.q === q).sort((a, b) => a.mean_L - b.mean_L);
const stroke = s => `var(${COLOR[s.method]})`;
// identical values would hide each other (e.g. both LLM baselines at 0%): dodge the coloured series a few px in x
const COLOURED = SERIES.filter(s => !REFDASH[s.method]);
const DX = Object.fromEntries(SERIES.map(s => [s.key, REFDASH[s.method] ? 0 : (COLOURED.indexOf(s) - (COLOURED.length - 1) / 2) * 4]));
const PX = (s, r) => X(r.mean_L) + DX[s.key];
const dash = s => REFDASH[s.method] || (s.think ? "5 3" : null);
function marker(s, x, y, g) {
  const col = stroke(s), ring = "var(--surface)", fill = s.think ? "var(--surface)" : col, sh = SHAPE[s.method];
  if (sh === "none") return;
  const common = {fill, stroke: s.think ? col : ring, "stroke-width": 2};
  if (sh === "circle") return el("circle", {cx: x, cy: y, r: 4.2, ...common}, g);
  if (sh === "square") return el("rect", {x: x - 4, y: y - 4, width: 8, height: 8, rx: 1.5, ...common}, g);
  return el("path", {d: `M${x},${y - 5} L${x + 4.6},${y + 3.6} L${x - 4.6},${y + 3.6} Z`, "stroke-linejoin": "round", ...common}, g);
}
const lg = document.getElementById("legend");
const modelOf = s => s.variant ? s.variant.split(" · ")[0] : "";
const MODELS = [...new Set(SERIES.map(modelOf).filter(Boolean))];
const LEG = [...new Map(SERIES.map(s => [s.method + "|" + s.think, s])).values()].map(s => ({...s,
  label: NAMES[s.method] + (s.method.startsWith("llm") ? (s.think ? "（思考）" : "（不思考）") : "")}));
for (const s of LEG) {
  const sp = document.createElement("span"); const svg = el("svg", {width: 28, height: 12}, sp);
  const a = {x1: 1, y1: 6, x2: 27, y2: 6, stroke: stroke(s), "stroke-width": REFDASH[s.method] ? 1.5 : 2};
  if (dash(s)) a["stroke-dasharray"] = dash(s);
  el("line", a, svg); marker(s, 14, 6, svg);
  sp.appendChild(document.createTextNode(s.label)); lg.appendChild(sp);
}
const grid = document.getElementById("grid"); grid.style.gridTemplateColumns = `repeat(${Math.min(CONDS.length, 2)}, minmax(0, 1fr))`;
for (const model of (MODELS.length ? MODELS : [""])) for (const [p, q] of CONDS) {
  const SER = SERIES.filter(s => !s.variant || modelOf(s) === model);
  const panel = document.createElement("div"); panel.className = "panel";
  panel.innerHTML = `<div class="t"><b>${model || ""}</b>　执行成功率 p = ${p} · 扰动概率 q = ${q}</div>`;
  const svg = el("svg", {viewBox: `0 0 ${W} ${H}`, width: "100%"}, panel);
  for (const v of [0, .25, .5, .75, 1]) {
    el("line", {x1: M.l, x2: W - M.r, y1: Y(v), y2: Y(v), stroke: v === 0 ? "var(--axis)" : "var(--grid)", "stroke-width": 1}, svg);
    el("text", {x: M.l - 5, y: Y(v) + 3.5, "text-anchor": "end"}, svg).textContent = `${v * 100}%`;
  }
  for (const v of [0, 5, 10, 15, 20, 25, 30]) el("text", {x: X(v), y: H - M.b + 13, "text-anchor": "middle"}, svg).textContent = v;
  el("text", {x: (M.l + W - M.r) / 2, y: H - 4, "text-anchor": "middle"}, svg).textContent = "任务步数 L（名义计划长度，区间平均）";
  for (const s of COLOURED.filter(s => SER.includes(s))) {     // 95% CI as thin whiskers (bands turn muddy)
    for (const r of pts(s, p, q)) {
      el("line", {x1: PX(s, r), x2: PX(s, r), y1: Y(r.ci[0]), y2: Y(r.ci[1]), stroke: stroke(s), "stroke-width": 1, opacity: 0.55}, svg);
      for (const c of r.ci) el("line", {x1: PX(s, r) - 2.5, x2: PX(s, r) + 2.5, y1: Y(c), y2: Y(c), stroke: stroke(s), "stroke-width": 1, opacity: 0.55}, svg);
    }
  }
  for (const s of SER.slice().reverse()) {               // SWM last = on top
    const ps = pts(s, p, q); if (!ps.length) continue;
    const a = {points: ps.map(r => `${PX(s, r)},${Y(r.success)}`).join(" "), fill: "none", stroke: stroke(s),
               "stroke-width": REFDASH[s.method] ? 1.5 : 2, "stroke-linejoin": "round", "stroke-linecap": "round"};
    if (dash(s)) a["stroke-dasharray"] = dash(s);
    el("polyline", a, svg);
    for (const r of ps) marker(s, PX(s, r), Y(r.success), svg);
  }
  const cross = el("line", {y1: M.t, y2: H - M.b, stroke: "var(--axis)", "stroke-width": 1, visibility: "hidden"}, svg);
  const tip = document.createElement("div"); tip.className = "tip"; panel.appendChild(tip);
  const bins = [...new Map(SUMMARY.filter(r => r.p === p && r.q === q && r.method === "swm").map(r => [r.bin[0], r])).values()].sort((a, b) => a.mean_L - b.mean_L);
  svg.addEventListener("mousemove", e => {
    const b = svg.getBoundingClientRect(), x = (e.clientX - b.left) * W / b.width;
    let best = bins[0]; for (const r of bins) if (Math.abs(X(r.mean_L) - x) < Math.abs(X(best.mean_L) - x)) best = r;
    cross.setAttribute("x1", X(best.mean_L)); cross.setAttribute("x2", X(best.mean_L)); cross.setAttribute("visibility", "visible");
    const lines = SER.map(s => { const r = pts(s, p, q).find(z => z.bin[0] === best.bin[0]);
      return r ? `${s.label}：<b>${(100 * r.success).toFixed(0)}%</b> <span style="opacity:.7">[${(100 * r.ci[0]).toFixed(0)}–${(100 * r.ci[1]).toFixed(0)}] n=${r.n}</span>` : ""; }).filter(Boolean);
    tip.innerHTML = `步数 ${best.bin[0]}–${best.bin[1]}<br>${lines.join("<br>")}`; tip.style.display = "block";
    const px = (X(best.mean_L) / W) * b.width; tip.style.left = Math.max(0, Math.min(px + 12, b.width - tip.offsetWidth)) + "px"; tip.style.top = "28px";
  });
  svg.addEventListener("mouseleave", () => { tip.style.display = "none"; cross.setAttribute("visibility", "hidden"); });
  grid.appendChild(panel);
}
const binsAll = [...new Set(SUMMARY.map(r => r.bin.join("–")))].sort((a, b) => parseInt(a) - parseInt(b));
let html = "<table><tr><th>条件</th><th class=l>方法</th>" + binsAll.map(b => `<th>${b} 步</th>`).join("") + "</tr>";
for (const [p, q] of CONDS) for (const s of SERIES) {
  html += `<tr><td class="l">p=${p} q=${q}</td><td class="l">${s.label}</td>` + binsAll.map(b => {
    const r = pts(s, p, q).find(z => z.bin.join("–") === b);
    return `<td>${r ? `${(100 * r.success).toFixed(0)}% [${(100 * r.ci[0]).toFixed(0)}–${(100 * r.ci[1]).toFixed(0)}] n=${r.n}` : "—"}</td>`; }).join("") + "</tr>";
}
document.getElementById("table").innerHTML = html + "</table>";
let oh = "<table><tr><th>条件</th><th class=l>方法</th><th>回合</th><th>成功</th><th>谎报完成</th><th>步数用尽</th><th>非法动作 / 步</th><th>无法解析 / 步</th><th>平均调用</th><th>秒 / 调用</th><th>输出 token / 调用</th><th>强制作答 / 调用</th></tr>";
for (const o of OUTCOMES) {
  const pct = v => `${(100 * v).toFixed(0)}%`;
  oh += `<tr><td class="l">p=${o.p} q=${o.q}</td><td class="l"><span class="sw" style="background:var(${COLOR[o.method]})"></span>${NAMES[o.method]}（${o.variant}）</td>`
     + `<td>${o.n}</td><td>${pct(o.success)}</td><td>${pct(o.false_done)}</td><td>${pct(o.budget)}</td><td>${o.illegal_per_step.toFixed(2)}</td>`
     + `<td>${o.unread_per_step.toFixed(2)}</td><td>${o.calls.toFixed(1)}</td><td>${o.s_per_call.toFixed(2)}</td><td>${o.out_tok_per_call.toFixed(0)}</td><td>${(100 * o.forced_per_call).toFixed(0)}%</td></tr>`;
}
document.getElementById("outcomes").innerHTML = oh + "</table>";
if (INCOMPLETE.length) {
  const col = m => m.startsWith("swm") ? "--s-swm" : COLOR[m];
  let ih = "<table><tr><th class=l>方法</th><th>成功</th><th>前一半任务</th><th>后一半任务</th><th>平均步数</th><th>接受的补丁（正确 / 全部）</th>"
         + "<th>撞上缺口的回合</th><th>之后自己改正（先停机再开门）</th><th>“运行中开门”的无效尝试</th></tr>";
  for (const r of INCOMPLETE) {
    const sw = r.method === "swm_none" ? "var(--ref)" : `var(${col(r.method)})`;
    ih += `<tr><td class="l"><span class="sw" style="background:${sw}"></span>${r.label}</td>`
        + `<td>${r.success}/${r.n} <span style="opacity:.7">[${(100 * r.ci[0]).toFixed(0)}–${(100 * r.ci[1]).toFixed(0)}%]</span></td>`
        + `<td>${r.first}/${r.half}</td><td>${r.second}/${r.n - r.half}</td><td>${r.steps.toFixed(1)}</td>`
        + `<td>${r.method === "swm_repair" ? `${r.patches_ok} / ${r.patches}` : "—"}</td>`
        + `<td>${r.gap_hit ?? "—"}</td><td>${r.gap_fixed ?? "—"}</td><td>${r.gap_attempts ?? "—"}</td></tr>`;
  }
  document.getElementById("incomplete").innerHTML = ih + "</table>";
}
</script></body></html>"""


def build(outdir: str = "docs/llm", curve: str = CURVE) -> str:
    data = load(outdir, curve)
    S, O = summarize(data["rows"]), outcomes(data["rows"])
    runs = "；".join(f"{r['variant']}：{r['tasks']} 个任务、{r['episodes']} 回合、{r['seconds']} 秒" for r in data["runs"])
    sub = ("§10.5 的同一批长任务（双臂厨房，先验领域 v0.1），同一世界（真实规则 + 执行器失败 + 有人改动环境）、同一随机流、"
           "同一步数预算 3L + 10；大模型与 SWM 拿到同样的知识（PDDL 文本）和同样的每步观察，区别只在由谁决定下一步。"
           f"每行一个模型；竖线 = 95% Wilson 置信区间（4B 思考每个区间只有 2 个任务，区间很宽）；重合的点左右错开几个像素；虚线空心 = 思考模式；灰色虚线 = 参照（单步重试、开环），无噪声时与 SWM 重合在 100%。运行：{runs}。")
    html = (TEMPLATE.replace("__SUMMARY__", json.dumps(S, ensure_ascii=False)).replace("__OUTCOMES__", json.dumps(O, ensure_ascii=False))
            .replace("__CONDS__", json.dumps(data["conditions"])).replace("__NAMES__", json.dumps(NAMES, ensure_ascii=False))
            .replace("__SUB__", sub).replace("__INCOMPLETE__", json.dumps(incomplete_rows(outdir), ensure_ascii=False)))
    with open(os.path.join(outdir, "h3.html"), "w") as f:
        f.write(html)
    with open(os.path.join(outdir, "h3.md"), "w") as f:
        f.write(markdown(S, O, data))
    return html


def incomplete_rows(outdir: str) -> List[dict]:
    try:
        from .h3_incomplete import summary
        return summary(outdir)
    except Exception:                      # noqa: BLE001 — the section is optional
        return []


def markdown(S: List[dict], O: List[dict], data: dict) -> str:
    keys = []
    for r in S:
        k = (r["method"], r["variant"])
        if k not in keys:
            keys.append(k)
    order = list(NAMES)
    keys.sort(key=lambda k: (order.index(k[0]), k[1]))
    label = lambda k: NAMES[k[0]] + (f"（{k[1]}）" if k[1] else "")
    bins = sorted({tuple(r["bin"]) for r in S})
    lines = ["# H3：同一状态图上，符号规划 vs 大模型", "", "由 `python3 -m swm.h3_report` 生成（数据见 docs/llm/llm-*.json 与 docs/longhorizon/curve-v0.json）。", ""]
    for p, q in data["conditions"]:
        lines += [f"## p = {p}，q = {q}", "", "| 方法 | " + " | ".join(f"{a}–{b} 步" for a, b in bins) + " |", "|---|" + "---|" * len(bins)]
        for k in keys:
            cells = []
            for b in bins:
                r = next((x for x in S if (x["method"], x["variant"]) == k and x["p"] == p and x["q"] == q and tuple(x["bin"]) == b), None)
                cells.append(f"{100 * r['success']:.0f}% [{100 * r['ci'][0]:.0f}, {100 * r['ci'][1]:.0f}] n={r['n']}" if r else "—")
            lines.append(f"| {label(k)} | " + " | ".join(cells) + " |")
        lines.append("")
    lines += ["## 大模型回合怎么结束", "", "| 条件 | 方法 | 回合 | 成功 | 谎报完成 | 步数用尽 | 非法动作/步 | 无法解析/步 | 平均调用 | 秒/调用 | 输出 token/调用 | 强制作答/调用 |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for o in O:
        lines.append(f"| p={o['p']} q={o['q']} | {NAMES[o['method']]}（{o['variant']}） | {o['n']} | {100 * o['success']:.0f}% | "
                     f"{100 * o['false_done']:.0f}% | {100 * o['budget']:.0f}% | {o['illegal_per_step']:.2f} | {o['unread_per_step']:.2f} | "
                     f"{o['calls']:.1f} | {o['s_per_call']:.2f} | {o['out_tok_per_call']:.0f} | {100 * o['forced_per_call']:.0f}% |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":  # pragma: no cover
    build()
    print("wrote docs/llm/h3.html, docs/llm/h3.md")
