"""One HTML page for §10.12 data v1: zero-shot vs LoRA fine-tuned Qwen3.5-4B (with / without the unsure class), on
tier (b) original LIBERO (330 states) and tier (c) LIBERO-PRO official inits (216 states, task + swap). Reuses the
zero-shot page's statistics and charts (swm/vlm_report.py). Local copies of the PPU outputs:

  docs/libero/perception/{frames.json, frames-pro.json, frames/, vlm-<m>.jsonl, pro-vlm-<m>.jsonl,
                          ft-<m>-train.log, vlm-chain.log, vlm-chain-v1b.log, vlm-data-v1-stats.txt}

    python3 -m swm.vlm_ft_report     → docs/libero/perception/vlm-finetune-v1.html
"""
from __future__ import annotations

import ast
import html
import json
import os
import re
from typing import Dict, List

from . import vlm_report as R
from .libero_perception import OUT

FT = [("q35-4b-v1", "4B 微调（含不确定）"), ("q35-4b-v1-nounsure", "4B 微调（去掉不确定）")]
R.MODELS = [("geometric", "几何管线（仿真分割）"), ("qwen35-4b", "4B 零样本"), ("qwen4-35b", "35B-A3B 零样本")] + FT
R.COLORS.update({"qwen35-4b": "var(--chart-1,#2563eb)", "qwen4-35b": "var(--chart-2,#d97706)",
                 "q35-4b-v1": "var(--chart-4,#7c3aed)", "q35-4b-v1-nounsure": "var(--chart-5,#db2777)"})
STATE = ("open", "closed", "device_on", "in_hand")


def load_pro() -> Dict[str, List[dict]]:
    out = {}
    for m, _ in R.MODELS[1:]:
        p = os.path.join(OUT, f"pro-vlm-{m}.jsonl")
        if os.path.exists(p):
            out[m] = [json.loads(l) for l in open(p)]
    return out


def latencies() -> Dict[str, dict]:
    out = {}
    for f in ("vlm-chain.log", "vlm-chain-v1b.log"):
        p = os.path.join(OUT, f)
        if os.path.exists(p):
            for line in open(p):
                if line.startswith("{'model'"):
                    d = ast.literal_eval(line.strip())
                    out[d["model"]] = d
    return out


def curves() -> str:
    """val_loss against step for both fine-tuning runs."""
    series = {}
    for m, _ in FT:
        p = os.path.join(OUT, f"ft-{m}-train.log")
        if os.path.exists(p):
            series[m] = [(int(a), float(b)) for a, b in re.findall(r"step (\d+) val_loss ([\d.]+)", open(p).read())]
    if not series:
        return "<div class='muted'>（训练日志未拉回）</div>"
    W, H, L, B = 520, 180, 50, 26
    xmax = max(s for v in series.values() for s, _ in v) or 1
    ymax = max(y for v in series.values() for _, y in v) * 1.1
    out = [f'<svg viewBox="0 0 {W + L + 20} {H + B + 10}" width="100%" style="max-width:640px" role="img" aria-label="验证损失">']
    for t in range(5):
        y = H - H * t / 4
        out.append(f'<line x1="{L}" x2="{L + W}" y1="{y}" y2="{y}" stroke="var(--border,#e5e5e5)"/>'
                   f'<text x="{L - 6}" y="{y + 3}" font-size="10" text-anchor="end" fill="var(--muted-foreground,#737373)">'
                   f'{ymax * t / 4:.3f}</text>')
    for m, pts in series.items():
        xy = " ".join(f"{L + W * s / xmax:.1f},{H - H * y / ymax:.1f}" for s, y in pts)
        out.append(f'<polyline points="{xy}" fill="none" stroke="{R.COLORS[m]}" stroke-width="2"/>')
        for s, y in pts:
            out.append(f'<circle cx="{L + W * s / xmax:.1f}" cy="{H - H * y / ymax:.1f}" r="2.5" fill="{R.COLORS[m]}"/>')
    for s in sorted({s for v in series.values() for s, _ in v}):
        out.append(f'<text x="{L + W * s / xmax:.1f}" y="{H + 16}" font-size="10" text-anchor="middle" '
                   f'fill="var(--muted-foreground,#737373)">{s}</text>')
    out.append("</svg>")
    return R.legend(list(series)) + "".join(out)


def table3(st: Dict[str, Dict[str, dict]]) -> str:
    ms = [m for m, _ in R.MODELS if m in st]
    head = "".join(f'<th colspan="3">{html.escape(n)}</th>' for m, n in R.MODELS if m in st)
    sub = "".join("<th>判错</th><th>不确定</th><th>真召回</th>" for _ in ms)
    body = []
    for p, label in R.PREDS:
        s0 = st[ms[0]][p]
        cells = []
        for m in ms:
            s = st[m][p]
            cells.append(f'<td{" class=bad" if s["wrong_rate"] >= 0.05 else (" class=ok" if s["wrong_rate"] < 0.01 else "")}>'
                         f'{s["wrong_rate"] * 100:.1f}%</td><td>{s["U_rate"] * 100:.1f}%</td><td>{s["recall"] * 100:.1f}%</td>')
        body.append(f'<tr><td class="l">{html.escape(label)}</td><td>{s0["pos"]}/{s0["n"]}</td>{"".join(cells)}</tr>')
    return (f'<table><thead><tr><th rowspan="2" class="l">谓词</th><th rowspan="2">真/总</th>{head}</tr>'
            f'<tr>{sub}</tr></thead><tbody>{"".join(body)}</tbody></table>')


def kind_table(pro: Dict[str, List[dict]]) -> str:
    """Tier (c) split by perturbation kind: wrong / unsure rate over all atoms and over state predicates."""
    fr = {r["seed"]: r for r in json.load(open(os.path.join(OUT, "frames-pro.json")))["rows"]}
    kinds = sorted({r["kind"] for r in fr.values()})
    rows = []
    for m, n in R.MODELS[1:]:
        if m not in pro:
            continue
        cells = []
        for k in kinds:
            st = R.stats([r for r in pro[m] if fr[r["seed"]]["kind"] == k])
            tot = sum(v["n"] for v in st.values())
            sn = sum(st[p]["n"] for p in STATE if p in st)
            cells.append(f'<td>{sum(v["wrong"] for v in st.values()) / tot * 100:.1f}%</td>'
                         f'<td>{sum(st[p]["wrong"] for p in STATE if p in st) / sn * 100:.1f}%</td>'
                         f'<td>{sum(v["U"] for v in st.values()) / tot * 100:.1f}%</td>')
        rows.append(f'<tr><td class="l">{html.escape(n)}</td>{"".join(cells)}</tr>')
    names = {"swap": "位置扰动（Pos）", "task": "任务扰动（Task）"}
    head = "".join(f'<th colspan="3">{names.get(k, k)}（{sum(1 for r in fr.values() if r["kind"] == k)} 帧）</th>' for k in kinds)
    sub = "<th>全部判错</th><th>状态类判错</th><th>不确定</th>" * len(kinds)
    return f'<table><thead><tr><th rowspan="2" class="l">模型</th>{head}</tr><tr>{sub}</tr></thead><tbody>{"".join(rows)}</tbody></table>'


VERDICT = """<h4>结论（600 步版本；1,200 步版本在跑，出结果后补充）</h4><ul>
<li><b>只用原版 LIBERO 数据微调，4B 从"最差"变成"最好"</b>：原版 LIBERO 上状态类谓词判错率从 9.8–26.7% 降到 0–0.1%。抽屉开着时认出的比例 14% → 100%，灶台开着 17% → 96%（另有 4% 答"不确定"）。35B 零样本对应是 63% 和 54%。</li>
<li><b>到了训练没见过的 PRO 场景（官方初始状态，位置扰动和任务扰动）仍然可靠</b>：所有谓词判错率 ≤ 0.8%。35B 零样本在同一批帧上，抽屉判错 6.3%、开着时认出 45%，手里拿着判错 2.9%。</li>
<li><b>遇到没见过的布局会更多地说"不确定"</b>：原版 LIBERO 上答"不确定"的比例是 0–4%，到 PRO 升到 3–11%，判错率仍然很低。这正是 S2 需要的行为：不确定的事实交给惯性和重新观察处理，不会被当成错误事实写进状态。</li>
<li><b>"不确定"类别的作用：方向一致，幅度小</b>：去掉这个类别的对照组从不答"不确定"，判错率略高（原版灶台 1.2% vs 0.0%，PRO 放在…上 1.0% vs 0.8%，PRO 手里拿着 0.3% vs 0.0%）。样本少，只能算方向一致的初步证据，1,200 步的两组会再比一次。</li>
<li><b>还没回答的</b>：
  <ul>
  <li><b>PRO 层只问了原版词表（35 个问题）</b>：PRO 任务的目标原子 <code>on(x, rack)</code>、<code>on(x, stove_front)</code>、<code>in_hand(plate)</code>、<code>in(wine, bowl)</code> 模型从来没被问过，所以"PRO 上判错 ≤ 0.8%"只对问到的子集成立。按 PRO 词表重新打分（没问过的原子按"否"算），状态类判错 0.2% → 0.5%，on 0.8% → 0.9%；差别小只是因为这些原子在 216 帧里很少为真，并不说明模型会判。由监控会话独立重算发现，下一轮（数据 v2）补上。</li>
  <li>原版 LIBERO 测试集和训练数据来自同一个场景、同样的外观，只是种子不同，接近同分布测试，接近满分不意外。</li>
  <li>真正考验泛化的物体外观扰动（黄柜子、白瓶子……）还没测，要先让仿真世界代码支持变体资产。</li>
  <li>PRO 测试集里状态为真的样本很少（抽屉开 22 帧、灶台开 3 帧），这几项的召回率置信区间很宽。</li>
  <li>速度：微调 4B 单次请求 1.6 秒，零样本 4B 2.2 秒，35B 3.2 秒。</li>
  </ul></li>
</ul>"""


def build(path: str = os.path.join(OUT, "vlm-finetune-v1.html")) -> str:
    data = R.load()
    st = {m: R.stats(rows) for m, rows in data.items()}
    pro = load_pro()
    stp = {m: R.stats(rows) for m, rows in pro.items()}
    lat = latencies()
    ms = [m for m, _ in R.MODELS if m in st]
    msp = [m for m, _ in R.MODELS if m in stp]

    def overall(s, keys, key):
        tot = sum(s[p]["n"] for p in keys if p in s)
        return sum(s[p][key] for p in keys if p in s) / max(1, tot)

    kpi = []
    for m, n in R.MODELS[1:]:
        if m not in st:
            continue
        L = lat.get(m, {})
        kpi.append(f'<div class="card kpi"><div class="t">{html.escape(n)} · 状态类谓词判错率（原版 LIBERO）</div>'
                   f'<div class="v">{overall(st[m], STATE, "wrong") * 100:.1f}%</div>'
                   f'<div class="t">不确定 {overall(st[m], STATE, "U") * 100:.1f}% · 全部原子判错 '
                   f'{overall(st[m], list(st[m]), "wrong") * 100:.1f}%'
                   + (f' · 单路 {L["median_s"]:.1f} s' if "median_s" in L else "") + '</div></div>')
    stats_txt = ""
    p = os.path.join(OUT, "vlm-data-v1-stats.txt")
    if os.path.exists(p):
        stats_txt = html.escape(open(p).read())
    body = f"""
<h1>VLM 感知微调 v1：只用原版 LIBERO 数据训练的 Qwen3.5-4B</h1>
<div class="muted">DESIGN §10.12 · 2026-12-05 · 训练数据 18,089 帧（491 个回合，种子 20000+，原版 LIBERO 外观），LoRA r=32（语言 + 视觉），600 步 × 每批 8 · 测试：(b) 原版 LIBERO 330 帧，(c) LIBERO-PRO 官方初始状态 216 帧</div>
<div class="card" id="verdict">{VERDICT}</div>
<div class="kpis">{"".join(kpi)}</div>

<h2>(b) 原版 LIBERO：判错率（越低越好；"不确定"不算错）</h2>
{R.legend(ms)}<div class="card">{R.bars(st, "wrong_rate", "判错率", 0.3)}</div>
<h2>(b) 原版 LIBERO：真值召回</h2>
{R.legend(ms)}<div class="card">{R.bars(st, "recall", "真值召回", 1.0)}</div>
<h2>(b) 逐谓词明细</h2>
<div class="card">{table3(st)}<div class="muted small" style="margin-top:6px">绿色：判错 &lt; 1%（验收线）；红色：≥ 5%。几何管线的分割来自仿真器，抽屉阈值样本内标定，仅作参照。</div></div>

<h2>(c) LIBERO-PRO 官方初始状态（训练时完全未接触）</h2>
{R.legend(msp)}<div class="card">{R.bars(stp, "wrong_rate", "PRO 判错率", 0.3) if stp else "（尚无结果）"}</div>
<div class="card">{table3(stp) if stp else ""}
<div class="muted small" style="margin-top:6px">这批状态按 PRO 任务的流程采出，状态为真的样本很少：抽屉开着 22 帧、灶台开着 3 帧、手里拿着 37 帧。"真召回"的置信区间很宽。物体外观扰动（Obj）暂未测：仿真世界代码写死了物体名，变体资产（黄柜子等）需要先改代码。</div></div>
<div class="card">{kind_table(pro) if pro else ""}</div>

<h2>训练：验证损失（972 帧验证集中的 64 帧子集）</h2>
<div class="card">{curves()}</div>

<h2>例子（原版 LIBERO）</h2>
<div class="grid2">{R.examples(data)}</div>

<h2>数据与防泄漏</h2>
<div class="card"><ul>
<li>训练数据只来自原版 LIBERO-goal 场景：随机合法技能游走（种子 20000–20490，与测试集 1000–1059 不重叠），每个状态再派生 2 个随机设置抽屉 / 灶台旋钮的副本。不用任何 LIBERO-PRO 文件、变体资产或初始状态（§10.12 规则 1–4）。</li>
<li>"不确定"标签自动生成：物体在两个相机里都几乎看不到，或抽屉处在判定阈值附近（−0.05 &lt; q &lt; −0.015），或旋钮在 0.4–0.6 之间。去掉不确定的对照组把这些标签改回仿真器真值，其余完全相同。</li>
<li>选模型、停训练只看同分布验证集；PRO 只在最后测一次。</li>
<li>共享盘配额满导致 600 个回合里丢了 109 个，用剩下的 491 个完整回合训练（逐行校验无损坏）。</li>
</ul><pre class="small">{stats_txt}</pre></div>
"""
    page = (f'<!doctype html><html lang="zh"><head><meta charset="utf-8"><title>VLM 感知微调 v1</title>'
            f'<style>{R.CSS}</style></head><body>{body}</body></html>')
    with open(path, "w") as f:
        f.write(page)
    print(f"{path}  {len(page) / 1024:.0f} KB")
    return path


def summary() -> None:
    for name, data in (("b", R.load()), ("c", load_pro())):
        for m, rows in data.items():
            s = R.stats(rows)
            print(name, m, {p: (round(v["wrong_rate"] * 100, 1), round(v["U_rate"] * 100, 1), round(v["recall"] * 100, 1))
                            for p, v in s.items()})
    print(latencies())


if __name__ == "__main__":  # pragma: no cover
    import sys
    {"build": build, "summary": summary}[sys.argv[1] if len(sys.argv) > 1 else "build"]()
