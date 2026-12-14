"""One HTML page for the zero-shot VLM perception test (DESIGN §10.12): Qwen3.5-4B vs Qwen4-35B-A3B vs the geometric
stage, on the same 330 LIBERO keyframes. Reads the local copies of the PPU outputs:

  docs/libero/perception/{frames.json, frames/, vlm-<model>.jsonl, geometric-v0.json, vlm-chain.log}

    python3 -m swm.vlm_report            → docs/libero/perception/vlm-zero-shot.html
"""
from __future__ import annotations

import ast
import base64
import html
import io
import json
import os
import re
import sys
from typing import Dict, List

from .libero_perception import DEFAULT_TH, OUT, grounded_atoms, redecide
from .vlm_perception import IMG_DIR, NAME, questions

MODELS = [("geometric", "几何管线（仿真分割）"), ("qwen35-4b", "Qwen3.5-4B"), ("qwen4-35b", "Qwen4-35B-A3B")]
COLORS = {"geometric": "var(--chart-3,#16a34a)", "qwen35-4b": "var(--chart-1,#2563eb)", "qwen4-35b": "var(--chart-2,#d97706)"}
PREDS = [("on", "on（放在…上）"), ("in", "in（在…里）"), ("in_hand", "in_hand（夹在手里）"),
         ("open", "open（抽屉开）"), ("closed", "closed（抽屉关）"), ("device_on", "device_on（灶台开）")]


def load() -> Dict[str, List[dict]]:
    keys = {(r["seed"], r["layout"], r["k"]) for r in json.load(open(os.path.join(OUT, "frames.json")))["rows"]}
    geo = [r for r in json.load(open(os.path.join(OUT, "geometric-v0.json")))["rows"]
           if (r["seed"], r["layout"], r["k"]) in keys]
    out = {"geometric": redecide(geo, DEFAULT_TH)}
    for m, _ in MODELS[1:]:
        p = os.path.join(OUT, f"vlm-{m}.jsonl")
        if os.path.exists(p):
            out[m] = [json.loads(l) for l in open(p)]
    return out


def stats(rows: List[dict]) -> Dict[str, dict]:
    st: Dict[str, dict] = {}
    for r in rows:
        O, T, U = ({tuple(a) for a in r[k]} for k in ("oracle", "true", "unknown"))
        for a in grounded_atoms():
            s = st.setdefault(a[0], dict(n=0, pos=0, neg=0, U=0, wrong=0, tp=0, fp=0, fn=0))
            truth = a in O
            s["n"] += 1
            s["pos" if truth else "neg"] += 1
            if a in U:
                s["U"] += 1
            elif (a in T) != truth:
                s["wrong"] += 1
                s["fp" if a in T else "fn"] += 1
            elif truth:
                s["tp"] += 1
    for s in st.values():
        s["wrong_rate"] = s["wrong"] / s["n"]
        s["U_rate"] = s["U"] / s["n"]
        s["recall"] = s["tp"] / max(1, s["pos"])           # true atoms answered "yes"
        s["fpr"] = s["fp"] / max(1, s["neg"])              # false atoms answered "yes" (hallucination)
    return st


def latency() -> Dict[str, dict]:
    p = os.path.join(OUT, "vlm-chain.log")
    out = {}
    if os.path.exists(p):
        for line in open(p):
            if line.startswith("{'model'"):
                d = ast.literal_eval(line.strip())
                out[d["model"]] = d
    for m, _ in MODELS[1:]:
        rows = [json.loads(l) for l in open(os.path.join(OUT, f"vlm-{m}.jsonl"))] if os.path.exists(
            os.path.join(OUT, f"vlm-{m}.jsonl")) else []
        if rows:
            out.setdefault(m, {})["prompt_tokens"] = sorted(r["prompt_tokens"] for r in rows)[len(rows) // 2]
            out[m]["completion_tokens"] = sorted(r["completion_tokens"] for r in rows)[len(rows) // 2]
    return out


def img(rel: str, size: int = 240) -> str:
    from PIL import Image
    im = Image.open(os.path.join(IMG_DIR, rel)).convert("RGB").resize((size, size))
    b = io.BytesIO()
    im.save(b, "JPEG", quality=72)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()


def bars(st: Dict[str, Dict[str, dict]], key: str, title: str, pct_max: float) -> str:
    """Grouped horizontal bars: one group per predicate, one bar per method."""
    ms = [m for m, _ in MODELS if m in st]
    row_h, bar_h, left, width = 14 * len(ms) + 14, 12, 150, 520
    h = row_h * len(PREDS) + 30
    out = [f'<svg viewBox="0 0 {left + width + 60} {h}" width="100%" role="img" aria-label="{html.escape(title)}">']
    for gx in (0, 0.25, 0.5, 0.75, 1.0):
        x = left + width * gx
        out.append(f'<line x1="{x}" x2="{x}" y1="0" y2="{h - 22}" stroke="var(--border,#e5e5e5)"/>'
                   f'<text x="{x}" y="{h - 8}" font-size="10" text-anchor="middle" fill="var(--muted-foreground,#737373)">'
                   f'{gx * pct_max * 100:.0f}%</text>')
    for i, (p, label) in enumerate(PREDS):
        y0 = i * row_h + 4
        out.append(f'<text x="{left - 8}" y="{y0 + row_h / 2}" font-size="11" text-anchor="end" '
                   f'dominant-baseline="middle" fill="var(--foreground,#171717)">{html.escape(label)}</text>')
        for j, m in enumerate(ms):
            v = st[m].get(p, {}).get(key, 0)
            w = width * min(1.0, v / pct_max)
            y = y0 + j * 14
            out.append(f'<rect x="{left}" y="{y}" width="{max(w, 0.5):.1f}" height="{bar_h}" rx="2" fill="{COLORS[m]}"/>'
                       f'<text x="{left + w + 4:.1f}" y="{y + bar_h - 2}" font-size="10" '
                       f'fill="var(--muted-foreground,#737373)">{v * 100:.1f}%</text>')
    out.append("</svg>")
    return "".join(out)


def legend(ms) -> str:
    return '<div class="legend">' + "".join(
        f'<span><i style="background:{COLORS[m]}"></i>{html.escape(n)}</span>' for m, n in MODELS if m in ms) + "</div>"


def table(st: Dict[str, Dict[str, dict]]) -> str:
    ms = [m for m, _ in MODELS if m in st]
    head = "".join(f'<th colspan="4">{html.escape(n)}</th>' for m, n in MODELS if m in st)
    sub = "".join("<th>判错</th><th>不确定</th><th>真召回</th><th>误报</th>" for _ in ms)
    body = []
    for p, label in PREDS:
        s0 = st[ms[0]][p]
        cells = []
        for m in ms:
            s = st[m][p]
            def c(v, bad=None):
                cls = ' class="bad"' if bad and v >= bad else ""
                return f"<td{cls}>{v * 100:.1f}%</td>"
            cells.append(c(s["wrong_rate"], 0.05) + c(s["U_rate"]) + c(s["recall"]) + c(s["fpr"], 0.05))
        body.append(f'<tr><td class="l">{html.escape(label)}</td><td>{s0["pos"]}/{s0["n"]}</td>{"".join(cells)}</tr>')
    return (f'<table><thead><tr><th rowspan="2" class="l">谓词</th><th rowspan="2">真/总</th>{head}</tr>'
            f'<tr>{sub}</tr></thead><tbody>{"".join(body)}</tbody></table>')


def examples(data: Dict[str, List[dict]]) -> str:
    frames = {(r["seed"], r["layout"], r["k"]): r for r in json.load(open(os.path.join(OUT, "frames.json")))["rows"]}
    by = {m: {(r["seed"], r["layout"], r["k"]): r for r in rows} for m, rows in data.items()}
    picks = []
    def first(pred):
        for k, f in sorted(frames.items()):
            if pred(f) and k not in [p[0] for p in picks]:
                return k
    for title, pred, atoms in [
        ("灶台开着", lambda f: ["device_on", "stove"] in f["oracle"], lambda f: [("device_on", "stove")]),
        ("抽屉拉开", lambda f: any(a[0] == "open" for a in f["oracle"]),
         lambda f: [tuple(a) for a in f["oracle"] if a[0] == "open"]),
        ("手里拿着东西", lambda f: any(a[0] == "in_hand" for a in f["oracle"]) and f["k"] > 2,
         lambda f: [tuple(a) for a in f["oracle"] if a[0] in ("in_hand",)]),
        ("东西在抽屉里", lambda f: any(a[0] == "in" for a in f["oracle"]),
         lambda f: [tuple(a) for a in f["oracle"] if a[0] == "in"]),
    ]:
        k = first(pred)
        if k:
            picks.append((k, title, atoms(frames[k])))
    q = {a: txt for txt, a in questions()}
    cards = []
    for k, title, atoms in picks:
        f = frames[k]
        rows = []
        for a in atoms:
            truth = tuple(a) in {tuple(x) for x in f["oracle"]}
            cells = []
            for m, n in MODELS:
                r = by.get(m, {}).get(k)
                if r is None:
                    continue
                T, U = {tuple(x) for x in r["true"]}, {tuple(x) for x in r["unknown"]}
                v = "不确定" if a in U else ("是" if a in T else "否")
                ok = (a not in U) and ((a in T) == truth)
                cells.append(f'<td class="{"ok" if ok else ("unk" if a in U else "bad")}">{v}</td>')
            rows.append(f'<tr><td class="l">{html.escape(q.get(a, str(a)))}</td><td>{"是" if truth else "否"}</td>'
                        f'{"".join(cells)}</tr>')
        heads = "".join(f"<th>{html.escape(n.split('（')[0])}</th>" for m, n in MODELS if m in by)
        cards.append(f'<div class="ex"><h4>{html.escape(title)} <span class="muted">· 回合 {k[0]}，第 {k[2]} 步后'
                     f'（{html.escape(f["after"])}）</span></h4><div class="imgs">'
                     f'<figure><img src="{img(f["images"]["agentview"])}"><figcaption>前视相机</figcaption></figure>'
                     f'<figure><img src="{img(f["images"]["robot0_eye_in_hand"])}"><figcaption>腕部相机</figcaption></figure>'
                     f'</div><table class="small"><thead><tr><th class="l">问题</th><th>真值</th>{heads}</tr></thead>'
                     f'<tbody>{"".join(rows)}</tbody></table></div>')
    return "".join(cards)


VERDICT = """<h4>结论（2026-12-05 这一轮）</h4><ul>
<li><b>两个模型零样本都达不到符号状态要用的可靠度，而且都几乎不会说"不确定"</b>：4B 在 11,550 个回答里一次 unsure 都没有，35B 只有 18 次。按设计，感知应该"宁可不确定，也不要判错"，两个模型都没做到。</li>
<li><b>几何类谓词交给几何管线</b>：on / in / in_hand 上几何管线的判错率都在 0.6% 以下。35B 的 on 判错 1.1%，接近几何；4B 是 7.9%。</li>
<li><b>状态类谓词正是 VLM 的短板，也是微调的目标</b>：抽屉开着时，4B 只认出 14%，35B 认出 63%。灶台开着时，4B 只认出 17%，35B 认出 54%。两者的错误都集中在"明明开着却答关着"。</li>
<li><b>35B-A3B 并不慢</b>：它是 MoE，每次只激活约 3B 参数。单路延迟中位数 3.2 s，4B 是 2.2 s，只慢一半。代价在显存：35B 要独占一张卡，还得把部分权重卸载到 CPU 和磁盘；4B 显存小得多。16 路并发的吞吐：4B 每秒 3.6 帧，35B 每秒 1.5 帧。</li>
<li><b>建议</b>：微调 4B 是对的，因为差距大、标签可以从仿真免费生成，而且小模型部署成本低。但训练目标要窄：只做状态类谓词（开关、亮灭、手里有没有东西），并把"不确定"作为一个显式的训练类别。验收标准定为判错率低于 1%，不确定率可以适当放宽。几何类谓词继续用几何管线。35B 的零样本结果作为微调要超过的基线。</li>
</ul>"""

CSS = """
body{margin:0;padding:24px;font-family:var(--font-sans,system-ui,-apple-system,"PingFang SC",sans-serif);
background:var(--background,#fff);color:var(--foreground,#171717);line-height:1.55;font-size:14px}
h1{font-size:20px;margin:0 0 4px}h2{font-size:16px;margin:28px 0 8px}h4{margin:0 0 8px;font-size:14px}
.muted{color:var(--muted-foreground,#737373);font-weight:normal}
.card{background:var(--card,#fafafa);color:var(--card-foreground,#171717);border:1px solid var(--border,#e5e5e5);
border-radius:var(--radius,8px);padding:14px 16px;margin:10px 0}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:10px}
.kpi .v{font-size:22px;font-weight:600}.kpi .t{font-size:12px;color:var(--muted-foreground,#737373)}
table{border-collapse:collapse;width:100%;font-size:12.5px;font-variant-numeric:tabular-nums}
th,td{border-bottom:1px solid var(--border,#e5e5e5);padding:4px 6px;text-align:right}
th{font-weight:600;background:var(--muted,#f5f5f5);color:var(--foreground,#171717)}
.l{text-align:left}td.bad{color:var(--destructive,#dc2626);font-weight:600}
td.ok{color:var(--chart-3,#16a34a)}td.unk{color:var(--muted-foreground,#737373)}
.small{font-size:12px}.legend{display:flex;gap:16px;font-size:12px;margin:4px 0 6px}
.legend i{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:5px;vertical-align:-1px}
.grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(380px,1fr));gap:12px}
.ex .imgs{display:flex;gap:8px;margin-bottom:8px}.ex figure{margin:0}.ex img{width:200px;border-radius:4px;display:block}
.ex figcaption{font-size:11px;color:var(--muted-foreground,#737373);text-align:center}
ul{margin:4px 0;padding-left:20px}li{margin:3px 0}code{font-family:var(--font-mono,ui-monospace,monospace);font-size:12px}
"""


def build(path: str = os.path.join(OUT, "vlm-zero-shot.html")) -> str:
    data = load()
    st = {m: stats(rows) for m, rows in data.items()}
    lat = latency()
    ms = [m for m, _ in MODELS if m in st]
    n_states = len(data["qwen35-4b"])

    def overall(m, key):
        s = st[m]
        tot = sum(v["n"] for v in s.values())
        return sum(v[key] for v in s.values()) / tot

    kpi = []
    for m, n in MODELS[1:]:
        if m not in st:
            continue
        L = lat.get(m, {})
        kpi.append(f'<div class="card kpi"><div class="t">{html.escape(n)} · 全部原子判错率</div>'
                   f'<div class="v">{overall(m, "wrong") * 100:.1f}%</div>'
                   f'<div class="t">不确定 {overall(m, "U") * 100:.1f}% · 单路延迟中位数 '
                   f'{L.get("median_s", float("nan")):.1f} s · 输入 {L.get("prompt_tokens", "?")} token</div></div>')
    kpi.append(f'<div class="card kpi"><div class="t">几何管线 · 全部原子判错率</div>'
               f'<div class="v">{overall("geometric", "wrong") * 100:.1f}%</div>'
               f'<div class="t">不确定 {overall("geometric", "U") * 100:.1f}% · 每状态约 0.1 s（CPU）</div></div>')

    body = f"""
<h1>VLM 零样本感知：Qwen3.5-4B vs Qwen4-35B-A3B（LIBERO 关键帧）</h1>
<div class="muted">DESIGN §10.12 · 2026-12-05 · {n_states} 个状态（30 个回合，每回合约 11 个动作前后的稳定帧）· 每状态 35 个是/否/不确定问题 · 温度 0，非思考模式</div>

<div class="card" id="verdict">{{VERDICT}}</div>

<div class="kpis">{"".join(kpi)}</div>

<h2>判错率（越低越好；"不确定"不算错）</h2>
{legend(ms)}
<div class="card">{bars(st, "wrong_rate", "判错率", 0.4)}</div>

<h2>真值召回（谓词为真时答"是"的比例）</h2>
{legend(ms)}
<div class="card">{bars(st, "recall", "真值召回", 1.0)}</div>

<h2>逐谓词明细</h2>
<div class="card">{table(st)}
<div class="muted small" style="margin-top:6px">判错 = 答"是/否"且与真值相反；不确定 = 答 unsure（或没答）；真召回 = 真原子中答"是"的比例；误报 = 假原子中答"是"的比例（幻觉）。红色：≥ 5%。
几何管线的抽屉阈值就是在这 30 个回合上标定的（样本内）；在另外 30 个留出回合上，closed 判错 0%、不确定 0.3%。几何管线的分割来自仿真器（第一阶段），灶台颜色线索在 OSMesa 下未启用，所以 device_on 全是"不确定"。</div></div>

<h2>例子</h2>
<div class="grid2">{examples(data)}</div>

<h2>设置</h2>
<div class="card"><ul>
<li>状态：<code>states-v0.json</code> 的偶数号回合（与几何管线同一批状态、同一打分 <code>score()</code>）。图像：前视 + 腕部相机，512×512，OSMesa 渲染（已关碰撞几何）。</li>
<li>提问：每个原子一个问题（open/closed 共用一个问题），35 题一次问完，要求 JSON 回答 yes / no / unsure；系统提示强调"错答比 unsure 糟得多"。物体用外观称呼（metal bowl、small blue box、black cabinet），依据 §10.11 SAM3 的称呼测试。</li>
<li>服务：PPU 专用 vLLM 镜像，各占一张卡（4B 在 2 号卡，35B-A3B 在 3 号卡），<code>enable_thinking=false</code>。延迟为单路串行请求的中位数（10 帧）；批量吞吐用 16 路并发。</li>
<li>代码：<code>swm/vlm_perception.py</code>（render / query / report / latency），本页 <code>swm/vlm_report.py</code>。</li>
</ul></div>
"""
    verdict = VERDICT
    page = (f'<!doctype html><html lang="zh"><head><meta charset="utf-8"><title>VLM 零样本感知</title>'
            f'<style>{CSS}</style></head><body>{body.replace("{VERDICT}", verdict)}</body></html>')
    with open(path, "w") as f:
        f.write(page)
    print(f"{path}  {len(page) / 1024:.0f} KB")
    return path


def summary() -> None:
    """Numbers for writing the verdict."""
    data = load()
    for m, rows in data.items():
        s = stats(rows)
        print(m, {p: (round(v["wrong_rate"] * 100, 1), round(v["U_rate"] * 100, 1), round(v["recall"] * 100, 1),
                      round(v["fpr"] * 100, 1)) for p, v in s.items()})
    print(latency())


if __name__ == "__main__":  # pragma: no cover
    {"build": build, "summary": summary}[sys.argv[1] if len(sys.argv) > 1 else "build"]()
