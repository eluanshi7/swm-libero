"""One HTML page for the closed-loop test of §10.12: S2 on LIBERO-PRO Goal (task / swap / object / lan × 10 tasks ×
official inits 0–9, type-level prior, no physics assist) observing through (a) the simulator, (b) the fine-tuned VLM
v2 with the unsure class, (c) v2 without it. Same inits in all three, so outcomes pair up episode by episode.
Skills still read simulator poses: this measures what the perception swap costs, not a leaderboard score.

  docs/libero/vlm-loop-{oracle,v2,v2-nounsure}.json   → docs/libero/vlm-loop.html
"""
from __future__ import annotations

import html
import json
import os
from typing import Dict, List

from . import vlm_report as R

OUT = "docs/libero"
CONDS = [("oracle", "真值感知（上限）"), ("v2", "v2 感知（含不确定）"), ("v2-nounsure", "v2 感知（去掉不确定）")]
KINDS = [("task", "任务扰动"), ("swap", "位置扰动"), ("object", "物体外观扰动"), ("lan", "指令改写")]


def load() -> Dict[str, List[dict]]:
    out = {}
    for c, _ in CONDS:
        p = os.path.join(OUT, f"vlm-loop-{c}.json")
        if os.path.exists(p):
            out[c] = json.load(open(p))["rows"]
    return out


def key(r: dict) -> tuple:
    return r["kind"], r["task"], r["i"]


def rate(rows: List[dict], f=lambda r: r.get("success")) -> str:
    return f"{100 * sum(bool(f(r)) for r in rows) / max(1, len(rows)):.0f}%" if rows else "—"


def mean(xs) -> float:
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def success_table(data) -> str:
    head = "".join(f"<th>{n}</th>" for _, n in KINDS) + "<th>合计</th>"
    body = []
    for c, name in CONDS:
        if c not in data:
            continue
        rows = data[c]
        cells = "".join(f"<td>{rate([r for r in rows if r['kind'] == k])}</td>" for k, _ in KINDS)
        within = rate(rows, lambda r: r.get("within_limit"))
        body.append(f'<tr><td class="l">{html.escape(name)}</td>{cells}<td><b>{rate(rows)}</b>'
                    f'<span class="muted">（300 步内 {within}）</span></td></tr>')
    n = len(next(iter(data.values()))) if data else 0
    return (f'<table><thead><tr><th class="l">S2 的感知（每类 100 回合，共 {n}）</th>{head}</tr></thead>'
            f'<tbody>{"".join(body)}</tbody></table>')


def paired_table(data) -> str:
    """Per kind: episodes where the oracle succeeded and the VLM did not (perception cost), and the reverse."""
    if "oracle" not in data:
        return ""
    o = {key(r): r for r in data["oracle"]}
    body = []
    for c, name in CONDS[1:]:
        if c not in data:
            continue
        v = {key(r): r for r in data[c]}
        cells = []
        for k, _ in KINDS + [("all", "")]:
            ks = [x for x in o if x in v and (k == "all" or x[0] == k)]
            lost = sum(1 for x in ks if o[x].get("success") and not v[x].get("success"))
            won = sum(1 for x in ks if v[x].get("success") and not o[x].get("success"))
            cells.append(f'<td{" class=bad" if lost >= 5 else ""}>{lost}</td><td>{won}</td>')
        body.append(f'<tr><td class="l">{html.escape(name)}</td>{"".join(cells)}</tr>')
    head = "".join(f'<th colspan="2">{n}</th>' for _, n in KINDS) + '<th colspan="2">合计</th>'
    sub = "<th>真值成、它败</th><th>它成、真值败</th>" * (len(KINDS) + 1)
    return (f'<table><thead><tr><th rowspan="2" class="l">与真值逐回合配对</th>{head}</tr><tr>{sub}</tr></thead>'
            f'<tbody>{"".join(body)}</tbody></table>')


def cost_table(data) -> str:
    body = []
    for c, name in CONDS:
        if c not in data:
            continue
        rows = [r for r in data[c] if "steps" in r]
        v = [r["vlm"] for r in rows if "vlm" in r]
        calls = mean(x["calls"] for x in v)
        unk = mean(x["unknown_atoms"] / max(1, x["calls"]) for x in v)
        lat = mean(x["seconds"] / max(1, x["calls"]) for x in v)
        body.append(f'<tr><td class="l">{html.escape(name)}</td><td>{mean(r["steps"] for r in rows):.1f}</td>'
                    f'<td>{mean(r["replans"] for r in rows):.2f}</td>'
                    f'<td>{calls:.1f}</td><td>{unk:.2f}</td><td>{lat:.1f} s</td>'
                    f'<td>{mean(r["seconds"] for r in rows):.0f} s</td>'
                    f'<td>{sum(1 for r in data[c] if "error" in r)}</td></tr>')
    return ('<table><thead><tr><th class="l">条件</th><th>动作数 / 回合</th><th>重新规划 / 回合</th>'
            '<th>感知调用 / 回合</th><th>不确定原子 / 调用</th><th>每次调用耗时（并发下）</th><th>回合耗时</th>'
            f'<th>出错回合</th></tr></thead><tbody>{"".join(body)}</tbody></table>')


def per_task(data) -> str:
    tasks = sorted({(r["kind"], r["task"]) for rows in data.values() for r in rows})
    body = []
    for k, t in tasks:
        cells = "".join(f"<td>{sum(bool(r.get('success')) for r in data[c] if r['kind'] == k and r['task'] == t)}"
                        f"/{sum(1 for r in data[c] if r['kind'] == k and r['task'] == t)}</td>"
                        for c, _ in CONDS if c in data)
        body.append(f'<tr><td class="l">{dict(KINDS).get(k, k)}</td><td class="l">{html.escape(t)}</td>{cells}</tr>')
    head = "".join(f"<th>{html.escape(n)}</th>" for c, n in CONDS if c in data)
    return (f'<table class="small"><thead><tr><th class="l">类</th><th class="l">任务</th>{head}</tr></thead>'
            f'<tbody>{"".join(body)}</tbody></table>')


def lost_examples(data, n: int = 8) -> str:
    """Episodes the oracle solved and v2 did not: the first divergent action, to see what perception got wrong."""
    if "oracle" not in data or "v2" not in data:
        return ""
    o = {key(r): r for r in data["oracle"]}
    out = []
    for r in data["v2"]:
        x = key(r)
        if x in o and o[x].get("success") and not r.get("success"):
            ol = [f'{e["a"]}({",".join(e["args"])})' for e in o[x].get("log", [])]
            vl = [f'{e["a"]}({",".join(e["args"])}){"" if e.get("ok") else " ✗"}' for e in r.get("log", [])]
            out.append(f'<tr><td class="l">{dict(KINDS).get(x[0], x[0])}</td><td class="l">{html.escape(x[1])} #{x[2]}</td>'
                       f'<td class="l small">{html.escape(" → ".join(ol))}</td>'
                       f'<td class="l small">{html.escape(" → ".join(vl)) or html.escape(r.get("error", "无计划"))}</td></tr>')
        if len(out) >= n:
            break
    if not out:
        return "<div class='muted'>没有这样的回合。</div>"
    return ('<table class="small"><thead><tr><th class="l">类</th><th class="l">任务 #初始状态</th><th class="l">真值的动作</th>'
            f'<th class="l">v2 的动作（✗ = 结果和预测不符）</th></tr></thead><tbody>{"".join(out)}</tbody></table>')


VERDICT = """<h4>结论</h4><ul>
<li><b>感知换成 v2，任务成功率没有损失</b>：真值感知 76%，v2 76%，v2 去掉"不确定"77%（各 400 回合，同一批初始状态）。逐回合配对：v2 比真值多输 3 个、多赢 5 个；去掉"不确定"的多输 2 个、多赢 6 个。"多赢"来自技能执行的随机性，说明这几个回合的差别都在噪声范围内。</li>
<li><b>瓶颈在技能，不在感知</b>：物体外观扰动下真值感知也只有 49%（尺寸、形状变了的物体，脚本技能抓不稳、放不准）。指令改写和物体扰动里，"打开顶层抽屉并把碗放进去""把酒瓶放到酒架上"这类任务，三种感知都只有 0–20%。</li>
<li><b>v2 唯一的感知失败是颜色词造成的</b>：输掉的 3 个回合都是物体扰动的"把奶酪放进碗里"。这个任务里奶酪换成了红色，问题里却叫它"小蓝盒子"。v2 一开始就以为奶酪已经在手里，直接执行"放进碗里"，然后又说奶酪已在碗里，S2 判定任务完成（误报完成）。这正是计划在 v4 解决的问题：去掉问题里的颜色词，加外观随机化。</li>
<li><b>"不确定"在这个闭环里没有带来好处</b>：含"不确定"的 v2 每次调用有 3.3 个原子答"不确定"（共 48 个），由动作模型的预测补上；重新规划从 1.88 次升到 2.15 次，成功率没有提高。去掉"不确定"的版本重新规划次数和真值一样（1.88）。原因是逐帧判错率已经低于 0.5%，S2 的"预测补全 + 不一致就重新规划"足以吸收剩余的错误。所以就任务成功率而言，"不确定"类别不需要；它对门控学习（接受、否决假设）有没有用，这次没有测（用的是类型级先验，不学习）。</li>
<li><b>代价</b>：每个回合调用感知约 4.6 次，并发下每次约 3.3 秒（单路约 1.6 秒），回合耗时从 8 秒升到 26 秒。</li>
<li><b>还不是上榜成绩</b>：技能仍读真值位姿。下一步要让技能也只用感知到的位姿（合规第 2 条），再和这组结果比较。</li>
</ul>"""


def build(path: str = os.path.join(OUT, "vlm-loop.html")) -> str:
    data = load()
    body = f"""
<h1>闭环：S2 用微调 VLM 当眼睛，在 LIBERO-PRO Goal 上</h1>
<div class="muted">DESIGN §10.12 · 2026-12-06 · 四类扰动 × 10 个任务 × 官方初始状态 0–9，类型级先验，关掉物理辅助（粘性抓取），三种感知用同一批初始状态 · <b>技能仍读真值位姿：测的是"感知换成 v2 后的影响"，不是可上榜的成绩</b></div>
<div class="card">{VERDICT}</div>
<h2>成功率</h2><div class="card">{success_table(data)}</div>
<h2>逐回合配对</h2><div class="card">{paired_table(data)}
<div class="muted small" style="margin-top:6px">同一任务、同一初始状态下的结果对比。"真值成、它败"是换成 VLM 感知的直接代价；"它成、真值败"通常来自技能执行的随机性（物理不确定），可当作噪声底。</div></div>
<h2>代价："不确定"在闭环里值不值</h2><div class="card">{cost_table(data)}
<div class="muted small" style="margin-top:6px">每次观察 = 一次 VLM 调用（两张图、45 题）。"不确定"的原子先用动作模型的预测补上（libero_perception.PerceivedObserver），所以不一定导致重新观察；它的代价体现在重新规划次数和成功率上。</div></div>
<h2>真值成功、v2 失败的回合</h2><div class="card">{lost_examples(data)}</div>
<h2>逐任务</h2><div class="card">{per_task(data)}</div>
"""
    page = (f'<!doctype html><html lang="zh"><head><meta charset="utf-8"><title>VLM 闭环</title>'
            f'<style>{R.CSS}</style></head><body>{body}</body></html>')
    with open(path, "w") as f:
        f.write(page)
    print(f"{path}  {len(page) / 1024:.0f} KB")
    return path


def summary() -> None:
    data = load()
    for c, name in CONDS:
        if c in data:
            rows = data[c]
            print(name, {k: rate([r for r in rows if r["kind"] == k]) for k, _ in KINDS}, "all", rate(rows),
                  "errors", sum(1 for r in rows if "error" in r))


if __name__ == "__main__":  # pragma: no cover
    import sys
    {"build": build, "summary": summary}[sys.argv[1] if len(sys.argv) > 1 else "build"]()
