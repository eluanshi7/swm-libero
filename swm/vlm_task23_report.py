"""One HTML page for §10.12 tasks 2b and 3, each one factor away from task 2 (v6sm):

  2b  v6smu  questions the cameras do not show are not trained on either (export mask_unseen=1)    PPU, bs 8
  3   v6sb   labels from the state model with the two-support band (line/state 8a2789b)            L20, bs 4 x accum 2

Every model is scored on both truths (state model 81d2387 = task 2's, 8a2789b = task 3's), so the effect of the truth
alone (v6sm on both) is separated from the effect of training; the old scoring is kept too.

    python3 -m swm.vlm_task23_report     → docs/libero/perception/vlm-task2b3.html
    (OUT holds the model answers; truths: SWM_TRUTH_SM, SWM_TRUTH_SB)
"""
from __future__ import annotations

import collections
import json
import os

from . import vlm_relabel as RL
from . import vlm_report as R
from . import vlm_v2_report as V
from .libero_perception import OUT
from .vlm_perception import questions
from .vlm_v3_report import pct2

SEEDS = ("", "-s1", "-s2", "-s3", "-s4", "-s5", "-s6")
VERSIONS = (("v6", "v6（只标已静止的帧）"), ("v6sm", "任务 2：v6sm（状态模型标签，对照组）"),
            ("v6smu", "任务 2b：v6smu（再屏蔽看不见的题目）"), ("v6sb", "任务 3：v6sb（横跨两处的余量带，L20）"))
TRUTHS = (("sm", "真值 81d2387", os.environ.get("SWM_TRUTH_SM", os.path.expanduser(
    "~/swm-artifacts/vlm-relabel-sm-81d2387/truth-sm.jsonl"))),
          ("sb", "真值 8a2789b", os.environ.get("SWM_TRUTH_SB", os.path.expanduser(
              "~/swm-artifacts/vlm-relabel-sb-8a2789b/truth-sm.jsonl"))))
KIND = {"task": "任务扰动", "swap": "位置扰动", "object": "物体外观扰动"}


def name(v: str, s: str) -> str:
    return f"q35-4b-{v}-nounsure{s}-q45p"


def collect() -> dict:
    V.MODELS = [(name(v, s), "") for v, _ in VERSIONS for s in SEEDS]
    pro2 = V.load("pro2-vlm-")
    ms = [m for m, _ in V.MODELS if m in pro2]
    res = {m: {"old": V.stats(pro2[m], True)["_all"]["wrong_rate"]} for m in ms}
    for key, _, path in TRUTHS:
        for test, tag in (("pro2", ""), ("", "_b")):
            sc = RL.score(",".join(ms), test=test, truth=path)
            for m in ms:
                res[m][key + tag] = sc[m]
    return res


def table(res) -> str:
    body = []
    for v, title in VERSIONS:
        xs = [(i, res[name(v, s)]) for i, s in enumerate(SEEDS) if name(v, s) in res]
        if not xs:
            continue
        for i, x in xs:
            body.append(f'<tr><td class="l">{v} · 种子 {i} <span class="muted">{machine(v, i)}</span></td><td>{pct2(x["old"])}</td>'
                        f'<td>{pct2(x["sm"]["wrong_rate"])}</td><td>{x["sm"]["wrong_unseen"]}</td>'
                        f'<td><b>{pct2(x["sb"]["wrong_rate"])}</b></td><td>{x["sb"]["wrong_unseen"]}</td>'
                        f'<td>{pct2(x["sm_b"]["wrong_rate"])}</td><td>{pct2(x["sb_b"]["wrong_rate"])}</td></tr>')

        def mean(f):
            vals = [f(x) for _, x in xs]
            return f'{pct2(sum(vals) / len(vals))}<span class="muted">（{pct2(min(vals))}–{pct2(max(vals))}）</span>'
        body.append(f'<tr class="sum"><td class="l"><b>{title}</b> 平均</td><td>{mean(lambda x: x["old"])}</td>'
                    f'<td>{mean(lambda x: x["sm"]["wrong_rate"])}</td><td></td><td><b>{mean(lambda x: x["sb"]["wrong_rate"])}</b></td>'
                    f'<td></td><td>{mean(lambda x: x["sm_b"]["wrong_rate"])}</td><td>{mean(lambda x: x["sb_b"]["wrong_rate"])}</td></tr>')
    return ('<table><thead><tr><th class="l">模型</th><th>旧口径 pro2</th><th>pro2 · 真值 81d2387</th><th>看不见的原子判错（个）</th>'
            '<th>pro2 · 真值 8a2789b</th><th>看不见的原子判错（个）</th><th>tier b · 81d2387</th><th>tier b · 8a2789b</th></tr></thead>'
            f'<tbody>{"".join(body)}</tbody></table>')


def machine(v: str, i: int) -> str:
    """Crossed design: v6sb s0-s3 L20 / s4-s6 PPU; v6sm s0-s3 PPU / s4-s6 L20; v6, v6smu PPU."""
    if v == "v6sb":
        return "L20" if i < 4 else "PPU"
    if v == "v6sm":
        return "PPU" if i < 4 else "L20"
    return "PPU"


def group_mean(res, v, seeds, key) -> tuple:
    xs = [res[name(v, SEEDS[i])] for i in seeds if name(v, SEEDS[i]) in res]
    vals = [x["old"] if key == "old" else x[key]["wrong_rate"] for x in xs]
    return (sum(vals) / len(vals), min(vals), max(vals), len(vals)) if vals else None


def decomposition(res) -> str:
    """The three factors apart: the truth alone (same models), the training labels (same truth, same machine), the
    machine (same labels, same truth)."""
    def cell(g):
        return "—" if g is None else f'{pct2(g[0])}<span class="muted">（{pct2(g[1])}–{pct2(g[2])}，{g[3]} 个）</span>'
    g = lambda v, seeds, key: group_mean(res, v, seeds, key)
    rows = [
        ("只换真值（同一批模型）", "v6sm s0–s3（PPU）：81d2387 对 8a2789b", cell(g("v6sm", range(4), "sm")), cell(g("v6sm", range(4), "sb"))),
        ("换训练标签，机器都是 PPU", "v6sm s0–s3 对 v6sb s4–s6（真值 8a2789b）", cell(g("v6sm", range(4), "sb")), cell(g("v6sb", range(4, 7), "sb"))),
        ("换训练标签，机器都是 L20", "v6sm s4–s6 对 v6sb s0–s3（真值 8a2789b）", cell(g("v6sm", range(4, 7), "sb")), cell(g("v6sb", range(4), "sb"))),
        ("换机器，标签都是 v6sm", "PPU s0–s3 对 L20 s4–s6（真值 8a2789b）", cell(g("v6sm", range(4), "sb")), cell(g("v6sm", range(4, 7), "sb"))),
        ("换机器，标签都是 v6sb", "PPU s4–s6 对 L20 s0–s3（真值 8a2789b）", cell(g("v6sb", range(4, 7), "sb")), cell(g("v6sb", range(4), "sb"))),
        ("换训练标签，机器都是 PPU（真值 81d2387）", "v6sm s0–s3 对 v6sb s4–s6", cell(g("v6sm", range(4), "sm")), cell(g("v6sb", range(4, 7), "sm"))),
        ("换训练标签，机器都是 L20（真值 81d2387）", "v6sm s4–s6 对 v6sb s0–s3", cell(g("v6sm", range(4, 7), "sm")), cell(g("v6sb", range(4), "sm"))),
    ]
    body = "".join(f'<tr><td class="l">{a}</td><td class="l small">{b}</td><td>{c}</td><td>{d}</td></tr>' for a, b, c, d in rows)
    return ('<table><thead><tr><th class="l">比较</th><th class="l">哪些模型</th><th>前者 pro2 判错</th><th>后者 pro2 判错</th></tr></thead>'
            f'<tbody>{body}</tbody></table><div class="muted small" style="margin-top:6px">交叉设计：v6sb 的 s0–s3 在 L20、s4–s6 在 PPU；'
            'v6sm 的 s0–s3 在 PPU、s4–s6 在 L20。标签的效果在同一台机器上比，机器的效果在同一套标签上比；'
            '每组只有 3–4 个种子，差别小于组内范围的不算结论。</div>')


def error_classes(truth_path: str, n: int = 5) -> str:
    qs = [a for _, a in questions(1)]
    fr = {r["seed"]: r for r in json.load(open(os.path.join(OUT, "frames-pro2.json")))["rows"]}
    T = {(r["seed"], r["k"]): r for r in map(json.loads, open(truth_path)) if r["test"] == "pro2"}
    body = []
    for v, _ in VERSIONS:
        for i, s in enumerate(SEEDS):
            p = os.path.join(OUT, f"pro2-vlm-{name(v, s)}.jsonl")
            if not os.path.exists(p):
                continue
            c = collections.Counter()
            for r in map(json.loads, open(p)):
                t = T[(r["seed"], r["k"])]
                if not t["settled"]:
                    continue
                skip = {tuple(a) for a in t["undetermined"]} | {tuple(a) for a in t["unseen"]}
                TR, A = {tuple(a) for a in t["true"]}, {tuple(a) for a in r["true"]}
                for a in qs:
                    if a not in skip and (a in A) != (a in TR):
                        c[(KIND[fr[r["seed"]]["kind"]], f"{a[0]}({', '.join(a[1:])})", "答是" if a in A else "答否")] += 1
            cells = "；".join(f"{k} {a} {ans} <b>{x}</b>" for (k, a, ans), x in c.most_common(n))
            body.append(f'<tr><td class="l">{v} · 种子 {i}</td><td class="l small">{cells}</td></tr>')
    return ('<table><thead><tr><th class="l">模型</th><th class="l">判错最多的几类（扰动类型 原子 模型的回答 个数）</th></tr></thead>'
            f'<tbody>{"".join(body)}</tbody></table>')


VERDICT = """<h4>结论</h4><div class="muted small">核对：各模型在两版真值上的 pro2 判错率、tier b、组均值与中位数、v6sb 种子 4 的错误分类，调度会话用独立脚本（直接从回答原文解析）重算，结果一致；Mann–Whitney 检验由调度给出。</div><ul>
<li><b>任务 2b（看不见的题目也不计损失）没有带来好处</b>：pro2（81d2387 真值）v6smu 0.118 / 0.115 / 0.147 / 0.153%，平均 0.133%；v6sm 种子 0–3 平均 0.118%。看不见的原子判错 v6smu 15 / 0 / 29 / 17 个，v6sm 10 / 1 / 1 / 13 个：屏蔽掉的原子模型照样作答，而且答得更差。</li>
<li><b>任务 3（"横跨两处"的余量带）没有带来改善</b>：在它自己的真值（8a2789b）上，v6sm 七个种子 0.142 / 0.046 / 0.027 / 0.031 / 0.069 / 0.078 / 0.037%（平均 0.061%，中位数 0.046%），v6sb 0.100 / 0.075 / 0.104 / 0.057 / 0.410 / 0.063 / 0.037%（平均 0.121%，中位数 0.075%；去掉离群的种子 4 为 0.073%）。Mann–Whitney U = 14.5，双侧 p ≈ 0.2，不显著。它减少了"酒瓶横在灶台边被答成在灶台上"那类错误（四个回合里 v6sm 37 / 10 / 47 / 25 帧，v6sb 种子 0–3 为 0 / 0 / 11 / 12 帧），但各种子又各自出现一类新的集中错误。</li>
<li><b>v6sb 种子 4 是离群值</b>：共 475 个错误（物体外观扰动 352、位置扰动 66、任务扰动 57）。on(cheese, stove_front) 答"是" 220 个，三类扰动下都有（物体外观 138、任务 56、位置 26）；in_hand(bowl) 答"是" 115 个、on(bowl, table) 答"否" 98 个，几乎全在物体外观扰动。</li>
<li><b>只换真值的影响比换训练标签大</b>：同一批 v6sm 种子 0–3，81d2387 真值上平均 0.12%，8a2789b 真值上 0.06%——新真值把"两处共同承重"的原子判为未定、不再计分。比较训练效果必须在同一版真值上比。</li>
<li><b>看不出机器的系统差别</b>（交叉设计）：标签都是 v6sm 时，PPU 种子 0–3 平均 0.06%，L20 种子 4–6 平均 0.06%；标签都是 v6sb 时 PPU 0.17%、L20 0.08%，差别来自种子 4 这一个。</li>
</ul>"""


def build(path: str = os.path.join(OUT, "vlm-task2b3.html"), verdict: str = "") -> str:
    res = collect()
    json.dump(res, open(os.path.join(OUT, "vlm-task2b3-summary.json"), "w"), indent=1)
    body = f"""
<h1>VLM 感知 任务 2b / 任务 3：各自只比任务 2 多改一个因素</h1>
<div class="muted">DESIGN §10.12 · 2026-12-06 · 对照组任务 2（v6sm）。任务 2b（v6smu）：看不见的题目也不计损失（训练集掩码 5.01%），其余与 v6sm 相同，PPU。任务 3（v6sb）：状态模型改为"横跨两处"的余量带 0.5（line/state 8a2789b；共同承重的支撑判未定，其余支撑判否），重出标签（掩码 1.15%），L20 训练。每个模型在两版真值上都打分：只换真值的效果看 v6sm 两列之差</div>
<div class="card">{verdict or VERDICT}</div>
<h2>三个因素分开看</h2><div class="card">{decomposition(res)}</div>
<h2>判错率</h2><div class="card">{table(res)}</div>
<h2>主要错误（真值 8a2789b）</h2><div class="card">{error_classes(TRUTHS[1][2])}</div>
<h2>说明</h2><div class="card"><ul>
<li><b>混杂因素</b>：v6sm / v6smu 在 PPU 上训练（bs 8），v6sb 在 L20 上训练（bs 4 × accum 2，有效批量相同）。L20 接入时复现过 v3-nounsure 种子 0：val_loss 曲线与 PPU 一致（最终 0.0021 对 0.0020），pro2 判错在种子波动范围内（§10.12）。不是完全相同的条件。</li>
<li>真值：81d2387 ~/swm-artifacts/vlm-relabel-sm-81d2387/truth-sm.jsonl（380dd1a7…）；8a2789b ~/swm-artifacts/vlm-relabel-sb-8a2789b/truth-sm.jsonl（be88a80e…）。8a2789b 在 pro2 已静止帧上判未定的原子 1,652 个（81d2387 为 155 个），多出的是碗搭在盘子边、酒瓶横在灶台边等两处共同承重的情况。</li>
<li>训练数据：v6smu train/val-nounsure-smu（77aa6c8a… / 21d384a2…）；v6sb train/val-nounsure-sb（deea6a25… / 04dedcd5…）。评测结果 ~/swm-artifacts/vlm-eval-v6smu/、vlm-eval-v6sb/。</li>
</ul></div>
"""
    page = (f'<!doctype html><html lang="zh"><head><meta charset="utf-8"><title>VLM 感知 任务 2b / 3</title>'
            f'<style>{R.CSS}</style></head><body>{body}</body></html>')
    with open(path, "w") as f:
        f.write(page)
    print(f"{path}  {len(page) / 1024:.0f} KB")
    return path


if __name__ == "__main__":  # pragma: no cover
    build()
