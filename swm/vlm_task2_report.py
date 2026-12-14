"""One HTML page for §10.12 task 2: v6's images with the state model's labels (v6sm) against v6 (the control).
One factor changed: the answers (state model definitions; undetermined answers not trained on, unsettled frames left
out). Scored both ways as in vlm_v6_report; the main error classes per model under the new scoring.

    python3 -m swm.vlm_task2_report     → docs/libero/perception/vlm-task2.html
"""
from __future__ import annotations

import collections
import json
import os
import re

from . import vlm_report as R
from . import vlm_v6_report as M
from .libero_perception import OUT
from .vlm_perception import questions
from .vlm_v3_report import pct2

KIND = {"task": "任务扰动", "swap": "位置扰动", "object": "物体外观扰动"}


def error_classes(n: int = 6) -> str:
    """New scoring: (kind, atom, model's answer) classes with the most wrong atoms, per model."""
    qs = [a for _, a in questions(1)]
    fr = {r["seed"]: r for r in json.load(open(os.path.join(OUT, "frames-pro2.json")))["rows"]}
    T = {(r["seed"], r["k"]): r for r in map(json.loads, open(os.path.join(OUT, "truth-sm.jsonl"))) if r["test"] == "pro2"}
    body = []
    for v, _ in M.VERSIONS:
        for i, s in enumerate(M.SEEDS):
            p = os.path.join(OUT, f"pro2-vlm-{M.name(v, s)}.jsonl")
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
                        c[(KIND[fr[r["seed"]]["kind"]], "(".join([a[0], ", ".join(a[1:])]) + ")",
                           "答是" if a in A else "答否")] += 1
            cells = "；".join(f"{k} {a} {ans} <b>{x}</b>" for (k, a, ans), x in c.most_common(n))
            body.append(f'<tr><td class="l">{v} · 种子 {i}</td><td class="l small">{cells}</td></tr>')
    return ('<table><thead><tr><th class="l">模型</th><th class="l">新口径下判错最多的几类（扰动类型 原子 模型的回答 个数）</th>'
            f'</tr></thead><tbody>{"".join(body)}</tbody></table>')


def curves() -> str:
    rows = []
    for v, _ in M.VERSIONS:
        for i, s in enumerate(M.SEEDS):
            p = os.path.expanduser(f"~/swm-artifacts/vlm-ft/q35-4b-{v}-nounsure{s}/train.log")
            if os.path.exists(p):
                pts = re.findall(r"step (\d+) val_loss ([\d.]+)", open(p).read())
                rows.append(f'<tr><td class="l">{v} · 种子 {i}</td>' + "".join(f"<td>{x}</td>" for _, x in pts) + "</tr>")
    head = "".join(f"<th>{s}</th>" for s in (0, 150, 300, 450, 600))
    return (f'<table class="small"><thead><tr><th class="l">验证损失（第几步）</th>{head}</tr></thead><tbody>{"".join(rows)}'
            '</tbody></table><div class="muted small">两组的验证集标签不同（v6sm 用新定义并屏蔽未定），损失不能直接比较。</div>')


VERDICT = """<h4>结论</h4><div class="muted small">核对：两种口径的 pro2 判错、看不见的原子判错、tier b 新口径，调度会话用独立代码算出的数字与本页一致；错误分类与酒瓶一节为 VLM 线统计。</div><ul>
<li><b>按新定义，平均判错下降约 18%</b>（调度已用独立代码核对）：pro2 新口径 v6sm 0.22 / 0.07 / 0.11 / 0.08%（平均 0.118%），v6 0.11 / 0.22 / 0.13 / 0.12%（平均 0.144%）；tier b 新口径 v6sm 0.05–0.07%，v6 0.05–0.14%。看不见的原子判错 v6sm 10 / 1 / 1 / 13 个，v6 13 / 6 / 7 / 9 个（调度已用独立代码核对）。</li>
<li><b>定义性错误基本消失</b>：v6 最大的一类错误是物体外观扰动里开到一半的上层抽屉答"开"（每个种子 98 个）；v6sm 在三个抽屉的"开"上一共只错 13–19 个（答"开" 2–6 个，答"没开" 7–16 个；VLM 线统计）。</li>
<li><b>新出现一类系统性错误：酒瓶横躺、瓶颈搭在灶台边上</b>（位置扰动第 0 号任务，4 个回合）。新标签判"在桌上"（桌子承重最多），v6sm 四个种子都答"在灶台上"、"不在桌上"，各 37 / 13 / 47 / 25 个原子。来源是训练标签：新定义下躺着的物品按承重最多的一方算 on，训练集里 on(·, stove) 从否变是 342 个、on(·, table) 从是变否 1,405 个；一个瓶子两头分别压在桌上和灶台上，哪边承重更多在图上几乎看不出来，模型学成了"碰到灶台就算在灶台上"。这正是 v4 漏判"在桌上"的同一个场景（v6 已修好，这次又以另一种方式出错）。错误集中在 10010、10016、10036、10042 这 4 个回合（调度已核对）；标签来源的分析为 VLM 线统计。</li>
<li><b>旧口径下大幅变差</b>（v6sm 0.25–0.40%，v6 0.08–0.17%；调度已用独立代码核对）：主要是定义变了，开到一半的抽屉按新定义答"没开"、"关着"，旧口径算错。</li>
<li><b>种子间波动没有变小</b>：v6sm 种子 0 在物体外观扰动上把碗判成"在手里"64 个、"不在桌上"66 个（v6 种子 1 也有同样的一类），种子 1–3 少得多（VLM 线统计）。</li>
</ul>"""


def build(path: str = os.path.join(OUT, "vlm-task2.html")) -> str:
    M.VERSIONS = (("v6", "v6：只标已静止的帧（对照组）"), ("v6sm", "v6sm：同样的图，状态模型的标签"))
    res = M.collect()
    json.dump(res, open(os.path.join(OUT, "vlm-task2-summary.json"), "w"), indent=1)
    body = f"""
<h1>VLM 感知 任务 2：用状态模型的定义出标签重训（v6sm，对照组 v6；不含"不确定"，各 4 个种子）</h1>
<div class="muted">DESIGN §10.12 · 2026-12-06 · 相对 v6 只改一个因素：答案换成状态建模线 swm/state_model.py（line/state 81d2387）的判定。图片、问题、配方都不变。状态模型判未定的答案留在文本里但不计损失（训练集 0.89%），没静止的帧（1.0%）不进训练；看不见的题目和 v6 一样按真值训练（屏蔽它们留作任务 2b）。数据 18,397 / 1,003 帧，PPU 4 张卡各一个种子，600 步</div>
<div class="card">{VERDICT}</div>
<h2>两组对比</h2><div class="card">{M.group_table(res)}</div>
<h2>逐个模型</h2><div class="card">{M.per_model(res)}</div>
<h2>新口径下的主要错误</h2><div class="card">{error_classes()}</div>
<h2>训练</h2><div class="card">{curves()}</div>
<h2>说明</h2><div class="card"><ul>
<li>两种口径同 v6 页面（docs/libero/perception/vlm-v6.html）。新口径真值 ~/swm-artifacts/vlm-relabel-sm-81d2387/truth-sm.jsonl（md5 380dd1a7…）。</li>
<li>训练标签 ~/swm-artifacts/vlm-relabel-sm-81d2387/labels-sm.jsonl（md5 d65568a0…），导出 train/val-nounsure-sm（md5 5c237536… / 239e50fb…）。81d2387 未含 1996d93 的 inside 修正，影响训练集 8 个答案、测试集 0 个。</li>
<li>评测结果 ~/swm-artifacts/vlm-eval-v6sm/，LoRA ~/swm-artifacts/vlm-ft/q35-4b-v6sm-nounsure*/。</li>
</ul></div>
"""
    page = (f'<!doctype html><html lang="zh"><head><meta charset="utf-8"><title>VLM 感知 任务 2</title>'
            f'<style>{R.CSS}</style></head><body>{body}</body></html>')
    with open(path, "w") as f:
        f.write(page)
    print(f"{path}  {len(page) / 1024:.0f} KB")
    return path


if __name__ == "__main__":  # pragma: no cover
    build()
