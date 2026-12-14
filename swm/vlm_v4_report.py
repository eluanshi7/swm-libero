"""One HTML page for §10.12 v4: v3 plus (1) generic appearance randomisation (rule 3) and (2) colour-free questions,
four seeds, without the "unsure" class. The two changes are separated with the v3 models re-asked in the colour-free
wording (scheduler's suggestion):

    v3, colour words  →  v3, colour-free         the wording alone
    v3, colour-free   →  v4, colour-free         the appearance randomisation alone

Same tests and scoring as v2 / v3 (tier (b) 330 frames, tier (c) v2 2,934 PRO frames, PRO vocabulary, on(x, table) in
front of the stove not scored). The object kind is also broken down by task, i.e. by the LIBERO-PRO variant assets
it uses (yellow cabinet, red cream cheese, white bottle, ...): the red cheese named "small blue box" is the one perception
failure of the closed loop.

    python3 -m swm.vlm_v4_report     → docs/libero/perception/vlm-v4.html
"""
from __future__ import annotations

import json
import os
import re

from . import vlm_report as R
from . import vlm_v2_report as V
from .libero_perception import OUT
from .vlm_v3_report import old_wrong, pct2

V.MODELS = [("q35-4b-v3-nounsure-q45", "v3 · 原问法 · 种子 0"), ("q35-4b-v3-nounsure-s1-q45", "v3 · 原问法 · 种子 1"),
            ("q35-4b-v3-nounsure-q45p", "v3 · 无颜色词 · 种子 0"), ("q35-4b-v3-nounsure-s1-q45p", "v3 · 无颜色词 · 种子 1"),
            ("q35-4b-v4-nounsure-q45p", "v4 · 种子 0"), ("q35-4b-v4-nounsure-s1-q45p", "v4 · 种子 1"),
            ("q35-4b-v4-nounsure-s2-q45p", "v4 · 种子 2"), ("q35-4b-v4-nounsure-s3-q45p", "v4 · 种子 3"),
            ("q35-4b-v5-nounsure-q45p", "v5 · 种子 0"), ("q35-4b-v5-nounsure-s1-q45p", "v5 · 种子 1"),
            ("q35-4b-v5-nounsure-s2-q45p", "v5 · 种子 2"), ("q35-4b-v5-nounsure-s3-q45p", "v5 · 种子 3")]
GROUPS = [("v3 原问法", ("q35-4b-v3-nounsure-q45", "q35-4b-v3-nounsure-s1-q45")),
          ("v3 无颜色词", ("q35-4b-v3-nounsure-q45p", "q35-4b-v3-nounsure-s1-q45p")),
          ("v4（外观随机化 + 无颜色词）", ("q35-4b-v4-nounsure-q45p", "q35-4b-v4-nounsure-s1-q45p",
                                       "q35-4b-v4-nounsure-s2-q45p", "q35-4b-v4-nounsure-s3-q45p")),
          ("v5（v4 + 所有物品在灶台前区域内外随机摆放；L20 训练）", ("q35-4b-v5-nounsure-q45p", "q35-4b-v5-nounsure-s1-q45p",
                                       "q35-4b-v5-nounsure-s2-q45p", "q35-4b-v5-nounsure-s3-q45p"))]
# LIBERO-PRO object kind: the variant assets each task uses (libero_goal_object/*.bddl, read 2026-12-06)
VARIANTS = {"open_the_middle_drawer_of_the_cabinet": "黄柜子",
            "open_the_top_drawer_and_put_the_bowl_inside": "黄柜子、大碗",
            "push_the_plate_to_the_front_of_the_stove": "黄盘子",
            "put_the_bowl_on_the_plate": "大碗、黄盘子",
            "put_the_bowl_on_the_stove": "黄灶台、大碗",
            "put_the_bowl_on_top_of_the_cabinet": "黄柜子、大碗",
            "put_the_cream_cheese_in_the_bowl": "大碗、红奶酪",
            "put_the_wine_bottle_on_the_rack": "棕酒架、白瓶子",
            "put_the_wine_bottle_on_top_of_the_cabinet": "黄柜子、白瓶子",
            "turn_on_the_stove": "黄灶台"}


def frames():
    return {r["seed"]: r for r in json.load(open(os.path.join(OUT, "frames-pro2.json")))["rows"]}


def per_model(pro2, tierb, fr) -> str:
    body = []
    for m, name in V.MODELS:
        if m not in pro2:
            body.append(f'<tr><td class="l">{name}</td><td colspan="7" class="muted">（尚无结果）</td></tr>')
            continue
        rows = pro2[m]
        st = V.stats(rows, True)
        by = {k: [r for r in rows if fr[r["seed"]]["kind"] == k] for k in ("task", "swap", "object")}
        b = V.stats(tierb[m], False)["_all"]["wrong_rate"] if m in tierb else float("nan")
        body.append(f'<tr><td class="l">{name}</td><td>{pct2(st["_all"]["wrong_rate"])}</td>'
                    f'<td>{pct2(old_wrong(by["task"]))}</td><td>{pct2(old_wrong(by["swap"]))}</td>'
                    f'<td><b>{pct2(old_wrong(by["object"]))}</b></td>'
                    f'<td>{st["_new"]["tp"]}/{st["_new"]["pos"]}</td><td>{pct2(b)}</td></tr>')
    return ('<table><thead><tr><th class="l">模型（都不含"不确定"）</th><th>全部原子判错</th><th>任务扰动·原有原子</th>'
            '<th>位置扰动·原有原子</th><th>物体外观扰动·原有原子</th><th>PRO 新原子认出</th><th>(b) 原版 330 帧</th>'
            f'</tr></thead><tbody>{"".join(body)}</tbody></table>')


def group_table(pro2, fr) -> str:
    """Mean and range over seeds per group: the wording step and the appearance step."""
    body = []
    for name, ms in GROUPS:
        ms = [m for m in ms if m in pro2]
        if not ms:
            continue
        vals = {k: [old_wrong([r for r in pro2[m] if fr[r["seed"]]["kind"] == k]) for m in ms]
                for k in ("task", "swap", "object")}
        allw = [V.stats(pro2[m], True)["_all"]["wrong_rate"] for m in ms]

        def cell(xs):
            return f'{pct2(sum(xs) / len(xs))}<span class="muted">（{pct2(min(xs))}–{pct2(max(xs))}）</span>'
        body.append(f'<tr><td class="l">{name}<span class="muted">（{len(ms)} 个种子）</span></td><td>{cell(allw)}</td>'
                    f'<td>{cell(vals["task"])}</td><td>{cell(vals["swap"])}</td><td><b>{cell(vals["object"])}</b></td></tr>')
    return ('<table><thead><tr><th class="l">组</th><th>全部原子判错</th><th>任务扰动·原有原子</th><th>位置扰动·原有原子</th>'
            f'<th>物体外观扰动·原有原子</th></tr></thead><tbody>{"".join(body)}</tbody></table>'
            '<div class="muted small" style="margin-top:6px">平均值（种子间最小–最大）。第一行到第二行只换了问法，第二行到第三行只加了外观随机化。</div>')


def variant_table(pro2, fr) -> str:
    """Object kind by task (= by the variant assets it uses): wrong rate on the original atoms, mean over each group."""
    allrows = json.load(open(os.path.join(OUT, "frames-pro2.json")))["rows"]       # frames, not episodes
    tasks = sorted({fr[s]["name"] for s in fr if fr[s]["kind"] == "object"})
    head = "".join(f"<th>{n}</th>" for n, _ in GROUPS)
    body = []
    for t in tasks:
        n = sum(1 for r in allrows if r["kind"] == "object" and r["name"] == t)
        cells = []
        for _, ms in GROUPS:
            ms = [m for m in ms if m in pro2]
            xs = [old_wrong([r for r in pro2[m] if fr[r["seed"]]["kind"] == "object" and fr[r["seed"]]["name"] == t])
                  for m in ms]
            cells.append(f"<td>{pct2(sum(xs) / len(xs)) if xs else '—'}</td>")
        body.append(f'<tr><td class="l">{t}</td><td class="l">{VARIANTS.get(t, "")}</td><td>{n}</td>{"".join(cells)}</tr>')
    return (f'<table class="small"><thead><tr><th class="l">物体外观扰动的任务</th><th class="l">用到的变体</th><th>帧</th>{head}</tr>'
            f'</thead><tbody>{"".join(body)}</tbody></table>')


def curves() -> str:
    rows = []
    for m, name in V.MODELS:
        if not m.startswith("q35-4b-v4"):
            continue
        p = os.path.expanduser(f"~/swm-artifacts/vlm-ft/{m.replace('-q45p', '')}/train.log")
        if os.path.exists(p):
            pts = re.findall(r"step (\d+) val_loss ([\d.]+)", open(p).read())
            rows.append(f'<tr><td class="l">{name}</td>' + "".join(f"<td>{v}</td>" for _, v in pts) + "</tr>")
    head = "".join(f"<th>{s}</th>" for s in (0, 150, 300, 450, 600))
    return f'<table class="small"><thead><tr><th class="l">验证损失（第几步）</th>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table>'


VERDICT = """<h4>结论（数字经调度会话用独立代码复核，完全一致）</h4><ul>
<li><b>去掉颜色词几乎没有影响</b>：同一组 v3 模型，原问法 → 无颜色词，全部原子判错 0.44% → 0.45%（种子 0）、0.12% → 0.17%（种子 1）。闭环里那次"红奶酪被叫成小蓝盒子"的失败，单靠改问法解决不了。</li>
<li><b>外观随机化大幅降低了物体外观扰动下的判错</b>：原有原子判错，v3（无颜色词）0.89% / 0.21%，v4 四组 0.05% / 0.14% / 0.27% / 0.08%。全部原子判错 v4 0.08–0.24%，新原子认出 182–191 / 193。</li>
<li><b>位置扰动上 v4 比 v3 差</b>：原有原子判错 v4 0.22 / 0.20 / 0.55 / 0.39%，v3（无颜色词）0.15 / 0.17%。多出来的错误几乎都在同一个场景：第 0 号任务里酒瓶被碰倒、横在灶台前，v4 对酒瓶什么都不说（漏判"在桌上"），四组分别漏 39 / 7 / 101 / 67 帧。</li>
<li><b>原因是训练数据的标签噪声</b>：v3 起加入的"酒瓶倒下"副本里，有 13%（v4 数据 1,752 个中 220 个）标的是"酒瓶不在任何地方"，即瓶子放倒后还没稳定接触桌面就记录了标签。模型学到"横着的瓶子可能不在桌上"，程度随种子变化。修法：放倒后等瓶子稳定接触支撑面再记录（只改 vlm_data.knock_over_wine）；已生成的 v5 数据有同样的噪声（1,832 个中 248 个）。</li>
<li><b>原版 LIBERO（330 帧）</b>：v4 0.13–0.23%，v3 0.14–0.17%，在波动范围内。</li>
<li><b>v5（v4 + 所有物品在灶台前区域内外随机摆放；在 L20 上训练，L20 的复现验证已通过）没有修好它要修的问题</b>：测试集里"酒瓶在灶台前"为真的 11 帧（任务扰动的同一个回合），v4 四组认出 10 / 11 / 11 / 0，v5 四组认出 0 / 0 / 0 / 6；PRO 新原子认出 177–185 / 193（v4 182–191）。其余指标和 v4 相当：全部原子判错 0.08–0.22%，位置扰动原有原子 0.10–0.16%（v4 0.20–0.55%），原版 LIBERO 0.09–0.15%。原因未查（正例只有 11 帧、来自一个回合；v5 数据也带着酒瓶的标签噪声），按用户指示暂停实验，留到复盘讨论。v5 的数字也经调度会话独立复核，完全一致。</li>
</ul>"""


def build(path: str = os.path.join(OUT, "vlm-v4.html")) -> str:
    pro2, tierb, fr = V.load("pro2-vlm-"), V.load("vlm-"), frames()
    deps = ""
    p = os.path.expanduser("~/swm-artifacts/vlm-rt/.geom-deps.md5")
    if os.path.exists(p):
        deps = "；".join(" ".join(l.split()[::-1]) for l in open(p) if l.strip())
    body = f"""
<h1>VLM 感知 v4 / v5：外观随机化 + 问题去掉颜色词；v5 加物品在灶台前随机摆放（不含"不确定"，各 4 个种子）</h1>
<div class="muted">DESIGN §10.12 · 2026-12-06 · 相对 v3 只改两处：(1) 外观随机化（规则 3）：场景里所有可见物体（4 个物品、柜子、灶台、酒架、桌子）随机染色（全色相）、35% 换贴图、15% 去贴图、高光 / 光泽 / 反射随机；4 个可移动物品整体缩放 0.8–1.3 倍；(2) 问题不含颜色词。v4 数据：种子 60000–60499，在 L20 上采集和渲染，21,076 帧。测试与 v2 / v3 相同，只做测试</div>
<div class="card">{VERDICT}</div>
<h2>拆开两处改动</h2><div class="card">{group_table(pro2, fr)}</div>
<h2>逐个模型</h2><div class="card">{per_model(pro2, tierb, fr)}</div>
<h2>物体外观扰动：按任务（即按 PRO 的变体资产）</h2><div class="card">{variant_table(pro2, fr)}</div>
<h2>训练</h2><div class="card">{curves()}</div>
<h2>说明</h2><div class="card"><ul>
<li><b>和规则 3 的一处偏离</b>（用户 2026-12-06 确认）：尺寸缩放只作用于 4 个可移动物品，柜子、灶台、酒架不缩放。它们带关节，缩放会挪动抽屉滑轨和旋钮，脚本技能是按这些几何关系写的。颜色和材质仍作用于所有可见物体。LIBERO-PRO 唯一的尺寸变体（大碗）属于可移动物品。</li>
<li>外观由回合种子决定，不针对任何一种 PRO 变体；规则在看到 v4 的任何结果之前定下（§10.12 规则 3）。</li>
<li>依赖几何线未提交的代码（运行时由 tools/vlm_runtime.sh 拷进运行目录）：{deps}。主工作区有完整备份（~/swm-artifacts/main-tree-backup-20261206T0644Z/）。</li>
<li>v4 只训了不含"不确定"的版本（用户定）；v3 在问法拆分里也用不含"不确定"的两组，配置一致。</li>
</ul></div>
"""
    page = (f'<!doctype html><html lang="zh"><head><meta charset="utf-8"><title>VLM 感知 v4</title>'
            f'<style>{R.CSS}</style></head><body>{body}</body></html>')
    with open(path, "w") as f:
        f.write(page)
    print(f"{path}  {len(page) / 1024:.0f} KB")
    return path


if __name__ == "__main__":  # pragma: no cover
    build()
