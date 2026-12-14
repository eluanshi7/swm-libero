"""One HTML page for §10.12 v6 (control for task 2): v4's recipe and appearance randomisation, data labelled only on
settled frames (items not in the hand at rest and supported; held items left out of the stillness check). Four seeds
without "unsure", compared with v4 / v5 under two scorings:

  old   the v2-v5 scoring (PRO vocabulary, simulator relations, on(x, table) in front of the stove not scored)
  new   the state model's truth (swm/state_model.py via swm/vlm_relabel.py → truth-sm.jsonl): frames not settled and
        undetermined atoms left out; atoms about what the cameras do not show counted apart

    python3 -m swm.vlm_v6_report     → docs/libero/perception/vlm-v6.html
"""
from __future__ import annotations

import json
import os
import re

from . import vlm_relabel as RL
from . import vlm_report as R
from . import vlm_v2_report as V
from .libero_perception import OUT
from .vlm_v3_report import old_wrong, pct2

SEEDS = ("", "-s1", "-s2", "-s3")
VERSIONS = (("v4", "v4：外观随机化"), ("v5", "v5：v4 + 物品在灶台前随机摆放"), ("v6", "v6：v4 + 只标已静止的帧"))


def name(v: str, s: str) -> str:
    return f"q35-4b-{v}-nounsure{s}-q45p"


def targeted(rows, fr) -> dict:
    """The two failure cases v5 / v6 were made for: the knocked-over wine missed on the table (swap kind), and the
    wine in front of the stove (11 frames, one episode of the task kind)."""
    miss = found = 0
    for r in rows:
        O, T = {tuple(a) for a in r["oracle"]}, {tuple(a) for a in r["true"]}
        if fr[r["seed"]]["kind"] == "swap" and ("on", "wine", "table") in O and ("on", "wine", "table") not in T:
            miss += 1
        if ("on", "wine", "stove_front") in O:
            found += ("on", "wine", "stove_front") in T
    return {"miss": miss, "found": found}


def collect():
    V.MODELS = [(name(v, s), f"{v} · 种子 {i}") for v, _ in VERSIONS for i, s in enumerate(SEEDS)]
    pro2, tierb = V.load("pro2-vlm-"), V.load("vlm-")
    fr = {r["seed"]: r for r in json.load(open(os.path.join(OUT, "frames-pro2.json")))["rows"]}
    ms = [name(v, s) for v, _ in VERSIONS for s in SEEDS if name(v, s) in pro2]
    new = RL.score(",".join(ms), test="pro2")
    new_b = RL.score(",".join(ms), test="")
    res = {}
    for m in ms:
        rows = pro2[m]
        st = V.stats(rows, True)
        by = {k: old_wrong([r for r in rows if fr[r["seed"]]["kind"] == k]) for k in ("task", "swap", "object")}
        res[m] = {"old": st["_all"]["wrong_rate"], "task": by["task"], "swap": by["swap"], "object": by["object"],
                  "new_tp": st["_new"]["tp"], "new_pos": st["_new"]["pos"],
                  "b_old": V.stats(tierb[m], False)["_all"]["wrong_rate"] if m in tierb else float("nan"),
                  "sm": new[m], "sm_b": new_b[m], **targeted(rows, fr)}
    return res


def per_model(res) -> str:
    body = []
    for v, title in VERSIONS:
        for i, s in enumerate(SEEDS):
            m = name(v, s)
            if m not in res:
                continue
            x = res[m]
            body.append(f'<tr><td class="l">{v} · 种子 {i}</td><td>{pct2(x["old"])}</td><td>{pct2(x["task"])}</td>'
                        f'<td>{pct2(x["swap"])}</td><td>{pct2(x["object"])}</td><td>{x["new_tp"]}/{x["new_pos"]}</td>'
                        f'<td>{pct2(x["b_old"])}</td><td><b>{pct2(x["sm"]["wrong_rate"])}</b></td>'
                        f'<td>{x["sm"]["wrong_unseen"]}</td><td>{pct2(x["sm_b"]["wrong_rate"])}</td>'
                        f'<td>{x["miss"]}</td><td>{x["found"]}/11</td></tr>')
    return ('<table><thead><tr><th class="l">模型（都不含"不确定"）</th>'
            '<th>旧口径<br>全部原子判错</th><th>任务扰动<br>原有原子</th><th>位置扰动<br>原有原子</th><th>物体外观扰动<br>原有原子</th>'
            '<th>PRO 新原子<br>认出</th><th>旧口径<br>(b) 330 帧</th>'
            '<th>新口径<br>pro2 判错</th><th>新口径<br>看不见的原子判错（个）</th><th>新口径<br>(b) 判错</th>'
            '<th>位置扰动<br>漏判酒瓶在桌上（帧）</th><th>酒瓶在灶台前<br>认出</th>'
            f'</tr></thead><tbody>{"".join(body)}</tbody></table>')


def group_table(res) -> str:
    body = []
    for v, title in VERSIONS:
        xs = [res[name(v, s)] for s in SEEDS if name(v, s) in res]
        if not xs:
            continue

        def cell(f):
            vals = [f(x) for x in xs]
            return f'{pct2(sum(vals) / len(vals))}<span class="muted">（{pct2(min(vals))}–{pct2(max(vals))}）</span>'
        body.append(f'<tr><td class="l">{title}<span class="muted">（{len(xs)} 个种子）</span></td>'
                    f'<td>{cell(lambda x: x["old"])}</td><td><b>{cell(lambda x: x["sm"]["wrong_rate"])}</b></td>'
                    f'<td>{cell(lambda x: x["swap"])}</td><td>{cell(lambda x: x["object"])}</td>'
                    f'<td>{cell(lambda x: x["b_old"])}</td><td>{cell(lambda x: x["sm_b"]["wrong_rate"])}</td></tr>')
    return ('<table><thead><tr><th class="l">组</th><th>旧口径 pro2</th><th>新口径 pro2</th><th>位置扰动·原有原子（旧）</th>'
            '<th>物体外观扰动·原有原子（旧）</th><th>旧口径 (b)</th><th>新口径 (b)</th></tr></thead>'
            f'<tbody>{"".join(body)}</tbody></table><div class="muted small" style="margin-top:6px">平均值（种子间最小–最大）。</div>')


def curves() -> str:
    rows = []
    for i, s in enumerate(SEEDS):
        p = os.path.expanduser(f"~/swm-artifacts/vlm-ft/q35-4b-v6-nounsure{s}/train.log")
        if os.path.exists(p):
            pts = re.findall(r"step (\d+) val_loss ([\d.]+)", open(p).read())
            rows.append(f'<tr><td class="l">v6 · 种子 {i}</td>' + "".join(f"<td>{v}</td>" for _, v in pts) + "</tr>")
    head = "".join(f"<th>{s}</th>" for s in (0, 150, 300, 450, 600))
    return f'<table class="small"><thead><tr><th class="l">验证损失（第几步）</th>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table>'


VERDICT = """<h4>结论</h4><div class="muted small">核对：pro2 旧口径判错数、pro2 新口径判错率（含分母 117,311）、看不见的原子判错数（v4 / v5 / v6）已由调度会话用独立代码核对；其余（tier b 两种口径、漏判倒下酒瓶的帧数、seed 633 那 11 帧、新原子认出数、种子 1 的物体外观错误分项）为 VLM 线统计。</div><ul>
<li><b>v6 修好了它要修的标签噪声</b>：位置扰动里"酒瓶倒下横在灶台前、漏判在桌上"，v4 四组漏 39 / 7 / 101 / 67 帧，v6 0 / 1 / 0 / 0（v5 0 / 0 / 2 / 0；VLM 线统计）。位置扰动的原有原子判错 v4 0.20–0.55%，v6 0.14–0.22%。</li>
<li><b>整体和 v4 / v5 同一水平</b>：旧口径全部原子判错 v6 0.08 / 0.17 / 0.10 / 0.08%（v4 0.08–0.24%，v5 0.08–0.22%）；新口径 v6 0.11 / 0.22 / 0.13 / 0.12%（v4 0.14–0.31%，v5 0.12–0.28%）（调度已用独立代码核对）。种子间波动仍大：v6 种子 1 在物体外观扰动上错 137 个原子（碗被判"在手里"、"不在桌上"为主；VLM 线统计）。</li>
<li><b>新口径比旧口径高，原因在定义而不在模型</b>：新定义的"开"和 LIBERO 一致（拉出 14 cm 以上），四版模型都按旧定义把开到一半的抽屉答成开，pro2 上这一项约 98 个原子。任务 2 用新定义的标签重训，才能看出模型能否学会新定义。</li>
<li><b>看不见的原子</b>（pro2 已静止帧上 8.0%，主要是插在酒架里被挡住的酒瓶）：v6 判错 13 / 6 / 7 / 9 个，v4 11–32 个，v5 20–37 个（调度已用独立代码核对）；单列，不计入判错率。</li>
<li><b>"酒瓶在灶台前"11 帧</b>：v6 四组都是 0 / 11。状态模型重判：9 帧未定（边界带内）、1 帧没静止，只有 1 帧判真；按新口径只有这 1 帧计分（VLM 线统计）。</li>
</ul>"""


def build(path: str = os.path.join(OUT, "vlm-v6.html")) -> str:
    res = collect()
    json.dump(res, open(os.path.join(OUT, "vlm-v6-summary.json"), "w"), indent=1)
    body = f"""
<h1>VLM 感知 v6：只标已静止的帧（任务 2 的对照组；不含"不确定"，4 个种子）</h1>
<div class="muted">DESIGN §10.12 · 2026-12-06 · 相对 v4 只改一处：只在已静止的帧上出标签（不在手里的物品速度 &lt; 5 mm/s 且有支撑；手里的物品不参与静止判断），没静止的帧跳过（6.5%）。数据种子 80000–80494，19,601 帧（训练 18,590 / 验证 1,011），PPU 4 张卡各训一个种子（600 步，bs 8），评测与 v4 / v5 相同</div>
<div class="card">{VERDICT}</div>
<h2>三版对比</h2><div class="card">{group_table(res)}</div>
<h2>逐个模型</h2><div class="card">{per_model(res)}</div>
<h2>训练</h2><div class="card">{curves()}</div>
<h2>两种口径</h2><div class="card"><ul>
<li><b>旧口径</b>：和 v2–v5 完全相同（PRO 词表，仿真关系作真值，灶台前的物品不计"在桌上"）。</li>
<li><b>新口径</b>：状态建模线的 swm/state_model.py（line/state 81d2387，含 in(x, 抽屉) 竖直边界带的修复）重判每个测试帧的保存状态（swm/vlm_relabel.py test）。排除没静止的帧（pro2 95 帧 = 3.2%，tier b 1 帧）和判未定的原子（边界带内或物品异常：pro2 155 个，tier b 202 个）；看不见的原子（训练标签的可见性规则 vlm_data.unseen，光线投射，按 LIBERO-PRO 改名后的物体归属）单列，不计入判错率。closed 不单独计分（由"开"那一题推出）。</li>
<li>真值文件 ~/swm-artifacts/vlm-relabel-sm-81d2387/truth-sm.jsonl（md5 380dd1a7…），v6 评测结果 ~/swm-artifacts/vlm-eval-v6/，LoRA ~/swm-artifacts/vlm-ft/q35-4b-v6-nounsure*/。</li>
</ul></div>
"""
    page = (f'<!doctype html><html lang="zh"><head><meta charset="utf-8"><title>VLM 感知 v6</title>'
            f'<style>{R.CSS}</style></head><body>{body}</body></html>')
    with open(path, "w") as f:
        f.write(page)
    print(f"{path}  {len(page) / 1024:.0f} KB")
    return path


if __name__ == "__main__":  # pragma: no cover
    build()
