"""One HTML page for §10.12 v3: v2 plus three label/data fixes (an item in front of the stove is also on the table;
the cheese placed at random >= 1.5 cm from the stove-front border; copies with the wine bottle knocked over), nothing
else changed. Full 2x2 (with / without "unsure" x seeds 0 / 1) for v2 and v3, same tests and scoring as the v2 page
(tier (b) 330 frames, tier (c) v2 2,934 PRO frames, PRO vocabulary, `on(x, table)` in front of the stove not scored).

    python3 -m swm.vlm_v3_report     → docs/libero/perception/vlm-v3.html
"""
from __future__ import annotations

import json
import os

from . import vlm_report as R
from . import vlm_v2_report as V
from .libero_perception import OUT, grounded_atoms

V.MODELS = [("q35-4b-v2-q45", "v2 含不确定 · 种子 0"), ("q35-4b-v2-s1-q45", "v2 含不确定 · 种子 1"),
            ("q35-4b-v2-nounsure-q45", "v2 去掉不确定 · 种子 0"), ("q35-4b-v2-nounsure-s1-q45", "v2 去掉不确定 · 种子 1"),
            ("q35-4b-v3-q45", "v3 含不确定 · 种子 0"), ("q35-4b-v3-s1-q45", "v3 含不确定 · 种子 1"),
            ("q35-4b-v3-nounsure-q45", "v3 去掉不确定 · 种子 0"), ("q35-4b-v3-nounsure-s1-q45", "v3 去掉不确定 · 种子 1")]
OLD = set(grounded_atoms())


def old_wrong(rows) -> float:
    """Wrong rate over the original 38 atoms only (PRO-vocabulary labels; on table in front of the stove skipped)."""
    n = w = 0
    for r in rows:
        O, T, U = ({tuple(a) for a in r[k]} for k in ("oracle", "true", "unknown"))
        for a in OLD:
            if a[0] == "on" and a[2] == "table" and ("on", a[1], "stove_front") in O:
                continue
            n += 1
            w += a not in U and (a in T) != (a in O)
    return w / max(1, n)


def pct2(x: float) -> str:
    return f"{x * 100:.2f}%"


def main_table(pro2, tierb) -> str:
    fr = {r["seed"]: r for r in json.load(open(os.path.join(OUT, "frames-pro2.json")))["rows"]}
    body = []
    for m, name in V.MODELS:
        if m not in pro2:
            continue
        rows = pro2[m]
        st = V.stats(rows, True)
        by = {k: [r for r in rows if fr[r["seed"]]["kind"] == k] for k in ("task", "swap", "object")}
        ob = V.stats(by["object"], True)
        b = V.stats(tierb[m], False)["_all"]["wrong_rate"] if m in tierb else float("nan")
        sw = old_wrong(by["swap"])
        body.append(f'<tr><td class="l">{name}</td><td>{pct2(st["_all"]["wrong_rate"])}</td>'
                    f'<td>{pct2(old_wrong(rows))}</td><td{" class=ok" if sw < 0.0015 else ""}>{pct2(sw)}</td>'
                    f'<td>{pct2(old_wrong(by["object"]))}</td><td>{pct2(st["_all"]["U_rate"])}</td>'
                    f'<td>{pct2(ob["_all"]["U_rate"])}</td><td>{st["_new"]["tp"]}/{st["_new"]["pos"]}</td>'
                    f'<td>{pct2(b)}</td></tr>')
    return ('<table><thead><tr><th class="l">模型</th><th>全部原子判错</th><th>原有 38 个原子判错</th>'
            '<th>位置扰动·原有原子判错</th><th>物体扰动·原有原子判错</th><th>不确定</th><th>物体扰动·不确定</th>'
            '<th>PRO 新原子认出</th><th>(b) 原版 330 帧判错</th></tr></thead>'
            f'<tbody>{"".join(body)}</tbody></table>')


VERDICT = """<h4>结论（数字经调度会话用独立代码复核：位置扰动的原有原子判错 v3 0.09 / 0.08 / 0.22 / 0.13%，v2 0.61 / 0.41 / 0.22 / 0.35%）</h4><ul>
<li><b>v3 修好了位置扰动下的"灶台前判宽"</b>：原有原子判错率降到 v2 的约三分之一（含"不确定"的两组从 0.61% / 0.41% 降到 0.09% / 0.08%）。三处标签和数据修正针对的就是这个问题，效果符合预期。</li>
<li><b>其余指标和 v2 相比都在种子波动范围内</b>：全部原子判错 0.08–0.44%（v2 0.16–0.53%），原版 LIBERO 330 帧 0.10–0.14%。</li>
<li><b>代价：PRO 新原子认出率略降</b>（181–192 / 193，v2 188–193）。漏掉的几乎全是任务扰动里同一个任务的"酒瓶在灶台前"（第 6 号任务，闭环把酒瓶挪进了灶台前区域）。v3 把"灶台前"收窄了，而训练数据里随机摆进这个区域的只有奶酪，酒瓶很少出现在那里。改法（候选，不在已批的 v4 范围内）：让所有物品都在灶台前区域内外随机摆放。</li>
<li><b>"不确定"类别的好处在 v3 里没有重现</b>：含"不确定"0.08% / 0.21%，去掉 0.44% / 0.12%，两组的范围重叠。种子之间的波动很大（同配置相差最多约 4 倍），主要来自物体外观扰动这一类（0.11–0.84%）。结合闭环结果（"不确定"不提高成功率、多 15% 的重新规划），v4 按已批方案只训去掉"不确定"的版本，用 4 个种子估计波动。</li>
<li>物体外观扰动下"不确定"仍是 12%，说明没见过的外观仍是主要难点。这正是 v4（外观随机化 + 去掉颜色词）要解决的。</li>
</ul>"""


def build(path: str = os.path.join(OUT, "vlm-v3.html")) -> str:
    V.VERDICT = VERDICT
    pro2, tierb = V.load("pro2-vlm-"), V.load("vlm-")
    fr = {r["seed"]: r for r in json.load(open(os.path.join(OUT, "frames-pro2.json")))["rows"]}
    body = f"""
<h1>VLM 感知 v3：修正标签和数据（相对 v2 只改三处）</h1>
<div class="muted">DESIGN §10.12 · 2026-12-06 · 三处修正：灶台前的物体同时标"在桌上"；奶酪随机摆放、离灶台前区域边界至少 1.5 cm；加入酒瓶倒下的副本（概率 0.3）。其余和 v2 相同：原版 LIBERO 文件、45 题、LoRA r=32、600 步。v3 数据：种子 40000–40499。测试 (c) v2：PRO 官方初始状态 2,934 帧（任务 561、位置 768、物体外观 1,605），只做测试</div>
<div class="card">{VERDICT}</div>
<h2>v2 与 v3（各 2×2：含 / 去掉"不确定" × 两个种子）</h2>
<div class="card">{main_table(pro2, tierb)}</div>
<h2>按扰动类型</h2>
<div class="card">{V.kind_table(pro2)}</div>
<h2>物体外观扰动：逐谓词</h2>
<div class="card">{V.pred_table(pro2, True, lambda r: fr[r["seed"]]["kind"] == "object")}</div>
<h2>训练</h2><div class="card">{curves()}</div>
"""
    page = (f'<!doctype html><html lang="zh"><head><meta charset="utf-8"><title>VLM 感知 v3</title>'
            f'<style>{R.CSS}</style></head><body>{body}</body></html>')
    with open(path, "w") as f:
        f.write(page)
    print(f"{path}  {len(page) / 1024:.0f} KB")
    return path


def curves() -> str:
    import re
    rows = []
    for m, name in V.MODELS:
        base = m.replace("-q45", "")
        p = os.path.expanduser(f"~/swm-artifacts/vlm-ft/{base}/train.log")
        if os.path.exists(p):
            pts = re.findall(r"step (\d+) val_loss ([\d.]+)", open(p).read())
            rows.append(f'<tr><td class="l">{name}</td>' + "".join(f"<td>{v}</td>" for _, v in pts) + "</tr>")
    head = "".join(f"<th>{s}</th>" for s in (0, 150, 300, 450, 600))
    return f'<table class="small"><thead><tr><th class="l">验证损失（第几步）</th>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table>'


if __name__ == "__main__":  # pragma: no cover
    build()
