"""One HTML page for §10.12 v2: the LIBERO-PRO vocabulary (45 questions) and tier (c) v2 = LIBERO-PRO official inits
of the task, swap AND object kinds (465 states). Every model is scored in the PRO vocabulary; atoms a model was never
asked (the v1 models' 35 questions) count as "no". Local copies of the PPU outputs in docs/libero/perception:
frames.json, frames-pro2.json, frames/, pro2-vlm-<m>.jsonl, vlm-<m>.jsonl, ft-<m>-train.log.

    python3 -m swm.vlm_v2_report      → docs/libero/perception/vlm-v2.html
"""
from __future__ import annotations

import html
import json
import os
import re
from typing import Dict, List

from . import vlm_report as R
from .libero_perception import OUT, grounded_atoms

MODELS = [("qwen35-4b-q45", "4B 零样本"), ("qwen4-35b-q45", "35B-A3B 零样本"),
          ("q35-4b-v1", "v1（35 题）"), ("q35-4b-v1-nounsure", "v1 去掉不确定"), ("q35-4b-v1-1200", "v1 1200 步"),
          ("q35-4b-v2-q45", "v2（45 题）"), ("q35-4b-v2-s1-q45", "v2 换种子"), ("q35-4b-v2-nounsure-q45", "v2 去掉不确定"),
          ("q35-4b-v2-nounsure-s1-q45", "v2 去掉不确定 换种子")]
KINDS = [("task", "任务扰动"), ("swap", "位置扰动"), ("object", "物体外观扰动")]
STATE = ("open", "closed", "device_on", "in_hand")
NEW = set(grounded_atoms(pro=True)) - set(grounded_atoms())      # the 10 atoms only the PRO vocabulary has


def stats(rows: List[dict], pro: bool) -> Dict[str, dict]:
    st: Dict[str, dict] = {}
    atoms = grounded_atoms(pro=pro)
    for r in rows:
        O, T, U = ({tuple(a) for a in r[k]} for k in ("oracle", "true", "unknown"))
        for a in atoms:
            if pro and a[0] == "on" and a[2] == "table" and ("on", a[1], "stove_front") in O:
                continue                        # in front of the stove: physically on the table, but the PRO labels
                                                # say only stove_front — ambiguous, not scored (see to_original_vocab)
            for key in (a[0], "_all") + (("_state",) if a[0] in STATE else ()) + (("_new",) if a in NEW else ()):
                s = st.setdefault(key, dict(n=0, pos=0, U=0, wrong=0, tp=0))
                truth = a in O
                s["n"] += 1
                s["pos"] += truth
                if a in U:
                    s["U"] += 1
                elif (a in T) != truth:
                    s["wrong"] += 1
                elif truth:
                    s["tp"] += 1
    for s in st.values():
        s["wrong_rate"], s["U_rate"] = s["wrong"] / s["n"], s["U"] / s["n"]
        s["recall"] = s["tp"] / max(1, s["pos"])
    return st


def to_original_vocab(r: dict) -> dict:
    """Tier (b) is labelled in the original vocabulary, where an item in front of the stove is on the table; in the
    PRO vocabulary it is on stove_front instead (libero_world.observe: a support match suppresses `on table`). A 45-
    question answer on(x, stove_front) therefore means on(x, table) here — otherwise 134 of v2's 141 `on` errors on
    tier (b) are this relabelling (cheese, which our own layout puts in front of the stove), not perception."""
    T = {tuple(a) for a in r["true"]}
    T |= {("on", a[1], "table") for a in T if a[0] == "on" and a[2] == "stove_front"}
    return {**r, "true": sorted(map(list, T))}


def load(prefix: str) -> Dict[str, List[dict]]:
    out = {}
    for m, _ in MODELS:
        p = os.path.join(OUT, f"{prefix}{m}.jsonl")
        if os.path.exists(p):
            rows = [json.loads(l) for l in open(p)]
            if prefix == "vlm-":
                rows = [to_original_vocab(r) if r.get("asked") == "q45" else r for r in rows]
            out[m] = rows
    return out


def pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def cell(s: dict, key: str = "wrong_rate", bad: float = 0.02, good: float = 0.005) -> str:
    v = s[key]
    cls = " class=bad" if key == "wrong_rate" and v >= bad else (" class=ok" if key == "wrong_rate" and v < good else "")
    return f"<td{cls}>{pct(v)}</td>"


def kind_table(pro2: Dict[str, List[dict]]) -> str:
    allrows = json.load(open(os.path.join(OUT, "frames-pro2.json")))["rows"]
    fr = {r["seed"]: r for r in allrows}                 # an episode's frames share its seed and kind
    head = "".join(f'<th colspan="4">{n}（{sum(1 for r in allrows if r["kind"] == k)} 帧）</th>' for k, n in KINDS)
    sub = "<th>全部判错</th><th>状态类判错</th><th>不确定</th><th>新原子召回</th>" * len(KINDS)
    rows = []
    for m, name in MODELS:
        if m not in pro2:
            continue
        cells = []
        for k, _ in KINDS:
            st = stats([r for r in pro2[m] if fr[r["seed"]]["kind"] == k], pro=True)
            new = st.get("_new", {"pos": 0, "recall": 0})
            cells.append(cell(st["_all"]) + cell(st["_state"]) + f'<td>{pct(st["_all"]["U_rate"])}</td>'
                         + f'<td>{pct(new["recall"])}<span class=muted> /{new["pos"]}</span></td>')
        note = "" if len(pro2[m]) == len(allrows) else f'<span class="muted">（仅 {len(pro2[m])} 帧）</span>'
        rows.append(f'<tr><td class="l">{html.escape(name)}{note}</td>{"".join(cells)}</tr>')
    return (f'<table><thead><tr><th rowspan="2" class="l">模型</th>{head}</tr><tr>{sub}</tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table>')


def pred_table(data: Dict[str, List[dict]], pro: bool, rows_filter=None) -> str:
    preds = [("on", "on"), ("in", "in"), ("in_hand", "in_hand"), ("open", "open"), ("device_on", "device_on"),
             ("_new", "PRO 新增 10 个原子")]
    ms = [(m, n) for m, n in MODELS if m in data]
    head = "".join(f'<th colspan="3">{html.escape(n)}</th>' for _, n in ms)
    sub = "<th>判错</th><th>不确定</th><th>真召回</th>" * len(ms)
    sts = {m: stats([r for r in data[m] if rows_filter is None or rows_filter(r)], pro) for m, _ in ms}
    body = []
    for p, label in preds:
        if p not in sts[ms[0][0]]:
            continue
        s0 = sts[ms[0][0]][p]
        cells = "".join(cell(sts[m][p]) + f'<td>{pct(sts[m][p]["U_rate"])}</td><td>{pct(sts[m][p]["recall"])}</td>'
                        for m, _ in ms)
        body.append(f'<tr><td class="l">{label}</td><td>{s0["pos"]}/{s0["n"]}</td>{cells}</tr>')
    return (f'<table><thead><tr><th rowspan="2" class="l">谓词</th><th rowspan="2">真/总</th>{head}</tr>'
            f'<tr>{sub}</tr></thead><tbody>{"".join(body)}</tbody></table>')


def examples(pro2: Dict[str, List[dict]], n: int = 4) -> str:
    """Object-kind frames where some PRO-new or state atom is true."""
    fr = {r["seed"] * 1000 + r["k"]: r for r in json.load(open(os.path.join(OUT, "frames-pro2.json")))["rows"]}
    by = {m: {r["seed"] * 1000 + r["k"]: r for r in rows} for m, rows in pro2.items()}
    from .vlm_perception import questions
    qtext = {a: q for q, a in questions(1)}
    picks, seen_task = [], set()
    for key, f in sorted(fr.items()):
        interesting = [tuple(a) for a in f["oracle"] if tuple(a) in NEW or a[0] in ("open", "in_hand", "device_on")]
        if f["kind"] != "object" or not interesting or f["task"] in seen_task:
            continue
        picks.append((key, f, interesting[:3]))
        seen_task.add(f["task"])
        if len(picks) >= n:
            break
    show = [m for m in ("qwen4-35b-q45", "q35-4b-v1", "q35-4b-v2-q45") if m in by]
    cards = []
    for key, f, atoms in picks:
        rows = []
        for a in atoms:
            cells = []
            for m in show:
                r = by[m].get(key)
                if r is None:
                    cells.append("<td>—</td>")
                    continue
                T, U = {tuple(x) for x in r["true"]}, {tuple(x) for x in r["unknown"]}
                v = "不确定" if a in U else ("是" if a in T else "否")
                cls = "unk" if a in U else ("ok" if a in T else "bad")
                cells.append(f'<td class="{cls}">{v}</td>')
            rows.append(f'<tr><td class="l">{html.escape(qtext.get(a, str(a)))}</td><td>是</td>{"".join(cells)}</tr>')
        heads = "".join(f"<th>{html.escape(dict(MODELS)[m])}</th>" for m in show)
        cards.append(f'<div class="ex"><h4>{html.escape(f["name"])} <span class="muted">· 第 {f["k"]} 步后</span></h4>'
                     f'<div class="imgs"><figure><img src="{R.img(f["images"]["agentview"])}"><figcaption>前视</figcaption></figure>'
                     f'<figure><img src="{R.img(f["images"]["robot0_eye_in_hand"])}"><figcaption>腕部</figcaption></figure></div>'
                     f'<table class="small"><thead><tr><th class="l">问题（真值为"是"）</th><th>真值</th>{heads}</tr></thead>'
                     f'<tbody>{"".join(rows)}</tbody></table></div>')
    return "".join(cards)


def curves() -> str:
    pts = {}
    for m in ("q35-4b-v2", "q35-4b-v2-s1", "q35-4b-v2-nounsure"):
        p = os.path.join(OUT, f"ft-{m}-train.log")
        if os.path.exists(p):
            pts[m] = re.findall(r"step (\d+) val_loss ([\d.]+)", open(p).read())
    if not pts:
        return ""
    steps = sorted({int(s) for v in pts.values() for s, _ in v})
    head = "".join(f"<th>{s}</th>" for s in steps)
    body = "".join(f'<tr><td class="l">{m}</td>' + "".join(f"<td>{dict((int(a), b) for a, b in v).get(s, '')}</td>" for s in steps)
                   + "</tr>" for m, v in pts.items())
    return f'<table class="small"><thead><tr><th class="l">验证损失</th>{head}</tr></thead><tbody>{body}</tbody></table>'


VERDICT = """<h4>结论（全部 9 个模型 × 2,934 帧，2026-12-06；数字经监控会话用独立代码复核）</h4><ul>
<li><b>v2 补齐了 PRO 词表</b>：PRO 新增的 10 个原子（酒架、灶台前区域、拿着盘子、酒瓶在碗里）为真时，v2 四组认出 188–193 / 193；v1 是 0（从没被问过），35B 零样本 164，4B 零样本 70。</li>
<li><b>整体判错率</b>（PRO 词表；灶台前物体的"在桌上"不计分）：v2 0.20% / 0.16%（两个种子），v1 0.48%，35B 零样本 4.53%，4B 零样本 6.93%。只看原有 38 个谓词：v2 0.18% / 0.19%，v1 0.43%。</li>
<li><b>位置扰动：没有稳定的退步</b>（更正之前的说法）。原有谓词判错：v2 种子 0 是 0.61%，另外三组 v2 是 0.22–0.41%，v1 是 0.27–0.41%。种子 0 偏高主要来自"灶台前判宽"：倒下的酒瓶、紧挨灶台的碗被说成"在灶台前、不在桌上"。这种错误确实存在，但出现多少随种子变化。</li>
<li><b>"不确定"类别：方向稳定，代价不小</b>。整体判错率：带"不确定"0.20% / 0.16%，去掉 0.37% / 0.53%，组间差约 0.27 个百分点，大于组内种子差（0.04 和 0.16）。但带"不确定"的模型有 8.2% / 7.7% 的原子答"不确定"（物体外观扰动下 12.4% / 11.3%），粗算<b>每少错一次，要多答约 30 次"不确定"</b>。值不值取决于 S2 里一次"不确定"的代价：被惯性补上（物体没被碰过时沿用上次的值）几乎免费；要重新观察或换几何管线就有成本。这需要接进闭环才能回答。</li>
<li><b>原版 LIBERO 330 帧</b>（按词表换算后）：v2 0.12%，v1 0.05%，都在 0.25% 以下。不换算的话 v2 是 1.2%，几乎全是"灶台前 / 在桌上"的定义差异。</li>
<li><b>训练步数</b>：v1 1,200 步在 PRO 上反而略差（0.73% 对 0.48%），600 步足够。</li>
<li><b>v3 改法</b>（只改我们自己的数据生成，仍只用原版 LIBERO 文件）：训练标签里灶台前的物体同时标"在桌上"，去掉人为互斥；奶酪位置随机化，避开 y = 0.25 这条区域边界，边界两侧都放足样本；加入物体倒下的状态。</li>
<li><b>没回答的</b>：逐帧准确率不等于任务成功率；还没在同一批帧上和 SAM3 几何线比较；问题用了外观词（"黑色柜子"），物体外观扰动的结果混有"颜色说错"的因素（按规则 2 没改）。</li>
</ul>"""


def build(path: str = os.path.join(OUT, "vlm-v2.html")) -> str:
    pro2 = load("pro2-vlm-")
    tierb = load("vlm-")
    fr = {r["seed"]: r for r in json.load(open(os.path.join(OUT, "frames-pro2.json")))["rows"]}
    body = f"""
<h1>VLM 感知 v2：PRO 词表（45 题）＋ 物体外观扰动测试</h1>
<div class="muted">DESIGN §10.12 · 2026-12-05 · v2 训练数据：原版 LIBERO-goal 场景（push_the_plate_to_the_front_of_the_stove.bddl），PRO 词表，种子 30000+，18,370 帧；LoRA 600 步 × 8 · 测试 (c) v2：PRO 官方初始状态 2,934 帧（任务 561、位置 768、物体外观 1,605），训练从未接触 · 所有模型都按 PRO 词表打分，没问过的原子按"否"算</div>
<div class="card">{VERDICT}</div>

<h2>(c) v2：按扰动类型</h2>
<div class="card">{kind_table(pro2)}
<div class="muted small" style="margin-top:6px">"新原子召回"：PRO 词表新增的 10 个原子（酒架、灶台前区域、拿着盘子、酒瓶在碗里）为真时答"是"的比例，斜线后是为真的个数。绿色：判错 &lt; 0.5%；红色：≥ 2%。</div></div>

<h2>(c) v2 物体外观扰动：逐谓词</h2>
<div class="card">{pred_table(pro2, True, lambda r: fr[r["seed"]]["kind"] == "object")}</div>
<h2>(c) v2 全部 2,934 帧：逐谓词</h2>
<div class="card">{pred_table(pro2, True)}</div>

<h2>(b) 原版 LIBERO 330 帧（按原版词表打分）</h2>
<div class="card">{pred_table(tierb, False)}</div>

<h2>训练</h2>
<div class="card">{curves()}</div>

<h2>例子：物体外观扰动（黄柜子、大碗、白瓶子……）</h2>
<div class="grid2">{examples(pro2)}</div>

<h2>说明</h2>
<div class="card"><ul>
<li><b>称呼的混杂因素</b>：问题里用外观词（"黑色柜子"等，§10.11 的称呼测试），物体外观扰动场景里柜子是黄的。按 §10.12 规则 2，事先规定不针对 PRO 变体调整称呼，所以没改；这一类的结果同时包含"认状态"和"认出被叫错颜色的物体"两部分。</li>
<li><b>状态为真的样本少</b>：物体扰动场景的闭环大多没做成，249 帧里手里拿着 12 帧、抽屉开 28 帧、灶台开 3 帧；新原子为真的也只有几十个。召回率的置信区间很宽，判错率（主要由"为假"的原子决定）更可靠。</li>
<li><b>(c) 上的同一问题</b>：PRO 标签里灶台前的物体不算"在桌上"，但物理上它就在桌上，模型答"是"不算感知错误。所以物体在灶台前时，on(x, table) 这个原子不计分。</li>
<li><b>(b) 上的词表换算</b>：原版词表里灶台前的物体算"在桌上"，PRO 词表里只算"在灶台前区域"。v2 在 (b) 上答 on(x, stove_front) 时按 on(x, table) 计；不换算的话，v2 在 (b) 上"放在…上"的判错是 2.9%，其中 134 / 141 个是奶酪的这种重新标注（我们的自定义摆放总把奶酪放在灶台前，v2 训练数据在这点上有偏）。</li>
<li>v1 模型只被问过 35 题，新增原子按"否"计，所以 v1 的"新原子召回"恒为 0，这正是 v2 要补的。</li>
<li>防泄漏：v2 训练数据只用原版 LIBERO 文件（"推盘子"任务的 BDDL 定义了灶台前区域，酒架在原版场景里本来就有）；PRO 的 BDDL、初始状态、变体资产只用于测试。</li>
</ul></div>
"""
    page = (f'<!doctype html><html lang="zh"><head><meta charset="utf-8"><title>VLM 感知 v2</title>'
            f'<style>{R.CSS}</style></head><body>{body}</body></html>')
    with open(path, "w") as f:
        f.write(page)
    print(f"{path}  {len(page) / 1024:.0f} KB")
    return path


if __name__ == "__main__":  # pragma: no cover
    build()
