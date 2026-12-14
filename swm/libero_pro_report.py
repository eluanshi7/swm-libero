"""One readable page for the LIBERO-PRO line (docs/libero-pro-plan.md §6–§9): docs/libero/libero-pro.html.

  python3 -m swm.libero_pro_report
"""
from __future__ import annotations

import json
import os

V0 = "docs/libero/libero-pro-goal-v0.json"
V1 = "docs/libero/libero-pro-goal-v1.json"
SWEEP = "docs/libero/libero-pro-learn-v1.json"
SWEEP2 = "docs/libero/libero-pro-learn-v2.json"
POPF = "docs/libero/libero-pop-v0.json"                 # partial order from demonstrations (swm/libero_pop.py)        # literature rule + ablations, same tasks / seeds / noise
GEO = "docs/libero/perception/geometric-v0.json"      # stage-1 perception (ray cast), DESIGN §10.9
SEG = "docs/libero/perception/seg-v0.json"            # stage-2 perception (SAM3) on states-v0, §10.11
PROSEG = "docs/libero/perception/pro-seg-v0.json"     # stage-2 perception on LIBERO-PRO states
# closed-loop compliance ladder (same code, same 1000 episodes): what S2 observes × whether skills use physics assists
LADDER = [("docs/libero/libero-pro-goal-oracle-v2.json", "读仿真器谓词", "有（粘性抓取）"),
          ("docs/libero/libero-pro-goal-seg-v1.json", "只看相机", "有（粘性抓取）"),
          ("docs/libero/libero-pro-goal-noassist-v1.json", "读仿真器谓词", "无（钩拉、摩擦拧旋钮）"),
          ("docs/libero/libero-pro-goal-seg-noassist-v0.json", "只看相机", "无（钩拉、摩擦拧旋钮）")]
OUT = "docs/libero/libero-pro.html"

RULES = [("strict", "严格先验（不学）"), ("generic", "全信（宽松先验）"), ("naive", "一次即判（OLAM 式）"),
         ("count", "计数吸收（LOFT 式）"), ("gated", "门控学习（我们）")]
ABLATIONS = [("gated", "门控（完整）"), ("gated_anystate", "去掉“同一状态”条件"), ("gated_m3", "门槛固定为 3 次")]


def _summary(path, kind, prior):
    d = json.load(open(path))
    return next(s for s in d["summary"] if s["kind"] == kind and s["prior"] == prior)


def data() -> dict:
    from .libero_pro_learn import summarize2
    board = []
    for kind, label, vla in (("task", "任务扰动", "0.09（x-VLA），π0.5 0.00"), ("swap", "位置扰动", "0.38（π0.5）")):
        board.append({"label": label, "v0": _summary(V0, kind, "generic")["within_limit"],
                      "v1": _summary(V1, kind, "generic")["within_limit"],
                      "strict": _summary(V1, kind, "strict")["within_limit"], "vla": vla})
    sweep = summarize2(SWEEP) + (summarize2(SWEEP2) if os.path.exists(SWEEP2) else [])
    return {"board": board, "sweep": sweep}


PAGE = r"""<!doctype html><html lang="zh"><meta charset="utf-8">
<title>LIBERO-PRO：结果一页看懂</title>
<style>
:root{--bg:#f9f9f7;--card:#fcfcfb;--ink:#0b0b0b;--ink2:#52514e;--mute:#898781;--grid:#e1e0d9;--axis:#c3c2b7;
--ring:rgba(11,11,11,.10);--s1:#2a78d6;--s2:#eb6834;--s3:#1baf7a;--s4:#eda100;--s5:#e87ba4;--good:#006300}
@media (prefers-color-scheme:dark){:root{--bg:#0d0d0d;--card:#1a1a19;--ink:#f0efec;--ink2:#c3c2b7;--grid:#2c2c2a;
--axis:#383835;--ring:rgba(255,255,255,.10);--s1:#3987e5;--s2:#d95926;--s3:#199e70;--s4:#c98500;--s5:#d55181;--good:#0ca30c}}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.7 -apple-system,"PingFang SC","Helvetica Neue",sans-serif}
main{max-width:980px;margin:0 auto;padding:28px 24px 80px}
h1{font-size:24px;margin:0 0 4px}h2{font-size:18px;margin:36px 0 8px}p.m{color:var(--ink2);margin:0 0 16px}
.tiles{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin:18px 0}
.tile{background:var(--card);border:1px solid var(--ring);border-radius:8px;padding:14px 16px}
.tile b{display:block;font-size:30px;font-weight:600;line-height:1.2}.tile span{color:var(--ink2);font-size:13px}
.card{background:var(--card);border:1px solid var(--ring);border-radius:8px;padding:16px 18px;margin:12px 0}
table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}
th,td{padding:6px 8px;border-bottom:1px solid var(--grid);text-align:right}th:first-child,td:first-child{text-align:left}
table.sw th:nth-child(2),table.sw td:nth-child(2){text-align:left}
th{color:var(--ink2);font-weight:500}td.hi{font-weight:600}
.legend{display:flex;gap:16px;flex-wrap:wrap;font-size:13px;color:var(--ink2);margin:4px 0 6px}
.legend i{display:inline-block;width:14px;height:3px;border-radius:2px;margin-right:6px;vertical-align:middle}
svg text{fill:var(--mute);font-size:12px}#tip{position:fixed;pointer-events:none;background:var(--card);color:var(--ink);
border:1px solid var(--ring);border-radius:6px;padding:6px 9px;font-size:13px;box-shadow:0 2px 8px rgba(0,0,0,.12);display:none}
ul{margin:6px 0;padding-left:20px}li{margin:3px 0}.note{color:var(--ink2);font-size:13px}
</style><main>
<h1>LIBERO-PRO（Goal 套件）：结果一页看懂</h1>
<p class="m">2026-12-05 · 每个任务用 50 个官方初始状态 · 成功由 LIBERO 自带判分器判定 · 按官方上限 300 个控制步计（1 步 = 0.05 秒）。
<b>这一版仍不合规</b>：目标已从语言指令翻译（与 BDDL 目标 20/20 一致），S2 已能只靠相机观测，开抽屉、拧旋钮也不再靠物理辅助（第 6 节），但技能仍读仿真器里的真值位姿。第 1–4 节的数字是 S2 读仿真器谓词、技能带物理辅助时的上限。</p>

<div class="tiles">
<div class="tile"><b>__T1__</b><span>任务扰动成功率（我们）<br>榜上最好的 VLA：0.09</span></div>
<div class="tile"><b>__T2__</b><span>位置扰动成功率（我们）<br>榜上最好的 VLA：0.38</span></div>
<div class="tile"><b>0 次</b><span>门控学习错误否决真事实<br>（4 种噪声 × 130 组；计数吸收 28 次，一次即判 23 次）</span></div>
</div>

<h2>1. 打榜：和 VLA 比</h2>
<div class="card"><table><tr><th></th><th>手写先验</th><th>宽松先验 · 技能提速前</th><th>宽松先验 · 技能提速后</th><th>榜上最好的 VLA</th></tr>__BOARD__</table>
<p class="note">手写先验缺“酒瓶能放进碗里”“盘子能抓”这类事实，任务扰动中 70% 的回合找不到计划。技能提速：手碰到物体后不再原地硬推，缩短等待，转腕和移动同时进行。</p></div>

<h2>2. 门控学习：从手写先验出发，自己学会缺的事实</h2>
<p class="m">缺的事实都当作“假设”，执行验证后接受或否决。执行器以一定概率“没执行”（模拟噪声），系统事先不知道这个概率。</p>
<div class="card"><div class="legend">__LEGEND__</div>
<svg id="chart" viewBox="0 0 900 300" width="100%" role="img" aria-label="可行任务成功率随噪声变化"></svg>
<p class="note">门控（蓝实线）与全信（橙虚线）几乎完全重合。“一次即判”按 OLAM 的确定性接受逻辑实现，“计数吸收”按 Pasula / LOFT 的频率阈值实现（试满 3 次，成功率 ≥ 0.5 则接受），都不是原代码。纵轴：可行任务（Goal-Task 10 个）在 300 步内的成功率；横轴：执行器“没执行”的概率。有噪声的条件各取 3 个随机种子的平均。</p></div>

<div class="card"><table class="sw"><tr><th>没执行的概率</th><th>规则</th><th>可行任务成功率</th><th>不可行任务每回合浪费（第 10 回合后）</th><th>真事实被错误否决</th><th>假事实被否决</th></tr>__SWEEP__</table>
<p class="note">不可行任务：碗放上酒架、盘子放进碗里（实测 0/5）。四种规则都从未接受过假事实：没执行的动作产生不了预测的效果，所以“成功就接受”是安全的。</p></div>

<h2>3. 门控的优势来自哪里（拆解）</h2>
<div class="card"><table class="sw"><tr><th>没执行的概率</th><th>变体</th><th>可行任务成功率</th><th>真事实被错误否决</th><th>假事实被否决</th></tr>__ABL__</table>
<p class="note">“去掉同一状态条件”与完整门控结果完全相同：在这些任务里，这个条件没有起作用。“门槛固定为 3 次”在噪声 30% 时开始错否：门槛必须随估计的失败率变大。</p></div>

<h2>4. 从演示学顺序：哪些先后是必需的</h2>
<p class="m">用技能在物理仿真里完成复合任务，独立的两件事两种顺序都演示，再看各方法从一条演示里认出的“必须先 A 后 B”有多少是错的。参照答案来自手写知识库。</p>
<div class="card"><table><tr><th>方法</th><th>每条演示多出的错误顺序</th><th>漏掉的必需顺序</th><th>完全正确的演示比例</th></tr>__POP__</table>
<p class="note">__POPNOTE__</p></div>

<h2>5. 怎么读</h2>
<ul>
<li><b>全信</b>：不会错否，但每回合都去试做不到的事，永远学不会“做不到”。</li>
<li><b>一次即判</b>：噪声一大就把真事实也否决掉，之后这个任务全部失败。</li>
<li><b>计数吸收</b>：比一次即判好，但把“偶尔成功”的事实（盘子放上酒架，3/5）和噪声混在一起，按成功率一刀切地否决了。</li>
<li><b>门控</b>：成功一次就接受（没执行的动作产生不了预期效果，所以成功是确定的证据）；否决的门槛由在线估计的失败率算出。所以既不错否，也不白费。</li>
<li><b>新意因此要收窄</b>：起作用的是“证据不对称 + 按噪声定门槛”，不是“同一状态”。</li>
</ul>

__PERC__
<h2>7. 还没做到的</h2>
<ul>
<li>合规：目标已从语言指令翻译（规则解析器，开发集 30/30，留出的改写指令 10/10，其中一条规则是看到留出集的失败后补的）；S2 的观测已换成相机感知；开抽屉、拧旋钮已去掉物理辅助（第 6 节）。还差：技能改读感知位姿；object（换外观）、lan（换说法）两类扰动还没评。</li>
<li>技能：“关灶台”卡在判分器边界：灶台开局就是关的（旋钮角度 0），S2 认为目标已达成，判分器却要求角度严格小于 0；位置扰动后酒架、灶台在工作空间边缘，够不到。</li>
<li>方法：噪声只模拟了“没执行”一种；“隐藏变量”（盘子斜靠在碗上抓不起来）和噪声分不开；大模型裁决（EMPIRIC 式）还没比，需要 PPU。</li>
</ul>
</main><div id="tip"></div>
<script>
const S=__SERIES__, P=[1.0,0.9,0.8,0.7], svg=document.getElementById('chart'), tip=document.getElementById('tip');
const W=900,H=300,L=56,R=150,T=16,B=40, x=i=>L+i*(W-L-R)/(P.length-1), y=v=>T+(1-v)*(H-T-B);
let h='';[0,.25,.5,.75,1].forEach(v=>{h+=`<line x1="${L}" x2="${W-R}" y1="${y(v)}" y2="${y(v)}" stroke="var(--grid)"/>`+
 `<text x="${L-8}" y="${y(v)+4}" text-anchor="end">${v.toFixed(2)}</text>`});
P.forEach((p,i)=>h+=`<text x="${x(i)}" y="${H-14}" text-anchor="middle">${Math.round((1-p)*100)}%</text>`);
S.forEach(s=>{h+=`<polyline fill="none" stroke="${s.c}" stroke-width="2" ${s.dash?'stroke-dasharray="6 5"':''} points="${s.v.map((v,i)=>x(i)+','+y(v)).join(' ')}"/>`;
 s.v.forEach((v,i)=>h+=`<circle cx="${x(i)}" cy="${y(v)}" r="4.5" fill="${s.c}" stroke="var(--card)" stroke-width="2"/>`+
 `<circle class="hit" cx="${x(i)}" cy="${y(v)}" r="14" fill="transparent" data-t="${s.n} · 没执行 ${Math.round((1-P[i])*100)}%：${v.toFixed(2)}"/>`);
 const last=s.v[s.v.length-1];h+=`<text x="${W-R+10}" y="${y(last)+4+(s.dy||0)}" style="fill:var(--ink2)">${s.n}</text>`});
svg.innerHTML=h;
svg.querySelectorAll('.hit').forEach(c=>{c.onmousemove=e=>{tip.style.display='block';tip.textContent=c.dataset.t;
 tip.style.left=e.clientX+12+'px';tip.style.top=e.clientY+12+'px'};c.onmouseleave=()=>tip.style.display='none'});
</script></html>"""


def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def perception_section() -> str:
    """Section 6: stage-2 perception accuracy (test split, with inertia) and the paired closed loop."""
    if not (os.path.exists(SEG) and os.path.exists(PROSEG)):
        return ""
    tab = {}
    for key, path in (("geo", GEO), ("seg", SEG), ("pro", PROSEG)):
        if os.path.exists(path):
            sp = json.load(open(path)).get("split")
            if sp:
                tab[key] = {r["pred"]: r for r in sp["test_inertia"]}
    preds = [("open", "抽屉开"), ("closed", "抽屉关"), ("device_on", "灶台开"), ("in", "在…里"), ("on", "在…上"),
             ("in_hand", "在手里")]
    def cell(k, p):
        if k not in tab or p not in tab[k] or tab[k][p]["unknown_rate"] >= 0.999:   # never decided: not measured
            return "—"
        r = tab[k][p]
        return f"{_pct(r['wrong_rate'])} / {_pct(r['unknown_rate'])} / {_pct(r['recall_true'])}"
    rows = "".join(f"<tr><td>{lab} <span class='note'>{p}</span></td><td>{cell('geo', p)}</td>"
                   f"<td class='hi'>{cell('seg', p)}</td><td>{cell('pro', p)}</td></tr>" for p, lab in preds)
    rows_l = []
    base = None
    for path, obs, assist in LADDER:
        if not os.path.exists(path):
            continue
        d = json.load(open(path))
        R = {(r["kind"], r["task"], r["i"]): r for r in d["rows"]}
        if base is None:
            base = R
        cells = []
        for kind in ("task", "swap"):
            ks = [k for k in R if k[0] == kind]
            cells.append(sum(bool(R[k].get("within_limit")) for k in ks) / max(len(ks), 1))
        lost = sum(bool(base[k].get("within_limit")) and not R[k].get("within_limit") for k in R if k in base)
        won = sum(bool(R[k].get("within_limit")) and not base[k].get("within_limit") for k in R if k in base)
        rp = sum(r.get("replans", 0) for r in R.values()) / max(len(R), 1)
        rows_l.append(f"<tr><td>{obs}</td><td>{assist}</td><td>{cells[0]:.2f}</td><td>{cells[1]:.2f}</td>"
                      f"<td>{lost} / {won}</td><td>{rp:.2f}</td></tr>")
    loop = ""
    if rows_l:
        loop = ("<div class='card'><table><tr><th>S2 的观测</th><th>物理辅助</th><th>任务扰动</th><th>位置扰动</th>"
                "<th>相对第一行：丢 / 得（回合）</th><th>每回合重规划</th></tr>" + "".join(rows_l) +
                "</table><p class='note'>同一份代码、同样的 1000 个回合（20 个任务 × 50 个官方初始状态，宽松先验），成功按 300 步内计。"
                "四行都还读真值位姿来执行技能，所以都不是合规成绩。“物理辅助”指开抽屉、拧旋钮时直接给关节施力；"
                "去掉后改成 π0.5 那样张开夹爪钩住把手往外拉，拧旋钮只靠摩擦。</p></div>")
    return ("<h2>6. 合规进度：S2 只看相机，去掉物理辅助</h2>"
            "<p class='m'>S2 不再读仿真器谓词：主视角和腕部相机渲染 RGB-D（256 × 256），SAM3 按文字提示分割物体，"
            "掩码内的深度反投影成点云，再用几何规则判定谓词；判不准的记为“未知”，闭环里用动作模型的预测补上，感知与预测明确矛盾时才重规划（DESIGN §10.11）。"
            "用到的地图知识：相机标定、桌面位置、抽屉高度区间、柜子沿 y 轴摆放、“灶台前方”区域。</p>"
            "<div class='card'><table><tr><th>谓词（判错 / 未知 / 真原子召回）</th><th>完美分割（射线投射）</th>"
            "<th>SAM3 · 原始 Goal 场景</th><th>SAM3 · LIBERO-PRO 场景</th></tr>" + rows +
            "</table><p class='note'>阈值只在偶数回合上校准，表中是奇数回合（测试集）、加惯性后的结果。原始 Goal 场景 330 个状态；"
            "LIBERO-PRO 是 task 与 swap 两类的 98 个状态。“在手里”召回低，是因为被夹住的东西常被夹爪和手臂挡住。完美分割一列的“灶台开”当时在 Mac 上算，不能渲染，没有数。</p></div>"
            + loop)


def write(out: str = OUT) -> str:
    d = data()
    f = lambda v: f"{v:.2f}"
    board = "".join(f"<tr><td>{b['label']}</td><td>{f(b['strict'])}</td><td>{f(b['v0'])}</td>"
                    f"<td class='hi'>{f(b['v1'])}</td><td>{b['vla']}</td></tr>" for b in d["board"])
    names = dict(RULES)
    colors = {"strict": "var(--s4)", "generic": "var(--s2)", "naive": "var(--s3)", "count": "var(--s5)",
              "gated": "var(--s1)"}
    rows = []
    order = [r for r, _ in RULES]
    for r in sorted((r for r in d["sweep"] if r["rule"] in order), key=lambda r: (-r["p"], order.index(r["rule"]))):
        if r["rule"] == "strict" and r["p"] < 1.0:
            continue
        inf = "无解" if r["rule"] == "strict" else f"{r['infeasible_late_steps']:.1f}"
        n_false = 2 * r["seeds"]
        rows.append(f"<tr><td>{round((1 - r['p']) * 100)}%</td><td>{names[r['rule']]}</td>"
                    f"<td{' class=hi' if r['rule'] == 'gated' else ''}>{f(r['task_within'])}</td><td>{inf}</td>"
                    f"<td>{r['wrong_refutations']}</td><td>{r['false_refuted']} / {n_false}</td></tr>")
    abl_names = dict(ABLATIONS)
    abl = "".join(f"<tr><td>{round((1 - r['p']) * 100)}%</td><td>{abl_names[r['rule']]}</td><td>{f(r['task_within'])}</td>"
                  f"<td>{r['wrong_refutations']}</td><td>{r['false_refuted']} / {2 * r['seeds']}</td></tr>"
                  for r in sorted((r for r in d["sweep"] if r["rule"] in abl_names),
                                  key=lambda r: (-r["p"], list(abl_names).index(r["rule"]))))
    pop_rows, pop_note = "", "（未运行）"
    if os.path.exists(POPF):
        pd = json.load(open(POPF))
        names = {"total": "照抄演示顺序（模仿）", "across": "多条演示对比（顺序一致才算必需）",
                 "causal-1": "因果去序 · 规则从 1 条演示归纳", "causal-4": "因果去序 · 规则从 4 条演示归纳"}
        for k, lab in names.items():
            s = pd["summary"][k]
            pop_rows += (f"<tr><td>{lab}</td><td{' class=hi' if k.startswith('causal') else ''}>{s['spurious']:.1f}</td>"
                         f"<td>{s['missing']:.1f}</td><td>{s['exact']:.2f}</td></tr>")
        n_clean = sum(x["clean"] for x in pd["demos"])
        goals = {x["goal"] for x in pd["demos"] if x["clean"]}
        chain = sum("shut" in g for g in goals)
        pop_note = (f"{n_clean} 条干净演示（共 {len(pd['demos'])} 条；有的演示中途某一步没按预测完成，不计入），"
                    f"覆盖 {len(goals)} 个复合任务：{len(goals) - chain} 个由两件独立的事组成（两种顺序都可以），"
                    f"{chain} 个是“开抽屉 → 放进去 → 关上”的链条（顺序必需）。"
                    "单臂：同一件事内部的步骤（先抓后放）总是有序；在不同件事之间判断能否交换。"
                    "局限：归纳出的规则只保留与动作参数有关的条件，所以第三方物体的巧合条件进不来——"
                    "这也意味着真正依赖第三方物体的前提（如微波炉互锁）要靠门控修复去补，而不是靠演示；任务和演示都还很少。")
    series = []
    for rule, label in RULES:
        v = [next(r["task_within"] for r in d["sweep"] if r["rule"] == rule and r["p"] == p) for p in (1.0, 0.9, 0.8, 0.7)]
        series.append({"n": label, "c": colors[rule], "v": v, "dy": {"generic": -8, "gated": 8}.get(rule, 0),
                       "dash": rule == "generic"})
    legend = "".join(f"<span><i style='background:{colors[r]}'></i>{l}</span>" for r, l in RULES).replace(
        "background:var(--s2)'></i>", "background:repeating-linear-gradient(90deg,var(--s2) 0 5px,transparent 5px 8px)'></i>")
    html = (PAGE.replace("__T1__", f(d["board"][0]["v1"])).replace("__T2__", f(d["board"][1]["v1"]))
            .replace("__BOARD__", board).replace("__SWEEP__", "".join(rows)).replace("__ABL__", abl).replace("__POP__", pop_rows).replace("__POPNOTE__", pop_note).replace("__LEGEND__", legend)
            .replace("__SERIES__", json.dumps(series, ensure_ascii=False)).replace("__PERC__", perception_section()))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    open(out, "w").write(html)
    return out


if __name__ == "__main__":
    print("wrote", write())
