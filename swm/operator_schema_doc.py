"""Render the operator schema: `python3 -m swm.operator_schema_doc` → docs/算子模式-v0.1.html + docs/operator-schema-v0.1.json"""
from __future__ import annotations

import html
import json
from pathlib import Path

from .operator_schema import (ANNOTATION_ASKS, ANNOTATION_EXAMPLE, PROCESS_SKILLS, ROLE_DOC, SCHEMA_VERSION,
                              SKILL_LIB_VERSION, SKILLS, STATES, check, to_json)
from .predicates import seed_registry

ROOT = Path(__file__).resolve().parent.parent
REV = {"reversible": ("可逆", "ok"), "conditional": ("视情况", "part"), "irreversible": ("不可逆", "bad")}
GROUP_ZH = {"grasp_place": "抓放与挂取", "handover": "直接交接", "access": "开合", "insertion": "插拔",
            "rotation": "旋转与旋拧", "translation": "推拉平移", "press": "按压与触碰",
            "material_transfer": "物料转移", "flexible_shape": "柔性整形", "separation": "分离加工"}


def lit(l) -> str:
    neg = l[0] == "not"
    a = l[1:] if neg else l
    s = a[0] if len(a) == 1 else f"{a[0]}({', '.join(a[1:])})"
    return ("¬" if neg else "") + s


def lits(ls, sign="") -> str:
    return " ".join(f"<code>{html.escape(sign + lit(l))}</code>" for l in ls) or '<span class="muted">—</span>'


def render() -> str:
    reg = seed_registry()
    used = sorted({(q[0]) for s in SKILLS for q in s["queries"]} |
                  {(l[1] if l[0] == "not" else l[0]) for s in SKILLS for v in s["variants"] for k in ("pre", "add", "del") for l in v[k]})
    spec = {p["name"]: p for p in reg.to_json()}
    issues = check(reg)

    rows = []
    for s in SKILLS:
        vs = "".join(
            f"""<tr><td class="w">{html.escape(v['when'])}</td><td>{lits(v['pre'])}</td>
            <td>{lits(v['add'], '+')} {lits(v['del'], '−') if v['del'] else ''}</td>
            <td class="muted">{html.escape(v['note'])}</td></tr>""" for v in s["variants"])
        inv = s["inverse"]
        inv_s = (f"<code>{inv['skill']}</code>" + (f"（{inv['variant']}）" if inv.get("variant") else "")
                 + (f" · 角色对应 {html.escape(', '.join(f'{a}→{b}' for a, b in inv['roles'].items()))}" if inv.get("roles") else "")) if inv else "无"
        rz, rc = REV[s["reversible"]]
        rows.append(f"""
        <div class="card" id="{s['id']}">
          <div class="ch"><b>{s['id']}</b> <span class="zh">{s['zh']}</span>
            <span class="chip">{GROUP_ZH.get(s['group'], s['group'])}</span>
            {'<span class="chip auto">auto-v2</span>' if s['auto'] else ''}
            <span class="chip {rc}">{rz}</span>
            <span class="sig">{s['id']}({', '.join(s['roles'])})</span></div>
          <table class="v"><tr><th style="width:21%">变体（按物体类型）</th><th style="width:24%">前提假设</th><th style="width:26%">效果假设</th><th>说明</th></tr>{vs}</table>
          <div class="kv"><span>段首 / 段尾查询</span><span>{lits(s['queries'])}</span>
          <span>段尾成功判据</span><span>{html.escape(s['success'])}</span>
          <span>互逆</span><span>{inv_s}</span></div>
        </div>""")

    pred_rows = "".join(
        f"<tr><td><code>{p}</code></td><td class='num'>{spec[p]['arity']}</td><td>{spec[p]['kind']}</td>"
        f"<td>{html.escape(spec[p]['definition'])}</td><td class='muted'>{html.escape(', '.join(spec[p]['grounders']))}</td></tr>"
        for p in used if p in spec)
    role_rows = "".join(f"<tr><td><code>{r}</code></td><td>{a}</td><td>{b}</td><td>{c}</td></tr>" for r, (a, b, c) in ROLE_DOC.items())
    state_rows = "".join(f"<tr><td><code>{html.escape(x['skill'])}</code> {x['zh']}</td><td><code>{html.escape(x['maps_to'])}</code></td><td>{html.escape(x['note'])}</td></tr>" for x in STATES)
    ask_rows = "".join(f"<tr><td><b>{a}</b></td><td>{html.escape(b)}</td><td class='muted'>{html.escape(c)}</td></tr>" for a, b, c in ANNOTATION_ASKS)
    toc = " ".join(f'<a href="#{s["id"]}">{s["id"]}</a>' for s in SKILLS)
    check_html = ('<span class="chip ok">✓ 全部通过</span> 谓词均已注册且元数正确；互逆技能对的效果互为镜像'
                  if not issues else "<br>".join(f"✕ {html.escape(i)}" for i in issues))

    return f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>算子模式 {SCHEMA_VERSION}</title><style>
:root{{--page:#f9f9f7;--surface:#fcfcfb;--ink:#0b0b0b;--ink2:#52514e;--muted:#898781;--grid:#e1e0d9;--axis:#c3c2b7;--border:rgba(11,11,11,.10);--blue:#2a78d6;--good:#0ca30c;--warn:#fab219;--crit:#d03b3b;--goodtext:#006300}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--page);color:var(--ink);font:14.5px/1.65 system-ui,-apple-system,"PingFang SC","Segoe UI",sans-serif}}
.wrap{{max-width:1120px;margin:0 auto;padding:32px 28px 70px}}
header,section{{background:var(--surface);border:1px solid var(--border);border-radius:12px;padding:20px 24px;margin-bottom:16px}}
h1{{font-size:24px;margin:0 0 4px}}h2{{font-size:18px;margin:0 0 10px;padding-left:10px;border-left:4px solid var(--blue)}}
.sub{{color:var(--ink2);margin:0}}.meta{{color:var(--muted);font-size:13px;margin-top:6px}}
table{{border-collapse:collapse;width:100%;font-size:13.5px;margin:6px 0}}th,td{{border-bottom:1px solid var(--grid);padding:5px 8px;text-align:left;vertical-align:top}}
th{{color:var(--ink2);background:#f4f3ef;font-weight:600}}td.num{{text-align:right}}td.w{{font-weight:600}}
code{{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:12.5px;background:#f1efe9;padding:0 4px;border-radius:3px;white-space:nowrap}}
.muted{{color:var(--muted)}}.chip{{display:inline-block;font-size:12px;padding:0 8px;border-radius:999px;border:1px solid var(--border);margin-left:4px;color:var(--ink2)}}
.chip.auto{{border-color:var(--blue);color:var(--blue)}}.chip.ok{{border-color:var(--good);color:var(--goodtext);background:rgba(12,163,12,.07)}}
.chip.part{{border-color:var(--warn);background:rgba(250,178,25,.1);color:var(--ink)}}.chip.bad{{border-color:var(--crit);color:var(--crit);background:rgba(208,59,59,.06)}}
.card{{border:1px solid var(--grid);border-radius:10px;padding:12px 14px;margin:12px 0;background:#fff}}
.ch{{display:flex;flex-wrap:wrap;align-items:baseline;gap:4px;margin-bottom:6px}}.ch b{{font-size:16px;font-family:ui-monospace,Menlo,monospace}}.zh{{font-weight:600;margin-right:4px}}
.sig{{margin-left:auto;font-family:ui-monospace,Menlo,monospace;font-size:12.5px;color:var(--ink2)}}
.kv{{display:grid;grid-template-columns:120px 1fr;gap:3px 10px;font-size:13.5px;margin-top:6px}}.kv>span:nth-child(odd){{color:var(--ink2)}}
.flow{{font-family:ui-monospace,Menlo,monospace;font-size:13px;white-space:pre;background:#f4f3ef;border-radius:8px;padding:12px 14px;overflow:auto;line-height:1.55}}
pre{{background:#f4f3ef;border-radius:8px;padding:10px 14px;font-size:12.5px;overflow:auto}}
.toc a{{font-family:ui-monospace,Menlo,monospace;font-size:13px;color:var(--blue);text-decoration:none;margin-right:10px}}
ul{{margin:4px 0;padding-left:20px}}li{{margin:2px 0}}
@media print{{body{{background:#fff}}.card,section{{break-inside:avoid}}}}
</style></head><body><div class="wrap">
<header><h1>算子模式 v0.1（草案）</h1>
<p class="sub">技能库规范 v0.12 之上的“效果层”：每个技能在世界状态上意味着什么、需要哪些参数、该查询哪些状态</p>
<p class="meta">{SCHEMA_VERSION} · 对应 {SKILL_LIB_VERSION} · 2026-12-02 · 覆盖 auto-v2 中桌面操作常用的 {len(SKILLS)} 个技能 · 单一数据源 <code>swm/operator_schema.py</code>，本页与 <code>docs/operator-schema-v0.1.json</code> 由它生成</p></header>

<section><h2>1 定位与原则</h2>
<div class="flow">技能库规范（标注团队）          算子模式（本文档）                     学到的规则（数据）
“手做了什么动作、怎么切”   →   参数角色 · 要查询的谓词 · 效果假设   →   前提 / 效果由数据确认或反驳
 动词 · 边界 · 手轨                · 可逆性 · 段尾成功判据                 （交集 · 差分 · 干预 · 容错）</div>
<ul>
<li><b>不改标注规范</b>：技能库遵循“一份文档只管一件事”，本文档单独维护在旁边，只引用技能 ID。</li>
<li><b>效果是假设，不是真值</b>：表中“前提 / 效果假设”只决定<b>要查询什么、要检验什么</b>；真正的规则由数据学出，与假设不符时以数据为准并回写本文档。</li>
<li><b>固定查询集，防止循环论证</b>：段首、段尾对相关物体查询同一组谓词，而不是只查询“预期会变的那个”，否则效果只会被确认、永远不会被反驳。</li>
<li><b>版本绑定</b>：每条转移记录绑定（数据快照 · 算子模式版本 · 技能库版本）。技能库按 R17 合并技能时，本文档同步升版。</li>
</ul>
<p class="muted">自检：{check_html}</p></section>

<section><h2>2 参数角色</h2><table><tr><th>角色</th><th>含义</th><th>类型</th><th>当前来源（→ 需结构化）</th></tr>{role_rows}</table></section>

<section><h2>3 用到的谓词</h2><table><tr><th>谓词</th><th class="num">元数</th><th>类别</th><th>定义</th><th>来源（grounder）</th></tr>{pred_rows}</table>
<p class="muted">primary = 会被动作改变、需学习；derived = 由几何重算（不学习为效果）；static = 类型先验 / 功能关系。双臂版 <code>in_hand(?h, ?x)</code> / <code>hand_free(?h)</code> 取代单手的 holding / handempty。</p></section>

<section><h2>4 技能 → 算子（{len(SKILLS)} 个）</h2>
<p class="toc">{toc}</p>
<p class="muted">可逆性：<span class="chip ok">可逆</span> 有反向技能；<span class="chip part">视情况</span> 取决于落点或设备；<span class="chip bad">不可逆</span> 作为安全探查与“不可逆动作”指标的先验。</p>
{''.join(rows)}</section>

<section><h2>5 不作为算子的技能</h2>
<table><tr><th>技能 / 覆盖状态</th><th>对应状态</th><th>说明</th></tr>{state_rows}</table>
<p><b>过程类技能暂不纳入离散规则</b>：{'、'.join(f'<code>{a}</code> {b}' for a, b in PROCESS_SKILLS)}。它们的效果是连续变化（更干净、更均匀、量的多少），需要“进度 / 完成度”谓词后再纳入。</p></section>

<section><h2>6 对标注团队的三项请求</h2>
<table><tr><th style="width:150px">请求</th><th>内容</th><th>为什么需要</th></tr>{ask_rows}</table>
<p>建议的技能段记录（在现有字段上增加 <code>roles</code> 与 <code>outcome</code>，其余不变）：</p>
<pre>{html.escape(json.dumps(ANNOTATION_EXAMPLE, ensure_ascii=False, indent=2))}</pre>
<p class="muted">这三项对标注成本影响较小：角色与实例 ID 多数可由 2D 产线的“被操作物体 / 目标容器”与跟踪结果预填，人工只需确认；结果字段一般是一次选择。</p></section>

<section><h2>7 使用与演进</h2>
<ol>
<li><b>状态查询</b>：按技能段的“段首 / 段尾查询”生成封闭式问题（是 / 否 / 不确定），由状态查询模块或 3D 几何回答。</li>
<li><b>归纳</b>：同一技能、同一参数类型变体的所有段：前状态交集 → 前提上界；前后差分 → 效果；失败段 → 干预裁决必要性。</li>
<li><b>对照假设</b>：学到的规则与本表假设比较，分为“确认 / 反驳 / 新发现”。反驳与新发现回写本文档并升版。</li>
<li><b>反馈技能库</b>：若两个技能学到的前提与效果几乎相同（如 Push 与 Align），从世界模型角度合并是安全的；若效果明显不同而标注员常混淆，应保留并改进标注说明——作为 R17（标注一致性）之外的第二个判据。</li>
</ol></section>
</div></body></html>"""


def main():
    out_html = ROOT / "docs" / "算子模式-v0.1.html"
    out_json = ROOT / "docs" / "operator-schema-v0.1.json"
    out_html.write_text(render(), encoding="utf-8")
    out_json.write_text(json.dumps(to_json(), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {out_html} and {out_json}")


if __name__ == "__main__":
    main()
