"""One HTML page for the VLM closed loop (DESIGN §10.12, user-approved 2026-12-07): the B5 configuration of the
geometry line with S2 observing through the fine-tuned VLM (swm.vlm_loop.VlmObserver) instead of the state model's
truth, paired episode by episode with B5 (same task, init, prior). Runs: B5 (oracle observation), v6sb s2 (task 3's
labels, PPU) and, when present, v6sm s1 (task 2's labels, L20); seeds chosen on val6 only.

Per run: LIBERO's first success, success within 300 control steps, success of the final state, S2's own outcome,
tasks whose compiled goal holds atoms the VLM cannot observe (centered, at(x, region other than stove_front),
device_off_strict) listed apart, episodes where B5's final state succeeds and the VLM run's does not (with the actions
after the first success), and step-level perception errors on the asked atoms split into the dangerous and the safe
side (swm.perception_risk.wrong_side against the episode's goal).

    python3 -m swm.vlm_loop3_report b5=<taskswap.json>,<objlan.json> v6sb=<...>,<...> [v6sm=<...>,<...>] out=<html>
"""
from __future__ import annotations

import collections
import json
import os
import sys

from . import vlm_report as R

KINDS = ("task", "swap", "object", "lan")
ASKED = ("in_hand", "on", "in", "open", "device_on", "at")       # judged from a question (closed / device_off derived)


def load(paths: str) -> dict:
    rows = []
    for p in paths.split(","):
        if p and os.path.exists(p):
            rows += json.load(open(p))["rows"]
    return {(r["kind"], r["task"], r["i"], r["prior"]): r for r in rows}


def unobservable(goal) -> bool:
    return any(g[0] in ("centered", "device_off_strict") or (g[0] == "at" and g[2] != "stove_front") for g in goal)


def old_goal(goal) -> list:
    """The compiled goal in the old vocabulary perception_risk expects."""
    out = []
    for g in map(tuple, goal):
        if g[0] == "at" and g[2] == "stove_front":
            out.append(("on", g[1], "stove_front"))
        elif g[0] == "device_off_strict":
            out.append(("not", "device_on", g[1]))
        elif g[0] in ("on", "in", "open", "device_on", "closed"):
            out.append(g)
    return out


def step_errors(run: dict) -> collections.Counter:
    from .perception_risk import FN, FP, WRONG, wrong_side
    c = collections.Counter()
    for r in run.values():
        g = old_goal(r["goal"])
        for e in [r.get("start_obs")] + [x.get("obs") for x in r.get("log", [])]:
            if not e or "gt" not in e:
                continue
            c["steps"] += 1
            T1, U1 = set(map(tuple, e["obs"]["T"])), set(map(tuple, e["obs"].get("U", [])))
            T2, U2 = set(map(tuple, e["gt"]["T"])), set(map(tuple, e["gt"].get("U", [])))
            bad = False
            for a in T1 ^ T2:
                if a[0] not in ASKED or a in U1 or a in U2 or (a[0] == "at" and a[2] != "stove_front"):
                    continue
                err = FP if a in T1 else FN
                old = ("on", a[1], "stove_front") if a[0] == "at" else a
                side = "danger" if wrong_side(old, err, g)[0] == WRONG else "safe"
                c[side] += 1
                c[(side, f"{a[0]}({', '.join(a[1:])})", err)] += 1
                bad = True
            c["steps_wrong"] += bad
    return c


def pct(a, b):
    return f"{a}/{b}" + (f" <span class='muted'>({100 * a / b:.1f}%)</span>" if b else "")


def build(b5: str, v6sb: str, v6sm: str = "", out: str = "docs/libero/vlm-loop3.html", verdict: str = "（待填）",
          setup: str = "", status: str = "初步，待调度核对") -> str:
    runs = [("B5（真值观测）", load(b5)), ("VLM v6sb s2（任务 3，PPU）", load(v6sb))]
    if v6sm:
        runs.append(("VLM v6sm s1（任务 2，L20）", load(v6sm)))
    base = runs[0][1]
    keys = sorted(set.intersection(*[set(r) for _, r in runs]))
    # success table
    head = "".join(f"<th>{n}</th>" for n, _ in runs)
    body = []
    for metric, f in (("LIBERO 首次成功", lambda r: r["success"]), ("300 步内成功", lambda r: bool(r.get("within_limit"))),
                      ("最终状态成功", lambda r: bool(r.get("success_final")))):
        for k in KINDS + ("合计",):
            ks = [x for x in keys if k == "合计" or x[0] == k]
            if not ks:
                continue
            body.append(f"<tr><td class='l'>{metric}</td><td>{k}</td>" +
                        "".join(f"<td>{pct(sum(f(run[x]) for x in ks), len(ks))}</td>" for _, run in runs) + "</tr>")
    t_succ = f"<table><thead><tr><th class='l'>指标</th><th>套件</th>{head}</tr></thead><tbody>{''.join(body)}</tbody></table>"
    # paired discordance vs B5
    rows = []
    for name, run in runs[1:]:
        for metric, f in (("首次成功", lambda r: r["success"]), ("最终状态", lambda r: bool(r.get("success_final")))):
            bo = [x for x in keys if f(base[x]) and not f(run[x])]
            vo = [x for x in keys if f(run[x]) and not f(base[x])]
            rows.append(f"<tr><td class='l'>{name}</td><td>{metric}</td><td>{len(bo)}</td><td>{len(vo)}</td></tr>")
    t_pair = ("<table><thead><tr><th class='l'>运行</th><th>指标</th><th>只有 B5 成功</th><th>只有 VLM 成功</th></tr></thead>"
              f"<tbody>{''.join(rows)}</tbody></table>")
    # per task
    tasks = sorted({(x[0], x[1]) for x in keys})
    body = []
    for kind, task in tasks:
        ks = [x for x in keys if x[0] == kind and x[1] == task]
        un = unobservable(base[ks[0]]["goal"])
        cells = "".join(f"<td>{sum(run[x]['success'] for x in ks)} / {sum(bool(run[x].get('success_final')) for x in ks)}</td>"
                        for _, run in runs)
        body.append(f"<tr><td>{kind}</td><td class='l'>{task}</td><td>{'是' if un else ''}</td>{cells}</tr>")
    t_task = (f"<table class='small'><thead><tr><th>套件</th><th class='l'>任务（BDDL 文件名）</th><th>目标观测不到</th>{head}</tr>"
              f"</thead><tbody>{''.join(body)}</tbody></table><div class='muted small'>每格：首次成功 / 最终状态成功（各 50 个回合）。</div>")
    # outcomes
    body = []
    for name, run in runs:
        c = collections.Counter(run[x]["s2_outcome"] for x in keys)
        cu = collections.Counter(run[x]["s2_outcome"] for x in keys if unobservable(run[x]["goal"]))
        vlm = [run[x].get("vlm") or {} for x in keys]
        calls, failed = sum(v.get("calls", 0) for v in vlm), sum(v.get("failed", 0) for v in vlm)
        body.append(f"<tr><td class='l'>{name}</td><td class='l small'>{'，'.join(f'{k} {v}' for k, v in c.most_common())}</td>"
                    f"<td class='l small'>{'，'.join(f'{k} {v}' for k, v in cu.most_common())}</td>"
                    f"<td>{sum(run[x].get('steps', 0) for x in keys)}</td><td>{calls} / {failed}</td></tr>")
    t_out = ("<table><thead><tr><th class='l'>运行</th><th class='l'>S2 结局（全部）</th><th class='l'>其中目标观测不到的任务</th>"
             f"<th>动作总数</th><th>VLM 调用 / 失败</th></tr></thead><tbody>{''.join(body)}</tbody></table>")
    # final-state regressions
    body = []
    for name, run in runs[1:]:
        for x in keys:
            if base[x].get("success_final") and not run[x].get("success_final"):
                r = run[x]
                n0 = r.get("actions_at_success")
                acts = [e["a"] for e in r.get("log", [])]
                after = acts[n0:] if n0 is not None else acts
                body.append(f"<tr><td class='l small'>{name}</td><td>{x[0]}</td><td class='l small'>{x[1]}</td><td>{x[2]}</td>"
                            f"<td>{'是' if unobservable(r['goal']) else ''}</td><td>{r['s2_outcome']}</td>"
                            f"<td>{'—' if n0 is None else n0}</td><td class='l small'>{' → '.join(after[:10])}</td></tr>")
    t_reg = ("<table class='small'><thead><tr><th class='l'>运行</th><th>套件</th><th class='l'>任务</th><th>i</th><th>目标观测不到</th>"
             "<th>S2 结局</th><th>首次成功时的动作数</th><th class='l'>之后的动作</th></tr></thead>"
             f"<tbody>{''.join(body)}</tbody></table>")
    # step errors
    body = []
    for name, run in runs[1:]:
        c = step_errors({x: run[x] for x in keys})
        top_d = "；".join(f"{k[1]} {k[2]} {v}" for k, v in c.most_common() if isinstance(k, tuple) and k[0] == "danger")[:400]
        top_s = "；".join(f"{k[1]} {k[2]} {v}" for k, v in c.most_common(12) if isinstance(k, tuple) and k[0] == "safe")
        body.append(f"<tr><td class='l'>{name}</td><td>{c['steps']}</td><td>{c['steps_wrong']}</td><td><b>{c['danger']}</b></td>"
                    f"<td>{c['safe']}</td><td class='l small'>{top_d}</td><td class='l small'>{top_s}</td></tr>")
    t_err = ("<table><thead><tr><th class='l'>运行</th><th>观测次数</th><th>至少错一个原子</th><th>危险侧错误</th><th>安全侧错误</th>"
             f"<th class='l'>危险侧（原子 方向 次数）</th><th class='l'>安全侧最多的几类</th></tr></thead><tbody>{''.join(body)}</tbody></table>"
             "<div class='muted small'>只算问题能覆盖、且 VLM 与真值都判定了的原子（未定的不算）；closed、device_off 由 open、device_on 推出，不重复计。"
             "危险侧按 swm/perception_risk.py（状态建模线，初稿）对照本回合的目标判。</div>")
    page = f"""<!doctype html><html lang="zh"><head><meta charset="utf-8"><title>VLM 闭环</title><style>{R.CSS}</style></head><body>
<h1>VLM 感知进闭环：B5 配置只换观测（LIBERO-PRO Goal 四个套件，每个配置 2,000 个回合，与 B5 逐回合配对）</h1>
<div class="muted">DESIGN §10.12 · 2026-12-07 · {status}</div>
<div class="card">{verdict}</div>
<h2>成功率</h2><div class="card">{t_succ}</div>
<h2>和 B5 逐回合配对</h2><div class="card">{t_pair}</div>
<h2>S2 的结局与有效性</h2><div class="card">{t_out}</div>
<h2>逐任务</h2><div class="card">{t_task}</div>
<h2>最终状态：B5 成功、VLM 没有成功的回合</h2><div class="card">{t_reg}</div>
<h2>逐步的感知错误</h2><div class="card">{t_err}</div>
<h2>设置</h2><div class="card">{setup}</div>
</body></html>"""
    with open(out, "w") as f:
        f.write(page)
    print(f"{out}  {len(page) / 1024:.0f} KB")
    return out


if __name__ == "__main__":  # pragma: no cover
    kw = dict(a.split("=", 1) for a in sys.argv[1:])
    build(**kw)
