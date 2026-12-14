"""LIBERO long-task case for the visualizer: the episodes recorded in LIBERO physics (swm/libero_demo.py),
optionally with frames rendered on Linux (swm/libero_render.py). Built from files, so the visualizer does
not need LIBERO installed. Nothing here is hand-written: steps, states and outcomes are the recording.
"""
from __future__ import annotations

import base64
import json
import os
from typing import Optional

from ..predicates import PredicateRegistry
from ..prior_domain import DERIVED, PriorDomain
from ..state import SymbolicState
from ..verify import Transition
from .case_long import _rules, deorder, sub_ts

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
DEMO = os.path.join(ROOT, "docs", "libero", "demo-episodes.json")
RENDER = os.path.join(ROOT, "docs", "libero", "render")
CURVE = os.path.join(ROOT, "docs", "libero", "libero-curve-v0.json")
SHOWN = ("on", "in", "in_hand", "open", "closed", "device_on")
MZ = {"swm": "SWM 闭环", "step_retry": "单步重试", "open_loop": "开环"}
EXO = {"shut": "外部扰动：有人关上了抽屉", "to_table": "外部扰动：有人把它拿回桌上", "switch_off": "外部扰动：有人关掉了灶"}
ZH = {"bowl": "碗", "plate": "盘子", "cheese": "奶酪", "wine": "酒瓶", "table": "桌上", "top_drawer": "上层抽屉",
      "cabinet_top": "柜顶", "stove": "灶", "knob": "灶钮"}


def _say_action(a: str, args) -> str:
    z = lambda x: ZH.get(x, x)
    if a.startswith("pick"):
        return f"拿起{z(args[1])}"
    if a in ("place_on", "place_in"):
        return f"把{z(args[1])}放{'进' if a == 'place_in' else '到'}{z(args[2])}"
    return {"open": f"打开{z(args[-1])}", "close": f"关上{z(args[-1])}", "rotate_on": "打开灶",
            "rotate_off": "关掉灶"}.get(a, a)


def _say_fact(f) -> str:
    z = lambda x: ZH.get(x, x)
    return {"in": lambda: f"{z(f[1])}在{z(f[2])}里", "on": lambda: f"{z(f[1])}在{z(f[2])}",
            "closed": lambda: f"{z(f[1])}关好", "open": lambda: f"{z(f[1])}打开",
            "device_on": lambda: f"{z(f[1])}开着"}.get(f[0], lambda: str(f))()


def _say_disturb(a: str, args) -> str:
    return {"shut": "有人关上了抽屉", "switch_off": "有人关掉了灶"}.get(a, f"有人把{ZH.get(args[0], args[0])}拿回桌上")


def _narrate(e: dict, goal) -> str:
    """One sentence per episode, read off the recording (what went wrong, what the method did, the outcome)."""
    log, k, dev = e["log"], 0, []
    for ev in log[1:]:
        if ev["kind"] == "disturb":
            dev.append(f"第 {k} 步后{_say_disturb(ev['action'], ev['args'])}")
        else:
            k += 1
            if ev["kind"] == "noop":
                dev.append(f"第 {k} 步“{_say_action(ev['action'], ev['args'])}”没执行")
    what = "；".join(dev) if dev else "没有遇到偏差"
    last = {tuple(a) for a in log[-1]["atoms"]}
    miss = [_say_fact(g) for g in goal if tuple(g) not in last]
    if e["success"]:
        how = (f"每次偏差都在下一次观察时被发现，从实际状态重规划 {e['replans']} 次，{e['steps']} 步完成全部目标"
               if e["method"] == "swm" else f"{e['steps']} 步完成全部目标")
    else:
        why = {"open_loop": "开环不看状态，照原计划执行到底",
               "step_retry": "单步重试只检查当前这一步的效果并原地重试，看不到别处被改动或前面漏掉的条件"}.get(e["method"], "")
        how = f"{why}，结束时仍未达成：{'、'.join(miss) or '（LIBERO 判定失败）'}"
    return f"{MZ[e['method']]}：{what}。{how}。"


def _objects():
    # mirrors swm.libero_world.OBJECTS / statics() without importing LIBERO
    objs = {"right": "hand", "bowl": "item", "plate": "item", "cheese": "item", "wine": "item", "table": "fixture",
            "top_drawer": "fixture", "middle_drawer": "fixture", "bottom_drawer": "fixture", "cabinet_top": "fixture",
            "stove": "fixture", "knob": "fixture", "rack": "fixture"}
    st = {("graspable", x) for x in ("bowl", "cheese", "wine")}
    st |= {("surface", x) for x in ("table", "plate", "stove", "cabinet_top", "rack")}
    drawers = ("top_drawer", "middle_drawer", "bottom_drawer")
    st |= {("openable", d) for d in drawers} | {("containable", d) for d in drawers} | {("containable", "bowl")}
    st |= {("turnable", "knob"), ("controls", "knob", "stove")}
    fits = {"bowl": ("table", "plate", "stove", "cabinet_top") + drawers,
            "cheese": ("table", "plate", "bowl", "cabinet_top") + drawers, "wine": ("table", "cabinet_top", "rack")}
    st |= {("can_place", x, d) for x, ds in fits.items() for d in ds}
    st |= {("in_reach", "right", o) for o, t in objs.items() if t != "hand"}
    return objs, st


def _img(path: str) -> Optional[str]:
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        return "data:image/jpeg;base64," + base64.b64encode(f.read()).decode()


def case_libero(reg: PredicateRegistry) -> Optional[dict]:
    if not os.path.exists(DEMO):
        return None
    demo = json.load(open(DEMO))
    rindex = json.load(open(os.path.join(RENDER, "index.json"))) if os.path.exists(os.path.join(RENDER, "index.json")) else {}
    objs, st = _objects()
    kb = PriorDomain()
    goal = [tuple(g) for g in demo["task"]["goal"]]
    full = lambda atoms: kb.derive(SymbolicState(frozenset(st | {tuple(a) for a in atoms})), objs)
    demos, trs_all = [], []
    order = sorted(demo["episodes"], key=lambda e: ["swm", "step_retry", "open_loop"].index(e["method"]))
    for e in order:
        log = e["log"]
        drawn = set(objs) - {"middle_drawer", "bottom_drawer", "rack"}
        states = [[a for a in ev["atoms"] if a[0] in SHOWN and all(x in drawn for x in a[1:])] for ev in log]
        steps, trs = [], []
        deviate = False
        for i, ev in enumerate(log[1:], start=1):
            prev, now = full(log[i - 1]["atoms"]), full(ev["atoms"])
            tag, tag_full, exo, ok = "", "", "", True
            if ev["kind"] == "disturb":
                exo = EXO.get(ev["action"], "外部扰动")
                name, args = "person_" + ev["action"], ev["args"]
            else:
                name, args = ev["action"], ev["args"]
                pred = kb.step(prev, name, args, objs)
                ok = ev["kind"] == "skill" and pred is not None and now.relations == pred.relations
                if ev["kind"] == "noop":
                    tag, tag_full = "未执行", "注入的执行器失败：这一步没有被执行"
                if e["method"] == "swm" and deviate:
                    tag, tag_full = (tag or "重规划"), (tag_full or "S2 发现偏差后从实际状态重规划")
                if e["method"] == "step_retry" and i > 1 and log[i - 1]["kind"] != "disturb" and \
                        log[i - 1]["action"] == name and log[i - 1]["args"] == args:
                    tag, tag_full = (tag or "重试"), (tag_full or "技能自检失败，原地重试")
                if e["method"] == "open_loop" and not ok:
                    tag_full = tag_full or "开环：照原计划继续执行，不看状态"
                trs.append(Transition(prev, name, tuple(args), now, ok))
            deviate = (ev["kind"] != "skill") or (not ok)
            steps.append({"action": name, "args": list(args), "success": ok, "exo": bool(exo), "exo_label": exo,
                          "tag": tag, "tag_full": tag_full})
        rk = rindex.get(e["method"], {})
        images = [_img(os.path.join(RENDER, k)) for k in rk.get("keyframes", [])] or None
        demos.append({"id": e["method"], "label": f"{MZ[e['method']]}：{'成功' if e['success'] else '失败'}（{e['steps']} 步"
                                                  f"{'，重规划 ' + str(e['replans']) + ' 次' if e['replans'] else ''}）",
                      "kind": "demo" if e["success"] else "failure",
                      "note": f"LIBERO 自己的谓词判定：{'目标达成' if e['success'] else '目标未达成'}；仿真 {e['sim_steps']} 个控制步",
                      "steps": steps, "states": states, "images": images,
                      "images_note": None if images else "仿真画面需在 Linux 上按记录的 MuJoCo 状态回放渲染（macOS 26 已移除 OpenGL），渲染后会自动出现在这里。"})
        trs_all += trs
    init = full(order[0]["log"][0]["atoms"])
    plan = [(ev["action"], tuple(ev["args"])) for ev in next(e for e in demo["episodes"] if e["method"] == "open_loop")["log"]
            if ev["kind"] in ("skill", "noop")]
    pop = deorder(kb, objs, init, plan, goal)
    used = sorted({t.action for t in trs_all})
    ts = sub_ts(kb, {o: objs[o] for o in ("right", "bowl", "table", "top_drawer")}, init,
                [("in", "bowl", "top_drawer"), ("closed", "top_drawer")], trs_all,
                show=lambda s: [list(a) for a in sorted(s.relations) if a[0] not in ("in_reach", "can_place")])
    lessons = [
        "这是 LIBERO-goal 场景（MuJoCo 物理）里真实跑出来的同一个任务、同一个随机种子、同一串执行器失败与扰动下的三种执行方式；"
        "状态由 LIBERO 自己的谓词（In / On / Open / Close / TurnOn）从仿真状态算出，成功也由它判定。",
        f"任务（{len(goal)} 个目标条件，名义计划 {len(plan)} 步）：{'、'.join(_say_fact(g) for g in goal)}。"
        f"执行器每一步以 {100 * (1 - demo['task']['p']):.0f}% 概率不执行（注入的空操作，手里的东西照样拿着），"
        f"每一步之后以 {100 * demo['task']['q']:.0f}% 概率有人改动环境。三种方式用同一个随机种子，但步数一旦不同，"
        "后面抽到的失败和扰动也就不同。",
        *[_narrate(e, goal) for e in order],
        "执行器是几何脚本（S1 替身）：可移动物体走真实接触物理；抽屉与灶钮用常见的“黏性抓取”——手必须真的到达把手、合拢、"
        "且手里没东西，关节才跟随手动。物体摆放是自定的（避开抽屉行程与 21 cm 宽的手掌），只用上层抽屉。",
    ]
    if os.path.exists(CURVE):
        cv = json.load(open(CURVE))
        S, longest = cv["summary"], list(cv["config"]["bins"][-1])
        def rate(m, p, q, b=None):
            xs = [r for r in S if r["method"] == m and r["p"] == p and r["q"] == q and (b is None or r["bin"] == b)]
            n = sum(r["n"] for r in xs)
            return f"{100 * sum(r['success'] * r['n'] for r in xs) / n:.0f}%" if n else "—"
        three = lambda p, q, b=None: " / ".join(f"{MZ[m]} {rate(m, p, q, b)}" for m in ("open_loop", "step_retry", "swm"))
        lessons.append(f"同场景批量实验（{cv['config']['n_tasks']} 个随机组合任务，每种条件 × 每种方式）：成功率 无噪声 "
                       f"{three(1.0, 0.0)}；p=0.9、q=0.1 时 {three(0.9, 0.1)}；"
                       f"其中 {longest[0]}–{longest[1]} 步的任务 {three(0.9, 0.1, longest)}（DESIGN §10.6）。")
    return {
        "id": "libero", "title": "长任务（LIBERO 物理）", "hide_static": True,
        "summary": "把 §10.5 的长任务对比搬进 LIBERO-goal 的 MuJoCo 物理：世界不再是我们自己的规则，转移来自物理和执行器，成功由 LIBERO 判定。",
        "lessons": lessons,
        "objects": [{"id": o, "type": t} for o, t in objs.items() if o not in ("middle_drawer", "bottom_drawer", "rack")],
        "goal": [list(g) for g in goal],
        "registry": [p for p in reg.to_json() if p["name"] in {a[0] for d in demos for s in d["states"] for a in s} | set(DERIVED)],
        "demos": demos,
        "rule_snapshots": [{"label": "先验领域 v0.1（未学习 LIBERO 中发现的物理约束）", "kind": "prior",
                            "rules": _rules(kb, reg, used, trs_all)}],
        "ts": ts,
        "pop": {"demo": "open_loop", **pop.to_json(), "across": []},
    }
