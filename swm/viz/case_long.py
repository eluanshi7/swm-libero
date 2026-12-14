"""Long-horizon case for the visualizer: "tidy the kitchen before breakfast" on prior domain v0.1.

Everything shown is computed, nothing is hand-written: plans come from the weighted-A* planner, the
self-repair trace from the gated agent of swm/repair.py, the partial order from the executed trace.

  d1  plan with the KB (prior + the F1 interlock learned in DESIGN §8.2) → the planner exploits a gap
      (press "start" with the door open) → failure → gated repair learns the second interlock
  d2  the repaired KB plans the whole task once; executed without surprises
  d3  same plan, a person closes the drawer while a hand holds the bowl → S2 notices at that step and
      replans from the observed state (the free hand reopens the drawer)
  d4  the open-loop control: same disturbance, the original plan is executed blindly
"""
from __future__ import annotations

import copy
import random
from collections import deque
from typing import Dict, List, Sequence, Tuple

from ..pop import POP
from ..predicates import PredicateRegistry
from ..prior_domain import DERIVED, L, PriorDomain
from ..repair import Agent, World, astar_plan, bfs_plan, kb_diff, satisfied
from ..state import SymbolicState
from ..verify import Transition

HIDDEN = ("in_reach", "can_place")          # true everywhere in this scene; not drawn
ITEMS = ["bowl", "cup", "bottle", "cap", "mug"]
OBJECTS = {"left": "hand", "right": "hand", "bowl": "item", "cup": "item", "bottle": "item", "cap": "item",
           "mug": "item", "table": "fixture", "drawer": "fixture", "microwave": "fixture", "button": "fixture",
           "water": "material"}
GOAL = [("in", "bowl", "drawer"), ("closed", "drawer"), ("contains", "cup", "water"), ("screwed", "cap", "bottle"),
        ("on", "bottle", "table"), ("in", "mug", "microwave"), ("closed", "microwave"), ("device_on", "microwave")]
PHASE_ZH = {"plan": "", "retry": "重试：排除执行器噪声", "intervene": "干预 do", "test": "在干预下重试",
            "replicate": "复现：撤回 do", "replicate-test": "复现：重试（应失败）", "relax-test": "放宽测试"}


def scene() -> Tuple[Dict[str, str], SymbolicState]:
    st = {("graspable", x) for x in ITEMS}
    st |= {("surface", "table"), ("openable", "drawer"), ("openable", "microwave"), ("containable", "drawer"),
           ("containable", "microwave"), ("containable", "cup"), ("containable", "bottle"), ("mates", "cap", "bottle"),
           ("pressable", "button"), ("controls", "button", "microwave")}
    st |= {("can_place", x, "table") for x in ITEMS}
    st |= {("can_place", x, d) for x in ("bowl", "cup", "mug") for d in ("drawer", "microwave")}
    st |= {("in_reach", h, x) for h in ("left", "right") for x, t in OBJECTS.items() if t in ("item", "fixture")}
    dyn = {("on", x, "table") for x in ("bowl", "cup", "bottle", "mug")}
    dyn |= {("screwed", "cap", "bottle"), ("contains", "bottle", "water"), ("closed", "drawer"), ("closed", "microwave"),
            ("device_on", "microwave")}                     # someone left the microwave running
    return dict(OBJECTS), SymbolicState(frozenset(st | dyn))


def knowledge_bases() -> Tuple[PriorDomain, PriorDomain]:
    """KB0 = prior v0.1 + the interlock learned in §8.2 F1; truth = KB0 + the other half of the interlock."""
    kb = PriorDomain()
    kb.action("open").pre.append(L("not", "device_on", "?x", s="intervened", src="repair",
                                   note="§8.2 F1：运行中的设备打不开门（干预 + 复现确认）"))
    kb.invalidate()
    truth = copy.deepcopy(kb)
    truth.action("press_on").pre.append(L("not", "open", "?dev", src="world", note="门开着不能启动"))
    truth.invalidate()
    return kb, truth


OPENABLE = ("drawer", "microwave")


def _show(s: SymbolicState) -> List[list]:
    """Atoms to draw: no geometry facts, and accessible(x) only where it can be false (openable x)."""
    return [list(a) for a in sorted(s.relations)
            if a[0] not in HIDDEN and not (a[0] == "accessible" and a[1] not in OPENABLE)]


PHASE_SHORT = {"plan": "", "retry": "重试", "intervene": "干预", "test": "干预下重试", "replicate": "复现：撤回",
               "replicate-test": "复现：重试", "relax-test": "放宽测试"}


def _phase_label(ph: str) -> Tuple[str, str]:
    """(short tag for the timeline box, full label for the detail panel)"""
    kind, _, lit = ph.partition(":")
    base = PHASE_ZH.get(kind, kind)
    full = f"{base}({lit})" if lit and kind in ("intervene", "replicate") else (f"{base}：{lit}" if lit else base)
    return PHASE_SHORT.get(kind, kind), full


def _demo(demo_id: str, label: str, kind: str, init: SymbolicState, trs: Sequence[Transition],
          tags: Sequence[str] = (), exo: Sequence[str] = (), note: str = "") -> dict:
    tags = list(tags) + [""] * (len(trs) - len(tags))
    exo = list(exo) + [""] * (len(trs) - len(exo))
    tag = lambda tg: tg if isinstance(tg, tuple) else (tg, tg)
    return {"id": demo_id, "label": label, "kind": kind, "note": note,
            "steps": [{"action": t.action, "args": list(t.args), "success": t.success, "exo": bool(x),
                       "exo_label": x, "tag": tag(tg)[0], "tag_full": tag(tg)[1]} for t, tg, x in zip(trs, tags, exo)],
            "states": [_show(init)] + [_show(t.s_next) for t in trs]}


def _execute(world: PriorDomain, objs, s: SymbolicState, plan) -> List[Transition]:
    out = []
    for a, args in plan:
        r = world.action(a).rule()
        d = world.derive(s, objs)
        if r.violated_pre(d, args):
            out.append(Transition(d, a, tuple(args), d, False))
            continue
        s = world.derive(r.apply(d, args), objs)
        out.append(Transition(d, a, tuple(args), s, True))
    return out


# ------------------------------------------------------------------------------ partial order from a trace

def deorder(kb: PriorDomain, objs, init: SymbolicState, plan, goal) -> POP:
    """Causal links and threats read off the executed trace, so derived (hand_free, accessible) and
    negative preconditions are handled like any other literal (swm/pop.py only sees add/del lists)."""
    static = {"graspable", "surface", "openable", "containable", "hook", "flexible", "cutting_tool", "pressable",
              "turnable", "mates", "controls", "in_reach", "can_place"}
    states = [kb.derive(init, objs)]
    for a, args in plan:
        states.append(kb.step(states[-1], a, args, objs))
    n = len(plan)
    holds = lambda lit, s: (tuple(lit[1:]) not in s.relations) if lit[0] == "not" else (tuple(lit) in s.relations)
    pop = POP(list(plan))

    def made(lit, i):                       # step i turned lit true
        return not holds(lit, states[i]) and holds(lit, states[i + 1])

    def broke(lit, i):
        return holds(lit, states[i]) and not holds(lit, states[i + 1])

    consumers = []
    for j, (a, args) in enumerate(plan):
        act = kb.action(a)
        env = dict(zip([p for p, _ in act.params], args))
        for l in act.pre:
            g = tuple(env.get(t, t) for t in l.lit)
            if (g[1] if g[0] == "not" else g[0]) not in static:
                consumers.append((j, g))
    consumers += [(n, tuple(g)) for g in goal]
    for j, lit in consumers:
        i = next((k for k in range(j - 1, -1, -1) if made(lit, k)), -1)
        shown = ("¬" + lit[1],) + tuple(lit[2:]) if lit[0] == "not" else lit
        pop.causal.append((i, shown, j))
        pop.order.add((i, j))
        for k in range(n):
            if k in (i, j) or not broke(lit, k):
                continue
            o = (k, i) if k < i else ((j, k) if k > j else None)
            if o:
                pop.threats.append({"k": k, "p": shown, "link": (i, j), "order": o})
                pop.order.add(o)
    for j in range(n):
        pop.order.add((-1, j))
        pop.order.add((j, n))
    return pop


# ------------------------------------------------------------------------------ transition system (sub-task)

def _sub_ts(kb: PriorDomain, demos_trs: Sequence[Transition]) -> dict:
    """Full transition system of the microwave sub-task (the objects it needs), from the same start."""
    objs = {o: OBJECTS[o] for o in ("left", "right", "mug", "table", "microwave", "button")}
    _, full = scene()
    goal = [("in", "mug", "microwave"), ("closed", "microwave"), ("device_on", "microwave")]
    return sub_ts(kb, objs, full, goal, demos_trs)


def sub_ts(kb: PriorDomain, objs: Dict[str, str], full: SymbolicState, goal, demos_trs: Sequence[Transition],
           show=None) -> dict:
    """Transition system restricted to `objs` (atoms over other objects dropped), explored exhaustively."""
    show = show or _show
    keep = set(objs)
    init = kb.derive(SymbolicState(frozenset(a for a in full.relations if all(x in keep for x in a[1:]))), objs)
    index = {init.relations: 0}
    states, edges = [init], []
    q = deque([init])
    while q:
        s = q.popleft()
        for a, args in kb.applicable(s, objs):
            n = kb.step(s, a, args, objs)
            if n.relations not in index:
                index[n.relations] = len(states)
                states.append(n)
                q.append(n)
            edges.append((index[s.relations], a, tuple(args), index[n.relations]))
    goals = {i for i, s in enumerate(states) if satisfied(s, goal)}
    rev: Dict[int, List[int]] = {}
    for u, _, _, v in edges:
        rev.setdefault(v, []).append(u)
    rec, q2 = set(goals), deque(goals)
    while q2:
        v = q2.popleft()
        for u in rev.get(v, []):
            if u not in rec:
                rec.add(u)
                q2.append(u)
    depth, q3 = {0: 0}, deque([0])
    out: Dict[int, List[int]] = {}
    for ei, (u, _, _, v) in enumerate(edges):
        out.setdefault(u, []).append(ei)
    while q3:
        u = q3.popleft()
        for ei in out.get(u, []):
            v = edges[ei][3]
            if v not in depth:
                depth[v] = depth[u] + 1
                q3.append(v)
    plan, _ = bfs_plan(kb, objs, init, goal)
    path, cur = [], 0
    for a, args in plan or []:
        ei = next(e for e in out[cur] if edges[e][1] == a and edges[e][2] == tuple(args))
        path.append(ei)
        cur = edges[ei][3]
    seen = {(t.action, t.args) for t in demos_trs if t.success}
    return {
        "states": [{"id": i, "atoms": show(s), "depth": depth.get(i, 0), "initial": i == 0, "goal": i in goals,
                    "recoverable": i in rec, "violations": []} for i, s in enumerate(states)],
        "edges": [{"id": ei, "src": u, "dst": v, "action": a, "args": list(args),
                   "cat": "verified" if (a, args) in seen else "unverified", "exo": False, "plan": ei in set(path)}
                  for ei, (u, a, args, v) in enumerate(edges)],
        "plan": path, "counterexamples": [], "truncated": False, "goal": [list(g) for g in goal],
        "stats": {"states": len(states), "edges": len(edges), "verified": sum((a, args) in seen for _, a, args, _ in edges),
                  "unverified": sum((a, args) not in seen for _, a, args, _ in edges), "recoverable": len(rec),
                  "dead": len(states) - len(rec), "failed_attempts": 0},
    }


# ------------------------------------------------------------------------------ rules

def _rules(kb: PriorDomain, reg: PredicateRegistry, used: Sequence[str], trs: Sequence[Transition]) -> List[dict]:
    out = []
    for name in used:
        act = kb.action(name)
        runs = [t for t in trs if t.action == name]
        ok = sum(t.success for t in runs)
        pre = []
        for l in act.pre:
            head = l.lit[1] if l.lit[0] == "not" else l.lit[0]
            status = "static" if reg.kind_of(head) == "static" else l.status
            pre.append({"lit": list(l.lit), "count": ok, "status": status, "evidence": [], "unknown": 0, "false": 0,
                        "note": l.note})
        out.append({"action": name, "params": [p for p, _ in act.params], "param_types": [t for _, t in act.params],
                    "n_success": ok, "n_fail": len(runs) - ok, "pre": pre, "eliminated": [],
                    "add": [list(l.lit) for l in act.add], "del": [list(l.lit) for l in act.delete],
                    "conflicts": [], "unexplained_effects": [], "unexplained_failures": [], "evidence": []})
    return out


# ------------------------------------------------------------------------------ the case

def case_long(reg: PredicateRegistry) -> dict:
    objs, init = scene()
    kb0, truth = knowledge_bases()
    kb = copy.deepcopy(kb0)

    # d1: plan → gap exploited → failure → gated repair → replan → done
    agent = Agent(kb, objs, "gated", truth=truth, planner=astar_plan)
    r1 = agent.run_episode(World(truth, objs, 0.0, random.Random(0)), init, GOAL, budget=60)
    t1 = list(agent.experience)
    tags1 = [_phase_label(p) for p in agent.phases]
    patch = agent.patches[0] if agent.patches else None

    # d2: the repaired KB plans the whole task once
    plan2, _ = astar_plan(kb, objs, init, GOAL)
    t2 = _execute(truth, objs, init, plan2)

    # d3 / d4: a person closes the drawer while a hand holds the bowl
    s, k = kb.derive(init, objs), None
    for i, (a, args) in enumerate(plan2):
        s = kb.step(s, a, args, objs)
        if any(x[0] == "in_hand" and x[2] == "bowl" for x in s.relations) and s.holds(("open", "drawer")):
            k = i
            break
    prefix = t2[:k + 1]
    s_k = prefix[-1].s_next
    s_p = truth.derive(SymbolicState(frozenset((s_k.relations - {("open", "drawer")}) | {("closed", "drawer")})), objs)
    exo = Transition(s_k, "person_closes", ("drawer",), s_p, True)
    replan, _ = astar_plan(kb, objs, s_p, GOAL)
    t3 = prefix + [exo] + _execute(truth, objs, s_p, replan)
    t4 = prefix + [exo] + _execute(truth, objs, s_p, plan2[k + 1:])
    done = lambda trs: satisfied(trs[-1].s_next, GOAL)
    fails4 = sum(not t.success for t in t4)

    pop = deorder(kb, objs, init, plan2, GOAL)
    used = sorted({t.action for t in t1 + t2 + t3 + t4 if t.action in {a.name for a in kb.actions}})
    exo_lbl = "外部扰动：有人关上了抽屉"
    zh = lambda p: "¬" + zh(p[1:]) if p[0] == "not" else f"{p[0]}({', '.join(p[1:])})"
    lit = zh(patch.lit) if patch else "—"
    return {
        "id": "long", "title": "长任务：早餐前收拾厨房（双臂）", "hide_static": True,
        "summary": (f"先验领域 v0.1（双臂 PDDL）上的 {len(GOAL)} 个目标条件：碗收进抽屉并关好；从瓶里倒一杯水、瓶盖拧回、瓶子放回桌上；"
                    f"杯子放进微波炉、关门、启动。微波炉一开始在运行。一次规划约 {len(plan2)} 步，两只手协作。"
                    "图中未画出 in_reach / can_place（本场景里处处成立），accessible 只画在能开合的物体上；静态谓词默认隐藏。"),
        "lessons": [
            f"演示 1（{len(t1)} 步）：知识库里只有 §8.2 学到的一半互锁（运行中不能开门）。规划器钻了另一半的空子——门开着就按启动。"
            f"执行时失败 → 重试排除噪声 → 干预（关门后再按，成功）→ 复现（再开门，按启动仍失败）→ 门控通过，学到 press_on 需要 {lit}。"
            f"closed、¬accessible 与它在数据里无法区分，取最宽松的那个，所以没门的设备（台灯）不受影响。之后重规划，任务完成。",
            f"演示 2（{len(t2)} 步）：修复后的知识库一次规划直接成功，没有任何意外。规则页可切换修复前 / 修复后两版对比。",
            f"演示 3（{len(t3)} 步）：第 {k + 2} 步时有人把抽屉关上，此时一只手正拿着碗。S2 当步发现 accessible(drawer) 不再成立，"
            f"从实际状态重规划，用另一只手重新开抽屉，不需要先放下碗——单臂 MVP 在同样情况下是“无解”。",
            f"演示 4（{len(t4)} 步）：开环对照，同样的扰动，照原计划继续执行，不看状态：{fails4} 步失败，"
            f"{'目标未完成' if not done(t4) else '仍完成了目标'}。这就是第 3 步实验里“端到端策略随步数衰减”的机制。",
            f"偏序图（演示 2 的计划，由执行轨迹去序得到）：只保留真正的因果依赖和资源冲突；没有连线约束的步骤，"
            f"可以交换顺序或由两只手并行，共 {len(pop.unordered_pairs())} 对。",
            "转移系统：全任务状态空间太大，这里只展开微波炉子任务涉及的物体（双手、杯子、桌子、微波炉、按钮），"
            "可以看到互锁如何把“开着门启动”“运行中开门”这两条边剪掉。",
        ],
        "objects": [{"id": o, "type": t} for o, t in objs.items()],
        "goal": [list(g) for g in GOAL],
        "registry": [p for p in reg.to_json() if p["name"] in {a[0] for t in t1 + t3 for a in t.s.relations | t.s_next.relations}
                     | set(DERIVED)],
        "demos": [_demo("d1", f"演示 1：钻空子 → 失败 → 自修复（{len(t1)} 步）", "repair", init, t1, tags1,
                        note=(f"学到 press_on 需要 {lit}（干预 + 复现确认；与 closed、¬accessible 无法区分，取最宽松）"
                              if patch else "")),
                  _demo("d2", f"演示 2：修复后一次规划成功（{len(t2)} 步）", "demo", init, t2),
                  _demo("d3", f"演示 3：外部扰动 → 当步重规划（{len(t3)} 步）", "demo", init, t3,
                        tags=[""] * (k + 2) + [("重规划", "S2 从实际状态重规划")] * len(replan), exo=[""] * (k + 1) + [exo_lbl]),
                  _demo("d4", f"演示 4：开环对照（{fails4} 步失败）", "failure", init, t4,
                        tags=[""] * (k + 2) + [("开环", "开环：照原计划执行，不看状态")] * len(plan2[k + 1:]), exo=[""] * (k + 1) + [exo_lbl])],
        "rule_snapshots": [
            {"label": "修复前：先验 v0.1 + §8.2 学到的互锁", "kind": "prior", "rules": _rules(kb0, reg, used, t1 + t2 + t3 + t4)},
            {"label": f"修复后：+ press_on 需要 {lit}", "kind": "prior", "rules": _rules(kb, reg, used, t1 + t2 + t3 + t4)}],
        "ts": _sub_ts(kb, t1 + t2 + t3),
        "pop": {"demo": "d2", **pop.to_json(), "across": []},
        "check": {"d1_success": r1.success, "kb_distance_after": len(kb_diff(kb, truth)), "d2_success": done(t2),
                  "d3_success": done(t3), "d4_success": done(t4), "perturb_step": k + 2},
    }
