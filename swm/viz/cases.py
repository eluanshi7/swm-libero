"""Typical use cases → JSON for the visualizer (static graph, dynamic graph, TS, rules, POP)."""
from __future__ import annotations

import random
from collections import deque
from typing import Dict, List, Sequence

from ..domains import (BASKET_GOAL, KITCHEN_GOAL, KITCHEN_STATIC, Domain, basket, basket_init, blocks,
                       kitchen, kitchen_init)
from ..induce import induce
from ..pop import build_pop, order_across_demos
from ..predicates import PredicateRegistry, seed_registry
from ..rules import RuleSet
from ..state import SymbolicState
from ..toy_env import ToyTabletop
from ..ts import compare, explore, plan_actions, recoverable, shortest_plan, goal_states
from ..verify import Transition


def _atoms(s: SymbolicState) -> List[list]:
    return [list(a) for a in sorted(s.relations)]


def _demo(demo_id: str, label: str, kind: str, trs: Sequence[Transition], dom: Domain, note: str = "") -> dict:
    states = [_atoms(trs[0].s)] + [_atoms(t.s_next) for t in trs] if trs else []
    return {"id": demo_id, "label": label, "kind": kind, "note": note,
            "steps": [{"action": t.action, "args": list(t.args), "success": t.success,
                       "exo": t.action in dom.exogenous} for t in trs],
            "states": states}


def _ts_json(dom: Domain, rules: RuleSet, init: SymbolicState, goal, data: Sequence[Transition],
             objects: Sequence[str] = None) -> dict:
    """`objects` restricts expansion to a task-relevant subset (others are ignored, not reasoned about)."""
    if objects is not None:
        keep = set(objects)
        proj = lambda st: SymbolicState(frozenset(a for a in st.relations if all(o in keep for o in a[1:])))
        init = proj(init)
        data = [Transition(proj(t.s), t.action, t.args, proj(t.s_next), t.success) for t in data
                if all(o in keep for o in t.args)]
    ts = explore(rules, init, list(objects) if objects is not None else dom.objects, max_states=400)
    # viz explores with a small cap; the output records ts.truncated, so partial answers are shown, flagged
    path = shortest_plan(ts, goal, allow_partial=True) or []
    rec = recoverable(ts, goal, allow_partial=True)
    goals = goal_states(ts, goal)
    cmp = compare(ts, data)
    depth = {ts.init: 0}
    adj = ts.out_edges()
    q = deque([ts.init])
    while q:
        u = q.popleft()
        for ei in adj.get(u, []):
            v = ts.edges[ei][3]
            if v not in depth:
                depth[v] = depth[u] + 1
                q.append(v)
    plan_set = set(path)
    return {
        "states": [{"id": i, "atoms": _atoms(s), "depth": depth.get(i, 0), "initial": i == ts.init,
                    "goal": i in goals, "recoverable": i in rec, "violations": ts.violations.get(i, [])}
                   for i, s in enumerate(ts.states)],
        "edges": [{"id": ei, "src": u, "dst": v, "action": a, "args": list(args),
                   "cat": "verified" if ei in cmp.verified else "unverified",
                   "exo": a in dom.exogenous, "plan": ei in plan_set}
                  for ei, (u, a, args, v) in enumerate(ts.edges)],
        "plan": path, "counterexamples": cmp.counterexamples[:20], "truncated": ts.truncated,
        "goal": [list(g) for g in goal],
        "stats": {"states": len(ts.states), "edges": len(ts.edges), "verified": len(cmp.verified),
                  "unverified": len(cmp.unverified), "recoverable": len(rec), "dead": len(ts.states) - len(rec),
                  "failed_attempts": len(cmp.failed_attempts)},
    }


def _registry_subset(reg: PredicateRegistry, data: Sequence[Transition]) -> List[dict]:
    used = {a[0] for t in data for a in t.s.relations | t.s_next.relations}
    return [p for p in reg.to_json() if p["name"] in used]


def _rules(data, dom, reg) -> List[dict]:
    return [r.to_json() for r in induce(data, dom.type_of, dom.constants, reg)]


def _ruleset(data, dom, reg) -> RuleSet:
    return RuleSet([r.to_rule() for r in induce(data, dom.type_of, dom.constants, reg)], dom.type_of)


# ----------------------------------------------------------------------------- cases

def case_kitchen(reg: PredicateRegistry) -> dict:
    D = kitchen()
    init = SymbolicState.of(("on", "bowl", "table"), ("closed", "drawer"), ("handempty",), *KITCHEN_STATIC)
    init_plate = SymbolicState.of(("on", "bowl", "plate"), ("closed", "drawer"), ("handempty",), *KITCHEN_STATIC)
    expert = [("open", ("drawer",)), ("pick", ("bowl", "table")), ("place_in", ("bowl", "drawer")),
              ("close", ("drawer",))]
    d1 = D.run(init, expert)
    d2 = D.run(init_plate, [("open", ("drawer",)), ("pick", ("bowl", "plate")),
                            ("place_in", ("bowl", "drawer")), ("close", ("drawer",))])
    d3 = D.run(init, [("pick", ("bowl", "table")), ("open", ("drawer",)), ("place_on", ("bowl", "table")),
                      ("open", ("drawer",)), ("pick", ("bowl", "table")), ("place_in", ("bowl", "drawer")),
                      ("close", ("drawer",))])
    d4 = D.run(init, [("open", ("drawer",)), ("pick", ("bowl", "table")), ("drop", ("bowl",)),
                      ("pick", ("bowl", "floor"))])
    explore_data = D.explore(kitchen_init, 600, seed=3)
    rng = random.Random(5)
    for _ in range(20):  # observed S1 failure branch: the bowl slips
        s = kitchen_init(rng)
        src = next(a[2] for a in s.relations if a[0] == "on" and a[1] == "bowl")
        t = D.attempt(s, "pick", ("bowl", src))
        explore_data += [t, D.attempt(t.s_next, "drop", ("bowl",))]
    data = d1 + d2 + d3 + d4 + explore_data
    rs = _ruleset(data, D, reg)
    pop = build_pop(rs, init, expert, KITCHEN_GOAL)
    return {
        "id": "kitchen", "title": "把碗放进抽屉并关上",
        "summary": "LIBERO-goal 风格。演示资源约束（handempty）如何强制动作顺序、失败后如何修复，以及 S1 失手造成的不可恢复死局。",
        "lessons": [
            "规则层：open / close 需要 handempty —— 由“拿着碗去开抽屉”失败的干预样本确认为必要条件（✓ 必要）。",
            "偏序层：Open ≺ Pick 并不是习惯，而是因为 Pick 会删除 handempty，威胁 Open 所需的 handempty（⚠ 威胁消解）。",
            "转移系统：碗掉到地上（drop，S1 失败分支）后，地上不可达 → 目标不可达，这些状态在可恢复区域之外（✕ 死局）。",
            "动态图：演示 3 先抓碗再开抽屉 → 失败 → 放下碗 → 重新规划，展示“从当前状态修复”。",
        ],
        "objects": [{"id": o, "type": D.type_of(o)} for o in D.objects],
        "goal": [list(g) for g in KITCHEN_GOAL],
        "registry": _registry_subset(reg, data),
        "demos": [_demo("d1", "演示 1：专家（碗在桌上）", "demo", d1, D),
                  _demo("d2", "演示 2：专家（碗在盘子上）", "demo", d2, D),
                  _demo("d3", "演示 3：顺序错误 → 失败 → 修复", "demo", d3, D,
                        "先抓碗再开抽屉：open 因 handempty 不成立而失败；放下碗后重新开抽屉。"),
                  _demo("d4", "演示 4：S1 失手（死局）", "failure", d4, D,
                        "drop 是 S1 的失败分支；碗落地后 pick(bowl, floor) 不可执行，目标不可达。")],
        "rule_snapshots": [{"label": f"演示 + 随机探索（含干预），共 {len(data)} 条转移",
                            "rules": _rules(data, D, reg)}],
        "ts": _ts_json(D, rs, init, KITCHEN_GOAL, data),
        "pop": {"demo": "d1", **pop.to_json(), "across": []},
    }


def case_basket(reg: PredicateRegistry) -> dict:
    D = basket()
    demos, plans = [], []
    for k, order in enumerate([("soup", "sauce"), ("sauce", "soup"), ("soup", "sauce")], 1):
        plan = []
        for x in order:
            plan += [("pick", (x, "table")), ("place_in", (x, "basket"))]
        plans.append(plan)
        demos.append(D.run(basket_init("table"), plan))
    iv = D.run(basket_init("shelf"), [("pick", ("soup", "table")), ("place_in", ("soup", "basket")),
                                      ("pick", ("sauce", "table")), ("place_in", ("sauce", "basket"))])
    demo_data = [t for d in demos for t in d]
    all_data = demo_data + iv
    rs = _ruleset(all_data, D, reg)
    init = basket_init("table")
    pop = build_pop(rs, init, plans[0], BASKET_GOAL)
    return {
        "id": "basket", "title": "把汤罐和酱罐都放进篮子",
        "summary": "LIBERO-10 风格。演示数据只是可行 trace：物品顺序可互换；伪前提需要干预才能剔除。",
        "lessons": [
            "必要性：只看演示时，place_in 的前提里混入了 on(篮子, table)（篮子总在桌上）——这是交集上界里的伪前提（◐ 候选）。",
            "干预：加入一条“篮子在架子上”也能成功的演示后，该条件被反驳（✕ 已剔除）——成功数据给上界，干预把上界收紧。",
            "偏序：单条演示中两件物品被 handempty 串行化；多条演示对比显示“先放哪件”是可交换的（顺序 varies）。",
        ],
        "objects": [{"id": o, "type": D.type_of(o)} for o in D.objects],
        "goal": [list(g) for g in BASKET_GOAL],
        "registry": _registry_subset(reg, all_data),
        "demos": [_demo(f"d{k}", f"演示 {k}：先放 {('汤罐' if p[0][1][0] == 'soup' else '酱罐')}", "demo", d, D)
                  for k, (d, p) in enumerate(zip(demos, plans), 1)] +
                 [_demo("iv", "干预：篮子在架子上", "intervention", iv, D,
                        "唯一的改变是篮子的位置；place_in 依然成功 ⇒ on(篮子, table) 不是必要条件。")],
        "rule_snapshots": [
            {"label": f"仅演示（{len(demo_data)} 条转移）", "rules": _rules(demo_data, D, reg)},
            {"label": f"演示 + 干预（{len(all_data)} 条转移）", "rules": _rules(all_data, D, reg)},
        ],
        "ts": _ts_json(D, rs, init, BASKET_GOAL, all_data),
        "pop": {"demo": "d1", **pop.to_json(), "across": order_across_demos(plans)},
    }


def case_blocks(reg: PredicateRegistry) -> dict:
    D = blocks(("a", "b", "c"))
    env = ToyTabletop(["a", "b", "c"])
    data = D.explore(env.initial, 100, seed=1)
    init = SymbolicState.of(("on", "a", "table"), ("on", "b", "table"), ("on", "c", "table"),
                            ("clear", "a"), ("clear", "b"), ("clear", "c"), ("clear", "table"), ("handempty",))
    goal = [("on", "a", "b"), ("on", "b", "c")]
    plan = D.bfs_plan(init, goal)
    d1 = D.run(init, plan)
    rs = _ruleset(data + d1, D, reg)
    pop = build_pop(rs, init, plan, goal)
    return {
        "id": "blocks", "title": "积木世界：叠成 a/b/c 塔",
        "summary": "经典积木世界。演示按参数类型自动拆分算子变体，以及完整的模型转移系统（经验边 vs 未验证边）。",
        "lessons": [
            "变体：pick(积木, table) 与 pick(积木, 积木) 的效果不同（后者会让下面的积木变 clear）——按类型签名分开归纳，v1 的 clear(table) 反例自然消失。",
            "必要性：clear(?1) 对“放到桌上”只是候选——桌面永远 clear，数据无法区分它是否必要（需要干预或常识）。",
            "转移系统：22 个状态全部可恢复（积木世界可逆）；只用 100 条探索数据时，有一部分边是模型组合推出、但从未被观察到的（虚线）——它们正是主动探索的目标。",
        ],
        "objects": [{"id": o, "type": D.type_of(o)} for o in D.objects],
        "goal": [list(g) for g in goal],
        "registry": _registry_subset(reg, data),
        "demos": [_demo("d1", "演示：BFS 专家计划", "demo", d1, D),
                  _demo("x1", "探索片段（含失败尝试）", "explore", data[:12], D)],
        "rule_snapshots": [{"label": f"随机探索（含失败尝试），共 {len(data)} 条转移", "rules": _rules(data, D, reg)}],
        "ts": _ts_json(D, rs, init, goal, data),
        "pop": {"demo": "d1", **pop.to_json(), "across": []},
    }


def all_cases() -> List[dict]:
    from ..lint import lint
    from ..rules import Rule
    reg = seed_registry()
    from .case_libero import case_libero
    from .case_long import case_long
    cases = [case_kitchen(reg), case_basket(reg), case_blocks(reg), case_kb(reg), case_long(reg)]
    lib = case_libero(reg)                      # needs docs/libero/demo-episodes.json (recorded in LIBERO)
    if lib:
        cases.append(lib)
    for c in cases:  # symbolic verification of every learned rule snapshot
        gp = sorted({g[0] for g in c["goal"]})
        for snap in c["rule_snapshots"]:
            rules = [Rule(r["action"], r["params"], [p["lit"] for p in r["pre"]], r["add"], r["del"], r["param_types"])
                     for r in snap["rules"]]
            snap["lint"] = lint(rules, reg, gp)
    return cases


# ----------------------------------------------------------------------------- knowledge base (mini UniDomain)

def _op_id(action: str, types) -> str:
    return f"{action}({', '.join(types)})"


def _score(rules, reference, static_preds=frozenset()) -> dict:
    """Compare learned rules with reference rules. Static facts kept beyond the reference
    (always-true affordances) are reported as `static_extra` and do not count against precision."""
    learned = {(r.action, tuple(r.param_types)): r for r in rules}
    rows, rec, prec, eff = [], [], [], []
    for key, (pre, add, dele) in sorted(reference.items()):
        r = learned.get(key)
        lp = {tuple(p.lit) for p in r.pre} if r else set()
        la, ld = (set(map(tuple, r.add)), set(map(tuple, r.delete))) if r else (set(), set())
        hit = lp & pre
        static_extra = {x for x in lp - pre if x[0] in static_preds}
        judged = lp - static_extra
        rec.append(len(hit) / len(pre))
        prec.append(len(hit) / len(judged) if judged else 0.0)
        ok = r is not None and la == add and ld == dele
        eff.append(1.0 if ok else 0.0)
        rows.append({"op": _op_id(*key), "present": r is not None, "n": r.n_success if r else 0,
                     "lost": [list(x) for x in sorted(pre - lp)], "spurious": [list(x) for x in sorted(judged - pre)],
                     "static_extra": [list(x) for x in sorted(static_extra)],
                     "eff_ok": ok,
                     "eff_missing": [list(x) for x in sorted((add - la) | (dele - ld))],
                     "eff_extra": [list(x) for x in sorted((la - add) | (ld - dele))]})
    m = lambda v: round(sum(v) / len(v), 3)
    return {"pre_recall": m(rec), "pre_precision": m(prec), "eff_acc": m(eff), "rows": rows}


def case_kb(reg: PredicateRegistry) -> dict:
    from ..domains import LIBERO_REFERENCE, LIBERO_STATIC, LIBERO_TASKS, libero_demo, libero_mini
    from ..noise import perturb
    D = libero_mini()
    static_preds = {p["name"] for p in reg.to_json() if p["kind"] == "static"}

    def make_demos(per_task: int, seed: int):
        rng = random.Random(seed)
        out = []
        for T in LIBERO_TASKS:
            for k in range(per_task):
                init, plan = libero_demo(D, T, rng, k)
                out.append((T, init, plan, D.run(init, plan)))
        return out

    demos = make_demos(4, seed=7)
    data = [t for *_, trs in demos for t in trs]
    rules = induce(data, D.type_of, D.constants, reg)
    rs = RuleSet([r.to_rule() for r in rules], D.type_of)

    # --- merged operator-level causal graph (aggregate POP causal links / threat orders over demos)
    ops: Dict[str, dict] = {}
    edges: Dict[tuple, dict] = {}
    ty = lambda args: tuple(D.type_of(a) for a in args)
    for T, init, plan, _ in demos:
        pop = build_pop(rs, init, plan, T["goal"])
        n = len(plan)
        name = [_op_id(a, ty(args)) for a, args in plan]
        for i, nm in enumerate(name):
            o = ops.setdefault(nm, {"id": nm, "action": plan[i][0], "count": 0, "pos": [], "tasks": {}})
            o["count"] += 1
            o["pos"].append(i / max(1, n - 1))
            o["tasks"][T["id"]] = o["tasks"].get(T["id"], 0) + 1
        node = lambda i: "INIT" if i == -1 else ("GOAL" if i == n else name[i])
        for (i, p, j) in pop.causal:
            if reg.kind_of(p[0]) == "static":
                continue
            e = edges.setdefault((node(i), node(j), p[0], "causal"),
                                 {"src": node(i), "dst": node(j), "pred": p[0], "kind": "causal", "count": 0, "tasks": []})
            e["count"] += 1
            if T["id"] not in e["tasks"]:
                e["tasks"].append(T["id"])
        for t in pop.threats:
            a, b = t["order"]
            if a < 0 or b >= n:
                continue
            e = edges.setdefault((node(a), node(b), t["p"][0], "threat"),
                                 {"src": node(a), "dst": node(b), "pred": t["p"][0], "kind": "threat", "count": 0, "tasks": []})
            e["count"] += 1
            if T["id"] not in e["tasks"]:
                e["tasks"].append(T["id"])
    for o in ops.values():
        o["pos"] = round(sum(o["pos"]) / len(o["pos"]), 3)

    # --- noise robustness: strict intersection vs tolerant (τ=0.8, U does not refute)
    methods = {"strict": dict(min_support=1.0, unknown_refutes=True),
               "robust": dict(min_support=0.8, unknown_refutes=False)}
    rates = [0.0, 0.05, 0.1, 0.2]
    sizes = {"20": 4, "80": 16}
    seeds = range(5)
    results: Dict[str, dict] = {}
    for size_label, per_task in sizes.items():
        base = [tr for *_, trs in make_demos(per_task, seed=7) for tr in trs]
        for rate in rates:
            for mname, kw in methods.items():
                agg = {"pre_recall": 0.0, "pre_precision": 0.0, "eff_acc": 0.0}
                detail = None
                for sd in seeds:
                    noisy = perturb(base, rate, seed=sd, static_preds=static_preds)
                    sc = _score(induce(noisy, D.type_of, D.constants, reg, **kw), LIBERO_REFERENCE, static_preds)
                    for k in agg:
                        agg[k] += sc[k] / len(seeds)
                    if sd == 0:
                        detail = sc["rows"]
                results[f"{size_label}|{rate:g}|{mname}"] = {k: round(v, 3) for k, v in agg.items()} | {"rows": detail}

    # --- perception pipelines: per-frame VLM vs event keyframes vs layered harness (DESIGN §4.3)
    from ..domains import LIBERO_CONFUSABLE, LIBERO_DISTRACTORS
    from ..perception import simulate
    robust = methods["robust"]
    goal_objs = lambda T: sorted({o for g in T["goal"] for o in g[1:]})
    pdemos = [(trs, goal_objs(T)) for T, _, _, trs in demos]
    modes = ["per_frame", "event", "harness"]
    prates = [0.05, 0.1, 0.2]
    presults: Dict[str, dict] = {}
    for rate in prates:
        for mode in modes:
            agg = {"pre_recall": 0.0, "pre_precision": 0.0, "eff_acc": 0.0, "vlm_calls": 0.0,
                   "spurious_changes": 0.0, "unknown_frac": 0.0}
            for sd in seeds:
                perceived, st = simulate(pdemos, mode, rate, sd, static_preds, D.constants, LIBERO_CONFUSABLE)
                sc = _score(induce(perceived, D.type_of, D.constants, reg, **robust), LIBERO_REFERENCE, static_preds)
                for k in ("pre_recall", "pre_precision", "eff_acc"):
                    agg[k] += sc[k] / len(seeds)
                for k in ("vlm_calls", "spurious_changes", "unknown_frac"):
                    agg[k] += st[k] / len(seeds)
            presults[f"{rate:g}|{mode}"] = {k: (round(v) if k in ("vlm_calls", "spurious_changes") else round(v, 3))
                                            for k, v in agg.items()}

    # --- execution labels → perception (rules and perception bootstrap each other), + symbolic lint
    from ..lint import lint
    from ..selflabel import relabel, relevant_error
    oracle = [trs for trs, _ in pdemos]
    lens = [len(trs) for trs in oracle]
    chunk = lambda flat: [flat[sum(lens[:j]):sum(lens[:j + 1])] for j in range(len(lens))]
    goal_preds = sorted({g[0] for T in LIBERO_TASKS for g in T["goal"]})
    sresults: Dict[str, dict] = {}
    for mode in ["per_frame", "event", "harness"]:
        for rate in [0.1, 0.2]:
            for policy in ["override", "gated"]:
                acc = {k: 0.0 for k in ("err0", "unk0", "err2", "unk2", "rec0", "rec2", "eff0", "eff2",
                                         "labels", "label_acc", "lint0", "lint2")}
                for sd in seeds:
                    flat, _ = simulate(pdemos, mode, rate, sd, static_preds, D.constants, LIBERO_CONFUSABLE)
                    per = chunk(flat)
                    rl = induce(flat, D.type_of, D.constants, reg, **robust)
                    e0 = relevant_error(per, oracle, LIBERO_REFERENCE, D.type_of)
                    s0 = _score(rl, LIBERO_REFERENCE, static_preds)
                    l0 = len(lint([x.to_rule() for x in rl], reg, goal_preds))
                    cur, st = per, {"labels": 0, "label_acc": 0}
                    for _ in range(2):
                        cur, st = relabel(per, RuleSet([x.to_rule() for x in rl], D.type_of), oracle, policy)
                        rl = induce([t for d in cur for t in d], D.type_of, D.constants, reg, **robust)
                    e2 = relevant_error(cur, oracle, LIBERO_REFERENCE, D.type_of)
                    s2 = _score(rl, LIBERO_REFERENCE, static_preds)
                    l2 = len(lint([x.to_rule() for x in rl], reg, goal_preds))
                    for k, v in (("err0", e0["rel_error"]), ("unk0", e0["rel_unknown"]), ("err2", e2["rel_error"]),
                                 ("unk2", e2["rel_unknown"]), ("rec0", s0["pre_recall"]), ("rec2", s2["pre_recall"]),
                                 ("eff0", s0["eff_acc"]), ("eff2", s2["eff_acc"]), ("labels", st["labels"]),
                                 ("label_acc", st["label_acc"] or 0), ("lint0", l0), ("lint2", l2)):
                        acc[k] += v / len(seeds)
                sresults[f"{mode}|{rate:g}|{policy}"] = {k: round(v, 3) for k, v in acc.items()}

    # --- reasoning at scale: blind search vs rule-derived heuristic vs learned guidance (DESIGN §6.1)
    reasoning = _reasoning_experiment(rs, LIBERO_STATIC)

    init0, plan0 = demos[0][1], demos[0][2]
    t3 = [d for d in demos if d[0]["id"] == "T3"]
    return {
        "id": "kb", "title": "迷你知识库：5 个任务 · 20 条演示",
        "summary": "一个缩小版的 UniDomain：同一套算子词表下的 5 个 LIBERO 风格任务，每个任务 4 条演示；桌上还有 3 个不参与任务的干扰物"
                   "（mug2 与 mug 外观相似、banana、book）。把演示合并成算子级因果知识图，并测试感知噪声与感知产线（逐帧 VLM / 事件关键帧 / 分层 harness）对归纳的影响。",
        "lessons": [
            "合并：20 条演示 → 9 个算子变体，覆盖全部参考规则（12 条演示时缺 place_on(item, table)，新增任务 T5 后补齐）。同一算子跨任务复用（open：T1/T4；pick(item, table)：T1/T2/T3；place_on：T2/T4/T5）；算子之间按“A 的效果满足 B 的前提”聚合出的边，就是 UniDomain 所说的 causal edges。",
            "只用成功演示：前提都是上界（◐ 候选），例如 place_in(item, basket) 混入 on(basket, table)；需要干预才能裁决。",
            "噪声：严格交集只要一条演示漏看一个真前提就会把它剔除；容错交集（支持度 ≥ 0.8、U 不反驳）在数据量够时能扛住，样本太少时两者都会失真——多样性和数据量比算法更重要。",
            "执行标签反哺感知：成功执行 ⇒ 前提在执行前成立、效果在执行后成立，得到无需真值的谓词标签（准确率约 97–100%）；用它修复状态图再重新归纳，规则与感知互相提升。规则集还会先过一遍符号检查（lint），噪声大时能在不看数据的情况下发现学坏的规则。",
            "感知 harness：只在事件关键帧、只看相关物体、按谓词类别分工（本体 / 几何 / VLM 投票）并利用惯性假设，同样的基础错误率下归纳质量更高、VLM 调用少两个数量级（误差模型为假设参数，见知识库页说明）。",
        ],
        "objects": [{"id": o, "type": D.type_of(o)} for o in D.objects],
        "goal": [list(g) for g in LIBERO_TASKS[0]["goal"]],
        "registry": _registry_subset(reg, data),
        "demos": [_demo(f"d{i + 1}", f"{T['id']} · {T['name']} #{i % 3 + 1}", "demo", trs, D)
                  for i, (T, _, _, trs) in enumerate(demos)],
        "rule_snapshots": [{"label": f"12 条演示（{len(data)} 条转移，无噪声）", "rules": [r.to_json() for r in rules]}],
        "ts": _ts_json(D, rs, init0, LIBERO_TASKS[0]["goal"], data, objects=["bowl", "drawer", "plate", "table"]),
        "pop": {"demo": "d1", **build_pop(rs, init0, plan0, LIBERO_TASKS[0]["goal"]).to_json(),
                "across": order_across_demos([d[2] for d in t3])},
        "kb": {
            "tasks": [{"id": T["id"], "name": T["name"], "goal": [list(g) for g in T["goal"]]} for T in LIBERO_TASKS],
            "ops": sorted(ops.values(), key=lambda o: o["pos"]),
            "edges": sorted(edges.values(), key=lambda e: -e["count"]),
            "noise": {"rates": rates, "sizes": list(sizes), "methods": list(methods), "seeds": len(seeds),
                      "results": results},
            "reasoning": reasoning,
            "selflabel": {"modes": ["per_frame", "event", "harness"], "rates": [0.1, 0.2], "policies": ["override", "gated"],
                          "rounds": 2, "seeds": len(seeds), "results": sresults},
            "perception": {"rates": prates, "modes": modes, "seeds": len(seeds), "results": presults,
                           "distractors": LIBERO_DISTRACTORS, "frames_per_action": 30},
        },
    }


def _reasoning_experiment(rs: RuleSet, static_atoms) -> dict:
    """Train guidance on KB-generated tasks, then plan in larger scenes with UNSEEN object names."""
    from ..domains import libero_mini
    from ..search import Grounded, compare, train
    D = libero_mini()  # fresh instance: scale tasks register new object names
    rs = RuleSet(rs.all_rules(), D.type_of)  # same learned rules, typed by this instance
    items = ["bowl", "mug", "soup", "mug2", "banana", "book"]
    fixed = ["plate", "drawer", "basket", "table"]

    def scene(rng, its):
        atoms = {("handempty",), ("on", "basket", "table"), (rng.choice(["open", "closed"]), "drawer")}
        atoms |= {("on", x, rng.choice(["table", "plate"])) for x in its}
        st = {a for a in static_atoms if all(o in its + fixed for o in a[1:])}
        return frozenset(atoms | st)

    def sample_task(rng):
        its = rng.sample(items, 3)
        objs, init = its + fixed, scene(rng, its)
        G, s = Grounded(rs, objs), init
        for _ in range(rng.randint(3, 7)):
            succ = list(G.successors(s))
            if not succ:
                break
            s = rng.choice(succ)[1]
        cand = sorted(a for a in s if a not in init and a[0] in ("in", "on", "closed", "open"))
        goal = rng.sample(cand, min(len(cand), rng.randint(1, 2))) if cand else [("handempty",)]
        return objs, init, goal

    model = train(rs, sample_task, D.type_of, ["table"], n_tasks=30, seed=0)

    def validator(init, goal):
        def ok(plan):
            s = SymbolicState(init)
            for a, args in plan:
                s = D.step(s, a, args)
                if s is None:
                    return False
            return all(s.holds(g) for g in goal)
        return ok

    rows = []
    srng = random.Random(3)
    for n in (4, 6, 8, 10, 12):
        its = [f"obj{i}" for i in range(1, n + 1)]
        D.types.update({x: "item" for x in its})
        atoms = {("handempty",), ("on", "basket", "table"), ("closed", "drawer"), ("reachable", "table"),
                 ("reachable", "plate"), ("containable", "basket")}
        for x in its:
            atoms |= {("on", x, srng.choice(["table", "plate"])), ("graspable", x)}
        k = max(1, n // 2)
        tgt = srng.sample(its, k)
        goal = [("in", tgt[0], "drawer"), ("closed", "drawer")] + [("in", x, "basket") for x in tgt[1:-1]]
        if k >= 2:
            goal.append(("on", tgt[-1], "plate") if ("on", tgt[-1], "plate") not in atoms else ("on", tgt[-1], "table"))
        init = frozenset(atoms)
        res = compare(rs, its + fixed, init, goal, model, D.type_of, ["table"], validator(init, goal), limit=30000)
        rows.append({"items": n, "objects": n + len(fixed), "goal": [list(g) for g in goal], "results": res})
    return {"model": {"w_h": [round(w, 3) for w in model["w_h"]], "w_rel": [round(w, 3) for w in model["w_rel"]],
                      "n_h": model["n_h"], "n_rel": model["n_rel"], "n_tasks": model["n_tasks"]},
            "features_h": ["偏置", "未满足目标数", "h_max", "h_add"],
            "features_rel": ["偏置", "在目标中", "与目标物有 on/in 关系", "与目标物同类型（非目标）", "常量"],
            "limit": 30000, "rows": rows}
