"""Goal compilation + symbolic validation (DESIGN §6.3.4; plan: outputs/experiments/goal-translate/plan.md).

The translator (mock here, HttpVLMBackend on rented GPUs) only proposes literals; the symbolic layer
decides: invalid / clarify / already_satisfied / needs_probe / unreachable / ready.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from .prior_domain import PRED_TYPES, PriorDomain
from .repair import satisfied
from .state import SymbolicState


class AmbiguousReference(ValueError):
    def __init__(self, phrase: str, candidates: Sequence[str]):
        super().__init__(f"{phrase} matches {list(candidates)}")
        self.phrase, self.candidates = phrase, list(candidates)


@dataclass
class GoalCheck:
    status: str
    goal: List[Tuple[str, ...]] = field(default_factory=list)
    reason: str = ""
    probes: List[Tuple[str, ...]] = field(default_factory=list)
    plan: Optional[list] = None


class MockGoalTranslator:
    """Scripted stand-in for an LLM instruction -> goal-literal translator."""

    def __init__(self, table: Dict[str, object]):
        self.table = table
        self.calls = 0

    def translate(self, instruction: str, state: SymbolicState):
        self.calls += 1
        out = self.table[instruction]
        if isinstance(out, AmbiguousReference):
            raise out
        return out


STATIC_PREDS = ("graspable", "surface", "openable", "pressable", "controls", "can_place", "in_reach",
                "containable", "mates")


def _statically_producible(dom: PriorDomain, lit: Tuple[str, ...], s: SymbolicState,
                           objs: Dict[str, str]) -> bool:
    """Does some action add this predicate, with its static preconditions satisfied in `s`?
    Catches type-valid but affordance-impossible goals like open(bowl)."""
    pred = lit[0]
    for a in dom.actions:
        if pred not in {l.lit[0] for l in a.add}:
            continue
        obj_params = [p for p, t in a.params if t != "hand"]
        if len(obj_params) != len(lit) - 1:
            continue
        env = dict(zip(obj_params, lit[1:]))
        for h in [o for o, t in objs.items() if t == "hand"]:
            full = {**env, **{p: h for p, t in a.params if t == "hand"}}
            if all(tuple(full.get(x, x) for x in l.lit) in s.relations
                   for l in a.pre if l.lit[0] in STATIC_PREDS):
                return True
    return False


def check_goal(raw: Sequence[Tuple[str, ...]], dom: PriorDomain, objs: Dict[str, str],
               s: SymbolicState, goal_state: Optional[SymbolicState] = None) -> GoalCheck:
    """The four §6.3.4 symbolic checks. `goal_state` defaults to `s` for reachability."""
    # 1. registered, arity, types, static affordance
    for lit in raw:
        p = lit[0]
        if p not in PRED_TYPES:
            return GoalCheck("invalid", reason=f"未注册谓词 {p}")
        types = PRED_TYPES[p]
        if len(lit) - 1 != len(types):
            return GoalCheck("invalid", reason=f"{p} 元数不符")
        for o, t in zip(lit[1:], types):
            if o not in objs or not dom.is_a(objs[o], t):
                return GoalCheck("invalid", reason=f"{o} 类型 {objs.get(o)} 不匹配 {p} 要求的 {t}")
        if p in ("open", "in", "on", "device_on") and not _statically_producible(dom, lit, s, objs):
            return GoalCheck("invalid", reason=f"{lit} 缺少静态可供性（类型不匹配）")
    # 2. already satisfied?
    if satisfied(s, list(raw)):
        return GoalCheck("already_satisfied", goal=list(raw), reason="目标当前已成立，无需动作")
    # 3. unknown goal atoms -> safe probe first (only atoms explicitly marked U; a closed drawer that
    #    can simply be opened by the planner is NOT an information gap)
    probes = [("observe", lit) for lit in raw if lit in s.unknown]
    if probes:
        return GoalCheck("needs_probe", goal=list(raw), probes=probes, reason="目标原子为 U，先安全探查")
    # 4. reachable in KB?
    from .repair import astar_plan
    plan, _ = astar_plan(dom, objs, s, list(raw))
    if plan is None:
        return GoalCheck("unreachable", goal=list(raw), reason="知识库内无可行计划：知识缺口或目标不可达")
    return GoalCheck("ready", goal=list(raw), plan=plan)


def compile_instruction(instruction: str, translator, dom: PriorDomain, objs: Dict[str, str],
                        s: SymbolicState) -> GoalCheck:
    try:
        raw = translator.translate(instruction, s)
    except AmbiguousReference as e:
        return GoalCheck("clarify", reason=f"指代歧义：{e.phrase} 可指 {e.candidates}，需澄清")
    return check_goal(raw, dom, objs, s)


def main() -> int:
    import json, os, random
    from .repair import SCENARIOS
    objs, sample = SCENARIOS["F1_interlock"][1]()
    dom = PriorDomain("generic")
    base, _ = sample(random.Random(7))
    st = {a for a in base.relations if a[0] in STATIC_PREDS}
    s = dom.derive(SymbolicState(frozenset(st | {("closed", "drawer"), ("on", "bowl", "table"),
                                                 ("on", "cup", "table")})), objs)
    cases = [
        ("组合目标", "把碗放进抽屉并关上", [("in", "bowl", "drawer"), ("closed", "drawer")], "ready"),
        ("同义改写", "把杯子放到桌子上", [("on", "cup", "table")], "already_satisfied"),
        ("已完成任务", "把碗放到桌上（碗已在桌上）", [("on", "bowl", "table")], "already_satisfied"),
        ("未注册谓词", "把碗洗干净", [("clean", "bowl")], "invalid"),
        ("类型/可供性不符", "打开碗", [("open", "bowl")], "invalid"),
        ("指代歧义", "把碗放到盘子上", AmbiguousReference("碗", ["bowl", "bowl_2"]), "clarify"),
        ("未知目标先探查", "拿出抽屉里的碗", [("in", "bowl", "drawer")], "needs_probe"),
        ("不可达目标", "打开按钮的电源", [("device_on", "button")], "unreachable"),
    ]
    rows = []
    for kind, text, spec, expected in cases:
        st_use = SymbolicState(s.relations, unknown=frozenset({("in", "bowl", "drawer")})) if kind == "未知目标先探查" else s
        r = compile_instruction(text, MockGoalTranslator({text: spec}), dom, objs, st_use)
        rows.append({"kind": kind, "instruction": text, "status": r.status, "expected": expected,
                     "pass": r.status == expected, "reason": r.reason,
                     "plan_len": len(r.plan) if r.plan else 0, "probes": r.probes})
    t1 = all(r["status"] in ("invalid", "clarify") for r in rows if r["kind"] in ("未注册谓词", "类型/可供性不符", "指代歧义"))
    verdict = {"T1": t1, "T2": all(r["pass"] for r in rows if r["kind"] in ("组合目标", "同义改写")),
               "T3": all(r["status"] == "already_satisfied" and r["plan_len"] == 0
                         for r in rows if r["kind"] in ("同义改写", "已完成任务")),
               "T4": next(r for r in rows if r["kind"] == "未知目标先探查")["status"] == "needs_probe"}
    outdir = "outputs/experiments/goal-translate"
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, "results.json"), "w", encoding="utf-8") as f:
        json.dump({"cases": rows, "verdict": verdict}, f, ensure_ascii=False, indent=1)
    st_css = """<style>body{font-family:sans-serif;max-width:960px;margin:20px auto;line-height:1.6}
table{border-collapse:collapse}td,th{border:1px solid #999;padding:4px 10px;text-align:left}th{background:#eef2f7}</style>"""
    body = ["<h1>Goal-Translate：目标翻译的符号校验</h1><p>方案：<a href='plan.md'>plan.md</a>。</p>",
            "<table><tr><th>用例</th><th>指令</th><th>判定</th><th>通过</th><th>计划步数</th><th>说明</th></tr>"]
    for r in rows:
        body.append(f"<tr><td>{r['kind']}</td><td>{r['instruction']}</td><td>{r['status']}</td>"
                    f"<td>{r['pass']}</td><td>{r['plan_len']}</td><td>{r['reason'] or r['probes']}</td></tr>")
    body.append("</table><pre>" + json.dumps(verdict, ensure_ascii=False, indent=1) + "</pre>")
    with open(os.path.join(outdir, "goal-translate.html"), "w", encoding="utf-8") as f:
        f.write("<!doctype html><meta charset='utf-8'>" + st_css + "\n".join(body))
    print(json.dumps({"rows": rows, "verdict": verdict}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
