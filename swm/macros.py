"""Macros: the subtask layer (DESIGN §18.2). A macro is a named, fixed sequence of action-layer operators
with a compiled Pre/Post contract, installed into a PriorDomain as one Act (planning shortens; §6.1 layer 3).
The body is dispatched stepwise to executors at run time — S2 checks each step's effects (§6.3.3).

Vertical contract (§18.2): a macro's Post (compiled add/delete) may only mention predicates that the action
layer can DECIDE — the caller passes the decidable predicate set (§17 registry). `expand` renders a plan
containing macro steps back into primitive (action, args) pairs; `replay_equal` verifies that executing the
macro in one step equals executing its body step by step (regression test for the compilation).

    macro = compile_macro("stow", [("?h", "hand"), ("?x", "item"), ("?s", "thing"), ("?d", "drawer")],
                          [("open", {"?h": "?h", "?x": "?d"}), ("pick", {"?h": "?h", "?x": "?x", "?y": "?s"}), ...],
                          dom)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from .prior_domain import Act, L, PriorDomain
from .rules import Rule

Step = Tuple[str, Tuple[str, ...]]          # (action name, macro-param args)


class MacroError(ValueError):
    pass


def _rename(rule: Rule, mapping: Dict[str, str]) -> Rule:
    """Rename rule params via {action_param: macro_param}; literals mentioning unmapped vars are dropped."""
    def rn(lits):
        out = []
        for l in lits:
            vs = [mapping.get(v, v) for v in l]
            out.append(vs)
        return out
    return Rule(rule.name, [mapping.get(p, p) for p in rule.params], rn(rule.pre), rn(rule.add), rn(rule.delete))


def compose(r1: Rule, r2: Rule, derived: Sequence[str] = ()) -> Rule:
    """Sequential composition r2 ∘ r1 (textbook STRIPS): pre = pre1 ∪ (pre2 ∖ add1),
    add = (add1 ∖ del2) ∪ add2, del = (del1 ∖ add2) ∪ del2. Rejects sequences that need frame conditions:
    a precondition of r2 deleted by r1, or add/del clashes. Literals over DERIVED predicates (axioms,
    recomputed by derive() at apply time — e.g. hand_free, accessible) are dropped from the compiled
    rule: they cannot be produced by add1, so keeping them would wrongly require their INITIAL value."""
    drv = set(derived)
    keep = lambda lits: [l for l in lits if l[0] not in drv]
    clash = [l for l in r2.pre if l in r1.delete]
    if clash:
        raise MacroError(f"{r2.name} needs {clash} which {r1.name} deletes — not a valid fixed sequence")
    pre = keep(r1.pre + [p for p in r2.pre if p not in r1.add])
    add = keep([l for l in r1.add if l not in r2.delete] + r2.add)
    d = keep([l for l in r1.delete if l not in r2.add] + r2.delete)
    if set(map(tuple, add)) & set(map(tuple, d)):
        raise MacroError(f"{r1.name}→{r2.name}: effect add/del clash")
    return Rule(r1.name, list(r1.params), pre, add, d)


@dataclass
class Macro:
    name: str
    params: List[Tuple[str, str]]               # (macro param, type)
    steps: List[Step]                           # body, in execution order
    rule: Rule                                  # compiled contract


def compile_macro(name: str, params: Sequence[Tuple[str, str]],
                  body: Sequence[Tuple[str, Dict[str, str]]], dom: PriorDomain,
                  decidable: Optional[set] = None,
                  derived: Sequence[str] = ("hand_free", "capped", "accessible")) -> Macro:
    """Compile a fixed operator sequence into one macro rule. `body` maps each action's params to macro
    params, e.g. ("open", {"?h": "?h", "?x": "?d"}). With `decidable` (predicate set), enforces the
    vertical contract: every compiled effect predicate must be action-layer decidable (§18.2).
    `derived`: axiom predicates dropped from the compiled rule (recomputed by derive() at apply time)."""
    steps: List[Step] = []
    acc: Optional[Rule] = None
    for act_name, mapping in body:
        act = dom.action(act_name)
        missing = [p for p, _ in act.params if p not in mapping]
        if missing:
            raise MacroError(f"{act_name}: params {missing} not mapped")
        r = _rename(act.rule(), mapping)
        steps.append((act_name, tuple(mapping[p] for p, _ in act.params)))
        acc = r if acc is None else compose(acc, r, derived)
    assert acc is not None
    if decidable is not None:
        bad = sorted({l[0] for l in acc.add + acc.delete if l[0] not in decidable})
        if bad:
            raise MacroError(f"vertical contract violated: effects mention undecidable predicates {bad}")
    return Macro(name, list(params), steps, acc)


def install_macro(dom: PriorDomain, m: Macro) -> Act:
    """Add the macro as an Act so planners see it as one step. `skill="macro"` keeps costs uniform."""
    act = Act(m.name, dom.action(m.steps[0][0]).skill, list(m.params),
              [L(*l, s="declared", src="macro", note=f"宏：{' → '.join(s for s, _ in m.steps)}") for l in m.rule.pre],
              [L(*l, s="declared", src="macro") for l in m.rule.add],
              [L(*l, s="declared", src="macro") for l in m.rule.delete],
              note="子任务层宏（§18.2）；执行时按步下发并逐个校验效果")
    dom.actions.append(act)
    dom.invalidate()
    return act


def refresh_macros(dom: PriorDomain, macros: Dict[str, Macro]) -> None:
    """Macros are VIEWS over the action layer: recompile their Pre/Eff from the current primitive rules
    after any world-rule repair, so a learned precondition (e.g. not device_on on open) is never bypassed
    by a stale compiled macro snapshot."""
    for m in macros.values():
        spec = [(a, dict(zip([p for p, _ in dom.action(a).params], vs))) for a, vs in m.steps]
        fresh = compile_macro(m.name, m.params, spec, dom, decidable=None)
        act = dom.action(m.name)
        act.pre = [L(*l, s="declared", src="macro", note=f"宏：{' → '.join(s for s, _ in m.steps)}") for l in fresh.rule.pre]
        act.add = [L(*l, s="declared", src="macro") for l in fresh.rule.add]
        act.delete = [L(*l, s="declared", src="macro") for l in fresh.rule.delete]
    dom.invalidate()


def expand(plan: Sequence[Step], macros: Dict[str, Macro]) -> List[Step]:
    """Render macro steps back into primitive steps (dispatch granularity, §6.3.3)."""
    out: List[Step] = []
    for a, args in plan:
        m = macros.get(a)
        if m is None:
            out.append((a, tuple(args)))
            continue
        env = dict(zip([p for p, _ in m.params], args))
        for s, sp in m.steps:
            out.append((s, tuple(env[p] for p in sp)))
    return out


def replay_equal(dom: PriorDomain, objects: Dict[str, str], macro: Macro, args: Sequence[str], state) -> bool:
    """One-step macro application == body executed stepwise (compilation regression check)."""
    s1 = dom.step(state, macro.name, tuple(args), objects)
    s2 = state
    for a, sp in macro.steps:
        binding = dict(zip([p for p, _ in macro.params], args))
        s2 = dom.step(s2, a, tuple(binding[p] for p in sp), objects)
        if s2 is None:
            return False
    return s1 is not None and s1.relations == s2.relations
