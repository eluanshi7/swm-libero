"""Replay a rule set against observed transitions and report counterexamples.

Counterexamples are what gets fed back to the LLM rule inducer (M2).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Sequence

from .rules import RuleSet
from .state import Atom, SymbolicState


@dataclass(frozen=True)
class Transition:
    s: SymbolicState
    action: str
    args: tuple
    s_next: SymbolicState  # observed outcome
    success: bool = True   # False = attempted but failed (an intervention / negative example)


@dataclass
class Counterexample:
    kind: str  # "pre_violated" | "wrong_effect" | "no_rule" | "false_applicable"
    transition: Transition
    detail: str


@dataclass
class ReplayReport:
    total: int
    correct: int
    counterexamples: List[Counterexample]

    @property
    def accuracy(self) -> float:
        return self.correct / self.total if self.total else 1.0


Invariant = Callable[[SymbolicState], str]  # returns "" if OK else a reason


def replay(rules: RuleSet, data: Sequence[Transition]) -> ReplayReport:
    """Check every observed transition against the model (observed graph ⊆ model graph).

    Successful transitions must satisfy the rule's preconditions and reproduce s_next;
    failed attempts must be predicted inapplicable (some precondition violated).
    """
    cex: List[Counterexample] = []
    ok = 0
    for t in data:
        rule = rules.match(t.action, t.args)
        if rule is None:
            if t.success:
                cex.append(Counterexample("no_rule", t, t.action))
            else:
                ok += 1  # no rule => model also says "can't do it"
            continue
        bad = rule.definitely_violated_pre(t.s, t.args)
        if not t.success:
            if bad:
                ok += 1
            else:
                cex.append(Counterexample("false_applicable", t, "model predicts success, attempt failed"))
            continue
        if bad:
            cex.append(Counterexample("pre_violated", t, f"unmet: {bad}"))
            continue
        # 3-valued effect check: compare on atoms observable (non-U) in both pre and post states
        adds = set(rule.ground_add(t.args))
        dels = set(rule.ground_del(t.args))
        pred_rel = (set(t.s.relations) - dels) | adds
        ignore = t.s.unknown | t.s_next.unknown
        miss = sorted((set(t.s_next.relations) - pred_rel) - ignore)
        extra = sorted((pred_rel - set(t.s_next.relations)) - ignore)
        if not miss and not extra:
            ok += 1
        else:
            cex.append(Counterexample("wrong_effect", t, f"missing={miss} extra={extra}"))
    return ReplayReport(len(data), ok, cex)


def check_invariants(state: SymbolicState, invariants: Sequence[Invariant]) -> List[str]:
    return [r for inv in invariants if (r := inv(state))]


def one_held_at_most(state: SymbolicState) -> str:
    held = [a for a in state.relations if a[0] == "holding"]
    return f"multiple held: {held}" if len(held) > 1 else ""


def held_not_on(state: SymbolicState) -> str:
    for a in state.relations:
        if a[0] == "holding" and any(b[0] == "on" and b[1] == a[1] for b in state.relations):
            return f"{a[1]} is both held and on something"
    return ""
