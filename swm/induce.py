"""Rule induction from transitions (DESIGN §5).

Per (action, parameter-type signature):
  * Preconditions — intersection of lifted pre-states over *successful* executions.
    This is an upper bound of the true preconditions (Safe Action Model learning):
    it may contain spurious literals (always true by coincidence) but never misses one.
  * Necessity — a failed attempt whose lifted pre-state lacks exactly one candidate
    literal is a clean intervention do(¬p) ⇒ failure, so p is marked `necessary`.
    Literals present in some but not all successful pre-states are `eliminated`.
  * Effects — lifted (S'−S) / (S−S'), intersected over instances; literals present only
    in some instances are reported as `conflicts` (conditional effect / operator variant).

Noise tolerance (for VLM perception): with `min_support=τ < 1` a literal is kept when
true/(true+false) ≥ τ, and with `unknown_refutes=False` atoms perceived as U count neither
for nor against. `min_support=1, unknown_refutes=True` is the plain intersection.

Lifting maps each action argument to ?0, ?1, ...; atoms mentioning objects that are
neither arguments nor declared constants cannot be lifted and are reported as
`unexplained` effects (a hint that a parameter or predicate is missing).
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from .predicates import PredicateRegistry
from .rules import Rule
from .state import Atom
from .verify import Transition

Lit = Tuple[str, ...]


@dataclass
class LitStat:
    lit: Lit
    count: int              # successful instances in which the literal held
    status: str             # necessary | candidate | static | eliminated
    evidence: List[int] = field(default_factory=list)  # transition indices supporting the status
    unknown: int = 0        # successful instances where the literal was perceived as U
    false: int = 0          # successful instances where it was observed false (refutations)

    def to_json(self) -> dict:
        return {"lit": list(self.lit), "count": self.count, "status": self.status, "evidence": self.evidence,
                "unknown": self.unknown, "false": self.false}


@dataclass
class InducedRule:
    action: str
    param_types: Tuple[str, ...]
    n_success: int
    n_fail: int
    pre: List[LitStat]
    eliminated: List[LitStat]
    add: List[Lit]
    delete: List[Lit]
    conflicts: List[dict]
    unexplained_effects: List[dict]
    unexplained_failures: List[int]   # failures with every candidate precondition satisfied
    evidence: List[int]

    @property
    def params(self) -> List[str]:
        return [f"?{i}" for i in range(len(self.param_types))]

    def to_rule(self) -> Rule:
        return Rule(self.action, self.params,
                    pre=[list(s.lit) for s in self.pre],
                    add=[list(l) for l in self.add],
                    delete=[list(l) for l in self.delete],
                    param_types=list(self.param_types))

    def to_json(self) -> dict:
        return {
            "action": self.action, "params": self.params, "param_types": list(self.param_types),
            "n_success": self.n_success, "n_fail": self.n_fail,
            "pre": [s.to_json() for s in self.pre],
            "eliminated": [s.to_json() for s in self.eliminated],
            "add": [list(l) for l in self.add], "del": [list(l) for l in self.delete],
            "conflicts": self.conflicts, "unexplained_effects": self.unexplained_effects,
            "unexplained_failures": self.unexplained_failures, "evidence": self.evidence,
        }


def _lift(atom: Atom, binding: Dict[str, str], constants: Iterable[str]) -> Optional[Lit]:
    out = [atom[0]]
    for a in atom[1:]:
        if a in binding:
            out.append(binding[a])
        elif a in constants:
            out.append(a)
        else:
            return None
    return tuple(out)


def _lift_set(atoms: Iterable[Atom], binding, constants) -> Tuple[set, set]:
    lifted, rest = set(), set()
    for a in atoms:
        l = _lift(a, binding, constants)
        (lifted.add(l) if l is not None else rest.add(a))
    return lifted, rest


def induce(transitions: Sequence[Transition],
           type_of: Callable[[str], str] = lambda o: "obj",
           constants: Iterable[str] = (),
           registry: Optional[PredicateRegistry] = None,
           max_eliminated: int = 12,
           min_support: float = 1.0,
           unknown_refutes: bool = True) -> List[InducedRule]:
    constants = set(constants)
    groups: Dict[tuple, List[int]] = defaultdict(list)
    for i, t in enumerate(transitions):
        if len(set(t.args)) != len(t.args):
            continue  # non-injective binding; skip (not expected in our domains)
        groups[(t.action, tuple(type_of(a) for a in t.args))].append(i)

    out: List[InducedRule] = []
    for (action, ptypes), idxs in sorted(groups.items()):
        succ = [i for i in idxs if transitions[i].success]
        fail = [i for i in idxs if not transitions[i].success]
        if not succ:
            continue  # nothing ever worked: no rule (the model says "cannot")

        pre_count: Counter = Counter()
        unk_count: Counter = Counter()
        lifted_pre: Dict[int, set] = {}
        add_count: Counter = Counter()
        del_count: Counter = Counter()
        add_unk: Counter = Counter()
        del_unk: Counter = Counter()
        unexplained: List[dict] = []
        for i in succ:
            t = transitions[i]
            b = {a: f"?{k}" for k, a in enumerate(t.args)}
            lp, _ = _lift_set(t.s.relations, b, constants)
            lu, _ = _lift_set(t.s.unknown, b, constants)
            lu2, _ = _lift_set(t.s_next.unknown, b, constants)
            lifted_pre[i] = lp
            pre_count.update(lp)
            unk_count.update(lu - lp)
            added, removed = t.s.diff(t.s_next)
            la, ra = _lift_set(added, b, constants)
            ld, rd = _lift_set(removed, b, constants)
            # Fix U double-counting (swm/induce.py:L145-163): exclude atoms unknown in pre or post
            # from add/del true counts so true + unk <= n and false = n - true - unk >= 0.
            eff_u = lu | lu2
            la -= eff_u
            ld -= eff_u
            if registry is not None:
                la = {l for l in la if registry.kind_of(l[0]) not in ("derived", "static")}
                ld = {l for l in ld if registry.kind_of(l[0]) not in ("derived", "static")}
            add_count.update(la)
            del_count.update(ld)
            add_unk.update(eff_u)   # effect not decidable when either side is U
            del_unk.update(eff_u)
            for a in sorted(ra):
                unexplained.append({"t": i, "kind": "add", "atom": list(a)})
            for a in sorted(rd):
                unexplained.append({"t": i, "kind": "del", "atom": list(a)})

        n = len(succ)

        def support(true: int, unk: int) -> Tuple[float, int, int]:
            u = 0 if unknown_refutes else unk
            false = max(0, n - true - u)
            known = true + false
            return (true / known if known else 0.0), u, false

        stats = {l: support(c, unk_count[l]) for l, c in pre_count.items()}
        eps = 1e-9
        always = sorted(l for l, (sup, _, _) in stats.items() if sup >= min_support - eps)

        # Necessity via single-literal interventions in failed attempts.
        necessary_ev: Dict[Lit, List[int]] = defaultdict(list)
        unexplained_fail: List[int] = []
        for i in fail:
            t = transitions[i]
            b = {a: f"?{k}" for k, a in enumerate(t.args)}
            lf, _ = _lift_set(t.s.relations, b, constants)
            lfu, _ = _lift_set(t.s.unknown, b, constants)
            missing = [l for l in always if l not in lf]
            if len(missing) == 1 and (unknown_refutes or missing[0] not in lfu):
                necessary_ev[missing[0]].append(i)
            elif not missing:
                unexplained_fail.append(i)

        pre: List[LitStat] = []
        for l in always:
            _, u, f = stats[l]
            if l in necessary_ev:
                status, ev = "necessary", necessary_ev[l]
            elif registry is not None and registry.kind_of(l[0]) == "static":
                status, ev = "static", []
            else:
                status, ev = "candidate", []
            pre.append(LitStat(l, pre_count[l], status, ev, u, f))

        partial = sorted(((pre_count[l], l) for l, (sup, _, _) in stats.items() if sup < min_support - eps),
                         key=lambda x: (-x[0], x[1]))
        eliminated = []
        for c, l in partial[:max_eliminated]:
            ev = [i for i in succ if l not in lifted_pre[i]][:5]  # successes WITHOUT l refute necessity
            _, u, f = stats[l]
            eliminated.append(LitStat(l, c, "eliminated", ev, u, f))

        def keep_eff(cnt: Counter, unk: Counter) -> List[Lit]:
            return sorted(l for l, c in cnt.items() if support(c, unk[l])[0] >= min_support - eps)

        add = keep_eff(add_count, add_unk)
        dele = keep_eff(del_count, del_unk)
        conflicts = ([{"kind": "add", "lit": list(l), "count": c} for l, c in sorted(add_count.items()) if c < n and l not in add] +
                     [{"kind": "del", "lit": list(l), "count": c} for l, c in sorted(del_count.items()) if c < n and l not in dele])

        out.append(InducedRule(action, ptypes, n, len(fail), pre, eliminated, add, dele,
                               conflicts, unexplained[:20], unexplained_fail, succ[:50]))
    return out
