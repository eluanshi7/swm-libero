"""Symbolic verification of a rule set ("DSL lint", DESIGN §5.6).

Cheap static checks that run before any data is touched — the symbolic half of
"propose → verify symbolically → verify against data":

  arity        literal arity disagrees with the predicate registry
  unknown_pred literal uses a predicate missing from the registry
  self_contra  a precondition requires both p and not p
  add_del      the same literal is both added and deleted
  noop_effect  an added literal is already required true (or a deleted one required false)
  no_effect    the operator changes nothing
  unproducible a primary precondition / goal predicate that no operator ever adds (static and
               derived predicates are exempt: they come from the scene or are recomputed)
               (it can only come from the initial state — fine for some, suspicious for others)
  derived_eff  an operator lists a derived predicate as an effect (derived ones are recomputed)
"""
from __future__ import annotations

from typing import Iterable, List, Optional

from .predicates import PredicateRegistry
from .rules import Rule


def lint(rules: Iterable[Rule], registry: Optional[PredicateRegistry] = None,
         goal_preds: Iterable[str] = ()) -> List[dict]:
    rules = list(rules)
    issues: List[dict] = []

    def rid(r: Rule) -> str:
        return f"{r.name}({', '.join(r.param_types or r.params)})"

    def pos(lits):
        return {tuple(l) for l in lits if l[0] != "not"}

    def neg(lits):
        return {tuple(l[1:]) for l in lits if l[0] == "not"}

    produced = {tuple(l)[0] for r in rules for l in r.add}
    for r in rules:
        for lit in list(r.pre) + list(r.add) + list(r.delete):
            atom = tuple(lit[1:]) if lit[0] == "not" else tuple(lit)
            for tok in atom[1:]:
                if tok.startswith("?") and tok not in r.params:
                    issues.append({"rule": rid(r), "kind": "unbound_var",
                                   "msg": f"variable {tok} in {atom} not in params {r.params}"})
            if registry is not None:
                err = registry.check_atom(atom)
                if err and err.startswith("unknown"):
                    issues.append({"rule": rid(r), "kind": "unknown_pred", "msg": err})
                elif err:
                    issues.append({"rule": rid(r), "kind": "arity", "msg": err})
        P, N = pos(r.pre), neg(r.pre)
        A, D = {tuple(l) for l in r.add}, {tuple(l) for l in r.delete}
        for a in sorted(P & N):
            issues.append({"rule": rid(r), "kind": "self_contra", "msg": f"pre requires {a} and not {a}"})
        for a in sorted(A & D):
            issues.append({"rule": rid(r), "kind": "add_del", "msg": f"{a} is both added and deleted"})
        for a in sorted(A & P):
            issues.append({"rule": rid(r), "kind": "noop_effect", "msg": f"adds {a} which the pre already requires"})
        for a in sorted(D & N):
            issues.append({"rule": rid(r), "kind": "noop_effect", "msg": f"deletes {a} which the pre requires false"})
        if not A and not D:
            issues.append({"rule": rid(r), "kind": "no_effect", "msg": "operator changes nothing"})
        if registry is not None:
            for a in sorted(A | D):
                if registry.kind_of(a[0]) == "derived":
                    issues.append({"rule": rid(r), "kind": "derived_eff",
                                   "msg": f"{a[0]} is derived; recompute it, do not learn it as an effect"})
                elif registry.kind_of(a[0]) == "static":
                    issues.append({"rule": rid(r), "kind": "static_eff",
                                   "msg": f"{a[0]} is static; operators must not modify static affordances"})
        for a in sorted(P):
            # static facts come from the scene; derived ones are recomputed (axioms / geometry), so
            # "no operator adds it" is expected for both and not a gap
            recomputed = registry is not None and registry.kind_of(a[0]) in ("static", "derived")
            if a[0] not in produced and not recomputed:
                issues.append({"rule": rid(r), "kind": "unproducible",
                               "msg": f"pre {a[0]} is never produced by any operator (only from the initial state)"})
    for g in goal_preds:
        if g not in produced:
            issues.append({"rule": "GOAL", "kind": "unproducible", "msg": f"goal predicate {g} is never produced"})
    errors = {"arity", "unknown_pred", "unbound_var", "self_contra", "add_del", "derived_eff", "static_eff"}
    for i in issues:
        i["severity"] = "error" if i["kind"] in errors else "warning"
    return issues
