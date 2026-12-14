"""Execution labels → perception supervision (DESIGN §8.1).

A successful execution of an operator whose rule has been verified implies:
  every precondition held in the keyframe before,  every add-effect holds after,
  every delete-effect is false after.
These are free predicate labels — no oracle needed. They can (a) repair the perceived
state graphs directly (here) and (b) become fine-tuning data for the perception model.
Rules and perception then bootstrap each other: better states → better rules → more labels.

Labels are only as good as the rules; we therefore use rules induced with the tolerant
intersection and report label accuracy against the oracle where one exists.
"""
from __future__ import annotations

from collections import Counter
from typing import List, Optional, Sequence, Tuple

from .rules import RuleSet
from .state import SymbolicState
from .verify import Transition


def _apply(s: SymbolicState, true: set, false: set) -> SymbolicState:
    rel = (set(s.relations) | true) - false
    unk = set(s.unknown) - true - false
    return SymbolicState(frozenset(rel), frozenset(unk))


def relabel(demos: Sequence[Sequence[Transition]], rules: RuleSet,
            oracle: Optional[Sequence[Sequence[Transition]]] = None,
            policy: str = "override") -> Tuple[List[List[Transition]], dict]:
    """Repair perceived demos with execution labels. `demos` are per-demo transition lists.

    policy="override": every label overwrites the perceived value.
    policy="gated":    labels fill U freely; overturning a perceived (known) value needs two
                       independent sources (e.g. previous operator's effect AND next operator's
                       precondition) — rules are imperfect, so labels need a gate too.
    """
    out: List[List[Transition]] = []
    n_labels = n_correct = n_changed = n_conflict = 0
    per_pred: Counter = Counter()
    for di, trs in enumerate(demos):
        if not trs:
            out.append([])
            continue
        states = [trs[0].s] + [t.s_next for t in trs]
        want_t = [Counter() for _ in states]
        want_f = [Counter() for _ in states]
        for i, t in enumerate(trs):
            r = rules.match(t.action, t.args)
            if r is None or not t.success:
                continue
            for positive, atom in r.ground_pre(t.args):
                (want_t if positive else want_f)[i][atom] += 1
            for atom in r.ground_add(t.args):
                want_t[i + 1][atom] += 1
            for atom in r.ground_del(t.args):
                want_f[i + 1][atom] += 1
        new_states = []
        for k, s in enumerate(states):
            conflict = set(want_t[k]) & set(want_f[k])
            n_conflict += len(conflict)
            T, F = set(want_t[k]) - conflict, set(want_f[k]) - conflict
            if policy == "gated":
                agrees = lambda a, val: (a in s.unknown) or ((a in s.relations) == val)
                T = {a for a in T if agrees(a, True) or want_t[k][a] >= 2}
                F = {a for a in F if agrees(a, False) or want_f[k][a] >= 2}
            truth = None
            if oracle is not None:
                o = oracle[di]
                truth = (o[0].s if k == 0 else o[k - 1].s_next).relations
            for a in T | F:
                n_labels += 1
                per_pred[a[0]] += 1
                if truth is not None and ((a in truth) == (a in T)):
                    n_correct += 1
                if (a in T) != (a in s.relations) or a in s.unknown:
                    n_changed += 1
            new_states.append(_apply(s, T, F))
        out.append([Transition(new_states[i], t.action, t.args, new_states[i + 1], t.success)
                    for i, t in enumerate(trs)])
    stats = {"labels": n_labels, "changed": n_changed, "conflicts": n_conflict,
             "label_acc": round(n_correct / n_labels, 4) if (oracle is not None and n_labels) else None,
             "per_pred": dict(per_pred)}
    return out, stats


def perception_error(perceived: Sequence[Sequence[Transition]], oracle: Sequence[Sequence[Transition]],
                     static_preds=frozenset()) -> dict:
    """Atom-level error of perceived keyframes vs oracle, over the objects each keyframe looked at."""
    wrong = unk = total = 0
    for p_trs, o_trs in zip(perceived, oracle):
        if not p_trs:
            continue
        ps = [p_trs[0].s] + [t.s_next for t in p_trs]
        os_ = [o_trs[0].s] + [t.s_next for t in o_trs]
        for p, o in zip(ps, os_):
            objs = p.objects()
            truth = {a for a in o.relations if a[0] not in static_preds and all(x in objs for x in a[1:])}
            seen = {a for a in p.relations if a[0] not in static_preds}
            u = {a for a in p.unknown if a[0] not in static_preds}
            wrong += len((seen - truth) | (truth - seen - u))
            unk += len(u)
            total += len(truth | seen)
    return {"atom_error": round(wrong / total, 4) if total else 0.0, "unknown_rate": round(unk / total, 4) if total else 0.0}


def relevant_error(perceived: Sequence[Sequence[Transition]], oracle: Sequence[Sequence[Transition]],
                   reference: dict, type_of) -> dict:
    """Error restricted to decision-relevant atoms: the grounded literals of the reference rules
    (pre at the keyframe before, add/del at the keyframe after). Evaluation-only."""
    wrong = unk = total = 0
    for p_trs, o_trs in zip(perceived, oracle):
        for i, (pt, ot) in enumerate(zip(p_trs, o_trs)):
            key = (ot.action, tuple(type_of(a) for a in ot.args))
            if key not in reference:
                continue
            pre, add, dele = reference[key]
            env = {f"?{k}": a for k, a in enumerate(ot.args)}
            g = lambda lit: tuple(env.get(x, x) for x in lit)
            checks = [(pt.s, ot.s, g(l)) for l in pre] + [(pt.s_next, ot.s_next, g(l)) for l in add | dele]
            for ps, os_, atom in checks:
                total += 1
                if atom in ps.unknown:
                    unk += 1
                elif (atom in ps.relations) != (atom in os_.relations):
                    wrong += 1
    return {"rel_error": round(wrong / total, 4) if total else 0.0, "rel_unknown": round(unk / total, 4) if total else 0.0,
            "rel_atoms": total}
