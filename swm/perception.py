"""Simulated perception pipelines (DESIGN §4.3): how much does a perception harness help?

All three pipelines see the same oracle demos; they differ in WHEN they perceive, WHAT
they look at, and WHO answers each predicate. Error rates are *assumed profiles*
parameterised by a base rate r (not measured numbers) — the point is the comparison.

  A  per_frame : perceive every frame of the whole scene; every predicate answered by
                 the VLM. The transition boundary frames are mid-contact (rate 2r);
                 no tracker, so look-alike objects get confused (rate r).
  B  event     : perceive only stable keyframes before/after each action, and only the
                 task-relevant objects (goal objects ∪ action parameters ∪ contacts);
                 a tracker keeps object identity. Every predicate still from the VLM (rate r).
  C  harness   : B + layered answering — proprio predicates exact, geometric predicates
                 from 3D boxes (rate r/4), semantic predicates from the VLM with 3-vote
                 majority (wrong ≈ r², disagreement → U ≈ 3r) — plus the inertia axiom:
                 after an action only atoms touching the acted-on objects are re-perceived.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from itertools import permutations
from typing import Dict, Iterable, List, Sequence, Set, Tuple

from .state import Atom, SymbolicState
from .verify import Transition

CATEGORY = {"holding": "proprio", "handempty": "proprio",
            "on": "geometric", "in": "geometric", "clear": "geometric",
            "open": "vlm", "closed": "vlm"}
ARITY = {"holding": 1, "handempty": 0, "on": 2, "in": 2, "clear": 1, "open": 1, "closed": 1}


@dataclass
class Rates:
    miss: float
    unknown: float
    halluc: float


def groundings(objs: Sequence[str], preds: Iterable[str]) -> int:
    n = 0
    for p in preds:
        k = ARITY.get(p, 1)
        n += 1 if k == 0 else len(list(permutations(objs, k)))
    return n


def _noisy(true: SymbolicState, objs: Set[str], rates: Dict[str, Rates], rng: random.Random,
           static_preds: Set[str], confuse: Dict[str, str] = None, p_confuse: float = 0.0) -> SymbolicState:
    """Perceive `true` restricted to `objs` (atoms mentioning other objects are not reported)."""
    out_t, out_u = set(), set()
    for a in sorted(true.relations):
        if any(o not in objs for o in a[1:]):
            continue
        if a[0] in static_preds:
            out_t.add(a)
            continue
        if confuse and p_confuse and any(o in confuse for o in a[1:]) and rng.random() < p_confuse:
            a = (a[0],) + tuple(confuse.get(o, o) for o in a[1:])
        r = rates[CATEGORY.get(a[0], "vlm")]
        x = rng.random()
        if x < r.miss:
            continue
        if x < r.miss + r.unknown:
            out_u.add(a)
        else:
            out_t.add(a)
    # hallucinations: proportional to how many dynamic atoms of each category were looked at
    ol = sorted(objs)
    for p, k in ARITY.items():
        r = rates[CATEGORY[p]]
        if r.halluc <= 0:
            continue
        cands = [(p,)] if k == 0 else [(p,) + t for t in permutations(ol, k)]
        if not cands:
            continue
        n_true = sum(1 for a in true.relations if a[0] == p)
        for _ in range(max(1, n_true)):
            if rng.random() < r.halluc:
                h = rng.choice(cands)
                if h not in true.relations:
                    out_t.add(h)
    return SymbolicState(frozenset(out_t), frozenset(out_u))


def _neighbors(s: SymbolicState, objs: Set[str]) -> Set[str]:
    out = set(objs)
    for a in s.relations:
        if len(a) == 3 and (a[1] in objs or a[2] in objs):
            out.update(a[1:])
    return out


def simulate(demos: Sequence[Tuple[Sequence[Transition], Sequence[str]]], mode: str, r: float, seed: int,
             static_preds: Set[str], constants: Iterable[str] = (), confusable: Dict[str, str] = None,
             frames_per_action: int = 30) -> Tuple[List[Transition], dict]:
    """demos: [(transitions, goal_objects)]. Returns perceived transitions + cost/quality stats."""
    rng = random.Random(seed)
    constants = set(constants)
    dyn_preds = list(ARITY)
    vlm_preds = [p for p in dyn_preds if CATEGORY[p] == "vlm"]
    out: List[Transition] = []
    calls = spurious = unk = total_atoms = 0
    for trs, goal_objs in demos:
        if not trs:
            continue
        states = [trs[0].s] + [t.s_next for t in trs]
        all_objs = set().union(*(s.objects() for s in states))
        if mode == "per_frame":
            R = {"proprio": Rates(2 * r, 0, 2 * r), "geometric": Rates(2 * r, 0, 2 * r), "vlm": Rates(2 * r, 0, 2 * r)}
            Rmid = {k: Rates(r, 0, r) for k in R}
            perceived = [_noisy(s, all_objs, R, rng, static_preds, confusable, r) for s in states]
            # frames between events: the true state is constant, every frame is re-perceived
            for s in states[:-1]:
                prev = None
                for _ in range(frames_per_action):
                    cur = _noisy(s, all_objs, Rmid, rng, static_preds, confusable, r)
                    if prev is not None and cur.relations != prev.relations:
                        spurious += 1
                    prev = cur
            n_frames = len(trs) * frames_per_action + 1
            calls += n_frames * groundings(sorted(all_objs), dyn_preds)
        else:
            rel = set(goal_objs) | constants
            for t in trs:
                rel |= set(t.args)
            rel = _neighbors(states[0], rel) | rel
            if mode == "event":
                R = {k: Rates(r, r, r) for k in ("proprio", "geometric", "vlm")}
                perceived = [_noisy(s, rel, R, rng, static_preds) for s in states]
                calls += len(states) * groundings(sorted(rel), dyn_preds)
            elif mode == "harness":
                R = {"proprio": Rates(0, 0, 0), "geometric": Rates(r / 4, r / 4, r / 4),
                     "vlm": Rates(r * r, min(0.9, 3 * r), r * r)}
                perceived = [_noisy(states[0], rel, R, rng, static_preds)]
                calls += 3 * groundings(sorted(rel), vlm_preds)
                for i, t in enumerate(trs):
                    touched = _neighbors(states[i], set(t.args)) | _neighbors(states[i + 1], set(t.args))
                    fresh = _noisy(states[i + 1], rel & touched | (touched & constants), R, rng, static_preds)
                    prev = perceived[-1]
                    keep_t = {a for a in prev.relations if not any(o in touched for o in a[1:]) and len(a) > 1}
                    keep_u = {a for a in prev.unknown if not any(o in touched for o in a[1:]) and len(a) > 1}
                    perceived.append(SymbolicState(frozenset(keep_t | fresh.relations), frozenset(keep_u | fresh.unknown)))
                    calls += 3 * groundings(sorted(rel & touched), vlm_preds)
            else:
                raise ValueError(mode)
        for i, t in enumerate(trs):
            out.append(Transition(perceived[i], t.action, t.args, perceived[i + 1], t.success))
        for p in perceived:
            unk += len(p.unknown)
            total_atoms += len(p.relations) + len(p.unknown)
    return out, {"vlm_calls": calls, "spurious_changes": spurious,
                 "unknown_frac": round(unk / total_atoms, 3) if total_atoms else 0.0}
