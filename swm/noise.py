"""Perception-noise injection: simulate a VLM state-graph extractor on top of oracle states.

Per perceived keyframe (each distinct state object is perceived once, so consecutive
transitions share the same noisy observation):
  * miss          — a true dynamic atom is not reported (becomes False);
  * unknown       — a true dynamic atom is reported as U;
  * hallucinate   — a false atom of a dynamic predicate is reported as true.
Static (affordance) atoms come from type priors and are not perturbed.
"""
from __future__ import annotations

import random
from itertools import permutations
from typing import Dict, Iterable, List, Sequence

from .state import SymbolicState
from .verify import Transition


def _pool(states: Iterable[SymbolicState], static_preds: set) -> List[tuple]:
    arity: Dict[str, int] = {}
    objs = set()
    for s in states:
        for a in s.relations:
            if a[0] not in static_preds:
                arity[a[0]] = len(a) - 1
            objs.update(a[1:])
    objs = sorted(objs)
    pool = []
    for p, k in sorted(arity.items()):
        for args in permutations(objs, k):
            pool.append((p,) + args)
    return pool


def perceive(s: SymbolicState, rng: random.Random, rate: float, pool: Sequence[tuple],
             static_preds: set) -> SymbolicState:
    true, unk = set(), set()
    for a in sorted(s.relations):
        if a[0] in static_preds:
            true.add(a)
            continue
        r = rng.random()
        if r < rate:
            continue                      # missed
        elif r < 2 * rate:
            unk.add(a)                    # reported as unknown
        else:
            true.add(a)
    n_dyn = sum(1 for a in s.relations if a[0] not in static_preds)
    for _ in range(n_dyn):
        if rng.random() < rate and pool:
            h = rng.choice(pool)
            if h not in s.relations:
                true.add(h)               # hallucinated
    return SymbolicState(frozenset(true), frozenset(unk))


def perturb(data: Sequence[Transition], rate: float, seed: int = 0,
            static_preds: Iterable[str] = ()) -> List[Transition]:
    if rate <= 0:
        return list(data)
    static_preds = set(static_preds)
    rng = random.Random(seed)
    pool = _pool([t.s for t in data] + [t.s_next for t in data], static_preds)
    seen: Dict[int, SymbolicState] = {}

    def obs(s: SymbolicState) -> SymbolicState:
        if id(s) not in seen:
            seen[id(s)] = perceive(s, rng, rate, pool, static_preds)
        return seen[id(s)]

    return [Transition(obs(t.s), t.action, t.args, obs(t.s_next), t.success) for t in data]
