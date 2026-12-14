"""Transition systems (DESIGN §3.1, §6).

* Model graph  — LTS induced by the rules, expanded on demand (BFS) from an initial state.
* Observed graph — LTS assembled from recorded transitions.
* Algorithms   — shortest plan (reachability), invariants, backward reachability
                 (the *recoverable region*: states from which the goal is still reachable),
                 and model/observation comparison (observed ⊆ model).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from itertools import permutations
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from .rules import RuleSet
from .state import Atom, SymbolicState
from .verify import Transition

Edge = Tuple[int, str, tuple, int]  # (src, action, args, dst)
Invariant = Callable[[SymbolicState], str]


def ground_actions(rules: RuleSet, objects: Sequence[str]) -> List[Tuple[str, tuple]]:
    seen, out = set(), []
    for r in rules.all_rules():
        for args in permutations(objects, len(r.params)):
            if r.matches_types(args, rules.type_of, getattr(rules, "is_a", None)) and (r.name, args) not in seen:
                seen.add((r.name, args))
                out.append((r.name, args))
    return out


@dataclass
class TransitionSystem:
    states: List[SymbolicState] = field(default_factory=list)
    edges: List[Edge] = field(default_factory=list)
    init: int = 0
    truncated: bool = False
    violations: Dict[int, List[str]] = field(default_factory=dict)
    _index: Dict[tuple, int] = field(default_factory=dict)

    def add_state(self, s: SymbolicState) -> Tuple[int, bool]:
        k = s.key()
        if k in self._index:
            return self._index[k], False
        self._index[k] = len(self.states)
        self.states.append(s)
        return self._index[k], True

    def find(self, s: SymbolicState) -> Optional[int]:
        return self._index.get(s.key())

    def out_edges(self) -> Dict[int, List[int]]:
        adj: Dict[int, List[int]] = {}
        for ei, (u, _, _, _) in enumerate(self.edges):
            adj.setdefault(u, []).append(ei)
        return adj


def explore(rules: RuleSet, init: SymbolicState, objects: Sequence[str],
            max_states: int = 5000, invariants: Sequence[Invariant] = ()) -> TransitionSystem:
    """Explicit-state BFS expansion of the model-induced LTS."""
    ts = TransitionSystem()
    ts.init, _ = ts.add_state(init)
    acts = ground_actions(rules, objects)
    q = deque([ts.init])
    while q:
        u = q.popleft()
        s = ts.states[u]
        bad = [r for inv in invariants if (r := inv(s))]
        if bad:
            ts.violations[u] = bad
        for a, args in acts:
            nxt = rules.step(s, a, args)
            if nxt is None:
                continue
            if len(ts.states) >= max_states and nxt.key() not in ts._index:
                ts.truncated = True
                continue
            v, new = ts.add_state(nxt)
            ts.edges.append((u, a, args, v))
            if new:
                q.append(v)
    return ts


def goal_states(ts: TransitionSystem, goal: Iterable[Atom]) -> Set[int]:
    goal = list(goal)
    return {i for i, s in enumerate(ts.states) if all(s.holds(g) for g in goal)}


class TruncatedError(RuntimeError):
    """Reachability answers on a truncated graph are not sound: 'no plan' may just mean 'not explored'."""


def _require_complete(ts: TransitionSystem, allow_partial: bool) -> None:
    if ts.truncated and not allow_partial:
        raise TruncatedError(f"transition system truncated at {len(ts.states)} states; "
                             "increase max_states or pass allow_partial=True")


def shortest_plan(ts: TransitionSystem, goal: Iterable[Atom], start: Optional[int] = None,
                  allow_partial: bool = False) -> Optional[List[int]]:
    """Edge indices of a shortest path from `start` (default init) to any goal state.

    Raises TruncatedError on a truncated graph unless allow_partial=True (then None only means
    "not found in the explored part")."""
    _require_complete(ts, allow_partial)
    goals = goal_states(ts, goal)
    start = ts.init if start is None else start
    if start in goals:
        return []
    adj = ts.out_edges()
    prev: Dict[int, int] = {start: -1}
    q = deque([start])
    while q:
        u = q.popleft()
        for ei in adj.get(u, []):
            v = ts.edges[ei][3]
            if v in prev:
                continue
            prev[v] = ei
            if v in goals:
                path = []
                while v != start:
                    ei = prev[v]
                    path.append(ei)
                    v = ts.edges[ei][0]
                return path[::-1]
            q.append(v)
    return None


def recoverable(ts: TransitionSystem, goal: Iterable[Atom], allow_partial: bool = False) -> Set[int]:
    """Backward reachability: all states from which some goal state is reachable.

    On a truncated graph this is an under-approximation; raises TruncatedError unless allow_partial=True."""
    _require_complete(ts, allow_partial)
    rev: Dict[int, List[int]] = {}
    for u, _, _, v in ts.edges:
        rev.setdefault(v, []).append(u)
    seen = set(goal_states(ts, goal))
    q = deque(seen)
    while q:
        v = q.popleft()
        for u in rev.get(v, []):
            if u not in seen:
                seen.add(u)
                q.append(u)
    return seen


def plan_actions(ts: TransitionSystem, path: Sequence[int]) -> List[Tuple[str, tuple]]:
    return [(ts.edges[e][1], ts.edges[e][2]) for e in path]


@dataclass
class Comparison:
    verified: Set[int]                  # model edges also observed
    unverified: Set[int]                # model edges never observed (exploration targets)
    counterexamples: List[dict]         # observed successful edges the model cannot reproduce
    failed_attempts: List[dict]         # observed failures (interventions) from model states


def compare(ts: TransitionSystem, data: Sequence[Transition]) -> Comparison:
    """Observed graph vs model graph on the states the model reaches."""
    edge_index = {(u, a, args): (ei, v) for ei, (u, a, args, v) in enumerate(ts.edges)}
    verified: Set[int] = set()
    cex, fails = [], []
    for ti, t in enumerate(data):
        u = ts.find(t.s)
        if u is None:
            continue
        hit = edge_index.get((u, t.action, t.args))
        if not t.success:
            fails.append({"t": ti, "src": u, "action": t.action, "args": list(t.args),
                          "model_says": "applicable" if hit else "inapplicable"})
            continue
        if hit and ts.states[hit[1]].key() == t.s_next.key():
            verified.add(hit[0])
        else:
            cex.append({"t": ti, "src": u, "action": t.action, "args": list(t.args),
                        "observed": t.s_next.to_json()["true"],
                        "model_dst": hit[1] if hit else None})
    unverified = set(range(len(ts.edges))) - verified
    return Comparison(verified, unverified, cex, fails)
