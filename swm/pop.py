"""Partial-order plans from a linear trace (DESIGN §5.4, L4).

A demonstration is one linearization. Given the rules, each precondition of a step is
supported by a *causal link* from its latest achiever (or START = initial state).
A step k that deletes p *threatens* link (i --p--> j); in a valid trace k lies outside
(i, j), which yields an ordering constraint k ≺ i (demotion) or j ≺ k (promotion).
Every other precedence in the trace is incidental.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from .rules import RuleSet
from .state import Atom, SymbolicState

START, GOAL = "START", "GOAL"


@dataclass
class POP:
    steps: List[Tuple[str, tuple]]
    causal: List[Tuple[int, Atom, int]] = field(default_factory=list)   # (i, p, j); START=-1, GOAL=n
    threats: List[dict] = field(default_factory=list)                   # {k, p, link:(i,j), order:(a,b)}
    order: Set[Tuple[int, int]] = field(default_factory=set)

    @property
    def n(self) -> int:
        return len(self.steps)

    def closure(self) -> Set[Tuple[int, int]]:
        nodes = list(range(-1, self.n + 1))
        reach = {a: {b for (x, b) in self.order if x == a} for a in nodes}
        changed = True
        while changed:
            changed = False
            for a in nodes:
                new = set().union(*(reach[b] for b in reach[a])) if reach[a] else set()
                if not new <= reach[a]:
                    reach[a] |= new
                    changed = True
        return {(a, b) for a in nodes for b in reach[a]}

    def reduced(self) -> Set[Tuple[int, int]]:
        """Transitive reduction of the ordering constraints."""
        clo = self.closure()
        red = set()
        for (a, b) in self.order:
            if not any((a, c) in clo and (c, b) in clo for c in range(-1, self.n + 1) if c not in (a, b)):
                red.add((a, b))
        return red

    def unordered_pairs(self) -> List[Tuple[int, int]]:
        clo = self.closure()
        return [(a, b) for a in range(self.n) for b in range(a + 1, self.n)
                if (a, b) not in clo and (b, a) not in clo]

    def to_json(self) -> dict:
        n = self.n
        name = lambda i: START if i == -1 else (GOAL if i == n else i)
        red = self.reduced()
        edges: Dict[Tuple[int, int], dict] = {}
        for (i, p, j) in self.causal:
            e = edges.setdefault((i, j), {"src": name(i), "dst": name(j), "causal": [], "threat": []})
            e["causal"].append(list(p))
        for t in self.threats:
            a, b = t["order"]
            e = edges.setdefault((a, b), {"src": name(a), "dst": name(b), "causal": [], "threat": []})
            e["threat"].append({"by": t["k"], "p": list(t["p"]), "link": [name(x) for x in t["link"]]})
        for (a, b), e in edges.items():
            e["essential"] = (a, b) in red
        return {
            "steps": [{"i": i, "action": a, "args": list(args)} for i, (a, args) in enumerate(self.steps)],
            "edges": list(edges.values()),
            "unordered": [list(p) for p in self.unordered_pairs()],
        }


def build_pop(rules: RuleSet, init: SymbolicState, plan: Sequence[Tuple[str, tuple]],
              goal: Iterable[Atom] = ()) -> POP:
    pop = POP(list(plan))
    n = len(plan)
    adds: List[Set[Atom]] = []
    dels: List[Set[Atom]] = []
    pres: List[List[Atom]] = []
    s = init
    for a, args in plan:
        r = rules.match(a, args)
        if r is None or r.violated_pre(s, args):
            raise ValueError(f"step {a}{args} not executable under the rules")
        pres.append([atom for pos, atom in r.ground_pre(args) if pos])
        adds.append(set(r.ground_add(args)))
        dels.append(set(r.ground_del(args)))
        s = r.apply(s, args)

    def achiever(p: Atom, j: int) -> int:
        for i in range(j - 1, -1, -1):
            if p in adds[i]:
                return i
        return -1

    consumers = [(j, p) for j in range(n) for p in pres[j]] + [(n, g) for g in goal]
    for j, p in consumers:
        i = achiever(p, j)
        pop.causal.append((i, p, j))
        pop.order.add((i, j))
        for k in range(n):
            if k in (i, j) or p not in dels[k]:
                continue
            if k < i:
                o = (k, i)
            elif k > j:
                o = (j, k)
            else:
                continue  # inside the link: impossible in a valid trace unless re-achieved
            pop.threats.append({"k": k, "p": p, "link": (i, j), "order": o})
            pop.order.add(o)
    for j in range(n):
        pop.order.add((-1, j))
        pop.order.add((j, n))
    return pop


def order_across_demos(plans: Sequence[Sequence[Tuple[str, tuple]]]) -> List[dict]:
    """For steps shared by all demos, report whether their relative order is fixed or varies."""
    keyed = [[(a, tuple(args)) for a, args in p] for p in plans]
    common = [s for s in keyed[0] if all(s in p for p in keyed[1:])] if keyed else []
    out = []
    for x in range(len(common)):
        for y in range(x + 1, len(common)):
            a, b = common[x], common[y]
            rel = {("<" if p.index(a) < p.index(b) else ">") for p in keyed}
            out.append({"a": [a[0], list(a[1])], "b": [b[0], list(b[1])],
                        "relation": "fixed" if len(rel) == 1 else "varies",
                        "orders": sorted(rel)})
    return out
