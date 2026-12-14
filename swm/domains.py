"""Ground-truth toy domains for the typical use cases (demo data generators).

Each domain is written as plain Python transition functions — deliberately independent
of swm.rules — so rules are *learned* from its data and checked, never copied.

  kitchen : put the bowl in the drawer and close it (resource threat on handempty;
            S1 may drop the bowl on the floor → irrecoverable dead end)
  basket  : put soup and sauce in the basket (item order varies across demos;
            spurious precondition on(basket, table) removed by an intervention)
  blocks  : wraps ToyTabletop (type-dependent operator variants: target = table vs block)
"""
from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass, field
from itertools import permutations
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from .state import Atom, SymbolicState
from .verify import Transition

StepFn = Callable[[Set[Atom], tuple], Optional[Set[Atom]]]


@dataclass
class Domain:
    name: str
    types: Dict[str, str]                      # object -> type
    actions: Dict[str, Tuple[Tuple[str, ...], StepFn]]
    constants: Tuple[str, ...] = ()
    exogenous: Set[str] = field(default_factory=set)   # S1 failure branches, not commanded

    def type_of(self, o: str) -> str:
        return self.types.get(o, "obj")

    @property
    def objects(self) -> List[str]:
        return list(self.types)

    def ground_actions(self, commanded_only: bool = False) -> List[Tuple[str, tuple]]:
        out = []
        for a, (ptypes, _) in self.actions.items():
            if commanded_only and a in self.exogenous:
                continue
            for args in permutations(self.objects, len(ptypes)):
                if all(self.type_of(o) in t.split("|") for o, t in zip(args, ptypes)):
                    out.append((a, args))
        return out

    def step(self, s: SymbolicState, a: str, args: tuple) -> Optional[SymbolicState]:
        r = self.actions[a][1](set(s.relations), args)
        return None if r is None else SymbolicState(frozenset(r))

    def attempt(self, s: SymbolicState, a: str, args: tuple) -> Transition:
        nxt = self.step(s, a, args)
        return Transition(s, a, args, nxt if nxt is not None else s, success=nxt is not None)

    def bfs_plan(self, init: SymbolicState, goal: Iterable[Atom],
                 rng: Optional[random.Random] = None) -> Optional[List[Tuple[str, tuple]]]:
        goal = list(goal)
        acts = self.ground_actions(commanded_only=True)
        if rng:
            rng.shuffle(acts)
        prev = {init.key(): None}
        q = deque([init])
        while q:
            s = q.popleft()
            if all(s.holds(g) for g in goal):
                plan = []
                k = s.key()
                while prev[k] is not None:
                    pk, a, args = prev[k]
                    plan.append((a, args))
                    k = pk
                return plan[::-1]
            for a, args in acts:
                n = self.step(s, a, args)
                if n is not None and n.key() not in prev:
                    prev[n.key()] = (s.key(), a, args)
                    q.append(n)
        return None

    def run(self, init: SymbolicState, plan: Sequence[Tuple[str, tuple]]) -> List[Transition]:
        out, s = [], init
        for a, args in plan:
            t = self.attempt(s, a, args)
            out.append(t)
            s = t.s_next
        return out

    def explore(self, init_fn: Callable[[random.Random], SymbolicState], n: int, seed: int = 0,
                p_any: float = 0.35, reset_every: int = 12) -> List[Transition]:
        """Random exploration: mostly applicable actions, sometimes arbitrary ones (interventions)."""
        rng = random.Random(seed)
        acts = self.ground_actions(commanded_only=True)
        out: List[Transition] = []
        s = init_fn(rng)
        while len(out) < n:
            if len(out) % reset_every == 0:
                s = init_fn(rng)
            ok = [(a, x) for a, x in acts if self.step(s, a, x) is not None]
            a, args = rng.choice(acts) if (rng.random() < p_any or not ok) else rng.choice(ok)
            t = self.attempt(s, a, args)
            out.append(t)
            s = t.s_next
        return out


# --------------------------------------------------------------------------- kitchen

def kitchen() -> Domain:
    def open_(s, a):
        (d,) = a
        if ("closed", d) in s and ("handempty",) in s:
            return (s - {("closed", d)}) | {("open", d)}

    def close(s, a):
        (d,) = a
        if ("open", d) in s and ("handempty",) in s:
            return (s - {("open", d)}) | {("closed", d)}

    def pick(s, a):
        x, src = a
        if ("on", x, src) in s and ("handempty",) in s and ("graspable", x) in s and ("reachable", src) in s:
            return (s - {("on", x, src), ("handempty",)}) | {("holding", x)}

    def place_on(s, a):
        x, dst = a
        if ("holding", x) in s and ("reachable", dst) in s:
            return (s - {("holding", x)}) | {("on", x, dst), ("handempty",)}

    def place_in(s, a):
        x, d = a
        if ("holding", x) in s and ("open", d) in s:
            return (s - {("holding", x)}) | {("in", x, d), ("handempty",)}

    def take_out(s, a):
        x, d = a
        if ("in", x, d) in s and ("open", d) in s and ("handempty",) in s:
            return (s - {("in", x, d), ("handempty",)}) | {("holding", x)}

    def drop(s, a):  # S1 failure branch: the bowl slips onto the floor
        (x,) = a
        if ("holding", x) in s:
            return (s - {("holding", x)}) | {("on", x, "floor"), ("handempty",)}

    return Domain(
        "kitchen",
        {"bowl": "item", "drawer": "drawer", "plate": "plate", "table": "table", "floor": "floor"},
        {"open": (("drawer",), open_), "close": (("drawer",), close),
         "pick": (("item", "table|plate|floor"), pick), "place_on": (("item", "table|plate"), place_on),
         "place_in": (("item", "drawer"), place_in), "take_out": (("item", "drawer"), take_out),
         "drop": (("item",), drop)},
        constants=("floor",), exogenous={"drop"})


KITCHEN_STATIC = [("graspable", "bowl"), ("reachable", "table"), ("reachable", "plate")]
KITCHEN_GOAL = [("in", "bowl", "drawer"), ("closed", "drawer")]


def kitchen_init(rng: Optional[random.Random] = None) -> SymbolicState:
    rng = rng or random.Random(0)
    where = rng.choice(["table", "plate"])
    door = rng.choice(["closed", "closed", "open"])
    return SymbolicState.of(("on", "bowl", where), (door, "drawer"), ("handempty",), *KITCHEN_STATIC)


# --------------------------------------------------------------------------- basket

def basket() -> Domain:
    def pick(s, a):
        x, src = a
        if ("on", x, src) in s and ("handempty",) in s:
            return (s - {("on", x, src), ("handempty",)}) | {("holding", x)}

    def place_in(s, a):
        x, b = a
        if ("holding", x) in s:
            return (s - {("holding", x)}) | {("in", x, b), ("handempty",)}

    def place_on(s, a):
        x, dst = a
        if ("holding", x) in s:
            return (s - {("holding", x)}) | {("on", x, dst), ("handempty",)}

    return Domain(
        "basket",
        {"soup": "item", "sauce": "item", "basket": "basket", "table": "table", "shelf": "shelf"},
        {"pick": (("item", "table|shelf"), pick), "place_in": (("item", "basket"), place_in),
         "place_on": (("item", "table|shelf"), place_on)},
        constants=("table", "shelf"))


BASKET_GOAL = [("in", "soup", "basket"), ("in", "sauce", "basket")]


def basket_init(basket_on: str = "table") -> SymbolicState:
    return SymbolicState.of(("on", "soup", "table"), ("on", "sauce", "table"),
                            ("on", "basket", basket_on), ("handempty",))


# --------------------------------------------------------------------------- blocks

def blocks(objects: Sequence[str] = ("a", "b", "c")) -> Domain:
    from .toy_env import ToyTabletop
    env = ToyTabletop(list(objects))

    def wrap(name):
        def f(s, a):
            st = SymbolicState(frozenset(s))
            n = env.step(st, name, a)
            return None if n is None else set(n.relations)
        return f

    types = {o: "block" for o in objects}
    types["table"] = "table"
    return Domain("blocks", types,
                  {"pick": (("block", "block|table"), wrap("pick")),
                   "place": (("block", "block|table"), wrap("place"))},
                  constants=())


# --------------------------------------------------------------------------- mini LIBERO (knowledge-base case)

def libero_mini() -> Domain:
    """Several LIBERO-style tasks sharing one operator vocabulary."""
    def open_(s, a):
        (d,) = a
        if ("closed", d) in s and ("handempty",) in s:
            return (s - {("closed", d)}) | {("open", d)}

    def close(s, a):
        (d,) = a
        if ("open", d) in s and ("handempty",) in s:
            return (s - {("open", d)}) | {("closed", d)}

    def pick(s, a):
        x, src = a
        if ("on", x, src) in s and ("handempty",) in s and ("graspable", x) in s and ("reachable", src) in s:
            return (s - {("on", x, src), ("handempty",)}) | {("holding", x)}

    def place_on(s, a):
        x, dst = a
        if ("holding", x) in s and ("reachable", dst) in s:
            return (s - {("holding", x)}) | {("on", x, dst), ("handempty",)}

    def place_in(s, a):
        x, c = a
        if ("holding", x) in s and (("open", c) in s or ("containable", c) in s):
            return (s - {("holding", x)}) | {("in", x, c), ("handempty",)}

    def take_out(s, a):
        x, d = a
        if ("in", x, d) in s and ("open", d) in s and ("handempty",) in s:
            return (s - {("in", x, d), ("handempty",)}) | {("holding", x)}

    return Domain(
        "libero_mini",
        {"bowl": "item", "mug": "item", "soup": "item", "plate": "plate", "drawer": "drawer",
         "basket": "basket", "table": "table",
         # distractors: present on the table, never manipulated (mug2 looks like mug)
         "mug2": "item", "banana": "item", "book": "item"},
        {"open": (("drawer",), open_), "close": (("drawer",), close),
         "pick": (("item", "table|plate"), pick), "place_on": (("item", "table|plate"), place_on),
         "place_in": (("item", "drawer|basket"), place_in), "take_out": (("item", "drawer"), take_out)},
        constants=("table",))


LIBERO_DISTRACTORS = ["mug2", "banana", "book"]
LIBERO_CONFUSABLE = {"mug": "mug2", "mug2": "mug"}
LIBERO_STATIC = [("graspable", "bowl"), ("graspable", "mug"), ("graspable", "soup"),
                 ("graspable", "mug2"), ("graspable", "banana"), ("graspable", "book"),
                 ("reachable", "table"), ("reachable", "plate"), ("containable", "basket")]

# Reference rules, used ONLY to score learned rules (never for learning).
LIBERO_REFERENCE = {
    ("open", ("drawer",)): ({("closed", "?0"), ("handempty",)}, {("open", "?0")}, {("closed", "?0")}),
    ("close", ("drawer",)): ({("open", "?0"), ("handempty",)}, {("closed", "?0")}, {("open", "?0")}),
    **{("pick", ("item", t)): ({("on", "?0", "?1"), ("handempty",), ("graspable", "?0"), ("reachable", "?1")},
                               {("holding", "?0")}, {("on", "?0", "?1"), ("handempty",)}) for t in ("table", "plate")},
    **{("place_on", ("item", t)): ({("holding", "?0"), ("reachable", "?1")},
                                   {("on", "?0", "?1"), ("handempty",)}, {("holding", "?0")}) for t in ("table", "plate")},
    ("place_in", ("item", "drawer")): ({("holding", "?0"), ("open", "?1")},
                                       {("in", "?0", "?1"), ("handempty",)}, {("holding", "?0")}),
    ("place_in", ("item", "basket")): ({("holding", "?0"), ("containable", "?1")},
                                       {("in", "?0", "?1"), ("handempty",)}, {("holding", "?0")}),
    ("take_out", ("item", "drawer")): ({("in", "?0", "?1"), ("open", "?1"), ("handempty",)},
                                       {("holding", "?0")}, {("in", "?0", "?1"), ("handempty",)}),
}


def _li_init(rng: random.Random, bowl=None, drawer=None, mug=None) -> SymbolicState:
    places = ["table", "plate"]
    atoms = [("on", "mug", mug or rng.choice(places)), ("on", "soup", "table"), ("on", "basket", "table"),
             ("handempty",), (drawer or rng.choice(["closed", "closed", "open"]), "drawer")]
    atoms.append(bowl if bowl else ("on", "bowl", rng.choice(places)))
    atoms += [("on", d, rng.choice(places)) for d in LIBERO_DISTRACTORS]
    return SymbolicState.of(*atoms, *LIBERO_STATIC)


LIBERO_TASKS = [
    {"id": "T1", "name": "碗放进抽屉并关上", "goal": [("in", "bowl", "drawer"), ("closed", "drawer")],
     "init": lambda rng: _li_init(rng, drawer="closed")},
    {"id": "T2", "name": "杯子放到盘子上", "goal": [("on", "mug", "plate")],
     "init": lambda rng: _li_init(rng, mug="table")},
    {"id": "T3", "name": "汤罐和杯子放进篮子", "goal": [("in", "soup", "basket"), ("in", "mug", "basket")],
     "init": lambda rng: _li_init(rng)},
    {"id": "T4", "name": "从抽屉取出碗放到盘子上", "goal": [("on", "bowl", "plate")],
     "init": lambda rng: _li_init(rng, bowl=("in", "bowl", "drawer"), drawer="closed")},
    {"id": "T5", "name": "把杯子从盘子移到桌上", "goal": [("on", "mug", "table")],
     "init": lambda rng: _li_init(rng, mug="plate")},
]


def libero_demo(D: Domain, task: dict, rng: random.Random, k: int = 0) -> Tuple[SymbolicState, List[Tuple[str, tuple]]]:
    """Expert plan for a task; multi-goal tasks alternate the subgoal order across demos (k)."""
    init = task["init"](rng)
    goals = list(task["goal"])
    if len(goals) == 2 and goals[0][0] == goals[1][0] == "in":
        order = goals if k % 2 == 0 else goals[::-1]
        plan, s = [], init
        for g in order:
            p = D.bfs_plan(s, [g] + [x for x in order if x != g and s.holds(x)], rng)
            plan += p
            for a, args in p:
                s = D.step(s, a, args)
        return init, plan
    return init, D.bfs_plan(init, goals, rng)
