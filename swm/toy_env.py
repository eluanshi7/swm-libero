"""Ground-truth toy tabletop (pick / place / stack) used to generate data.

Deliberately independent of swm.rules so that rules can be *learned* and
checked against it rather than trivially matching.
"""
from __future__ import annotations

import random
from typing import List, Optional, Tuple

from .state import SymbolicState
from .verify import Transition


class ToyTabletop:
    def __init__(self, objects: List[str]):
        self.objects = objects

    def initial(self, rng: random.Random) -> SymbolicState:
        atoms = [("handempty",), ("clear", "table")]
        free = list(self.objects)
        rng.shuffle(free)
        stacks: List[List[str]] = []
        for o in free:  # randomly stack or place on table
            if stacks and rng.random() < 0.4:
                stacks[rng.randrange(len(stacks))].append(o)
            else:
                stacks.append([o])
        for st in stacks:
            below = "table"
            for o in st:
                atoms.append(("on", o, below))
                below = o
            atoms.append(("clear", st[-1]))
        return SymbolicState.of(*atoms)

    def legal_actions(self, s: SymbolicState) -> List[Tuple[str, tuple]]:
        acts = []
        if s.holds(("handempty",)):
            for o in self.objects:
                if s.holds(("clear", o)):
                    below = next(a[2] for a in s.relations if a[0] == "on" and a[1] == o)
                    acts.append(("pick", (o, below)))
        else:
            held = next(a[1] for a in s.relations if a[0] == "holding")
            for tgt in self.objects + ["table"]:
                if tgt != held and s.holds(("clear", tgt)):
                    acts.append(("place", (held, tgt)))
        return acts

    def step(self, s: SymbolicState, action: str, args: tuple) -> Optional[SymbolicState]:
        if (action, args) not in self.legal_actions(s):
            return None
        rel = set(s.relations)
        o, x = args
        if action == "pick":
            rel -= {("on", o, x), ("handempty",)}
            rel |= {("holding", o)}
            if x != "table":
                rel.add(("clear", x))
            rel.discard(("clear", o))
        else:
            rel -= {("holding", o)}
            rel |= {("on", o, x), ("handempty",), ("clear", o)}
            if x != "table":
                rel.discard(("clear", x))
        return SymbolicState(frozenset(rel))

    def sample_transitions(self, n: int, seed: int = 0) -> List[Transition]:
        rng = random.Random(seed)
        out: List[Transition] = []
        s = self.initial(rng)
        while len(out) < n:
            acts = self.legal_actions(s)
            if not acts:
                s = self.initial(rng)
                continue
            a, args = rng.choice(acts)
            s2 = self.step(s, a, args)
            out.append(Transition(s, a, args, s2))
            s = s2
        return out
