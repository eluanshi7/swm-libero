"""STRIPS-style rules (L2). JSON-serializable so an LLM can propose/edit them.

A literal is [pred, arg, ...] or ["not", pred, arg, ...]. Args starting with
'?' are variables bound to the action's parameters; other args are constants
(e.g. "table").

An action may have several *variants* that differ in parameter types
(e.g. pick(block, table) vs pick(block, block)); `RuleSet` picks the variant
whose `param_types` match the argument types.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

from .state import Atom, SymbolicState

TypeOf = Callable[[str], str]


@dataclass
class Rule:
    name: str  # action name, e.g. "pick"
    params: List[str]  # e.g. ["?o", "?s"]
    pre: List[List[str]] = field(default_factory=list)
    add: List[List[str]] = field(default_factory=list)
    delete: List[List[str]] = field(default_factory=list)
    param_types: Optional[List[str]] = None  # None = untyped (matches anything)

    @staticmethod
    def from_json(text: str) -> "Rule":
        d = json.loads(text)
        d["delete"] = d.pop("del", d.pop("delete", []))
        return Rule(**d)

    def to_json(self) -> str:
        d = self.__dict__.copy()
        d["del"] = d.pop("delete")
        return json.dumps(d, ensure_ascii=False)

    def _bind(self, args: Sequence[str]) -> Dict[str, str]:
        if len(args) != len(self.params):
            raise ValueError(f"{self.name} expects {len(self.params)} args, got {len(args)}")
        return dict(zip(self.params, args))

    @staticmethod
    def _ground(lit: Sequence[str], env: Dict[str, str]) -> Atom:
        return tuple(env.get(t, t) for t in lit)

    def matches_types(self, args: Sequence[str], type_of: Optional[TypeOf],
                      is_a: Optional[Callable[[str, str], bool]] = None) -> bool:
        """is_a(t, u): is type t a (sub)type of u? Default: equality (flat types)."""
        if self.param_types is None or type_of is None:
            return True
        sub = is_a or (lambda t, u: t == u)
        return len(args) == len(self.param_types) and all(
            sub(type_of(a), t) for a, t in zip(args, self.param_types))

    def ground_pre(self, args: Sequence[str]) -> List[tuple]:
        """[(positive?, atom)] for the grounded preconditions."""
        env = self._bind(args)
        out = []
        for lit in self.pre:
            if lit[0] == "not":
                out.append((False, self._ground(lit[1:], env)))
            else:
                out.append((True, self._ground(lit, env)))
        return out

    def ground_add(self, args: Sequence[str]) -> List[Atom]:
        env = self._bind(args)
        return [self._ground(l, env) for l in self.add]

    def ground_del(self, args: Sequence[str]) -> List[Atom]:
        env = self._bind(args)
        return [self._ground(l, env) for l in self.delete]

    def unknown_pre(self, state: SymbolicState, args: Sequence[str]) -> List[Atom]:
        """Preconditions whose truth value is Unknown (U) in `state`."""
        unk = []
        for positive, atom in self.ground_pre(args):
            if state.value(atom) is None:
                unk.append(atom if positive else ("not",) + atom)
        return unk

    def definitely_violated_pre(self, state: SymbolicState, args: Sequence[str]) -> List[Atom]:
        """Preconditions definitely falsified in 3-valued logic (ignores U)."""
        bad = []
        for positive, atom in self.ground_pre(args):
            val = state.value(atom)
            if val is None:
                continue
            if positive and val is False:
                bad.append(atom)
            elif not positive and val is True:
                bad.append(("not",) + atom)
        return bad

    def violated_pre(self, state: SymbolicState, args: Sequence[str]) -> List[Atom]:
        """Preconditions not known to hold (3-valued safe: U fails both p and not p)."""
        bad = []
        for positive, atom in self.ground_pre(args):
            val = state.value(atom)
            if positive and val is not True:
                bad.append(atom)
            elif not positive and val is not False:
                bad.append(("not",) + atom)
        return bad

    def apply(self, state: SymbolicState, args: Sequence[str]) -> Optional[SymbolicState]:
        """Next state, or None if preconditions fail (clears modified atoms from unknown)."""
        if self.violated_pre(state, args):
            return None
        adds = set(self.ground_add(args))
        dels = set(self.ground_del(args))
        rel = (set(state.relations) - dels) | adds
        unk = state.unknown - adds - dels
        return SymbolicState(frozenset(rel), frozenset(unk))


class RuleSet:
    def __init__(self, rules: Sequence[Rule], type_of: Optional[TypeOf] = None,
                 is_a: Optional[Callable[[str, str], bool]] = None):
        self.variants: Dict[str, List[Rule]] = {}
        for r in rules:
            self.variants.setdefault(r.name, []).append(r)
        # Back-compat: first variant per action name.
        self.rules: Dict[str, Rule] = {k: v[0] for k, v in self.variants.items()}
        self.type_of = type_of
        self.is_a = is_a

    def all_rules(self) -> List[Rule]:
        return [r for vs in self.variants.values() for r in vs]

    def match(self, action: str, args: Sequence[str]) -> Optional[Rule]:
        """The variant whose parameter types fit `args` (None if no such action/variant)."""
        for r in self.variants.get(action, []):
            if r.matches_types(args, self.type_of, self.is_a):
                return r
        return None

    def step(self, state: SymbolicState, action: str, args: Sequence[str]) -> Optional[SymbolicState]:
        rule = self.match(action, args)
        return rule.apply(state, args) if rule else None

    def rollout(self, state: SymbolicState, plan: Sequence[tuple]):
        """Apply [(action, args), ...]; stop at first failure. Returns states list."""
        states = [state]
        for action, args in plan:
            nxt = self.step(states[-1], action, args)
            if nxt is None:
                break
            states.append(nxt)
        return states
