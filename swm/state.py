"""Symbolic state: ground relations over named objects (L1 state graph).

Three-valued semantics (DESIGN §3.4): an atom is
  True    if it is in `relations`,
  Unknown if it is in `unknown`,
  False   otherwise (closed world over the known vocabulary).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, FrozenSet, Iterable, Optional, Tuple

Atom = Tuple[str, ...]  # e.g. ("on", "cube", "table"); 0-ary: ("handempty",)


@dataclass(frozen=True)
class SymbolicState:
    relations: FrozenSet[Atom]
    unknown: FrozenSet[Atom] = field(default_factory=frozenset)

    @staticmethod
    def of(*atoms: Atom, unknown: Iterable[Atom] = ()) -> "SymbolicState":
        return SymbolicState(frozenset(atoms), frozenset(unknown))

    def holds(self, atom: Atom) -> bool:
        return atom in self.relations

    def value(self, atom: Atom) -> Optional[bool]:
        """True / False / None (unknown)."""
        if atom in self.relations:
            return True
        if atom in self.unknown:
            return None
        return False

    def objects(self) -> FrozenSet[str]:
        return frozenset(a for atom in self.relations | self.unknown for a in atom[1:])

    def diff(self, other: "SymbolicState"):
        """Return (added, removed) going from self to other."""
        return other.relations - self.relations, self.relations - other.relations

    def key(self) -> Tuple[Atom, ...]:
        """Canonical hashable key (sorted atoms) for graph node identity."""
        return tuple(sorted(self.relations))

    def belief_key(self) -> Tuple[Tuple[Atom, ...], Tuple[Atom, ...]]:
        """Belief-state canonical hashable key retaining unknown atoms."""
        return (tuple(sorted(self.relations)), tuple(sorted(self.unknown)))

    def to_json(self) -> Dict[str, list]:
        return {"true": [list(a) for a in sorted(self.relations)],
                "unknown": [list(a) for a in sorted(self.unknown)]}
