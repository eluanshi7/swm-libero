"""Contract-layer predicates learned from execution (docs/state-model.md §5; π0.5 line, M5).

in_entry(h, skill, x): is the end effector, relative to object x, inside the region from which `skill` succeeds?
Three-valued by data coverage (state-model §5.1): T / F when there are samples nearby, U when there are none (an
epistemic "unknown", unlike the margin-based undetermined band of §4.1).

Samples are (skill, Δp, R, value, source): Δp = eef position − object position, R = end-effector orientation (3×3,
world frame), value in [0, 1] — the success rate observed from that start (a state's first-try rate for home starts,
the retry's outcome for funnel starts). Neighbourhood: |Δp − Δp′| ≤ POS_R and geodesic angle(R, R′) ≤ ROT_R_DEG;
mean value ≥ T_HI → T, ≤ T_LO → F, otherwise (or no neighbour) U.

Registration with the state model's predicate registry (dependency direction contracts → state_model) happens only if
swm.state_model is importable; the classifier itself has no dependency on it.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

POS_R, ROT_R_DEG = 0.03, 10.0
T_HI, T_LO = 0.6, 0.4


def rot_angle(R1: np.ndarray, R2: np.ndarray) -> float:
    """Geodesic angle between two rotation matrices, in DEGREES (swm.state_model.rot_angle returns radians; same
    formula, kept local so the classifier does not depend on the state model)."""
    c = (np.trace(np.asarray(R1).T @ np.asarray(R2)) - 1) / 2
    return math.degrees(math.acos(max(-1.0, min(1.0, float(c)))))


@dataclass
class Sample:
    skill: str
    dp: np.ndarray
    R: np.ndarray
    value: float
    source: str = ""


@dataclass
class InEntry:
    samples: List[Sample] = field(default_factory=list)
    pos_r: float = POS_R
    rot_r: float = ROT_R_DEG
    maha_max: Optional[float] = None     # v2 (contract-gate-v2-plan): coverage test on the home-start cloud; None = off
    need_both: bool = False              # v2 secondary variant: decide only with positive and negative neighbours

    def add(self, skill: str, dp: Sequence[float], R: np.ndarray, value: float, source: str = "") -> None:
        self.samples.append(Sample(skill, np.asarray(dp, float), np.asarray(R, float), float(value), source))

    def neighbours(self, skill: str, dp: Sequence[float], R: np.ndarray) -> List[Sample]:
        dp = np.asarray(dp, float)
        return [s for s in self.samples if s.skill == skill and np.linalg.norm(s.dp - dp) <= self.pos_r
                and rot_angle(s.R, R) <= self.rot_r]

    def covered(self, skill: str, dp: Sequence[float]) -> bool:
        """Mahalanobis distance of dp to the skill's home-start cloud <= maha_max (v2); always True when off."""
        if self.maha_max is None:
            return True
        H = np.array([s.dp for s in self.samples if s.skill == skill and s.source == "home"])
        if len(H) < 4:
            return False
        v = np.asarray(dp, float) - H.mean(0)
        C = np.cov(H.T) + 1e-6 * np.eye(H.shape[1])
        return float(np.sqrt(v @ np.linalg.solve(C, v))) <= self.maha_max

    def eval(self, skill: str, dp: Sequence[float], R: np.ndarray) -> Tuple[str, Optional[float], int]:
        """('T' | 'F' | 'U', mean value of the neighbours or None, number of neighbours)."""
        if not self.covered(skill, dp):
            return "U", None, 0
        nb = self.neighbours(skill, dp, R)
        if self.need_both and nb and not (any(s.value >= T_HI for s in nb) and any(s.value <= T_LO for s in nb)):
            return "U", None, len(nb)
        if not nb:
            return "U", None, 0
        v = float(np.mean([s.value for s in nb]))
        return ("T" if v >= T_HI else "F" if v <= T_LO else "U"), v, len(nb)

    def entry_orientation(self, skill: str) -> Optional[np.ndarray]:
        """Mean orientation of the successful non-home samples: go_entry's target at the start position."""
        from scipy.spatial.transform import Rotation
        Rs = [s.R for s in self.samples if s.skill == skill and s.value >= T_HI and s.source != "home"]
        return Rotation.from_matrix(np.array(Rs)).mean().as_matrix() if Rs else None


def register(model: InEntry, item_of_skill: Dict[str, str]) -> bool:
    """Register in_entry with the state model's predicate registry if it is available (state-model §5; interface agreed
    with the state-model line 2026-12-06). fn(P, scene, (h, skill, x)) -> ('T'|'F'|'U', None, 0.0)."""
    try:
        from swm.state_model import Predicate, register as sm_register
    except Exception:
        return False

    def fn(P, scene, args):
        _h, skill, x = args
        if x not in getattr(P, "items", {}):
            return ("U", None, 0.0)
        dp = np.asarray(P.eef_pos) - np.asarray(P.items[x].pos)
        v, _, _ = model.eval(skill, dp, np.asarray(P.eef_R))
        return (v, None, 0.0)
    sm_register(Predicate(name="in_entry", params=("hand", "skill", "item"), kind="contract",
                          doc="learned entry region of a skill relative to its object (π0.5 line, docs/pi05/contract-gate-plan.md)",
                          fn=fn, setter=None), replace=True)          # replace: the module may be imported twice
    return True
