"""Symbolic spatial referring-expression grounding for LIBERO-Spatial (two same-category bowls).

Resolves which bowl instance an instruction refers to using ONLY the natural-language instruction and
perceived object centers from SAM3 + RGB-D point clouds (no BDDL target / simulator pose reads).

    from swm.spatial_ground import resolve_target_bowl
    bowl_id, margin = resolve_target_bowl(instruction, centers)
"""
from __future__ import annotations

import math
import re
from typing import Dict, Optional, Tuple

import numpy as np

BOWL_IDS = ("bowl_1", "bowl_2")


def _seg_dist(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    ab = b[:2] - a[:2]
    denom = float(ab @ ab)
    t = float(np.clip(((p[:2] - a[:2]) @ ab) / denom, 0.0, 1.0)) if denom > 1e-9 else 0.0
    proj = a[:2] + t * ab
    return float(np.linalg.norm(p[:2] - proj))


def _mid(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (np.asarray(a, float) + np.asarray(b, float)) / 2.0


def _score_bowl(phrase: str, bowl: np.ndarray, centers: Dict[str, np.ndarray]) -> Optional[float]:
    """Lower is better; None if the required landmark is missing from perception."""
    t = phrase.lower()
    plate, ramekin, cookies = centers.get("plate"), centers.get("ramekin"), centers.get("cookies")
    if "between" in t and plate is not None and ramekin is not None:
        if "plate" in t and "ramekin" in t:
            return _seg_dist(bowl, plate, ramekin)
    if "cookie" in t:
        if cookies is None:
            return None
        if re.search(r"\bon\b.*cookie", t):
            xy = float(np.linalg.norm(bowl[:2] - cookies[:2]))
            above = bowl[2] - cookies[2]
            return xy + (0.0 if above > -0.02 else 0.25)
        return float(np.linalg.norm(bowl[:2] - cookies[:2]))
    if "ramekin" in t:
        if ramekin is None:
            return None
        if "next to" in t and plate is not None:
            return float(np.linalg.norm(bowl[:2] - _mid(plate, ramekin)[:2]))
        if re.search(r"\bon\b.*ramekin", t):
            xy = float(np.linalg.norm(bowl[:2] - ramekin[:2]))
            above = bowl[2] - ramekin[2]
            return xy + (0.0 if above > -0.02 else 0.25)
        return float(np.linalg.norm(bowl[:2] - ramekin[:2]))
    if "table center" in t or "center of the table" in t or "middle of the table" in t:
        pts = [v for k, v in centers.items() if k in ("plate", "cookies", "ramekin", "bowl_1", "bowl_2")]
        if not pts:
            return None
        c = np.mean([p[:2] for p in pts], axis=0)
        return float(np.linalg.norm(bowl[:2] - c))
    if "stove" in t or "cooktop" in t:
        st = centers.get("stove")
        if st is None:
            return None
        xy = float(np.linalg.norm(bowl[:2] - st[:2]))
        return xy + (0.0 if bowl[2] > st[2] - 0.05 else 0.30)
    if "cabinet" in t or "drawer" in t:
        cab = centers.get("cabinet_top")
        if cab is None:
            cab = centers.get("cabinet")
        if cab is None:
            return None
        xy = float(np.linalg.norm(bowl[:2] - cab[:2]))
        return xy + (0.0 if bowl[2] > cab[2] - 0.15 else 0.30)
    return None


def resolve_target_bowl(instruction: str, centers: Dict[str, np.ndarray]) -> Tuple[Optional[str], Optional[float]]:
    """Return (bowl_id, margin) where margin = second_best_score - best_score; None if unresolved."""
    scores = []
    for bid in BOWL_IDS:
        if bid not in centers:
            continue
        s = _score_bowl(instruction, np.asarray(centers[bid], float), centers)
        if s is not None:
            scores.append((s, bid))
    if not scores:
        return None, None
    scores.sort()
    margin = (scores[1][0] - scores[0][0]) if len(scores) > 1 else float("inf")
    return scores[0][1], round(margin, 4)


def spatial_objects(world=None) -> Dict[str, str]:
    from .libero_scene import SPATIAL_OBJECTS
    objs = {k: v for k, v in SPATIAL_OBJECTS.items() if k not in ("cheese", "wine")}
    if world is not None:
        objs = {k: v for k, v in objs.items() if v != "fixture" or k in ("table", "top_drawer", "middle_drawer",
                                                                        "bottom_drawer", "cabinet_top") or k in world.supports}
    return objs


def spatial_statics(world=None) -> set:
    from .libero_scene import statics
    st = statics(pro=True, prior="generic", sm=True)
    if world is not None:
        st = {a for a in st if not any(t in ("stove_front", "rack", "rack_region") for t in a[1:])}
        for x in ("bowl_2", "cookies", "ramekin"):
            st = {a for a in st if not (a[0] == "can_place" and len(a) == 3 and a[2] in ("stove_front", "rack_region"))}
    for x in ("bowl_2", "cookies", "ramekin"):
        st.add(("graspable", x))
        st.add(("in_reach", "right", x))
        for d in ("table", "plate", "stove", "cabinet_top", "top_drawer",
                  "middle_drawer", "bottom_drawer", "stove_cook", "cabinet_top_side"):
            st.add(("can_place", x, d))
    return st


def ground_spatial_goal(world, task: dict) -> Tuple[list, Optional[str], Optional[float]]:
    """Resolve which black bowl the instruction refers to from perceived point clouds, then compile the goal."""
    from .state_model import compile_goal
    from . import pc_geom as G
    C = world._pc()["C"]
    centers = {}
    for key in ("bowl", "bowl_2", "plate", "cookies", "ramekin"):
        e = G.item_of(C, key)
        if e is not None:
            from .pc_geom import ITEM_ORIGIN
            o = ITEM_ORIGIN.get("bowl" if key.startswith("bowl") else key, (0.0, 0.0, 0.0))
            centers["bowl_1" if key == "bowl" else key] = np.array(
                [e["c_xy"][0] + o[0], e["c_xy"][1] + o[1], e.get("top_z", 0.9) + o[2]])
    cab = C.get("cabinet")
    if cab is not None and len(cab) >= 30:
        top = float(np.percentile(cab[:, 2], 98))
        pull = G.pull_of(cab[cab[:, 2] > top - 0.01])
        centers["cabinet_top"] = np.array([np.median(cab[:, 0]), np.median(cab[:, 1]) + 0.20 * pull[1], top])
    if "stove" in C and len(C["stove"]) >= 10:
        st = np.asarray(C["stove"])
        centers["stove"] = np.median(st, axis=0)

    bid, margin = resolve_target_bowl(task["language"], centers)
    goal = [tuple(g) for g in compile_goal(task["goal"])]
    if bid == "bowl_2":
        goal = [tuple("bowl_2" if t == "bowl" else t for t in g) for g in goal]
    return goal, bid, margin
