"""State model (DESIGN §17, docs/state-model.md v2): the physical layer of a MuJoCo scene, three-valued predicates
defined as explicit functions of it, setters that make a predicate true or false in simulation, and goal compilation
from the LIBERO / BDDL vocabulary.

Self-contained: reads a raw ``mujoco.MjModel`` / ``MjData`` (robosuite: ``env.sim.model._model``,
``env.sim.data._data``) and normalises LIBERO-PRO's renamed instances itself, so it does not depend on LiberoWorld's
helpers (line/geom).

  scene = Scene(model, data)                 # once per compiled model; binds items, support parts, sites, joints
  P = extract(scene)                         # the physical layer of the state now in `data` (runs mj_forward)
  evaluate(P, scene, vocabulary(scene))      # {atom: (True / False / None, rho, delta)}
  set_atom(scene, ("on", "bowl", "plate"))   # setter: place, settle, verify (gate interventions, data)
  compile_goal(literals)                     # BDDL goal literals -> atoms that must be true (soundness: T => LIBERO T)

Semantics (docs/state-model.md §4.1): each predicate has a signed margin rho in physical units and a band delta;
rho >= delta -> T, rho <= -delta -> F, else U ("undecided"). Predicates whose undecided zone lies between two
thresholds (in_hand) report rho = None. "Where" comes from one support graph (§4.2): w(y -> x) is y's share of the
upward contact force on x. Anomalies (§4.7: out of the workspace, penetration, at rest without support) make every
atom about the item undecided.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

T, F, U = "T", "F", "U"
ITEMS = ("bowl", "plate", "cheese", "wine", "bowl_2", "cookies", "ramekin")
LIBERO_ITEM = {"bowl": "akita_black_bowl_1", "plate": "plate_1", "cheese": "cream_cheese_1", "wine": "wine_bottle_1",
               "bowl_2": "akita_black_bowl_2", "cookies": "cookies_1", "ramekin": "glazed_rim_porcelain_ramekin_1"}
DRAWERS = ("top_drawer", "middle_drawer", "bottom_drawer")
LEVEL = {"top_drawer": "top", "middle_drawer": "middle", "bottom_drawer": "bottom"}
HAND = "right"
G = 9.81
# named regions: our name -> LIBERO site (instance part normalised by canonical())
REGIONS = {"stove_front": "main_table_stove_front_region", "stove_cook": "flat_stove_1_cook_region",
           "cabinet_top_side": "wooden_cabinet_1_top_side", "rack_region": "wine_rack_1_top_region",
           **{f"{d}_box": f"wooden_cabinet_1_{LEVEL[d]}_region" for d in DRAWERS}}
# LIBERO-PRO renames instances by appearance (yellow_cabinet_1, white_bottle_1, bigger_akita_black_bowl_1, ...)
_KW = (("rack", "wine_rack_1"), ("bottle", "wine_bottle_1"), ("wine", "wine_bottle_1"), ("cheese", "cream_cheese_1"),
       ("bowl", "akita_black_bowl_1"), ("plate", "plate_1"), ("cabinet", "wooden_cabinet_1"), ("stove", "flat_stove_1"))


def canonical(name: str) -> str:
    """A LIBERO name in the original scene's naming (yellow_cabinet_1_top_region -> wooden_cabinet_1_top_region)."""
    m = re.match(r"(.+?_1)(_.*)?$", name or "")
    if not m:
        return name or ""
    for kw, canon in _KW:
        if kw in m.group(1):
            return canon + (m.group(2) or "")
    return name


# ------------------------------------------------------------------------------------------------ three-valued

def tri(rho: Optional[float], delta: float) -> str:
    if rho is None or (isinstance(rho, float) and math.isnan(rho)):
        return U
    return T if rho >= delta else (F if rho <= -delta else U)


def t_and(*vals: str) -> str:
    return F if F in vals else (U if U in vals else T)


def t_or(*vals: str) -> str:
    return T if T in vals else (U if U in vals else F)


def t_not(v: str) -> str:
    return {T: F, F: T}.get(v, U)


@dataclass
class Thresholds:
    """docs/state-model.md §3.2, §4.2 (defaults = the design's values; change only for sensitivity checks)."""
    still_v: float = 0.005          # m/s   item at rest below this ...
    d_v: float = 0.002              #       ... with this band
    still_w: float = 0.1            # rad/s
    d_w: float = 0.04
    hand_hi: float = 0.9            # in_hand: w(hand) >= hi + d -> T, <= lo - d -> F
    hand_lo: float = 0.1
    d_hand: float = 0.05
    prim_d: float = 0.5             # on(x, s): w(s) - max other w, band. 0.1 -> 0.5 (user, 2026-12-06): an item
    #                                 bridging two supports (2nd share >= 0.25: a bottle lying on the table with its
    #                                 neck on the stove, 0.61 / 0.39) has no decided main support; images cannot tell
    in_d: float = 0.1               # in(x, c): the container's support term keeps band 0.1. Containment is not
    #                                 exclusive: a bottle in a bowl with its tail on the table (0.72 / 0.28, B5) is in
    #                                 the bowl; with on's 0.5 it was undecided and S2 redid a done task (2 lost finals)
    lean: float = 0.1               # leaning: second non-hand share - lean, band d_lean
    d_lean: float = 0.05
    min_support: float = 0.1        # less upward force than this (x mg): no support
    d_pos: float = 0.015            # m, region margins (at, drawer box)
    d_band: float = 0.002           # m, at(): LIBERO under()'s height band (0 .. 10 cm above the region's top)
    d_rim: float = 0.01             # m, in(x, bowl): rim - centre distance
    rim_frac: float = 0.8           #    rim radius = rim_frac x bowl's horizontal half extent
    centered: float = 0.03          # m, LIBERO check_ontop: horizontal centre distance < 3 cm
    d_centered: float = 0.005
    open_q: float = -0.14           # LIBERO WoodenCabinet: open iff q < -0.14
    d_open: float = 0.002           # sim labels (validation: skills stop at -0.142..-0.145)
    closed_q: float = -0.01         # pushed in: a drawer pushed to the end can bounce back to about -0.005
    d_closed: float = 0.003
    d_strict: float = 0.002         # LIBERO's strict q < 0 (turn off), goal compilation only
    d_strict_drawer: float = 0.001  # LIBERO's strict q > 0 (close): a pushed drawer stops at +0.0017 (front meets the
                                    # frame; geometry line, 20 scenes), so 0.002 is unreachable by pushing
    knob_on: float = 0.5            # LIBERO turn_on: q >= 0.5
    d_knob: float = 0.1
    knob_off: float = 0.02          # knob turned back to zero: q <= 0.02 (a reset knob at 0.000 is off)
    d_knob_off: float = 0.01
    pose_d: float = math.radians(5)
    pose_tol: float = math.radians(15)
    workspace: float = 1.0          # m beyond the table's footprint before an item is "out of the workspace"
    pen_depth: float = 0.005        # m, contact penetration deeper than this -> anomaly
    pen_force: float = 0.2          # x mg, opposing (up and down) forces from one part above this ...
    pen_depth_opposed: float = 0.002  # ... together with a contact deeper than this -> anomaly (penetration)


# ------------------------------------------------------------------------------------------------ stable resting faces

def stable_pose_classes(points: np.ndarray, com: np.ndarray, eps: float = 0.002, min_tip_deg: float = 8.0,
                        cluster_deg: float = 10.0) -> List[dict]:
    """docs/state-model.md §4.8. points / com in the body frame. Candidate resting directions = the convex hull's
    facet normals; a direction is stable when the centre of mass projects inside the support polygon (hull points
    within eps of the resting plane) with a tip-over angle >= min_tip_deg. Stable directions are clustered by their
    flip angle phi (between "up" and the body's +z). Returns [{"label", "phi", "tol", "tip_deg", "n"}] sorted by phi."""
    from scipy.spatial import ConvexHull
    P = np.asarray(points, float)
    hull = ConvexHull(P)
    normals = []
    for eq in hull.equations:
        n = eq[:3] / np.linalg.norm(eq[:3])
        if not any(float(n @ m) > math.cos(math.radians(2)) for m in normals):
            normals.append(n)
    V = P[hull.vertices]
    stable = []
    for n in normals:                       # n: outward normal = direction of gravity when resting on it
        h = V @ n
        top = h.max()
        S = V[h >= top - eps]
        a = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0])
        a /= np.linalg.norm(a)
        b = np.cross(n, a)
        s2 = np.stack([S @ a, S @ b], 1)
        c2 = np.array([com @ a, com @ b])
        try:
            h2 = ConvexHull(s2)
            margin = -float(np.max(h2.equations[:, :2] @ c2 + h2.equations[:, 2]))
        except Exception:                   # noqa: BLE001  (degenerate support: a point or a line)
            margin = -1.0
        height = float(top - com @ n)
        tip = math.degrees(math.atan2(margin, max(height, 1e-6)))
        if margin > 0 and tip >= min_tip_deg:
            up = -n
            stable.append((math.degrees(math.acos(float(np.clip(up[2], -1, 1)))), tip))
    stable.sort()
    clusters: List[List[Tuple[float, float]]] = []
    for phi, tip in stable:
        if clusters and phi - clusters[-1][-1][0] <= cluster_deg:
            clusters[-1].append((phi, tip))
        else:
            clusters.append([(phi, tip)])
    out = []
    for cl in clusters:
        phi = float(np.mean([p for p, _ in cl]))
        label = "upright" if phi < 20 else ("inverted" if phi > 160 else ("side" if 70 <= phi <= 110 else f"other_{int(round(phi))}"))
        out.append({"label": label, "phi": phi, "tip_deg": float(max(t for _, t in cl)), "n": len(cl)})
    for i, c in enumerate(out):             # tolerance: half the gap to the neighbours, at most 15 deg
        gaps = [abs(c["phi"] - o["phi"]) / 2 for j, o in enumerate(out) if j != i]
        c["tol"] = float(min([15.0] + gaps))
    return out


# ------------------------------------------------------------------------------------------------ scene binding

class Scene:
    """Static binding of one compiled model (robosuite / LIBERO naming)."""

    def __init__(self, model, data, th: Optional[Thresholds] = None):
        import mujoco
        self.mj, self.m, self.d, self.th = mujoco, model, data, th or Thresholds()
        m, ob = model, mujoco.mjtObj
        nm = lambda t, i: mujoco.mj_id2name(m, t, i) or ""  # noqa: E731
        self.body_name = [nm(ob.mjOBJ_BODY, b) for b in range(m.nbody)]
        self.canon = [canonical(n) for n in self.body_name]
        self.root: Dict[str, int] = {}
        for b in range(1, m.nbody):
            if m.body_parentid[b] == 0:
                for x, inst in LIBERO_ITEM.items():
                    if self.canon[b].startswith(inst) and x not in self.root:
                        self.root[x] = b
        roots = {r: x for x, r in self.root.items()}
        self.item_of: Dict[int, str] = {}
        for b in range(m.nbody):
            a = b
            while a > 0:
                if a in roots:
                    self.item_of[b] = roots[a]
                    break
                a = int(m.body_parentid[a])
        self.items = tuple(x for x in ITEMS if x in self.root)
        self.mass = {x: float(m.body_subtreemass[r]) for x, r in self.root.items()}
        self.qadr = {x: int(m.jnt_qposadr[m.body_jntadr[r]]) for x, r in self.root.items()}
        self.dof = {x: int(m.jnt_dofadr[m.body_jntadr[r]]) for x, r in self.root.items()}
        self.jq: Dict[str, int] = {}
        self.jid: Dict[str, int] = {}
        self.jrange: Dict[str, Tuple[float, float]] = {}
        for j in range(m.njnt):
            cn = canonical(nm(ob.mjOBJ_JOINT, j))
            key = next((d for d in DRAWERS if cn == f"wooden_cabinet_1_{LEVEL[d]}_level"), None)
            key = "knob" if cn == "flat_stove_1_button" else key
            if key:
                self.jq[key] = int(m.jnt_qposadr[j])
                self.jid[key] = j
                lim = bool(m.jnt_limited[j])
                self.jrange[key] = (float(m.jnt_range[j][0]), float(m.jnt_range[j][1])) if lim else (-np.inf, np.inf)
        site_by_canon = {canonical(nm(ob.mjOBJ_SITE, s)): s for s in range(m.nsite)}
        self.site = {k: site_by_canon[v] for k, v in REGIONS.items() if v in site_by_canon}
        self.eef_site = site_by_canon.get("gripper0_grip_site", -1)
        # fits[(x, d)]: does item x go into drawer d once d is open (anywhere in the open band, down to q = -0.142)?
        # A static fact per scene from a physical placement test (geometry line, statics()); unknown when absent.
        # It replaces "footprint + 1 cm <= drawer travel", which said no for PRO's big bowl, yet the geometry line's
        # closed loop put it into the fully open top drawer (3 of 6 episodes); at q = -0.142 it is still untested.
        self.fits: Dict[Tuple[str, str], bool] = {}
        self.fingers = [int(m.jnt_qposadr[j]) for j in range(m.njnt) if nm(ob.mjOBJ_JOINT, j).startswith("gripper0_finger_joint")]
        self.robot_q, self.robot_v = [], []
        for j in range(m.njnt):
            bn = self.body_name[m.jnt_bodyid[j]]
            if bn.startswith(("robot0_", "gripper0_", "mount0_")):
                self.robot_q.append(int(m.jnt_qposadr[j]))
                self.robot_v.append(int(m.jnt_dofadr[j]))
        mujoco.mj_forward(m, data)
        self.table_box = self._table_box()
        self._points: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        self._poses: Dict[str, List[dict]] = {}

    @classmethod
    def from_env(cls, env, th: Optional[Thresholds] = None) -> "Scene":
        return cls(env.sim.model._model, env.sim.data._data, th)

    # -- geometry helpers
    def _geom_aabb(self, g: int) -> Tuple[np.ndarray, np.ndarray]:
        m, d = self.m, self.d
        R = np.array(d.geom_xmat[g]).reshape(3, 3)
        if m.geom_type[g] == self.mj.mjtGeom.mjGEOM_MESH:
            mid = m.geom_dataid[g]
            v = np.array(m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]])
            w = v @ R.T + d.geom_xpos[g]
            return w.min(0), w.max(0)
        half = np.abs(R) @ np.array(m.geom_size[g])
        if m.geom_type[g] in (self.mj.mjtGeom.mjGEOM_CYLINDER, self.mj.mjtGeom.mjGEOM_CAPSULE):
            r, hh = m.geom_size[g][0], m.geom_size[g][1]
            half = np.abs(R) @ np.array([r, r, hh + (r if m.geom_type[g] == self.mj.mjtGeom.mjGEOM_CAPSULE else 0)])
        return d.geom_xpos[g] - half, d.geom_xpos[g] + half

    def _collision_geoms(self, body_pred: Callable[[int], bool]) -> List[int]:
        m = self.m
        return [g for g in range(m.ngeom) if body_pred(int(m.geom_bodyid[g])) and (m.geom_contype[g] or m.geom_conaffinity[g])]

    def _table_box(self) -> Tuple[np.ndarray, np.ndarray]:
        gs = self._collision_geoms(lambda b: self.canon[b].startswith("table"))
        if not gs:
            return np.array([-0.5, -0.5, 0.0]), np.array([0.5, 0.5, 0.9])
        boxes = [self._geom_aabb(g) for g in gs]
        top = max(boxes, key=lambda bx: bx[1][2])
        return top[0], top[1]

    def part_box(self, part: str) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """World AABB of a support part's collision geoms (for placing things on / in it)."""
        if part in self.root:
            gs = self._collision_geoms(lambda b: self.item_of.get(b) == part)
        else:
            gs = self._collision_geoms(lambda b: self.part(b, np.zeros(3), np.array([0, 0, 1.0])) == part)
        if not gs:
            return None
        bx = [self._geom_aabb(g) for g in gs]
        return np.min([b[0] for b in bx], 0), np.max([b[1] for b in bx], 0)

    def part(self, b: int, pos, n_on_item) -> str:
        """The support part a body stands for. Cabinet frame by the contact normal: top / base step / side (§4.2)."""
        if b == 0:
            return "floor"
        if b in self.item_of:
            return self.item_of[b]
        n = self.canon[b]
        if n.startswith("table"):
            return "table"
        if n.startswith("gripper0") or "right_hand" in n:
            return "hand"
        if n.startswith(("robot0", "mount0")):
            return "robot_arm"
        for d in DRAWERS:
            if n.startswith(f"wooden_cabinet_1_cabinet_{LEVEL[d]}"):
                return d
        if n.startswith("wooden_cabinet_1"):
            if n_on_item[2] > 0.7:
                ztop = self.d.site_xpos[self.site["cabinet_top_side"]][2] if "cabinet_top_side" in self.site else 9.0
                return "cabinet_top" if pos[2] > ztop - 0.03 else "cabinet_base"
            return "cabinet_side"
        if n.startswith("flat_stove_1_button"):
            return "knob"
        if n.startswith("flat_stove_1"):
            return "stove"
        if n.startswith("wine_rack_1"):
            return "rack"
        return "other:" + n

    # -- per item static shape
    def item_points(self, x: str) -> Tuple[np.ndarray, np.ndarray]:
        """Collision-geometry points of item x in its root body frame, and its centre of mass there (cached)."""
        if x in self._points:
            return self._points[x]
        m, d, mj = self.m, self.d, self.mj
        r = self.root[x]
        Rr, pr = np.array(d.xmat[r]).reshape(3, 3), np.array(d.xpos[r])
        pts = []
        for g in self._collision_geoms(lambda b: self.item_of.get(b) == x):
            Rg, pg = np.array(d.geom_xmat[g]).reshape(3, 3), np.array(d.geom_xpos[g])
            t, s = m.geom_type[g], np.array(m.geom_size[g])
            if t == mj.mjtGeom.mjGEOM_MESH:
                mid = m.geom_dataid[g]
                loc = np.array(m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]])
            elif t == mj.mjtGeom.mjGEOM_BOX:
                loc = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)]) * s
            elif t in (mj.mjtGeom.mjGEOM_CYLINDER, mj.mjtGeom.mjGEOM_CAPSULE):
                a = np.linspace(0, 2 * np.pi, 24, endpoint=False)
                ring = np.stack([s[0] * np.cos(a), s[0] * np.sin(a), np.zeros_like(a)], 1)
                ext = s[1] + (s[0] if t == mj.mjtGeom.mjGEOM_CAPSULE else 0)
                loc = np.concatenate([ring + [0, 0, ext], ring - [0, 0, ext]])
            else:                                       # sphere / ellipsoid: a coarse sampling of the surface
                u = np.random.default_rng(0).normal(size=(64, 3))
                loc = u / np.linalg.norm(u, axis=1, keepdims=True) * (s if t == mj.mjtGeom.mjGEOM_ELLIPSOID else s[0])
            w = np.asarray(loc) @ Rg.T + pg
            pts.append((w - pr) @ Rr)
        P = np.concatenate(pts) if pts else np.zeros((1, 3))
        com = (np.array(d.xipos[r]) - pr) @ Rr
        self._points[x] = (P, com)
        return P, com

    def pose_classes(self, x: str) -> List[dict]:
        """Stable resting faces of item x clustered into pose classes (§4.8), computed once per model."""
        if x not in self._poses:
            P, com = self.item_points(x)
            self._poses[x] = stable_pose_classes(P, com)
        return self._poses[x]

    def footprint(self, x: str) -> float:
        """Largest horizontal extent of item x in its upright pose (m)."""
        P, _ = self.item_points(x)
        return float(max(np.ptp(P[:, 0]), np.ptp(P[:, 1])))


# ------------------------------------------------------------------------------------------------ physical layer

@dataclass
class ItemPhys:
    pos: np.ndarray
    R: np.ndarray
    tilt: float                     # rad, between world z and the body's z (the current flip angle)
    v: float                        # m/s
    w: float                        # rad/s
    share: Dict[str, float]         # part -> its upward contact force on the item / (m g)
    contacts: frozenset             # parts touching the item (any force)
    margins: Dict[str, object]      # region margins (m), centre distances to plate / bowl
    anomaly: Optional[str] = None   # "out_of_workspace" | "penetration" | "unsupported"
    falling: bool = False           # no support and accelerating down: a transient, not an anomaly


@dataclass
class Phys:
    items: Dict[str, ItemPhys]
    joints: Dict[str, float]
    eef_pos: Optional[np.ndarray]
    eef_R: Optional[np.ndarray]
    gripper_gap: Optional[float]
    cache: Dict[tuple, object] = field(default_factory=dict)


def _site_frame(scene: Scene, key: str):
    s = scene.site[key]
    return (np.array(scene.d.site_xpos[s]), np.array(scene.d.site_xmat[s]).reshape(3, 3), np.array(scene.m.site_size[s]))


def _under(scene: Scene, key: str, p) -> Tuple[float, float]:
    """LIBERO SiteObject.under as (signed xy margin, z offset above the region's top)."""
    c, R, size = _site_frame(scene, key)
    dlt = R @ (np.asarray(p) - c)
    return float((size[:2] - np.abs(dlt[:2])).min()), float(dlt[2] - size[2])


def _in_box(scene: Scene, key: str, p) -> Tuple[float, float]:
    """Signed-distance version of LIBERO SiteObject.in_box (positive inside), as (horizontal, vertical) margins.
    Kept apart because they need different bands: an item resting in a drawer has its height fixed by the drawer's
    bottom (a bowl's origin sits 1.2 cm above the box's lower face, so the 1.5 cm horizontal band would never let
    in(bowl, drawer) be true); the vertical band is d_band, as for at()."""
    c, R, size = _site_frame(scene, key)
    tot = np.abs(R @ size)
    lb, ub = c - tot, c + tot
    lb[2] -= 0.01
    p = np.asarray(p)
    lo, hi = p - lb, ub - p
    return float(min(lo[:2].min(), hi[:2].min())), float(min(lo[2], hi[2]))


def extract(scene: Scene, forward: bool = True) -> Phys:
    """The physical layer of the state currently in scene.d (set qpos / qvel first)."""
    mj, m, d, th = scene.mj, scene.m, scene.d, scene.th
    if forward:
        mj.mj_forward(m, d)
    C, f6 = d.contact, np.zeros(6)
    Fz: Dict[str, Dict[str, np.ndarray]] = {x: {} for x in scene.items}
    up: Dict[str, Dict[str, float]] = {x: {} for x in scene.items}
    down: Dict[str, Dict[str, float]] = {x: {} for x in scene.items}
    deep: Dict[str, float] = {x: 0.0 for x in scene.items}
    for i in range(d.ncon):
        b1, b2 = int(m.geom_bodyid[C.geom1[i]]), int(m.geom_bodyid[C.geom2[i]])
        x1, x2 = scene.item_of.get(b1), scene.item_of.get(b2)
        if x1 == x2:
            continue
        mj.mj_contactForce(m, d, i, f6)
        fr = np.array(C.frame[i]).reshape(3, 3)
        fw, nrm, pos, dist = fr.T @ f6[:3], fr[0], np.array(C.pos[i]), float(C.dist[i])
        for x, ob, sg in ((x2, b1, 1.0), (x1, b2, -1.0)):     # MuJoCo: the normal points from geom1 to geom2
            if x is None:
                continue
            n_on = sg * nrm
            other = scene.part(ob, pos, n_on)
            if other == x:
                continue
            Fz[x][other] = Fz[x].get(other, np.zeros(3)) + sg * fw
            mag = float(np.linalg.norm(fw))
            if n_on[2] > 0.5:
                up[x][other] = up[x].get(other, 0.0) + mag
            elif n_on[2] < -0.5:
                down[x][other] = down[x].get(other, 0.0) + mag
            deep[x] = min(deep[x], dist)
    lo, hi = scene.table_box
    items = {}
    for x in scene.items:
        r, k = scene.root[x], scene.dof[x]
        p = np.array(d.xpos[r])
        R = np.array(d.xmat[r]).reshape(3, 3)
        mg = scene.mass[x] * G
        share = {o: float(f[2] / mg) for o, f in Fz[x].items()}
        mg_ = {}
        for key in ("stove_front", "stove_cook", "cabinet_top_side", "rack_region"):
            if key in scene.site:
                mg_[key] = _under(scene, key, p)
        for dd in DRAWERS:
            if f"{dd}_box" in scene.site:
                mg_[f"{dd}_box"] = _in_box(scene, f"{dd}_box", p)
        for o in ("plate", "bowl"):
            if o != x and o in scene.root:
                q = np.array(d.xpos[scene.root[o]])
                mg_[f"{o}_xy"] = float(np.linalg.norm(p[:2] - q[:2]))
        v = float(np.linalg.norm(d.qvel[k:k + 3]))
        w = float(np.linalg.norm(d.qvel[k + 3:k + 6]))
        anomaly = None
        if (p[0] < lo[0] - th.workspace or p[0] > hi[0] + th.workspace or p[1] < lo[1] - th.workspace
                or p[1] > hi[1] + th.workspace or p[2] < -0.2):
            anomaly = "out_of_workspace"
        elif deep[x] < -th.pen_depth or (deep[x] < -th.pen_depth_opposed and any(
                o != "hand" and up[x].get(o, 0) > th.pen_force * mg and down[x].get(o, 0) > th.pen_force * mg
                for o in up[x])):                     # a bottle cradled by rack slats is pushed from above too
            anomaly = "penetration"
        elif (sum(max(0.0, s) for s in share.values()) < th.min_support and "hand" not in Fz[x]
              and v < th.still_v and w < th.still_w and float(d.qacc[k + 2]) > -0.5 * G):
            anomaly = "unsupported"                   # at rest, unsupported and not falling: impossible
        falling = (sum(max(0.0, s) for s in share.values()) < th.min_support and "hand" not in Fz[x]
                   and float(d.qacc[k + 2]) <= -0.5 * G)  # e.g. LIBERO's initial states hover before the wait steps
        items[x] = ItemPhys(pos=p, R=R, tilt=float(math.acos(float(np.clip(R[2, 2], -1, 1)))), v=v, w=w,
                            share=share, contacts=frozenset(Fz[x]), margins=mg_, anomaly=anomaly, falling=falling)
    joints = {j: float(d.qpos[a]) for j, a in scene.jq.items()}
    eef_pos = np.array(d.site_xpos[scene.eef_site]) if scene.eef_site >= 0 else None
    eef_R = np.array(d.site_xmat[scene.eef_site]).reshape(3, 3) if scene.eef_site >= 0 else None
    gap = float(d.qpos[scene.fingers[0]] - d.qpos[scene.fingers[1]]) if len(scene.fingers) == 2 else None
    return Phys(items=items, joints=joints, eef_pos=eef_pos, eef_R=eef_R, gripper_gap=gap)


# ------------------------------------------------------------------------------------------------ support analysis

def support(P: Phys, scene: Scene, x: str) -> dict:
    """Normalised support shares and the item's "where" status (cached per Phys)."""
    key = ("support", x)
    if key in P.cache:
        return P.cache[key]
    th, it = scene.th, P.items[x]
    raw = {o: max(0.0, v) for o, v in it.share.items()}
    total = sum(raw.values())
    sh = {o: v / total for o, v in raw.items()} if total > 0 else {}
    h = sh.pop("hand", 0.0)
    if total < th.min_support:          # one-shot forward finds no support: the item moves with the arm, or falls
        in_hand = T if set(it.contacts) == {"hand"} else (U if "hand" in it.contacts else F)
    else:
        in_hand = T if h >= th.hand_hi + th.d_hand else (F if h <= th.hand_lo - th.d_hand else U)
    moving = T if it.falling else tri(max((it.v - th.still_v) / th.d_v, (it.w - th.still_w) / th.d_w), 1.0)
    ranked = sorted(sh.items(), key=lambda kv: -kv[1])
    w1 = ranked[0][1] if ranked else 0.0
    w2 = ranked[1][1] if len(ranked) > 1 else 0.0
    if it.anomaly:
        where, why = None, "anomaly"
    elif in_hand == T:
        where, why = "hand", None
    elif in_hand == U:
        where, why = None, "hand_shared"
    elif moving != F:
        where, why = None, "moving"
    elif total < th.min_support:
        where, why = None, "no_support"
    elif w1 - w2 < th.prim_d:
        where, why = None, "tie"
    else:
        where, why = ranked[0][0], None
    out = {"shares": sh, "hand": h, "total": total, "in_hand": in_hand, "moving": moving, "where": where,
           "why_u": why, "ranked": ranked, "w1": w1, "w2": w2}
    P.cache[key] = out
    return out


def pose_of(P: Phys, scene: Scene, x: str) -> Tuple[Optional[str], List[Tuple[str, float]]]:
    """(label of the stable class the item rests in, or None) and each class's margin rho (rad)."""
    it = P.items[x]
    th = scene.th
    rhos = []
    for c in scene.pose_classes(x):
        tol = math.radians(min(c["tol"], math.degrees(th.pose_tol)))
        rhos.append((c["label"], tol - abs(it.tilt - math.radians(c["phi"]))))
    best = max(rhos, key=lambda lr: lr[1]) if rhos else (None, -1.0)
    return (best[0] if best[1] >= th.pose_d else None), rhos


# ------------------------------------------------------------------------------------------------ registry

Result = Tuple[str, Optional[float], float]          # (T / F / U, rho in physical units or None, delta)


@dataclass
class Predicate:
    name: str
    params: Tuple[str, ...]
    kind: str                                         # state | derived | contract | goal
    doc: str
    fn: Callable[[Phys, Scene, tuple], Result]
    setter: Optional[Callable[..., bool]] = None


REGISTRY: Dict[str, Predicate] = {}
PRED_KIND: Dict[str, str] = {}


def register(p: Predicate, replace: bool = False) -> Predicate:
    """Add a predicate (e.g. a contract predicate such as in_entry) to the registry."""
    if p.name in REGISTRY and not replace:
        raise ValueError(f"predicate {p.name} already registered")
    REGISTRY[p.name] = p
    PRED_KIND[p.name] = p.kind
    return p


def check(P: Phys, scene: Scene, atom: tuple) -> Result:
    p = REGISTRY[atom[0]]
    args = tuple(atom[1:])
    for a in args:                                    # an anomalous item leaves every atom about it undecided
        if a in P.items and P.items[a].anomaly and atom[0] != "anomaly":
            return U, None, 0.0
    return p.fn(P, scene, args)


def value(P: Phys, scene: Scene, atom: tuple) -> str:
    return check(P, scene, atom)[0]


def evaluate(P: Phys, scene: Scene, atoms: Sequence[tuple]) -> Dict[tuple, Tuple[Optional[bool], Optional[float], float]]:
    """{atom: (True / False / None, rho, delta)} — None = undecided (mask it)."""
    out = {}
    for a in atoms:
        v, rho, dl = check(P, scene, a)
        out[tuple(a)] = ({T: True, F: False}.get(v), rho, dl)
    return out


def settled(P: Phys, scene: Scene) -> bool:
    """docs/state-model.md §3.2 for one frame: every item not in the hand is decided at rest."""
    return all(support(P, scene, x)["moving"] == F for x in P.items
               if support(P, scene, x)["in_hand"] != T and not P.items[x].anomaly)


def rot_angle(R1: np.ndarray, R2: np.ndarray) -> float:
    """Geodesic angle between two rotation matrices (rad)."""
    c = (np.trace(np.asarray(R1).T @ np.asarray(R2)) - 1.0) / 2.0
    return float(math.acos(float(np.clip(c, -1.0, 1.0))))


def _r(rho: Optional[float], delta: float) -> Result:
    return tri(rho, delta), rho, delta


def _loc_gate(P: Phys, scene: Scene, x: str) -> Optional[Result]:
    """Location atoms of x: F when it is held, U when its where is undecided (shared with the hand, moving, ...).
    A tie between supports (bridging) is left to each atom's margin: the shared supports are undecided, the rest false."""
    s = support(P, scene, x)
    if s["in_hand"] == T:
        return F, None, scene.th.prim_d
    if s["where"] is None and s["why_u"] != "tie":
        return U, None, scene.th.prim_d
    return None


def _support_margin(P, scene, x: str, s: str, band: float) -> Result:
    g = _loc_gate(P, scene, x)
    if g:
        return g
    sh = support(P, scene, x)["shares"]
    other = max([v for o, v in sh.items() if o != s] or [0.0])
    return _r(sh.get(s, 0.0) - other, band)


def _on(P, scene, args):
    x, s = args
    return _support_margin(P, scene, x, s, scene.th.prim_d)


def _in(P, scene, args):
    x, c = args
    th = scene.th
    sup = _support_margin(P, scene, x, c, th.in_d)
    if c in DRAWERS:
        box = P.items[x].margins.get(f"{c}_box")
        reg = ((t_and(tri(box[0], th.d_pos), tri(box[1], th.d_band)), min(box[0], box[1]), th.d_pos)
               if box is not None else (U, None, th.d_pos))
    elif c == "bowl":
        rim = th.rim_frac * scene.footprint("bowl") / 2
        reg = _r(rim - P.items[x].margins.get("bowl_xy", 1.0), th.d_rim)
    else:
        reg = (T, None, 0.0)
    return t_and(sup[0], reg[0]), (min(sup[1], reg[1]) if sup[1] is not None and reg[1] is not None else None), sup[2]


def _inside(P, scene, args, depth: int = 0):
    """Derived (not stored): x is in drawer d directly, or rests on an item that is inside d, with x's own centre in
    d's box. LIBERO's In is a point-in-box test, so a bottle leaning in a bowl that sits in the drawer is In; the stored
    in() is direct containment only. T still implies LIBERO's In (x's box margin is a conjunct)."""
    x, d = args
    direct = _in(P, scene, (x, d))
    if direct[0] == T or d not in DRAWERS or depth > 3:
        return direct
    y = support(P, scene, x)["where"]
    box = P.items[x].margins.get(f"{d}_box")
    if y not in P.items or y == x or box is None:
        return direct
    th = scene.th
    via = t_and(tri(box[0], th.d_pos), tri(box[1], th.d_band), _inside(P, scene, (y, d), depth + 1)[0])
    return t_or(direct[0], via), direct[1], direct[2]


def _in_hand(P, scene, args):
    _, x = args
    s = support(P, scene, x)
    return s["in_hand"], None, scene.th.d_hand


def _leaning(P, scene, args):
    (x,) = args
    s = support(P, scene, x)
    if s["where"] is None and s["why_u"] in ("moving", "hand_shared", "anomaly"):
        return U, None, scene.th.d_lean
    if s["in_hand"] == T:
        return F, None, scene.th.d_lean
    return _r(s["w2"] - scene.th.lean, scene.th.d_lean)


def _leans_on(P, scene, args):
    x, y = args
    s = support(P, scene, x)
    if s["where"] is None and s["why_u"] in ("moving", "hand_shared", "anomaly"):
        return U, None, scene.th.d_lean
    if s["in_hand"] == T or (s["where"] == y):
        return F, None, scene.th.d_lean
    return _r(s["shares"].get(y, 0.0) - scene.th.lean, scene.th.d_lean)


def _moving(P, scene, args):
    (x,) = args
    it, th = P.items[x], scene.th
    rho = max(it.v - th.still_v, (it.w - th.still_w) * th.d_v / th.d_w)
    return _r(rho, th.d_v)


def _pose(P, scene, args):
    x, k = args
    if support(P, scene, x)["moving"] != F and support(P, scene, x)["in_hand"] != T:
        return U, None, scene.th.pose_d
    rhos = dict(pose_of(P, scene, x)[1])
    if k not in rhos:
        return F, None, scene.th.pose_d
    return _r(rhos[k], scene.th.pose_d)


def _unstable_pose(P, scene, args):
    (x,) = args
    if support(P, scene, x)["moving"] != F and support(P, scene, x)["in_hand"] != T:
        return U, None, scene.th.pose_d
    rhos = [r for _, r in pose_of(P, scene, x)[1]]
    return _r(-max(rhos) if rhos else None, scene.th.pose_d)


def _at(P, scene, args):
    """Centre inside a named region, resting (not held): LIBERO under()'s horizontal box with margin, and its
    height band (0 to 10 cm above the region's top, -5 mm slack) as a second conjunct so that T => LIBERO true."""
    x, r = args
    s = support(P, scene, x)
    if s["in_hand"] == T:
        return F, None, scene.th.d_pos
    if s["moving"] != F or s["in_hand"] == U:
        return U, None, scene.th.d_pos
    m = P.items[x].margins.get(r)
    if m is None:
        return U, None, scene.th.d_pos
    xy, dz = m
    v_xy = tri(xy, scene.th.d_pos)
    v_z = tri(min(dz + 0.005, 0.10 - dz), scene.th.d_band)
    return t_and(v_xy, v_z), xy, scene.th.d_pos


def _centered(P, scene, args):
    x, y = args
    dxy = P.items[x].margins.get(f"{y}_xy")
    return _r(None if dxy is None else scene.th.centered - dxy, scene.th.d_centered)


def _open(P, scene, args):
    return _r(scene.th.open_q - P.joints[args[0]], scene.th.d_open)


def _closed(P, scene, args):
    return _r(P.joints[args[0]] - scene.th.closed_q, scene.th.d_closed)


def _closed_strict(P, scene, args):
    return _r(P.joints[args[0]] - 0.0, scene.th.d_strict_drawer)


def _device_on(P, scene, args):
    return _r(P.joints["knob"] - scene.th.knob_on, scene.th.d_knob)


def _device_off(P, scene, args):
    return _r(scene.th.knob_off - P.joints["knob"], scene.th.d_knob_off)


def _device_off_strict(P, scene, args):
    return _r(0.0 - P.joints["knob"], scene.th.d_strict)


def _in_sweep(P, scene, args):
    """Whether item x's centre lies inside drawer d's open-palm collision zone: -4..28 cm along the pull axis
    from the shut drawer front (16 cm travel + palm footprint), within 16 cm laterally, with the d_pos margin."""
    x, d = args
    j = scene.jid[d]
    b = int(scene.m.jnt_bodyid[j])
    pull = -(np.asarray(scene.d.xmat[b]).reshape(3, 3) @ np.asarray(scene.m.jnt_axis[j]))
    q = float(scene.d.qpos[scene.jq[d]])
    front = np.asarray(scene.d.xpos[b]) - q * pull
    dlt = np.asarray(P.items[x].pos) - front
    u = float(dlt @ pull)
    lat = float(np.linalg.norm(dlt - u * pull))
    return t_and(tri(min(u + 0.04, 0.28 - u), scene.th.d_pos), tri(0.16 - lat, scene.th.d_pos))


def _open_enough(P, scene, args):
    """open(d) and fits(x, d). Whether a part-open drawer is already enough is not modelled (S2 opens it fully)."""
    d, x = args
    v, rho, dl = _open(P, scene, (d,))
    f = scene.fits.get((x, d))
    return (F, None, dl) if f is False else (v if f else t_and(v, U), rho, dl)


def _anomaly(P, scene, args):
    (x,) = args
    return (T if P.items[x].anomaly else F), None, 0.0


# ------------------------------------------------------------------------------------------------ setters

def settle(scene: Scene, steps: int = 300) -> None:
    """Step physics with the robot held where it is (items, drawers and knob move freely)."""
    mj, m, d = scene.mj, scene.m, scene.d
    q0 = np.array(d.qpos[scene.robot_q])
    for _ in range(steps):
        mj.mj_step(m, d)
        d.qpos[scene.robot_q] = q0
        d.qvel[scene.robot_v] = 0.0
    mj.mj_forward(m, d)


def settle_until_still(scene: Scene, max_steps: int = 1500, chunk: int = 150) -> int:
    """Settle in chunks until every item not touching the hand is at rest (or max_steps). Returns the steps used."""
    th, d = scene.th, scene.d
    n = 0
    while n < max_steps:
        settle(scene, chunk)
        n += chunk
        still = all(float(np.linalg.norm(d.qvel[k:k + 3])) < th.still_v - th.d_v and
                    float(np.linalg.norm(d.qvel[k + 3:k + 6])) < th.still_w - th.d_w for k in scene.dof.values())
        if still:
            break
    return n


def _quat_from_R(R: np.ndarray) -> np.ndarray:
    q = np.zeros(4)
    scene_mj = __import__("mujoco")
    scene_mj.mju_mat2Quat(q, np.asarray(R, float).reshape(9))
    return q


def _R_up(u_body: np.ndarray, yaw: float) -> np.ndarray:
    """World rotation of the body that turns its direction u_body to world +z, then yaws by `yaw`."""
    u = u_body / np.linalg.norm(u_body)
    z = np.array([0, 0, 1.0])
    v = np.cross(u, z)
    s, c = np.linalg.norm(v), float(u @ z)
    if s < 1e-9:
        R0 = np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    else:
        K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]) / s
        ang = math.atan2(s, c)
        R0 = np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K
    Rz = np.array([[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]])
    return Rz @ R0


def _target_area(scene: Scene, target: str) -> Optional[Tuple[np.ndarray, np.ndarray, float]]:
    """(xy low, xy high, z of the surface) where an item can be dropped for `target`."""
    lo, hi = scene.table_box
    if target == "table":
        return lo[:2] + 0.08, hi[:2] - 0.08, float(hi[2])
    if target == "floor":
        return lo[:2] - 0.25, lo[:2] - 0.1, 0.0
    target = {"cabinet_top": "cabinet_top_side", "rack": "rack_region", "stove": "stove_cook"}.get(target, target)
    if target in REGIONS and target in scene.site:
        c, R, size = _site_frame(scene, target)
        half = np.abs(R[:2, :2]) @ size[:2]
        return c[:2] - 0.6 * half, c[:2] + 0.6 * half, float(c[2] + size[2])
    if target in DRAWERS and f"{target}_box" in scene.site:
        c, R, size = _site_frame(scene, f"{target}_box")
        half = np.abs(R @ size)
        return c[:2] - 0.3 * half[:2], c[:2] + 0.3 * half[:2], float(c[2] - half[2] + 0.01)
    box = scene.part_box(target)
    if box is None:
        return None
    blo, bhi = box
    mid, half = (blo + bhi) / 2, (bhi - blo) / 2
    return mid[:2] - 0.3 * half[:2], mid[:2] + 0.3 * half[:2], float(bhi[2])


def place(scene: Scene, x: str, target: str, pose: Optional[str] = None, rng=None, tries: int = 12,
          steps: int = 1500, verify: Optional[tuple] = None) -> bool:
    """Drop item x onto / into `target` (a support part, drawer or region) in pose class `pose` (default upright),
    settle, and return whether `verify` (default the matching atom) holds afterwards."""
    mj, m, d = scene.mj, scene.m, scene.d
    rng = rng or np.random.default_rng(0)
    area = _target_area(scene, target)
    if area is None:
        return False
    xy_lo, xy_hi, z0 = area
    P_body, com = scene.item_points(x)
    classes = scene.pose_classes(x)
    order = ([c for c in classes if c["label"] == pose] if pose else
             sorted(classes, key=lambda c: (c["label"] != "upright", c["phi"]))) or [{"phi": 0.0, "label": "upright"}]
    if verify is None:
        verify = (("at", x, target) if target in REGIONS else ("in", x, target) if target in DRAWERS or
                  (target == "bowl" and x in ("cheese", "wine")) else ("on", x, target))
    qa, va = scene.qadr[x], scene.dof[x]
    snap = (d.qpos.copy(), d.qvel.copy())
    for t in range(tries):
        cls = order[t % len(order)]
        phi = math.radians(cls["phi"])
        u_body = np.array([math.sin(phi), 0.0, math.cos(phi)])     # a direction with flip angle phi (azimuth 0)
        d.qpos[:], d.qvel[:] = snap[0], snap[1]
        R = _R_up(u_body, float(rng.uniform(0, 2 * np.pi)))
        low = float(np.min((P_body - 0) @ R.T, axis=0)[2])          # lowest point below the body origin
        xy = rng.uniform(xy_lo, xy_hi)
        d.qpos[qa:qa + 3] = [xy[0], xy[1], z0 - low + 0.004 + 0.01 * (t // len(order))]   # higher on each round
        d.qpos[qa + 3:qa + 7] = _quat_from_R(R)
        d.qvel[va:va + 6] = 0.0
        mj.mj_forward(m, d)
        if any(scene.item_of.get(int(m.geom_bodyid[d.contact.geom1[i]])) == x or
               scene.item_of.get(int(m.geom_bodyid[d.contact.geom2[i]])) == x
               for i in range(d.ncon) if d.contact.dist[i] < -0.003):
            continue                                                   # starts inside something: another spot
        settle_until_still(scene, steps)
        P = extract(scene)
        if value(P, scene, verify) == T and (pose is None or value(P, scene, ("pose", x, pose)) == T):
            return True
    d.qpos[:], d.qvel[:] = snap[0], snap[1]
    mj.mj_forward(m, d)
    return False


def _set_joint(scene: Scene, j: str, q: float, steps: int = 50) -> None:
    lo, hi = scene.jrange.get(j, (-np.inf, np.inf))
    scene.d.qpos[scene.jq[j]] = float(np.clip(q, lo + 1e-3, hi - 1e-3))
    scene.d.qvel[:] = 0.0
    settle(scene, steps)


JOINT_SET = {"open": (-0.155, -0.0), "closed": (0.0017, -0.155), "closed_strict": (0.0017, -0.155),
             "device_on": (0.8, -0.05), "device_off": (-0.05, 0.8), "device_off_strict": (-0.05, 0.8)}


def set_atom(scene: Scene, atom: tuple, want: bool = True, rng=None) -> bool:
    """Make `atom` true (want=True) or false in simulation and verify it (docs/state-model.md §4.0: the setter that
    gate interventions do(c) and data generation need). Returns success."""
    name, args = atom[0], tuple(atom[1:])
    if name in JOINT_SET:
        j = "knob" if name.startswith("device") else args[0]
        _set_joint(scene, j, JOINT_SET[name][0 if want else 1])
        return value(extract(scene), scene, atom) == (T if want else F)
    if name in ("on", "in", "at") and want:
        return place(scene, args[0], args[1], rng=rng, verify=atom)
    if name in ("on", "in", "at") and not want:
        return place(scene, args[0], "table", rng=rng, verify=("on", args[0], "table")) and \
            value(extract(scene), scene, atom) == F
    if name == "pose" and want:
        x, k = args
        P = extract(scene)
        s = support(P, scene, x)["where"] or "table"
        return place(scene, x, s if s not in ("hand",) else "table", pose=k, rng=rng)
    raise ValueError(f"no setter for {atom}: {REGISTRY[name].doc if name in REGISTRY else 'unknown predicate'}")


# ------------------------------------------------------------------------------------------------ registry contents

for _p in (
    Predicate("on", ("item", "support"), "state", "s is x's main support (largest share of the upward force, "
              "margin over the next); s may be any part: table, floor, plate, bowl, stove, cabinet_top, rack, robot_arm, "
              "another item. Not required upright (pose is separate).", _on, None),
    Predicate("in", ("item", "container"), "state", "drawer: supported by the drawer and centre inside LIBERO's drawer "
              "region box; bowl: supported by the bowl and centre within its rim.", _in, None),
    Predicate("in_hand", ("hand", "item"), "state", "the hand carries the item's weight (>= 0.9 + d); falls back to "
              "contacts (touching only the hand) when the one-shot force estimate finds no support. Observation only.",
              _in_hand, None),
    Predicate("pose", ("item", "pose_class"), "state", "the item rests on a stable face of class k (upright / side / "
              "inverted / other_xx), computed from its collision geometry (§4.8).", _pose, None),
    Predicate("open", ("drawer",), "state", "aligned with LIBERO: q < -0.14.", _open, None),
    Predicate("closed", ("drawer",), "state", "pushed in: q >= -0.01 (a reset drawer at 0.000 is closed; a pushed one "
              "may bounce back to about -0.005).",
              _closed, None),
    Predicate("device_on", ("device",), "state", "LIBERO turn_on: knob q >= 0.5.", _device_on, None),
    Predicate("device_off", ("device",), "state", "knob turned back to zero: q <= 0.02 (a reset knob is off); "
              "0.02 < q < 0.5 is half turned.", _device_off, None),
    Predicate("leaning", ("item",), "derived", "a second non-hand support carries >= 0.1 of the weight.", _leaning, None),
    Predicate("leans_on", ("item", "support"), "derived", "y carries >= 0.1 of x's weight and is not its main support.",
              _leans_on, None),
    Predicate("unstable_pose", ("item",), "derived", "not resting on any stable face (held up by something else).",
              _unstable_pose, None),
    Predicate("moving", ("item",), "derived", "speed above 5 mm/s or 0.1 rad/s.", _moving, None),
    Predicate("at", ("item", "region"), "state", "centre inside a named map region and resting (not held): LIBERO "
              "under()'s horizontal box with margin and its height band.", _at, None),
    Predicate("anomaly", ("item",), "state", "out of the workspace, penetrating, or at rest without support (§4.7).",
              _anomaly, None),
    Predicate("centered", ("item", "support"), "goal", "horizontal centre distance < 3 cm (LIBERO check_ontop).",
              _centered, None),
    Predicate("closed_strict", ("drawer",), "goal", "LIBERO close: q > 0 (strict).", _closed_strict, None),
    Predicate("device_off_strict", ("device",), "goal", "LIBERO turn_off: knob q < 0 (strict).", _device_off_strict,
              None),
    Predicate("inside", ("item", "drawer"), "derived", "in the drawer directly or on an item that is inside it, centre "
              "in the drawer's box (LIBERO's In is point-in-box); the old vocabulary's in(x, drawer).", _inside, None),
    Predicate("open_enough", ("drawer", "item"), "contract", "can x go in: the drawer is open and x fits in it "
              "(scene.fits, a static fact from a physical placement test; undecided when unknown).", _open_enough, None),
    Predicate("in_sweep", ("item", "drawer"), "contract", "item centre is inside the drawer's open-palm collision "
              "zone (-4..28 cm along the pull axis from the shut front, <= 16 cm laterally).", _in_sweep, None),
):
    register(_p)
for _n in ("on", "in", "at", "pose") + tuple(JOINT_SET):
    if _n in REGISTRY:
        REGISTRY[_n].setter = set_atom


# ------------------------------------------------------------------------------------------------ vocabulary, goals

SUPPORTS = ("table", "floor", "plate", "bowl", "stove", "cabinet_top", "rack")


def vocabulary(scene: Scene, pro: bool = True) -> List[tuple]:
    """Atoms to label in this scene (new semantics). Supports include the floor; items may support each other."""
    out: List[tuple] = []
    items = scene.items if pro else tuple(x for x in scene.items if x != "plate")
    for x in scene.items:
        if x in items:
            out.append(("in_hand", HAND, x))
        for s in SUPPORTS + tuple(i for i in scene.items if i not in ("plate", "bowl")):
            if s != x:
                out.append(("on", x, s))
        for d in DRAWERS:
            if d in scene.jq:
                out.append(("in", x, d))
                out.append(("in_sweep", x, d))
        if x in ("cheese", "wine"):
            out.append(("in", x, "bowl"))
        for c in scene.pose_classes(x):
            out.append(("pose", x, c["label"]))
        out += [("leaning", x), ("anomaly", x)]
        if "stove_front" in scene.site:
            out.append(("at", x, "stove_front"))
    for d in DRAWERS:
        if d in scene.jq:
            out += [("open", d), ("closed", d)]
    if "knob" in scene.jq:
        out += [("device_on", "stove"), ("device_off", "stove")]
    return out


def compile_goal(literals: Sequence[tuple]) -> List[tuple]:
    """Goal literals in the old vocabulary (swm.libero_pro.parse_goal) -> atoms that must all be T. Because T needs
    rho >= delta > 0 and each atom includes the checker's own condition, a T goal implies LIBERO's checker is true."""
    out: List[tuple] = []
    for lit in literals:
        lit = tuple(lit)
        if lit[:2] == ("not", "device_on"):
            out.append(("device_off_strict", lit[2]))
        elif lit[0] == "closed":
            out.append(("closed_strict", lit[1]))
        elif lit[0] in ("open", "device_on"):
            out.append(lit)
        elif lit[0] == "in" and lit[2] == "bowl":
            out += [("in", lit[1], "bowl"), ("centered", lit[1], "bowl")]
        elif lit[0] == "in":
            out.append(lit)
        elif lit[0] == "on":
            x, s = lit[1], lit[2]
            region = {"stove_front": "stove_front", "stove": "stove_cook", "cabinet_top": "cabinet_top_side",
                      "rack": "rack_region"}.get(s)
            if s == "stove_front":
                out.append(("at", x, "stove_front"))
            elif region:
                out += [("at", x, region), ("on", x, s)]
            elif s in ("plate", "bowl"):
                out += [("on", x, s), ("centered", x, s)]
            else:
                out.append(("on", x, s))
        else:
            raise ValueError(f"cannot compile goal literal {lit}")
    return out


def goal_value(P: Phys, scene: Scene, compiled: Sequence[tuple]) -> str:
    return t_and(*[value(P, scene, a) for a in compiled])


PLANNING_EXTRA = ("closed_strict", "device_off_strict")


def to_symbolic(P: Phys, scene: Scene, atoms: Optional[Sequence[tuple]] = None):
    """The state as swm.state.SymbolicState for planning: atoms judged T in `relations`, U in `unknown`, F left out.
    Default atoms: vocabulary(scene) plus the strict goal predicates on the drawers and the stove. Static facts
    (libero_scene.statics) are added by the caller, as before."""
    from .state import SymbolicState
    if atoms is None:
        atoms = list(vocabulary(scene))
        atoms += [("closed_strict", d) for d in DRAWERS if d in scene.jq]
        if "knob" in scene.jq:
            atoms.append(("device_off_strict", "stove"))
    rel, unk = set(), set()
    for a in atoms:
        v = value(P, scene, a)
        if v == T:
            rel.add(tuple(a))
        elif v == U:
            unk.add(tuple(a))
    return SymbolicState(frozenset(rel), frozenset(unk))


def old_vocabulary_value(P: Phys, scene: Scene, atom: tuple) -> str:
    """An atom of the old (LIBERO-checker) vocabulary judged with the new definitions (docs/state-model.md §4.2, §9.3):
    on(x, stove_front) -> at(x, stove_front); on / in by support; open / closed aligned with LIBERO."""
    atom = tuple(atom)
    if atom[0] == "on" and atom[2] == "stove_front":
        return value(P, scene, ("at", atom[1], "stove_front"))
    if atom[0] == "in" and atom[2] in DRAWERS:          # LIBERO's In(x, drawer) also holds through a bowl in it
        return value(P, scene, ("inside", atom[1], atom[2]))
    return value(P, scene, atom)
