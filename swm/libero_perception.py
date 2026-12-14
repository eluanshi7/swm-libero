"""Perception without the oracle (DESIGN §10.9): how much of SWM survives when the symbolic state comes from
cameras instead of the simulator's object poses?

Stage 1 (this module): *geometric* grounding — RGB-D + instance masks from LIBERO's two cameras (agentview and the
wrist camera), back-projected to per-object point clouds; predicates by geometry with an "unknown" band near every
threshold (DESIGN §3.4: rather U than wrong). The masks still come from the simulator here, so this stage measures
the error of the geometric inference itself; a learned detector / segmenter replaces them in stage 2.

  collect   (macOS or Linux, physics only)  random legal skill sequences → states: qpos + oracle predicates
  evaluate  (Linux: MuJoCo needs OpenGL)    render, perceive, compare with the oracle per predicate

    MUJOCO_GL=disable .venv-libero/bin/python -m swm.libero_perception collect n=40 procs=12
    MUJOCO_GL=osmesa python -m swm.libero_perception evaluate          # on the PPU (source env.sh)
"""
from __future__ import annotations

import json
import os
import random
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

from .libero_scene import DRAWERS, ITEMS, LIB, OBJECTS

OUT = "docs/libero/perception"
SHOWN = ("on", "in", "in_hand", "open", "closed", "device_on")
DECISION = SHOWN                              # all of these appear in the KB's preconditions or goals


# ------------------------------------------------------------------------------ stage 0: collect states

def collect_episode(seed: int, layout: bool, steps: int = 10) -> List[dict]:
    """Random walk over KB-legal skills (failures included) in physics; one record per skill."""
    from .libero_eval import Episode
    from .prior_domain import PriorDomain
    rng = random.Random(seed)
    kb = PriorDomain()
    ep = Episode(seed, layout=layout)
    out = []

    def rec(tag):
        s = ep.observe()
        out.append({"seed": seed, "layout": layout, "k": len(out), "after": tag,
                    "qpos": ep.w.env.sim.data.qpos.copy().tolist(), "qvel": ep.w.env.sim.data.qvel.copy().tolist(),
                    "atoms": sorted(list(a) for a in s.relations if a[0] in SHOWN)})
    rec("start")
    for _ in range(steps):
        s = ep.observe()
        legal = [(a, args) for a, args in kb.applicable(s, OBJECTS)
                 if a in ("pick_on", "pick_in", "place_on", "place_in", "open", "close", "rotate_on", "rotate_off")
                 and not any(x in ("middle_drawer", "bottom_drawer", "rack") for x in args)]
        if not legal:
            break
        a, args = rng.choice(sorted(legal))
        try:
            ep.w.execute(a, args)
        except NotImplementedError:
            continue
        rec(f"{a}({','.join(args)})")
    return out


def _collect_job(a):
    return collect_episode(*a)


def collect(n: int = 40, procs: int = 12, outdir: str = OUT) -> str:
    from multiprocessing import get_context
    jobs = [(1000 + i, i % 2 == 0) for i in range(n)]               # half custom layout, half LIBERO's own
    t0 = time.time()
    with get_context("spawn").Pool(procs) as pool:
        recs = [r for ep in pool.imap_unordered(_collect_job, jobs) for r in ep]
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, "states-v0.json")
    with open(path, "w") as f:
        json.dump({"n_episodes": n, "seconds": round(time.time() - t0), "states": recs}, f)
    print(f"{len(recs)} states from {n} episodes in {time.time() - t0:.0f}s → {path}", flush=True)
    return path


# ------------------------------------------------------------------------------ stage 1: geometric perception

CAMS = ("agentview", "robot0_eye_in_hand")
RES = 256
SUPPORT_BODIES = {"plate": "plate_1_main", "cabinet_top": "wooden_cabinet_1_main", "stove": "flat_stove_1_burner_plate",
                  "table": "table"}
DRAWER_BODIES = {d: f"wooden_cabinet_1_cabinet_{r}" for d, r in DRAWERS.items()}
MIN_PTS = 15                                   # fewer points than this: the object is not seen
RAYCAST = True                                 # points by ray casting (exact masks); rendering only for RGB cues
RAY_RES = 128                                  # rays per camera side (LIBERO's cameras are 128 x 128)


class Perceiver:
    """Per-object point clouds from RGB-D + instance masks of the two cameras; predicates by geometry with an
    unknown band around every threshold. Proprioception (end-effector position, finger gap) is allowed."""

    HANDS = ("bowl", "cheese", "wine")               # items perceived as possibly held
    IN_BOWL = ("cheese",)                            # items that can be in the bowl
    SUPPORT_NAMES = ("table", "plate", "stove", "cabinet_top")
    SPECIAL_NAMES = ()                               # supports decided by _special_on (stage 2, LIBERO-PRO: rack)
    UNSEEN_UNKNOWN = False                           # stage 2: on(x, a support not seen now) is unknown, not false
    EMPTY_GAP = 0.0                                  # stage 2: fingers closer than this hold nothing (proprioception)

    def __init__(self, world, th: Optional[dict] = None):
        self.w, self.sim = world, world.env.sim
        self.th = th or {}                      # calibrated thresholds (see calibrate); defaults otherwise
        m = self.sim.model
        names = [m.body_id2name(i) or "" for i in range(m.nbody)]
        def root(b):                            # the object / fixture-part body a geom belongs to
            while b > 0:
                n = names[b]
                if n == "table" or n.endswith("_main") or n.startswith("wooden_cabinet_1_cabinet_") or n in (
                        "flat_stove_1_burner_plate", "flat_stove_1_burner"):
                    return n
                b = m.body_parentid[b]
            return ""
        self.geom_owner = np.array([root(m.geom_bodyid[g]) for g in range(m.ngeom)], dtype=object)
        from robosuite.utils import camera_utils as CU
        self.CU = CU

    def _render(self, cam: str):
        """RGB, metric depth and (object id, type) segmentation with MuJoCo's own Renderer: robosuite's segmentation
        path overflows uint8 under numpy 2. Images come out top-down, i.e. like robosuite's after its [::-1]."""
        import mujoco
        if not hasattr(self, "_r"):
            m = self.sim.model._model
            m.vis.quality.offsamples = 0        # no multisampling: it blends the id-encoding colours at edges
            self._r = mujoco.Renderer(m, RES, RES)
        r, d = self._r, self.sim.data._data
        r.update_scene(d, camera=cam)
        rgb = r.render().copy()
        r.enable_depth_rendering(); r.update_scene(d, camera=cam); depth = r.render().copy(); r.disable_depth_rendering()
        seg = self._segment(r, d, cam)
        return rgb, depth, seg

    @staticmethod
    def _segment(r, d, cam: str) -> np.ndarray:
        """mujoco.Renderer's segmentation, but tolerant: under OSMesa a few pixels come back in a plain colour rather
        than an id colour, and Renderer.render then fails on the lookup. Those pixels become (-1, -1)."""
        from mujoco import _enums, _render
        r.update_scene(d, camera=cam)
        flags = r._scene.flags.copy()
        r._scene.flags[_enums.mjtRndFlag.mjRND_SEGMENT] = True
        r._scene.flags[_enums.mjtRndFlag.mjRND_IDCOLOR] = True
        r._gl_context.make_current()
        buf = np.empty((r.height, r.width, 3), dtype=np.uint8)
        _render.mjr_render(r._rect, r._scene, r._mjr_context)
        _render.mjr_readPixels(buf, None, r._rect, r._mjr_context)
        np.copyto(r._scene.flags, flags)
        img = buf.astype(np.uint32)
        segimage = img[..., 0] + img[..., 1] * 256 + img[..., 2] * 65536
        n = r._scene.ngeom
        table = np.full((n + 1, 2), -1, dtype=np.int32)
        for g in r._scene.geoms[:n]:
            if g.segid != -1:
                table[g.segid + 1] = (g.objid, g.objtype)
        out = np.full(segimage.shape + (2,), -1, dtype=np.int32)
        ok = segimage <= n
        out[ok] = table[segimage[ok]]
        return np.flipud(out)

    def _raycast(self, cam: str) -> Tuple[np.ndarray, np.ndarray]:
        """A perfect RGB-D + instance-mask camera without OpenGL: one ray per pixel from the camera (mj_multiRay),
        visual geoms only (group 1, what a camera sees). Returns (world points, geom id) of the hits. Used because
        MuJoCo 2.3.7 under OSMesa ignores the segmentation flag (it returns shaded colours), and it also runs on
        macOS, where MuJoCo cannot render at all."""
        import mujoco
        m, d = self.sim.model._model, self.sim.data._data
        cid = m.camera(cam).id
        pos, R = d.cam_xpos[cid].copy(), d.cam_xmat[cid].reshape(3, 3)
        ys, xs = np.mgrid[0:RAY_RES, 0:RAY_RES]
        f = (RAY_RES / 2) / np.tan(np.deg2rad(m.cam_fovy[cid]) / 2)
        cam = np.stack([(xs.ravel() + 0.5 - RAY_RES / 2) / f, -(ys.ravel() + 0.5 - RAY_RES / 2) / f,
                        -np.ones(RAY_RES * RAY_RES)], 1)
        dirs = cam @ R.T
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        grp = np.array([0, 1, 0, 0, 0, 0], dtype=np.uint8)
        one = np.zeros(1, dtype=np.int32)
        geomid = np.full(len(dirs), -1, dtype=np.int32)
        dist = np.full(len(dirs), -1.0)
        for i, v in enumerate(dirs):            # mj_multiRay's Python binding is broken in 2.3.7; mj_ray is fast
            dist[i] = mujoco.mj_ray(m, d, pos, v, grp, 1, -1, one)
            geomid[i] = one[0]
        hit = (dist >= 0) & (geomid >= 0)
        return pos + dirs[hit] * dist[hit, None], geomid[hit]

    def clouds(self) -> Dict[str, np.ndarray]:
        pts: Dict[str, list] = {}
        self.last_rgb = {}
        if RAYCAST:
            for cam in CAMS:
                world, gid = self._raycast(cam)
                owner = self.geom_owner[gid]
                for o in set(owner):
                    if o:
                        pts.setdefault(o, []).append(world[owner == o])
            return {o: np.concatenate(v) for o, v in pts.items()}
        for cam in CAMS:
            rgb, z, seg = self._render(cam)
            T = np.linalg.inv(self.CU.get_camera_transform_matrix(self.sim, cam, RES, RES))
            ys, xs = np.mgrid[0:RES, 0:RES]
            zz = z.ravel()                                  # same maths as robosuite's transform_from_pixels_to_world,
            cam_pts = np.stack([xs.ravel() * zz, ys.ravel() * zz, zz, np.ones_like(zz)], 1)   # on the pixel grid
            world = (cam_pts @ T.T)[:, :3]
            gid = seg[..., 0].ravel()
            ok = (seg[..., 1].ravel() == 5) & (gid >= 0)                     # mjOBJ_GEOM
            owner = self.geom_owner[np.clip(gid, 0, len(self.geom_owner) - 1)]
            for o in set(owner[ok]):
                if o:
                    pts.setdefault(o, []).append(world[ok & (owner == o)])
            self.last_rgb[cam] = rgb
        return {o: np.concatenate(v) for o, v in pts.items()}

    def stove_on(self) -> Optional[bool]:
        """The burner's visual site appears (red) when the stove is on: red fraction in the burner's pixels."""
        if "agentview" not in self.last_rgb:
            try:
                from .libero_seg import render_rgbd   # robosuite's context: a mujoco.Renderer per world breaks
                self.last_rgb["agentview"] = render_rgbd(self.sim, "agentview", RES)[0]   # after the first (OSMesa)
            except Exception:                   # noqa: BLE001 — no OpenGL (macOS, MUJOCO_GL=disable): unknown
                return None
        m = self.sim.model
        site = m.site_name2id("flat_stove_1_burner") if "flat_stove_1_burner" in [m.site_id2name(i) for i in range(m.nsite)] else None
        cam = "agentview"
        T = self.CU.get_camera_transform_matrix(self.sim, cam, RES, RES)
        c = self.sim.data.body_xpos[m.body_name2id("flat_stove_1_burner_plate")] if site is None else self.sim.data.site_xpos[site]
        px = self.CU.project_points_from_world_to_camera(np.array([c]), T, RES, RES)[0]
        r, col = int(px[0]), int(px[1])
        patch = self.last_rgb[cam][max(0, r - 6):r + 7, max(0, col - 6):col + 7].reshape(-1, 3).astype(float)
        if len(patch) == 0:
            return None
        red = float(np.mean((patch[:, 0] > 120) & (patch[:, 0] > 1.6 * patch[:, 1]) & (patch[:, 0] > 1.6 * patch[:, 2])))
        self._red = red
        lo, hi = self.th.get("stove", (0.05, 0.25))
        return True if red > hi else (False if red < lo else None)

    # The three cues below read per-drawer clouds and fixture joints (stage 1); stage 2 (libero_seg.SegPerceiver)
    # overrides them with cabinet-mask geometry.

    @staticmethod
    def _support_top(q: np.ndarray) -> Tuple[float, np.ndarray]:
        """Top height of a support and the points of its top surface."""
        top = float(np.percentile(q[:, 2], 98))
        return top, q[q[:, 2] > top - 0.01]

    def _drawer_disp(self, d: str, P: Dict[str, np.ndarray]) -> Optional[float]:
        q, cab = P.get(DRAWER_BODIES[d]), P.get("wooden_cabinet_1_main")
        if q is None or len(q) < MIN_PTS or cab is None or len(cab) < MIN_PTS:
            return None
        # pull direction = minus the drawer's slide axis in the world (map knowledge: the cabinet's structure,
        # not its state; LIBERO opens a drawer towards negative joint values). Opening = how far the drawer's
        # front reaches beyond the cabinet's front along it.
        m, dd = self.sim.model, self.sim.data
        j = m.joint_name2id(f"wooden_cabinet_1_{DRAWERS[d]}_level")
        axis = -(dd.xmat[m.jnt_bodyid[j]].reshape(3, 3) @ m.jnt_axis[j])
        return float(np.percentile(q @ axis, 98) - np.percentile(cab @ axis, 98))

    def _in_drawer(self, d: str, P: Dict[str, np.ndarray], c: np.ndarray, bottom: float) -> Optional[bool]:
        """Inside the drawer body's box: True / None (near the boundary or drawer unseen) / False."""
        dq = P.get(DRAWER_BODIES[d])
        if dq is None or len(dq) < MIN_PTS:
            return None
        lo, hi = dq.min(0), dq.max(0)
        inside = np.all((c[:2] > lo[:2] + 0.01) & (c[:2] < hi[:2] - 0.01)) and lo[2] - 0.01 < bottom < hi[2]
        near = np.all((c[:2] > lo[:2] - 0.02) & (c[:2] < hi[:2] + 0.02)) and lo[2] - 0.03 < bottom < hi[2] + 0.02
        return True if inside else (None if near else False)

    def _extra_supports(self, P: Dict[str, np.ndarray], z_table: float) -> dict:
        """More supports as {name: (top, footprint)} (stage 2, LIBERO-PRO: the region in front of the stove)."""
        return {}

    def _special_on(self, x: str, P: Dict[str, np.ndarray], c: np.ndarray, bottom: float, z_table: float) -> dict:
        """{support: True / None / False} for supports that are not a flat top (stage 2, LIBERO-PRO: the rack)."""
        return {}

    def perceive(self) -> Tuple[set, set]:
        """-> (true atoms, unknown atoms) over the predicates in SHOWN; everything else is false."""
        P = self.clouds()
        T, U = set(), set()
        self.features = feats = {}
        def put(atom, v):
            (T.add(atom) if v is True else U.add(atom) if v is None else None)
        def band(x, lo, hi):                    # True above hi, False below lo, None in between
            return True if x >= hi else (False if x <= lo else None)
        table = P.get("table")
        z_table = float(np.percentile(table[:, 2], 90)) if table is not None and len(table) > MIN_PTS else 0.90
        # supports: top height and footprint from their own points
        sup = {}
        for s, body in SUPPORT_BODIES.items():
            q = P.get(body)
            if s == "table":
                sup[s] = (z_table, None)
            elif q is not None and len(q) > MIN_PTS:
                top, surf = self._support_top(q)
                sup[s] = (top, (surf[:, 0].min(), surf[:, 0].max(), surf[:, 1].min(), surf[:, 1].max()))
        sup.update(self._extra_supports(P, z_table))
        # drawers: how far each drawer's front reaches beyond the cabinet's front along the pull direction
        for d in DRAWERS:
            disp = self._drawer_disp(d, P)
            if disp is None:
                put(("open", d), None); put(("closed", d), None)
                continue
            feats[f"disp_{d}"] = disp
            o = band(disp, *self.th.get("drawer", (0.02, 0.04)))
            put(("open", d), o); put(("closed", d), None if o is None else (not o))
        # stove
        put(("device_on", "stove"), self.stove_on())
        feats["stove_red"] = getattr(self, "_red", None)
        # hand
        eef = self.w.eef
        gap = self.w.finger_gap()
        empty = gap < self.EMPTY_GAP
        for x in self.HANDS:
            q = P.get(LIB[x] + "_main")
            if q is None or len(q) < MIN_PTS:
                put(("in_hand", "right", x), None if gap < 0.075 and not empty else False)
                continue
            dist = float(np.linalg.norm(q.mean(0) - eef))
            lifted = float(q[:, 2].min()) - z_table
            if empty or gap >= 0.077 or dist > 0.14:
                put(("in_hand", "right", x), False)
            elif 0.004 < gap < 0.075 and dist < 0.09 and lifted > 0.03:
                put(("in_hand", "right", x), True)
            else:
                put(("in_hand", "right", x), None)
        held = {a[2] for a in T if a[0] == "in_hand"}
        # locations of items
        for x in ITEMS:
            q = P.get(LIB[x] + "_main")
            if x in held:
                continue
            if q is None or len(q) < MIN_PTS:
                for s in self.SUPPORT_NAMES + self.SPECIAL_NAMES:
                    if s != x:
                        put(("on", x, s), None)
                for d in DRAWERS:
                    put(("in", x, d), None)
                if x in self.IN_BOWL:
                    put(("in", x, "bowl"), None)
                continue
            bottom, c = float(np.percentile(q[:, 2], 2)), q.mean(0)
            placed = False
            # in a drawer
            for d in DRAWERS:
                v = self._in_drawer(d, P, c, bottom)
                put(("in", x, d), v)
                placed |= v is True
            # in the bowl
            if x in self.IN_BOWL:
                bq = P.get(LIB["bowl"] + "_main")
                if bq is not None and len(bq) > MIN_PTS:
                    r = float(np.linalg.norm(c[:2] - bq.mean(0)[:2]))
                    v = band(-r, -0.07, -0.05) if bottom < float(bq[:, 2].max()) + 0.02 else False
                    put(("in", x, "bowl"), v)
                    placed |= v is True
                else:
                    put(("in", x, "bowl"), None)
            for s, v in self._special_on(x, P, c, bottom, z_table).items():
                put(("on", x, s), v)
                placed |= v is True
            # on a support: bottom at the support's top, centre over its footprint; the highest such support wins
            cands = []
            for s, (top, fp) in sup.items():
                if s == x:
                    continue
                dz = abs(bottom - top)
                over = True if fp is None else (fp[0] - 0.01 < c[0] < fp[1] + 0.01 and fp[2] - 0.01 < c[1] < fp[3] + 0.01)
                if dz < 0.02 and over:
                    cands.append((top, s, True))
                elif dz < 0.035 and over:
                    cands.append((top, s, None))
            best = max(cands)[1] if cands and not placed else None
            for s in self.SUPPORT_NAMES:
                if s == x:
                    continue
                v = next((val for top, ss, val in cands if ss == s), None if self.UNSEEN_UNKNOWN and s not in sup else False)
                if placed or (best is not None and s != best and any(vv is True for _, ss, vv in cands if ss == best)):
                    v = False
                put(("on", x, s), v)
        return T, U


DEFAULT_TH = {"drawer": (0.0439, 0.1331)}       # calibrated on the even episodes of states-v0 (split_report)


class PerceivedObserver:
    """S2's observation from the cameras instead of the simulator (DESIGN §10.9, §10.11): perception + a prior for
    what it leaves unknown — the action model's prediction when the runner passes one to note_action (filtering),
    otherwise inertia (the last decided value, unless the last action touched one of the atom's objects).
    Returns a SymbolicState whose `unknown` holds what is still undecided; planning treats unknown as not true."""

    def __init__(self, world, th: Optional[dict] = None, cls=None, pro: bool = False):
        self.w, self.th = world, th or DEFAULT_TH
        self.cls, self.pro = cls or Perceiver, pro       # cls: libero_seg.SegPerceiver for stage 2
        self.last: Dict[tuple, bool] = {}
        self.touched: set = set()

    def note_action(self, args, predicted=None) -> None:
        """`predicted`: the state the action model expects after this action. When given, it is the prior for
        every atom perception leaves unknown (filtering), instead of inertia: inertia cannot fill atoms of the
        objects the action touched, and the hand is touched by every action, so one unseen in_hand atom (the
        item hidden by the gripper) left the hand neither full nor free and no plan existed (2026-12-05)."""
        self.touched = set(args)
        self.pred = None if predicted is None else set(predicted.relations)

    def observe(self, statics: set):
        from .state import SymbolicState
        T, U = self.cls(self.w, self.th).perceive()
        pred, self.pred = getattr(self, "pred", None), None
        for a in list(U):
            if pred is not None:
                U.discard(a)
                if a in pred:
                    T.add(a)
            elif a in self.last and not (set(a[1:]) & self.touched):
                U.discard(a)
                if self.last[a]:
                    T.add(a)
        for a in grounded_atoms(self.pro):
            if a not in U:
                self.last[a] = a in T
        self.touched = set()
        return SymbolicState(frozenset(T | statics), frozenset(U))


def grounded_atoms(pro: bool = False) -> List[tuple]:
    """The atoms perception decides. pro: LIBERO-PRO's vocabulary as well (the plate can be held; the rack and the
    region in front of the stove are supports; the wine bottle can be in the bowl too)."""
    out = [("in_hand", "right", x) for x in ("bowl", "cheese", "wine") + (("plate",) if pro else ())]
    out += [(p, d) for d in DRAWERS for p in ("open", "closed")] + [("device_on", "stove")]
    sups = ("table", "plate", "stove", "cabinet_top") + (("stove_front", "rack") if pro else ())
    for x in ITEMS:
        out += [("on", x, s) for s in sups if s != x]
        out += [("in", x, d) for d in DRAWERS]
    out += [("in", x, "bowl") for x in (("cheese", "wine") if pro else ("cheese",))]
    return out


def _pro(rows: List[dict]) -> bool:
    return bool(rows) and bool(rows[0].get("pro"))


def _evaluate_chunk(states: List[dict], th: Optional[dict] = None, seg: int = 0) -> List[dict]:
    from .libero_world import LiberoWorld
    worlds: Dict[tuple, object] = {}
    rows = []
    for st in states:
        key = (st["seed"], st["layout"])
        if key not in worlds:
            worlds.clear()
            worlds[key] = LiberoWorld(seed=st["seed"], layout=st["layout"], render=True)
        w = worlds[key]
        sim = w.env.sim
        sim.data.qpos[:] = np.asarray(st["qpos"])
        sim.data.qvel[:] = np.asarray(st["qvel"])
        sim.forward()
        w.env._post_process()                   # object-state tracking; toggles the burner's visual site (set_visualization)
        w.obs = {"robot0_eef_pos": np.array(sim.data.site_xpos[w.env.robots[0].eef_site_id]),
                 "robot0_eef_quat": w.obs["robot0_eef_quat"]}
        if seg:
            from .libero_seg import SegPerceiver
            per = SegPerceiver(w, th)
        else:
            per = Perceiver(w, th)
        Tp, Up = per.perceive()
        oracle = {tuple(a) for a in st["atoms"]}
        rows.append({"seed": st["seed"], "layout": st["layout"], "k": st["k"], "after": st["after"],
                     "oracle": sorted(map(list, oracle)), "true": sorted(map(list, Tp)), "unknown": sorted(map(list, Up)),
                     "features": per.features})
    return rows


def evaluate(procs: int = 8, path: str = os.path.join(OUT, "states-v0.json"), outdir: str = OUT, seg: int = 0) -> dict:
    """seg=0: stage 1 (ray-cast masks, geometric-v0.json); seg=1: stage 2 (rendered depth + SAM3 masks, seg-v0.json;
    needs a running swm.sam3_server)."""
    from functools import partial
    from multiprocessing import get_context
    states = json.load(open(path))["states"]
    by_ep: Dict[tuple, list] = {}
    for s in states:
        by_ep.setdefault((s["seed"], s["layout"]), []).append(s)
    chunks = [[] for _ in range(procs)]
    for i, ep in enumerate(sorted(by_ep.values(), key=lambda e: (e[0]["seed"], e[0]["layout"]))):
        chunks[i % procs] += ep
    t0 = time.time()
    with get_context("spawn").Pool(procs) as pool:
        rows = [r for part in pool.map(partial(_evaluate_chunk, seg=seg), chunks) for r in part]
    rows.sort(key=lambda r: (r["seed"], r["k"]))
    masks = "rendered depth + SAM3 text-prompted masks (stage 2)" if seg else "simulator instance segmentation (stage 1)"
    out = {"config": {"cams": CAMS, "res": RES, "masks": masks},
           "rows": rows, "summary": score(rows), "summary_inertia": score(with_inertia(rows)),
           "seconds": round(time.time() - t0)}
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, "seg-v0.json" if seg else "geometric-v0.json"), "w") as f:
        json.dump(out, f, ensure_ascii=False)
    return out


def with_inertia(rows: List[dict]) -> List[dict]:
    """DESIGN §4.3 inertia: an atom perceived as unknown keeps its last decided value within the episode unless the
    last action touched one of its objects (the action string names them)."""
    out, last = [], {}
    prev_key = None
    for r in rows:
        key = (r["seed"], r["layout"])
        if key != prev_key:
            last, prev_key = {}, key
        touched = set(r["after"].replace("(", ",").replace(")", "").split(",")[1:]) if "(" in r["after"] else set()
        T, U = {tuple(a) for a in r["true"]}, {tuple(a) for a in r["unknown"]}
        for a in list(U):
            if a in last and not (set(a[1:]) & touched):
                U.discard(a)
                if last[a]:
                    T.add(a)
        for a in grounded_atoms(_pro(rows)):
            if a not in U:
                last[a] = a in T
        out.append({**r, "true": sorted(map(list, T)), "unknown": sorted(map(list, U))})
    return out


def calibrate(rows: List[dict], margin: float = 0.01, stove: int = 0) -> dict:
    """Thresholds from a calibration split: the drawer band sits between the largest 'closed' and the smallest
    'open' displacement seen there (each pulled in by `margin`); in between is unknown. stove=1 also places the
    burner's red-fraction band between the largest 'off' and the smallest 'on' value."""
    op = [r["features"][f"disp_{d}"] for r in rows for d in DRAWERS if ["open", d] in r["oracle"] and f"disp_{d}" in r["features"]]
    cl = [r["features"][f"disp_{d}"] for r in rows for d in DRAWERS if ["closed", d] in r["oracle"] and f"disp_{d}" in r["features"]]
    lo, hi = max(cl) + margin, min(op) - margin
    if lo >= hi:
        lo = hi = (max(cl) + min(op)) / 2
    th = {"drawer": (round(lo, 4), round(hi, 4))}
    if stove:
        f = [(r["features"].get("stove_red"), ["device_on", "stove"] in r["oracle"]) for r in rows]
        on, off = [x for x, o in f if x is not None and o], [x for x, o in f if x is not None and not o]
        lo, hi = max(off) + 0.002, min(on) - 0.002
        th["stove"] = (round(lo, 4), round(hi, 4)) if lo < hi else (round((max(off) + min(on)) / 2, 4),) * 2
    return th


def redecide(rows: List[dict], th: dict) -> List[dict]:
    """Re-apply thresholds to the recorded features (no re-rendering): drawers, and the stove if th has it."""
    lo, hi = th["drawer"]
    out = []
    for r in rows:
        T, U = {tuple(a) for a in r["true"]}, {tuple(a) for a in r["unknown"]}
        for d in DRAWERS:
            T -= {("open", d), ("closed", d)}
            U -= {("open", d), ("closed", d)}
            x = r["features"].get(f"disp_{d}")
            if x is None:
                U |= {("open", d), ("closed", d)}
            elif x >= hi:
                T.add(("open", d))
            elif x <= lo:
                T.add(("closed", d))
            else:
                U |= {("open", d), ("closed", d)}
        if "stove" in th:
            a, x = ("device_on", "stove"), r["features"].get("stove_red")
            T.discard(a)
            U.discard(a)
            if x is None or th["stove"][0] <= x <= th["stove"][1]:
                U.add(a)
            elif x > th["stove"][1]:
                T.add(a)
        out.append({**r, "true": sorted(map(list, T)), "unknown": sorted(map(list, U))})
    return out


def split_report(path: str = os.path.join(OUT, "geometric-v0.json"), stove: int = 0) -> dict:
    """Calibrate on even episodes, report on odd ones (thresholds never see the test split)."""
    o = json.load(open(path))
    eps = sorted({(r["seed"], r["layout"]) for r in o["rows"]})
    cal_keys = set(eps[0::2])
    cal = [r for r in o["rows"] if (r["seed"], r["layout"]) in cal_keys]
    test = [r for r in o["rows"] if (r["seed"], r["layout"]) not in cal_keys]
    th = calibrate(cal, stove=stove)
    t = redecide(test, th)
    rep = {"thresholds": th, "n_cal": len(cal), "n_test": len(test), "test": score(t), "test_inertia": score(with_inertia(t))}
    o["split"] = rep
    with open(path, "w") as f:
        json.dump(o, f, ensure_ascii=False)
    return rep


def score(rows: List[dict]) -> List[dict]:
    """Per predicate: accuracy on decided atoms, unknown rate, wrong-decision rate, recall of true atoms."""
    stats: Dict[str, Dict[str, int]] = {}
    for r in rows:
        O, T, U = ({tuple(a) for a in r[k]} for k in ("oracle", "true", "unknown"))
        for a in grounded_atoms(_pro(rows)):
            st = stats.setdefault(a[0], {"n": 0, "unknown": 0, "wrong": 0, "pos": 0, "pos_hit": 0})
            st["n"] += 1
            truth = a in O
            st["pos"] += truth
            if a in U:
                st["unknown"] += 1
            elif (a in T) != truth:
                st["wrong"] += 1
            elif truth:
                st["pos_hit"] += 1
    out = []
    for p, st in sorted(stats.items()):
        decided = st["n"] - st["unknown"]
        out.append({"pred": p, "n": st["n"], "unknown_rate": st["unknown"] / st["n"],
                    "wrong_rate": st["wrong"] / st["n"], "acc_decided": 1 - st["wrong"] / max(1, decided),
                    "recall_true": st["pos_hit"] / max(1, st["pos"]), "n_true": st["pos"]})
    return out


if __name__ == "__main__":  # pragma: no cover
    cmd, kw = sys.argv[1], {k: (int(v) if v.isdigit() else v) for k, v in (a.split("=", 1) for a in sys.argv[2:])}
    res = {"collect": collect, "evaluate": evaluate, "split": split_report}[cmd](**kw)
    if cmd in ("evaluate", "split"):
        if cmd == "split":
            print("thresholds", res["thresholds"], "cal", res["n_cal"], "test", res["n_test"])
        for name in (("summary", "summary_inertia") if cmd == "evaluate" else ("test", "test_inertia")):
            print(name)
            for r in res[name]:
                print(f"  {r['pred']:10s} n={r['n']:5d} U={100 * r['unknown_rate']:5.1f}% wrong={100 * r['wrong_rate']:5.1f}% "
                      f"acc(decided)={100 * r['acc_decided']:5.1f}% recall(true)={100 * r['recall_true']:5.1f}% (true n={r['n_true']})")
