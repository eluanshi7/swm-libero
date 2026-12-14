"""LIBERO as the world (DESIGN §10.6): physics instead of our own rules.

Runs in the LIBERO environment (.venv-libero; MUJOCO_GL=disable on macOS, which no longer ships OpenGL):

  observe()  the LIBERO-goal scene's simulator state → a SymbolicState in our vocabulary. Every predicate
             LIBERO itself judges (In / On / Open / Close / TurnOn) is computed with LIBERO's own predicate
             functions, so "goal reached" here means what LIBERO's checker means.
  execute()  an operator of prior domain v0.1 → a geometric scripted skill on the Panda arm (OSC_POSE
             deltas, privileged object poses from the simulator). This is the S1 stand-in (DESIGN §14): it
             can fail physically — the grasp slips, the drawer sticks — and S2 only sees the outcome.
  snapshot() the full MuJoCo state, so trajectories can be replayed and rendered elsewhere (on Linux).

Object names (ours ← LIBERO):  bowl ← akita_black_bowl_1, plate ← plate_1, cheese ← cream_cheese_1,
  wine ← wine_bottle_1, top/middle/bottom_drawer ← wooden_cabinet_1_*_region, cabinet_top ←
  wooden_cabinet_1_top_side, stove ← flat_stove_1 (+ its cook region), knob ← flat_stove_1_button,
  rack ← wine_rack_1_top_region, table ← main table, right ← the Panda's hand.
"""
from __future__ import annotations

import os
from typing import List, Sequence

os.environ.setdefault("MUJOCO_GL", "disable")

import numpy as np

from .state import SymbolicState

from .libero_scene import DRAWERS, EXTRA_LIB, ITEMS, LIB, OBJECTS, PRO_SUPPORTS, SUPPORTS, canonical, statics

__all__ = ["LiberoWorld", "ControlBudgetExceeded", "DRAWERS", "ITEMS", "LIB", "OBJECTS", "SUPPORTS", "statics"]


class ControlBudgetExceeded(BaseException):
    """Raised before stepping past `LiberoWorld.MAX_CONTROL_STEPS` (>0); BaseException so retry loops cannot swallow it."""


def _register_pro_object_aliases() -> None:
    """LIBERO-Pro's `object` BDDLs use colour/size category aliases (yellow_cabinet, white_bottle, ...) that have
    no separate XML in LIBERO's assets; register them onto the base classes (idempotent)."""
    try:
        from libero.libero.envs.objects import OBJECTS_DICT
        from libero.libero.envs.objects.articulated_objects import WoodenCabinet, FlatStove
        from libero.libero.envs.objects.turbosquid_objects import WineRack, WineBottle
        from libero.libero.envs.objects.google_scanned_objects import Plate, AkitaBlackBowl
        from libero.libero.envs.objects.hope_objects import CreamCheese
    except ImportError:
        return
    for alias, cls in {"yellow_cabinet": WoodenCabinet, "yellow_stove": FlatStove, "brown_rack": WineRack,
                       "white_bottle": WineBottle, "yellow_plate": Plate, "red_cream_cheese": CreamCheese,
                       "bigger_akita_black_bowl": AkitaBlackBowl}.items():
        OBJECTS_DICT.setdefault(alias, cls)


def approach_tilt(P, R0, tilts, hover, g, z_grasp, lo, hi, item_top, index: bool = False):
    """LiberoWorld._approach_R on given obstacle boxes (pure, for offline checks): None if the hand (points P in the
    end effector's frame) can come straight down onto (g, z_grasp) in orientation R0; otherwise the smallest tilt that
    clears every obstacle box above the item's top all the way down, or None if no tilt does. index: return instead
    0 (vertical), k (the k-th of `tilts`) or -1 (nothing clears)."""
    # only what is above the item (an open drawer over the bowl) can be cleared by tilting; neighbours on the
    # table were always tolerated by the vertical pinch, and counting them tilted a cheese box beside a bowl and
    # the pinch failed (task suite, top drawer + cheese, init 1, 2026-12-06)
    above = lo[:, 2] > item_top - 0.005
    lo, hi = lo[above], hi[above]

    def clear(R):
        for dz in np.arange(0.0, hover + 1e-9, 0.02):
            w = np.array([g[0], g[1], z_grasp + dz]) + P @ R.T
            inside = np.all((w[:, None, :] > lo[None]) & (w[:, None, :] < hi[None]), axis=2)
            if inside.any():
                return False
        return True
    if clear(R0):
        return 0 if index else None
    for k, th in enumerate(tilts):
        Ry = np.array([[np.cos(th), 0.0, np.sin(th)], [0.0, 1.0, 0.0], [-np.sin(th), 0.0, np.cos(th)]])
        if clear(Ry @ R0):
            return k + 1 if index else Ry @ R0
    return -1 if index else None


def slide_out(a, b, lo, hi, safe_z, margin: float = 0.015):
    """LiberoWorld._slide_out on a given item box (a, b) and obstacle boxes (pure, for offline checks)."""
    def hits(da, db, z_top):
        xy = np.all((lo[:, :2] < db[:2]) & (hi[:, :2] > da[:2]), axis=1)
        return xy & (hi[:, 2] > da[2]) & (lo[:, 2] < z_top)
    above = hits(a, b, safe_z) & (lo[:, 2] > b[2] - 0.005)
    if not above.any():
        return None
    lift = max(0.0, float(lo[above, 2].min()) - b[2] - 0.01)
    up = np.array([0.0, 0.0, lift])
    best = None
    for axis in (0, 1):
        for sign in (1.0, -1.0):
            for dist in np.arange(0.01, 0.20, 0.01):
                sh = np.zeros(3)
                sh[axis] = sign * dist
                if hits(a + up + sh - margin, b + up + sh + margin, b[2] + lift + margin).any():
                    if hits(a + up + sh, b + up + sh, b[2] + lift).any():
                        break                   # ran into something at this height: this way is shut
                    continue
                if not hits(a + up + sh - margin, b + up + sh + margin, safe_z).any():
                    if best is None or dist < np.linalg.norm(best[1]):
                        best = (lift, sh)
                    break
    return best


class LiberoWorld:
    """One LIBERO-goal episode."""

    def __init__(self, bddl: str = "open_the_top_drawer_and_put_the_bowl_inside", seed: int = 0, horizon: int = 100000,
                 layout: bool = True, render: bool = False, bddl_path: str = "", pro: bool = False,
                 init=None):
        """`bddl_path`: any BDDL file of the LIBERO-goal scene (e.g. a LIBERO-PRO perturbation), instead of
        LIBERO's own `bddl`. `pro`: the LIBERO-PRO vocabulary (docs/libero-pro-plan.md) — the plate is a movable
        item too and the table region in front of the stove a support; off, every earlier experiment's scene is
        unchanged. `init`: an official initial state (a flattened MuJoCo state from LIBERO's init files)."""
        from libero.libero import get_libero_path
        from libero.libero.envs.env_wrapper import ControlEnv
        from libero.libero.envs.predicates import eval_predicate_fn
        _register_pro_object_aliases()
        self._pred = eval_predicate_fn
        path = bddl_path or os.path.join(get_libero_path("bddl_files"), "libero_goal", bddl + ".bddl")
        self.pro = pro
        self.movable = ("bowl", "cheese", "wine") + (("plate",) if pro else ())
        self.supports = {**SUPPORTS, **(PRO_SUPPORTS if pro else {})}
        self.static_facts = statics(pro=pro)        # what observe() reports as static (a runner may swap in a KB's)
        self.wrapper = ControlEnv(bddl_file_name=path, has_offscreen_renderer=render, use_camera_obs=False,
                                  ignore_done=True, horizon=horizon)
        self.env = self.wrapper.env
        # this scene's instance names: LIBERO-PRO's object perturbation renames them (yellow_cabinet_1, ...); every
        # LIBERO name below is written in the original scene's naming and goes through N()
        present = list(getattr(self.env, "objects_dict", {})) + list(getattr(self.env, "fixtures_dict", {}))
        self.alias = {canonical(n): n for n in present if canonical(n) != n}
        self.lib = {x: self.N(n) for x, n in {**LIB, **EXTRA_LIB}.items() if self.N(n) in self.env.obj_body_id}
        self.movable = tuple(x for x in self.movable if x in self.lib)
        self.supports = {k: self.N(v) for k, v in self.supports.items()}
        from robosuite.utils.transform_utils import convert_quat, quat2mat
        self._q2m, self._convert_quat = quat2mat, convert_quat
        self.reset(seed, layout, init)

    def N(self, name: str) -> str:
        """An original-scene LIBERO name in this scene's naming (identity unless the scene renamed the instance)."""
        for canon, actual in self.alias.items():
            if name.startswith(canon):
                return actual + name[len(canon):]
        return name

    def reset(self, seed: int, layout: bool = True, init=None) -> None:
        """A new episode in this environment: the same scene a freshly built LiberoWorld(seed) gets (robosuite's
        hard reset re-randomises the fixtures from the seeded global RNG), 0.85 s instead of 2.1 s."""
        np.random.seed(seed)
        self.obs = self.env.reset()
        if init is not None:                    # LIBERO's own evaluation protocol: reset, then set the state
            self.obs = self.wrapper.set_init_state(init)
            layout = False
        self.steps = 0
        self._pc_cache, self._carrying, self._mem_fix, self._mem_items = None, None, None, {}
        self._grasp_off = None
        self.geom_log = {"perceptions": 0, "fallback": {}}
        self.trace: List[dict] = []
        self.record_every = 0                   # >0: keep the simulator qpos every k control steps (video)
        self.frames: List[list] = []
        if layout:
            self.set_layout(np.random.RandomState(seed))
        self.R0 = self._q2m(self.obs["robot0_eef_quat"])          # top-down gripper orientation to hold
        self.settle(20 if self.PROFILE == "v0" else 10)     # fast: LIBERO's 10 free wait steps

    # Small objects away from the drawers' travel and from the 21 cm-wide palm footprint: in LIBERO-goal's
    # own layout the open top drawer ends up beside the bowl and the palm cannot come down onto it.
    LAYOUT = {"bowl": (-0.10, 0.10), "plate": (0.06, 0.13), "cheese": (-0.04, 0.25), "wine": (-0.22, 0.02)}

    def set_layout(self, rng) -> None:
        d, m = self.env.sim.data, self.env.sim.model
        for x, (px, py) in self.LAYOUT.items():
            adr = m.jnt_qposadr[m.joint_name2id(self.lib[x] + "_joint0")]
            d.qpos[adr:adr + 2] = [px + rng.uniform(-0.01, 0.01), py + rng.uniform(-0.01, 0.01)]
            d.qpos[adr + 2] += 0.005
            dof = m.jnt_dofadr[m.joint_name2id(self.lib[x] + "_joint0")]
            d.qvel[dof:dof + 6] = 0.0
        self.env.sim.forward()

    # ------------------------------------------------------------------ low level
    @property
    def eef(self) -> np.ndarray:
        return np.array(self.obs["robot0_eef_pos"])

    def _rot_err(self, R_target) -> np.ndarray:
        R = self._q2m(self.obs["robot0_eef_quat"])
        E = R_target @ R.T
        angle = np.arccos(np.clip((np.trace(E) - 1) / 2, -1, 1))
        if angle < 1e-6:
            return np.zeros(3)
        axis = np.array([E[2, 1] - E[1, 2], E[0, 2] - E[2, 0], E[1, 0] - E[0, 1]]) / (2 * np.sin(angle))
        return axis * angle

    # 0 = robosuite's env.step; 1 (default) = skip observables / reward / success check — bit-identical trajectories,
    # ~4% faster; 2 = also skip robosuite's extra mj_forward per sub-step — ~1.4x faster, but MuJoCo's solver warm
    # start then differs and trajectories drift by up to millimetres (same symbolic outcomes in the checks). Use 2
    # only for new experiments, the same for every method, and record it (2026-12-04, DESIGN §10.6).
    FAST = int(os.environ.get("SWM_LIBERO_FAST", "1"))
    MAX_CONTROL_STEPS = 0

    def step(self, dpos=np.zeros(3), grip: float = -1.0, R_target=None) -> None:
        if self.MAX_CONTROL_STEPS and self.steps >= self.MAX_CONTROL_STEPS:
            raise ControlBudgetExceeded(f"control step budget {self.MAX_CONTROL_STEPS} reached")
        a = np.zeros(7)
        a[:3] = np.clip(dpos, -1, 1)
        a[3:6] = np.clip(self._rot_err(self.R0 if R_target is None else R_target) * 2.0, -0.5, 0.5)
        a[6] = grip
        if self.FAST:
            self._fast_step(a)
        else:
            self.obs, _, _, _ = self.env.step(a)
        self.steps += 1
        if self.record_every and self.steps % self.record_every == 0:
            self.frames.append(self.env.sim.data.qpos.copy().tolist())

    def _fast_step(self, a) -> None:
        """robosuite's MujocoEnv.step minus what the skills never read: the observables refreshed after every
        physics sub-step (25 per control step), the reward and LIBERO's success check (every goal predicate) and the
        observation dict. Kept: the controller (_pre_action) at every sub-step, the clock, and LIBERO's
        _post_process (object-state tracking). The skills read only the end-effector pose, taken from the simulator
        exactly as robosuite's eef_pos / eef_quat sensors do. FAST=1 is bit-identical to env.step (checked on two seeds,
        nine skills); FAST=2 also drops a second mj_forward per sub-step (see FAST)."""
        env = self.env
        env.timestep += 1
        policy_step = True
        for _ in range(int(env.control_timestep / env.model_timestep)):
            if self.FAST < 2:                   # the OSC controller runs mj_forward again in update(); skipping this one
                env.sim.forward()               # is faster but changes the solver warm start (see FAST above)
            env._pre_action(a, policy_step)
            env.sim.step()
            policy_step = False
        env.cur_time += env.control_timestep
        env._post_process()
        r = env.robots[0]
        self.obs = {"robot0_eef_pos": np.array(env.sim.data.site_xpos[r.eef_site_id]),
                    "robot0_eef_quat": self._convert_quat(env.sim.data.get_body_xquat(r.robot_model.eef_name), to="xyzw")}

    # Skill timing profile. "v0": every experiment up to §10.9 (kept bit-identical). "fast" (LIBERO-PRO, whose
    # protocol allows 300 control steps for a LIBERO-goal task): stop a move once it stalls against contact instead
    # of pushing on until max_steps (a grasp descent or a fist on a handle spent 120 steps there), looser
    # tolerance on intermediate waypoints, shorter gripper and settle waits. Measured on the steps profile of
    # "open the top drawer and put the cream cheese inside": 667 → see docs/libero-pro-plan.md §6 (2026-12-04).
    PROFILE = os.environ.get("SWM_LIBERO_SKILLS", "v0")

    def _wait(self, n: int) -> int:
        return n if self.PROFILE == "v0" else max(3, (n * 2) // 5)

    def settle(self, n: int = 10, grip: float = -1.0) -> None:
        for _ in range(n):
            self.step(np.zeros(3), grip)

    def move_to(self, target, grip: float = -1.0, tol: float = 0.006, max_steps: int = 150, gain: float = 0.0,
                R_target=None, stall: float = 0.025) -> bool:
        """`stall` (profile "fast"): give up once within this distance and no longer getting closer."""
        target = np.asarray(target, dtype=float)
        if not gain:                            # fast: command (almost) the whole error each step — OSC's 5 cm per
            gain = 12.0 if self.PROFILE == "v0" else 18.0       # unit action makes 20 exactly dead-beat
        fast = self.PROFILE != "v0" and stall > 0
        hist: List[float] = []
        for _ in range(max_steps):
            err = target - self.eef
            e = float(np.linalg.norm(err))
            if e < tol:
                return True
            if fast:                            # stalled against contact: more steps only push harder
                hist.append(e)
                if len(hist) > 5 and e < stall and hist[-6] - e < 0.0006:
                    break
                if len(hist) > 25 and hist[-26] - e < 0.003:   # anywhere: blocked, or at the edge of the
                    break                                       # workspace (swapped fixtures sit far out)
            self.step(err * gain, grip, R_target)
        return np.linalg.norm(target - self.eef) < 2 * tol

    def track(self, start, end, grip: float, speed: float = 0.002, R_target=None, gain: float = 15.0) -> None:
        """Follow the straight segment start→end at `speed` metres per control step."""
        start, end = np.asarray(start, float), np.asarray(end, float)
        n = max(1, int(np.linalg.norm(end - start) / speed))
        for k in range(1, n + 1):
            self.step((start + (end - start) * k / n - self.eef) * gain, grip, R_target)
        self.move_to(end, grip, max_steps=30, R_target=R_target)

    SAFE_Z = 1.22

    def transit(self, target, grip: float, R_target=None) -> bool:
        """Lift to a safe height, move across, then descend: straight lines through the workspace catch on
        open drawers and handles."""
        target = np.asarray(target, dtype=float)
        if np.linalg.norm((target - self.eef)[:2]) > 0.03:
            z = max(self.eef[2], self.SAFE_Z, self.clear_z(self.eef, target))
            via = 0.006 if self.PROFILE == "v0" else 0.02          # waypoints need not be hit exactly
            self.move_to([self.eef[0], self.eef[1], z], grip, tol=via, R_target=R_target)
            self.move_to([target[0], target[1], max(target[2], z)], grip, tol=via, R_target=R_target)
        # fast: the hover points callers pass are followed by a descent that corrects the last centimetre
        return self.move_to(target, grip, tol=0.006 if self.PROFILE == "v0" else 0.01, R_target=R_target)

    def clear_z(self, a, b, corridor: float = 0.10, margin: float = 0.03) -> float:
        """Hand height that carries whatever is held over the movable items near the straight line a -> b. A fixed
        safe height swept a bowl carried off the cabinet top into the 30 cm wine bottle standing next to it; the
        bottle tipped against the open drawer, which then would not shut (2026-12-03)."""
        held = self._g_held()
        hang = max((self.eef[2] - (self._g_pos(x)[2] - 0.01) for x in held), default=0.0)
        a2, b2 = np.asarray(a, dtype=float)[:2], np.asarray(b, dtype=float)[:2]
        seg = b2 - a2
        z = 0.0
        for x, rx in self.RADIUS.items():
            if x in held or x not in self.lib:
                continue
            p = self._g_pos(x)[:2]
            t = np.clip(np.dot(p - a2, seg) / max(np.dot(seg, seg), 1e-9), 0.0, 1.0)
            if np.linalg.norm(a2 + t * seg - p) < corridor + rx:
                z = max(z, self._g_top(x) + hang + margin)
        return z

    def gripper(self, grip: float, n: int = 15, full: bool = False, R_target=None) -> None:
        for _ in range(n if full else self._wait(n)):
            self.step(np.zeros(3), grip, R_target)

    def body_pos(self, libero_name: str) -> np.ndarray:
        return np.array(self.env.sim.data.body_xpos[self.env.obj_body_id[libero_name]])

    def geom_pos(self, name: str) -> np.ndarray:
        m = self.env.sim.model
        return np.array(self.env.sim.data.geom_xpos[m.geom_name2id(name)])

    RADIUS = {"bowl": 0.065, "bowl_2": 0.065, "cheese": 0.035, "wine": 0.04, "cookies": 0.05, "ramekin": 0.055}

    @property
    def radius(self) -> dict:
        return {**self.RADIUS, "plate": 0.09} if self.pro else self.RADIUS

    def free_spot(self, item: str, site: str, clearance: float = 0.01) -> np.ndarray:
        """Where to put `item` on a support region: its centre if nothing is there yet, otherwise the point
        closest to the centre that keeps `clearance` from the items already on it (or the freest point if none
        does). Always aiming at the centre stacked a bowl on top of the wine bottle on the cabinet top, where
        LIBERO then saw it on nothing and S2 lost track of it (2026-12-03)."""
        m, d = self.env.sim.model, self.env.sim.data
        sid = m.site_name2id(site)
        c, half, R = self.site_pos(site), m.site_size[sid][:2], d.site_xmat[sid].reshape(3, 3)[:2, :2]
        r = self.radius.get(item, 0.04)
        others = []
        for x, rx in self.radius.items():
            if x == item or x not in self.lib:
                continue
            p = self.body_pos(self.lib[x])
            loc = R.T @ (p[:2] - c[:2])
            if np.all(np.abs(loc) <= half + rx) and c[2] - 0.05 < p[2] < c[2] + 0.25:
                others.append((p[:2], rx))
        if not others:
            return c
        lim = np.maximum(half - 0.6 * r, 0.0)                # the item may overhang the edge a little
        best, best_key = c, None
        for u in np.linspace(-1, 1, 11):
            for v in np.linspace(-1, 1, 9):
                loc = np.array([u, v]) * lim
                xy = c[:2] + R @ loc
                clear = min(np.linalg.norm(xy - o) - ro for o, ro in others) - r
                key = (1, -np.linalg.norm(loc)) if clear >= clearance else (0, clear)
                if best_key is None or key > best_key:
                    best, best_key = np.array([xy[0], xy[1], c[2]]), key
        return best

    def site_pos(self, name: str) -> np.ndarray:
        m = self.env.sim.model
        return np.array(self.env.sim.data.site_xpos[m.site_name2id(name)])

    def joint(self, name: str) -> float:
        m = self.env.sim.model
        return float(self.env.sim.data.qpos[m.jnt_qposadr[m.joint_name2id(name)]])

    def top_z(self, item: str) -> float:
        m, d = self.env.sim.model, self.env.sim.data
        bid = self.env.obj_body_id[self.lib[item]]
        tops = []
        for g in range(m.ngeom):
            if m.geom_bodyid[g] == bid and m.geom_contype[g] != 0:
                R = d.geom_xmat[g].reshape(3, 3)
                tops.append(d.geom_xpos[g][2] + (np.abs(R) @ m.geom_size[g])[2])
        return float(max(tops))

    def holding(self, item: str) -> bool:
        """The oracle's in_hand: robosuite's grasp check, or the item touches the gripper and nothing else. The grasp
        check wants both finger pads on the object and misses a bowl pinched by its rim — lifted 9 cm, touching only
        the fingers and the hand — so the oracle saw the bowl nowhere and found no plan (2026-12-05). Observation only;
        the skills keep grasping()."""
        if self.grasping(item):
            return True
        m, d = self.env.sim.model, self.env.sim.data
        root = self.env.obj_body_id[self.lib[item]]

        def under(b):
            while b > 0:
                if b == root:
                    return True
                b = m.body_parentid[b]
            return False
        grip = other = False
        for c in d.contact[:d.ncon]:
            for g, o in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                if under(m.geom_bodyid[g]) and not under(m.geom_bodyid[o]):
                    if (m.body_id2name(m.geom_bodyid[o]) or "").startswith("gripper0"):
                        grip = True
                    else:
                        other = True
        return grip and not other

    def grasping(self, item: str) -> bool:
        return bool(self.env._check_grasp(gripper=self.env.robots[0].gripper,
                                          object_geoms=self.env.get_object(self.lib[item])))

    # ------------------------------------------------------------------ observation
    def _p(self, name: str, *args: str) -> bool:
        return bool(self._pred(name, *[self.env.object_states_dict[a] for a in args]))

    def observe(self) -> SymbolicState:
        R = set(self.static_facts)
        held = [x for x in self.movable if (self.holding(x) if self.HOLD_ORACLE else self.grasping(x))]
        for x in held:
            R.add(("in_hand", "right", x))
        for x in self.movable:
            if x in held:
                continue
            placed = False
            for d, region in DRAWERS.items():
                if self._p("in", self.lib[x], self.N(f"wooden_cabinet_1_{region}_region")):
                    R.add(("in", x, d))
                    placed = True
            for s, name in self.supports.items():
                if s != x and self._p("on", self.lib[x], name):
                    R.add(("in", x, "bowl") if (s == "bowl") else ("on", x, s))
                    placed = True
            if (x == "cheese" or (self.pro and x != "bowl")) and self._p("on", self.lib[x], self.lib["bowl"]):
                R.add(("in", x, "bowl"))
                placed = True
            if not placed and self.env.check_contact(self.env.get_object(self.lib[x]), "table_collision"):
                R.add(("on", x, "table"))
        for d, region in DRAWERS.items():                    # LIBERO's thresholds: an ajar drawer is neither
            if self._p("open", self.N(f"wooden_cabinet_1_{region}_region")):
                R.add(("open", d))
            elif self._p("close", self.N(f"wooden_cabinet_1_{region}_region")):
                R.add(("closed", d))
        if self._p("turnon", self.N("flat_stove_1")):
            R.add(("device_on", "stove"))
        return SymbolicState(frozenset(R))

    def snapshot(self, label: str = "") -> None:
        self.trace.append({"label": label, "steps": self.steps,
                           "qpos": self.env.sim.data.qpos.copy().tolist(),
                           "qvel": self.env.sim.data.qvel.copy().tolist()})

    # ------------------------------------------------------------------ skills (S1 stand-in)
    HOVER = 0.12
    # 1: grasp points from the item's collision geometry instead of constants measured on LIBERO-goal's own items;
    # LIBERO-PRO's object perturbation scales the bowl 1.5x (rim radius 4.7 -> 7.1 cm, rim top 5.2 -> 7.8 cm) and the
    # constant grasp landed a finger on the rim: bowl tasks 0-1/50 (2026-12-06). 0: every run before (bit-identical).
    GRASP = int(os.environ.get("SWM_LIBERO_GRASP", "0"))

    # 1: before coming down on an item, check the hand against the scene's collision geoms and, if a vertical approach
    # would hit something (LIBERO-goal's bowl sits half under the open top drawer: the palm stopped 19 cm above it),
    # tilt the hand about the fingers' spread axis away from it; held so through carrying and placing. A vertical
    # approach that is clear is left exactly as before. 0: every run before (bit-identical).
    CLEAR = int(os.environ.get("SWM_LIBERO_CLEAR", "0"))
    TILTS = (0.26, -0.26, 0.44, -0.44, 0.61, -0.61)       # 15, 25, 35 degrees, smallest first
    PLATE_DEPTH = float(os.environ.get("SWM_LIBERO_PLATE_DEPTH", "0.012"))   # the plate pinch below its top (m)
    TILT_DZ = float(os.environ.get("SWM_LIBERO_TILT_DZ", "0.01"))
    grip_R = None                                         # the hand orientation the held item was picked with

    # Where the skills' geometry comes from (docs/libero/skills-pointcloud-plan.md §1): "gt" reads the simulator
    # (every run before, bit-identical); "ray" estimates it from perfectly segmented point clouds (ray cast; no GPU);
    # "seg" from the cameras (rendered RGB-D + SAM3 masks; PPU). One perception per skill call, before it moves.
    # SWM_SKILL_GEOM_GT: the plan's quantity numbers that keep reading the simulator (e.g. "10,11"). An estimate that
    # cannot be made (too few points) falls back to the simulator and is counted in geom_log["fallback"].
    SKILL_GEOM = os.environ.get("SWM_SKILL_GEOM", "gt")
    SKILL_GEOM_GT = frozenset(int(x) for x in os.environ.get("SWM_SKILL_GEOM_GT", "").split(",") if x.strip())
    if SKILL_GEOM not in ("gt", "ray", "seg") or not SKILL_GEOM_GT <= frozenset(range(1, 13)):
        raise ValueError(f"SWM_SKILL_GEOM={SKILL_GEOM!r} / SWM_SKILL_GEOM_GT={sorted(SKILL_GEOM_GT)}")
    _pc_cache = None
    _carrying = None                                      # "seg"/"ray": what the last pick closed on (plan item 12)
    _mem_fix = None                                       # the fixtures as seen at the episode's first perception
    _mem_items: dict = {}                                 # each item's last unoccluded estimate, until it is handled
    OCCLUDED = 0.6                                        # fewer points than this x the remembered view: occluded

    def _sim_geom(self, q: int) -> bool:
        return self.SKILL_GEOM == "gt" or q in self.SKILL_GEOM_GT

    def _pc(self) -> dict:
        """This skill call's point clouds and item estimates (perceived once, on first use; execute() clears it).
        Two memories, both assumptions the report states: the fixtures (cabinet, stove, rack) do not move within an
        episode, so what the first perception saw of them is kept (_mem_fix); an item seen with fewer than OCCLUDED x
        the points of its last good view, and not handled since, is taken to be occluded, not moved (_mem_items: its
        last good estimate is used, marked "remembered"). Internal to the skills: S2 gets nothing from these."""
        if self._pc_cache is None:
            from . import pc_geom as G
            C = G.clouds(self, self.SKILL_GEOM)
            log = self.__dict__.setdefault("geom_log", {"perceptions": 0, "fallback": {}})
            log["perceptions"] += 1
            items = {}
            for x in self.movable:
                e, m = G.item_of(C, x), self._mem_items.get(x)
                if e is not None and (m is None or e["n"] >= self.OCCLUDED * m["n"]):
                    self._mem_items[x] = e
                elif m is not None:
                    e = dict(m, remembered=True)
                    log["remembered"] = log.get("remembered", 0) + 1
                items[x] = e
            self._pc_cache = {"C": C, "items": items}
            if self._mem_fix is None:
                self._mem_fix = G.fixtures(C, self.SKILL_GEOM)
        return self._pc_cache

    def _forget(self, item: str) -> None:
        """The skills handled `item` (pick / place): its remembered view no longer stands for where it is."""
        self._mem_items.pop(item, None)

    def _fallback(self, what: str) -> None:
        log = self.__dict__.setdefault("geom_log", {"perceptions": 0, "fallback": {}})
        log["fallback"][what] = log["fallback"].get(what, 0) + 1

    def _g_item(self, x: str):
        e = self._pc()["items"].get(x)
        if e is None:
            self._fallback(f"item:{x}")
        return e

    def _g_pos(self, x: str) -> np.ndarray:
        """Item x's body origin (plan item 1; its height from the bottom of its points, item 2's counterpart)."""
        if self._sim_geom(1):
            return self.body_pos(self.lib[x])
        e = self._g_item(x)
        if e is None:
            return self.body_pos(self.lib[x])
        from .pc_geom import ITEM_ORIGIN
        o = ITEM_ORIGIN.get(x, (0.0, 0.0, 0.0))
        return np.array([e["c_xy"][0] + o[0], e["c_xy"][1] + o[1], e["bottom_z"] + o[2]])

    def _g_top(self, x: str) -> float:
        if self._sim_geom(2):
            return self.top_z(x)
        e = self._g_item(x)
        if e is None:
            return self.top_z(x)
        from .pc_geom import TOP_BIAS
        return float(e["top_z"] + TOP_BIAS.get(x, 0.0))

    def _g_rim(self, x: str):
        """(rim radius, rim top above the body origin) as rim() (plan item 3)."""
        if self._sim_geom(3):
            return self.rim(x)
        e = self._g_item(x)
        if e is None or e["r_circle"] is None:
            self._fallback(f"rim:{x}")
            return self.rim(x)
        from .pc_geom import RIM_BIAS
        return float(e["r_circle"] + RIM_BIAS), self._g_top(x) - float(self._g_pos(x)[2])

    def _g_handle(self, drawer: str) -> np.ndarray:
        """The handle as seen now where the drawer has visibly moved since the episode's first view, else as seen then
        (pc_geom.handle_now)."""
        if self._sim_geom(6):
            return self.handle(drawer)
        h = self._handle_est(drawer)
        if h is None:
            self._fallback(f"handle:{drawer}")
            return self.handle(drawer)
        return h

    def _handle_est(self, drawer: str):
        from .pc_geom import handle_now
        return handle_now(self._pc()["C"].get("cabinet"), drawer, self._mem_fix)

    def _g_drawer_q(self, drawer: str) -> float:
        """The drawer's joint (plan item 7): how far its handle stands out from where it is when shut (the top face's
        front edge plus the closed handle's constant stand-off, prior object-model knowledge)."""
        if self._sim_geom(7):
            return self.drawer_q(drawer)
        h = self._handle_est(drawer)
        m, q0 = self._mem_fix["handle"].get(drawer), self._mem_fix["q"].get(drawer)
        if h is None or m is None or q0 is None:
            self._fallback(f"drawer_q:{drawer}")
            return self.drawer_q(drawer)
        return q0 - float((h - m) @ self._mem_fix["pull"])

    def _g_knob(self) -> np.ndarray:
        if self._sim_geom(8):
            return self.knob_center()
        c = self._mem_fix_now()["knob"]
        if c is None:
            from .pc_geom import knob_estimate
            st = self._pc()["C"].get("stove")
            c = None if st is None or len(st) < 30 else knob_estimate(st)
        if c is None:
            self._fallback("knob")
            return self.knob_center()
        return c

    def _mem_fix_now(self) -> dict:
        self._pc()
        return self._mem_fix

    def _g_target(self, dest: str):
        """A support region's centre (plan item 5), or None to read the simulator's site."""
        if self._sim_geom(5):
            return None
        from .pc_geom import target_estimate, target_offset
        if dest in DRAWERS:                          # the region moves with the drawer: from its handle now
            h, pull = self._handle_est(dest), self._mem_fix["pull"]
            if h is None:
                c = None
            else:
                o, lat = target_offset(dest, self.SKILL_GEOM), np.array([-pull[1], pull[0], 0.0])
                c = h + o[0] * pull + o[1] * lat + np.array([0.0, 0.0, o[2]])
        else:
            c = self._mem_fix_now()["targets"].get(dest)
            if c is None:
                c = target_estimate(self._pc()["C"], dest, src=self.SKILL_GEOM)
        if c is None:
            self._fallback(f"target:{dest}")
        return c

    # where the held item is when setting it down (plan item 4): "grasp" = its estimate before the pick, carried along
    # with the hand from the moment the fingers closed (the plan's choice: in the hand the fingers hide its top);
    # "view" = seen in the hand at the start of place()
    INHAND = os.environ.get("SWM_SKILL_INHAND", "grasp")
    _grasp_off = None

    def _g_inhand(self, x: str) -> np.ndarray:
        if self._sim_geom(4):
            return self.body_pos(self.lib[x])
        from .pc_geom import ITEM_ORIGIN
        e = self._g_item(x)
        o = ITEM_ORIGIN.get(x, (0.0, 0.0, 0.0))
        view = None if e is None else np.array([e["c_xy"][0] + o[0], e["c_xy"][1] + o[1], e["bottom_z"] + o[2]])
        grasp = None if self._grasp_off is None or self._grasp_off[0] != x else self.eef + self._grasp_off[1]
        log = self.__dict__.setdefault("geom_log", {"perceptions": 0, "fallback": {}})
        gt = self.body_pos(self.lib[x])                  # for the log only: how far off each would have been
        log.setdefault("inhand_err", []).append(
            [x] + [None if v is None else round(float(np.linalg.norm(v - gt)), 4) for v in (view, grasp)])
        pick = grasp if self.INHAND == "grasp" and grasp is not None else view if view is not None else grasp
        if pick is None:
            self._fallback(f"inhand:{x}")
            return gt
        return pick

    def _g_held(self) -> list:
        """The items in the hand, for clear_z (plan item 12): the contact check, or what the last pick closed on."""
        if self._sim_geom(12):
            return [x for x in self.movable if self.grasping(x)]
        return [self._carrying] if self._carrying in self.movable else []

    def _g_obstacles(self, item: str, inflate: float = 0.005, fixtures_only: bool = False, near=None):
        if self._sim_geom(10):
            return self._obstacle_boxes(item, inflate)
        from .pc_geom import obstacle_boxes
        return obstacle_boxes(self._pc()["C"], item, inflate, fixtures_only=fixtures_only, near=near)

    def _g_item_box(self, item: str):
        if self._sim_geom(11):
            return self._item_box(item)
        e = self._g_item(item)                       # remembered if occluded now
        if e is None:
            return self._item_box(item)
        return e["box"]

    def _g_knob_q(self) -> float:
        """The knob's joint (plan item 9). Not estimated: the knob is taken to be where the action's precondition has
        it (turning off: on, at the 0.8 the on-twist aims for; turning on: off, 0)."""
        if self._sim_geom(9):
            return self.joint(self.N("flat_stove_1_button"))
        return self._knob_assumed

    _knob_assumed = 0.0

    def _hand_points(self) -> np.ndarray:
        """Vertices of the hand (palm) and the last link's collision geoms, in the end effector's frame. The fingers
        are left out: they are meant to come close to the item and its support."""
        if getattr(self, "_hand_pts", None) is None:
            m, d = self.env.sim.model, self.env.sim.data
            R = self._q2m(self.obs["robot0_eef_quat"])
            pts = []
            for g in range(m.ngeom):
                b = m.body_id2name(m.geom_bodyid[g]) or ""
                if not (m.geom_contype[g] or m.geom_conaffinity[g]):
                    continue
                if not (b in ("gripper0_right_gripper", "robot0_right_hand", "robot0_link7")
                        or (m.geom_id2name(g) or "").endswith("hand_collision")):
                    continue
                Rg = np.array(d.geom_xmat[g]).reshape(3, 3)
                if m.geom_type[g] == 7:                   # mesh
                    mid = m.geom_dataid[g]
                    v = np.array(m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]])
                else:                                     # box-like: the corners of its half sizes
                    h = np.array(m.geom_size[g])
                    h = (np.array([h[0], h[0], h[1]]) if m.geom_type[g] in (3, 5)          # capsule / cylinder
                         else np.full(3, h[0]) if m.geom_type[g] == 2 else h)                # sphere
                    v = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * h
                pts.append((v @ Rg.T + d.geom_xpos[g] - self.eef) @ R)       # world -> end-effector frame
            self._hand_pts = np.concatenate(pts) if pts else np.zeros((0, 3))
        return self._hand_pts

    def _obstacle_boxes(self, item: str, inflate: float = 0.005):
        """World AABBs of every collision geom except the robot, the table and the item itself."""
        m, d = self.env.sim.model, self.env.sim.data
        root = self.env.obj_body_id[self.lib[item]]

        def mine(b):
            while b > 0:
                if b == root:
                    return True
                b = m.body_parentid[b]
            return False
        lo, hi = [], []
        for g in range(m.ngeom):
            if not (m.geom_contype[g] or m.geom_conaffinity[g]):
                continue
            b = int(m.geom_bodyid[g])
            name = (m.body_id2name(b) or "") + " " + (m.geom_id2name(g) or "")
            if b == 0 or mine(b) or any(k in name for k in ("robot0", "gripper0", "mount0", "table", "floor")):
                continue
            Rg = np.array(d.geom_xmat[g]).reshape(3, 3)
            if m.geom_type[g] == 7:
                mid = m.geom_dataid[g]
                v = np.array(m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]) @ Rg.T
                a, z = v.min(0) + d.geom_xpos[g], v.max(0) + d.geom_xpos[g]
            else:
                h = np.abs(Rg) @ np.array(m.geom_size[g])
                a, z = d.geom_xpos[g] - h, d.geom_xpos[g] + h
            lo.append(a - inflate)
            hi.append(z + inflate)
        return (np.array(lo), np.array(hi)) if lo else (np.zeros((0, 3)), np.zeros((0, 3)))

    def _approach_R(self, item: str, g, z_grasp: float):
        """None if the hand can come straight down onto (g, z_grasp) in the usual orientation; otherwise the
        smallest tilt about world y (the fingers' spread axis) that clears every obstacle all the way down, or None
        if no tilt does (then the usual approach is tried anyway)."""
        top = self._g_top(item)
        P = self._hand_points()                     # nothing beyond the hand's reach from g can touch it
        lo, hi = self._g_obstacles(item, fixtures_only=True,
                                   near=(g, float(np.max(np.linalg.norm(P[:, :2], axis=1))) + 0.15))
        return approach_tilt(self._hand_points(), self.R0, self.TILTS, self.HOVER, g, z_grasp, lo, hi, top)

    def _item_box(self, item: str):
        m, d = self.env.sim.model, self.env.sim.data
        bid = self.env.obj_body_id[self.lib[item]]
        lo, hi = [], []
        for g in range(m.ngeom):
            if m.geom_bodyid[g] == bid and (m.geom_contype[g] or m.geom_conaffinity[g]):
                h = np.abs(np.array(d.geom_xmat[g]).reshape(3, 3)) @ np.array(m.geom_size[g])
                lo.append(d.geom_xpos[g] - h)
                hi.append(d.geom_xpos[g] + h)
        return np.min(lo, axis=0), np.max(hi, axis=0)

    def _slide_out(self, item: str, margin: float = 0.015):
        """(lift, shift): how far to raise the item (to 1 cm under the lowest obstacle above it) and then move it
        sideways (along x or y, shortest first, every centimetre of the way clear at that height) so that it is no
        longer under anything; None if nothing is above it. Lifting straight up tore the bowl out of the fingers on
        the open drawer's bottom, the bowl being half under the drawer (2026-12-06)."""
        a, b = self._g_item_box(item)
        lo, hi = self._g_obstacles(item, inflate=0.0)
        return slide_out(a, b, lo, hi, self.SAFE_Z, margin)

    def rim(self, item: str):
        """(horizontal radius of the farthest collision geom centre, top height), both relative to the body origin.
        Read from the simulator for now; the perception counterpart is the item's point-cloud extent."""
        m, d = self.env.sim.model, self.env.sim.data
        bid = self.env.obj_body_id[self.lib[item]]
        c = d.body_xpos[bid]
        r = max(float(np.linalg.norm((d.geom_xpos[g] - c)[:2])) for g in range(m.ngeom)
                if m.geom_bodyid[g] == bid and m.geom_contype[g] != 0)
        return r, self.top_z(item) - float(c[2])

    def pick(self, item: str) -> None:
        c = self._g_pos(item)
        if item == "plate":                         # flat: pinch the rim on the +y side, close to the table
            g = c + np.array([0.0, 0.05, 0.0])      # the rim's collision boxes sit ~5 cm from the centre; 6 mm
            z_grasp = self._g_top(item) - self.PLATE_DEPTH   # below its top fails, 12 mm holds (2026-12-04)
        elif item == "bowl" and self.GRASP:         # the same pinch, placed by the bowl's own size: rim radius
            r, h = self._g_rim(item)                # - 1.5 cm, rim top - 4.7 cm (the original bowl: 3.2 / 0.5 cm)
            g = c + np.array([0.0, r - 0.015, 0.0])
            z_grasp = c[2] + h - 0.047
        elif item == "bowl":                        # short: pinch the rim on the +y side
            g = c + np.array([0.0, 0.032, 0.0])
            z_grasp = c[2] + 0.005
        else:                                       # tall (bottle neck, standing box): grasp just below the
            g = c.copy()                            # top, or the palm (it starts 2 cm above the fingertips)
            z_grasp = self._g_top(item) - 0.015     # lands on the object before the fingers get there
        R = self._approach_R(item, g, z_grasp) if self.CLEAR else None
        self.grip_R = R
        if R is not None:                           # a tilted finger dips: at the usual height the inner one
            z_grasp += self.TILT_DZ                 # pressed on the bowl's floor, only one pad held the rim and
                                                    # the bowl fell as the hand rose (2026-12-06)
        self.transit([g[0], g[1], z_grasp + self.HOVER], -1, R_target=R)
        if R is not None:
            self.rotate_to(R, -1.0)
        # a rim (plate, bowl) must be straddled: the fingers end ~9 mm short of the target there, so only a stall
        # that close counts (a 25 mm one left them resting on the rim); tall items stop on the palm
        self.move_to([g[0], g[1], z_grasp], -1, max_steps=120, stall=0.025 if item in ("cheese", "wine") else 0.011,
                     R_target=R)
        self.gripper(1.0, 20, full=item == "plate", R_target=R)        # a thin rim needs the full squeeze
        self._carrying = item
        self._grasp_off = (item, c - self.eef)          # the item as estimated before the pick, relative to the hand
        if self.CLEAR:                              # out from under whatever is above before lifting
            out = self._slide_out(item)
            if out is not None:
                lift, shift = out
                self.move_to(self.eef + np.array([0, 0, lift]), 1.0, max_steps=60, tol=0.006, R_target=R)
                self.track(self.eef, self.eef + shift, 1.0, speed=0.004, R_target=R)
                g = self.eef.copy()
                z_grasp = g[2]
        # fast: the next transit lifts anyway (not the plate: its tip-over offset in place() was measured this way)
        lift = self.HOVER + 0.05 if self.PROFILE == "v0" or item == "plate" else self.HOVER
        self.move_to([g[0], g[1], z_grasp + lift], 1.0, tol=0.006 if self.PROFILE == "v0" else 0.02, R_target=R)

    def place(self, item: str, target_xyz, drop: float = 0.06) -> None:
        held = self._g_inhand(item)
        off = held - self.eef                       # keep the grasp offset
        if self.GRASP and item == "bowl":           # pinched on one side of the rim the bowl hangs tilted (the 1.5x
            drop = min(drop, 0.02)                  # bowl slips 4 cm in the grip); let go of it low: from 6 cm it
                                                    # landed rim first and bounced 4-9 cm off the plate (2026-12-06)
        if self.PLACE_LOW and item in ("wine", "cheese"):
            drop = min(drop, 0.025)                 # tall narrow bottle topples / small box bounces from 6 cm
        if item == "plate":                         # held by the rim it hangs almost vertical and, released, tips
            off[:2] = [0.017, 0.036]                # over to land 1.7 / 3.6 cm from the hand (x / y), measured
                                                    # on two placements (2026-12-04)
        t = np.asarray(target_xyz, dtype=float)
        R, self.grip_R = self.grip_R, None          # carried and set down the way it was picked (CLEAR)
        above = t - off + np.array([0, 0, drop + (0.12 if self.PROFILE == "v0" or item == "plate" else 0.07)])
        self.transit(above, 1.0, R_target=R)
        self.move_to(t - off + np.array([0, 0, drop]), 1.0, max_steps=120, R_target=R)
        self.gripper(-1.0, 15, R_target=R)
        if self.PLACE_LOW:
            for _ in range(6):                      # let the released item settle before lifting the fingers away
                self.step(np.zeros(3), -1.0, R_target=R)
        self._carrying = None
        if self.PROFILE == "v0":
            self.move_to(self.eef + np.array([0, 0, 0.12]), -1.0, R_target=R)
        else:                                   # clear of the released item; the next transit lifts further
            self.move_to(self.eef + np.array([0, 0, 0.08]), -1.0, tol=0.02, R_target=R)
        if R is not None:
            self.rotate_to(self.R0, -1.0)
        self._mem_items.pop(item, None)
        self._pc_cache = None

    def finger_gap(self) -> float:
        return self.joint("gripper0_finger_joint1") - self.joint("gripper0_finger_joint2")

    def set_opening(self, width: float) -> None:
        """Hold the fingers `width` apart. robosuite's Panda gripper integrates the sign of the command into a
        target in [-1 (open), 1 (closed)]; set that target directly (bisection on the settled gap) and hold it
        with command 0, so the fingers do not overshoot the way step-by-step closing does."""
        g = self.env.robots[0].gripper
        lo, hi = -1.0, 1.0
        for _ in range(7):
            mid = (lo + hi) / 2
            g.current_action = np.array([-mid, mid])          # robosuite: closing drives the target to [-1, 1]
            self.settle(8, 0.0)
            if self.finger_gap() > width:
                lo = mid
            else:
                hi = mid
        g.current_action = np.array([-lo, lo])
        self.settle(8, 0.0)

    def handle(self, drawer: str) -> np.ndarray:
        """The handle bar: the drawer body's collision geom furthest along the direction the drawer opens (the slide
        joint's axis; q < 0 is open). Same as the old "front-most along +y" for every cabinet facing +y; a cabinet
        turned 180 degrees (LIBERO-PRO swap) used to get its back instead (no drawer is opened there, 2026-12-06)."""
        m, d = self.env.sim.model, self.env.sim.data
        bid = m.body_name2id(self.N(f"wooden_cabinet_1_cabinet_{DRAWERS[drawer]}"))
        j = m.joint_name2id(self.N(f"wooden_cabinet_1_{DRAWERS[drawer]}_level"))
        pull = -(np.array(d.body_xmat[m.jnt_bodyid[j]]).reshape(3, 3) @ np.array(m.jnt_axis[j]))
        gs = [g for g in range(m.ngeom) if m.geom_bodyid[g] == bid and m.geom_contype[g] != 0]
        return np.array(d.geom_xpos[max(gs, key=lambda g: float(np.asarray(d.geom_xpos[g]) @ pull))])

    def drawer_q(self, drawer: str) -> float:
        return self.joint(self.N(f"wooden_cabinet_1_{DRAWERS[drawer]}_level"))

    R_YAW90 = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])   # R0 turned 90° about vertical

    def rotate_to(self, R_target, grip: float, max_steps: int = 80, tol: float = 0.05) -> bool:
        hold = self.eef.copy()
        for _ in range(max_steps):
            if np.linalg.norm(self._rot_err(R_target)) < tol:
                return True
            self.step((hold - self.eef) * 12.0, grip, R_target)
        return False

    # ---- articulated objects: "sticky grasp" -------------------------------------------------------
    # robosuite's Panda finger collision boxes are ~3.8 cm thick, the cabinet handle sits 1.6 cm in front of
    # the drawer and the knob is a low ridged disc, so a true pinch is not physically achievable here (a
    # pinch attempt wedges one finger body between bar and drawer front). As is common in simulation, an
    # articulated joint follows the hand once the hand has *reached* the handle, *closed* the gripper and
    # holds *nothing else*; free objects (bowl, cheese, wine) keep plain contact physics.
    def _dof(self, joint: str) -> int:
        m = self.env.sim.model
        return int(m.jnt_dofadr[m.joint_name2id(joint)])

    def _can_attach(self, point, radius: float = 0.03, max_gap: float = 0.03) -> bool:
        free = not any(self.grasping(x) for x in ("bowl", "cheese", "wine"))
        return free and self.finger_gap() < max_gap and np.linalg.norm(self.eef - point) < radius

    def _drive(self, joint: str, q_des: float, kp: float = 600.0, kd: float = 40.0, limit: float = 60.0) -> None:
        d = self.env.sim.data
        dof, q = self._dof(joint), self.joint(joint)
        d.qfrc_applied[dof] = float(np.clip(kp * (q_des - q) - kd * d.qvel[dof], -limit, limit))

    def _release(self, joint: str) -> None:
        self.env.sim.data.qfrc_applied[self._dof(joint)] = 0.0

    def open_drawer(self, drawer: str, travel: float = 0.155) -> None:
        """Closed fist, fingers down: come down onto the handle bar (1 cm toward the room so the fist clears
        the cabinet top), then pull along +y; the drawer follows if attached. Keeping the gripper vertical
        matters: turning it to point at the cabinet flips the arm into an extended posture that the
        task-space controller cannot recover from."""
        h = self._g_handle(drawer)
        joint = self.N(f"wooden_cabinet_1_{DRAWERS[drawer]}_level")
        self.gripper(1.0, 15)
        R = None
        if drawer == "top_drawer":
            self.transit([h[0], h[1] + 0.012, h[2] + 0.10], 1.0)
            self.move_to([h[0], h[1] + 0.012, h[2] + 0.005], 1.0, max_steps=120, gain=8.0)
        else:
            # lower drawers: coming down from above, the fist lands on the handle of the drawer above; come in
            # from the front at handle height instead, wrist turned so the palm runs along the drawer front
            R = self.R_YAW90
            # fast: turn the wrist on the way (transit), not standing still afterwards
            self.transit([h[0], h[1] + 0.08, h[2] + 0.10], 1.0, R_target=None if self.PROFILE == "v0" else R)
            self.rotate_to(R, 1.0)
            self.move_to([h[0], h[1] + 0.08, h[2]], 1.0, max_steps=150, R_target=R)
            self.move_to([h[0], h[1] + 0.018, h[2]], 1.0, max_steps=150, gain=6.0, R_target=R, stall=0.008)
        attached = self._can_attach(h, radius=0.035)
        q0, y0 = self.joint(joint), self.eef[1]
        start, end = self.eef.copy(), self.eef + np.array([0.0, travel, 0.0])
        # 6 mm / step left the drawer short of LIBERO's Open (q < -0.14; ours is < -0.03) or not opened at all
        n = int(travel / (0.003 if self.PROFILE == "v0" else 0.004))                          # (2026-12-04)
        for k in range(1, n + 1):
            if attached:
                self._drive(joint, q0 - (self.eef[1] - y0))
            self.step((start + (end - start) * k / n - self.eef) * 15.0, 1.0, R)
        if attached:
            for _ in range(10):
                self._drive(joint, q0 - (self.eef[1] - y0))
                self.step(np.zeros(3), 1.0, R)
            self._release(joint)
        if self.PROFILE == "v0":
            self.move_to(self.eef + np.array([0, 0.03, 0.0]), 1.0, R_target=R)
            self.move_to(self.eef + np.array([0, 0.0, 0.12]), 1.0, R_target=R)
        else:                                   # back off and up in one move
            self.move_to(self.eef + np.array([0, 0.03, 0.12]), 1.0, tol=0.02, R_target=R)
        if R is not None and self.PROFILE == "v0":   # fast: the next move turns the wrist back (step() holds R0)
            self.rotate_to(self.R0, 1.0)
        self.gripper(-1.0, 10)

    # Contact-only drawer opening (no joint forces): the open-gripper hook π0.5 uses (docs/libero/drawer_study,
    # 2026-12-05). One finger rests on the handle bar's back-top edge and the hand pulls toward the room while
    # pressing down. Hook poses are grip-site offsets from the handle bar's centre, measured on π0.5's successful
    # episodes: top drawer with the gripper vertical (fingers spread along y); lower drawers with the hand tilted
    # ~57° toward the cabinet (fingers spread along the bar), since a vertical descent meets the drawer above's handle.
    # oracle in_hand: 1 = holding() (grasp check or "touches only the gripper"), 0 = grasp check only (every run
    # before 2026-12-05 evening, kept bit-identical)
    HOLD_ORACLE = int(os.environ.get("SWM_LIBERO_HOLD", "0"))
    ASSIST = int(os.environ.get("SWM_LIBERO_ASSIST", "1"))     # 1: sticky grasp (every run so far); 0: hook
    # 1: leave the joints clear of LIBERO's strict thresholds, with the margins agreed with the state-model line
    # (2026-12-06; docs/state-model.md §4.2): a drawer pushed until its front meets the frame, q ~ +0.0017 (checker
    # q > 0, closed_strict q >= 0.001; the +0.01 joint limit is out of reach), the lower drawers with the hand tilted,
    # since a vertical fist's palm stalls on the handle above at q = -0.014; the knob turned off against its -0.005
    # stop (checker q < 0, device_off_strict q <= -0.002). 0: every run before (bit-identical).
    MARGIN = int(os.environ.get("SWM_LIBERO_MARGIN", "0"))
    PLACE_LOW = int(os.environ.get("SWM_LIBERO_PLACE_LOW", "0"))
    KNOB_SEAT = int(os.environ.get("SWM_LIBERO_KNOB_SEAT", "0"))
    KNOB_OFF_SWEEP = float(os.environ.get("SWM_LIBERO_KNOB_OFF_SWEEP", "0"))
    R_TILT = np.array([[0.06, 0.998, 0.001], [0.538, -0.031, -0.842], [-0.841, 0.052, -0.539]])
    HOOK = {"top_drawer": (np.array([-0.01, 0.045, 0.0175]), np.array([0.0, 0.75, -0.47])),
            "middle_drawer": (np.array([0.005, -0.011, 0.03]), np.array([-0.2, 0.85, -0.8])),
            "bottom_drawer": (np.array([0.005, -0.011, 0.03]), np.array([-0.2, 0.85, -0.8]))}

    def open_drawer_hook(self, drawer: str, travel: float = 0.155) -> None:
        h = self._g_handle(drawer)
        off, pull = self.HOOK[drawer]
        R = None if drawer == "top_drawer" else self.R_TILT
        self.gripper(-1.0, 10)
        # top: from above and in front; lower drawers: level with the hook point, 7 cm in front — coming down
        # from above put both fingers on the top drawer's handle where the cabinet stands near the base (PRO swap)
        pre = h + off + (np.array([0.0, 0.03, 0.06]) if R is None else np.array([0.0, 0.07, 0.0]))
        self.transit(pre, -1.0, R_target=R)
        if R is not None:
            self.rotate_to(R, -1.0)
        self.move_to(h + off, -1.0, max_steps=80, tol=0.004, R_target=R, stall=0.006)
        # settle the finger onto the bar before pulling: near the base π0.5's open-loop pull alone did not press it
        # down and the finger slid over the bar (2026-12-05)
        self.move_to(self.eef - np.array([0.0, 0.0, 0.02]), -1.0, max_steps=15, tol=0.002, R_target=R, stall=0.02)
        x0, y0 = self.eef[0], self.eef[1]
        for _ in range(int(travel / 0.006) + 15):          # ~7 mm per step when hooked; stop on distance or stall
            if self.eef[1] - y0 >= travel:
                break
            before = self.eef[1]
            a = pull.copy()
            a[0] = np.clip((x0 - self.eef[0]) * 15.0, -0.3, 0.3)    # hold x over the bar (it drifted off near the base)
            self.step(a, -1.0, R)
            if self.eef[1] - before < 0.0005 and self.eef[1] - y0 > 0.01:
                break
        self.move_to(self.eef + np.array([0.0, 0.02, 0.08]), -1.0, tol=0.02, R_target=R)
        if R is not None:
            self.rotate_to(self.R0, -1.0)

    def knob_center(self) -> np.ndarray:
        m, d = self.env.sim.model, self.env.sim.data
        bid = m.body_name2id(self.N("flat_stove_1_button"))
        gs = [g for g in range(m.ngeom) if m.geom_bodyid[g] == bid and m.geom_contype[g] != 0]
        return np.mean([d.geom_xpos[g] for g in gs], axis=0)

    def turn_knob(self, on: bool) -> None:
        """Grasp the knob from above and twist the wrist; the knob follows if attached. MARGIN, off: from an "on"
        knob, first the plain twist back to about zero, then a second grasp turns it against the stop. One long twist
        past the stop left the wrist so turned that the arm could not lift away, and the fingers dragged the knob
        back to -0.0005 (probe 2026-12-06, 2 of 20 scenes); a short twist from about zero ended at -0.0043..-0.0047."""
        if not on and self.KNOB_OFF_SWEEP > 0 and not self.ASSIST:
            self._knob_assumed = 0.0
            self._turn_knob(False, to_stop=True, twist_override=-self.KNOB_OFF_SWEEP)
            return
        self._knob_assumed = 0.0 if on else 0.8
        if self.KNOB_SEAT and not on and self._g_knob_q() < 0.1:
            self._turn_knob(True, to_stop=False, twist_override=0.30)   # seat pads on a resting knob to break stiction
            self._knob_assumed = 0.30
        if self.MARGIN and not on and self._g_knob_q() > 0.1:
            self._turn_knob(False, to_stop=False)
            self._knob_assumed = 0.0
        self._turn_knob(on, to_stop=bool(self.MARGIN) and not on)

    def _turn_knob(self, on: bool, to_stop: bool, twist_override=None) -> None:
        joint, c = self.N("flat_stove_1_button"), self._g_knob()
        self.gripper(-1.0, 10)
        self.transit([c[0], c[1], c[2] + 0.10], -1.0)
        self.move_to([c[0], c[1], c[2] + 0.01], -1.0, max_steps=200)     # near the base the arm is slow
        self.gripper(1.0, 20)
        attached = self.ASSIST and self._can_attach(c, radius=0.035, max_gap=0.075)  # fingers close on a 6.8 cm knob
        q0, q_goal = self._g_knob_q(), (0.8 if on else -0.003)
        twist = q_goal - q0 if twist_override is None else twist_override
        if to_stop and twist_override is None:
            # the off stop is only 5 mrad below LIBERO's q < 0. Twist past it whatever the start: coming down on a
            # knob at rest already presses it to the stop (q0 = -0.005), so the old relative twist turned it the
            # wrong way and it ended at +0.002 (probe 2026-12-06: 1/20 off from the reset state)
            twist = min(twist, 0.0) - (0.25 if self.KNOB_SEAT else 0.08)
        for k in range(1, 41):
            yaw = twist * k / 40
            Rz = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
            if attached:
                self._drive(joint, q0 + yaw, kp=30.0, kd=1.0, limit=15.0)
            self.step((np.array([c[0], c[1], c[2] + 0.01]) - self.eef) * 10.0, 1.0, Rz @ self.R0)
        if attached:
            for _ in range(10):
                self._drive(joint, q_goal, kp=30.0, kd=1.0, limit=15.0)
                self.step(np.zeros(3), 1.0, Rz @ self.R0)
            self._release(joint)
        sweep_off = self.KNOB_OFF_SWEEP > 0 and not self.ASSIST
        if to_stop and not sweep_off:          # let the knob come to rest against the stop before letting go
            for _ in range(10):
                self.step((np.array([c[0], c[1], c[2] + 0.01]) - self.eef) * 10.0, 1.0, Rz @ self.R0)
        for _ in range(12):                    # open with the wrist still twisted: gripper() would turn it back
            self.step(np.zeros(3), -1.0, Rz @ self.R0)            # to R0 and drag the knob with it
        if sweep_off and to_stop:              # holding at the stop then lifting straight up dragged the ridged knob
            self.move_to(self.eef + np.array([0.04, 0, 0.08]), -1.0, tol=0.01, R_target=Rz @ self.R0)  # back >0
        elif to_stop:                          # straight up first: the oblique exit dragged the open fingers over the
            self.move_to(self.eef + np.array([0, 0, 0.05]), -1.0, tol=0.01, R_target=Rz @ self.R0)   # ridges
            # back off outward (+x, away from the base) as well as up: the knob sits low, ~24 cm in front of the base,
            # and a straight lift with the wrist twisted folded the elbow onto its joint limit (q4 = -3.07) in 3 of 16
            # scenes, after which the arm could not reach the drawer handle any more (2026-12-03)
            self.move_to(self.eef + np.array([0.08, 0, 0.08]), -1.0, R_target=Rz @ self.R0)
        else:
            self.move_to(self.eef + np.array([0.08, 0, 0.08]), -1.0, R_target=Rz @ self.R0)
        self.rotate_to(self.R0, -1.0)

    def close_drawer(self, drawer: str) -> None:
        """Closed fist, wrist turned 90° so the 21 cm-wide palm runs along the drawer front (pointing it at
        the cabinet jams the palm against the frame before the drawer shuts), push the handle back."""
        h = self._g_handle(drawer)
        h_closed_y = h[1] + self._g_drawer_q(drawer)         # handle y once the drawer is shut
        R = self.R_YAW90
        self.gripper(1.0, 15)
        if self.MARGIN and drawer != "top_drawer":
            # the hook's tilted hand, fingertips on the bar's front face: the palm stays in front of the handle above
            R = self.R_TILT
            self.transit([h[0], h[1] + 0.07, h[2]], 1.0, R_target=R)
            self.rotate_to(R, 1.0)
        else:
            self.transit([h[0], h[1] + 0.05, h[2] + 0.10], 1.0)
            self.rotate_to(R, 1.0)
            self.move_to([h[0], h[1] + 0.05, h[2]], 1.0, max_steps=120, R_target=R)
        q_shut, past = (0.0015, -0.006) if self.MARGIN else (0.0005, 0.004)    # MARGIN: at the frame (+0.0017)
        self.track(self.eef, [h[0], h_closed_y + past, h[2]], 1.0, speed=0.003, R_target=R)
        last = None
        for _ in range(40 if self.MARGIN else 25):       # LIBERO counts a drawer as closed only at q > 0
            if self._sim_geom(7):
                if self.drawer_q(drawer) > q_shut:
                    break
            else:                                        # no joint reading: push until the hand stops moving
                if last is not None and last - self.eef[1] < 0.0003:
                    break
                last = self.eef[1]
            self.step(np.array([0.0, -0.5, 0.0]), 1.0, R)
        # the tilted hand's palm brushed the handles above when lifting 6 cm out: back off further first
        self.move_to(self.eef + np.array([0, 0.12 if R is self.R_TILT else 0.06, 0.0]), 1.0, R_target=R)
        self.move_to(self.eef + np.array([0, 0.0, 0.10]), 1.0, R_target=R)
        self.rotate_to(self.R0, -1.0)
        self.gripper(-1.0, 10)

    # state-model regions (libero_scene.SM_PRO_REGIONS) -> the support target_of() already places into that region
    REGION_TARGET = {"stove_cook": "stove", "cabinet_top_side": "cabinet_top", "rack_region": "rack",
                     "stove_front": "stove_front"}

    def target_of(self, item: str, dest: str) -> np.ndarray:
        if not self._sim_geom(5):
            t = self._target_est(item, dest)
            if t is not None:
                return t
        if dest == "table":
            return self.body_pos(self.lib[item]) * np.array([1, 1, 0]) + np.array([0, 0, 0.9])
        if dest in self.supports:
            name = self.supports[dest]
            if name in self.env.obj_body_id and dest == "plate":
                return self.body_pos(name) + np.array([0, 0, 0.02])
            return self.free_spot(item, name) + np.array([0, 0, 0.02])
        if dest in DRAWERS:
            # the region site moves with the drawer; drop at its centre (offsetting toward the front leaves the
            # bowl leaning on the front panel, taller than the opening, and the drawer then cannot shut)
            return self.site_pos(self.N(f"wooden_cabinet_1_{DRAWERS[dest]}_region"))
        if dest == "bowl":
            return self.body_pos(self.lib["bowl"]) + np.array([0, 0, 0.03])
        raise ValueError(dest)

    def _target_est(self, item: str, dest: str):
        """target_of() from the point-cloud estimates (plan items 1 and 5); None: read the simulator (and count it).
        The table region in front of the stove is map knowledge (its BDDL region), read as before."""
        if dest == "stove_front":
            return None
        if dest == "table":
            return self._g_pos(item) * np.array([1, 1, 0]) + np.array([0, 0, 0.9])
        if dest in ("plate", "bowl"):
            return self._g_pos(dest) + np.array([0, 0, 0.02 if dest == "plate" else 0.03])
        c = self._g_target(dest)
        if c is None:
            return None
        if dest in DRAWERS:
            return c
        return self._free_spot_est(item, dest, c) + np.array([0, 0, 0.02])

    def _free_spot_est(self, item: str, dest: str, c, clearance: float = 0.01) -> np.ndarray:
        """free_spot() around an estimated region centre: the region's half size is prior object-model knowledge
        (the smaller of its two, so a square that does not depend on the fixture's orientation), the other items'
        positions are the estimates."""
        from .pc_geom import SITES
        m = self.env.sim.model
        half = float(np.min(m.site_size[m.site_name2id(self.N(SITES[dest]))][:2]))
        r = self.radius.get(item, 0.04)
        others = []
        for x, rx in self.radius.items():
            if x == item or x not in self.lib:
                continue
            p = self._g_pos(x)
            if np.all(np.abs(p[:2] - c[:2]) <= half + rx) and c[2] - 0.05 < p[2] < c[2] + 0.25:
                others.append((p[:2], rx))
        if not others:
            return np.asarray(c, dtype=float)
        lim = max(half - 0.6 * r, 0.0)
        best, best_key = np.asarray(c, dtype=float), None
        for u in np.linspace(-1, 1, 11):
            for v in np.linspace(-1, 1, 9):
                loc = np.array([u, v]) * lim
                xy = c[:2] + loc
                clear = min(np.linalg.norm(xy - o) - ro for o, ro in others) - r
                key = (1, -np.linalg.norm(loc)) if clear >= clearance else (0, clear)
                if best_key is None or key > best_key:
                    best, best_key = np.array([xy[0], xy[1], c[2]]), key
        return best

    def execute(self, action: str, args: Sequence[str]) -> None:
        """Run the skill for a prior-domain action; success is judged afterwards by observe()."""
        self._pc_cache = None                        # the skills' point-cloud estimates: perceived afresh per call
        if action.startswith("pick"):                # pick_on / pick_in / pick_at (state-model vocabulary)
            self.pick(args[1])
        elif action == "place_at":                   # (h, x, region, support): into the named region on its support
            self.place(args[1], self.target_of(args[1], self.REGION_TARGET.get(args[2], args[2])))
        elif action.startswith("place"):             # place_on / place_in, and the state model's place_on_item /
            self.place(args[1], self.target_of(args[1], args[2]))       # place_in_item (onto / into an item)
        elif action == "open" and args[1] in DRAWERS:
            (self.open_drawer if self.ASSIST else self.open_drawer_hook)(args[1])
        elif action == "close" and args[1] in DRAWERS:
            self.close_drawer(args[1])
        elif action in ("rotate_on", "rotate_off") and args[1] == "knob":
            self.turn_knob(action == "rotate_on")
        else:
            raise NotImplementedError(action)
        if action.startswith(("pick", "place")):
            self._forget(args[1])
        self.settle(self._wait(10), -1.0 if not action.startswith("pick") else 1.0)
