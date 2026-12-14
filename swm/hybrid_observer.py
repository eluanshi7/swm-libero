"""Hybrid S2 observer (DESIGN §18.8 follow-up): the fine-tuned VLM answers the 45 semantic questions, and
RGB-D point clouds + gripper proprioception fill the geometric / strict atoms outside the VLM vocabulary
(`at(x, region)`, `centered(x, y)`, `closed_strict(d)`, `device_off_strict(stove)`).

Compliance (same contract as libero_perception.Perceiver): item poses and drawer/knob displacements come from
the two cameras' point clouds; static fixture/region boxes come from the scene model; gripper hard-stop stalls
(close_drawer pushing to the frame, turn_knob twisting past the off stop) count as proprioception. Simulator
qpos of items, drawers and the knob is NEVER read for observation.

    from swm.hybrid_observer import HybridObserver
    obs = HybridObserver(world, SM_OBJECTS)   # drop-in replacement for vlm_loop.VlmObserver
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from . import pc_geom as G
from . import state_model as SM
from .pc_geom import ITEM_ORIGIN
from .state import SymbolicState
from .vlm_loop import VlmObserver

_FIXTURE_REGION = {"stove": "stove_cook", "cabinet_top": "cabinet_top_side",
                   "rack": "rack_region", "stove_front": "stove_front"}


class HybridObserver:
    """`obs = HybridObserver(world, objects); state = obs(world, atoms=None)`."""

    calls = 0
    seconds = 0.0
    failed = 0

    def __init__(self, world, objects: Optional[dict] = None, cloud_src: str = "ray"):
        self.w, self.objects = world, objects
        self.cloud_src = cloud_src
        self.sam3_seconds = 0.0
        self.vlm = VlmObserver(world, objects)
        self._sm_sim = None
        self._scene = None
        self._cache_key = None
        self._clouds: Dict[str, np.ndarray] = {}
        self._prop_closed: Dict[str, int] = {}
        self._prop_knob_off: Optional[int] = None
        self._step_cache_key = None
        self._step_cache_val = None
        self._wrap_execute(world)

    def _wrap_execute(self, world) -> None:
        if getattr(world, "_hybrid_wrapped", False):
            return
        orig = world.execute

        def execute(action, args):
            out = orig(action, args)
            if action == "close" and len(args) > 1:
                self._prop_closed[args[1]] = world.steps
            elif action == "open" and len(args) > 1:
                self._prop_closed.pop(args[1], None)
            elif action in ("rotate_off", "press_off"):
                self._prop_knob_off = world.steps
            elif action in ("rotate_on", "press_on"):
                self._prop_knob_off = None
            return out

        world.execute = execute
        world._hybrid_wrapped = True

    def _scene_for(self, world):
        if self._scene is None or self._sm_sim is not world.env.sim:
            self._scene = SM.Scene.from_env(world.env)
            self._sm_sim = world.env.sim
        return self._scene

    def _pc(self, world) -> Dict[str, np.ndarray]:
        key = (world.steps, float(world.env.sim.data.time))
        if key != self._cache_key:
            if self.cloud_src == "sam3":
                import time
                t0 = time.time()
                self._clouds = G.sam3_clouds(world)
                self.sam3_seconds += time.time() - t0
            else:
                self._clouds = G.ray_clouds(world)
            self._cache_key = key
        return self._clouds

    def _item(self, C: Dict[str, np.ndarray], x: str) -> Optional[dict]:
        est = G.item_of(C, x)
        return None if est is None or est.get("remembered") else est

    def _fixture_xy(self, scene, key: str) -> Optional[np.ndarray]:
        if key == "table":
            return np.asarray(self.w.body_pos(self.w.N("table"))[:2])
        try:
            c, _, _ = SM._site_frame(scene, _FIXTURE_REGION[key])
            return np.asarray(c[:2])
        except Exception:                                  # noqa: BLE001 — region absent in this scene
            return None

    def _geometric(self, world, atoms: Sequence[tuple], base: SymbolicState) -> Tuple[set, set]:
        C = self._pc(world)
        need_scene = any(a[0] in ("at", "centered") for a in atoms)
        scene = self._scene_for(world) if need_scene else None
        th = scene.th if need_scene else None
        rel, unk, fal = set(), set(), set()

        def put(v: str, a: tuple) -> None:
            (rel if v == "T" else unk if v == "U" else fal).add(a)

        items = {}
        for a in atoms:
            if a[0] in ("at", "centered") and a[1] not in items:
                items[a[1]] = self._item(C, a[1])

        for a in map(tuple, atoms):
            pred = a[0]
            if pred == "at" and a[2] in SM.REGIONS:
                x, r = a[1], a[2]
                if ("in_hand", "right", x) in base.relations:
                    put("F", a)
                    continue
                est = items.get(x)
                if est is None:
                    put("U", a)
                    continue
                dx, dy, dz = ITEM_ORIGIN[x]
                p = np.array([est["c_xy"][0] + dx, est["c_xy"][1] + dy, est["bottom_z"] + dz])
                if r not in scene.site:
                    put("U", a)
                    continue
                xy, z = SM._under(scene, r, p)
                put(SM.t_and(SM.tri(xy, th.d_pos), SM.tri(min(z + 0.005, 0.10 - z), th.d_band)), a)
            elif pred == "centered":
                x, y = a[1], a[2]
                ex = items.get(x)
                ey = self._item(C, y) if y in ITEM_ORIGIN else None
                cy = ey["c_xy"] if ey is not None else self._fixture_xy(scene, y)
                if ex is None or cy is None:
                    put("U", a)
                else:
                    put(SM.tri(th.centered - float(np.linalg.norm(ex["c_xy"] - cy)), th.d_centered), a)
            elif pred == "in_sweep":
                x, d = a[1], a[2]
                if ("in_hand", "right", x) in base.relations:
                    put("F", a)
                    continue
                est = self._item(C, x)
                cab = C.get("cabinet")
                if est is None or cab is None or len(cab) < 30:
                    put("U", a)
                    continue
                h = G.handle_estimate(cab, d)
                if h is None:
                    put("U", a)
                    continue
                pull, _ = G.back_edge(cab)
                q_est = G.drawer_q_estimate(cab, d, h) or 0.0
                front_xy = (h + q_est * pull)[:2]
                dlt = est["c_xy"] - front_xy
                u = float(dlt @ pull[:2])
                lat = float(abs(dlt @ np.array([-pull[1], pull[0]])))
                put(SM.t_and(SM.tri(min(u + 0.04, 0.28 - u), 0.015), SM.tri(0.16 - lat, 0.015)), a)
            elif pred == "closed_strict":
                d = a[1]
                if ("open", d) in base.relations:
                    put("F", a)
                    continue
                cab = C.get("cabinet")
                q_est = G.drawer_q_estimate(cab, d) if cab is not None and len(cab) >= 30 else None
                if d in self._prop_closed and (q_est is None or q_est > -0.006):
                    put("T", a)                            # close_drawer pushed the handle against the frame stop
                elif q_est is not None and q_est < -0.008:
                    put("F", a)
                else:
                    put("U", a)
            elif pred == "device_off_strict":
                if ("device_on", a[1]) in base.relations:
                    put("F", a)
                elif self._prop_knob_off is not None:
                    put("T", a)                            # turn_knob twisted 0.08 rad past the off stop
                else:
                    put("U", a)
        return rel, unk, fal

    def __call__(self, world=None, atoms=None) -> SymbolicState:
        if world is not None:
            self.w = world
        world = self.w
        sim_time = float(world.env.sim.data.time)
        akey = None if atoms is None else tuple(sorted(map(tuple, atoms)))
        ckey = (id(world), world.steps, sim_time, akey)
        if ckey == self._step_cache_key and self._step_cache_val is not None:
            return self._step_cache_val
        base = self.vlm(world, atoms=atoms)
        if atoms is None:
            atoms = sorted(base.relations | base.unknown)
        rel_add, unk_add, fal_add = self._geometric(world, atoms, base)
        rel = (set(base.relations) - unk_add - fal_add) | rel_add
        unk = (set(base.unknown) - rel_add - fal_add) | unk_add
        out = SymbolicState(frozenset(rel), frozenset(unk))
        world._hybrid_pair = {"obs": {"T": sorted(map(list, out.relations)), "U": sorted(map(list, out.unknown))},
                              "vlm_T": sorted(map(list, base.relations))}
        self._step_cache_key, self._step_cache_val = ckey, out
        return out
