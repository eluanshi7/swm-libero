"""Training data for fine-tuning the perception VLM (DESIGN §10.12, data v1): original LIBERO-goal scene only — no
LIBERO-PRO file, asset or initial state (anti-leakage rules 1–4). Labels from the simulator, in S2's vocabulary
(Episode.oracle: a drawer is open iff q < -0.03), with "unsure" generated where one frame cannot decide.

  collect (physics; macOS or Linux)  random walks over KB-legal skills from seeds 20000+ (test set: 1000–1059),
                                     plus copies of each state with drawers / knob set at random (rare states)
  render  (Linux, OSMesa)            agentview + wrist JPGs; per-object visibility by ray casting → labels
  export                             chat-format JSONL (same questions and system prompt as the zero-shot test)

    MUJOCO_GL=disable .venv-libero/bin/python -m swm.vlm_data collect n=500 procs=12   # or on the PPU
    source /path/to/workspace/env.sh; python -m swm.vlm_data render procs=16
    python -m swm.vlm_data export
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

# v1 (default): the 35-question vocabulary. v2 (SWM_VLM_PRO=1): LIBERO-PRO's vocabulary (45 questions) in the ORIGINAL
# LIBERO-goal scene, loaded from its own push_the_plate_to_the_front_of_the_stove.bddl (it defines the stove-front
# region; the rack is in every goal scene), type-level prior (the plate can be picked) — no LIBERO-PRO file is read.
PRO = int(os.environ.get("SWM_VLM_PRO", "0"))
# v3 (SWM_VLM_V3=1, with SWM_VLM_PRO=1): v2 plus three data fixes and nothing else (user, 2026-12-06) —
#  (1) an item in front of the stove is also on the table in the labels (the PRO labels made them exclusive);
#  (2) the cheese is placed at random, inside the stove-front region or outside it, >= 1.5 cm from its border (our
#      LAYOUT put it at y = 0.25, on the border, so its label flipped with settling);
#  (3) copies with the wine bottle knocked over (a state the PRO closed loop produces and v2 never saw).
V3 = int(os.environ.get("SWM_VLM_V3", "0"))
# v4 (SWM_VLM_V4=1, with V3 and PRO; user 2026-12-06): v3 plus two changes and nothing else —
#  (1) generic appearance randomisation, DESIGN §10.12 rule 3, fixed before any v4 result: every visible object
#      (items, cabinet, stove, rack, table; not the robot, floor or walls) gets a random tint over the full hue range,
#      half the time a texture swapped for another 2D texture of the scene or none, and random specular / shininess /
#      reflectance; the four movable items are also scaled uniformly by 0.8–1.3. Fixtures keep their size: scaling an
#      articulated fixture moves its drawer slides and knob, which the scripted skills are built around.
#      Nothing targets a LIBERO-PRO variant; the appearance is a function of the episode seed only.
#  (2) the questions carry no colour words (vlm_perception.questions(plain=1)).
V4 = int(os.environ.get("SWM_VLM_V4", "0"))
PLAIN = V4
ITEM_SCALE = (0.8, 1.3)
_SCALES: Dict[str, float] = {}          # instance name -> uniform scale, read while a world's objects are built


def item_scales(seed: int) -> Dict[str, float]:
    rng = random.Random(seed * 31 + 1)
    return {LIB[x]: rng.uniform(*ITEM_SCALE) for x in ITEMS}


def _scale_object(obj, s: float) -> None:
    """Uniformly scale one MujocoXMLObject's model before it is compiled: mesh scales, primitive geom sizes, and the
    positions of bodies, geoms, sites and inertials (its bottom / top / radius sites, used for placement, included)."""
    import numpy as np

    def vec(x):
        return np.array([float(v) for v in x.split()])

    def fmt(a):
        return " ".join(f"{v:.6g}" for v in a)
    for mesh in obj.asset.iter("mesh"):
        mesh.set("scale", fmt(vec(mesh.get("scale", "1 1 1")) * s))
    for tree in (obj.worldbody, getattr(obj, "_obj", None)):
        if tree is None:
            continue
        for el in tree.iter():
            if el.tag in ("body", "geom", "site", "inertial") and el.get("pos"):
                el.set("pos", fmt(vec(el.get("pos")) * s))
            if el.tag == "geom" and el.get("fromto"):
                el.set("fromto", fmt(vec(el.get("fromto")) * s))
            if el.tag in ("geom", "site") and el.get("size") and el.get("type", "sphere") != "mesh":
                el.set("size", fmt(vec(el.get("size")) * s))


def _install_scaling() -> None:
    from robosuite.models.objects import MujocoXMLObject
    if getattr(MujocoXMLObject, "_swm_scaling", False):
        return
    orig = MujocoXMLObject.__init__

    def init(self, *a, **kw):
        orig(self, *a, **kw)
        s = _SCALES.get(getattr(self, "name", None))
        if s is not None and abs(s - 1.0) > 1e-6:
            _scale_object(self, s)
    MujocoXMLObject.__init__ = init
    MujocoXMLObject._swm_scaling = True


def apply_colours(w, seed: int) -> None:
    """v4 (1), colour and material half: edit the compiled model's materials (rendering only, physics unchanged)."""
    import colorsys
    rng = random.Random(seed * 31 + 2)
    m = w.env.sim.model._model
    mats, bare = set(), []
    for g in range(m.ngeom):
        if m.geom_group[g] != 1:
            continue
        root = int(m.body_rootid[m.geom_bodyid[g]])
        name = m.body(root).name if root else ""
        if not root or name.startswith(("robot0", "mount0", "gripper0")):
            continue
        if m.geom_matid[g] >= 0:
            mats.add(int(m.geom_matid[g]))
        else:
            bare.append(g)
    texid = m.mat_texid if m.mat_texid.ndim == 1 else m.mat_texid[:, 1]
    tex2d = sorted({int(texid[k]) for k in mats if texid[k] >= 0 and m.tex_type[int(texid[k])] == 0})

    def colour():
        return colorsys.hsv_to_rgb(rng.random(), rng.uniform(0.25, 1.0), rng.uniform(0.35, 1.0))
    for k in sorted(mats):
        m.mat_rgba[k, :3] = colour()
        u = rng.random()
        if tex2d and u < 0.35:
            texid[k] = rng.choice(tex2d)
        elif u < 0.5:
            texid[k] = -1
        m.mat_specular[k] = rng.uniform(0.0, 0.6)
        m.mat_shininess[k] = rng.uniform(0.0, 1.0)
        m.mat_reflectance[k] = rng.uniform(0.0, 0.15)
    for g in bare:
        m.geom_rgba[g, :3] = colour()


if V4:
    _install_scaling()


# v5 (SWM_VLM_V5=1, on top of v4; data prepared on the scheduler's request, training pending the user): every movable
# item, not only the cheese, is placed in or just outside the stove-front region, >= 1.5 cm from its border — v3/v4
# narrowed "in front of the stove" but only ever saw the cheese there and missed on(wine, stove_front) in the PRO loop.
V5 = int(os.environ.get("SWM_VLM_V5", "0"))
ITEM_RADIUS = {"bowl": 0.065, "plate": 0.10, "cheese": 0.035, "wine": 0.04}   # footprint radii at scale 1

# v6 (SWM_VLM_V6=1, on top of v4 or v5; user-approved 2026-12-06): a frame is labelled only once physics has settled —
# every item slower than STILL m/s and resting somewhere (on / in something, or in the hand); otherwise settle up to
# SETTLE_MAX more control steps and skip the frame if it still is not. v4 data had the wine "nowhere" in 13% of the
# knocked-over copies and ~3% of the other frames (recorded mid-fall), which taught the models that a lying bottle need
# not be on the table (the swap-kind regression of v4).
V6 = int(os.environ.get("SWM_VLM_V6", "0"))
STILL = 0.005
SETTLE_MAX = int(os.environ.get("SWM_VLM_SETTLE", "60"))          # extra control steps allowed before skipping
SETTLE_MAX_PLACE_IN = int(os.environ.get("SWM_VLM_SETTLE_PLACE_IN", str(SETTLE_MAX)))

STOVE_FRONT = (-0.09, -0.01, 0.17, 0.25)        # x0, x1, y0, y1 of main_table_stove_front_region (world = table frame)
EDGE = 0.015
DATA = os.environ.get("SWM_VLM_DATA", "docs/libero/perception/vlm-data-v1")   # PPU: symlinks to /root (root disk)
SEED0 = int(os.environ.get("SWM_VLM_SEED0", "20000"))   # v1 20000+, v2 30000+; test set §10.9 is 1000–1059
PUSH_BDDL = "push_the_plate_to_the_front_of_the_stove"
OPEN_Q = -0.03                                  # Episode.oracle: open iff q < -0.03
DRAWER_UNSURE = (-0.05, -0.015)                 # within this band one image cannot tell open from closed
KNOB_ON = 0.5                                   # LIBERO's turn_on: q >= 0.5 (the burner glows)
KNOB_UNSURE = (0.4, 0.6)
VIS_RAY_RES = 64                                # visibility only needs a coarse ray grid (128² cost ~4 s/frame)
MIN_VIS = 4                                     # ray hits (both cameras, 64² each) below this: not seen
                                                # (= §10.9's 15 hits at 128², scaled by the pixel count)
SKILLS = ("pick_on", "pick_in", "place_on", "place_in", "open", "close", "rotate_on", "rotate_off")


def _edge_dist(x: float, y: float) -> float:
    """Distance of (x, y) to the stove-front region's border (positive inside or outside alike)."""
    x0, x1, y0, y1 = STOVE_FRONT
    inside = x0 <= x <= x1 and y0 <= y <= y1
    if inside:
        return min(x - x0, x1 - x, y - y0, y1 - y)
    dx = max(x0 - x, 0.0, x - x1)
    dy = max(y0 - y, 0.0, y - y1)
    return float((dx * dx + dy * dy) ** 0.5)


def place_cheese(w, rng: random.Random, tries: int = 12) -> None:
    """v3 fix (2): the cheese inside the stove-front region or just outside it (half each), never within EDGE of
    its border after settling; other items keep the layout. Falls back to the last try."""
    import numpy as np
    m, d = w.env.sim.model, w.env.sim.data
    adr = m.jnt_qposadr[m.joint_name2id(w.lib["cheese"] + "_joint0")]
    dof = m.jnt_dofadr[m.joint_name2id(w.lib["cheese"] + "_joint0")]
    x0, x1, y0, y1 = STOVE_FRONT
    others = [w.body_pos(w.lib[o])[:2] for o in ("bowl", "plate", "wine")]
    for _ in range(tries):
        if rng.random() < 0.5:
            x, y = rng.uniform(x0 + EDGE + 0.005, x1 - EDGE - 0.005), rng.uniform(y0 + EDGE + 0.005, y1 - EDGE - 0.005)
        else:                                   # a band 2–7 cm outside one of the four sides
            side, off = rng.choice("NSEW"), rng.uniform(0.02, 0.07)
            if side == "N":
                x, y = rng.uniform(x0, x1), y1 + off
            elif side == "S":
                x, y = rng.uniform(x0, x1), y0 - off
            elif side == "E":
                x, y = x1 + off, rng.uniform(y0, y1)
            else:
                x, y = x0 - off, rng.uniform(y0, y1)
        if any(np.hypot(x - p[0], y - p[1]) < 0.09 for p in others):
            continue
        yaw = rng.uniform(-np.pi, np.pi)
        d.qpos[adr:adr + 3] = [x, y, d.qpos[adr + 2] + 0.005]
        d.qpos[adr + 3:adr + 7] = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]
        d.qvel[dof:dof + 6] = 0.0
        w.env.sim.forward()
        w.settle(15)
        c = w.body_pos(w.lib["cheese"])
        if _edge_dist(c[0], c[1]) >= EDGE - 0.003:
            return


def place_items(w, rng: random.Random, tries: int = 15) -> None:
    """v5: one "focus" item (any of the four, uniformly) placed inside the stove-front region or just outside it
    (half each), its centre >= EDGE from the border after settling. Items that would crowd the region are first moved
    to free table space on the right (x 0.08–0.22, the cabinet and rack are at y < -0.2), so the plate and the bowl
    fit too; footprints (scaled in v4) never overlap. Replaces place_cheese (the cheese is one of the four)."""
    import numpy as np
    m, d = w.env.sim.model, w.env.sim.data
    x0, x1, y0, y1 = STOVE_FRONT
    rc = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
    rad = {x: ITEM_RADIUS[x] * _SCALES.get(LIB[x], 1.0) for x in ITEMS}
    focus, inside = rng.choice(list(ITEMS)), rng.random() < 0.5

    def pos(x):
        return np.asarray(w.body_pos(w.lib[x])[:2])

    def free(item, xy):
        return all(np.hypot(*(xy - pos(o))) >= rad[item] + rad[o] + 0.01 for o in ITEMS if o != item)

    def put(item, xy, yaw=0.0):
        adr = m.jnt_qposadr[m.joint_name2id(w.lib[item] + "_joint0")]
        dof = m.jnt_dofadr[m.joint_name2id(w.lib[item] + "_joint0")]
        d.qpos[adr:adr + 2] = xy
        d.qpos[adr + 2] += 0.005
        if yaw:
            d.qpos[adr + 3:adr + 7] = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]
        d.qvel[dof:dof + 6] = 0.0
        w.env.sim.forward()
        w.settle(10)
    for o in ITEMS:                                     # clear the region's surroundings for the focus item
        if o != focus and np.hypot(*(pos(o) - rc)) < rad[o] + rad[focus] + 0.10:
            for _ in range(tries):
                xy = np.array([rng.uniform(0.08, 0.22), rng.uniform(-0.12, 0.32)])
                if np.hypot(*(xy - rc)) >= rad[o] + 0.15 and free(o, xy):
                    put(o, xy)
                    break
    for _ in range(tries):
        if inside:
            xy = np.array([rng.uniform(x0 + EDGE + 0.005, x1 - EDGE - 0.005), rng.uniform(y0 + EDGE + 0.005, y1 - EDGE - 0.005)])
        else:
            side, off = rng.choice("NSEW"), rng.uniform(0.02, 0.07)
            xy = np.array({"N": (rng.uniform(x0, x1), y1 + off), "S": (rng.uniform(x0, x1), y0 - off),
                           "E": (x1 + off, rng.uniform(y0, y1)), "W": (x0 - off, rng.uniform(y0, y1))}[side])
        if not free(focus, xy):
            continue
        put(focus, xy, rng.uniform(-np.pi, np.pi) if focus in ("cheese", "wine") else 0.0)
        w.settle(5)
        if _edge_dist(*pos(focus)) >= EDGE - 0.003:
            break
    for o in ITEMS:                                     # never leave anything on the border (its label would flip)
        if _edge_dist(*pos(o)) < EDGE - 0.003:
            for _ in range(3 * tries):
                xy = np.array([rng.uniform(0.06, 0.25), rng.uniform(-0.15, 0.35)])
                if np.hypot(*(xy - rc)) >= rad[o] + 0.12 and free(o, xy):
                    put(o, xy)
                    break


def _nowhere(atoms) -> List[str]:
    """Items resting nowhere: not on or in anything and not in the hand."""
    placed = {a[1] for a in atoms if a[0] in ("on", "in")} | {a[2] for a in atoms if a[0] == "in_hand"}
    return [x for x in ITEMS if x not in placed]


def _settled(ep, max_steps: int = SETTLE_MAX) -> bool:
    """v6: let physics run (holding what the hand holds) until every item is still and resting somewhere."""
    import numpy as np
    w = ep.w
    m, d = w.env.sim.model, w.env.sim.data
    dofs = [m.jnt_dofadr[m.joint_name2id(w.lib[x] + "_joint0")] for x in ITEMS]
    grip = 1.0 if any(w.grasping(x) for x in ITEMS) else -1.0
    for _ in range(max_steps // 10 + 1):
        held = {x for x in ITEMS if w.holding(x)}       # an item in the hand moves with it: not part of "still"
        speeds = {x: float(np.linalg.norm(d.qvel[k:k + 3])) for x, k in zip(ITEMS, dofs) if x not in held}
        speeds = speeds or {"-": 0.0}
        # user 2026-12-06: whether to skip uses the loose holding() (an item touching only the gripper, e.g. a bowl
        # pinched by its rim, is supported); the labels keep the default _check_grasp, as the test sets do
        nowhere = [x for x in _nowhere(ep.oracle().relations) if x not in held]
        if max(speeds.values()) < STILL and not nowhere:
            return True
        w.settle(10, grip)
    moving = [x for x, v in speeds.items() if v >= STILL]
    _LAST_REASON[:] = [f"nowhere:{x}" for x in nowhere] + [f"moving:{x}" for x in moving]
    return False


_LAST_REASON: List[str] = []


def _physical(w) -> dict:
    """The physical layer of one state, for the skipped frames kept as test cases of a two-layer state (user's idea,
    2026-12-06): each item's position, orientation (wxyz), linear speed and the bodies it touches; the finger gap."""
    import numpy as np
    m, d = w.env.sim.model, w.env.sim.data
    names = [m.body_id2name(m.body_rootid[i]) or "" for i in range(m.nbody)]
    root = {x: m.body_rootid[m.body_name2id(w.lib[x] + "_main")] for x in ITEMS}
    touch = {x: set() for x in ITEMS}
    for c in d.contact[:d.ncon]:
        r1, r2 = m.body_rootid[m.geom_bodyid[c.geom1]], m.body_rootid[m.geom_bodyid[c.geom2]]
        for x, rx in root.items():
            if r1 == rx and r2 != rx:
                touch[x].add(names[r2] or "world")
            elif r2 == rx and r1 != rx:
                touch[x].add(names[r1] or "world")
    out = {}
    for x in ITEMS:
        j = m.joint_name2id(w.lib[x] + "_joint0")
        a, k = m.jnt_qposadr[j], m.jnt_dofadr[j]
        out[x] = {"pos": [round(float(v), 4) for v in d.qpos[a:a + 3]], "quat": [round(float(v), 4) for v in d.qpos[a + 3:a + 7]],
                  "speed": round(float(np.linalg.norm(d.qvel[k:k + 3])), 4), "touches": sorted(touch[x]),
                  "held": bool(w.holding(x))}
    return {"items": out, "finger_gap": round(float(w.finger_gap()), 4)}


def label_stats(path: str = "") -> Dict[str, float]:
    """Share of frames with each item resting nowhere (v6 should bring this to ~0)."""
    path = path or os.path.join(DATA, "labels.jsonl")
    n, c = 0, {x: 0 for x in ITEMS}
    for l in open(path):
        r = json.loads(l)
        n += 1
        for x in _nowhere([tuple(a) for a in r["oracle"]]):
            c[x] += 1
    out = {x: c[x] / max(1, n) for x in ITEMS}
    print(f"{n} frames; resting nowhere: " + ", ".join(f"{x} {100 * v:.2f}% ({c[x]})" for x, v in out.items()))
    return out


def knock_over_wine(ep, rng: random.Random):
    """v3 fix (3): a copy of the current state with the wine bottle lying on the table (unless held) — near the
    stove-front region half the time, where the PRO loop leaves it. Physics settles it; the state is restored
    afterwards. Returns the copy's record (qpos, qvel, atoms) or None."""
    import numpy as np
    w = ep.w
    if w.grasping("wine"):
        return None
    sim = w.env.sim
    m, d = sim.model, sim.data
    q0, v0 = d.qpos.copy(), d.qvel.copy()
    adr = m.jnt_qposadr[m.joint_name2id(w.lib["wine"] + "_joint0")]
    dof = m.jnt_dofadr[m.joint_name2id(w.lib["wine"] + "_joint0")]
    others = [w.body_pos(w.lib[o])[:2] for o in ("bowl", "plate", "cheese")]
    out = None
    for _ in range(8):
        if rng.random() < 0.5:
            x, y = rng.uniform(-0.16, 0.04), rng.uniform(0.10, 0.32)
        else:
            x, y = rng.uniform(-0.25, 0.10), rng.uniform(-0.15, 0.30)
        if any(np.hypot(x - p[0], y - p[1]) < 0.12 for p in others):
            continue
        yaw = rng.uniform(-np.pi, np.pi)
        qy = np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])
        qx = np.array([np.cos(np.pi / 4), np.sin(np.pi / 4), 0.0, 0.0])
        cy, sy, cx, sx = qy[0], qy[3], qx[0], qx[1]
        q = np.array([cy * cx, cy * sx, sy * sx, sy * cx])       # qy ⊗ qx: lie it down, then turn it by yaw
        d.qpos[adr:adr + 3] = [x, y, 0.95]
        d.qpos[adr + 3:adr + 7] = q / np.linalg.norm(q)
        d.qvel[dof:dof + 6] = 0.0
        sim.forward()
        w.settle(25, 1.0 if any(w.grasping(i) for i in ("bowl", "cheese", "plate")) else -1.0)
        if V6 and not _settled(ep):             # still rolling, or resting on nothing: try another spot
            continue
        R = np.asarray(d.xmat[m.body_name2id(w.lib["wine"] + "_main")]).reshape(3, 3)
        if abs(R[2, 2]) < 0.3:                  # its long axis lies flat
            s = ep.oracle()
            out = {"qpos": d.qpos.copy().tolist(), "qvel": d.qvel.copy().tolist(),
                   "atoms": sorted(list(a) for a in s.relations if a[0] in SHOWN)}
            break
    d.qpos[:] = q0
    d.qvel[:] = v0
    sim.forward()
    return out


class ProVocabEpisode:
    """v2: the original LIBERO-goal scene seen in LIBERO-PRO's vocabulary (what libero_eval.Episode is for v1).
    One world per process, reset per episode."""
    _world = None

    def __init__(self, seed: int, layout: bool):
        from libero.libero import get_libero_path
        from .libero_scene import statics
        from .libero_world import LiberoWorld
        from .prior_domain import PriorDomain
        if V4 and ProVocabEpisode._world is not None:   # item sizes are compiled into the model: rebuild per episode
            try:
                ProVocabEpisode._world.env.close()
            except Exception:                           # noqa: BLE001
                pass
            ProVocabEpisode._world = None
        if ProVocabEpisode._world is None:
            LiberoWorld.PROFILE = "fast"
            path = os.path.join(get_libero_path("bddl_files"), "libero_goal", PUSH_BDDL + ".bddl")
            if V4:
                _SCALES.clear()
                _SCALES.update(item_scales(seed))
            ProVocabEpisode._world = LiberoWorld(bddl_path=path, seed=seed, layout=layout, pro=True)
        else:
            ProVocabEpisode._world.reset(seed, layout)
        self.w = ProVocabEpisode._world
        self.w.static_facts = statics(pro=True, prior="generic")
        self.kb = PriorDomain()
        if V5 and layout:
            place_items(self.w, random.Random(seed * 7 + 2))
        elif V3 and layout:
            place_cheese(self.w, random.Random(seed * 7 + 1))

    def oracle(self):
        from .libero_pro import _drawers_explicit
        from .libero_scene import PRO_OBJECTS
        return self.kb.derive(_drawers_explicit(self.w), PRO_OBJECTS)

    observe = oracle

# ------------------------------------------------------------------------------ collect


def _drawer_joint(m, d: str) -> int:
    return m.joint_name2id(f"wooden_cabinet_1_{DRAWERS[d]}_level")


def _qadr(m, name: str) -> int:
    return int(m.jnt_qposadr[m.joint_name2id(name)])


def _penetrating(sim, bodies: set, tol: float = 0.003) -> bool:
    """Any contact deeper than tol between the given bodies and something outside the cabinet."""
    m, d = sim.model, sim.data
    names = [m.body_id2name(i) or "" for i in range(m.nbody)]

    def under(b, roots):
        while b > 0:
            if names[b] in roots:
                return True
            b = m.body_parentid[b]
        return False
    for i in range(d.ncon):
        c = d.contact[i]
        if c.dist > -tol:
            continue
        b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
        for a, b in ((b1, b2), (b2, b1)):
            if under(a, bodies) and not names[b].startswith("wooden_cabinet_1"):
                return True
    return False


def augment(ep, rng: random.Random, k: int) -> List[dict]:
    """k copies of the current state with each empty drawer and the knob set at random (open / closed / on / off
    equally often, never inside the unsure bands); copies whose drawers would cut through an object are dropped.
    Physics is not stepped: these are snapshots, restored afterwards."""
    w = ep.w
    sim = w.env.sim
    m = sim.model
    q0, v0 = sim.data.qpos.copy(), sim.data.qvel.copy()
    s0 = ep.oracle()
    occupied = {a[2] for a in s0.relations if a[0] == "in" and a[2] in DRAWERS}
    knob = _qadr(m, "flat_stove_1_button")
    out = []
    for _ in range(k * 3):
        if len(out) >= k:
            break
        sim.data.qpos[:] = q0
        moved = set()
        for d in DRAWERS:
            if d in occupied or rng.random() < 0.3:
                continue
            q = rng.uniform(-0.16, -0.07) if rng.random() < 0.5 else rng.uniform(-0.008, 0.008)
            sim.data.qpos[int(m.jnt_qposadr[_drawer_joint(m, d)])] = q
            moved.add(f"wooden_cabinet_1_cabinet_{DRAWERS[d]}")
        if rng.random() < 0.7:
            sim.data.qpos[knob] = rng.uniform(0.7, 2.0) if rng.random() < 0.5 else rng.uniform(-0.004, 0.3)
        sim.data.qvel[:] = 0
        sim.forward()
        if moved and _penetrating(sim, moved):
            continue
        s = ep.oracle()
        out.append({"qpos": sim.data.qpos.copy().tolist(), "qvel": sim.data.qvel.copy().tolist(),
                    "atoms": sorted(list(a) for a in s.relations if a[0] in SHOWN)})
    sim.data.qpos[:] = q0
    sim.data.qvel[:] = v0
    sim.forward()
    return out


SHOWN = ("on", "in", "in_hand", "open", "closed", "device_on")


def collect_episode(seed: int, layout: bool, steps: int = 12, aug: int = 2) -> List[dict]:
    from .libero_eval import Episode
    from .libero_scene import PRO_OBJECTS
    from .prior_domain import PriorDomain
    rng = random.Random(seed)
    kb = PriorDomain()
    ep = ProVocabEpisode(seed, layout) if PRO else Episode(seed, layout=layout)
    objects = PRO_OBJECTS if PRO else OBJECTS
    out: List[dict] = []

    def rec(tag):
        kind = tag.split("(")[0]
        _REC[kind] = _REC.get(kind, 0) + 1
        if V6 and not _settled(ep, SETTLE_MAX_PLACE_IN if kind == "place_in" else SETTLE_MAX):   # never mid-fall
            _SKIP[kind] = _SKIP.get(kind, 0) + 1
            for why in _LAST_REASON:
                _WHY[f"{kind} {why}"] = _WHY.get(f"{kind} {why}", 0) + 1
            _SKIPPED_STATES.append({"seed": seed, "layout": layout, "after": tag, "why": list(_LAST_REASON),
                                    "qpos": ep.w.env.sim.data.qpos.copy().tolist(), "qvel": ep.w.env.sim.data.qvel.copy().tolist(),
                                    "atoms": sorted(list(a) for a in ep.oracle().relations if a[0] in SHOWN),
                                    "physical": _physical(ep.w)})
            return
        s = ep.oracle()
        base = {"seed": seed, "layout": layout, "k": len([r for r in out if r["aug"] == 0]), "after": tag}
        out.append({**base, "aug": 0, "qpos": ep.w.env.sim.data.qpos.copy().tolist(),
                    "qvel": ep.w.env.sim.data.qvel.copy().tolist(),
                    "atoms": sorted(list(a) for a in s.relations if a[0] in SHOWN)})
        for i, a in enumerate(augment(ep, rng, aug)):
            out.append({**base, "aug": i + 1, **a})
        if V3 and rng.random() < 0.3:
            f = knock_over_wine(ep, rng)
            if f is not None:
                out.append({**base, "aug": 9, "after": tag + " +wine knocked over", **f})
    rec("start")
    for _ in range(steps):
        s = ep.observe()
        legal = [(a, args) for a, args in kb.applicable(s, objects) if a in SKILLS]
        if not legal:
            break
        a, args = rng.choice(sorted(legal))
        try:
            ep.w.execute(a, args)
        except NotImplementedError:
            continue
        except Exception as e:                  # noqa: BLE001 — a skill blowing up ends the walk, not the run
            print(f"seed {seed}: {a}{args} raised {type(e).__name__}: {e}", flush=True)
            break
        rec(f"{a}({','.join(args)})")
    return out


_REC: Dict[str, int] = {}                # base frames attempted / skipped per action type (this process, this job)
_SKIP: Dict[str, int] = {}
_WHY: Dict[str, int] = {}                # "<action> nowhere:<item>" / "<action> moving:<item>"
_SKIPPED_STATES: List[dict] = []         # the skipped frames themselves (kept: states the vocabulary cannot describe)


def _collect_job(a):
    _REC.clear()
    _SKIP.clear()
    _WHY.clear()
    _SKIPPED_STATES.clear()
    recs = collect_episode(*a)
    return {"recs": recs, "attempted": dict(_REC), "skipped": dict(_SKIP), "why": dict(_WHY),
            "skipped_states": list(_SKIPPED_STATES)}


def collect(n: int = 500, procs: int = 12, steps: int = 12, aug: int = 2, start: int = 0, out: str = "states.jsonl") -> str:
    """Episodes SEED0+start .. SEED0+start+n-1, half our layout, half LIBERO's own. Appends (resumable by seed).
    `out`: several collectors running at once must write different files (concatenate them before render)."""
    from multiprocessing import get_context
    os.makedirs(DATA, exist_ok=True)
    path = os.path.join(DATA, out)
    done = set()
    if os.path.exists(path):
        done = {json.loads(l)["seed"] for l in open(path)}
    jobs = [(SEED0 + i, i % 2 == 0, steps, aug) for i in range(start, start + n) if SEED0 + i not in done]
    print(f"{len(jobs)} episodes to collect ({len(done)} done)", flush=True)
    t0, nst = time.time(), 0
    att: Dict[str, int] = {}
    skp: Dict[str, int] = {}
    why: Dict[str, int] = {}
    with get_context("spawn").Pool(procs) as pool, open(path, "a") as f, \
            open(os.path.join(DATA, out.replace(".jsonl", "") + "-skipped-states.jsonl"), "a") as fs:
        for i, job in enumerate(pool.imap_unordered(_collect_job, jobs)):
            ep = job["recs"]
            for k, v in job["attempted"].items():
                att[k] = att.get(k, 0) + v
            for k, v in job["skipped"].items():
                skp[k] = skp.get(k, 0) + v
            for k, v in job.get("why", {}).items():
                why[k] = why.get(k, 0) + v
            for r in job.get("skipped_states", []):
                fs.write(json.dumps(r) + "\n")
            for r in ep:
                f.write(json.dumps(r) + "\n")
            f.flush()
            nst += len(ep)
            if (i + 1) % 20 == 0:
                print(f"  {i + 1}/{len(jobs)} episodes, {nst} states, {time.time() - t0:.0f}s", flush=True)
    print(f"done: {nst} states in {time.time() - t0:.0f}s → {path}", flush=True)
    if V6:
        rep = {"attempted": att, "skipped": skp, "skip_rate": sum(skp.values()) / max(1, sum(att.values())),
               "by_action": {k: skp.get(k, 0) / v for k, v in sorted(att.items())},
               "why": dict(sorted(why.items(), key=lambda kv: -kv[1])), "hold_oracle": os.environ.get("SWM_LIBERO_HOLD", "0"),
               "settle_max": SETTLE_MAX, "settle_max_place_in": SETTLE_MAX_PLACE_IN, "skip_support": "holding()"}
        json.dump(rep, open(os.path.join(DATA, out.replace(".jsonl", "") + "-skipped.json"), "w"), indent=1)
        print(f"skipped {sum(skp.values())}/{sum(att.values())} base frames ({100 * rep['skip_rate']:.1f}%); by action: "
              + ", ".join(f"{k} {100 * v:.1f}%" for k, v in rep["by_action"].items()), flush=True)
        print("top reasons: " + ", ".join(f"{k} {v}" for k, v in list(rep["why"].items())[:8]), flush=True)
    return path


# ------------------------------------------------------------------------------ render + labels

VIS_BODIES = {**{x: LIB[x] + "_main" for x in ITEMS},
              **{d: f"wooden_cabinet_1_cabinet_{r}" for d, r in DRAWERS.items()},
              "stove": "flat_stove_1_burner_plate", "rack": "wine_rack_1_main"}


def unseen(a: tuple, vis: Dict[str, int]) -> bool:
    """The old labels' visibility rule: the question is about something the cameras do not show (fewer than MIN_VIS ray
    hits) — the item, the drawer, the stove, or an item / rack it would stand on or in."""
    def seen(o):
        return vis.get(o, 0) >= MIN_VIS
    p = a[0]
    if p == "open":
        return not seen(a[1])
    if p == "device_on":
        return not seen("stove")
    if p == "in_hand":
        return not seen(a[2])
    if p in ("on", "in"):
        return not seen(a[1]) or ((a[2] in ITEMS or a[2] == "rack") and not seen(a[2]))
    return False


def labels(atoms: List[list], vis: Dict[str, int], drawer_q: Dict[str, float], knob_q: float) -> Dict[int, str]:
    """Answer per question (index into vlm_perception.questions()): yes / no / unsure."""
    from .vlm_perception import questions
    A = {tuple(a) for a in atoms}
    if V3:                                      # fix (1): in front of the stove is on the table too
        A |= {("on", a[1], "table") for a in A if a[0] == "on" and a[2] == "stove_front"}
    out = {}
    for i, (_, a) in enumerate(questions(PRO)):
        p = a[0]
        ans = "yes" if a in A else "no"
        if unseen(a, vis):
            ans = "unsure"
        elif p == "open" and DRAWER_UNSURE[0] < drawer_q[a[1]] < DRAWER_UNSURE[1]:
            ans = "unsure"
        elif p == "device_on" and KNOB_UNSURE[0] < knob_q < KNOB_UNSURE[1]:
            ans = "unsure"
        out[i] = ans
    return out


def world_for(st: dict, render: bool = False):
    """The world a collected state belongs to: same BDDL, same item scales (v4+), same colours when rendering."""
    from .libero_world import LiberoWorld
    kw = {}
    if PRO:                                     # v2: the same original BDDL the states were collected in
        from libero.libero import get_libero_path
        kw = {"bddl_path": os.path.join(get_libero_path("bddl_files"), "libero_goal", PUSH_BDDL + ".bddl"),
              "pro": True}
    if V4:
        _SCALES.clear()
        _SCALES.update(item_scales(st["seed"]))
    w = LiberoWorld(seed=st["seed"], layout=st["layout"], render=render, **kw)
    if V4 and render:
        apply_colours(w, st["seed"])
    return w


def _render_chunk(args) -> List[dict]:
    states, size, outdir = args
    devs = os.environ.get("SWM_EGL_DEVICES")    # e.g. "6,7" on L20: spread the render workers over GPUs
    if devs:
        ds = devs.split(",")
        os.environ["MUJOCO_EGL_DEVICE_ID"] = ds[os.getpid() % len(ds)]
    import imageio
    from . import libero_perception as LP
    from .libero_perception import Perceiver
    LP.RAY_RES = VIS_RAY_RES
    from .vlm_perception import CAMS
    out, w, key0 = [], None, None
    for st in states:
        key = (st["seed"], st["layout"])
        if key != key0:
            w, key0 = world_for(st, render=True), key
            w.env.sim._render_context_offscreen.vopt.geomgroup[0] = 0     # OSMesa draws collision geoms otherwise
            per = Perceiver(w)
        sim = w.env.sim
        m = sim.model
        sim.data.qpos[:] = np.asarray(st["qpos"])
        sim.data.qvel[:] = np.asarray(st["qvel"])
        sim.forward()
        w.env._post_process()                   # toggles the burner's visual site
        sim.forward()
        clouds = per.clouds()                   # ray casting through both cameras: what is visible
        vis = {o: int(len(clouds.get(b, ()))) for o, b in VIS_BODIES.items()}
        dq = {d: float(sim.data.qpos[int(m.jnt_qposadr[_drawer_joint(m, d)])]) for d in DRAWERS}
        kq = float(sim.data.qpos[_qadr(m, "flat_stove_1_button")])
        files = {}
        stem = f"s{st['seed']}_{int(st['layout'])}_k{st['k']:02d}_a{st['aug']}"
        for cam in CAMS:
            img = np.ascontiguousarray(sim.render(camera_name=cam, width=size, height=size)[::-1])
            rel = f"{stem}_{cam.split('_')[-1]}.jpg"
            imageio.imwrite(os.path.join(outdir, rel), img, quality=92)
            files[cam] = rel
        out.append({k: st[k] for k in ("seed", "layout", "k", "aug", "after")} |
                   {"oracle": st["atoms"], "images": files, "vis": vis, "drawer_q": dq, "knob_q": kq,
                    "answers": labels(st["atoms"], vis, dq, kq)})
    return out


def render(procs: int = 16, size: int = 512) -> str:
    from multiprocessing import get_context
    states = [json.loads(l) for l in open(os.path.join(DATA, "states.jsonl"))]
    by_ep: Dict[tuple, list] = {}
    for s in states:
        by_ep.setdefault((s["seed"], s["layout"]), []).append(s)
    img_dir = os.path.join(DATA, "frames")
    os.makedirs(img_dir, exist_ok=True)
    path = os.path.join(DATA, "labels.jsonl")
    done = set()
    if os.path.exists(path):
        done = {json.loads(l)["seed"] for l in open(path)}
    eps = [(e, size, img_dir) for k, e in sorted(by_ep.items()) if k[0] not in done]
    print(f"{len(eps)} episodes to render ({len(done)} done)", flush=True)
    t0, n = time.time(), 0
    with get_context("spawn").Pool(procs) as pool, open(path, "a") as f:
        for i, rows in enumerate(pool.imap_unordered(_render_chunk, eps)):
            for r in rows:
                f.write(json.dumps(r) + "\n")
            f.flush()
            n += len(rows)
            if (i + 1) % 20 == 0:
                print(f"  {i + 1}/{len(eps)} episodes, {n} frames, {time.time() - t0:.0f}s", flush=True)
    print(f"done: {n} frames in {time.time() - t0:.0f}s → {path}", flush=True)
    return path


# ------------------------------------------------------------------------------ stats + export


def stats() -> dict:
    """Label balance per predicate: yes / no / unsure counts."""
    from .vlm_perception import questions
    qs = questions(PRO)
    c: Dict[str, Dict[str, int]] = {}
    n = 0
    for l in open(os.path.join(DATA, "labels.jsonl")):
        r = json.loads(l)
        n += 1
        for i, ans in r["answers"].items():
            p = qs[int(i)][1][0]
            c.setdefault(p, {"yes": 0, "no": 0, "unsure": 0})[ans] += 1
    print(f"{n} frames")
    for p, d in sorted(c.items()):
        tot = sum(d.values())
        print(f"  {p:10s} " + "  ".join(f"{k}={v} ({100 * v / tot:.1f}%)" for k, v in d.items()))
    return c


def export(val_every: int = 20, unsure: int = 1, labels: str = "labels.jsonl", sfx: str = "",
           mask_unseen: int = 0) -> Tuple[str, str]:
    """Chat-format JSONL with the zero-shot test's system prompt and questions; the answer is the JSON object.
    Validation = every val_every-th episode (by seed). Image paths are relative to DATA.
    unsure=0: the ablation without the unsure class — every unsure label goes back to the simulator's truth
    (train-nounsure.jsonl / val-nounsure.jsonl), everything else identical.
    labels=labels-sm.jsonl (swm.vlm_relabel train): the state model's answers; frames not settled are left out and the
    undetermined answers go into the record's "loss_mask" (not trained on). sfx is appended to the file names.
    mask_unseen=1: questions about what the cameras do not show (unseen(), the rule that made the old "unsure") join
    the loss mask too — a perceptual "undetermined", separate from the state model's physical boundary bands."""
    from .vlm_perception import CAMS, SYSTEM, prompt, questions
    user = prompt(PRO, PLAIN)
    qs = questions(PRO)
    sfx = ("" if unsure else "-nounsure") + sfx
    tr, va = os.path.join(DATA, f"train{sfx}.jsonl"), os.path.join(DATA, f"val{sfx}.jsonl")
    nt = nv = ns = 0
    with open(tr, "w") as ft, open(va, "w") as fv:
        for l in open(os.path.join(DATA, labels)):
            r = json.loads(l)
            if r.get("settled") is False:
                ns += 1
                continue
            ans = {f"Q{int(i) + 1}": v for i, v in sorted(r["answers"].items(), key=lambda kv: int(kv[0]))}
            if not unsure:
                O = {tuple(a) for a in r["oracle"]}
                ans = {k: (("yes" if qs[int(k[1:]) - 1][1] in O else "no") if v == "unsure" else v)
                       for k, v in ans.items()}
            rec = {"messages": [{"role": "system", "content": SYSTEM},
                                {"role": "user", "content": "<image><image>" + user},
                                {"role": "assistant", "content": json.dumps(ans)}],
                   "images": [os.path.join("frames", r["images"][c]) for c in CAMS],
                   "meta": {k: r[k] for k in ("seed", "layout", "k", "aug")}}
            mask = set(r.get("loss_mask") or ())
            if mask_unseen:
                mask |= {i for i, (_, a) in enumerate(qs) if unseen(a, r["vis"])}
            if mask:
                rec["loss_mask"] = [f"Q{int(i) + 1}" for i in sorted(mask)]
            if (r["seed"] - SEED0) % val_every == 0:
                fv.write(json.dumps(rec) + "\n"); nv += 1
            else:
                ft.write(json.dumps(rec) + "\n"); nt += 1
    print(f"train {nt}, val {nv}, not settled (left out) {ns} → {tr}, {va}")
    return tr, va


if __name__ == "__main__":  # pragma: no cover
    cmd = sys.argv[1]
    kw = {}
    for a in sys.argv[2:]:
        k, v = a.split("=", 1)
        kw[k] = int(v) if v.lstrip("-").isdigit() else v
    {"collect": collect, "render": render, "stats": stats, "export": export, "label_stats": label_stats}[cmd](**kw)
