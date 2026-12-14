"""LIBERO-PRO on the LIBERO-goal scene (docs/libero-pro-plan.md): the official perturbed tasks, run by S2.

Data: the LIBERO-PRO BDDL and init files (HuggingFace zhouxueyang/LIBERO-Pro), by default under
~/src/libero-pro-data/{bddl_files,init_files}/libero_goal_{task,swap}/ (override with SWM_LIBERO_PRO_DATA).

Protocol kept from LIBERO / LIBERO-PRO: each task's BDDL builds the scene, episode i starts from the i-th official
initial state, and success is LIBERO's own checker on that BDDL (env._check_success). What is NOT yet the
leaderboard protocol (stage 1, an upper bound; plan §3): the goal is translated from the BDDL goal instead of the
instruction, the skills read simulator poses, and S2 reads simulator predicates. The max-steps limit (300 control
steps for LIBERO-goal) is recorded, not enforced: the scripted skills are slow (see `within_limit`).

  python -m swm.libero_pro run kind=task prior=generic n=10
"""
from __future__ import annotations

import io
import json
import os
import pickle
import re
import sys
import time
import zipfile
from typing import Dict, List, Optional, Tuple

import numpy as np

DATA = os.environ.get("SWM_LIBERO_PRO_DATA", os.path.expanduser("~/src/libero-pro-data"))
KINDS = ("task", "swap")
MAX_STEPS = 300                         # LIBERO-PRO / openvla-oft TASK_MAX_STEPS for libero_goal_*
WAIT_STEPS = 10                         # openvla-oft's num_steps_wait: no-op steps at the start, outside MAX_STEPS
SKILLS = os.environ.get("SWM_LIBERO_SKILLS", "fast")     # skill timing profile (LiberoWorld.PROFILE)
# where S2's goal comes from: "language" = swm.instruct.ground(the instruction) (the leaderboard rule); "bddl" = the
# BDDL goal (the checker itself; what every run before 2026-12-04 evening used — same goals, 30/30 match)
GOAL_FROM = os.environ.get("SWM_GOAL_FROM", "language")
# what S2 observes: "oracle" = the simulator's predicates (every run before 2026-12-05); "seg" = stage-2 perception
# (rendered RGB-D + SAM3 masks + inertia, DESIGN §10.11; needs swm.sam3_server running on the PPU); "vlm" (state model
# only) = the VLM line's swm.vlm_loop.VlmObserver answering in the state model's vocabulary (user's decision
# 2026-12-07: B5 with only the observation replaced). The simulator's to_symbolic() still runs beside it: logged per
# step for attribution, and its "at rest" times the waits and the stop rule compares poses with it (as in B5)
OBSERVE = os.environ.get("SWM_OBSERVE", "oracle")
if OBSERVE not in ("oracle", "seg", "vlm"):
    raise ValueError(f"SWM_OBSERVE={OBSERVE!r}")
# S2's vocabulary: 0 = the old one (every run before 2026-12-06); 1 = the state model's registry (swm/state_model.py,
# docs/state-model-item10.md): the oracle is to_symbolic() (three-valued, with margins), the goal compile_goal(goal)
# (LIBERO's strict boundaries, regions, centred), the prior domain and statics() in the matching vocabulary
STATE_MODEL = os.environ.get("SWM_STATE_MODEL", "0") == "1"
RENDER = (OBSERVE == "seg" or (OBSERVE == "vlm" and os.environ.get("SWM_VLM_FAKE") != "gt")   # cameras needed
          or os.environ.get("SWM_SKILL_GEOM") == "seg")
# 1 (with the state model): stop when the same goal-achieving action twice left the item at rest in the same place
# (within STOP_TOL) and every open goal atom undecided: a third outcome, "undecided at the boundary", instead of
# spending the step budget (user's decision 2026-12-06; conditions agreed with the state-model line)
STOP_UNDECIDED = STATE_MODEL and os.environ.get("SWM_STOP_UNDECIDED", "0") == "1"
STOP_TOL = 0.01
# 1 (with the state model): the unified no-progress rule (user's decision 2026-12-07, state-model design §6): the same
# action run again leaving everything it and the goal involve where it was, the goal not observed reached -> stop;
# "boundary_undecided" if no goal atom is observed false (one undecided), else "skill_stuck". Supersedes STOP_UNDECIDED
# (kept for B5's reproducibility)
STOP_NO_PROGRESS = STATE_MODEL and os.environ.get("SWM_STOP_NO_PROGRESS", "0") == "1"
for _k in ("SWM_STATE_MODEL", "SWM_LIBERO_MARGIN", "SWM_LIBERO_GRASP", "SWM_LIBERO_CLEAR", "SWM_LIBERO_ASSIST",
           "SWM_LIBERO_HOLD", "SWM_STOP_UNDECIDED", "SWM_STOP_NO_PROGRESS"):        # a malformed value must not silently mean 0 (a zsh launch once glued four
    if os.environ.get(_k, "0") not in ("0", "1"):      # switches into one, 2026-12-06)
        raise ValueError(f"{_k}={os.environ[_k]!r}: expected 0 or 1")
SM_PREDS = ("in_hand", "on", "in", "open", "closed", "closed_strict", "device_on", "device_off", "device_off_strict",
            "at", "centered", "in_sweep")

# LIBERO object / region names → ours (swm/libero_scene.py); renamed instances go through canonical() first
from .libero_scene import canonical  # noqa: E402
NAME = {"akita_black_bowl_1": "bowl", "plate_1": "plate", "cream_cheese_1": "cheese", "wine_bottle_1": "wine",
        "wooden_cabinet_1_top_region": "top_drawer", "wooden_cabinet_1_middle_region": "middle_drawer",
        "wooden_cabinet_1_bottom_region": "bottom_drawer", "wooden_cabinet_1_top_side": "cabinet_top",
        "flat_stove_1_cook_region": "stove", "flat_stove_1": "stove", "wine_rack_1_top_region": "rack",
        "main_table_stove_front_region": "stove_front"}
DRAWER_NAMES = ("top_drawer", "middle_drawer", "bottom_drawer")


# ------------------------------------------------------------------------------ data

class _NumpyOnly(pickle.Unpickler):
    """The init files are numpy arrays pickled inside a torch-style zip; load them without torch and refuse any
    other global (the files come from the internet)."""
    OK = {("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
          ("numpy", "ndarray"), ("numpy", "dtype"), ("_codecs", "encode")}

    def find_class(self, module, name):
        if (module, name) not in self.OK:
            raise pickle.UnpicklingError(f"refused global {module}.{name}")
        return super().find_class(module, name)


def load_init(path: str):
    data = open(path, "rb").read()
    if data[:2] == b"PK":
        z = zipfile.ZipFile(io.BytesIO(data))
        data = z.read(next(n for n in z.namelist() if n.endswith("data.pkl")))
    return _NumpyOnly(io.BytesIO(data)).load()


def parse_goal(bddl_text: str) -> List[Tuple[str, ...]]:
    """BDDL goal → goal literals in our vocabulary (On X bowl is our in(X, bowl); Turnoff is ¬device_on)."""
    body = re.search(r"\(:goal(.*)\)\s*\)\s*$", bddl_text, re.S).group(1)
    out = []
    for pred, args in re.findall(r"\((On|In|Open|Close|Turnon|Turnoff)\s+([^()]*)\)", body, re.I):
        a = [NAME[canonical(x)] for x in args.split()]
        p = pred.lower()
        if p == "on":
            out.append(("in", a[0], "bowl") if a[1] == "bowl" else ("on", a[0], a[1]))
        elif p == "in":
            out.append(("in", a[0], a[1]))
        elif p == "open":
            out.append(("open", a[0]))
        elif p == "close":
            out.append(("closed", a[0]))
        elif p == "turnon":
            out.append(("device_on", a[0]))
        else:
            out.append(("not", "device_on", a[0]))
    return out


def tasks(kind: str) -> List[dict]:
    """kind: a LIBERO-PRO goal suite (task / swap / object / lan, under SWM_LIBERO_PRO_DATA), a full suite name
    (e.g. spatial_swap / 10_task), or "orig", LIBERO's own libero_goal (BDDL and init files from libero)."""
    suite = f"libero_goal_{kind}"
    if kind not in ("task", "swap", "object", "lan") and os.path.isdir(os.path.join(DATA, "bddl_files", f"libero_{kind}")):
        suite = f"libero_{kind}"
    bdir = os.path.join(DATA, "bddl_files", suite)
    idir = os.path.join(DATA, "init_files", suite)
    if kind == "orig":
        from libero.libero import get_libero_path
        bdir = os.path.join(get_libero_path("bddl_files"), "libero_goal")
        idir = os.path.join(get_libero_path("init_states"), "libero_goal")
    out = []
    for f in sorted(os.listdir(bdir)):
        if not f.endswith(".bddl"):
            continue
        name = f[:-5]
        text = open(os.path.join(bdir, f)).read()
        lang = re.search(r"\(:language\s+([^)]*)\)", text).group(1).strip()
        from .instruct import ground
        gold = parse_goal(text)
        out.append({"kind": kind, "name": name, "language": lang, "goal_bddl": gold,
                    "goal": ground(lang) if GOAL_FROM == "language" else gold,
                    "bddl": os.path.join(bdir, f),
                    "init": os.path.join(idir, name + ".pruned_init")})
    return out


# ------------------------------------------------------------------------------ episode

def _drawers_explicit(world):
    """world.observe() with the drawers judged by explicit thresholds, as in libero_eval.Episode.oracle: LIBERO's
    own `close` needs q > 0 strictly, so a drawer at rest (q = 0.000) would be neither open nor closed."""
    from .state import SymbolicState
    s = world.observe()
    R = {a for a in s.relations if a[0] not in ("open", "closed")}
    for d in DRAWER_NAMES:
        R.add(("open", d) if world.drawer_q(d) < -0.03 else ("closed", d))
    return SymbolicState(frozenset(R))


def _sm_observe(world, goal, objects):
    """The simulator's state through the state model's registry: atoms judged T go to relations, U to unknown (the
    filter and the optimistic re-planning handle those), plus the static facts."""
    from . import state_model as sm
    from .state import SymbolicState
    if getattr(world, "_sm_sim", None) is not world.env.sim:        # reset() rebuilds the simulator
        world._sm_scene, world._sm_sim = sm.Scene.from_env(world.env), world.env.sim
    scene = world._sm_scene
    P = sm.extract(scene)
    atoms = list(sm.vocabulary(scene))
    atoms += [("closed_strict", d) for d in sm.DRAWERS if d in scene.jq]
    if "knob" in scene.jq:
        atoms.append(("device_off_strict", "stove"))
    atoms += [("at", x, r) for x in scene.items for r in sm.REGIONS if r in scene.site]
    atoms += [("centered", x, c) for x in scene.items for c in ("plate", "bowl") if c != x]
    atoms += [tuple(g) for g in goal]
    keep = [a for a in dict.fromkeys(atoms) if a[0] in SM_PREDS and all(t in objects for t in a[1:])]
    s = sm.to_symbolic(P, scene, keep)
    world._sm_settled = sm.settled(P, scene)
    world._sm_P = P
    out = SymbolicState(frozenset(s.relations | set(world.static_facts)), s.unknown)
    world._sm_last = ((world.steps, float(world.env.sim.data.time)), out, keep)
    return out


def _sm_observe_cached(world, goal, objects):
    """_sm_observe, or its last result if the simulator has not stepped since: extract() runs mj_forward, which
    rewrites the solver's warm start, so an extra call changes the next steps' contacts (the VLM path's plumbing test,
    SWM_VLM_FAKE=gt, diverged from the oracle run in 1 of 20 episodes before this)."""
    last = getattr(world, "_sm_last", None)
    if last is not None and last[0] == (world.steps, float(world.env.sim.data.time)):
        return last[1]
    return _sm_observe(world, goal, objects)


def _vlm_observer(world, objects, goal):
    """The VLM line's observer (swm.vlm_loop.VlmObserver(world, objects); called with the world, returns a
    SymbolicState in the state model's vocabulary). SWM_VLM_FAKE=gt: the simulator's to_symbolic() instead, to check
    that the plumbing changes nothing (the run must equal SWM_OBSERVE=oracle step for step)."""
    if os.environ.get("SWM_VLM_FAKE") == "gt":
        return lambda w, atoms=None: _sm_observe_cached(w, goal, objects)
    if os.environ.get("SWM_VLM_URLS"):               # several vLLM servers: the workers spread over them
        urls = os.environ["SWM_VLM_URLS"].split(",")
        os.environ["SWM_VLM_URL"] = urls[os.getpid() % len(urls)]
    from .vlm_loop import VlmObserver
    return VlmObserver(world, objects)


def _vlm_observe(world, vlm, goal, objects):
    """S2's observation from the VLM: its state-model atoms (true / undecided; a VLM "unsure" is undecided) plus the
    static facts. The simulator's to_symbolic() runs first (the stop rule's poses, as in B5) and both go to
    world._obs_pair for the log."""
    from .state import SymbolicState
    gt = _sm_observe_cached(world, goal, objects)

    def keep(atoms):
        return frozenset(a for a in atoms if a[0] in SM_PREDS and all(t in objects for t in a[1:]))
    o = vlm(world, atoms=sorted(keep(world._sm_last[2])))
    rel = keep(o.relations)
    unk = keep(o.unknown) - rel
    world._obs_pair = {"obs": {"T": sorted(map(list, rel)), "U": sorted(map(list, unk))},
                       "gt": {"T": sorted(map(list, keep(gt.relations))), "U": sorted(map(list, keep(gt.unknown)))}}
    return SymbolicState(frozenset(rel | set(world.static_facts)), unk)


def _boundary_stop(world, post, goal, key, tries):
    """The stop rule "undecided at the boundary" (agreed with the state-model line, 2026-12-06): after an action, once
    things are at rest, stop when (1) every goal atom is observed true or undecided, at least one undecided, none
    false; (2) the scene is settled; (3) no item of an undecided goal atom is anomalous; (4) this very action (name
    and arguments) has now been run twice with (1)-(3) holding after both, other actions in between allowed; (5) the
    two outcomes are alike: items within 1 cm and 5 degrees, drawers within 1 mm, the knob within 0.02 rad. Only
    observed values count (goal atoms are never filled from predictions). Returns the record, or None."""
    from . import state_model as sm
    P, scene = getattr(world, "_sm_P", None), getattr(world, "_sm_scene", None)
    goal = [tuple(g) for g in goal]
    undecided = [g for g in goal if g in post.unknown]
    false = [g for g in goal if not post.holds(g) and g not in post.unknown]
    if P is None or not undecided or false or not getattr(world, "_sm_settled", False):
        tries.pop(key, None)
        return None
    items = sorted({t for g in undecided for t in g[1:] if t in P.items})
    joints = sorted({t for g in undecided for t in g[1:] if t in P.joints} |
                    ({"knob"} if any(g[0].startswith("device") for g in undecided) and "knob" in P.joints else set()))
    if any(P.items[x].anomaly for x in items):
        tries.pop(key, None)
        return None
    now = {"items": {x: (np.array(P.items[x].pos, dtype=float), np.array(P.items[x].R, dtype=float)) for x in items},
           "joints": {j: float(P.joints[j]) for j in joints}}
    prev, tries[key] = tries.get(key), now
    if prev is None or set(prev["items"]) != set(items) or set(prev["joints"]) != set(joints):
        return None
    dpos = {x: float(np.linalg.norm(now["items"][x][0] - prev["items"][x][0])) for x in items}
    drot = {x: float(np.degrees(sm.rot_angle(now["items"][x][1], prev["items"][x][1]))) for x in items}
    djnt = {j: abs(now["joints"][j] - prev["joints"][j]) for j in joints}
    if (any(v > STOP_TOL for v in dpos.values()) or any(v > 5.0 for v in drot.values())
            or any(v > (0.02 if j == "knob" else 0.001) for j, v in djnt.items())):
        return None
    ev = sm.evaluate(P, scene, undecided)
    return {"action": [key[0], list(key[1])], "atoms": [[list(g), ev[g][1], ev[g][2]] for g in undecided],
            "dpos": dpos, "drot_deg": drot, "djoint": djnt}


def _no_progress_stop(world, post, goal, key, args, tries):
    """The unified no-progress rule (state-model design §6, 93d0a7a): stop when (1) this very action (name and
    arguments) has been run again, other actions in between allowed; (2) both times things were at rest afterwards
    and no involved item anomalous; (3) the two observations are alike for the items in the action's arguments and in
    the goal atoms (1 cm, 5 degrees), drawers 1 mm, the knob 0.02 rad; (4) the goal is not observed reached. Only the
    last two runs of an action are compared. Returns (outcome, record) or None."""
    from . import state_model as sm
    P, scene = getattr(world, "_sm_P", None), getattr(world, "_sm_scene", None)
    goal = [tuple(g) for g in goal]
    if P is None:
        return None
    names = set(args[1:]) | {t for g in goal for t in g[1:]}
    items = sorted(t for t in names if t in P.items)
    joints = sorted({t for t in names if t in P.joints} |
                    ({"knob"} if ("knob" in names or any(g[0].startswith("device") for g in goal)) and "knob" in P.joints
                     else set()))
    ok_now = getattr(world, "_sm_settled", False) and not any(P.items[x].anomaly for x in items)
    now = None if not ok_now else {
        "items": {x: (np.array(P.items[x].pos, dtype=float), np.array(P.items[x].R, dtype=float)) for x in items},
        "joints": {j: float(P.joints[j]) for j in joints}}
    prev, tries[key] = tries.get(key), now
    if now is None or prev is None or set(prev["items"]) != set(items) or set(prev["joints"]) != set(joints):
        return None
    if all(post.holds(g) for g in goal):
        return None
    dpos = {x: float(np.linalg.norm(now["items"][x][0] - prev["items"][x][0])) for x in items}
    drot = {x: float(np.degrees(sm.rot_angle(now["items"][x][1], prev["items"][x][1]))) for x in items}
    djnt = {j: abs(now["joints"][j] - prev["joints"][j]) for j in joints}
    if (any(v > STOP_TOL for v in dpos.values()) or any(v > 5.0 for v in drot.values())
            or any(v > (0.02 if j == "knob" else 0.001) for j, v in djnt.items())):
        return None
    false = [g for g in goal if not post.holds(g) and g not in post.unknown]
    undecided = [g for g in goal if g in post.unknown]
    rec = {"action": [key[0], list(key[1])], "dpos": dpos, "drot_deg": drot, "djoint": djnt}
    if false or not undecided:
        rec["false_goal_atoms"] = [list(g) for g in false]
        return "skill_stuck", rec
    ev = sm.evaluate(P, scene, undecided)
    rec["atoms"] = [[list(g), ev[g][1], ev[g][2]] for g in undecided]
    return "boundary_undecided", rec


def _symbolic_stop(post, goal, key, tries, rule: str):
    """The stop rules when S2 observes through the VLM (调度 2026-12-07): no simulator poses; "the outcome did not
    change" is read from the observed atoms (true and undecided, state-model vocabulary) after this very action's two
    latest runs (other actions in between allowed). rule "undecided" (B5's SWM_STOP_UNDECIDED, its observable
    conditions (1) and (4)): every goal atom observed true or undecided, at least one undecided, none false, both
    times -> "boundary_undecided". rule "no_progress" (SWM_STOP_NO_PROGRESS): the goal not observed reached ->
    "skill_stuck" if a goal atom is observed false, else "boundary_undecided". Returns (outcome, record) or None."""
    goal = [tuple(g) for g in goal]
    seen = (frozenset(a for a in post.relations if a[0] in SM_PREDS), frozenset(a for a in post.unknown if a[0] in SM_PREDS))
    undecided = [g for g in goal if g in post.unknown]
    false = [g for g in goal if not post.holds(g) and g not in post.unknown]
    if rule == "undecided" and (not undecided or false):
        tries.pop(key, None)
        return None
    prev, tries[key] = tries.get(key), seen
    if prev is None or prev != seen or all(post.holds(g) for g in goal):
        return None
    rec = {"action": [key[0], list(key[1])], "symbolic": True, "undecided": [list(g) for g in undecided]}
    if rule == "no_progress" and (false or not undecided):
        rec["false_goal_atoms"] = [list(g) for g in false]
        return "skill_stuck", rec
    return "boundary_undecided", rec


def run_from_state(task: dict, flat_state, world=None, budget: int = 12, prior: str = "generic") -> dict:
    """S2 and the skills taking over a scene in the given flattened MuJoCo state (B2 hybrid execution: π0.5 hands over
    where it failed). The world is reset to the task's official init 0 first, for the skills' upright hand orientation
    (R0), then set to `flat_state` without the 10 settling steps (their open-gripper command would drop what the hand
    holds); control steps count from the handover. The row is run_episode's plus "handoff" (what the scene was like)
    and "final_state"."""
    return run_episode(task, 0, prior, budget, world=world, start_state=flat_state)


def _handoff(world, grip_closed: bool) -> dict:
    """What the scene handed over is like, by the state model's reading of the simulator."""
    P = getattr(world, "_sm_P", None)
    out = {"gripper_closed": grip_closed, "in_hand": [], "anomaly": [], "drawers": {}}
    if P is not None:
        out["anomaly"] = sorted(x for x, it in P.items.items() if it.anomaly)
        out["drawers"] = {d: round(float(q), 4) for d, q in P.joints.items() if d != "knob"}
    out["in_hand"] = sorted(x for x in world.movable if world.holding(x))
    return out


def run_episode(task: dict, i: int, prior: str = "generic", budget: int = 12, inits=None, world=None,
                start_state=None) -> dict:
    """S2 closed loop (plan, act, re-plan when the outcome differs from the prediction) on the i-th official
    initial state; success by LIBERO's checker. `prior`: which static facts the KB starts from. start_state: a
    flattened MuJoCo state to start from instead (run_from_state)."""
    from .libero_scene import PRO_OBJECTS, statics
    from .libero_world import LiberoWorld
    from .longhorizon import Planner
    from .prior_domain import PriorDomain
    from .repair import satisfied
    inits = load_init(task["init"]) if inits is None else inits
    t0 = time.time()
    if world is None:
        LiberoWorld.PROFILE = SKILLS
        world = LiberoWorld(bddl_path=task["bddl"], pro=True, init=inits[i], render=RENDER)
    else:
        world.reset(0, init=inits[i])
        world.__dict__.pop("_seg_map", None)        # stage-2 perception's fixture memory is per episode
    start_grip = -1.0
    if start_state is not None:                     # handover: R0 stays the official start's upright orientation
        world.obs = world.wrapper.set_init_state(np.asarray(start_state, dtype=np.float64))
        for r in world.env.robots:                  # the controller's goal from the new pose
            r.controller.update(force=True)
            r.controller.reset_goal()
        world.steps = 0
        world.__dict__.pop("_sm_last", None)        # nothing seen before the handover stands
        held = [x for x in world.movable if world.holding(x)]
        world._pc_cache, world._mem_fix, world._mem_items, world._grasp_off = None, None, {}, None
        world._carrying = held[0] if held else None
        start_grip = 1.0 if held or world.finger_gap() < 0.06 else -1.0   # keep a closed hand closed while waiting
    world.static_facts = statics(pro=True, prior=prior, sm=STATE_MODEL)
    kb = PriorDomain(state_model=STATE_MODEL)
    goal = task["goal"]
    objects = PRO_OBJECTS
    if STATE_MODEL:
        from .libero_scene import SM_OBJECTS
        from .state_model import compile_goal
        goal, objects = [tuple(g) for g in compile_goal(task["goal"])], SM_OBJECTS
    plan_fn = Planner(kb, objects)
    seen = None
    if STATE_MODEL and OBSERVE == "seg":
        raise NotImplementedError("SWM_STATE_MODEL=1 with camera perception: the perceiver still speaks the old "
                                  "vocabulary (at, centred and the strict atoms would never be seen)")
    if OBSERVE == "vlm" and not STATE_MODEL:
        raise NotImplementedError("SWM_OBSERVE=vlm answers in the state model's vocabulary: needs SWM_STATE_MODEL=1")
    vlm = None
    if STATE_MODEL and OBSERVE == "vlm":
        vlm = _vlm_observer(world, objects, goal)
        observe = lambda: kb.derive(_vlm_observe(world, vlm, goal, objects), objects)
    elif STATE_MODEL:
        observe = lambda: kb.derive(_sm_observe(world, goal, objects), objects)
    elif OBSERVE == "seg":
        from .libero_perception import PerceivedObserver
        from .libero_seg import SEG_TH, SegPerceiver
        seen = PerceivedObserver(world, SEG_TH, cls=SegPerceiver, pro=True)
        observe = lambda: kb.derive(seen.observe(world.static_facts), PRO_OBJECTS)
    else:
        observe = lambda: kb.derive(_drawers_explicit(world), PRO_OBJECTS)
    from .state import SymbolicState

    def try_plan(state):
        """(plan or None, goal atoms cut). State model: a goal atom out of reach even with deletes ignored proves there
        is no plan, say so at once instead of letting the in-process A* (no Fast Downward on the PPU) exhaust its
        60000 states (~1 min each); and plan on the closed-world state, as Fast Downward does (A* checks
        preconditions three-valued: a knob at q = 0, device_off_strict undecided, could not be turned off until it had
        been turned on; B2 'turn off the stove' 50/50 but 0/50 within 300 steps)."""
        cut = [g for g in goal if STATE_MODEL and not kb.relaxed_achievable(g, state, objects)]
        if cut:
            return None, cut
        return plan_fn(SymbolicState(state.relations) if STATE_MODEL else state, goal), []

    def plan_from(s):
        """A plan from s; with perception (and with the state model's three-valued oracle), when there is none and
        something is unknown, plan as if the unknown atoms held (optimism) and continue from that assumed state: its
        prediction is what the next observation is checked against. Returns (plan, the state planned from)."""
        t0 = time.time()
        p, cut = try_plan(s)
        hope = s.unknown - {tuple(g) for g in goal}      # never assume the goal itself
        rescued = False
        if p is None and (seen is not None or STATE_MODEL) and hope:
            s2 = kb.derive(SymbolicState(frozenset(s.relations | hope)), objects)
            p2, _ = try_plan(s2)
            if p2 is not None:
                p, s, rescued = p2, s2, True
        if p is None or rescued:                     # what S2 saw when it found no plan (state model diagnostics)
            stuck.append({"step": steps, "seconds": round(time.time() - t0, 1), "relaxed_unreachable": cut,
                          "optimism_found_plan": rescued,
                          "true": sorted(a for a in (s.relations if not rescued else s.relations - hope)
                                         if a[0] in SM_PREDS),
                          "unknown": sorted(hope if rescued else s.unknown)})
        return p, s

    stuck: list = []
    steps = 0
    # VLM: the waits for things to come to rest look at the simulator only (one VLM call per observation, after them)
    peek = (lambda: _sm_observe(world, goal, objects)) if vlm is not None else observe
    vlm_cls = type(vlm) if vlm is not None and hasattr(type(vlm), "calls") else None
    vlm0 = {k: getattr(vlm_cls, k, 0) for k in ("calls", "failed", "seconds")} if vlm_cls else None
    s = peek()
    for _ in range(6 if STATE_MODEL else 0):         # state model: judge the start once things have settled (PRO's
        if getattr(world, "_sm_settled", True):      # 1.5x bowl overlaps its neighbours in the official initial
            break                                    # states and is still moving at the start, every location undecided)
        world.settle(5, start_grip)
        s = peek()
    handoff = _handoff(world, start_grip > 0) if start_state is not None else None
    if vlm is not None:
        s = observe()
        start_obs = world._obs_pair
    plan, s = plan_from(s)
    first_plan = [(a, list(args)) for a, args in plan] if plan is not None else None
    steps = replans = 0
    control_at_success = None
    actions_at_success = None                   # how many actions S2 had run when LIBERO first judged success
    log = []
    tries: dict = {}                            # stop rule: (action, args) -> what its last try left behind
    outcome, boundary = None, None              # S2's own verdict when it stops early: "boundary_undecided"
    while plan is not None and steps < budget:
        if satisfied(s, goal):
            break
        if not plan:
            plan, s = plan_from(s)
            replans += 1
            continue
        a, args = plan.pop(0)
        # the state model's oracle leaves boundary atoms undecided; the planner (closed world) read them as false, so
        # predict the same way, or an action planned on such an atom (turning off a knob at q = 0) has no prediction
        pred = kb.step(SymbolicState(s.relations) if STATE_MODEL else s, a, args, objects)
        try:
            world.execute(a, args)
            err = None
        except NotImplementedError as e:
            err = f"no skill: {e}"
        steps += 1
        if seen is not None:
            seen.note_action(args, pred)            # the model's prediction fills what perception cannot see
        post = peek()
        for _ in range(6 if STATE_MODEL else 0):    # judge settled states: an item still moving is undecided
            if getattr(world, "_sm_settled", True):
                break
            # LIBERO's protocol stops at the first success: count it before waiting (a cheese box sliding on the
            # rack's bars was on it right after the place and off it 15 steps later, 2026-12-06)
            if control_at_success is None and world.wrapper.check_success():
                control_at_success, actions_at_success = world.steps, steps
            world.settle(5, 1.0 if a.startswith("pick") else -1.0)
            post = peek()
        if vlm is not None:
            post = observe()
        # the filter (state model, item-10 §3): an undecided atom the action model predicts true is taken as true; one
        # predicted false stays undecided (after a failed pick the item's place must not be ruled out: optimism may
        # still use it); never a goal atom: "done" must be seen (B3 stopped on a predicted in(wine, bowl), LIBERO: no)
        if STATE_MODEL and pred is not None:
            fill = (post.unknown & pred.relations) - {tuple(g) for g in goal}
            if fill:
                post = kb.derive(SymbolicState(frozenset(post.relations | fill), post.unknown - fill), objects)
        ok = pred is not None and post.relations == pred.relations
        entry = {"a": a, "args": list(args), "ok": ok, "err": err, "control": world.steps}
        if vlm is not None:                          # what the VLM saw and what was so (state model's oracle)
            entry["obs"] = world._obs_pair
        if STATE_MODEL and getattr(world, "_sm_P", None) is not None:   # support of the goal's items (straddling:
            from . import state_model as sm_                               # why_u "tie" or a second support >= 0.25)
            sup = {}
            for x in sorted({t for g in goal for t in g[1:] if t in world._sm_P.items}):
                r = sm_.support(world._sm_P, world._sm_scene, x)
                sup[x] = {"ranked": [[str(k), round(float(v), 3)] for k, v in list(r.get("ranked") or [])[:2]],
                          "why_u": r.get("why_u")}
            entry["support"] = sup
        if not ok and pred is not None:              # what the model got wrong (a few atoms each way)
            entry["missing"] = sorted(map(list, pred.relations - post.relations))[:8]
            entry["unexpected"] = sorted(map(list, post.relations - pred.relations))[:8]
        log.append(entry)
        if world.wrapper.check_success() and control_at_success is None:
            control_at_success, actions_at_success = world.steps, steps
        if err:
            break
        s = post
        if vlm is not None and (STOP_NO_PROGRESS or (STOP_UNDECIDED and pred is not None)):
            hit = _symbolic_stop(post, goal, (a, tuple(args)), tries, "no_progress" if STOP_NO_PROGRESS else "undecided")
            if hit is not None:
                outcome, boundary = hit
                break
        elif STOP_NO_PROGRESS:
            hit = _no_progress_stop(world, post, goal, (a, tuple(args)), args, tries)
            if hit is not None:
                outcome, boundary = hit
                break
        elif STOP_UNDECIDED and pred is not None:
            hit = _boundary_stop(world, post, goal, (a, tuple(args)), tries)
            if hit is not None:
                outcome, boundary = "boundary_undecided", hit
                break
        if not ok:
            plan, s = plan_from(post)
            replans += 1
    success_final = bool(world.wrapper.check_success())
    # LIBERO's evaluation stops at the first success; the old flow judged the final state (identical there, since S2
    # stopped as soon as it saw its goal), the state model's flow waits for things to settle, so count the first
    success = success_final or (STATE_MODEL and control_at_success is not None)
    if success and control_at_success is None:
        control_at_success, actions_at_success = world.steps, steps
    return {"kind": task["kind"], "task": task["name"], "language": task["language"],
            "goal": [list(g) for g in goal], "i": i, "prior": prior, "success": success,
            "no_plan": first_plan is None, "first_plan": first_plan, "steps": steps, "replans": replans,
            "observe": OBSERVE, "state_model": STATE_MODEL, "success_final": success_final, "no_plan_states": stuck,
            "boundary": boundary,
            "s2_outcome": outcome or ("goal_seen" if satisfied(s, goal) else
                                      "no_plan" if plan is None else "budget" if steps >= budget else "stopped"),
            "control_steps": world.steps, "within_limit": success and control_at_success <= MAX_STEPS + WAIT_STEPS,
            "control_at_success": control_at_success, "actions_at_success": actions_at_success,
            "seconds": round(time.time() - t0, 1), "log": log,
            **({"start_obs": start_obs} if vlm is not None else {}),
            **({"vlm": {k: round(getattr(vlm_cls, k, 0) - v, 3) for k, v in vlm0.items()}} if vlm0 else {}),
            **({"geom_log": world.geom_log} if world.SKILL_GEOM != "gt" else {}),
            **({"handoff": handoff, "final_state": world.env.sim.get_state().flatten().tolist()}
               if start_state is not None else {})}


def _job(args):
    task, idx, prior = args
    from .libero_world import LiberoWorld
    inits = load_init(task["init"])
    LiberoWorld.PROFILE = SKILLS
    world = LiberoWorld(bddl_path=task["bddl"], pro=True, init=inits[idx[0]], render=RENDER)
    out = []
    for i in idx:
        try:
            out.append(run_episode(task, i, prior, inits=inits, world=world if out else None))
        except Exception as e:                     # one broken episode must not lose the rest
            out.append({"kind": task["kind"], "task": task["name"], "i": i, "prior": prior, "success": False,
                        "error": repr(e)})
    return out


def experiment(kinds=KINDS, priors=("strict", "generic"), n: int = 10, procs: int = 8,
               out: str = "docs/libero/libero-pro-goal-v0.json", chunk: int = 0) -> dict:
    """chunk > 0: split each task's n episodes into jobs of `chunk` (better balance across processes; each job
    builds its own world). 0: one job per task and prior, as before."""
    from multiprocessing import get_context
    step = chunk or n
    jobs = [(t, list(range(a, min(a + step, n))), p) for k in kinds for t in tasks(k) for p in priors
            for a in range(0, n, step)]
    t0 = time.time()
    rows = []
    with get_context("spawn").Pool(procs) as pool:  # fork after MuJoCo/GL init is unsafe on Linux
        for r in pool.imap_unordered(_job, jobs):
            rows += r
            print(f"{len(rows)}/{sum(len(j[1]) for j in jobs)} episodes, {time.time() - t0:.0f}s", flush=True)
    summary = []
    for k in kinds:
        for p in priors:
            rs = [r for r in rows if r["kind"] == k and r["prior"] == p]
            summary.append({"kind": k, "prior": p, "n": len(rs),
                            "success": sum(r["success"] for r in rs) / max(len(rs), 1),
                            "within_limit": sum(bool(r.get("within_limit")) for r in rs) / max(len(rs), 1),
                            "no_plan": sum(bool(r.get("no_plan")) for r in rs) / max(len(rs), 1),
                            "per_task": {t["name"]: sum(r["success"] for r in rs if r["task"] == t["name"])
                                         for t in tasks(k)}})
    res = {"config": {"kinds": list(kinds), "priors": list(priors), "n": n, "data": DATA, "max_steps": MAX_STEPS,
                      "fast": int(os.environ.get("SWM_LIBERO_FAST", "1")), "skills": SKILLS, "goal_from": GOAL_FROM,
                      "observe": OBSERVE, "state_model": STATE_MODEL,
                      "switches": {k: v for k, v in sorted(os.environ.items()) if k.startswith("SWM_")},
                      "protocol": ("S2 observes through stage-2 perception (SAM3); skills still read simulator poses"
                                   if OBSERVE == "seg" else
                                   "S2 observes through the VLM (swm.vlm_loop); skills, waits for rest and the stop "
                                   "rule's pose comparison read the simulator" if OBSERVE == "vlm" else
                                   "upper bound: simulator poses and predicates")},
           "summary": summary, "rows": rows, "seconds": round(time.time() - t0)}
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(res, open(out, "w"), indent=1)
    for s in summary:
        print(s["kind"], s["prior"], f"n={s['n']} success={s['success']:.2f} within300={s['within_limit']:.2f} "
              f"no_plan={s['no_plan']:.2f}", s["per_task"])
    return res


if __name__ == "__main__":
    kw = dict(a.split("=", 1) for a in sys.argv[2:])
    if sys.argv[1] == "tasks":
        for k in KINDS:
            for t in tasks(k):
                print(k, t["name"], "|", t["language"], "|", t["goal"])
    elif sys.argv[1] == "one":
        t = next(t for t in tasks(kw.get("kind", "task")) if t["name"] == kw["name"])
        r = run_episode(t, int(kw.get("i", 0)), kw.get("prior", "generic"))
        print(json.dumps({k: v for k, v in r.items()}, indent=1))
    elif sys.argv[1] == "run":
        experiment(kinds=tuple(kw.get("kind", ",".join(KINDS)).split(",")),
                   priors=tuple(kw.get("prior", "strict,generic").split(",")), n=int(kw.get("n", 10)),
                   procs=int(kw.get("procs", 8)), out=kw.get("out", "docs/libero/libero-pro-goal-v0.json"),
                   chunk=int(kw.get("chunk", 0)))
