"""Record curated LIBERO / LIBERO-Pro episodes into dual-camera MP4s, looping GIFs, posters and a symbolic manifest.

Runs on the 4090 rental (MuJoCo EGL); records live during execution (no fixture-pose replay drift) and captures
the three-valued predicate state + contract verdict at every skill boundary for the GitHub project replay viewer.

    PYTHONPATH=/path/to/LIBERO:/path/to/swm-libero MUJOCO_GL=egl \
      python -m swm.project_render outdir=docs/project/assets stride=4 fps=12
"""
from __future__ import annotations

import json
import os
import time
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np


def _configure_env() -> None:
    os.environ.setdefault("SWM_STATE_MODEL", "1")
    os.environ.setdefault("SWM_LIBERO_ASSIST", "0")
    os.environ.setdefault("SWM_SKILL_GEOM", "seg")
    os.environ.setdefault("SWM_GOAL_FROM", "language")
    os.environ.setdefault("SWM_LIBERO_PRO_DATA", "/path/to/libero-pro-data")
    os.environ.setdefault("SWM_LIBERO_SKILLS", "fast")
    os.environ.setdefault("SWM_LIBERO_MARGIN", "1")
    os.environ.setdefault("SWM_LIBERO_GRASP", "1")
    os.environ.setdefault("SWM_LIBERO_CLEAR", "1")
    os.environ.setdefault("SWM_LIBERO_HOLD", "1")
    os.environ.setdefault("SWM_LIBERO_PLACE_LOW", "1")
    os.environ.setdefault("SWM_LIBERO_KNOB_SEAT", "1")
    os.environ.setdefault("SWM_LIBERO_KNOB_OFF_SWEEP", "1.2")

TRACKED_ATOMS = ("in_hand", "on", "in", "at", "open", "closed_strict", "device_on", "device_off_strict",
                 "centered", "blocked_if_open", "in_sweep")


def compose_dual_frame(third: np.ndarray, wrist: np.ndarray, lines: List[str], size: int = 448) -> np.ndarray:
    """Side-by-side third-person + wrist view with a symbolic-status banner (PIL, ASCII-safe)."""
    from PIL import Image, ImageDraw
    h = size
    canvas = Image.new("RGB", (size * 2, h + 44), (18, 22, 28))
    canvas.paste(Image.fromarray(third[::-1]).resize((size, size)), (0, 44))
    canvas.paste(Image.fromarray(wrist[::-1]).resize((size, size)), (size, 44))
    draw = ImageDraw.Draw(canvas)
    draw.text((10, 5), lines[0][:118], fill=(235, 240, 248))
    if len(lines) > 1:
        draw.text((10, 23), lines[1][:118], fill=(120, 220, 170))
    return np.asarray(canvas)


def snapshot_atoms(obs, goal: List[tuple]) -> Dict[str, str]:
    out = {}
    for a in sorted(set(tuple(x) for x in goal) | {r for r in obs.relations if r[0] in TRACKED_ATOMS}):
        key = "(" + " ".join(a) + ")"
        out[key] = "T" if a in obs.relations else ("U" if a in obs.unknown else "F")
    return out


def _wrap_step_recorder(world, on_frame: Callable[[int], None], stride: int) -> None:
    orig = world.step

    def step(dpos=np.zeros(3), grip: float = -1.0, R_target=None):
        out = orig(dpos, grip, R_target)
        if world.steps % stride == 0:
            on_frame(world.steps)
        return out

    world.step = step


def _write_video_assets(outdir: str, name: str, frames: List[np.ndarray], fps: int) -> dict:
    import cv2
    from PIL import Image

    mp4_rel = f"{name}.mp4"
    vw = cv2.VideoWriter(os.path.join(outdir, mp4_rel), cv2.VideoWriter_fourcc(*"mp4v"),
                         float(fps), (frames[0].shape[1], frames[0].shape[0]))
    for fr in frames:
        vw.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
    vw.release()

    poster_rel = f"{name}_poster.jpg"
    Image.fromarray(frames[len(frames) // 2]).save(os.path.join(outdir, poster_rel), quality=90)

    gif_frames = [Image.fromarray(fr[::2, ::2]) for fr in frames[:: max(1, len(frames) // 80)]]
    gif_rel = f"{name}.gif"
    gif_frames[0].save(os.path.join(outdir, gif_rel), save_all=True, append_images=gif_frames[1:],
                       duration=int(1000 / max(4, fps // 2)), loop=0, optimize=True)
    return {"video": mp4_rel, "poster": poster_rel, "gif": gif_rel, "n_frames": len(frames)}


def record_episode(name: str, title: str, make_world: Callable, goal_atoms: List[tuple],
                   kb, objs: dict, outdir: str, stride: int = 4, fps: int = 12,
                   macro_arm: str = "macro_off") -> dict:
    from .hybrid_observer import HybridObserver
    from .libero_executor import LiberoRouterWorld
    from .libero_scene import SM_OBJECTS
    from .libero_macro_phy import induce_libero_macro
    from .longhorizon import Planner
    from .macros import expand, install_macro
    from .state import SymbolicState

    world = make_world()
    world.MAX_CONTROL_STEPS = 1500
    if macro_arm != "macro_off":
        m, _ = induce_libero_macro()
        install_macro(kb, m)
    else:
        m = None
    vlm = HybridObserver(world, SM_OBJECTS, cloud_src="sam3")
    obs_fn = lambda: kb.derive(__import__("swm.libero_pro", fromlist=["_vlm_observe"])._vlm_observe(
        world, vlm, goal_atoms, SM_OBJECTS), SM_OBJECTS)
    rw = LiberoRouterWorld(world, obs_fn, kb=kb, objects=SM_OBJECTS, goal=goal_atoms)
    state = {"skill": "observe", "ok": "-", "atoms": snapshot_atoms(obs_fn(), goal_atoms)}
    spans: List[dict] = []
    frames: List[np.ndarray] = []

    def grab(step_i: int) -> None:
        sim = world.env.sim
        third = sim.render(camera_name="agentview", width=448, height=448)
        wrist = sim.render(camera_name="robot0_eye_in_hand", width=448, height=448)
        t_atoms = sum(1 for v in state["atoms"].values() if v == "T")
        u_atoms = sum(1 for v in state["atoms"].values() if v == "U")
        l1 = f"{title} | step {step_i:04d} | skill: {state['skill']} | contract: {state['ok']}"
        l2 = f"atoms T/U: {t_atoms}/{u_atoms} | held: {[k.split()[1] for k,v in state['atoms'].items() if k.startswith('(in_hand') and v=='T']}"
        frames.append(compose_dual_frame(third, wrist, [l1, l2]))

    _wrap_step_recorder(world, grab, stride)
    grab(0)
    t0 = time.time()
    if macro_arm == "agent_gated":
        from . import gate_matrix as GM
        from .libero_repair import judge
        from .repair import fd_planner

        orig_exec = rw.execute
        trace = []

        def exec_logged(s, action, args):
            state["skill"] = f"{action}{list(args)}"
            s0 = world.steps
            nxt, ok = orig_exec(s, action, args)
            state["ok"] = "PASS" if ok else "FAIL"
            state["atoms"] = snapshot_atoms(nxt, goal_atoms)
            spans.append({"action": action, "args": list(args), "start_step": s0, "end_step": world.steps,
                          "ok": bool(ok)})
            trace.append((action, list(args)))
            return nxt, ok

        rw.execute = exec_logged
        agent = GM.AGENTS["gated"](kb, SM_OBJECTS, planner=fd_planner, context=True, exceptions=True,
                                   judge=judge, eps_bound=0.2, rm_confirm=2)
        res = agent.run_episode(rw, obs_fn(), goal_atoms, budget=40)
        plan = [(a, ar) for a, ar in trace]
        outcome = res.outcome
    else:
        plan = Planner(kb, SM_OBJECTS)(SymbolicState(obs_fn().relations), goal_atoms) or []
        exec_plan = expand(plan, {m.name: m} if m else {})
        for a, ar in exec_plan:
            state["skill"] = f"{a}{list(ar)}"
            s0 = world.steps
            if macro_arm == "macro_atomic":
                world.execute(a, ar)
                ok = True
            else:
                _, ok = rw.execute(obs_fn(), a, ar)
            state["ok"] = "PASS" if ok else "FAIL"
            state["atoms"] = snapshot_atoms(obs_fn(), goal_atoms)
            spans.append({"action": a, "args": list(ar), "start_step": s0, "end_step": world.steps,
                          "ok": bool(ok)})
        outcome = "macro_atomic" if macro_arm == "macro_atomic" else "single_plan"
    grab(world.steps)

    assets = _write_video_assets(outdir, name, frames, fps)
    return {"id": name, "title": title, **assets, "success": bool(world.wrapper.check_success()),
            "control_steps": world.steps, "seconds": round(time.time() - t0, 1), "outcome": outcome,
            "plan": [(a, list(ar)) for a, ar in plan], "atoms_final": state["atoms"],
            "spans": spans, "stride": stride}


def main() -> int:
    import sys
    _configure_env()
    from . import libero_pro as LP
    from .libero_evolve import evolved_kb
    from .libero_macro_phy import _mini_objs
    from .libero_scene import SM_OBJECTS, statics
    from .libero_world import LiberoWorld
    from .prior_domain import PriorDomain
    from .state_model import compile_goal

    kw = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
    outdir = kw.get("outdir", "docs/project/assets")
    stride = int(kw.get("stride", "4"))
    fps = int(kw.get("fps", "12"))
    only = set(kw.get("only", "").split(",")) if kw.get("only") else None
    os.makedirs(outdir, exist_ok=True)

    def orig_world(i: int):
        w = LiberoWorld(seed=300 + i, layout=False, render=True, pro=True)
        w.static_facts = statics(pro=True, prior="generic", sm=True)
        return w

    def pro_world(kind: str, task_name: str, i: int):
        t = next(x for x in LP.tasks(kind) if x["name"] == task_name)
        w = LiberoWorld(bddl_path=t["bddl"], pro=True, render=True, init=LP.load_init(t["init"])[i])
        w.static_facts = statics(pro=True, prior="generic", sm=True)
        return w

    specs = [
        ("primitive_rescue_orig", "SWM primitive planner (orig: drawer blocks bowl)",
         lambda: orig_world(1), [("in", "bowl", "top_drawer")], evolved_kb(), _mini_objs(), "macro_off"),
        ("macro_trap_orig", "Fixed induced macro (orig: re-opens drawer before grasp)",
         lambda: orig_world(1), [("in", "bowl", "top_drawer")], evolved_kb(), _mini_objs(), "macro_atomic"),
        ("strict_turnoff_task", "Strict stove turn-off (5 mrad stop, contact twist)",
         lambda: pro_world("task", "turn_on_the_stove", 40),
         compile_goal(next(t for t in LP.tasks("task") if t["name"] == "turn_on_the_stove")["goal"]),
         PriorDomain(state_model=True), SM_OBJECTS, "agent_gated"),
        ("swap_cheese_bowl_ok", "LIBERO-Pro swap: cream cheese into bowl (init 35, success)",
         lambda: pro_world("swap", "put_the_cream_cheese_in_the_bowl", 35),
         compile_goal(next(t for t in LP.tasks("swap") if t["name"] == "put_the_cream_cheese_in_the_bowl")["goal"]),
         PriorDomain(state_model=True), SM_OBJECTS, "agent_gated"),
        ("swap_cheese_bowl", "LIBERO-Pro swap: cream cheese into bowl (init 30, failure analysis)",
         lambda: pro_world("swap", "put_the_cream_cheese_in_the_bowl", 30),
         compile_goal(next(t for t in LP.tasks("swap") if t["name"] == "put_the_cream_cheese_in_the_bowl")["goal"]),
         PriorDomain(state_model=True), SM_OBJECTS, "agent_gated"),
        ("object_drawer_bowl", "LIBERO-Pro object perturbation: open drawer & stow bowl",
         lambda: pro_world("object", "open_the_top_drawer_and_put_the_bowl_inside", 30),
         compile_goal(next(t for t in LP.tasks("object") if t["name"] == "open_the_top_drawer_and_put_the_bowl_inside")["goal"]),
         PriorDomain(state_model=True), SM_OBJECTS, "agent_gated"),
    ]
    entries = []
    for name, title, mw, goal, kb, objs, arm in specs:
        if only and name not in only:
            continue
        print(f"RECORDING {name} ...", flush=True)
        try:
            rec = record_episode(name, title, mw, [tuple(g) for g in goal], kb, objs, outdir, stride, fps, arm)
            entries.append(rec)
            print(f"RECORDED {name}: success={rec['success']} steps={rec['control_steps']} ({rec['seconds']}s)", flush=True)
        except Exception as exc:
            print(f"RECORD_FAILED {name}: {exc!r}", flush=True)
    manifest_path = os.path.join(outdir, "manifest.json")
    old = json.load(open(manifest_path)) if os.path.exists(manifest_path) else []
    by_id = {e["id"]: e for e in old}
    by_id.update({e["id"]: e for e in entries})
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(list(by_id.values()), f, ensure_ascii=False, indent=1)
    print("PROJECT_RENDER_DONE " + manifest_path, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
