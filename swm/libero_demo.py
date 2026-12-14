"""Record demo episodes in LIBERO for the visualizer (DESIGN §10.6).

The same task, seed, executor noise and disturbance stream under each execution mode, recorded in full:
every event (skill / injected no-op / disturbance) with S2's observed state, plus the simulator qpos every
10 control steps. Rendering needs OpenGL, which macOS no longer ships, so images are made elsewhere by
replaying the recorded qpos (swm/libero_render.py, run on Linux); the visualizer works without them.

Run inside .venv-libero:  MUJOCO_GL=disable python -m swm.libero_demo
"""
from __future__ import annotations

import json
import os

os.environ.setdefault("MUJOCO_GL", "disable")

from .libero_eval import METHODS, run_episode

DEMO = {"goal": [("in", "bowl", "top_drawer"), ("closed", "top_drawer"), ("on", "cheese", "plate"),
                 ("on", "wine", "cabinet_top"), ("device_on", "stove")],
        "seed": 0, "p": 0.9, "q": 0.15, "budget": 70}
# seed: the smallest one (scan of 0-23) where open loop and step retry fail, SWM succeeds, and the SWM episode
# has both an injected no-op and a disturbance, so the visualizer shows each kind of deviation


def record(outfile: str = "docs/libero/demo-episodes.json") -> dict:
    out = {"task": {k: ([list(g) for g in v] if k == "goal" else v) for k, v in DEMO.items()},
           "scene": "LIBERO-goal (open_the_top_drawer_and_put_the_bowl_inside.bddl), custom object layout",
           "episodes": []}
    for m in METHODS:
        r = run_episode(m, DEMO["goal"], DEMO["seed"], DEMO["p"], DEMO["q"], DEMO["budget"], record=True)
        out["episodes"].append(r)
        print(f"{m:10s} success={r['success']} steps={r['steps']} replans={r['replans']} events={r['events']} "
              f"frames={len(r['frames'])}", flush=True)
    os.makedirs(os.path.dirname(outfile), exist_ok=True)
    with open(outfile, "w") as f:
        json.dump(out, f, ensure_ascii=False)
    return out


if __name__ == "__main__":  # pragma: no cover
    record()
