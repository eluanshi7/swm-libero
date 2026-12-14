"""Render recorded LIBERO episodes (swm/libero_demo.py) to images and video. Needs OpenGL, so run it on
Linux (MUJOCO_GL=egl, or osmesa for pure-CPU rendering); macOS 26 no longer ships OpenGL.

Fixture poses (cabinet, stove, rack) are randomised at reset and are not part of qpos, so the scene is
rebuilt with the same seed, checked against the recorded start state, and then every recorded qpos is
written back and rendered from the `agentview` camera.

    MUJOCO_GL=egl python -m swm.libero_render docs/libero/demo-episodes.json docs/libero/render
Output: <out>/<method>/key_<k>.jpg (one per event = per state in the visualizer), <out>/<method>.mp4,
and <out>/index.json mapping each episode's states to its keyframe files.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np


def render(demo_file: str, outdir: str, size: int = 320, camera: str = "agentview") -> dict:
    os.environ.setdefault("MUJOCO_GL", "egl")
    import imageio
    from .libero_world import LiberoWorld

    demo = json.load(open(demo_file))
    os.makedirs(outdir, exist_ok=True)
    index = {}
    for ep in demo["episodes"]:
        m = ep["method"]
        w = LiberoWorld(seed=ep["seed"], render=True)
        sim = w.env.sim

        def shot(qpos):
            sim.data.qpos[:] = np.asarray(qpos)
            sim.forward()
            img = sim.render(camera_name=camera, width=size, height=size)
            return np.ascontiguousarray(img[::-1])            # MuJoCo images are bottom-up

        start = ep["trace"][0]["qpos"]
        drift = float(np.max(np.abs(np.asarray(start) - sim.data.qpos)))
        os.makedirs(os.path.join(outdir, m), exist_ok=True)
        keys = []
        for k, snap in enumerate(ep["trace"]):
            path = os.path.join(m, f"key_{k:03d}.jpg")
            imageio.imwrite(os.path.join(outdir, path), shot(snap["qpos"]), quality=88)
            keys.append(path)
        with imageio.get_writer(os.path.join(outdir, f"{m}.mp4"), fps=10, quality=7) as vid:
            for q in ep["frames"]:
                vid.append_data(shot(q))
        index[m] = {"keyframes": keys, "video": f"{m}.mp4", "start_qpos_drift": drift}
        print(f"{m}: {len(keys)} keyframes, {len(ep['frames'])} video frames, start drift {drift:.2e}", flush=True)
    with open(os.path.join(outdir, "index.json"), "w") as f:
        json.dump(index, f, indent=1)
    return index


if __name__ == "__main__":  # pragma: no cover
    render(*sys.argv[1:3])
