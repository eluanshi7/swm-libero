"""Perception stage 2 (DESIGN §10.11): per-object point clouds from rendered RGB-D and SAM3 text-prompted masks,
instead of the simulator's per-pixel object ids (stage 1, §10.9). Linux / PPU only: it renders.

Rendering goes through robosuite's own offscreen context (sim.render). A separate mujoco.Renderer per world breaks
under OSMesa: once an earlier renderer is garbage-collected, every later one returns garbage depth (2026-12-05).

  selftest  rendered depth vs ray casting (orientation, depth conversion), renderer survives world turnover
  bench     SAM3 mask quality against ray-cast ground truth on a sample of states-v0 (needs a sam3_server)

Run on the PPU from the repo root: `source /path/to/workspace/env.sh; python -m swm.libero_seg bench res=256`.
"""
from __future__ import annotations

import json
import os
import sys
import time
from typing import Dict, List, Tuple

import numpy as np

CAMS = ("agentview", "robot0_eye_in_hand")
OUT = "docs/libero/perception"
DRAWER_ROWS = ("top", "middle", "bottom")

# ground-truth body roots per object (evaluation only: which pixels SAM3 should have returned)
GT = {"bowl": ("akita_black_bowl_1_main",), "plate": ("plate_1_main",), "cheese": ("cream_cheese_1_main",),
      "wine": ("wine_bottle_1_main",), "rack": ("wine_rack_1_main",), "table": ("table",),
      "stove": ("flat_stove_1_main", "flat_stove_1_burner_plate", "flat_stove_1_burner"),
      "cabinet": ("wooden_cabinet_1_main",) + tuple(f"wooden_cabinet_1_cabinet_{r}" for r in DRAWER_ROWS),
      **{f"{r}_drawer": (f"wooden_cabinet_1_cabinet_{r}",) for r in DRAWER_ROWS}}
# candidate phrases per object; "drawer" phrases are scored against each of the three drawers
VARIANTS = {"bowl": ("black bowl", "metal bowl", "bowl"), "plate": ("white plate", "plate"),
            "cheese": ("blue box", "small box", "cream cheese"),
            "wine": ("wine bottle", "bottle"), "stove": ("stove", "white stove", "flat stove"),
            "cabinet": ("black cabinet", "wooden cabinet"), "drawer": ("drawer", "open drawer"),
            "rack": ("wooden rack", "wine rack"), "table": ("tabletop", "table")}


# ------------------------------------------------------------------------------ cameras

def render_rgbd(sim, cam: str, res: int) -> Tuple[np.ndarray, np.ndarray]:
    """RGB (uint8) and metric z-depth, top row first, through robosuite's offscreen context. Collision geoms
    (group 0) are hidden: under OSMesa they are drawn and win over the visual meshes (green/blue robot, grey
    cabinet and stove), unlike LIBERO's normal EGL look (white Panda, dark cabinet, white stove)."""
    if getattr(sim, "_render_context_offscreen", None) is None:
        sim.render(camera_name=cam, width=8, height=8)           # creates the context
    sim._render_context_offscreen.vopt.geomgroup[0] = 0
    rgb, z = sim.render(camera_name=cam, width=res, height=res, depth=True)
    m = sim.model._model
    ext = m.stat.extent
    near, far = m.vis.map.znear * ext, m.vis.map.zfar * ext
    depth = near / (1 - z * (1 - near / far))
    return np.ascontiguousarray(rgb[::-1]), np.ascontiguousarray(depth[::-1])


def _rays(sim, cam: str, res: int) -> Tuple[np.ndarray, np.ndarray]:
    """Camera position and per-pixel ray directions in the world (pixel centres, top row first), scaled so the
    component along the optical axis is 1: a point at z-depth t is pos + t * ray."""
    m, d = sim.model._model, sim.data._data
    cid = m.camera(cam).id
    pos, R = d.cam_xpos[cid].copy(), d.cam_xmat[cid].reshape(3, 3).copy()
    f = (res / 2) / np.tan(np.deg2rad(m.cam_fovy[cid]) / 2)
    ys, xs = np.mgrid[0:res, 0:res]
    v = np.stack([(xs.ravel() + 0.5 - res / 2) / f, -(ys.ravel() + 0.5 - res / 2) / f, -np.ones(res * res)], 1)
    return pos, v @ R.T


def backproject(sim, cam: str, depth: np.ndarray) -> np.ndarray:
    """World points of every pixel, (res*res, 3), from z-depth and the camera's calibration."""
    pos, v = _rays(sim, cam, depth.shape[0])
    return pos + v * depth.reshape(-1, 1)


def raycast_ids(sim, cam: str, res: int) -> Tuple[np.ndarray, np.ndarray]:
    """Ground truth on the same pixel grid: the visual geom (group 1) each pixel's ray hits first (-1: none),
    and the hit point."""
    import mujoco
    m, d = sim.model._model, sim.data._data
    pos, v = _rays(sim, cam, res)
    dirs = v / np.linalg.norm(v, axis=1, keepdims=True)
    grp = np.array([0, 1, 0, 0, 0, 0], dtype=np.uint8)
    one = np.zeros(1, dtype=np.int32)
    gid = np.full(len(dirs), -1, dtype=np.int32)
    dist = np.full(len(dirs), -1.0)
    for i, u in enumerate(dirs):
        dist[i] = mujoco.mj_ray(m, d, pos, u, grp, 1, -1, one)
        gid[i] = one[0]
    gid[dist < 0] = -1
    return gid.reshape(res, res), pos + dirs * dist[:, None]


def geom_owners(sim) -> np.ndarray:
    """The object / fixture-part body each geom belongs to (as in Perceiver; '' = robot, walls, ...)."""
    m = sim.model
    names = [m.body_id2name(i) or "" for i in range(m.nbody)]

    def root(b):
        while b > 0:
            n = names[b]
            if n == "table" or n.endswith("_main") or n.startswith("wooden_cabinet_1_cabinet_") or n in (
                    "flat_stove_1_burner_plate", "flat_stove_1_burner"):
                return n
            b = m.body_parentid[b]
        return ""
    return np.array([root(m.geom_bodyid[g]) for g in range(m.ngeom)], dtype=object)


def _png(path: str, img: np.ndarray) -> None:
    """Minimal RGB PNG writer (no PIL in the LIBERO venv)."""
    import struct
    import zlib
    img = np.ascontiguousarray(img, dtype=np.uint8)
    h, w = img.shape[:2]
    raw = b"".join(b"\x00" + img[y].tobytes() for y in range(h))

    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xffffffff)
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def _set_state(w, st: dict) -> None:
    sim = w.env.sim
    sim.data.qpos[:] = np.asarray(st["qpos"])
    sim.data.qvel[:] = np.asarray(st["qvel"])
    sim.forward()
    w.env._post_process()                   # object-state tracking; toggles the burner's visual site
    w.obs = {"robot0_eef_pos": np.array(sim.data.site_xpos[w.env.robots[0].eef_site_id]),
             "robot0_eef_quat": w.obs["robot0_eef_quat"]}


# ------------------------------------------------------------------------------ checks

def selftest(res: int = 256, n: int = 6, path: str = os.path.join(OUT, "states-v0.json")) -> dict:
    """(1) rendered depth, back-projected, lands on the ray-cast hit of the same pixel; (2) after the first world
    is deleted and collected, a second world still renders sane, repeatable depth."""
    import gc
    from .libero_world import LiberoWorld
    states = json.load(open(path))["states"]
    w = LiberoWorld(seed=states[0]["seed"], layout=states[0]["layout"], render=True)
    out = {"align": []}
    for st in states[:: max(1, len(states) // n)][:n]:
        _set_state(w, st)
        for cam in CAMS:
            _, depth = render_rgbd(w.env.sim, cam, res)
            gid, rp = raycast_ids(w.env.sim, cam, res)
            wp = backproject(w.env.sim, cam, depth)
            hit = gid.ravel() >= 0
            e = np.linalg.norm(wp[hit] - rp[hit], axis=1)
            out["align"].append({"cam": cam, "k": st["k"], "med_mm": round(1000 * float(np.median(e)), 2),
                                 "p95_mm": round(1000 * float(np.percentile(e, 95)), 2),
                                 "frac_over_1cm": round(float(np.mean(e > 0.01)), 4)})
    _set_state(w, states[0])
    for cam in CAMS:                             # eyeball the look (EGL-like: white Panda, dark cabinet)
        _png(f"/tmp/swm_seg_{cam}.png", render_rgbd(w.env.sim, cam, res)[0])
    del w
    gc.collect()
    w2 = LiberoWorld(seed=states[-1]["seed"], layout=states[-1]["layout"], render=True)
    _set_state(w2, states[-1])
    a, za = render_rgbd(w2.env.sim, "agentview", res)
    b, zb = render_rgbd(w2.env.sim, "agentview", res)
    out["second_world"] = {"depth_min": float(za.min()), "depth_max": float(za.max()),
                           "repeat_equal": bool((a == b).all() and (za == zb).all()),
                           "ok": bool(np.isfinite(za).all() and 0.3 < za.min() and za.max() < 5)}
    return out


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / u) if u else 0.0


def bench(every: int = 16, res: int = 256, sock: str = "/tmp/swm-sam3-0.sock",
          path: str = os.path.join(OUT, "states-v0.json"), outdir: str = OUT) -> dict:
    """For every phrase in VARIANTS on a sample of states and both cameras: IoU of SAM3's top-scoring instance and
    of its best instance with the ground-truth object mask, the scores, and detections on absent objects."""
    from .libero_world import LiberoWorld
    from .sam3_server import Sam3Client
    states = json.load(open(path))["states"][::every]
    w = LiberoWorld(seed=states[0]["seed"], layout=states[0]["layout"], render=True)
    owners = geom_owners(w.env.sim)
    cli = Sam3Client(sock)
    prompts = sorted({p for v in VARIANTS.values() for p in v})
    rows, t0 = [], time.time()
    for st in states:
        _set_state(w, st)
        for cam in CAMS:
            rgb, _ = render_rgbd(w.env.sim, cam, res)
            gid, _ = raycast_ids(w.env.sim, cam, res)
            own = np.where(gid >= 0, owners[np.clip(gid, 0, None)], "")
            gt = {o: np.isin(own, roots) for o, roots in GT.items()}
            dets = cli.segment([rgb], prompts)[0]
            row = {"seed": st["seed"], "layout": st["layout"], "k": st["k"], "cam": cam,
                   "gt_px": {o: int(g.sum()) for o, g in gt.items()}, "phr": {}}
            for obj, phrases in VARIANTS.items():
                targets = [f"{r}_drawer" for r in DRAWER_ROWS] if obj == "drawer" else [obj]
                for p in phrases:
                    ds = dets[p]
                    for t in targets:
                        ious = [_iou(m, gt[t]) for _, _, m in ds]
                        row["phr"][f"{t}|{p}"] = {"n": len(ds), "top_score": round(ds[0][0], 3) if ds else 0.0,
                                                  "top_iou": round(ious[0], 3) if ds else 0.0,
                                                  "best_iou": round(max(ious), 3) if ds else 0.0,
                                                  "best_score": round(ds[int(np.argmax(ious))][0], 3) if ds else 0.0}
            rows.append(row)
        print(f"  {len(rows) // 2}/{len(states)} states, {time.time() - t0:.0f}s, sam3 {cli.ms / 1000:.0f}s", flush=True)
    out = {"config": {"res": res, "every": every, "n_states": len(states), "prompts": VARIANTS},
           "rows": rows, "summary": bench_summary(rows), "seconds": round(time.time() - t0)}
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, f"sam3-bench-{res}.json"), "w") as f:
        json.dump(out, f)
    return out


def bench_summary(rows: List[dict], min_px: int = 30, thresh: float = 0.3) -> List[dict]:
    """Per (object, phrase, camera): over views where the object shows >= min_px pixels, how often SAM3's top
    instance (score >= thresh) overlaps it with IoU >= 0.5, and the mean top IoU; over views where it is absent
    (< 5 px), how often SAM3 still returns something >= thresh."""
    agg: Dict[Tuple[str, str], dict] = {}
    for r in rows:
        for key, v in r["phr"].items():
            t, p = key.split("|")
            a = agg.setdefault((key, r["cam"]), {"obj": t, "phrase": p, "cam": r["cam"], "vis": 0, "hit": 0,
                                                 "iou": 0.0, "best": 0.0, "absent": 0, "fp": 0})
            gpx = r["gt_px"][t]
            got = v["n"] > 0 and v["top_score"] >= thresh
            if gpx >= min_px:
                a["vis"] += 1
                a["iou"] += v["top_iou"] if got else 0.0
                a["best"] += v["best_iou"]
                a["hit"] += got and v["top_iou"] >= 0.5
            elif gpx < 5:
                a["absent"] += 1
                a["fp"] += got
    out = []
    for a in agg.values():
        n = max(1, a["vis"])
        out.append({**{k: a[k] for k in ("obj", "phrase", "cam", "vis", "absent")},
                    "hit_rate": round(a["hit"] / n, 3), "mean_top_iou": round(a["iou"] / n, 3),
                    "mean_best_iou": round(a["best"] / n, 3), "fp_rate": round(a["fp"] / max(1, a["absent"]), 3)})
    return sorted(out, key=lambda x: (x["obj"], x["cam"], -x["hit_rate"]))


# ------------------------------------------------------------------------------ stage 2 perceiver

# one phrase per KB object, chosen on the bench above (2026-12-05, 256 px, collision geoms hidden): none of them
# returned a wrong top instance on either camera; the tabletop is taken from the agentview camera only
# Fallbacks follow: a later phrase is used only when no earlier one returns an instance (a far, small cheese box
# scored 0.26 as "blue box" and 0.50 as "small box", 2026-12-05).
PHRASES = {"bowl": ("metal bowl", "black bowl"), "plate": ("white plate", "plate"), "cheese": ("blue box", "small box"),
           "wine": ("wine bottle", "bottle"), "stove": ("flat stove", "stove"), "cabinet": ("black cabinet", "wooden cabinet"),
           "table": ("tabletop",), "rack": ("wooden rack",),
           "cookies": ("cookie box", "cookies"), "ramekin": ("ramekin", "small bowl")}
PRO_ONLY = ("rack",)                       # asked for in LIBERO-PRO scenes only (stage-2 v0 numbers stay as they were)
WRIST_OBJS = ("bowl", "plate", "cheese", "wine", "stove", "cabinet")
KEYS = {"bowl": "akita_black_bowl_1_main", "plate": "plate_1_main", "cheese": "cream_cheese_1_main",
        "wine": "wine_bottle_1_main", "stove": "flat_stove_1_burner_plate", "cabinet": "wooden_cabinet_1_main",
        "table": "table", "rack": "wine_rack_1_main",
        "cookies": "cookies_1_main", "ramekin": "glazed_rim_porcelain_ramekin_1_main"}
FIXTURES = ("cabinet", "table", "rack")
SEG_RES = 256
SEG_THRESH = 0.3
# decision bands, calibrated on the even episodes of states-v0 and of the PRO states (split_report, stove=1),
# each the tighter of the two: drawer displacement (m) and burner red fraction
SEG_TH = {"drawer": (0.2166, 0.2565), "stove": (0.002, 0.0047)}
# The cabinet's position is perceived; the side its drawers face follows from it (SegPerceiver._pull).
PULL = np.array([0.0, 1.0, 0.0])
TABLE_XY = (0.0, 0.0)                      # the table's centre (map)
# height bands of the three drawers below the cabinet's top (the cabinet's structure; ray-cast points of the
# calibration episodes, 2026-12-05), each pulled in by ~5 mm; and where an item's bottom rests inside each drawer
DRAWER_BAND = {"top_drawer": (-0.068, -0.008), "middle_drawer": (-0.137, -0.078), "bottom_drawer": (-0.205, -0.150)}
DRAWER_FLOOR = {"top_drawer": (-0.075, -0.040), "middle_drawer": (-0.145, -0.108), "bottom_drawer": (-0.214, -0.178)}

# LIBERO-PRO's "front of the stove" (main_table_stove_front_region): a named region of the map, fixed on the table
# (x0, x1, y0, y1 from the table's centre). It does not follow the stove: the swap perturbation moves the stove and
# leaves the region where it is, and LIBERO's checker uses it there.
STOVE_FRONT = (-0.09, -0.01, 0.17, 0.25)
RACK_LIFT = (0.02, 0.04)                   # bottom above the table: unknown above the first, on the rack above both

_CLIENT = None


def _client():
    """One SAM3 connection per process; with several servers, processes spread over them."""
    global _CLIENT
    if _CLIENT is None:
        import glob
        from .sam3_server import Sam3Client
        socks = [os.environ["SWM_SAM3_SOCK"]] if os.environ.get("SWM_SAM3_SOCK") else sorted(glob.glob("/tmp/swm-sam3-*.sock"))
        if not socks:
            raise RuntimeError("no SAM3 server: start swm.sam3_server (venv-sam3) first")
        _CLIENT = Sam3Client(socks[os.getpid() % len(socks)])
    return _CLIENT


def _erode(m: np.ndarray) -> np.ndarray:
    e = m.copy()
    e[1:] &= m[:-1]
    e[:-1] &= m[1:]
    e[:, 1:] &= m[:, :-1]
    e[:, :-1] &= m[:, 1:]
    return e


def assign(dets: Dict[str, list], objs, thresh: float = SEG_THRESH) -> Dict[str, np.ndarray]:
    """Instances -> objects, best score first. A mask that already went to another object (IoU > 0.5) is skipped;
    each object takes one instance, except the cabinet, which also takes instances touching its first one (a
    pulled-out drawer can come back as a separate instance). Pixels claimed twice go to the smaller mask (an item
    in front of or on a fixture)."""
    def first(o):                                # the first phrase of o that found something
        for p in PHRASES[o]:
            got = [(s, m) for s, _, m in dets.get(p, []) if s >= thresh]
            if got:
                return got
        return []
    cands = sorted(((s, o, m) for o in objs for s, m in first(o)), key=lambda t: -t[0])
    chosen: Dict[str, list] = {}
    for s, o, m in cands:
        if any(_iou(m, m2) > 0.5 for o2, ms in chosen.items() if o2 != o for m2 in ms):
            continue
        if o in chosen:
            if o != "cabinet":
                continue
            grown = chosen[o][0].copy()
            for _ in range(3):
                grown = ~_erode(~grown)
            if not (grown & m).any():
                continue
        chosen.setdefault(o, []).append(m)
    masks = {o: np.logical_or.reduce(ms) for o, ms in chosen.items()}
    out, taken = {}, None
    for o in sorted(masks, key=lambda k: masks[k].sum()):
        taken = np.zeros_like(masks[o]) if taken is None else taken
        out[o] = masks[o] & ~taken
        taken |= masks[o]
    return out


def _top_plane(q: np.ndarray) -> np.ndarray:
    """The points of the highest well-populated horizontal layer (drops a stove's knob, keeps its top panel)."""
    z = q[:, 2]
    bins = np.arange(z.min(), z.max() + 0.01, 0.005)
    if len(bins) < 3:
        return q
    h, e = np.histogram(z, bins)
    k = int(np.nonzero(h >= 0.25 * h.max())[0].max())
    return q[(z > e[k] - 0.01) & (z < e[k + 1] + 0.01)]


def _seg_base():
    from .libero_perception import Perceiver
    return Perceiver


class SegPerceiver(_seg_base()):
    """Stage 2: the geometry of stage 1 on clouds from rendered depth + SAM3 masks. Nothing per state is read from
    the simulator except camera calibration and proprioception; the drawers' height bands (DRAWER_BAND) are the
    cabinet's structure, and LIBERO-PRO's region in front of the stove (STOVE_FRONT) is a named region of the map.

    In a LIBERO-PRO world (world.pro) it also decides the plate in the hand, anything but the bowl in the bowl,
    the rack and the stove-front region as supports."""

    UNSEEN_UNKNOWN = True
    # a fully closed gripper holds nothing: held items leave >= 3.5 mm (bowl rim; plate 5.9, bottle 14.5, cheese 42),
    # an empty closed hand <= 2 mm (states-v0 + PRO states). Without this a missed grasp left in_hand unknown, the
    # prediction filled it in, and S2 carried "the bowl" to the stove with an empty hand (2026-12-05)
    EMPTY_GAP = 0.0025

    def __init__(self, world, th=None):
        super().__init__(world, th)
        self.pro = bool(getattr(world, "pro", False))
        # what is known about the fixtures from earlier views of this episode (they do not move): the stove's top
        # panel and the cabinet's frame, used when they are hidden now (a plate on the stove covers its panel)
        self.map = world.__dict__.setdefault("_seg_map", {})
        if self.pro:
            self.HANDS = ("bowl", "cheese", "wine", "plate")
            self.IN_BOWL = ("cheese", "wine")
            self.SUPPORT_NAMES = ("table", "plate", "stove", "cabinet_top", "stove_front")
            self.SPECIAL_NAMES = ("rack",)

    def _extra_supports(self, P, z_table):
        """The stove-front region (STOVE_FRONT, on the table). Its top sits a hair above the table's so that, both
        matching, the region wins (as in LIBERO, where an item in the region is not also 'on the table')."""
        if not self.pro:
            return {}
        x0, x1, y0, y1 = STOVE_FRONT
        return {"stove_front": (z_table + 1e-4, (TABLE_XY[0] + x0, TABLE_XY[0] + x1, TABLE_XY[1] + y0, TABLE_XY[1] + y1))}

    def _special_on(self, x, P, c, bottom, z_table):
        """On the rack: centre over the rack's footprint and lifted off the table."""
        if not self.pro or x == "plate":
            return {"rack": False} if self.pro else {}
        q = P.get(KEYS["rack"])
        if q is None or len(q) < 15:
            return {"rack": None}
        x0, x1 = np.percentile(q[:, 0], [5, 95])
        y0, y1 = np.percentile(q[:, 1], [5, 95])
        lift = bottom - z_table
        inside = x0 + 0.01 < c[0] < x1 - 0.01 and y0 + 0.01 < c[1] < y1 - 0.01 and lift > RACK_LIFT[1]
        near = x0 - 0.02 < c[0] < x1 + 0.02 and y0 - 0.02 < c[1] < y1 + 0.02 and lift > RACK_LIFT[0]
        return {"rack": True if inside else (None if near else False)}

    def clouds(self) -> Dict[str, np.ndarray]:
        sim = self.sim
        imgs, deps = {}, {}
        for cam in CAMS:
            imgs[cam], deps[cam] = render_rgbd(sim, cam, SEG_RES)
        prompts = sorted({p for ps in PHRASES.values() for p in ps})
        dets = _client().segment([imgs[c] for c in CAMS], prompts)
        pts: Dict[str, list] = {}
        self.masks = {}
        for cam, dd in zip(CAMS, dets):
            masks = assign(dd, [o for o in PHRASES if (cam == "agentview" or o in WRIST_OBJS)
                                and (self.pro or o not in PRO_ONLY)])
            self.masks[cam] = masks
            world = backproject(sim, cam, deps[cam]).reshape(SEG_RES, SEG_RES, 3)
            valid = deps[cam] < 3.0
            for o, mk in masks.items():
                er = _erode(mk)
                mk = (er if er.sum() >= 40 else mk) & valid
                q = world[mk]
                if o not in FIXTURES and len(q):            # mixed edge pixels carry the background's depth
                    dz = deps[cam][mk]
                    q = q[np.abs(dz - np.median(dz)) < 0.12]
                pts.setdefault(KEYS[o], []).append(q)
        self.last_rgb = {"agentview": imgs["agentview"]}
        P = {k: np.concatenate(v) for k, v in pts.items()}
        if KEYS["stove"] in P and len(P[KEYS["stove"]]) > 15:
            P[KEYS["stove"]] = _top_plane(P[KEYS["stove"]])
        seen, known = P.get(KEYS["stove"]), self.map.get("stove")
        if seen is not None and len(seen) >= 200 and (known is None or len(seen) >= 0.5 * len(known)):
            self.map["stove"] = seen
        elif known is not None:
            P[KEYS["stove"]] = known
        self._cf = None
        self._P = P
        return P

    def stove_on(self):
        """Red fraction (the burner glows when on) over the stove's pixels in the agentview image."""
        m = self.masks.get("agentview", {}).get("stove")
        if m is None or m.sum() < 20:
            return None
        px = self.last_rgb["agentview"][m].astype(float)
        red = float(np.mean((px[:, 0] > 120) & (px[:, 0] > 1.6 * px[:, 1]) & (px[:, 0] > 1.6 * px[:, 2])))
        self._red = red
        lo, hi = self.th.get("stove", (0.01, 0.03))
        return True if red > hi else (False if red < lo else None)

    @staticmethod
    def _pull(face: np.ndarray) -> np.ndarray:
        """The side the drawers face: along y (the cabinet stands at 0° or 180° in every LIBERO-goal / PRO-goal
        scene), towards the table's centre — a cabinet faces the workspace so that its drawers can be reached.
        Right in all 20 PRO-goal tasks, including the swap that turns the cabinet by 180° (2026-12-05). A geometric
        cue does not work here: the handles do not stick out past the cabinet's overhanging top."""
        return PULL if float(np.mean(face[:, 1])) - TABLE_XY[1] < 0 else -PULL

    def _cab_frame(self, P):
        """(top height, back edge along the pull direction, lateral extent, pull, lateral) of the cabinet from its
        top face. The back edge, not the front: an open top drawer's rim sits within millimetres of the top and
        drags the front out."""
        if self._cf is None and "cab_frame" in self.map:
            self._cf = self.map["cab_frame"]
        if self._cf is None:
            cab = P.get(KEYS["cabinet"])
            if cab is None or len(cab) < 15:
                self._cf = ()
            else:
                top = float(np.percentile(cab[:, 2], 98))
                face = cab[cab[:, 2] > top - 0.01]
                pull = self._pull(face)
                lat_ax = np.array([-pull[1], pull[0], 0.0])
                lat = face @ lat_ax
                self._cf = (top, float(np.percentile(face @ pull, 2)), float(np.percentile(lat, 2)),
                            float(np.percentile(lat, 98)), pull, lat_ax)
                if len(face) >= 1000:               # a clear view of the top: keep it
                    self.map["cab_frame"] = self._cf
        return self._cf or None

    def _drawer_disp(self, d, P):
        """How far the cabinet's points in this drawer's height band reach along PULL past the top face's back
        edge (carcass depth + handle when closed, + the opening when open)."""
        cf = self._cab_frame(P)
        if cf is None:
            return None
        top, back, pull = cf[0], cf[1], cf[4]
        cab = P.get(KEYS["cabinet"])              # the frame may be remembered while the cabinet is hidden now
        if cab is None:
            return None
        lo, hi = DRAWER_BAND[d]
        q = cab[(cab[:, 2] > top + lo) & (cab[:, 2] < top + hi)]
        if len(q) < 15:
            return None
        return float(np.percentile(q @ pull, 98) - back)

    def _in_drawer(self, d, P, c, bottom):
        """Inside = bottom on this drawer's floor height, laterally within the cabinet, along PULL between the
        back edge and the drawer's front as perceived."""
        cf, disp = self._cab_frame(P), self._drawer_disp(d, P)
        if cf is None or disp is None:
            return None
        top, back, l0, l1, pull, lat_ax = cf
        f0, f1 = DRAWER_FLOOR[d]
        b, lat, y = bottom - top, float(c @ lat_ax), float(c @ pull) - back
        inside = f0 < b < f1 and l0 + 0.01 < lat < l1 - 0.01 and 0.01 < y < disp - 0.01
        near = f0 - 0.02 < b < f1 + 0.02 and l0 - 0.02 < lat < l1 + 0.02 and -0.02 < y < disp + 0.02
        return True if inside else (None if near else False)


# ------------------------------------------------------------------------------ LIBERO-PRO states

def _pro_key(kind: str, ti: int, i: int) -> int:
    from .libero_pro import KINDS
    return (KINDS.index(kind) * 100 + ti) * 100 + i


def _collect_pro_job(a) -> List[dict]:
    """One closed-loop episode with the oracle observer (libero_pro.run_episode); the state before the first
    action and after every action, with the oracle's atoms."""
    from . import libero_pro as LP
    from .libero_perception import SHOWN
    from .libero_world import LiberoWorld
    kind, ti, i = a
    task = LP.tasks(kind)[ti]
    inits = LP.load_init(task["init"])
    LiberoWorld.PROFILE = LP.SKILLS
    w = LiberoWorld(bddl_path=task["bddl"], pro=True, init=inits[i])
    recs: List[dict] = []

    def rec(after: str) -> None:
        sim = w.env.sim
        recs.append({"kind": kind, "task": ti, "name": task["name"], "i": i, "seed": _pro_key(kind, ti, i),
                     "layout": False, "k": len(recs), "after": after, "qpos": sim.data.qpos.tolist(),
                     "qvel": sim.data.qvel.tolist(),
                     "atoms": sorted(list(x) for x in LP._drawers_explicit(w).relations if x[0] in SHOWN)})
    orig = w.execute

    def execute(a_, args):
        if not recs:
            rec("start")
        try:
            orig(a_, args)
        finally:
            rec(f"{a_}({','.join(args)})")
    w.execute = execute
    LP.run_episode(task, i, inits=inits, world=w)
    if not recs:
        rec("start")
    return recs


def collect_pro(n: int = 3, procs: int = 16, outdir: str = OUT) -> str:
    """States of LIBERO-PRO Goal scenes (task + swap perturbations, n official inits per task) for evaluating
    perception there: the oracle closed loop reaches the PRO goals (wine in the bowl, cheese on the rack, ...)."""
    from multiprocessing import get_context
    from . import libero_pro as LP
    jobs = [(k, ti, round(j * 50 / n)) for k in LP.KINDS for ti in range(len(LP.tasks(k))) for j in range(n)]
    t0 = time.time()
    with get_context("spawn").Pool(procs) as pool:
        recs = [r for part in pool.map(_collect_pro_job, jobs, chunksize=1) for r in part]
    path = os.path.join(outdir, "pro-states-v0.json")
    os.makedirs(outdir, exist_ok=True)
    with open(path, "w") as f:
        json.dump({"config": {"n": n, "kinds": list(LP.KINDS), "skills": LP.SKILLS}, "states": recs}, f)
    print(f"{len(recs)} states from {len(jobs)} episodes in {time.time() - t0:.0f}s -> {path}", flush=True)
    return path


def _eval_pro_chunk(states: List[dict], th=None) -> List[dict]:
    from . import libero_pro as LP
    from .libero_world import LiberoWorld
    rows, w, key = [], None, None
    for st in states:
        k = (st["kind"], st["task"], st["i"])
        if k != key:
            task = LP.tasks(st["kind"])[st["task"]]
            w = LiberoWorld(bddl_path=task["bddl"], pro=True, init=LP.load_init(task["init"])[st["i"]], render=True)
            key = k
        _set_state(w, st)
        per = SegPerceiver(w, th)
        T, U = per.perceive()
        rows.append({"pro": True, "seed": st["seed"], "layout": False, "k": st["k"], "after": st["after"],
                     "kind": st["kind"], "task": st["task"], "i": st["i"],
                     "oracle": st["atoms"], "true": sorted(map(list, T)), "unknown": sorted(map(list, U)),
                     "features": per.features})
    return rows


def evaluate_pro(procs: int = 8, path: str = os.path.join(OUT, "pro-states-v0.json"), outdir: str = OUT) -> dict:
    """Stage-2 perception on the LIBERO-PRO states (needs running sam3 servers); then
    `python -m swm.libero_perception split path=docs/libero/perception/pro-seg-v0.json stove=1`."""
    from multiprocessing import get_context
    from .libero_perception import score, with_inertia
    states = json.load(open(path))["states"]
    by_ep: Dict[int, list] = {}
    for s in states:
        by_ep.setdefault(s["seed"], []).append(s)
    chunks: List[list] = [[] for _ in range(procs)]
    for j, key in enumerate(sorted(by_ep)):
        chunks[j % procs] += by_ep[key]
    t0 = time.time()
    with get_context("spawn").Pool(procs) as pool:
        rows = [r for part in pool.map(_eval_pro_chunk, chunks) for r in part]
    rows.sort(key=lambda r: (r["seed"], r["k"]))
    out = {"config": {"cams": CAMS, "res": SEG_RES, "phrases": PHRASES, "masks": "rendered depth + SAM3 (stage 2)",
                      "stove_front": STOVE_FRONT, "rack_lift": RACK_LIFT},
           "rows": rows, "summary": score(rows), "summary_inertia": score(with_inertia(rows)),
           "seconds": round(time.time() - t0)}
    with open(os.path.join(outdir, "pro-seg-v0.json"), "w") as f:
        json.dump(out, f)
    return out



# ------------------------------------------------------------------------------ item poses for the skills

def _pose_feats(q: np.ndarray) -> dict:
    """Candidate pose estimates of an item from its visible points (what a skill could read instead of the
    simulator's body position)."""
    lo, hi = np.percentile(q, 2, axis=0), np.percentile(q, 98, axis=0)
    top = q[q[:, 2] > hi[2] - 0.01]
    return {"n": int(len(q)), "mean": q.mean(0).round(4).tolist(), "bbox": ((lo + hi) / 2).round(4).tolist(),
            "top_xy": top[:, :2].mean(0).round(4).tolist(), "top_z": round(float(hi[2]), 4),
            "bottom_z": round(float(lo[2]), 4), "extent": (hi - lo).round(4).tolist()}


def _pose_chunk(states: List[dict]) -> List[dict]:
    from . import libero_pro as LP
    from .libero_scene import LIB
    from .libero_world import LiberoWorld
    rows, w, key = [], None, None
    for st in states:
        k = (st["kind"], st["task"], st["i"])
        if k != key:
            task = LP.tasks(st["kind"])[st["task"]]
            w = LiberoWorld(bddl_path=task["bddl"], pro=True, init=LP.load_init(task["init"])[st["i"]], render=True)
            key = k
        _set_state(w, st)
        per = SegPerceiver(w)
        per.features = {}
        P = per.clouds()
        row = {"seed": st["seed"], "k": st["k"], "kind": st["kind"], "task": st["task"], "items": {}}
        for x in ("bowl", "plate", "cheese", "wine"):
            gt = {"body": np.round(w.body_pos(w.lib[x]), 4).tolist(), "top_z": round(w.top_z(x), 4),
                  "held": bool(w.grasping(x))}
            q = P.get(KEYS[x])
            row["items"][x] = {"gt": gt, "seen": _pose_feats(q) if q is not None and len(q) >= 15 else None}
        rows.append(row)
    return rows


def pose_bench(procs: int = 8, path: str = os.path.join(OUT, "pro-states-v0.json"), outdir: str = OUT) -> dict:
    """Perceived item poses vs the simulator's, on the LIBERO-PRO states (needs sam3 servers): which estimate
    (and which constant offset per item) a perception-driven pick / place could use."""
    from multiprocessing import get_context
    states = json.load(open(path))["states"]
    by_ep: Dict[int, list] = {}
    for s_ in states:
        by_ep.setdefault(s_["seed"], []).append(s_)
    chunks: List[list] = [[] for _ in range(procs)]
    for j, key in enumerate(sorted(by_ep)):
        chunks[j % procs] += by_ep[key]
    t0 = time.time()
    with get_context("spawn").Pool(procs) as pool:
        rows = [r for part in pool.map(_pose_chunk, chunks) for r in part]
    out = {"rows": rows, "seconds": round(time.time() - t0)}
    with open(os.path.join(outdir, "pose-bench-v0.json"), "w") as f:
        json.dump(out, f)
    return {"n": len(rows), "seconds": out["seconds"]}

if __name__ == "__main__":  # pragma: no cover
    cmd, kw = sys.argv[1], dict(a.split("=", 1) for a in sys.argv[2:])
    kw = {k: (int(v) if v.isdigit() else v) for k, v in kw.items()}
    res = {"selftest": selftest, "bench": bench, "collect_pro": collect_pro, "evaluate_pro": evaluate_pro,
           "pose_bench": pose_bench}[cmd](**kw)
    if cmd == "bench":
        for s in res["summary"]:
            print(f"  {s['obj']:14s} {s['phrase']:17s} {s['cam']:19s} vis={s['vis']:3d} hit={100 * s['hit_rate']:5.1f}% "
                  f"top_iou={s['mean_top_iou']:.2f} best_iou={s['mean_best_iou']:.2f} absent={s['absent']:3d} "
                  f"fp={100 * s['fp_rate']:5.1f}%")
    elif cmd == "evaluate_pro":
        for name in ("summary", "summary_inertia"):
            print(name)
            for r in res[name]:
                print(f"  {r['pred']:10s} n={r['n']:5d} U={100 * r['unknown_rate']:5.1f}% wrong={100 * r['wrong_rate']:5.1f}% "
                      f"recall(true)={100 * r['recall_true']:5.1f}% (true n={r['n_true']})")
    else:
        print(json.dumps(res, indent=1))
