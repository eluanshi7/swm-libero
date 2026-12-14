"""Perception-noise experiment (plan: outputs/experiments/perception-noise/plan.md).

Wraps HierWorld so the agent sees only the observed state while physics and scoring stay on hidden truth.
Channels: VLM (normal low-confidence errors + 2% confident dangerous-side errors + 10% unsure) and
point-cloud geometry (independent errors + 2% common-mode flip). Modes: clean / raw / margin / dual /
dual_margin.

    .venv/Scripts/python -m swm.perception_exp seeds=20
"""
from __future__ import annotations

import json
import os
import random
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

from .hier_loop import HierWorld
from .models import MockPolicyBackend, MockVLAConfig, SimAtomicSkills
from .prior_domain import PriorDomain
from .repair import DYNAMIC, SCENARIOS, Agent, astar_plan, satisfied
from .state import SymbolicState

MODES = ("clean", "raw", "margin", "dual", "dual_margin")
DYN_WATCH = ("open", "closed", "device_on", "in", "on", "in_hand")
STATIC_COPY = tuple(p for p in DYNAMIC if p not in DYN_WATCH)


class ChannelModel:
    """Low-confidence normal errors (margin catches these) + confident dangerous-side errors (only dual
    catches) + common-mode flips."""

    def __init__(self, rng: random.Random, normal_err: float = 0.03, danger_err: float = 0.02,
                 unsure: float = 0.10, common: float = 0.02, clean: bool = False):
        self.rng = rng
        self.normal_err, self.danger_err, self.unsure, self.common = (
            (0.0, 0.0, 0.0, 0.0) if clean else (normal_err, danger_err, unsure, common))

    def vlm(self, val: bool) -> Tuple[str, float]:
        r = self.rng.random()
        if r < self.unsure:
            return "U", 0.5
        if r < self.unsure + self.danger_err:
            return ("no" if val else "yes"), 0.99            # confident wrong (dangerous side)
        if r < self.unsure + self.danger_err + self.normal_err:
            return ("no" if val else "yes"), 0.72            # low-confidence wrong
        return ("yes" if val else "no"), 0.99

    def geom(self, val: bool, vlm_ans: str) -> bool:
        if self.rng.random() < self.common and vlm_ans in ("yes", "no"):
            return False                                     # common-mode flip with VLM
        return self.rng.random() >= self.normal_err


class NoisyPerceivedWorld:
    """Agent sees `(obs_state, ok)`; `self.true_state` tracks the hidden physical state for scoring."""

    def __init__(self, dom: PriorDomain, objs: Dict[str, str], eps: float, seed: int, mode: str):
        self.base = HierWorld(dom, objs, MockPolicyBackend(MockVLAConfig(eps=eps), seed=seed + 1000),
                              SimAtomicSkills(), eps, random.Random(seed + 2000), mode="hier")
        self.truth, self.objs, self.mode = dom, objs, mode
        self.rng = random.Random(seed + 3000)
        self.vlm = ChannelModel(self.rng, clean=(mode == "clean"))
        self.geom = ChannelModel(self.rng, clean=(mode == "clean"))
        self.watch = sorted({(p, *combo) for p in DYN_WATCH for combo in self._combos(p, objs)})
        self.true_state: Optional[SymbolicState] = None
        self.u_atoms = 0
        self.obs_atoms = 0

    @staticmethod
    def _combos(pred: str, objs: Dict[str, str]):
        from .prior_domain import PRED_TYPES
        from itertools import permutations
        types = PRED_TYPES[pred]
        for combo in permutations(objs.keys(), len(types)):
            if all(objs[o] == t or (t == "thing" and objs[o] in ("item", "fixture")) for o, t in zip(combo, types)):
                yield combo

    def start_episode(self, init: SymbolicState) -> None:
        self.base.start_episode()
        self.true_state = self.truth.derive(init, self.objs)
        self._statics = {a for a in self.true_state.relations if a[0] not in DYN_WATCH}
        self.obs_init = self._observe(self.true_state)

    def _observe(self, true_next: SymbolicState) -> SymbolicState:
        rel, unk = set(self._statics), set()
        for atom in self.watch:
            val = atom in true_next.relations
            va, py = self.vlm.vlm(val)
            self.obs_atoms += 1
            if self.mode == "clean":
                ans = "yes" if val else "no"
            elif self.mode == "raw":
                ans = va
            elif self.mode == "margin":
                ans = va if (py >= 0.95 or py <= 0.05) else "U"
            else:                                           # dual / dual_margin
                ga_ok = self.geom.geom(val, va)
                ga = ("yes" if val else "no") if ga_ok else ("no" if val else "yes")
                agree = (va in ("yes", "no") and va == ga)
                ans = va if (agree and (self.mode == "dual" or (py >= 0.95 and self.vlm is not None))) else "U"
            if ans == "yes":
                rel.add(atom)
            elif ans == "U":
                unk.add(atom)
                self.u_atoms += 1
        return SymbolicState(frozenset(rel), unknown=frozenset(unk))

    def reobserve(self) -> SymbolicState:
        return self._observe(self.true_state)

    def execute(self, s_obs: SymbolicState, action: str, args: Sequence[str]):
        _, ok = self.base.execute(self.true_state, action, args)
        self.true_state = self.base.true_state
        return self._observe(self.true_state), ok


def run_cell(seed: int, mode: str, episodes: int = 25, eps: float = 0.1) -> dict:
    objs, sample = SCENARIOS["F1_interlock"][1]()
    kb, tr = PriorDomain("generic"), PriorDomain("generic")
    SCENARIOS["F1_interlock"][2](tr)
    tr.invalidate()
    world = NoisyPerceivedWorld(tr, objs, eps, seed, mode)
    agent = Agent(kb, objs, mode="gated", eps_bound=0.2, truth=tr, planner=astar_plan, relax_confirm=3,
                  rm_confirm=2)
    rng = random.Random(seed)
    goals, false_stops, steps = 0, 0, 0
    for _ in range(episodes):
        for _try in range(200):
            init, goal = sample(rng)
            if not satisfied(tr.derive(init, objs), goal) and astar_plan(tr, objs, init, goal)[0] is not None:
                break
        world.start_episode(init)
        r = agent.run_episode(world, world.obs_init, goal, budget=40)
        obs_goal = satisfied(world._observe(world.true_state), goal)
        true_goal = satisfied(world.true_state, goal)
        goals += true_goal
        false_stops += (r.success and not true_goal)
        steps += r.steps
    patches = [p.to_json() for p in agent.patches]
    return {"seed": seed, "mode": mode, "goals": goals, "episodes": episodes, "false_stops": false_stops,
            "steps": steps, "wrong_patches": sum(1 for p in patches if p["correct"] is False),
            "correct_patches": sum(1 for p in patches if p["correct"] is True),
            "u_rate": round(world.u_atoms / max(1, world.obs_atoms), 3)}


def main(argv: Optional[List[str]] = None) -> int:
    argv = argv if argv is not None else sys.argv[1:]
    seeds = 20
    outdir = "outputs/experiments/perception-noise"
    for a in argv:
        if a.startswith("seeds="):
            seeds = int(a.split("=", 1)[1])
    os.makedirs(outdir, exist_ok=True)
    t0 = time.time()
    tasks = [(s, m) for m in MODES for s in range(seeds)]
    from concurrent.futures import ProcessPoolExecutor
    workers = max(1, (os.cpu_count() or 2) - 2)
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, r in enumerate(ex.map(_one_top, tasks)):
            rows.append(r)
            print(f"{i + 1}/{len(tasks)} {r['mode']} seed={r['seed']} ({time.time() - t0:.0f}s)", flush=True)
    cells = []
    for m in MODES:
        sub = [r for r in rows if r["mode"] == m]
        n = sum(r["episodes"] for r in sub)
        cells.append({"mode": m, "success": round(sum(r["goals"] for r in sub) / n, 3),
                      "wrong_patches": sum(r["wrong_patches"] for r in sub),
                      "correct_patches": sum(r["correct_patches"] for r in sub),
                      "false_stop_rate": round(sum(r["false_stops"] for r in sub) / n, 4),
                      "steps_per_ep": round(sum(r["steps"] for r in sub) / n, 2),
                      "u_rate": round(sum(r["u_rate"] for r in sub) / len(sub), 3)})
    raw_w = next(c["wrong_patches"] for c in cells if c["mode"] == "raw")
    dm = next(c for c in cells if c["mode"] == "dual_margin")
    verdict = {"P1": raw_w > 0, "P3": next(c["wrong_patches"] for c in cells if c["mode"] == "clean") == 0,
               "P2": dm["wrong_patches"] <= 1 and dm["false_stop_rate"] <= 0.02 and dm["wrong_patches"] <= max(1, raw_w // 3),
               "P4": dm["success"] >= next(c["success"] for c in cells if c["mode"] == "raw") - 0.10}
    st = """<style>body{font-family:sans-serif;max-width:960px;margin:20px auto;line-height:1.6}
table{border-collapse:collapse}td,th{border:1px solid #999;padding:4px 10px;text-align:right}th{background:#eef2f7}</style>"""
    body = ["<h1>Perception-Noise：VLM 危险侧错误下的感知过滤与门控</h1><p>方案：<a href='plan.md'>plan.md</a>。</p>",
            "<table><tr><th>模式</th><th>成功率</th><th>错误补丁</th><th>正确补丁</th><th>误停率</th><th>步数/回合</th><th>U 率</th></tr>"]
    for c in cells:
        body.append(f"<tr><td>{c['mode']}</td><td>{c['success']:.3f}</td><td>{c['wrong_patches']}</td>"
                    f"<td>{c['correct_patches']}</td><td>{c['false_stop_rate']:.3f}</td>"
                    f"<td>{c['steps_per_ep']}</td><td>{c['u_rate']:.3f}</td></tr>")
    body.append("</table><pre>" + json.dumps(verdict, ensure_ascii=False, indent=1) + "</pre>")
    with open(os.path.join(outdir, "results.json"), "w", encoding="utf-8") as f:
        json.dump({"seconds": round(time.time() - t0, 1), "cells": cells, "verdict": verdict, "runs": rows},
                  f, ensure_ascii=False, indent=1)
    with open(os.path.join(outdir, "perception-noise.html"), "w", encoding="utf-8") as f:
        f.write("<!doctype html><meta charset='utf-8'>" + st + "\n".join(body))
    print(json.dumps({"cells": cells, "verdict": verdict}, ensure_ascii=False, indent=1))
    return 0


def _one_top(t):
    return run_cell(*t)


if __name__ == "__main__":
    raise SystemExit(main())
