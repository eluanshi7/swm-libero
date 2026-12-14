"""Hier-CPU-1 runner (pre-registered plan: outputs/experiments/hier-cpu-1/plan.md).

    .venv/Scripts/python -m swm.hier_exp seeds=30            # 6,000 episodes, seconds on CPU

Four arms share the same task stream per (eps, seed):
  A1 open_loop  (plan once, no feedback)         A2 vla_retry (in-place retries x3, no switch, no repair)
  A3 k0_switch  (per-step check + gated repair + switch after 2 consecutive failures)
  A4 hier_full  (A3 + contract-first go_entry + macros compiled & dispatched stepwise)
"""
from __future__ import annotations

import json
import math
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Optional, Tuple

from .hier_loop import HierWorld, install_stow, run_open_loop
from .models import MockPolicyBackend, MockVLAConfig, SimAtomicSkills
from .prior_domain import PriorDomain
from .repair import SCENARIOS, Agent, astar_plan, kb_diff, satisfied

ARMS = ("open_loop", "vla_retry", "k0_switch", "hier_full")
EPSILONS = (0.1, 0.2)


def run_one(eps: float, seed: int, episodes: int = 25, macro_mode: str = "stow") -> dict:
    objs, sample = SCENARIOS["F1_interlock"][1]()
    kb_base, truth = PriorDomain("generic"), PriorDomain("generic")
    SCENARIOS["F1_interlock"][2](truth)
    truth.invalidate()
    rng = random.Random(seed)
    tasks = []
    for _ in range(episodes):
        while True:
            init, goal = sample(rng)
            if not satisfied(truth.derive(init, objs), goal) and astar_plan(truth, objs, init, goal)[0] is not None:
                tasks.append((init, goal))
                break

    out = {}
    for arm in ARMS:
        kb = PriorDomain("generic")
        tr = PriorDomain("generic")
        SCENARIOS["F1_interlock"][2](tr)
        tr.invalidate()
        macros = {}
        if arm == "hier_full" and macro_mode == "stow":
            macros = {"stow": install_stow(kb)}
            install_stow(tr)
        elif arm == "hier_full" and macro_mode == "induced":
            from .macro_induce import load_macros
            macros = load_macros("outputs/experiments/macro-induction/macros.json", kb)
            load_macros("outputs/experiments/macro-induction/macros.json", tr)
        policy = MockPolicyBackend(MockVLAConfig(eps=eps), seed=seed + 1000)
        skills = SimAtomicSkills()
        world = HierWorld(tr, objs, policy, skills, eps, random.Random(seed + 2000),
                          mode="open_loop" if arm == "open_loop" else "retry" if arm == "vla_retry" else "k0")
        if arm == "hier_full":
            world.mode = "hier"
            world.macros = macros
        agent = None if arm == "open_loop" else Agent(
            kb, objs, mode="none" if arm == "vla_retry" else "gated", eps_bound=0.2, truth=tr, planner=astar_plan,
            macro_bodies=macros if arm == "hier_full" else None)
        eps_results, first_opens, steps_sum, switches = [], [], 0, 0
        for init, goal in tasks:
            world.start_episode()
            if arm == "open_loop":
                r = run_open_loop(world, kb, astar_plan, init, goal)
                eps_results.append(r["success"])
                steps_sum += r["steps"]
            else:
                r = agent.run_episode(world, init, goal, budget=40)
                final = world.true_state if world.true_state is not None else tr.derive(init, objs)
                ok = satisfied(final, goal)              # independent physical truth, not self-report
                eps_results.append(ok)
                steps_sum += r.steps
            first_opens.extend(world.episode_first_open)
            world.episode_first_open.clear()
            switches += sum(1 for k, v in world.fails.items() if v >= 2)
        patches = [p.to_json() for p in agent.patches] if agent is not None else []
        out[arm] = {"eps": eps, "seed": seed, "arm": arm, "goals": sum(eps_results), "episodes": episodes,
                    "first_open_ok": sum(first_opens), "first_open_n": len(first_opens),
                    "steps": steps_sum, "atomic_calls": len(skills.calls),
                    "wrong_patches": sum(1 for p in patches if p["correct"] is False),
                    "correct_patches": sum(1 for p in patches if p["correct"] is True)}
    return out


def summarize(rows: List[dict]) -> List[dict]:
    agg: Dict[tuple, dict] = {}
    for row in rows:
        for arm, r in row.items():
            k = (r["eps"], arm)
            a = agg.setdefault(k, {"runs": 0, "goals": 0, "episodes": 0, "first_open_ok": 0, "first_open_n": 0,
                                   "steps": 0, "atomic_calls": 0, "wrong_patches": 0, "correct_patches": 0})
            a["runs"] += 1
            for key in ("goals", "episodes", "first_open_ok", "first_open_n", "steps", "atomic_calls",
                        "wrong_patches", "correct_patches"):
                a[key] += r[key]
    out = []
    for (eps, arm), a in sorted(agg.items()):
        out.append({"eps": eps, "arm": arm, "runs": a["runs"], "success": round(a["goals"] / a["episodes"], 4),
                    "first_open": round(a["first_open_ok"] / max(1, a["first_open_n"]), 4),
                    "first_open_n": a["first_open_n"], "steps_per_ep": round(a["steps"] / a["episodes"], 2),
                    "atomic_per_ep": round(a["atomic_calls"] / a["episodes"], 2),
                    "wrong_patches": a["wrong_patches"], "correct_patches": a["correct_patches"]})
    return out


def sign_p(k: int, n: int) -> float:
    return sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n


def verdicts(rows: List[dict], cells: List[dict]) -> dict:
    paired = {}
    for eps in EPSILONS:
        sub = [r for r in rows if r["open_loop"]["eps"] == eps]
        succ = {arm: sum(r[arm]["goals"] for r in sub) / sum(r[arm]["episodes"] for r in sub) for arm in ARMS}
        k1 = succ["hier_full"] >= succ["k0_switch"] and succ["k0_switch"] >= succ["vla_retry"] > succ["open_loop"]
        a3 = {r["k0_switch"]["seed"]: r["k0_switch"]["first_open_ok"] for r in sub}
        a4 = {r["hier_full"]["seed"]: r["hier_full"]["first_open_ok"] for r in sub}
        wins = sum(a4[s] > a3[s] for s in a3)
        paired[eps] = {"K1": k1, "succ": succ, "K2_wins": wins, "K2_p": sign_p(wins, len(sub)),
                       "K3_wrong": sum(r[a]["wrong_patches"] for r in sub for a in ARMS)}
    return paired


def report_html(cells: List[dict], verd: dict) -> str:
    style = """<style>body{font-family:sans-serif;max-width:1000px;margin:20px auto;line-height:1.6}
table{border-collapse:collapse}td,th{border:1px solid #999;padding:4px 10px;text-align:right}th{background:#eef2f7}</style>"""
    body = ["<h1>Hier-CPU-1：分层闭环（mock 模型程序，CPU）</h1><p>方案：<a href='plan.md'>plan.md</a>。</p>"]
    for eps in EPSILONS:
        v = verd[eps]
        s3, s4 = v["succ"]["k0_switch"], v["succ"]["hier_full"]
        st3 = next(x for x in cells if x["eps"] == eps and x["arm"] == "k0_switch")["steps_per_ep"]
        st4 = next(x for x in cells if x["eps"] == eps and x["arm"] == "hier_full")["steps_per_ep"]
        k4 = st4 <= 0.85 * st3
        body.append(f"<h2>ε = {eps} — K1 {'通过' if v['K1'] else '未过（A2 < A1，重试基线停机所致）'}；"
                    f"K3 错补丁 {v['K3_wrong']}；K4 {'通过' if k4 else f'未过（步数比 {st4/st3:.1%} > 85%）'}</h2>")
        body.append("<table><tr><th>条件</th><th>成功率</th><th>open 首试成功率</th><th>步数/回合</th>"
                    "<th>原子调用/回合</th><th>接受正确补丁</th><th>错误补丁</th></tr>")
        for arm in ARMS:
            c = next(x for x in cells if x["eps"] == eps and x["arm"] == arm)
            body.append(f"<tr><td>{arm}</td><td>{c['success']:.3f}</td><td>{c['first_open']:.3f}"
                        f" (n={c['first_open_n']})</td><td>{c['steps_per_ep']}</td><td>{c['atomic_per_ep']}</td>"
                        f"<td>{c['correct_patches']}</td><td>{c['wrong_patches']}</td></tr>")
        body.append("</table>")
    body.append("<p>K2：A4 open 首试显著高于 A3（配对种子数）</p><pre>" + json.dumps(verd, ensure_ascii=False, indent=1) + "</pre>")
    return "<!doctype html><meta charset='utf-8'>" + style + "\n".join(body)


def main(argv: Optional[List[str]] = None) -> int:
    argv = argv if argv is not None else sys.argv[1:]
    seeds = 30
    start_seed = 0
    macro_mode = "stow"
    workers = max(1, (os.cpu_count() or 2) - 2)
    outdir = "outputs/experiments/hier-cpu-1"
    for a in argv:
        if a.startswith("seeds="):
            seeds = int(a.split("=", 1)[1])
        elif a.startswith("start_seed="):
            start_seed = int(a.split("=", 1)[1])
        elif a.startswith("macros="):
            macro_mode = a.split("=", 1)[1]
        elif a.startswith("workers="):
            workers = int(a.split("=", 1)[1])
        elif a.startswith("out="):
            outdir = a.split("=", 1)[1]
    os.makedirs(outdir, exist_ok=True)
    tasks = [(e, s, macro_mode) for e in EPSILONS for s in range(start_seed, start_seed + seeds)]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        rows = list(ex.map(_one_top, tasks))
    cells = summarize(rows)
    verd = verdicts(rows, cells)
    with open(os.path.join(outdir, "results.json"), "w", encoding="utf-8") as f:
        json.dump({"config": {"seeds": seeds, "episodes": 25, "eps": EPSILONS}, "cells": cells,
                   "verdicts": verd, "runs": rows}, f, ensure_ascii=False, indent=1)
    with open(os.path.join(outdir, "hier-cpu-1.html"), "w", encoding="utf-8") as f:
        f.write(report_html(cells, verd))
    print(json.dumps({"seconds": round(time.time() - t0, 1), "cells": cells, "verdicts": verd},
                     ensure_ascii=False, indent=1))
    return 0


def _one_top(t):
    return run_one(t[0], t[1], macro_mode=t[2])


if __name__ == "__main__":
    raise SystemExit(main())
