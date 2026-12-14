"""Long-horizon evaluation in LIBERO physics (DESIGN §10.6): the §10.5 comparison with the world replaced
by LIBERO-goal (MuJoCo) instead of our own rules.

What changes compared with §10.5:
  * transitions come from physics and the scripted executor (swm/libero_world.py), not from the KB;
  * success is LIBERO's own predicates (In / On / Close / TurnOn) on the simulator state;
  * disturbances are physical edits of the simulator state (a person shuts the drawer, puts an object
    back on the table, switches the stove off);
  * executor failures are the executor's own physical failures plus, with probability 1-p, an injected
    no-op (the skill is not carried out);
  * the KB is prior domain v0.1 (generic profile) with the scene's static facts: it does NOT know the
    physical constraints found while building the executor (§10.6), so the planner can ask for things
    physics refuses — that is what the experiment is for.

Run inside .venv-libero:  MUJOCO_GL=disable python -m swm.libero_eval [n_tasks=30] [procs=8]
"""
from __future__ import annotations

import json
import os
import random
import sys
import time
from typing import Dict, List, Optional, Tuple

os.environ.setdefault("MUJOCO_GL", "disable")


import numpy as np

from .libero_world import DRAWERS, LIB, OBJECTS, LiberoWorld
from .longhorizon import Planner, summarize
from .prior_domain import PriorDomain
from .repair import satisfied
from .state import SymbolicState

METHODS = ("open_loop", "step_retry", "swm")
GOAL_TO_LIBERO = {"in": "in", "on": "on", "closed": "close", "open": "open", "device_on": "turnon"}


# ------------------------------------------------------------------------------ tasks

def sample_goal(rng: random.Random) -> List[Tuple[str, ...]]:
    """Random composition of modules that this executor can do in this scene (top drawer only, see §10.6)."""
    goal: List[Tuple[str, ...]] = []
    used = set()
    mods = ["drawer", "plate", "stove_place", "cabinet_top", "stove_on", "cheese_bowl"]
    rng.shuffle(mods)
    for mod in mods[:rng.randint(1, 4)]:
        if mod == "drawer":
            x = rng.choice([i for i in ("bowl", "cheese") if i not in used] or [None])
            if x:
                goal += [("in", x, "top_drawer"), ("closed", "top_drawer")]
                used.add(x)
        elif mod == "plate":
            x = rng.choice([i for i in ("bowl", "cheese") if i not in used] or [None])
            if x:
                goal.append(("on", x, "plate"))
                used.add(x)
        elif mod == "stove_place" and "bowl" not in used:
            goal.append(("on", "bowl", "stove"))
            used.add("bowl")
        elif mod == "cabinet_top" and "wine" not in used:
            goal.append(("on", "wine", "cabinet_top"))
            used.add("wine")
        elif mod == "stove_on":
            goal.append(("device_on", "stove"))
        elif mod == "cheese_bowl" and not ({"bowl", "cheese"} & used):
            goal.append(("in", "cheese", "bowl"))          # the bowl stays where it is (cheese pokes out)
            used |= {"bowl", "cheese"}
    return goal


# ------------------------------------------------------------------------------ world wrapper

class Episode:
    _pool: Dict[str, LiberoWorld] = {}                # one environment per process, reset per episode (see reuse)

    def __init__(self, seed: int, record: bool = False, layout: bool = True, reuse: bool = True,
                 perception: bool = False):
        # layout=False: LIBERO-goal's own object layout. reuse: reset this process's environment instead of building a
        # new one (same scene, 1.3 s less per episode); off when an episode must own its environment
        if reuse and "goal" in Episode._pool:
            self.w = Episode._pool["goal"]
            self.w.reset(seed, layout)
        else:
            self.w = LiberoWorld(seed=seed, layout=layout)
            if reuse:
                Episode._pool["goal"] = self.w
        self.kb = PriorDomain()
        self.perceiver = None
        if perception:                          # §10.9: S2 sees through the cameras, not the simulator's poses
            from .libero_perception import PerceivedObserver
            self.perceiver = PerceivedObserver(self.w)
        self.record = record
        self.events: List[dict] = []
        if record:
            self.w.record_every = 10

    def observe(self) -> SymbolicState:
        """S2's view of the drawers by explicit thresholds: open only if q < -0.03 (wide enough to put something
        in), otherwise closed (a freshly reset drawer sits at q = 0.000, which LIBERO's strict check q > 0
        calls "not closed"). Success is still judged with LIBERO's own predicates (libero_success)."""
        if self.perceiver is not None:
            from .libero_scene import statics
            return self.kb.derive(self.perceiver.observe(statics()), OBJECTS)
        return self.oracle()

    def oracle(self) -> SymbolicState:
        """The simulator's state in our vocabulary (what the world is, whatever S2 perceives)."""
        s = self.w.observe()
        R = {a for a in s.relations if a[0] not in ("open", "closed")}
        for d in DRAWERS:
            # ajar (-0.03 < q <= -0.002) counts as closed: too narrow to put anything in, so the planner opens
            # it fully first (treating it as open sent cheese onto the cabinet top again and again, 2026-12-03)
            R.add(("open", d) if self.w.drawer_q(d) < -0.03 else ("closed", d))
        return self.kb.derive(SymbolicState(frozenset(R)), OBJECTS)

    def _grip(self) -> float:
        """Gripper command that keeps the hand as it is while time passes (no-op, disturbance). Settling with an
        open gripper would drop a held item: a different failure than "not executed", and unlike the symbolic
        experiment, where a no-op leaves the state as it is (fixed 2026-12-03)."""
        return 1.0 if any(self.w.grasping(x) for x in ("bowl", "cheese", "wine")) else -1.0

    def libero_success(self, goal) -> bool:
        """Goal judged with LIBERO's predicates on the simulator (the drawer must really be shut)."""
        s = self.w.observe()
        return satisfied(self.kb.derive(s, OBJECTS), goal)

    def act(self, a: str, args, p: float, rng: random.Random) -> bool:
        """Run a skill; with prob 1-p an injected no-op. Returns whether the skill was attempted."""
        if rng.random() >= p:
            self.w.settle(10, self._grip())                 # nothing happens; a held item stays held
            self.log("noop", a, args)
            return False
        self.w.execute(a, args)
        if self.perceiver is not None:
            self.perceiver.note_action(args)
        self.log("skill", a, args)
        return True

    def log(self, kind: str, a: str, args) -> None:
        ev = {"kind": kind, "action": a, "args": list(args), "steps": self.w.steps}
        if self.record:
            ev["frame"] = len(self.w.frames)
            ev["atoms"] = sorted(list(x) for x in self.observe().relations
                                 if x[0] in ("on", "in", "in_hand", "open", "closed", "device_on"))
            self.w.snapshot(f"{kind}:{a}({','.join(args)})")
        self.events.append(ev)

    # ---- physical disturbances --------------------------------------------------------------
    def disturbances(self, s: SymbolicState) -> List[Tuple[str, str]]:
        R = s.relations
        ev = [("shut", d) for d in DRAWERS if ("open", d) in R and d == "top_drawer"]
        for x in ("bowl", "cheese", "wine"):                # a person can put it back on the table unless it is
            where = [a for a in R if a[0] in ("on", "in") and a[1] == x]          # held or shut in the drawer
            shut_in = ("in", x, "top_drawer") in R and ("closed", "top_drawer") in R
            if where and not shut_in and all(a[2] != "table" for a in where):
                ev.append(("to_table", x))
        if ("device_on", "stove") in R:
            ev.append(("switch_off", "stove"))
        return sorted(ev)

    def disturb(self, rng: random.Random) -> Optional[Tuple[str, str]]:
        ev = self.disturbances(self.oracle())            # the person acts on the world, not on S2's belief
        if not ev:
            return None
        kind, x = rng.choice(ev)
        sim = self.w.env.sim
        m, d = sim.model, sim.data
        if kind == "shut":                     # a person pushes it shut (teleporting the joint made the drawer
            joint = "wooden_cabinet_1_top_level"    # bounce back ajar and could squeeze its contents into the cabinet)
            grip = self._grip()
            for _ in range(40):
                self.w._drive(joint, 0.004, kp=400.0, kd=30.0, limit=40.0)
                self.w.step(np.zeros(3), grip)
            self.w._release(joint)
        elif kind == "switch_off":
            d.qpos[m.jnt_qposadr[m.joint_name2id("flat_stove_1_button")]] = -0.003
        elif kind == "to_table":
            adr = m.jnt_qposadr[m.joint_name2id(LIB[x] + "_joint0")]
            spot = {"bowl": (-0.10, 0.10), "cheese": (-0.04, 0.25), "wine": (-0.22, 0.02)}[x]
            d.qpos[adr:adr + 3] = [spot[0] + rng.uniform(-0.01, 0.01), spot[1] + rng.uniform(-0.01, 0.01), 0.95]
            d.qpos[adr + 3:adr + 7] = [1, 0, 0, 0]
            dof = m.jnt_dofadr[m.joint_name2id(LIB[x] + "_joint0")]
            d.qvel[dof:dof + 6] = 0.0
        sim.forward()
        self.w.settle(15, self._grip())
        self.log("disturb", kind, (x,))
        return kind, x


# ------------------------------------------------------------------------------ methods

def run_episode(method: str, goal, seed: int, p: float, q: float, budget: int, record: bool = False,
                perception: bool = False) -> dict:
    rng = random.Random(f"{seed}-{p}-{q}")      # common random numbers: every method starts from the same stream,
                                                # as in swm/longhorizon.py (they diverge once step counts differ)
    ep = Episode(seed, record, perception=perception)
    if record:
        ep.log("start", "start", ())
    kb, planner = ep.kb, Planner(ep.kb, OBJECTS)
    t0 = time.time()
    s = ep.observe()
    nominal = planner(s, goal) or []
    steps = replans = events = 0
    stuck = False

    def after():
        nonlocal events
        if rng.random() < q and ep.disturb(rng):
            events += 1

    if method in ("open_loop", "step_retry"):
        tries = 1 if method == "open_loop" else 3
        for a, args in nominal:
            for _ in range(tries):
                if steps >= budget:
                    break
                before = ep.observe()
                pred = kb.step(before, a, args, OBJECTS)
                ep.act(a, args, p, rng)
                steps += 1
                post = ep.observe()             # the skill's own check, right after it (before anyone else acts):
                ok = pred is not None and all(post.holds(x) for x in pred.relations - before.relations)
                after()                         # its predicted add effects now hold
                if ok:
                    break
    else:
        plan = list(nominal)
        fails: Dict[tuple, Tuple[frozenset, int]] = {}      # (action, state) -> (last outcome, consecutive count)
        while steps < budget:
            s = ep.observe()
            if satisfied(s, goal):
                break
            if not plan:
                plan = planner(s, goal) or []
                replans += 1
                if not plan:
                    break
            a, args = plan.pop(0)
            pred = kb.step(s, a, args, OBJECTS)
            ep.act(a, args, p, rng)
            steps += 1
            post = ep.observe()                 # right after the action: did *it* do what the model predicts?
            action_ok = pred is not None and post.relations == pred.relations
            # attribution (§7.1): only the action's own surprises count here. The same action failing the same way
            # from the same state three times *in a row* means the model is wrong (a job for §8.2), so stop.
            # Counting all repeats instead stopped an episode where a person kept moving the wine back and three
            # random no-ops of the same placement had accumulated between successes (2026-12-03).
            k = (a, tuple(args), s.relations)
            if action_ok:
                fails.pop(k, None)
            else:
                last, n = fails.get(k, (None, 0))
                n = n + 1 if last == post.relations else 1
                fails[k] = (post.relations, n)
                if n >= 3:
                    stuck = True
                    break
            after()                             # then the world may change (a person), seen before the next step
            now = ep.observe()
            if not action_ok or now.relations != post.relations:
                plan = planner(now, goal) or []
                replans += 1
    out = {"method": method, "seed": seed, "p": p, "q": q, "goal": [list(g) for g in goal], "L": len(nominal),
           "success": ep.libero_success(goal), "stuck": stuck, "steps": steps, "replans": replans, "events": events,
           "sim_steps": ep.w.steps, "seconds": round(time.time() - t0, 1), "log": ep.events}
    if record:
        out["trace"] = ep.w.trace
        out["frames"] = ep.w.frames
    return out


def _job(args):
    return run_episode(*args)


BINS = [(1, 3), (4, 6), (7, 10)]


def experiment(n_tasks: int = 30, procs: int = 8, seed0: int = 100, conditions=((1.0, 0.0), (0.9, 0.0), (1.0, 0.1), (0.9, 0.1)),
               outdir: str = "docs/libero", perception: int = 0, methods=METHODS, no_stove: int = -1) -> dict:
    """perception=1 (§10.9): S2 observes through the cameras (geometric perception + inertia) instead of the
    simulator; tasks with a stove goal are left out there (the burner needs RGB, which macOS cannot render)."""
    from multiprocessing import get_context
    rng = random.Random(seed0)
    tasks = []
    while len(tasks) < n_tasks:
        g = sample_goal(rng)
        skip_stove = perception if no_stove < 0 else no_stove      # same task set for the oracle comparison
        if g and not (skip_stove and any(a[0] == "device_on" for a in g)):
            tasks.append({"id": len(tasks), "goal": g, "seed": seed0 + len(tasks)})
    jobs = [(m, t["goal"], t["seed"], p, q, 6 * 10 + 10, False, bool(perception))
            for (p, q) in conditions for m in methods for t in tasks]
    t0 = time.time()
    rows = []
    with get_context("spawn").Pool(procs) as pool:
        for i, r in enumerate(pool.imap_unordered(_job, jobs)):
            r.pop("log", None)
            rows.append(r)
            if (i + 1) % 20 == 0:
                print(f"{i + 1}/{len(jobs)} episodes, {time.time() - t0:.0f}s", flush=True)
    for r in rows:
        r["bin"] = list(next(b for b in BINS if b[0] <= max(1, r["L"]) <= b[1]))
        r["task"] = r["seed"] - seed0
    out = {"config": {"n_tasks": n_tasks, "conditions": [list(c) for c in conditions], "bins": BINS,
                      "planner": "Fast Downward（lazy greedy + FF，否定公理近似）", "world": "LIBERO-goal (MuJoCo)",
                      "per_bin": None},
           "tasks": [{"id": t["id"], "goal": [list(g) for g in t["goal"]]} for t in tasks],
           "rows": rows, "summary": summarize(rows), "seconds": round(time.time() - t0), "perception": bool(perception)}
    os.makedirs(outdir, exist_ok=True)
    name = "libero-curve-v0-perceived.json" if perception else ("libero-curve-v0-nostove.json" if no_stove == 1 else "libero-curve-v0.json")
    with open(os.path.join(outdir, name), "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    return out


if __name__ == "__main__":  # pragma: no cover
    kw = {}
    for a in sys.argv[1:]:
        k, v = a.split("=")
        kw[k] = int(v)
    o = experiment(**kw)
    for r in o["summary"]:
        print(r["p"], r["q"], r["method"], r["bin"], f"n={r['n']} success={r['success']:.2f} steps={r['steps']:.1f} replans={r['replans']:.1f}")


def write_report(json_path: str = "docs/libero/libero-curve-v0.json") -> str:
    """Markdown table + small-multiples chart from the experiment JSON (runs without LIBERO)."""
    from .longhorizon import chart_html
    out = json.load(open(json_path))
    S, cfg = out["summary"], out["config"]
    MZ = {"open_loop": "开环", "step_retry": "单步重试", "swm": "SWM 闭环"}
    lines = ["# 长任务（LIBERO 物理）：成功率随任务步数", "",
             f"由 `python -m swm.libero_eval` 生成（{out['seconds']} 秒）。世界：{cfg['world']}；{cfg['n_tasks']} 个随机组合任务；"
             "成功由 LIBERO 自己的谓词判定；p = 执行器每一步被执行的概率（另有执行器自身的物理失败），q = 每一步之后有人改动环境的概率。", ""]
    for p, q in cfg["conditions"]:
        lines += [f"## p = {p}，q = {q}", "", "| 步数区间 | 任务数 | " + " | ".join(MZ[m] for m in METHODS) + " | SWM 平均步数 / 重规划 |",
                  "|---|---|" + "---|" * len(METHODS) + "---|"]
        for b in cfg["bins"]:
            cells, n, extra = [], 0, ""
            for m in METHODS:
                r = next((x for x in S if x["p"] == p and x["q"] == q and x["method"] == m and x["bin"] == list(b)), None)
                if r is None:
                    cells.append("—")
                    continue
                n = r["n"]
                cells.append(f"{100 * r['success']:.0f}% [{100 * r['ci'][0]:.0f}, {100 * r['ci'][1]:.0f}]")
                if m == "swm":
                    extra = f"{r['steps']:.1f} / {r['replans']:.1f}"
            lines.append(f"| {b[0]}–{b[1]} | {n} | " + " | ".join(cells) + f" | {extra} |")
        lines.append("")
    md = "\n".join(lines) + "\n"
    base = os.path.splitext(json_path)[0]
    with open(base + ".md", "w") as f:
        f.write(md)
    sub = (f"LIBERO-goal 场景（MuJoCo 物理），{cfg['n_tasks']} 个随机组合任务；成功由 LIBERO 自己的谓词判定；"
           "p = 执行器每一步被执行的概率，q = 每一步之后有人改动环境的概率；阴影 = 95% Wilson 置信区间；横轴为名义计划步数（区间平均）。")
    ps = sorted({c[0] for c in cfg["conditions"]}, reverse=True)
    qs = sorted({c[1] for c in cfg["conditions"]})
    with open(base + ".html", "w") as f:
        f.write(chart_html(out, rows=tuple(ps), cols=tuple(qs), xmax=10,
                           title="长任务（LIBERO 物理）：任务成功率随任务步数（SWM 闭环 / 单步重试 / 开环）", sub=sub))
    return md
