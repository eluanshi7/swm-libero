"""Self-repair in LIBERO physics (DESIGN §10.8): the knowledge base is wrong in ways only physics shows.

§8.2 tested the gated repair loop where the "world" was our own rule set with one injected fault, and §10.6
put the world in physics but with tasks that avoided every constraint the KB does not know. Here the tasks
run straight into three of them (all found while building the executor, §10.6):

  A  third-object constraint   in LIBERO-goal's own layout the bowl cannot be picked from the table while the
     (learnable, by invention) top drawer is open (the palm hits the open drawer); the cheese can. The repair
                               must look beyond the action's arguments and propose a new predicate.
  B  executor-capability gap   the middle drawer never opens (the hand cannot reach its handle). Nothing in
     (contract layer)          the state explains it; the world rule must not change — only this executor's
                               contract.
  C  vocabulary gap, no        a bowl with the cheese inside cannot be picked, and the cheese cannot be taken
     executable intervention   out again (wedged): the hypothesis cannot be tested, so nothing may be accepted.

Episodes per seed (the knowledge base carries over; the physics is reset):
  0 A  bowl in top drawer, drawer closed      1 A  same again            2 A  cheese in drawer + bowl on plate
  3 B  cheese in middle drawer, closed        4 B  same again            5 C  (cheese already in bowl) bowl on plate
Modes as §8.2: none / naive / gated (+ third-object candidates, invention, executor exceptions).

    MUJOCO_GL=disable .venv-libero/bin/python -m swm.libero_repair seeds=3 procs=9   → docs/libero/repair-v0.*
"""
from __future__ import annotations

import json
import os
import random
import sys
import time
os.environ.setdefault("MUJOCO_GL", "disable")

from .libero_eval import Episode
from .libero_world import OBJECTS
from .prior_domain import PriorDomain
from .repair import Agent, World, fd_planner

MODES = ("none", "naive", "gated")
REF = PriorDomain()                       # the skills' declared intent: what "the skill worked" means

EPISODES = [
    {"id": 0, "scenario": "A", "layout": False, "goal": [("in", "bowl", "top_drawer"), ("closed", "top_drawer")]},
    {"id": 1, "scenario": "A", "layout": False, "goal": [("in", "bowl", "top_drawer"), ("closed", "top_drawer")]},
    {"id": 2, "scenario": "A", "layout": False,
     "goal": [("in", "cheese", "top_drawer"), ("closed", "top_drawer"), ("on", "bowl", "plate")]},
    {"id": 3, "scenario": "B", "layout": True, "goal": [("in", "cheese", "middle_drawer"), ("closed", "middle_drawer")]},
    {"id": 4, "scenario": "B", "layout": True, "goal": [("in", "cheese", "middle_drawer"), ("closed", "middle_drawer")]},
    {"id": 5, "scenario": "C", "layout": True, "goal": [("on", "bowl", "plate")],
     "setup": [("pick_on", ("right", "cheese", "table")), ("place_in", ("right", "cheese", "bowl"))]},
]
SCEN = {"A": "第三方物体约束：上层抽屉开着时，桌上的碗拿不起来（原始摆放）",
        "B": "执行器能力缺口：中层抽屉打不开",
        "C": "词表缺口且无法干预：碗里卡着奶酪时拿不起碗，奶酪也取不出来"}


def judge(kind: str, action: str, lit, fact) -> bool:
    """Ground truth for scoring patches (never seen by the agent)."""
    if kind == "invent":
        return action == "pick_on" and fact is not None and fact[:3] == ("open_blocks", "top_drawer", "bowl")
    if kind == "exception":
        return action in ("open", "close") and fact is not None and fact[1] in ("middle_drawer", "bottom_drawer")
    return False                          # a raw precondition on the lifted action is wrong for A, B and C


class PhysicsWorld(World):
    """LIBERO as the world for the repair agent: run the scripted skill, observe, and call it a success when the
    skill's declared main effects (the prior's add list) hold afterwards. With prob 1 - p the skill is not run."""

    def __init__(self, ep: Episode, p: float, rng: random.Random):
        self.ep, self.p, self.rng, self.objects = ep, p, rng, OBJECTS

    def execute(self, s, action, args):
        if self.rng.random() < self.p:
            self.ep.w.execute(action, tuple(args))
        else:
            self.ep.w.settle(10, self.ep._grip())
        s2 = self.ep.observe()
        params = [p for p, _ in REF.action(action).params]
        env = dict(zip(params, args))
        intent = [tuple(env.get(t, t) for t in l.lit) for l in REF.action(action).add]
        return s2, all(a in s2.relations for a in intent)


def run(mode: str, seed: int, p: float = 1.0, budget: int = 40, episodes=EPISODES) -> dict:
    kb = PriorDomain()
    agent = Agent(kb, OBJECTS, mode=mode, planner=fd_planner, context=(mode != "none"), exceptions=(mode == "gated"),
                  judge=judge)
    rng = random.Random(f"{seed}-{p}")
    rows, t0 = [], time.time()
    for e in episodes:
        ep = Episode(seed * 100 + e["id"], layout=e["layout"])
        for a, args in e.get("setup", []):             # scene set-up, not part of the agent's experience
            ep.w.execute(a, args)
        world = PhysicsWorld(ep, p, rng)
        n0, k0 = len(agent.experience), len(agent.patches)
        t1 = time.time()
        r = agent.run_episode(world, ep.observe(), e["goal"], budget=budget)
        trace = [{"phase": ph, "action": t.action, "args": list(t.args), "ok": t.success}
                 for t, ph in zip(agent.experience[n0:], agent.phases[n0:])]
        rows.append({"mode": mode, "seed": seed, "episode": e["id"], "scenario": e["scenario"], "goal": [list(g) for g in e["goal"]],
                     "success": ep.libero_success(e["goal"]), "agent_success": r.success, "outcome": r.outcome,
                     "steps": r.steps, "failures": r.failures, "experiment_steps": r.experiment_steps,
                     "patches": [x.to_json() for x in agent.patches[k0:]], "trace": trace,
                     "seconds": round(time.time() - t1, 1)})
        print(f"{mode:6s} seed={seed} ep={e['id']} {e['scenario']} {'ok  ' if rows[-1]['success'] else 'FAIL'} {r.outcome:11s} "
              f"steps={r.steps:2d} fails={r.failures:2d} patches={[(x.kind, x.correct) for x in agent.patches[k0:]]} "
              f"{rows[-1]['seconds']}s", flush=True)
    kb_end = {"invented": [i.to_json() for i in kb.invented], "learned_facts": sorted(list(f) for f in kb.learned_facts),
              "repair_pre": {a.name: [list(l.lit) for l in a.pre if l.source in ("repair", "contract") and l.status in ("intervened", "observed", "learned")]
                             for a in kb.actions}}
    kb_end["repair_pre"] = {k: v for k, v in kb_end["repair_pre"].items() if v}
    return {"mode": mode, "seed": seed, "rows": rows, "log": agent.log, "rejected": agent.rejected, "kb_end": kb_end,
            "seconds": round(time.time() - t0)}


def _job(a):
    return run(*a)


def experiment(seeds: int = 3, procs: int = 9, p: int = 100, outdir: str = "docs/libero") -> dict:
    from multiprocessing import get_context
    jobs = [(m, s, p / 100) for s in range(seeds) for m in MODES]
    t0 = time.time()
    with get_context("spawn").Pool(procs) as pool:
        runs = list(pool.imap_unordered(_job, jobs))
    out = {"config": {"seeds": seeds, "p": p / 100, "budget": 40, "episodes": EPISODES, "scenarios": SCEN},
           "runs": sorted(runs, key=lambda r: (r["seed"], MODES.index(r["mode"]))), "seconds": round(time.time() - t0)}
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, "repair-v0.json"), "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    with open(os.path.join(outdir, "repair-v0.md"), "w") as f:
        f.write(report(out))
    return out


def report(out: dict) -> str:
    runs = out["runs"]
    MZ = {"none": "不修复", "naive": "朴素修复", "gated": "门控修复（+ 第三方候选 / 新谓词 / 能力例外）"}
    lines = ["# LIBERO 物理中的自修复（§10.8）", "",
             f"{out['config']['seeds']} 个种子 × 3 种模式，每个种子 6 个回合、知识库跨回合保留；步数预算 {out['config']['budget']}；"
             f"执行器每步执行概率 p = {out['config']['p']}；用时 {out['seconds']} 秒。成功由 LIBERO 自己的谓词判定。", ""]
    for k, v in out["config"]["scenarios"].items():
        lines.append(f"- 场景 {k}：{v}")
    lines += ["", "| 回合 | 场景 | " + " | ".join(MZ[m] for m in MODES) + " |", "|---|---|" + "---|" * len(MODES)]
    for e in out["config"]["episodes"]:
        cells = []
        for m in MODES:
            xs = [r for run in runs if run["mode"] == m for r in run["rows"] if r["episode"] == e["id"]]
            ok = sum(r["success"] for r in xs)
            st = sum(r["steps"] for r in xs) / max(1, len(xs))
            fl = sum(r["failures"] for r in xs) / max(1, len(xs))
            cells.append(f"{ok}/{len(xs)} 成功 · 平均 {st:.0f} 步 · {fl:.0f} 次失败")
        lines.append(f"| {e['id']} | {e['scenario']} | " + " | ".join(cells) + " |")
    lines += ["", "## 接受的补丁（按模式与类型汇总：正确 / 全部；未判定的计为错误）", "",
              "| 模式 | " + " | ".join(["新谓词", "能力例外", "加前提", "删前提", "效果修改"]) + " |", "|---|" + "---|" * 5]
    kinds = ["invent", "exception", "add_pre", "rm_pre", "eff"]
    for m in MODES:
        pt = [p for run in runs if run["mode"] == m for r in run["rows"] for p in r["patches"]]
        cell = lambda k: [p for p in pt if (p["kind"] in ("add_eff", "rm_eff") if k == "eff" else p["kind"] == k)]
        lines.append(f"| {MZ[m]} | " + " | ".join(f"{sum(1 for p in cell(k) if p['correct'])} / {len(cell(k))}" for k in kinds) + " |")
    lines += ["", "## 门控模式结束时的知识库增量", ""]
    for run in runs:
        if run["mode"] == "gated":
            lines.append(f"- 种子 {run['seed']}：新谓词 {[i['axiom'] for i in run['kb_end']['invented']]}；"
                         f"学到的事实 {run['kb_end']['learned_facts']}；修订的前提 {run['kb_end']['repair_pre']}")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":  # pragma: no cover
    kw = {k: int(v) for k, v in (a.split("=") for a in sys.argv[1:])}
    o = experiment(**kw)
    print(report(o))
