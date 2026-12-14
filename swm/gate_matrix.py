"""Acceptance-rule matrix (DESIGN §10.2 #10; plan: docs/gate-matrix/plan.md, pre-registered 2026-12-10).

Rebuild of the lost 2026-12-08 matrix (4 rules x 4 scenarios x eps x hidden-variable) plus the symbol-side
experiment registered in §8.7: a fake-intervention control (port of gate3/A2) that gates patch acceptance on the
candidate intervention significantly beating a sham that only moves the hand — blocking the confound where an
intervention succeeds because it re-drew a hidden per-hand pose, not because the candidate is true.

Symbol world only: no GPU, no LIBERO, no network. Worlds and agents are rebuilt per run from the seed, so the
matrix is exactly reproducible from this file + swm/repair.py + swm/prior_domain.py.

    .venv/Scripts/python -m swm.gate_matrix runs=10            # pilot: 10 seeds per cell
    .venv/Scripts/python -m swm.gate_matrix                   # full matrix (seeds 0-99)
"""
from __future__ import annotations

import json
import math
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Optional, Sequence, Tuple

from .gate3 import fisher_greater
from .prior_domain import Act, PriorDomain
from .repair import (SCENARIOS, Agent, Patch, World, _fmt_lit, bfs_plan, satisfied)

RULES = ("naive", "olam", "loft", "gated", "gated_fi")
EPSILONS = (0.1, 0.2, 0.3)
HIDDENS = ("none", "pose")
ALPHA_FI = 0.01          # plan.md §4 (same as gate3 ALPHA)
MIN_EVIDENCE = 4         # plan.md §4: accept only with >= 4 pooled encounters
STICK = 0.7              # hidden chain: P(pose stays) per execution involving the hand
P_BAD = 0.3              # hidden chain: P(bad) on re-draw
# plan.md §2: sensitive actions fail while the acting hand's hidden pose is bad, preconditions notwithstanding
SENSITIVE = {"control": {"open"}, "F1_interlock": {"open"}, "F2_unscrew": {"unscrew"},
             "F3_press": {"press_on", "press_off"}}


# ============================================================================== hidden-variable world

class HiddenWorld(World):
    """Each hand has an invisible pose v_h in {ok, bad}. Sensitive actions fail while v_h is bad even with all
    world preconditions satisfied; other actions behave like the plain World. The chain steps on every execution
    involving the hand (moving the arm can change the pose), so retries in one state are correlated and an
    intervention that moves the hand re-draws the pose — the confound the fake-intervention control must block."""

    def __init__(self, dom: PriorDomain, objects: Dict[str, str], eps: float, rng: random.Random,
                 sensitive: Sequence[str], stick: float = STICK, p_bad: float = P_BAD):
        super().__init__(dom, objects, eps, rng)
        self.sensitive = set(sensitive)
        self.stick, self.p_bad = stick, p_bad
        self.hidden = {h: (rng.random() < p_bad) for h, t in objects.items() if t == "hand"}

    def _hand(self, action: str, args: Sequence[str]) -> Optional[str]:
        for a, (_, t) in zip(args, self.dom.action(action).params):
            if t == "hand":
                return a
        return None

    def execute(self, s, action: str, args: Sequence[str]):
        hand = self._hand(action, args)
        if hand is not None and self.rng.random() >= self.stick:
            self.hidden[hand] = self.rng.random() < self.p_bad
        r = self.dom.action(action).rule()
        d = self.dom.derive(s, self.objects)
        if r.violated_pre(d, args):
            return d, False
        if action in self.sensitive and hand is not None and self.hidden[hand]:
            return d, False                                     # hidden-variable failure, preconditions satisfied
        if self.rng.random() < self.eps:
            return d, False
        return self.dom.derive(r.apply(d, args), self.objects), True


def add_noop(dom: PriorDomain) -> None:
    """The sham action for the fake-intervention control: always applicable, no symbol effect (the world state is
    unchanged), but it involves the hand, so it steps the hidden chain exactly like a real intervention. Present
    in BOTH domains, so kb_diff is unaffected. skill="retract" keeps planner costs uniform."""
    if not any(a.name == "move" for a in dom.actions):
        dom.actions.append(Act("move", "retract", [("?h", "hand")], [], [],
                               note="假干预对照：只动手、不改符号事实"))
        dom.invalidate()


# ============================================================================== acceptance-rule adapters

class OlamAgent(Agent):
    """OLAM-style: assumes execution is deterministic. First failure with a candidate -> plan do(c), execute it,
    retry the action ONCE; success accepts the patch, failure moves to the next candidate. Effect patches and
    no-plan relaxations are immediate (inherited naive behaviour)."""

    def __init__(self, kb, objects, **kw):
        super().__init__(kb, objects, mode="naive", **kw)

    def _on_failure(self, world, s, a, args, budget):
        act = self.kb.action(a)
        params = [p for p, _ in act.params]
        for c in self.candidates(act, args, s):
            plan = self._intervention_plan(act, args, params, c, s)
            if plan is None:
                continue
            s_i = s
            self.phase = f"intervene:{_fmt_lit(c)}"
            ok = True
            for b, bargs in plan:
                pred = self.kb.step(s_i, b, bargs, self.objects)
                s_n, ok = self._exec(world, s_i, b, bargs)
                self.exp_steps += 1
                if not ok or pred is None or s_n.relations != pred.relations:
                    return s_n
                s_i = s_n
            self.phase = f"test:{_fmt_lit(c)}"
            s_r, ok = self._exec(world, s_i, a, args)
            self.exp_steps += 1
            if ok:
                self._patch("add_pre", act, "pre", c, "OLAM 式：do(c) 后单次重试成功即接受（无噪声模型）")
                self.phase = "plan"
                return s_r
            s = s_i                                    # contrast baseline, like the gated flow
        return s


class LoftAgent(Agent):
    """LOFT-style: task-internal frequencies. A (action, args) key that has been tried >= 3 times this episode
    with success rate < 0.5 accepts the first contrastive candidate (no test). Effect patches: >= 3 consistent
    observations, 0 contradictions (k_eff = 3). No-plan relaxations: the same relaxation must block planning >= 3
    times this episode before the precondition is removed."""

    def __init__(self, kb, objects, **kw):
        super().__init__(kb, objects, mode="naive", k_eff=3, **kw)
        self._loft: Dict = {}

    def run_episode(self, world, init, goal, budget=40):
        self._loft = {}
        return super().run_episode(world, init, goal, budget)

    def _exec(self, world, s, a, args):
        s2, ok = super()._exec(world, s, a, args)
        key = (a, tuple(args))
        n, fails = self._loft.get(key, (0, 0))
        self._loft[key] = (n + 1, fails + (not ok))
        return s2, ok

    def _on_failure(self, world, s, a, args, budget):
        act = self.kb.action(a)
        key = (a, tuple(args))
        n, fails = self._loft.get(key, (0, 0))
        if n >= 3 and (n - fails) / n < 0.5:
            cands = self.candidates(act, args, s)
            if cands:
                self._patch("add_pre", act, "pre", cands[0], "LOFT 式：任务内 >=3 次且成功率 < 0.5 即接受")
        return s

    def _on_no_plan(self, world, s, goal, explored, budget):
        self._loft["#noplan"] = self._loft.get("#noplan", 0) + 1
        if self._loft["#noplan"] >= 3:
            ranked = self.relaxations(s, goal, explored)
            if ranked:
                _, _, an, lit, _, _ = ranked[0]
                self._patch("rm_pre", self.kb.action(an), "pre", lit, "LOFT 式：同一无解条件 >=3 次即删前提")
                return s
        return None


class FakeIntervention:
    """Pooled per (action, args) across the whole run, mirroring gate3's Pool: the candidate intervention must
    significantly beat the sham. real() is called at every do(c) retry (hook in repair._on_failure); check() runs
    the sham — k move() steps (same hand movement as the intervention, no symbol change) then the same retry —
    and requires a one-sided Fisher exact p <= alpha with >= MIN_EVIDENCE pooled encounters."""

    def __init__(self, alpha: float = ALPHA_FI, min_evidence: int = MIN_EVIDENCE, pool_by: str = "grounding"):
        self.pool: Dict[tuple, List[int]] = {}
        self.alpha, self.min_evidence, self.pool_by = alpha, min_evidence, pool_by

    def _key(self, a, args) -> tuple:
        return (a,) if self.pool_by == "action" else (a, tuple(args))   # v1.2: pool across left/right hands

    def real(self, a, args, ok):
        e = self.pool.setdefault(self._key(a, args), [0, 0, 0, 0])   # real_ok, real_n, sham_ok, sham_n
        e[0] += bool(ok)
        e[1] += 1

    def check(self, agent, a, args, s, world, k: int, budget: int):
        act = agent.kb.action(a)
        hand = next((x for x, (_, t) in zip(args, act.params) if t == "hand"), None)
        s_i = s
        if hand is not None:
            agent.phase = "fi:sham"
            for _ in range(max(1, k)):
                if agent.steps >= budget:
                    break
                s_i, _ = agent._exec(world, s_i, "move", (hand,))
                agent.exp_steps += 1
        e = self.pool.setdefault(self._key(a, args), [0, 0, 0, 0])     # real_ok, real_n, sham_ok, sham_n
        ok = False
        agent.phase = "fi:test"
        for _ in range(2):
            if agent.steps >= budget:
                break
            s_i, ok = agent._exec(world, s_i, a, args)
            agent.exp_steps += 1
            e[2] += bool(ok)                            # per attempt, like gate3's funnel[:1] / interv[:2]
            e[3] += 1
            if ok:
                break
        ro, rn, so, sn = e
        if rn + sn < self.min_evidence:
            return False, s_i
        return fisher_greater((ro, rn), (so, sn)) <= self.alpha, s_i


class GatedFIAgent(Agent):
    """gated (repair.py, unchanged protocol) + the fake-intervention control: a confirmed replication only
    becomes a patch if the pooled do(c) evidence significantly beats the sham (plan.md §4)."""

    def __init__(self, kb, objects, **kw):
        super().__init__(kb, objects, mode="gated", **kw)
        self.evidence = FakeIntervention()


class GatedFITAgent(Agent):
    """v1.2 (plan.md §7): identical to GatedFIAgent except the evidence pool is keyed by action alone
    (left/right hands share evidence, mirroring A2's per-task pooling)."""

    def __init__(self, kb, objects, **kw):
        super().__init__(kb, objects, mode="gated", **kw)
        self.evidence = FakeIntervention(pool_by="action")


AGENTS = {"naive": lambda kb, objs, **kw: Agent(kb, objs, mode="naive", **kw),
          "olam": OlamAgent, "loft": LoftAgent,
          "gated": lambda kb, objs, **kw: Agent(kb, objs, mode="gated", **kw),
          "gated_fi": GatedFIAgent, "gated_fi_t": GatedFITAgent}


# ============================================================================== one run

def _thrash(patches: List[dict]) -> int:
    seen: Dict[tuple, int] = {}
    for p in patches:
        k = (p["action"], p["part"], tuple(p["lit"]))
        seen[k] = seen.get(k, 0) + 1
    return sum(c - 1 for c in seen.values() if c > 1)


def run_once(scenario: str, rule: str, eps: float, hidden: str, seed: int,
             episodes: int = 25, budget: int = 40, eps_bound: float = 0.2) -> dict:
    _, scene, fault = SCENARIOS[scenario]
    objs, sample = scene()
    kb, truth = PriorDomain("generic"), PriorDomain("generic")
    if fault:
        fault(truth)
        truth.invalidate()
    if rule in ("gated_fi", "gated_fi_t"):
        add_noop(kb)
        add_noop(truth)
    rng = random.Random(seed)
    if hidden == "pose":
        world = HiddenWorld(truth, objs, eps, random.Random(seed + 1000), SENSITIVE[scenario])
    else:
        world = World(truth, objs, eps, random.Random(seed + 1000))
    agent = AGENTS[rule](kb, objs, truth=truth, eps_bound=eps_bound)
    results = []
    for _ in range(episodes):
        while True:                     # tasks solvable in the true world, not yet satisfied
            init, goal = sample(rng)
            if not satisfied(truth.derive(init, objs), goal) and bfs_plan(truth, objs, init, goal)[0] is not None:
                break
        results.append(agent.run_episode(world, init, goal, budget))
    patches = [p.to_json() for p in agent.patches]
    wrong = [p for p in patches if p["correct"] is False]
    last_fix = max((p["episode"] for p in patches if p["correct"]), default=None)
    return {"scenario": scenario, "rule": rule, "eps": eps, "hidden": hidden, "seed": seed,
            "wrong_accept": bool(wrong), "n_patches": len(patches), "n_wrong": len(wrong),
            "accepted_correct": sum(1 for p in patches if p["correct"]),
            "goals": sum(r.success for r in results), "episodes": episodes,
            "steps": sum(r.steps for r in results), "exp_steps": sum(r.experiment_steps for r in results),
            "unexplained": sum(1 for r in results if r.outcome == "unexplained"),
            "thrash": _thrash(patches), "last_fix_episode": last_fix,
            "fixed": len(kb_diff_(kb, truth)) == 0}


def kb_diff_(kb: PriorDomain, truth: PriorDomain) -> list:
    from .repair import kb_diff
    return kb_diff(kb, truth)


# ============================================================================== matrix

def matrix_tasks(seeds: int, rules: Sequence[str] = RULES, scenarios: Sequence[str] = None,
                 hiddens: Sequence[str] = HIDDENS, epsilons: Sequence[float] = EPSILONS) -> List[tuple]:
    scen = list(scenarios) if scenarios else list(SCENARIOS)
    return [(sc, r, e, h, s)
            for sc in scen for r in rules for e in epsilons for h in hiddens
            for s in range(seeds)]


def summarize(rows: List[dict]) -> List[dict]:
    out = {}
    for r in rows:
        key = (r["scenario"], r["rule"], r["eps"], r["hidden"])
        c = out.setdefault(key, {"runs": 0, "wrong_runs": 0, "goals": 0, "episodes": 0, "thrash": 0,
                                 "steps": [], "fixed": 0, "unexplained": 0})
        c["runs"] += 1
        c["wrong_runs"] += r["wrong_accept"]
        c["goals"] += r["goals"]
        c["episodes"] += r["episodes"]
        c["thrash"] += r["thrash"]
        c["fixed"] += r["fixed"]
        c["unexplained"] += r["unexplained"]
        c["steps"].append(r["steps"])
    rows_out = []
    for (sc, r, e, h), c in sorted(out.items()):
        ss = sorted(c["steps"])
        med = ss[len(ss) // 2] if ss else 0
        rows_out.append({"scenario": sc, "rule": r, "eps": e, "hidden": h, "runs": c["runs"],
                         "wrong_runs": c["wrong_runs"], "wrong_ub95": _wilson_ub(c["wrong_runs"], c["runs"]),
                         "success": round(c["goals"] / max(1, c["episodes"]), 3),
                         "fixed_rate": round(c["fixed"] / max(1, c["runs"]), 3),
                         "thrash": c["thrash"], "unexplained": c["unexplained"], "steps_median": med})
    return rows_out


def _wilson_ub(k: int, n: int, z: float = 1.96) -> float:
    if n == 0:
        return 0.0
    p = k / n
    d = 1 + z * z / n
    return min(1.0, (p + z * z / (2 * n) + z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / d)


def report_html(cells: List[dict], cfg: dict) -> str:
    rules = list(RULES)
    scen = list(SCENARIOS)
    head = """<style>table{border-collapse:collapse}td,th{border:1px solid #999;padding:3px 8px;text-align:right}
th{background:#eee}td.bad{background:#f8d7da}td.good{background:#d4edda}td.mid{background:#fff3cd}</style>"""
    body = [f"<h1>接受规则对照矩阵（重建 + 假干预对照）</h1>",
            f"<p>方案：<a href='plan.md'>plan.md</a>（预注册）。配置：{cfg}</p>"]
    for h in HIDDENS:
        body.append(f"<h2>hidden = {h}</h2>")
        for sc in scen:
            body.append(f"<h3>{sc} — {SCENARIOS[sc][0]}</h3><table><tr><th>eps</th>" +
                        "".join(f"<th>{r}<br>错接受/运行<br>修好率·步数中位</th>" for r in rules) + "</tr>")
            for e in EPSILONS:
                tds = []
                for r in rules:
                    c = next((x for x in cells if x["scenario"] == sc and x["rule"] == r
                              and x["eps"] == e and x["hidden"] == h), None)
                    if c is None:
                        tds.append("<td>—</td>")
                        continue
                    cls = "good" if c["wrong_runs"] == 0 else ("bad" if c["wrong_runs"] > 10 else "mid")
                    tds.append(f"<td class='{cls}'>{c['wrong_runs']}/{c['runs']} (95%上界 {c['wrong_ub95']:.3f})"
                               f"<br>{c['fixed_rate']:.2f} · {c['steps_median']}</td>")
                body.append(f"<tr><td>{e}</td>" + "".join(tds) + "</tr>")
            body.append("</table>")
    body.append("<p>判据：J1/J2/J3 见 plan.md §5。错接受 = 一次运行至少接受 1 个错误补丁（相对世界真值）。</p>")
    return ("<!doctype html><html><head><meta charset='utf-8'>"
            "<title>接受规则对照矩阵</title>" + head + "</head><body>" + "\n".join(body) + "</body></html>")


def main(argv: Optional[List[str]] = None) -> int:
    argv = argv if argv is not None else sys.argv[1:]
    runs = 100
    workers = max(1, (os.cpu_count() or 2) - 2)
    outdir = "docs/gate-matrix"
    kw = {}
    for a in argv:
        if a.startswith("runs="):
            runs = int(a.split("=", 1)[1])
        elif a.startswith("workers="):
            workers = int(a.split("=", 1)[1])
        elif a.startswith("out="):
            outdir = a.split("=", 1)[1]
        elif a.startswith("rules="):
            kw["rules"] = tuple(a.split("=", 1)[1].split(","))
        elif a.startswith("scenarios="):
            kw["scenarios"] = tuple(a.split("=", 1)[1].split(","))
        elif a.startswith("hiddens="):
            kw["hiddens"] = tuple(a.split("=", 1)[1].split(","))
    os.makedirs(outdir, exist_ok=True)
    tasks = matrix_tasks(runs, **kw)
    rows: List[dict] = []
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, row in enumerate(ex.map(_run_one_top, tasks, chunksize=8)):
            rows.append(row)
            if (i + 1) % 200 == 0:
                print(f"{i + 1}/{len(tasks)} runs, {time.time() - t0:.0f}s", flush=True)
                _checkpoint(rows, outdir, runs)
    _checkpoint(rows, outdir, runs)
    print(f"done: {len(tasks)} runs in {time.time() - t0:.0f}s -> {outdir}/")
    return 0


def _run_one_top(task) -> dict:
    return run_once(*task)


def _checkpoint(rows: List[dict], outdir: str, runs: int) -> None:
    cells = summarize(rows)
    with open(os.path.join(outdir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump({"config": {"seeds": runs, "rules": list(RULES), "eps": list(EPSILONS),
                              "hidden": list(HIDDENS), "alpha_fi": ALPHA_FI, "min_evidence": MIN_EVIDENCE,
                              "stick": STICK, "p_bad": P_BAD}, "cells": cells, "runs": rows}, f,
                  ensure_ascii=False, indent=1)
    with open(os.path.join(outdir, "gate-matrix.html"), "w", encoding="utf-8") as f:
        f.write(report_html(cells, {"seeds": runs, "rules": RULES, "eps": EPSILONS, "hidden": HIDDENS}))


if __name__ == "__main__":
    raise SystemExit(main())
