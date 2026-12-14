"""Gated acquisition of missing static facts on LIBERO-PRO's Goal-Task (docs/libero-pro-plan.md §8).

The hand-written prior lacks facts the perturbed tasks need ("the wine bottle fits in the bowl", "the plate is
graspable"): with it 70% of the episodes have no plan. Instead of replacing it by a permissive type-level prior,
S2 starts from the strict prior and treats every type-level fact it lacks as a *hypothesis*:

  plan with the known facts; if there is no plan, plan optimistically with the open hypotheses as well;
  execute; a step that relied on hypotheses either does what the model predicts (→ accept them) or not.

What makes acceptance hard is the actuator: a skill may do nothing for reasons unrelated to the fact (noise,
injected here as a no-op with probability 1 - p). The acceptance rules compared:

  strict   no learning (the hand-written prior only)
  generic  the permissive type-level prior, never revised (accepts everything up front)
  naive    accept on the first success, refute on the first failure
  gated    accept on the first success (a no-op cannot produce the predicted effect, so a success is conclusive);
           refute only after M consecutive failures *in the same symbolic state*, M the smallest with eps^M <= ALPHA,
           where eps is the actuator's failure rate *estimated online* from the steps that relied on known facts
           only (their failures cannot be the fact's fault). Not told p: the injected no-ops and the skills' own
           physical failures both enter eps (DESIGN §8.2: evidence asymmetry).

Facts are carried across the 50 episodes of a task (one learner per task and rule), so a wrong refutation costs
every later episode. Success is LIBERO's checker; the upper-bound caveats of libero_pro apply (goal from BDDL,
simulator poses).

  python -m swm.libero_pro_learn run n=50 p=1.0,0.8
"""
from __future__ import annotations

import json
import math
import os
import random
import sys
import time
from typing import Dict, List, Optional, Set, Tuple

from .libero_pro import MAX_STEPS, SKILLS, WAIT_STEPS, _drawers_explicit, load_init, tasks

RULES = ("strict", "generic", "naive", "gated")
# acceptance rules from the literature and ablations of `gated` (docs §10):
#   count           Pasula / LOFT-style frequency absorption: after N_MIN trials of a fact (in any state) keep it iff its
#                   success rate >= TAU; revisable either way while it is still being tried
#   gated_anystate  gated without "in the same symbolic state": M consecutive failures anywhere
#   gated_m3        gated with a fixed M = 3 instead of M from the estimated noise
# `naive` is the deterministic-world rule of OLAM-style online action-model learning (one failure refutes); we
# follow its acceptance logic, not its code.
LEARNING = ("naive", "gated", "count", "gated_anystate", "gated_m3")
N_MIN, TAU = 3, 0.5
ALPHA = 0.01
M_MAX = 5           # eps > 0.4 would ask for more; a skill that fails that often is unusable anyway, and failures that
                    # leave the state unchanged for a hidden reason (a plate leaning on the bowl cannot be picked) look
                    # exactly like noise and inflate eps (the noise-vs-hidden-variable confound, docs §8)


def facts_of(a: str, args) -> List[tuple]:
    """The static facts a step's preconditions name (the only ones the strict prior can be missing)."""
    if a.startswith("pick"):
        return [("graspable", args[1])]
    if a in ("place_on", "place_in"):
        return [("can_place", args[1], args[2])]
    return []


class Learner:
    def __init__(self, rule: str, p: float):
        from .libero_scene import statics
        self.rule = rule
        self.strict = statics(pro=True, prior="strict")
        self.hyps = statics(pro=True, prior="generic") - self.strict          # what the type level suggests
        self.known: Set[tuple] = set()
        self.refuted: Set[tuple] = set()
        self.fails: Dict[tuple, Tuple[frozenset, int]] = {}
        self.base_steps, self.base_fails = 0, 0         # steps relying on known facts only → actuator noise
        self.counts: Dict[tuple, Tuple[int, int]] = {}  # count rule: fact -> (successes, trials)
        self.events: List[dict] = []

    @property
    def eps(self) -> float:
        return (self.base_fails + 1) / (self.base_steps + 2)                    # Laplace: never 0 or 1

    @property
    def m(self) -> int:
        return min(M_MAX, max(1, math.ceil(math.log(ALPHA) / math.log(self.eps))))

    def facts(self, optimistic: bool) -> set:
        if self.rule == "generic":
            return self.strict | self.hyps
        base = self.strict | self.known
        if optimistic and self.rule in LEARNING:
            return base | (self.hyps - self.known - self.refuted)
        return base

    def outcome(self, used: List[tuple], ok: bool, state: frozenset, episode: int) -> None:
        if not used:
            self.base_steps += 1
            self.base_fails += not ok
            return
        if self.rule not in LEARNING:
            return
        if self.rule == "count":
            for f in used:
                s, n = self.counts.get(f, (0, 0))
                s, n = s + ok, n + 1
                self.counts[f] = (s, n)
                if n >= N_MIN:
                    if s / n >= TAU:
                        if f not in self.known:
                            self.known.add(f)
                            self.events.append({"ep": episode, "accept": list(f), "rate": [s, n]})
                    else:
                        self.known.discard(f)
                        self.refuted.add(f)
                        self.events.append({"ep": episode, "refute": list(f), "rate": [s, n]})
            return
        for f in used:
            if ok:
                self.known.add(f)
                self.fails.pop(f, None)
                self.events.append({"ep": episode, "accept": list(f)})
                continue
            last, n = self.fails.get(f, (None, 0))
            n = n + 1 if (self.rule in ("naive", "gated_anystate") or last == state) else 1
            self.fails[f] = (state, n)
            need = 1 if self.rule == "naive" else 3 if self.rule == "gated_m3" else self.m
            if n >= need:
                self.refuted.add(f)
                self.events.append({"ep": episode, "refute": list(f), "after": n, "eps": round(self.eps, 3)})


def run_episode(task: dict, i: int, learner: Learner, p: float, world, inits, budget: int = 12,
                rng: Optional[random.Random] = None, seed: int = 0) -> dict:
    from .libero_scene import PRO_OBJECTS
    from .longhorizon import Planner
    from .prior_domain import PriorDomain
    from .repair import satisfied
    rng = rng or random.Random(f"{task['name']}-{i}-{p}" + (f"-{seed}" if seed else ""))
    t0 = time.time()
    world.reset(0, init=inits[i])
    kb = PriorDomain()
    plan_fn = Planner(kb, PRO_OBJECTS)
    goal = task["goal"]

    def observe(optimistic: bool):
        world.static_facts = learner.facts(optimistic)
        return kb.derive(_drawers_explicit(world), PRO_OBJECTS)

    opt = False                                 # which static facts the current state (and plan) was built with

    def plan_from():
        nonlocal opt
        opt = False
        s = observe(False)
        pl = plan_fn(s, goal)
        if pl is None:
            opt = True
            s = observe(True)
            pl = plan_fn(s, goal)
        return s, pl

    s, plan = plan_from()
    no_plan0 = plan is None
    steps = replans = 0
    control_at_success = None
    log = []
    fails: Dict[tuple, int] = {}                # (action, args, state) -> consecutive failures (libero_eval's guard)
    stuck = False
    while plan is not None and steps < budget:
        if satisfied(s, goal):
            break
        if not plan:
            s, plan = plan_from()
            replans += 1
            continue
        a, args = plan.pop(0)
        pred = kb.step(s, a, args, PRO_OBJECTS)
        # count keeps tallying a fact after accepting it (its acceptance stays revisable); the others stop
        used = [f for f in facts_of(a, args)
                if f not in learner.strict and (learner.rule == "count" or f not in learner.known)]
        noop = rng.random() >= p
        if noop:                                # the injected actuator failure: nothing happens
            world.settle(10, 1.0 if any(world.grasping(x) for x in world.movable) else -1.0)
        else:
            world.execute(a, args)
        steps += 1
        post = observe(opt)                     # same static facts as the prediction (they are part of the state)
        ok = pred is not None and post.relations == pred.relations
        k = (a, tuple(args), s.relations)
        fails[k] = 0 if ok else fails.get(k, 0) + 1
        learner.outcome(used, ok, s.relations, i)
        log.append({"a": a, "args": list(args), "ok": ok, "noop": noop, "used": [list(f) for f in used],
                    "control": world.steps})
        if control_at_success is None and (satisfied(post, goal) if task.get("judge") == "symbolic"
                                           else world.wrapper.check_success()):
            control_at_success = world.steps
        if fails[k] >= 3:                       # the same step failing the same way three times: give up
            stuck = True
            break
        if not ok:
            s, plan = plan_from()
            replans += 1
        else:
            s = post
    # LIBERO's checker on the task's BDDL; tasks of our own (same scene, goal not in the BDDL) are judged with
    # LIBERO's predicates through observe() instead
    judge = (lambda: satisfied(observe(False), goal)) if task.get("judge") == "symbolic" \
        else (lambda: bool(world.wrapper.check_success()))
    success = judge()
    if success and control_at_success is None:
        control_at_success = world.steps
    return {"task": task["name"], "language": task["language"], "i": i, "rule": learner.rule, "p": p,
            "success": success, "no_plan": no_plan0 and plan is None, "stuck": stuck, "steps": steps,
            "replans": replans,
            "control_steps": world.steps,
            "within_limit": success and control_at_success <= MAX_STEPS + WAIT_STEPS,
            "known": sorted(map(list, learner.known)), "refuted": sorted(map(list, learner.refuted)),
            "seconds": round(time.time() - t0, 1), "log": log}


LIBERO_GOAL = os.path.expanduser("~/src/LIBERO/libero/libero")


def extra_tasks() -> List[dict]:
    """Tasks of our own in the same scene (LIBERO's original goal-suite BDDL and init states; judged with LIBERO's
    predicates on our goal), chosen by probing the 21 can_place hypotheses with our skills (5 inits each,
    2026-12-04): two are false (the bowl does not stay on the rack, the plate does not go into the bowl: 0/5),
    one is possible but unreliable (the plate on the rack: 3/5)."""
    from .libero_pro import DATA
    out = []
    for x, rel, d in (("bowl", "on", "rack"), ("plate", "in", "bowl"), ("plate", "on", "rack")):
        out.append({"kind": "extra", "name": f"put_the_{x}_{rel}_the_{d}", "language": f"put the {x} {rel} the {d}",
                    "goal": [(rel, x, d)], "judge": "symbolic",
                    "bddl": f"{LIBERO_GOAL}/bddl_files/libero_goal/put_the_bowl_on_the_plate.bddl",
                    "init": os.path.join(DATA, "init_files", "libero_goal", "put_the_bowl_on_the_plate.pruned_init")})
    return out


def _job(args):
    task, n, rule, p = args[:4]
    seed = args[4] if len(args) > 4 else 0
    from .libero_world import LiberoWorld
    inits = load_init(task["init"])
    LiberoWorld.PROFILE = SKILLS
    world = LiberoWorld(bddl_path=task["bddl"], pro=True, init=inits[0])
    learner = Learner(rule, p)
    out = []
    for i in range(n):
        try:
            out.append(run_episode(task, i, learner, p, world, inits, seed=seed))
        except Exception as e:
            out.append({"task": task["name"], "i": i, "rule": rule, "p": p, "success": False, "error": repr(e)})
    return {"task": task["name"], "kind": task.get("kind", "task"), "rule": rule, "p": p, "seed": seed,
            "m": learner.m, "eps": round(learner.eps, 4), "rows": out, "events": learner.events,
            "known": sorted(map(list, learner.known)), "refuted": sorted(map(list, learner.refuted))}


def experiment(n: int = 50, ps=(1.0, 0.8), rules=RULES, procs: int = 8, kind: str = "task",
               out: str = "docs/libero/libero-pro-learn-v0.json") -> dict:
    from multiprocessing import Pool
    jobs = [(t, n, r, p) for p in ps for r in rules for t in tasks(kind)]
    t0 = time.time()
    res = []
    with Pool(procs) as pool:
        for r in pool.imap_unordered(_job, jobs):
            res.append(r)
            print(f"{len(res)}/{len(jobs)} jobs ({r['task']} {r['rule']} p={r['p']}), {time.time() - t0:.0f}s",
                  flush=True)
    summary = []
    for p in ps:
        for rule in rules:
            rows = [x for j in res if j["rule"] == rule and j["p"] == p for x in j["rows"]]
            k = len(rows)
            summary.append({"p": p, "rule": rule, "n": k,
                            "success": sum(r["success"] for r in rows) / max(k, 1),
                            "within_limit": sum(bool(r.get("within_limit")) for r in rows) / max(k, 1),
                            "accepted": sum(len(j["known"]) for j in res if j["rule"] == rule and j["p"] == p),
                            "refuted": sum(len(j["refuted"]) for j in res if j["rule"] == rule and j["p"] == p)})
    d = {"config": {"n": n, "ps": list(ps), "rules": list(rules), "kind": kind, "alpha": ALPHA, "skills": SKILLS,
                    "protocol": "upper bound: goal from BDDL, simulator poses; noise = injected no-op w.p. 1-p"},
         "summary": summary, "jobs": res, "seconds": round(time.time() - t0)}
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(d, open(out, "w"), indent=1)
    for s in summary:
        print(f"p={s['p']} {s['rule']:8s} success={s['success']:.2f} within={s['within_limit']:.2f} "
              f"accepted={s['accepted']} refuted={s['refuted']}")
    return d


def experiment2(n: int = 20, ps=(1.0, 0.9, 0.8, 0.7), seeds=(1, 2, 3), rules=RULES, procs: int = 8,
                out: str = "docs/libero/libero-pro-learn-v1.json") -> dict:
    """Noise sweep with seeds, Goal-Task plus the false / unreliable hypotheses of extra_tasks()."""
    from multiprocessing import Pool
    ts = tasks("task") + extra_tasks()
    jobs = [(t, n, r, p, s) for p in ps for s in (seeds if p < 1.0 else seeds[:1]) for r in rules for t in ts]
    t0 = time.time()
    res = []
    with Pool(procs) as pool:
        for r in pool.imap_unordered(_job, jobs):
            res.append(r)
            if len(res) % 10 == 0:
                print(f"{len(res)}/{len(jobs)} jobs, {time.time() - t0:.0f}s", flush=True)
    d = {"config": {"n": n, "ps": list(ps), "seeds": list(seeds), "rules": list(rules), "alpha": ALPHA,
                    "skills": SKILLS, "extra": [t["name"] for t in extra_tasks()],
                    "protocol": "upper bound: goal from BDDL (extra: our goal, LIBERO predicates), simulator poses; "
                                "noise = injected no-op w.p. 1-p; learner per (task, rule, p, seed)"},
         "jobs": res, "seconds": round(time.time() - t0)}
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(d, open(out, "w"), indent=1)
    return d


if __name__ == "__main__":
    kw = dict(a.split("=", 1) for a in sys.argv[2:])
    if sys.argv[1] == "run":
        experiment(n=int(kw.get("n", 50)), ps=tuple(float(x) for x in kw.get("p", "1.0,0.8").split(",")),
                   rules=tuple(kw.get("rules", ",".join(RULES)).split(",")), procs=int(kw.get("procs", 8)),
                   kind=kw.get("kind", "task"), out=kw.get("out", "docs/libero/libero-pro-learn-v0.json"))
    elif sys.argv[1] == "sweep":
        experiment2(n=int(kw.get("n", 20)), procs=int(kw.get("procs", 8)),
                    rules=tuple(kw.get("rules", ",".join(RULES)).split(",")),
                    out=kw.get("out", "docs/libero/libero-pro-learn-v1.json"))


# ground truth for the hypotheses with our skills (probe of 2026-12-04, 5 official inits each, docs §8)
FALSE_FACTS = {("can_place", "bowl", "rack"), ("can_place", "plate", "bowl")}
TRUE_FACTS = {("graspable", "plate")} | {("can_place",) + f for f in (
    ("cheese", "stove_front"), ("cheese", "rack"), ("cheese", "stove"), ("bowl", "stove_front"), ("plate", "cabinet_top"),
    ("plate", "table"), ("plate", "bottom_drawer"), ("plate", "stove"), ("plate", "stove_front"), ("plate", "rack"),
    ("wine", "bowl"), ("wine", "stove"), ("wine", "plate"), ("wine", "stove_front"), ("wine", "bottom_drawer"),
    ("wine", "top_drawer"))}


def summarize2(path: str = "docs/libero/libero-pro-learn-v1.json") -> List[dict]:
    """Per (rule, p): Goal-Task success (mean and range over seeds), steps wasted per episode on the infeasible
    tasks, success on the unreliable one, wrong refutations (a true fact refuted) and false acceptances."""
    d = json.load(open(path))
    extra = d["config"]["extra"]
    infeasible, unreliable = extra[:2], extra[2]
    out = []
    for p in d["config"]["ps"]:
        for rule in d["config"]["rules"]:
            js = [j for j in d["jobs"] if j["rule"] == rule and j["p"] == p]
            seeds = sorted({j["seed"] for j in js})
            per_seed = []
            for s in seeds:
                rows = [r for j in js if j["seed"] == s and j["task"] not in extra for r in j["rows"]]
                per_seed.append(sum(bool(r.get("within_limit")) for r in rows) / max(len(rows), 1))
            inf = [r for j in js if j["task"] in infeasible for r in j["rows"]]
            unr = [r for j in js if j["task"] == unreliable for r in j["rows"]]
            refuted = [tuple(f) for j in js for f in j["refuted"]]
            known = [tuple(f) for j in js for f in j["known"]]
            out.append({"p": p, "rule": rule, "seeds": len(seeds),
                        "task_within": sum(per_seed) / len(per_seed), "task_range": [min(per_seed), max(per_seed)],
                        "infeasible_steps": sum(r.get("steps", 0) for r in inf) / max(len(inf), 1),
                        "infeasible_late_steps": sum(r.get("steps", 0) for r in inf if r["i"] >= 10) /
                        max(sum(1 for r in inf if r["i"] >= 10), 1),
                        "unreliable_success": sum(r["success"] for r in unr) / max(len(unr), 1),
                        "wrong_refutations": sum(f in TRUE_FACTS for f in refuted),
                        "false_refuted": sum(f in FALSE_FACTS for f in refuted),
                        "false_accepted": sum(f in FALSE_FACTS for f in known), "jobs": len(js)})
    return out
