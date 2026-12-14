"""Partial order from demonstrations (DESIGN §5.4, L4; scope decision 2026-12-04): can S2 tell the order a task
*needs* from the order a demonstrator happened to use?

Demonstrations are executed in LIBERO physics with our skills (fast profile), from LIBERO-goal's official initial
states, for composite goals whose parts are either independent (cheese into the bowl / wine onto the rack: either
first) or chained (open the drawer, then put the bowl in, then close it). Each independent goal is demonstrated in
both orders. Then, per demonstration, the ordering constraints between its steps (transitive closure) are read off by

  total      the demonstration's own order (every earlier step precedes every later one) — what imitating a
             trajectory learns
  across     a pair is ordered iff all demonstrations of that goal agree on it (swm.pop.order_across_demos)
  causal-k   causal links + threat resolution (swm.pop.build_pop) under rules *induced from k demonstrations*
             (swm.induce: preconditions = intersection over successes, an upper bound with coincidental literals)

and compared with the order the hand-written knowledge base implies (causal links under the true rules, the
reference). Spurious = ordered here but not in the reference; missing = the reverse.

  python -m swm.libero_pop run
"""
from __future__ import annotations

import json
import os
import random
import sys
import time
from typing import Dict, List, Sequence, Tuple

GOALS = {
    "cheese→bowl + wine→rack": [[("in", "cheese", "bowl")], [("on", "wine", "rack")]],
    "wine→cabinet top + plate→stove": [[("on", "wine", "cabinet_top")], [("on", "plate", "stove")]],
    "cheese→stove front + wine→plate": [[("on", "cheese", "stove_front")], [("on", "wine", "plate")]],
    "wine into bottom drawer, shut it": [[("in", "wine", "bottom_drawer"), ("closed", "bottom_drawer")]],
    "cheese into top drawer, shut it": [[("in", "cheese", "top_drawer"), ("closed", "top_drawer")]],
}
STATIC = {"graspable", "surface", "openable", "containable", "hook", "flexible", "cutting_tool", "pressable",
          "turnable", "mates", "controls", "in_reach", "can_place"}
BDDL = os.path.expanduser("~/src/LIBERO/libero/libero/bddl_files/libero_goal/put_the_bowl_on_the_plate.bddl")


def _dynamic(s):
    from .state import SymbolicState
    return SymbolicState(frozenset(a for a in s.relations if a[0] not in STATIC))


def demonstrate(goal_name: str, order: Sequence[int], i: int, world, inits) -> dict:
    """Execute the goal's parts in `order` (each part planned from the state its predecessor left); a demo is clean
    if every step did what the hand-written KB predicts."""
    from .libero_pro import _drawers_explicit
    from .libero_scene import PRO_OBJECTS, statics
    from .longhorizon import Planner
    from .prior_domain import PriorDomain
    from .verify import Transition
    world.reset(0, init=inits[i])
    world.static_facts = statics(pro=True, prior="generic")
    kb = PriorDomain()
    plan_fn = Planner(kb, PRO_OBJECTS)
    observe = lambda: kb.derive(_drawers_explicit(world), PRO_OBJECTS)
    s0 = observe()
    s, steps, trs, clean = s0, [], [], True
    for part in (GOALS[goal_name][k] for k in order):
        plan = plan_fn(s, part) or []
        for a, args in plan:
            pred = kb.step(s, a, args, PRO_OBJECTS)
            world.execute(a, args)
            post = observe()
            ok = pred is not None and post.relations == pred.relations
            trs.append(Transition(_dynamic(s), a, tuple(args), _dynamic(post), ok))
            steps.append((a, tuple(args)))
            clean &= ok
            s = post
            if not ok:
                break
        if not clean:
            break
    goal = [g for part in GOALS[goal_name] for g in part]
    from .repair import satisfied
    return {"goal": goal_name, "order": list(order), "i": i, "init": s0, "steps": steps, "trs": trs,
            "clean": clean and satisfied(s, goal), "goal_atoms": goal}


def blocks(steps, trs) -> List[List[int]]:
    """Split a single-arm demonstration where the hand becomes free again (the skill library's sub-task boundary:
    "put X somewhere", "open / close Y"). Read off the observed states, not from the goal's parts."""
    out, cur = [], []
    for k, t in enumerate(trs):
        cur.append(k)
        if any(a[0] == "hand_free" for a in t.s_next.relations - t.s.relations) or \
                (any(a[0] == "hand_free" for a in t.s.relations) and any(a[0] == "hand_free" for a in t.s_next.relations)):
            out.append(cur)
            cur = []
    if cur:
        out.append(cur)
    return out


def block_order(step, init, steps, bl, goal) -> set:
    """Ordered step pairs when whole sub-tasks may be reordered: (a, b) is ordered iff in every permutation of the
    blocks that is executable under the rules (`step`) and reaches the goal, a's block comes before b's; steps of
    one block keep their order (pick before place)."""
    from itertools import permutations
    from .repair import satisfied
    valid = []
    for perm in permutations(range(len(bl))):
        s = init
        for b in perm:
            for k in bl[b]:
                s = step(s, *steps[k])
                if s is None:
                    break
            if s is None:
                break
        if s is not None and satisfied(s, goal):
            valid.append(perm)
    where = {k: b for b, ks in enumerate(bl) for k in ks}
    pairs = set()
    for a in range(len(steps)):
        for c in range(len(steps)):
            if a == c:
                continue
            if where[a] == where[c]:
                if a < c:
                    pairs.add((a, c))
            elif valid and all(p.index(where[a]) < p.index(where[c]) for p in valid):
                pairs.add((a, c))
    return pairs, len(valid)


def closure_pairs(pop) -> set:
    """Ordered step pairs (i, j), START / GOAL excluded."""
    return {(a, b) for a, b in pop.closure() if 0 <= a < pop.n and 0 <= b < pop.n}


def reference(kb, d) -> set:
    """The order the hand-written KB implies (blocks reorderable under the true rules)."""
    from .libero_scene import PRO_OBJECTS
    return block_order(lambda s, a, args: kb.step(s, a, args, PRO_OBJECTS), d["init"], d["steps"], d["blocks"],
                       d["goal_atoms"])[0]


def learned(rules, d) -> set:
    """The same under rules induced from demonstrations (on the dynamic atoms the demonstrations recorded)."""
    return block_order(lambda s, a, args: rules.step(s, a, args), _dynamic(d["init"]), d["steps"], d["blocks"],
                       d["goal_atoms"])[0]


def experiment(n_init: int = 5, out: str = "docs/libero/libero-pop-v0.json") -> dict:
    from .induce import induce
    from .libero_pro import SKILLS, load_init
    from .libero_scene import PRO_OBJECTS
    from .libero_world import LiberoWorld
    from .pop import order_across_demos
    from .prior_domain import PriorDomain
    from .rules import RuleSet
    t0 = time.time()
    inits = load_init(os.path.expanduser("~/src/libero-pro-data/init_files/libero_goal/put_the_bowl_on_the_plate.pruned_init"))
    LiberoWorld.PROFILE = SKILLS
    world = LiberoWorld(bddl_path=BDDL, pro=True, init=inits[0])
    demos = []
    for g, parts in GOALS.items():
        orders = [(0, 1), (1, 0)] if len(parts) == 2 else [(0,)]
        for i in range(n_init):
            for o in orders:
                demos.append(demonstrate(g, o, i, world, inits))
                print(f"demo {len(demos)}: {g} order {o} init {i} clean={demos[-1]['clean']} "
                      f"steps={len(demos[-1]['steps'])}", flush=True)
    clean = [d for d in demos if d["clean"]]
    for d in clean:
        d["blocks"] = blocks(d["steps"], d["trs"])
    kb = PriorDomain()
    type_of = lambda o: PRO_OBJECTS[o]
    rng = random.Random(0)
    rows = []
    for d in clean:
        ref = reference(kb, d)
        n = len(d["steps"])
        total = {(a, b) for a in range(n) for b in range(a + 1, n)}
        same = [e for e in clean if e["goal"] == d["goal"]]
        across = set()
        for r in order_across_demos([e["steps"] for e in same]):
            if r["relation"] == "fixed":
                a, b = (r["a"][0], tuple(r["a"][1])), (r["b"][0], tuple(r["b"][1]))
                ia, ib = d["steps"].index(a), d["steps"].index(b)
                across.add((min(ia, ib), max(ia, ib)) if (ia < ib) == (r["orders"] == ["<"]) else (max(ia, ib), min(ia, ib)))
        row = {"goal": d["goal"], "order": d["order"], "i": d["i"], "n_steps": n, "reference": len(ref),
               "methods": {}}
        for name, pairs in (("total", total), ("across", across)):
            row["methods"][name] = {"spurious": len(pairs - ref), "missing": len(ref - pairs)}
        for k in (1, 2, 4, 8, len(clean)):
            # rules from k demonstrations: this one plus k-1 others drawn at random (no goal filter)
            others = [e for e in clean if e is not d]
            train = [d] + rng.sample(others, min(k - 1, len(others)))
            rs = RuleSet([r.to_rule() for r in induce([t for e in train for t in e["trs"]], type_of=type_of)],
                         type_of=type_of)
            try:
                pairs = learned(rs, d)
                row["methods"][f"causal-{k}"] = {"spurious": len(pairs - ref), "missing": len(ref - pairs)}
            except ValueError as e:
                row["methods"][f"causal-{k}"] = {"error": str(e)}
        rows.append(row)
    summary = {}
    for name in rows[0]["methods"] if rows else []:
        ok = [r["methods"][name] for r in rows if "error" not in r["methods"][name]]
        summary[name] = {"demos": len(ok), "spurious": sum(m["spurious"] for m in ok) / max(len(ok), 1),
                         "missing": sum(m["missing"] for m in ok) / max(len(ok), 1),
                         "exact": sum(m["spurious"] == 0 and m["missing"] == 0 for m in ok) / max(len(ok), 1)}
    res = {"config": {"n_init": n_init, "goals": {g: [[list(x) for x in p] for p in ps] for g, ps in GOALS.items()},
                      "skills": SKILLS},
           "demos": [{k: v for k, v in d.items() if k not in ("init", "trs")} for d in demos],
           "note": "single arm: steps of one sub-task (block) keep their order; blocks may be reordered if the rules allow",
           "rows": rows, "summary": summary, "seconds": round(time.time() - t0)}
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(res, open(out, "w"), indent=1, default=list)
    ref_mean = sum(r["reference"] for r in rows) / max(len(rows), 1)
    print(f"clean demos {len(clean)}/{len(demos)}; reference ordered pairs per demo {ref_mean:.1f}")
    for name, s in summary.items():
        print(f"{name:10s} spurious={s['spurious']:.1f} missing={s['missing']:.1f} exact={s['exact']:.2f} (n={s['demos']})")
    return res


if __name__ == "__main__":
    if sys.argv[1] == "run":
        kw = dict(a.split("=", 1) for a in sys.argv[2:])
        experiment(n_init=int(kw.get("n", 5)))
