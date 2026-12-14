"""Declared prior domain v0.1 (DESIGN §5.7.9): coverage, vocabulary, invariants, reversibility,
3-valued axioms, kb_v0 comparison, and planning with Fast Downward."""
import copy
import json
import os
import random
import unittest

from swm.operator_schema import SKILLS
from swm.pddl import fast_downward, find_fast_downward, read_domain, write_domain, write_problem
from swm.prior_domain import (AXIOMS, EXCLUDED, PriorDomain, check_registry, compare_learned, example_problem,
                              missing_vocabulary)
from swm.state import SymbolicState

_ENV = {}


def setUpModule():
    """This suite is the switch-off domain (SWM_STATE_MODEL=0); tests/test_prior_domain_sm.py covers =1. Restored
    afterwards so other modules in the same run keep the caller's setting."""
    _ENV["v"] = os.environ.get("SWM_STATE_MODEL")
    os.environ["SWM_STATE_MODEL"] = "0"


def tearDownModule():
    if _ENV.get("v") is None:
        os.environ.pop("SWM_STATE_MODEL", None)
    else:
        os.environ["SWM_STATE_MODEL"] = _ENV["v"]


HAS_FD = find_fast_downward() is not None
KB_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "external", "kb_v0_real_agibot.json")
STATIC = {"graspable", "in_reach", "openable", "surface", "containable", "hook", "flexible", "cutting_tool",
          "pressable", "turnable", "mates", "controls", "can_place"}


def rich_scene():
    """Example scene + parts that exercise insert/remove and press."""
    objs, init, goal = example_problem()
    objs = dict(objs, plug="item", socket="fixture", button="fixture", lamp="fixture", knife="item", apple="item")
    things = [o for o, t in objs.items() if t in ("item", "fixture")]
    extra = {("on", "plug", "table"), ("on", "knife", "table"), ("on", "apple", "table"), ("mates", "plug", "socket"),
             ("pressable", "button"), ("controls", "button", "lamp"), ("cutting_tool", "knife")}
    extra |= {("graspable", x) for x in ("plug", "knife", "apple")}
    extra |= {("can_place", x, "table") for x in ("plug", "knife", "apple")}
    extra |= {("in_reach", h, x) for h in ("left", "right") for x in things}
    return objs, SymbolicState(init.relations | extra), goal


def statics(s):
    return {a for a in s.relations if a[0] in STATIC}


class Structure(unittest.TestCase):
    def test_all_19_skills_accounted_for(self):
        P = PriorDomain()
        covered = {a.skill for a in P.actions}
        self.assertEqual(len(SKILLS), 19)
        self.assertEqual({s["id"] for s in SKILLS}, covered | set(EXCLUDED))
        self.assertFalse(covered & set(EXCLUDED))

    def test_vocabulary_is_registered(self):
        for prof in ("generic", "pi05"):
            self.assertEqual(check_registry(PriorDomain(prof)), [])
        self.assertEqual(missing_vocabulary(PriorDomain()), ["unlocked"])  # candidate only, not in the PDDL

    def test_every_literal_has_provenance(self):
        P = PriorDomain("pi05")
        for a in P.actions:
            for l in a.pre + a.add + a.delete:
                self.assertIn(l.status, ("declared", "assumed"), (a.name, l))
            for l in a.candidates:
                self.assertEqual(l.status, "candidate", (a.name, l))

    def test_pddl_round_trip(self):
        for prof in ("generic", "pi05"):
            PD = PriorDomain(prof).pddl()
            back = read_domain(write_domain(PD))
            canon = lambda rs: {(r.name, tuple(map(tuple, r.pre)), tuple(map(tuple, r.add)), tuple(map(tuple, r.delete)))
                                for r in rs}
            self.assertEqual(canon(back.rules), canon(PD.rules))
            self.assertEqual(back.axioms, [a.lower() for a in AXIOMS])
            self.assertEqual(set(back.types), set(PD.types))

    def test_pi05_profile_adds_funnel_and_retract(self):
        g, p = PriorDomain("generic"), PriorDomain("pi05")
        self.assertNotIn("retract", [a.name for a in g.actions])
        self.assertIn(("at_home", "?h"), [l.lit for l in p.action("open").pre])
        self.assertNotIn(("at_home", "?h"), [l.lit for l in p.action("pick_on").pre])
        self.assertIn(("at_home", "?h2"), [l.lit for l in p.action("handover").delete])


class Semantics(unittest.TestCase):
    def test_random_walks_preserve_invariants_and_statics(self):
        for prof in ("generic", "pi05"):
            P = PriorDomain(prof)
            objs, init, _ = rich_scene()
            if prof == "pi05":
                init = SymbolicState(init.relations | {("at_home", "left"), ("at_home", "right")})
            self.assertEqual(P.invariant_violations(init, objs), [])
            for seed in range(4):
                rng, s = random.Random(seed), P.derive(init, objs)
                for _ in range(120):
                    acts = P.applicable(s, objs)
                    self.assertTrue(acts)
                    a, args = rng.choice(acts)
                    nxt = P.step(s, a, args, objs)
                    self.assertEqual(P.invariant_violations(nxt, objs), [], (prof, a, args))
                    self.assertEqual(statics(nxt), statics(s), (a, args))
                    s = nxt

    def test_reversible_skills_have_an_undo(self):
        """Every applicable step of a 'reversible' skill can be undone exactly by its schema inverse."""
        P = PriorDomain()
        # inverse relation, closed under symmetry (hang's inverse is pick-from-hook, so hang undoes pick_hanging)
        inv = {}
        for sk in SKILLS:
            if sk["inverse"]:
                inv.setdefault(sk["id"], set()).add(sk["inverse"]["skill"])
                inv.setdefault(sk["inverse"]["skill"], set()).add(sk["id"])
        inv = {k: v for k, v in inv.items() if next(x for x in SKILLS if x["id"] == k)["reversible"] == "reversible"}
        objs, init, _ = rich_scene()
        tested = set()
        for seed in range(6):
            rng, s = random.Random(seed), P.derive(init, objs)
            for _ in range(150):
                acts = P.applicable(s, objs)
                for a, args in acts:
                    sk = P.action(a).skill
                    if sk not in inv:
                        continue
                    nxt = P.step(s, a, args, objs)
                    self.assertTrue(self.undo_exists(P, s, nxt, inv[sk], objs, args), (a, args))
                    tested.add(sk)
                a, args = rng.choice(acts)
                s = P.step(s, a, args, objs)
        self.assertEqual(tested, set(inv) & {a.skill for a in P.actions})

    @staticmethod
    def undo_exists(P, before, after, skills, objs, args):
        """An action of an inverse skill, on the same non-hand objects (any hand), restoring `before`."""
        keys = {x for x in args if objs[x] != "hand"}
        for b, r, bargs in P.static_groundings(after, objs):
            if b.skill in skills and {x for x in bargs if objs[x] != "hand"} == keys \
                    and not r.violated_pre(after, bargs) and P.derive(r.apply(after, bargs), objs) == before:
                return True
        return False

    def test_irreversible_effects_have_no_deleter(self):
        P = PriorDomain()
        irr = {s["id"] for s in SKILLS if s["reversible"] == "irreversible"} & {a.skill for a in P.actions}
        self.assertEqual(irr, {"pour", "cut"})
        added = {l.lit[0] for a in P.actions if a.skill in irr for l in a.add}
        deleted = {l.lit[0] for a in P.actions for l in a.delete}
        self.assertFalse(added & deleted)

    def test_axioms_are_three_valued(self):
        P = PriorDomain()
        objs = {"right": "hand", "cup": "item", "bottle": "item", "cap": "item", "drawer": "fixture"}
        s = SymbolicState.of(("openable", "drawer"), ("closed", "drawer"), ("screwed", "cap", "bottle"),
                             unknown=[("in_hand", "right", "cup")])
        d = P.derive(s, objs)
        self.assertIsNone(d.value(("hand_free", "right")))      # U in_hand -> U hand_free
        self.assertIs(d.value(("accessible", "drawer")), False)  # openable and closed
        self.assertIs(d.value(("capped", "bottle")), True)
        self.assertIs(d.value(("accessible", "bottle")), False)  # capped
        self.assertIs(d.value(("accessible", "cup")), True)      # open-top
        d2 = P.derive(SymbolicState.of(("openable", "drawer"), unknown=[("open", "drawer")]), objs)
        self.assertIsNone(d2.value(("accessible", "drawer")))
        self.assertIs(d2.value(("hand_free", "right")), True)


@unittest.skipUnless(os.path.exists(KB_PATH), "kb_v0_real_agibot.json not present")
class LearnedComparison(unittest.TestCase):
    def setUp(self):
        self.kb = json.load(open(KB_PATH, encoding="utf-8"))

    def test_kb_v0_agrees_structurally_but_has_no_failures(self):
        cmp = compare_learned(self.kb)
        self.assertEqual(cmp["gate"], [])
        self.assertGreaterEqual(cmp["counts"]["agree"], 15)
        self.assertTrue(cmp["all_n_fail_zero"])
        self.assertEqual(len(cmp["prior_actions_without_data"]), 17)
        rows = {(r["learned"], r["part"], tuple(r["lit"])): r for r in cmp["rows"]}
        self.assertEqual(rows[("place_in", "pre", ("open", "?d"))]["verdict"], "agree_axiom")
        self.assertEqual(rows[("place_in", "add", ("hand_free", "?h"))]["verdict"], "agree_derived")
        self.assertIn("蕴含", rows[("place_in", "pre", ("graspable", "?x"))]["note"])
        self.assertEqual(rows[("close", "pre", ("hand_free", "?h"))]["support"], "38 (U:7, F:0)")

    def test_gate_catches_learned_extra_and_missing_precondition(self):
        kb = copy.deepcopy(self.kb)
        pick = next(r for r in kb["rules"] if r["name"] == "pick")
        pick["pre"].append(["clear", "?0"])                       # learned but not in the prior
        opn = next(r for r in kb["rules"] if r["name"] == "open")
        opn["pre"] = [l for l in opn["pre"] if l != ["closed", "?0"]]  # prior has it, data says otherwise
        cmp = compare_learned(kb)
        gate = {(r["learned"], tuple(r["lit"])): r["verdict"] for r in cmp["gate"]}
        self.assertEqual(gate, {("pick", ("clear", "?x")): "learned_only",
                                ("open", ("closed", "?x")): "prior_only_refuted"})


@unittest.skipUnless(HAS_FD, "Fast Downward not installed (pip install up-fast-downward)")
class Planning(unittest.TestCase):
    def plan(self, P, objs, init, goal, neg=(), search="astar(blind())"):
        res = fast_downward(write_domain(P.pddl()), write_problem(P.pddl(), "p", objs, init, goal, neg_goal=neg),
                            search=search)
        if res.plan is not None:
            self.assertEqual(P.validate(init, res.plan, goal, objs, neg), (True, "ok"))
        return res.plan

    @staticmethod
    def kitchen(hands=("left", "right"), extra=()):
        objs = {h: "hand" for h in hands}
        objs.update(bowl="item", cup="item", table="fixture", drawer="fixture")
        init = {("on", "bowl", "table"), ("on", "cup", "table"), ("closed", "drawer"), ("openable", "drawer"),
                ("containable", "drawer"), ("surface", "table"), ("graspable", "bowl"), ("graspable", "cup")}
        init |= {("can_place", x, d) for x in ("bowl", "cup") for d in ("table", "drawer")}
        init |= {("in_reach", h, x) for h in hands for x in ("bowl", "cup", "table", "drawer")}
        return objs, set(init) | set(extra)

    def test_long_multi_skill_task(self):
        P = PriorDomain()
        objs, init, goal = example_problem()
        plan = self.plan(P, objs, init, goal, search="lazy_greedy([ff()], preferred=[ff()])")
        names = [a for a, _ in plan]
        self.assertGreaterEqual(len(plan), 12)
        self.assertLess(names.index("unscrew"), names.index("pour"))   # cap off before pouring
        self.assertLess(names.index("pour"), names.index("screw"))     # and back on afterwards

    def test_free_hand_opens_while_other_hand_is_busy(self):
        P = PriorDomain()
        objs, init = self.kitchen()
        init = (init - {("on", "cup", "table")}) | {("in_hand", "right", "cup")}
        plan = self.plan(P, objs, SymbolicState(frozenset(init)), [("in", "bowl", "drawer")])
        self.assertEqual(len(plan), 3)
        self.assertNotIn("place_on", [a for a, _ in plan])                # the cup is never put down

    def test_kb_v0_dead_end_is_an_artifact(self):
        """MVP NO_PLAN case (holding bowl, drawer closed): one hand -> put down first; two hands -> 2 steps."""
        P = PriorDomain()
        for hands, expect in ((("right",), ["place_on", "open", "pick_on", "place_in"]),
                              (("left", "right"), ["open", "place_in"])):
            objs, init = self.kitchen(hands)
            init = (init - {("on", "bowl", "table")}) | {("in_hand", "right", "bowl")}
            plan = self.plan(P, objs, SymbolicState(frozenset(init)), [("in", "bowl", "drawer")])
            self.assertEqual([a for a, _ in plan], expect)

    def test_reach_limits_force_a_handover(self):
        P = PriorDomain()
        objs, init = self.kitchen()
        init = {a for a in init if a[0] != "in_reach"}
        init |= {("in_reach", "right", x) for x in ("bowl", "table")} | {("in_reach", "left", x) for x in ("drawer",)}
        plan = self.plan(P, objs, SymbolicState(frozenset(init)), [("in", "bowl", "drawer")])
        self.assertIn("handover", [a for a, _ in plan])

    def test_pi05_funnel_is_planned(self):
        P = PriorDomain("pi05")
        objs, init = self.kitchen()
        init = (init - {("on", "cup", "table")}) | {("in_hand", "right", "cup"), ("at_home", "right")}
        plan = self.plan(P, objs, SymbolicState(frozenset(init)), [("in", "bowl", "drawer")])
        self.assertEqual(plan[0], ("retract", ("left",)))
        self.assertEqual(len(plan), 4)

    def test_irreversible_cut_is_proved(self):
        P = PriorDomain()
        objs = {"right": "hand", "apple": "item", "knife": "item", "table": "fixture"}
        init = SymbolicState.of(("cut", "apple"), ("on", "apple", "table"), ("on", "knife", "table"),
                                ("graspable", "knife"), ("cutting_tool", "knife"), ("in_reach", "right", "apple"),
                                ("in_reach", "right", "knife"))
        self.assertIsNone(self.plan(P, objs, init, [], neg=[("cut", "apple")]))


if __name__ == "__main__":
    unittest.main()
