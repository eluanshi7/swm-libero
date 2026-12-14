"""PDDL interchange (DESIGN §5.7): round trip, problem export, Fast Downward, dead-end proof."""
import random
import unittest

from swm import Rule, RuleSet
from swm.domains import KITCHEN_GOAL, kitchen, kitchen_init
from swm.induce import induce
from swm.pddl import (PddlError, domain_from_rules, fast_downward, find_fast_downward, read_domain,
                      read_problem, ruleset_of, validate, write_domain, write_problem)
from swm.search import Grounded, bfs
from swm.state import SymbolicState

HAS_FD = find_fast_downward() is not None


def canon(rules):
    """Order- and naming-independent view of a rule list (params renamed positionally)."""
    out = set()
    for r in rules:
        ren = {p: f"?a{i}" for i, p in enumerate(r.params)}
        f = lambda ls: tuple(sorted(tuple(ren.get(x, x) for x in l) for l in ls))
        out.add((r.name, tuple(r.param_types or ()), f(r.pre), f(r.add), f(r.delete)))
    return out


def kitchen_kb():
    D = kitchen()
    rules = [r.to_rule() for r in induce(D.explore(kitchen_init, 600, seed=3), D.type_of, D.constants)]
    return D, rules


# The kb_v0 situation from the 2026-12-03 MVP: 4 operators, no place_on.
KB_V0 = [
    Rule("open", ["?d"], [["closed", "?d"], ["handempty"]], [["open", "?d"]], [["closed", "?d"]], ["drawer"]),
    Rule("close", ["?d"], [["open", "?d"], ["handempty"]], [["closed", "?d"]], [["open", "?d"]], ["drawer"]),
    Rule("pick", ["?x", "?t"], [["on", "?x", "?t"], ["handempty"]], [["holding", "?x"]],
         [["on", "?x", "?t"], ["handempty"]], ["item", "table"]),
    Rule("place_in", ["?x", "?d"], [["holding", "?x"], ["open", "?d"]], [["in", "?x", "?d"], ["handempty"]],
         [["holding", "?x"]], ["item", "drawer"]),
]
KB_OBJS = {"bowl": "item", "drawer": "drawer", "table": "table"}

# Bimanual skill contracts with a derived predicate (hand_free) and a pose funnel (at_home).
BIMANUAL = [
    Rule("open_drawer", ["?h", "?d"], [["hand_free", "?h"], ["at_home", "?h"], ["not", "open", "?d"]],
         [["open", "?d"]], [["at_home", "?h"]], ["hand", "drawer"]),
    Rule("retract", ["?h"], [["not", "at_home", "?h"]], [["at_home", "?h"]], [], ["hand"]),
    Rule("pick", ["?h", "?x"], [["hand_free", "?h"], ["on_table", "?x"]], [["in_hand", "?h", "?x"]],
         [["on_table", "?x"], ["at_home", "?h"]], ["hand", "item"]),
    Rule("place_in", ["?h", "?x", "?d"], [["in_hand", "?h", "?x"], ["open", "?d"]], [["in", "?x", "?d"]],
         [["in_hand", "?h", "?x"], ["at_home", "?h"]], ["hand", "item", "drawer"]),
]
HAND_FREE = "(:derived (hand_free ?h - hand) (not (exists (?x - item) (in_hand ?h ?x))))"


class RoundTrip(unittest.TestCase):
    def test_domain_round_trip_preserves_rules(self):
        D, rules = kitchen_kb()
        PD = domain_from_rules("k", rules, D.type_of, D.constants)
        back = read_domain(write_domain(PD))
        self.assertEqual(canon(back.rules), canon(rules))
        self.assertEqual(back.constants, PD.constants)
        self.assertEqual(set(back.types), set(PD.types))

    def test_problem_round_trip(self):
        D, rules = kitchen_kb()
        PD = domain_from_rules("k", rules, D.type_of, D.constants)
        init = kitchen_init(random.Random(0))
        objs, s, goal, neg = read_problem(write_problem(PD, "p", D.types, init, KITCHEN_GOAL))
        self.assertEqual(set(goal), set(KITCHEN_GOAL))
        used = set(PD.predicates)
        self.assertEqual(s.relations, frozenset(a for a in init.relations if a[0] in used))
        self.assertNotIn("floor", objs)  # domain constant, not re-declared as object

    def test_costs_round_trip(self):
        PD = domain_from_rules("c", KB_V0, costs={"open": 2.5, "pick": 1})
        text = write_domain(PD)
        self.assertIn(":action-costs", text)
        self.assertEqual(read_domain(text).costs["open"], 2.5)

    def test_distinct_arguments_made_explicit(self):
        r = Rule("stack", ["?x", "?y"], [["holding", "?x"], ["clear", "?y"]], [["on", "?x", "?y"]],
                 [["holding", "?x"]], ["block", "block"])
        text = write_domain(domain_from_rules("b", [r]))
        self.assertIn("(not (= ?a0 ?a1))", text)
        r2 = Rule("place_in", ["?x", "?d"], [["holding", "?x"]], [["in", "?x", "?d"]], [], ["item", "drawer"])
        self.assertNotIn("(= ", write_domain(domain_from_rules("b", [r2])))

    def test_unknown_atoms_refused(self):
        PD = domain_from_rules("k", KB_V0)
        s = SymbolicState.of(("on", "bowl", "table"), unknown=[("open", "drawer")])
        with self.assertRaises(PddlError):
            write_problem(PD, "p", KB_OBJS, s, [("in", "bowl", "drawer")])
        write_problem(PD, "p", KB_OBJS, s, [("in", "bowl", "drawer")], unknown="drop")

    def test_unsupported_constructs_raise(self):
        text = """(define (domain x) (:requirements :adl) (:predicates (p ?a) (q ?a))
          (:action a :parameters (?a) :precondition (forall (?b) (p ?b)) :effect (q ?a)))"""
        with self.assertRaises(PddlError):
            read_domain(text)

    def test_axioms_declare_derived_predicate(self):
        PD = domain_from_rules("bi", BIMANUAL, axioms=[HAND_FREE])
        self.assertEqual(PD.predicates["hand_free"], ["hand"])
        text = write_domain(PD)
        self.assertIn(":derived-predicates", text)
        self.assertEqual(read_domain(text).axioms, [HAND_FREE.lower()])

    def test_subtype_matching(self):
        PD = domain_from_rules("s", [Rule("pick", ["?x"], [["on_table", "?x"]], [["held", "?x"]],
                                          [["on_table", "?x"]], ["item"])],
                               type_parents={"cup": "item", "item": "object"})
        rs = ruleset_of(PD, {"c1": "cup"})
        self.assertIsNotNone(rs.match("pick", ("c1",)))


@unittest.skipUnless(HAS_FD, "Fast Downward not installed (pip install up-fast-downward)")
class FastDownward(unittest.TestCase):
    def test_optimal_plan_matches_our_bfs_and_validates(self):
        D, rules = kitchen_kb()
        PD = domain_from_rules("k", rules, D.type_of, D.constants)
        rs = RuleSet(rules, D.type_of)
        for seed in range(4):
            init = kitchen_init(random.Random(seed))
            res = fast_downward(write_domain(PD), write_problem(PD, "p", D.types, init, KITCHEN_GOAL),
                                alias="seq-opt-lmcut")
            ours, _ = bfs(Grounded(rs, D.objects), init.relations, KITCHEN_GOAL)
            self.assertEqual(len(res.plan), len(ours))
            self.assertEqual(validate(rs, init, res.plan, KITCHEN_GOAL), (True, "ok"))

    def test_dead_end_is_proved_unsolvable(self):
        # holding(bowl) ∧ closed(drawer) without place_on: the MVP's NO_PLAN case
        PD = domain_from_rules("kb0", KB_V0)
        s = SymbolicState.of(("holding", "bowl"), ("closed", "drawer"))
        res = fast_downward(write_domain(PD), write_problem(PD, "p", KB_OBJS, s, [("in", "bowl", "drawer")]))
        self.assertIsNone(res.plan)
        place_on = Rule("place_on", ["?x", "?t"], [["holding", "?x"]], [["on", "?x", "?t"], ["handempty"]],
                        [["holding", "?x"]], ["item", "table"])
        PD2 = domain_from_rules("kb1", KB_V0 + [place_on])
        res2 = fast_downward(write_domain(PD2), write_problem(PD2, "p", KB_OBJS, s, [("in", "bowl", "drawer")]))
        self.assertEqual([a for a, _ in res2.plan], ["place_on", "open", "pick", "place_in"])

    def test_bimanual_contracts_with_axiom_and_funnel(self):
        PD = domain_from_rules("bi", BIMANUAL, axioms=[HAND_FREE])
        objs = {"left": "hand", "right": "hand", "bowl": "item", "cup": "item", "dr": "drawer"}
        # right hand already holds the cup and is away from home; left hand is home and free
        s = SymbolicState.of(("in_hand", "right", "cup"), ("on_table", "bowl"), ("at_home", "left"))
        res = fast_downward(write_domain(PD), write_problem(PD, "p", objs, s, [("in", "bowl", "dr")]),
                            search="astar(blind())")  # lmcut does not support axioms
        self.assertEqual(res.plan[0], ("open_drawer", ("left", "dr")))  # free hand opens, no put-down
        self.assertEqual(len(res.plan), 3)
        # the only hand at home (right) is busy; the free left hand is outside the open-skill funnel,
        # so the planner itself must insert retract(left) first (the MVP's hand-coded fix, now planned)
        s2 = SymbolicState.of(("in_hand", "right", "cup"), ("on_table", "bowl"), ("at_home", "right"))
        res2 = fast_downward(write_domain(PD), write_problem(PD, "p", objs, s2, [("in", "bowl", "dr")]),
                             search="astar(blind())")
        self.assertEqual(res2.plan[0], ("retract", ("left",)))
        self.assertEqual(len(res2.plan), 4)


if __name__ == "__main__":
    unittest.main()
