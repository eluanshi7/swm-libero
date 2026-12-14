"""Macros (DESIGN §18.2): subtask layer — compilation, vertical contract, expansion, dispatch equivalence."""
import random
import unittest

from swm.macros import MacroError, compile_macro, expand, install_macro, replay_equal
from swm.prior_domain import PriorDomain
from swm.repair import SCENARIOS, astar_plan, satisfied
from swm.rules import Rule
from swm.macros import compose
from swm.state import SymbolicState


def _rules():
    pick = Rule("pick", ["?h", "?x", "?y"], [["hand_free", "?h"], ["on", "?x", "?y"]],
                [["in_hand", "?h", "?x"]], [["on", "?x", "?y"], ["hand_free", "?h"]])
    place = Rule("place", ["?h", "?x", "?y"], [["in_hand", "?h", "?x"], ["clear", "?y"]],
                 [["on", "?x", "?y"], ["hand_free", "?h"]], [["in_hand", "?h", "?x"], ["clear", "?y"]])
    return pick, place


class Compose(unittest.TestCase):
    def test_textbook_composition(self):
        pick, place = _rules()
        m = compose(pick, place)
        # pre = pre(pick) ∪ (pre(place) ∖ add(pick)): hand_free consumed by pick's delete -> stays via del chain
        self.assertIn(["on", "?x", "?y"], m.pre)
        self.assertIn(["clear", "?y"], m.pre)
        self.assertIn(["on", "?x", "?y"], m.add)
        self.assertIn(["hand_free", "?h"], m.add)
        self.assertNotIn(["in_hand", "?h", "?x"], m.add)

    def test_rejects_frame_condition(self):
        pick, place = _rules()
        # a rule needing on(x,y) after pick deleted it -> invalid fixed sequence
        needy = Rule("needy", ["?h", "?x", "?y"], [["on", "?x", "?y"]], [["done"]], [])
        with self.assertRaises(MacroError):
            compose(pick, needy)


class StowMacro(unittest.TestCase):
    """stow = open -> pick -> place_in -> close in the microwave scene (repair.py world)."""
    def setUp(self):
        self.objs, self.sample = SCENARIOS["F1_interlock"][1]()
        self.dom = PriorDomain("generic")
        self.macro = compile_macro(
            "stow", [("?h", "hand"), ("?x", "item"), ("?s", "thing"), ("?d", "drawer")],
            [("open", {"?h": "?h", "?x": "?d"}),
             ("pick_on", {"?h": "?h", "?x": "?x", "?s": "?s"}),
             ("place_in", {"?h": "?h", "?x": "?x", "?d": "?d"}),
             ("close", {"?h": "?h", "?x": "?d"})],
            self.dom, decidable={"in", "on", "open", "closed", "in_hand", "hand_free", "device_on"})

    def test_vertical_contract_rejects_undecidable_effect(self):
        with self.assertRaises(MacroError):
            compile_macro("bad", [("?h", "hand")],
                          [("press_on", {"?h": "?h", "?x": "button"})], self.dom,
                          decidable=set())                       # device_on not decidable here -> reject

    def test_macro_shortens_plan_and_expands_equivalently(self):
        rng = random.Random(11)
        init, goal = None, None
        for _ in range(200):
            cand_init, cand_goal = self.sample(rng)
            s = self.dom.derive(cand_init, self.objs)
            if (("closed", "drawer") in cand_init.relations and ("on", "bowl", "table") in cand_init.relations
                    and not satisfied(s, cand_goal)):
                init = cand_init
                goal = [("in", "bowl", "drawer"), ("closed", "drawer")]
                break
        self.assertIsNotNone(init)
        base_plan, _ = astar_plan(self.dom, self.objs, self.dom.derive(init, self.objs), goal)
        install_macro(self.dom, self.macro)
        macro_plan, _ = astar_plan(self.dom, self.objs, self.dom.derive(init, self.objs), goal)
        self.assertIsNotNone(base_plan)
        self.assertIsNotNone(macro_plan)
        self.assertLessEqual(len(macro_plan), len(base_plan))
        s = self.dom.derive(init, self.objs)
        self.assertTrue(replay_equal(self.dom, self.objs, self.macro,
                                     ("right", "bowl", "table", "drawer"), s))
        # expansion is applicable stepwise and reaches the same state as the one-step macro
        s1 = self.dom.step(s, "stow", ("right", "bowl", "table", "drawer"), self.objs)
        s2 = s
        for a, args in expand([("stow", ("right", "bowl", "table", "drawer"))], {"stow": self.macro}):
            s2 = self.dom.step(s2, a, args, self.objs)
            self.assertIsNotNone(s2)
        self.assertEqual(s1.relations, s2.relations)
        self.assertTrue(satisfied(s1, goal))


if __name__ == "__main__":
    unittest.main()
