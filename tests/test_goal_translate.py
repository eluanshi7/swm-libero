"""Goal compilation + symbolic validation (swm/goal_translate.py)."""
import random
import unittest

from swm.goal_translate import AmbiguousReference, MockGoalTranslator, compile_instruction
from swm.prior_domain import PriorDomain
from swm.repair import SCENARIOS
from swm.state import SymbolicState


class GoalTranslate_(unittest.TestCase):
    def setUp(self):
        self.objs, _ = SCENARIOS["F1_interlock"][1]()
        self.dom = PriorDomain("generic")
        base, _ = SCENARIOS["F1_interlock"][1]()[1](random.Random(7))
        st = {a for a in base.relations if a[0] in ("graspable", "surface", "openable", "pressable", "controls",
                                                    "can_place", "in_reach", "containable")}
        self.s = self.dom.derive(SymbolicState(frozenset(st | {("closed", "drawer"), ("on", "bowl", "table"),
                                                             ("on", "cup", "table")})), self.objs)

    def _check(self, table, text):
        return compile_instruction(text, MockGoalTranslator({text: table}), self.dom, self.objs, self.s)

    def test_valid_and_synonym_ready(self):
        r = self._check([("in", "bowl", "drawer"), ("closed", "drawer")], "把碗放进抽屉并关上")
        self.assertEqual(r.status, "ready")
        self.assertEqual(len(r.plan), 4)
        self.assertEqual(self._check([("on", "cup", "table")], "把杯子放到桌子上").status, "already_satisfied")

    def test_invalid_predicate_and_affordance_blocked(self):
        self.assertEqual(self._check([("clean", "bowl")], "把碗洗干净").status, "invalid")
        self.assertEqual(self._check([("open", "bowl")], "打开碗").status, "invalid")

    def test_ambiguous_clarifies(self):
        r = self._check(AmbiguousReference("碗", ["bowl", "bowl_2"]), "把碗放到盘子上")
        self.assertEqual(r.status, "clarify")

    def test_unknown_goal_needs_probe(self):
        s_u = SymbolicState(self.s.relations, unknown=frozenset({("in", "bowl", "drawer")}))
        r = compile_instruction("拿出抽屉里的碗", MockGoalTranslator({"拿出抽屉里的碗": [("in", "bowl", "drawer")]}),
                                self.dom, self.objs, s_u)
        self.assertEqual(r.status, "needs_probe")
        self.assertEqual(r.probes[0][0], "observe")


if __name__ == "__main__":
    unittest.main()
