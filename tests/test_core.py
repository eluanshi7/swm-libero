import unittest

from swm import Rule, RuleSet, replay
from swm.toy_env import ToyTabletop
from swm.verify import check_invariants, held_not_on, one_held_at_most

PICK = Rule(
    "pick", ["?o", "?x"],
    pre=[["handempty"], ["clear", "?o"], ["on", "?o", "?x"]],
    add=[["holding", "?o"], ["clear", "?x"]],
    delete=[["on", "?o", "?x"], ["handempty"], ["clear", "?o"]],
)
PLACE = Rule(
    "place", ["?o", "?x"],
    pre=[["holding", "?o"], ["clear", "?x"]],
    add=[["on", "?o", "?x"], ["handempty"], ["clear", "?o"]],
    delete=[["holding", "?o"], ["clear", "?x"]],
)


class CoreTests(unittest.TestCase):
    def setUp(self):
        self.env = ToyTabletop(["a", "b", "c"])
        self.data = self.env.sample_transitions(300, seed=1)

    def test_rule_json_roundtrip(self):
        self.assertEqual(Rule.from_json(PICK.to_json()), PICK)

    def test_naive_rules_yield_table_clear_counterexamples(self):
        # Placing on/picking from "table" must not toggle clear(table):
        # naive rules above get this wrong -> replay should surface it.
        rep = replay(RuleSet([PICK, PLACE]), self.data)
        self.assertLess(rep.accuracy, 1.0)
        self.assertTrue(all(c.kind == "wrong_effect" for c in rep.counterexamples))
        self.assertTrue(any("clear', 'table'" in c.detail for c in rep.counterexamples))

    def test_rules_exact_on_block_targets(self):
        # The only discrepancy is clear(table); on block-only transitions the rules are exact.
        blocks = [t for t in self.data if "table" not in t.args]
        self.assertGreater(len(blocks), 0)
        self.assertEqual(replay(RuleSet([PICK, PLACE]), blocks).accuracy, 1.0)

    def test_invariants_hold_on_env_states(self):
        for t in self.data:
            self.assertEqual(check_invariants(t.s_next, [one_held_at_most, held_not_on]), [])

    def test_precondition_violation_reported(self):
        s = self.data[0].s
        bad = PLACE.violated_pre(s, ("a", "b"))
        self.assertTrue(bad)


if __name__ == "__main__":
    unittest.main()
