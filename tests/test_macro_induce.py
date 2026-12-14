"""Macro induction (swm/macro_induce.py): role normalisation, candidate filtering, compilation."""
import unittest

from swm.macro_induce import extract_candidates, normalize
from swm.prior_domain import PriorDomain
from swm.repair import SCENARIOS


class Normalize_(unittest.TestCase):
    def test_role_variables_preserve_hand_and_object_identity(self):
        objs, _ = SCENARIOS["F1_interlock"][1]()
        seq = [("open", ("right", "drawer")), ("pick_on", ("left", "bowl", "table")),
               ("place_in", ("left", "bowl", "drawer")), ("close", ("left", "drawer"))]
        params, body = normalize(seq, objs)
        self.assertEqual(dict(params), {"?h0": "hand", "?h1": "hand", "?o0": "fixture",
                                        "?o1": "item", "?o2": "fixture"})
        self.assertEqual(body[3], ("close", ("?h1", "?o0")))
        self.assertEqual(body[1], ("pick_on", ("?h1", "?o1", "?o2")))

    def test_support_and_goal_diversity_filter(self):
        objs, _ = SCENARIOS["F1_interlock"][1]()
        seq = [("open", ("right", "drawer")), ("close", ("right", "drawer"))]
        traces = [("g1", seq)] * 9 + [("g2", seq)]
        cands = extract_candidates(traces, objs, min_support=8)
        self.assertEqual(len(cands), 1)
        single_goal = extract_candidates([("g1", seq)] * 20, objs, min_support=8)
        self.assertEqual(single_goal, {})


if __name__ == "__main__":
    unittest.main()
