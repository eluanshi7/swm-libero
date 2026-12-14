"""Offline checks for swm/semantic_probe35b.py (macro compilation + side-effect judge)."""
import unittest

from swm.semantic_probe35b import _macro_scene, compile_macro_proposal, judge_side_effect


class SemanticProbe35BTest(unittest.TestCase):
    def test_macro_oracle_compiles_and_shortens_plan(self):
        dom, objs, s = _macro_scene()
        prop = {
            "name": "stow_and_close",
            "params": [["?h", "hand"], ["?x", "item"], ["?s", "thing"], ["?d", "thing"]],
            "body": [
                ["open", {"?h": "?h", "?x": "?d"}],
                ["pick_on", {"?h": "?h", "?x": "?x", "?s": "?s"}],
                ["place_in", {"?h": "?h", "?x": "?x", "?d": "?d"}],
                ["close", {"?h": "?h", "?x": "?d"}],
            ],
        }
        res = compile_macro_proposal(prop, dom, objs, s)
        self.assertTrue(res["compiled"], res)
        self.assertTrue(res["replay_equal"], res)
        self.assertTrue(res["shortens_plan"], res)
        self.assertEqual(res["macro_plan"][0][0], "stow_and_close")
        self.assertEqual(res["macro_plan"][0][1][1:], ("plate", "table", "drawer"))

    def test_side_effect_judge(self):
        self.assertTrue(judge_side_effect({"action": "open", "delete": [["in_hand", "?h", "?x"]]}))
        self.assertFalse(judge_side_effect({"action": "close", "delete": [["in_hand", "?h", "?x"]]}))
        self.assertFalse(judge_side_effect(None))


if __name__ == "__main__":
    unittest.main()
