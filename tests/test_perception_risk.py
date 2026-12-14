"""Draft wrong-side table for perception errors (docs/state-model.md §12.6, swm/perception_risk.py)."""
import unittest

from swm.perception_risk import FN, FP, REASON, RIGHT, TABLE, WRONG, wrong_side


class WrongSide(unittest.TestCase):
    def test_goal_atoms(self):
        g = [("on", "bowl", "plate")]
        self.assertEqual(wrong_side(("on", "bowl", "plate"), FP, g)[0], WRONG)      # S2 stops, task not done
        self.assertEqual(wrong_side(("on", "bowl", "plate"), FN, g)[0], RIGHT)      # S2 redoes
        self.assertEqual(wrong_side(("on", "bowl", "plate"), FP, [])[0], RIGHT)     # not a goal: only steps
        g = [("on", "plate", "stove_front")]                                        # at(x, stove_front), asked as on
        self.assertEqual(wrong_side(("on", "plate", "stove_front"), FP, g)[0], WRONG)

    def test_drawers(self):
        put = [("in", "bowl", "top_drawer")]
        self.assertEqual(wrong_side(("open", "top_drawer"), FP, put)[0], WRONG)     # placed into a closed drawer
        self.assertEqual(wrong_side(("open", "top_drawer"), FN, put)[0], RIGHT)
        self.assertEqual(wrong_side(("open", "bottom_drawer"), FP, put)[0], RIGHT)  # the task does not use it
        self.assertEqual(wrong_side(("open", "middle_drawer"), FP, [("open", "middle_drawer")])[0], WRONG)
        self.assertEqual(wrong_side(("closed", "top_drawer"), FP, [("closed", "top_drawer")])[0], WRONG)
        self.assertEqual(wrong_side(("closed", "top_drawer"), FP, put)[0], RIGHT)

    def test_stove_and_hand(self):
        off = [("not", "device_on", "stove")]
        self.assertEqual(wrong_side(("device_on", "stove"), FN, off)[0], WRONG)     # on seen as off: "done"
        self.assertEqual(wrong_side(("device_on", "stove"), FP, off)[0], RIGHT)
        self.assertEqual(wrong_side(("device_on", "stove"), FP, [("device_on", "stove")])[0], WRONG)
        for g in ([], off, [("on", "bowl", "plate")]):
            self.assertEqual(wrong_side(("in_hand", "right", "cheese"), FN, g)[0], WRONG)
            self.assertEqual(wrong_side(("in_hand", "right", "cheese"), FP, g)[0], RIGHT)

    def test_reasons_and_table(self):
        for atom in (("on", "x", "s"), ("open", "top_drawer"), ("in_hand", "right", "x"), ("device_on", "stove")):
            for e in (FN, FP):
                self.assertIn(wrong_side(atom, e, [])[1], REASON)
        self.assertTrue(all(len(r) == 4 for r in TABLE))
        with self.assertRaises(ValueError):
            wrong_side(("on", "x", "s"), "both", [])


if __name__ == "__main__":
    unittest.main()
