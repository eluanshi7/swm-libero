"""in_entry contract classifier (swm/contracts.py; docs/state-model.md §5, docs/pi05/contract-gate-plan.md)."""
import math
import unittest

import numpy as np

from swm.contracts import InEntry, rot_angle


def rz(deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


class InEntryTest(unittest.TestCase):
    def setUp(self):
        self.m = InEntry()
        self.m.add("pick", [0, 0, 0.14], rz(0), 0.0, "home")
        self.m.add("pick", [0, 0, 0.14], rz(35), 1.0, "funnel")

    def test_three_values_by_coverage(self):
        self.assertEqual(self.m.eval("pick", [0.01, 0, 0.14], rz(3))[0], "F")
        self.assertEqual(self.m.eval("pick", [0, 0.01, 0.14], rz(33))[0], "T")
        self.assertEqual(self.m.eval("pick", [0, 0, 0.14], rz(80))[0], "U")          # no data nearby
        self.assertEqual(self.m.eval("pick", [0.06, 0, 0.14], rz(0))[0], "U")        # object moved: relative pose differs
        self.assertEqual(self.m.eval("place", [0, 0, 0.14], rz(0))[0], "U")          # per skill, no sharing

    def test_mixed_neighbourhood_is_unknown(self):
        self.m.add("pick", [0, 0, 0.14], rz(1), 1.0, "home")
        self.assertEqual(self.m.eval("pick", [0, 0, 0.14], rz(0))[0], "U")            # mean 0.5

    def test_entry_orientation_and_angle(self):
        self.assertAlmostEqual(rot_angle(rz(0), rz(35)), 35.0, places=6)
        self.assertAlmostEqual(rot_angle(self.m.entry_orientation("pick"), rz(35)), 0.0, places=6)


if __name__ == "__main__":
    unittest.main()
