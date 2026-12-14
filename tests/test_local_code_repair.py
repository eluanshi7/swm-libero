"""Offline tests for swm/local_code_repair.py (whitelist validation + micro-op execution)."""
import unittest

import numpy as np

from swm.local_code_repair import execute_plan, validate_plan


class FakeRepairWorld:
    R0 = np.eye(3)
    movable = ("bowl",)

    def __init__(self):
        self.pos = np.array([0.0, 0.0, 1.0])
        self.obs = {"robot0_eef_quat": np.array([0.0, 0.0, 0.0, 1.0])}
        self.calls = []

    @property
    def eef(self):
        return self.pos

    def _q2m(self, q):
        return np.eye(3)

    def _g_target(self, name):
        return np.array([0.3, -0.1, 0.9])

    def transit(self, target, grip=-1.0, R_target=None):
        return self.move_to(target, grip)

    def move_to(self, target, grip=-1.0, max_steps=40, R_target=None):
        self.pos = np.asarray(target, dtype=float)
        self.calls.append(("move_to", round(float(self.pos[2]), 4)))

    def rotate_to(self, R_target, grip=-1.0, max_steps=60):
        self.calls.append(("rotate_to", grip))

    def gripper(self, sign, n=12, R_target=None):
        self.calls.append(("gripper", sign))

    def step(self, dpos, grip=1.0, R_target=None):
        self.calls.append(("step", grip))


class LocalCodeRepairTest(unittest.TestCase):
    def test_validate_plan_bounds(self):
        good = [{"tool": "descend", "dz": -0.02}, {"tool": "shift", "dx": 0.01, "dy": -0.02},
                {"tool": "tilt", "deg": 15}, {"tool": "twist", "deg": -45},
                {"tool": "gripper", "sign": -1}, {"tool": "settle", "steps": 10}, {"tool": "reobserve"}]
        self.assertIsNone(validate_plan(good))
        self.assertIsNotNone(validate_plan([{"tool": "python", "code": "import os"}]))
        self.assertIsNotNone(validate_plan([{"tool": "descend", "dz": -0.20}]))
        self.assertIsNotNone(validate_plan([{"tool": "twist", "deg": 360}]))
        self.assertIsNotNone(validate_plan([{"tool": "settle", "steps": 100}]))

    def test_execute_plan(self):
        w = FakeRepairWorld()
        ops = [{"tool": "descend", "dz": -0.03}, {"tool": "lift", "dz": 0.05},
               {"tool": "shift", "dx": 0.02, "dy": 0.0}, {"tool": "gripper", "sign": -1.0}]
        done = execute_plan(w, ops)
        self.assertEqual(done, ["descend", "lift", "shift", "gripper"])
        np.testing.assert_allclose(w.pos, [0.02, 0.0, 1.02], atol=1e-6)
        self.assertIsNone(validate_plan([{"tool": "move_to", "target": "dest", "above": 0.08, "grip": -1}]))
        self.assertIsNone(validate_plan([{"tool": "move_to", "target": "knob", "above": 0.08}]))
        done = execute_plan(w, [{"tool": "move_to", "target": "dest", "above": 0.08, "grip": -1}],
                            dest="stove")
        self.assertEqual(done, ["move_to"])
        np.testing.assert_allclose(w.pos, [0.3, -0.1, 0.98], atol=1e-6)


if __name__ == "__main__":
    unittest.main()
