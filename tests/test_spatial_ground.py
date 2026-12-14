"""Offline tests for swm/spatial_ground.py."""
import unittest

import numpy as np

from swm.spatial_ground import ground_spatial_goal, resolve_target_bowl, spatial_objects


class SpatialGroundTest(unittest.TestCase):
    def setUp(self):
        self.centers = {
            "bowl_1": np.array([0.05, 0.02, 0.90]),
            "bowl_2": np.array([-0.22, 0.18, 1.05]),
            "plate": np.array([-0.10, -0.02, 0.90]),
            "ramekin": np.array([0.18, 0.04, 0.92]),
            "cookies": np.array([-0.25, 0.15, 0.95]),
            "stove": np.array([0.35, -0.15, 0.95]),
            "cabinet_top": np.array([-0.30, 0.25, 1.00]),
        }

    def test_between_plate_and_ramekin(self):
        bid, margin = resolve_target_bowl(
            "Pick the akita black bowl between the plate and the ramekin and place it on the plate", self.centers)
        self.assertEqual(bid, "bowl_1")
        self.assertGreater(margin, 0.05)

    def test_on_stove_and_cabinet(self):
        c = dict(self.centers, bowl_1=np.array([0.34, -0.14, 0.97]))
        bid, _ = resolve_target_bowl("Pick the black bowl on the stove and place it on the plate", c)
        self.assertEqual(bid, "bowl_1")
        c2 = dict(self.centers, bowl_2=np.array([-0.30, 0.25, 1.04]))
        bid2, _ = resolve_target_bowl("Pick the black bowl on the wooden cabinet and place it on the plate", c2)
        self.assertEqual(bid2, "bowl_2")

    def test_ground_spatial_goal_fake_world(self):
        def sphere(cx, cy, z, r=0.04):
            u = np.linspace(0, 2 * np.pi, 40)
            return np.column_stack([cx + r * np.cos(u), cy + r * np.sin(u), np.full(40, z)])

        class FakeWorld:
            def _pc(self):
                return {"C": {
                    "bowl": sphere(0.05, 0.02, 0.90),
                    "bowl_2": sphere(-0.25, 0.15, 0.90),
                    "plate": sphere(-0.10, -0.02, 0.89, r=0.08),
                    "cookies": sphere(-0.25, 0.15, 0.93, r=0.05),
                    "ramekin": sphere(0.18, 0.04, 0.91, r=0.05),
                }}
        task = {"language": "Pick the black bowl next to the cookie box and place it on the plate",
                "goal": [("on", "bowl", "plate")]}
        goal, bid, margin = ground_spatial_goal(FakeWorld(), task)
        self.assertEqual(bid, "bowl_2")
        self.assertIn(("on", "bowl_2", "plate"), goal)
        self.assertNotIn("cheese", spatial_objects())

    def test_missing_landmark(self):
        bid, margin = resolve_target_bowl("Pick the bowl on the ramekin and place it on the plate", {"bowl_1": np.zeros(3)})
        self.assertIsNone(bid)
        self.assertIsNone(margin)


if __name__ == "__main__":
    unittest.main()
