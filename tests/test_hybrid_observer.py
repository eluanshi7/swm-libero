"""HybridObserver (swm/hybrid_observer.py): point-cloud + proprioception fill atoms outside the VLM vocabulary."""
import unittest
from unittest.mock import patch

import numpy as np

from swm import state_model as SM
from swm.hybrid_observer import HybridObserver
from swm.state import SymbolicState


class FakeHybridWorld:
    def __init__(self):
        self.steps = 5
        self.env = type("E", (), {"sim": type("S", (), {"data": type("D", (), {"time": 1.0})()})()})()
        self.executed = []

    def execute(self, action, args):
        self.executed.append((action, tuple(args)))

    def N(self, name):
        return name

    def body_pos(self, name):
        return np.array([0.0, 0.0, 0.9])


class FakeVLM:
    def __init__(self, world, objects=None):
        self.base = SymbolicState(frozenset({("on", "bowl", "stove"), ("closed", "top_drawer")}),
                                  frozenset({("at", "bowl", "stove_cook"), ("centered", "bowl", "plate"),
                                             ("closed_strict", "top_drawer"), ("device_off_strict", "stove")}))

    def __call__(self, world=None, atoms=None):
        return self.base


def _cloud(cx, cy, z0=0.90, z1=0.98, n=200):
    rng = np.random.RandomState(0)
    xy = rng.uniform(-0.03, 0.03, (n, 2)) + [cx, cy]
    z = rng.uniform(z0, z1, (n, 1))
    return np.hstack([xy, z])


class HybridObserverTest(unittest.TestCase):
    def setUp(self):
        self.clouds = {}
        p = patch("swm.hybrid_observer.G.ray_clouds", side_effect=lambda w: self.clouds)
        p.start()
        self.addCleanup(p.stop)
        p2 = patch.object(HybridObserver, "_scene_for", return_value=None)
        p2.start()
        self.addCleanup(p2.stop)

    def _obs(self, clouds, base=None):
        self.clouds = clouds
        w = FakeHybridWorld()
        with patch("swm.hybrid_observer.VlmObserver", FakeVLM):
            obs = HybridObserver(w, {})
        obs.vlm = FakeVLM(w)
        if base is not None:
            obs.vlm.base = base
        return obs, w

    def test_same_step_observation_is_cached(self):
        class CountingVLM(FakeVLM):
            calls = 0

            def __call__(self, world=None, atoms=None):
                CountingVLM.calls += 1
                return super().__call__(world, atoms)

        with patch("swm.hybrid_observer.VlmObserver", CountingVLM):
            obs = HybridObserver(FakeHybridWorld(), {})
        atoms = [("closed_strict", "top_drawer")]
        s1 = obs(atoms=atoms)
        s2 = obs(atoms=atoms)
        self.assertEqual(CountingVLM.calls, 1)
        self.assertEqual(s1.relations, s2.relations)
        obs.w.steps += 1
        obs(atoms=atoms)
        self.assertEqual(CountingVLM.calls, 2)

    def test_at_and_centered_from_point_cloud(self):
        base = SymbolicState(frozenset({("on", "bowl", "stove")}),
                             frozenset({("at", "bowl", "stove_cook"), ("centered", "bowl", "plate")}))
        obs, _ = self._obs({"bowl": _cloud(0.20, 0.10), "plate": _cloud(0.201, 0.101)}, base)
        with patch("swm.hybrid_observer.SM._under", return_value=(0.04, 0.02)), \
             patch("swm.hybrid_observer.SM._site_frame", return_value=(np.zeros(3), np.eye(3), np.ones(3))), \
             patch("swm.hybrid_observer.HybridObserver._scene_for", return_value=type("S", (), {"th": SM.Thresholds(), "site": {"stove_cook": 0}})()):
            out = obs(atoms=[("at", "bowl", "stove_cook"), ("centered", "bowl", "plate")])
        self.assertIn(("at", "bowl", "stove_cook"), out.relations)
        self.assertIn(("centered", "bowl", "plate"), out.relations)

    def test_at_thin_support_region_uses_under_height_semantics(self):
        base = SymbolicState(frozenset({("on", "bowl", "stove")}),
                             frozenset({("at", "bowl", "stove_cook")}))
        obs, _ = self._obs({"bowl": _cloud(0.20, 0.10)}, base)
        scene = type("S", (), {"th": SM.Thresholds(), "site": {"stove_cook": 0}})()
        with patch("swm.hybrid_observer.SM._site_frame",
                   return_value=(np.array([0.2, 0.1, 0.898]), np.eye(3), np.array([0.075, 0.075, 0.002]))), \
             patch("swm.hybrid_observer.ITEM_ORIGIN", {"bowl": (0.0, 0.0, 0.0)}), \
             patch("swm.hybrid_observer.HybridObserver._scene_for", return_value=scene):
            obs._item_cache = None
            out = obs(atoms=[("at", "bowl", "stove_cook")])
        self.assertIn(("at", "bowl", "stove_cook"), out.relations)

    def test_missing_item_cloud_stays_unknown(self):
        obs, _ = self._obs({})
        with patch("swm.hybrid_observer.HybridObserver._scene_for", return_value=type("S", (), {"th": SM.Thresholds(), "site": {"stove_cook": 0}})()):
            out = obs(atoms=[("at", "bowl", "stove_cook")])
        self.assertNotIn(("at", "bowl", "stove_cook"), out.relations)
        self.assertIn(("at", "bowl", "stove_cook"), out.unknown)

    def test_proprioceptive_hard_stop_for_closed_strict_and_knob_off(self):
        obs, w = self._obs({"cabinet": _cloud(0.0, -0.2)})
        w.execute("close", ("right", "top_drawer"))
        w.execute("rotate_off", ("right", "knob", "stove"))
        with patch("swm.hybrid_observer.G.drawer_q_estimate", return_value=0.0017):
            out = obs(atoms=[("closed_strict", "top_drawer"), ("device_off_strict", "stove")])
        self.assertIn(("closed_strict", "top_drawer"), out.relations)
        self.assertIn(("device_off_strict", "stove"), out.relations)
        # reopening invalidates the proprioceptive closure flag
        w.execute("open", ("right", "top_drawer"))
        obs.vlm.base = SymbolicState(frozenset({("open", "top_drawer")}), frozenset())
        with patch("swm.hybrid_observer.G.drawer_q_estimate", return_value=-0.15):
            out2 = obs(atoms=[("closed_strict", "top_drawer")])
        self.assertNotIn(("closed_strict", "top_drawer"), out2.relations)
        self.assertNotIn(("closed_strict", "top_drawer"), out2.unknown)   # VLM already decided open=True


if __name__ == "__main__":
    unittest.main()
