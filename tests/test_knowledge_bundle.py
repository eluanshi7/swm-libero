"""Offline tests for swm/knowledge_bundle.py (dual-channel KG runtime loading)."""
import os
import unittest

from swm.knowledge_bundle import apply_recipes_to_env, apply_recipes_to_world, diagnose, load_bundle
from swm.libero_kg import build_kg


class KnowledgeBundleTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = build_kg()

    def test_dual_channels_present(self):
        self.assertEqual(self.bundle["name"], "swm-libero-ontology-v1.1")
        self.assertIn("manual_prior", self.bundle["channels"])
        self.assertIn("embodied_distilled", self.bundle["channels"])
        ch = {r["id"]: r["channel"] for r in self.bundle["libero_rules"]}
        self.assertEqual(ch["L1_drawer_sweep_block"], "manual_prior")
        self.assertEqual(ch["L9_thin_site_under_semantics"], "embodied_distilled")
        self.assertEqual(ch["L10_strict_turnoff_contact_sweep"], "embodied_distilled")

    def test_apply_recipes_to_world_matches_frozen_v6_flags(self):
        class DummyWorld:
            PROFILE = "v0"
            MARGIN = 0
            PLACE_LOW = 0
            KNOB_SEAT = 0
            KNOB_OFF_SWEEP = 0.0
            GRASP = 0
            CLEAR = 0

        w = DummyWorld()
        applied = apply_recipes_to_world(w, self.bundle)
        self.assertEqual(w.PROFILE, "fast")
        self.assertEqual(w.KNOB_OFF_SWEEP, 1.2)
        self.assertIsInstance(w.KNOB_OFF_SWEEP, float)
        self.assertEqual(w.MARGIN, 1)
        self.assertEqual(w.PLACE_LOW, 1)
        self.assertEqual(w.GRASP, 1)
        self.assertEqual(w.CLEAR, 1)
        apply_recipes_to_world(w, self.bundle, overrides={"SWM_LIBERO_KNOB_OFF_SWEEP": "0.8"})
        self.assertEqual(w.KNOB_OFF_SWEEP, 0.8)
        self.assertEqual(applied["KNOB_OFF_SWEEP"], 1.2)

    def test_apply_recipes_to_env_respects_existing(self):
        env = {"SWM_LIBERO_MARGIN": "0"}
        applied = apply_recipes_to_env(self.bundle, env=env)
        self.assertEqual(env["SWM_LIBERO_MARGIN"], "0")
        self.assertEqual(env["SWM_LIBERO_KNOB_OFF_SWEEP"], "1.2")
        self.assertEqual(applied["SWM_LIBERO_MARGIN"], "0")

    def test_diagnose_returns_triage_and_negative_lessons(self):
        res = diagnose({"thin_site_ceiling": True}, self.bundle)
        self.assertEqual(res["diagnosis"]["id"], "D9_thin_site_ceiling_misjudge")
        self.assertIn("anti_pattern", res["diagnosis"])
        self.assertGreaterEqual(len(res["negative_results"]), 4)

    def test_load_exported_json(self):
        b = load_bundle()
        self.assertTrue(b["name"].startswith("swm-libero-ontology-v1."))


if __name__ == "__main__":
    unittest.main()
