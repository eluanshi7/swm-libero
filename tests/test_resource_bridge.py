"""Offline tests for swm/resource_bridge.py (KG template retrieval + GaP SKILL.md export)."""
import os
import tempfile
import unittest

from swm.ontology_eval import MANUALS, suite
from swm.resource_bridge import export_all, is_a, retrieve_template, skill_bundle
from swm.hier_loop import TRANSLATOR


class ResourceBridgeTest(unittest.TestCase):
    def test_is_a_hierarchy(self):
        self.assertTrue(is_a("tank_cover", "cover"))
        self.assertTrue(is_a("basket", "drawer"))
        self.assertFalse(is_a("bowl", "cover"))

    def test_auto_retrieval_matches_suite_and_kettle(self):
        for case in suite():
            chosen = retrieve_template(case["objs"], MANUALS[case["id"]], case["trace"])
            self.assertEqual(chosen, case["template"], case["id"])
        kettle_objs = {"kettle": "fixture", "button_k": "fixture", "lid": "fixture"}
        chosen = retrieve_template(kettle_objs, "【电热水壶】壶盖打开时温控联锁阻止加热，按下开关无效。",
                                   "open(kettle) 时按 button_k 无法加热")
        self.assertEqual(chosen, "T1_safety_interlock")

    def test_export_skill_bundles(self):
        with tempfile.TemporaryDirectory() as tmp:
            info = export_all(tmp)
            self.assertEqual(info["skills"], len(TRANSLATOR))
            self.assertTrue(os.path.exists(os.path.join(tmp, "robot-kg.json")))
            for skill in TRANSLATOR:
                p = os.path.join(tmp, "skills", skill, "SKILL.md")
                self.assertTrue(os.path.exists(p))
                with open(p, encoding="utf-8") as f:
                    text = f.read()
                self.assertIn(f"name: {skill}", text)
                self.assertIn("Use when", text)
                self.assertIn("exit_conditions:", text)


if __name__ == "__main__":
    unittest.main()
