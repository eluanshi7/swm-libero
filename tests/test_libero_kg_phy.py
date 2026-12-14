"""Offline dry-run tests for swm/libero_kg_phy.py (E-PHY-1 / E-PHY-2 preparation)."""
import unittest

from swm.libero_kg_phy import build_kg_kb, build_macro_kb, dry_run
from swm.pddl import write_domain, write_problem
from swm.libero_kg_phy import _mini_objs, _scene_state


class LiberoKgPhyTest(unittest.TestCase):
    def test_dry_run_compiles_pddl_and_avoids_blocked_grasp(self):
        res = dry_run()
        self.assertTrue(res["ok"])
        self.assertIn("kg_proposed", res["arms"])
        self.assertIn("macro", res["arms"])
        self.assertEqual(res["arms"]["prior"]["plan"][0][0], "pick_on")
        self.assertEqual(res["arms"]["kg_proposed"]["plan"][0][0], "close")
        self.assertEqual(res["arms"]["evolved"]["plan"][0][0], "close")

    def test_pddl_domain_and_problem_writers_accept_injected_kb(self):
        for kb in (build_kg_kb(), build_macro_kb()):
            D = kb.pddl()
            dom_text = write_domain(D)
            prob_text = write_problem(D, "t", _mini_objs(), _scene_state(kb),
                                      [("in", "bowl", "top_drawer"), ("closed_strict", "top_drawer")])
            self.assertIn("blocked_if_open", dom_text)
            self.assertIn(":goal", prob_text)

    def test_cli_module_imports_have_no_env_side_effects(self):
        import importlib
        import os
        for mod in ("swm.libero_evolve", "swm.libero_kg_phy", "swm.libero_leaderboard",
                    "swm.libero_macro_phy", "swm.project_render", "swm.sam3_check"):
            saved = {k: os.environ.pop(k, None) for k in ("SWM_STATE_MODEL", "SWM_LIBERO_ASSIST")}
            try:
                importlib.reload(importlib.import_module(mod))
                self.assertNotIn("SWM_STATE_MODEL", os.environ, mod)
                self.assertNotIn("SWM_LIBERO_ASSIST", os.environ, mod)
            finally:
                for k, v in saved.items():
                    if v is not None:
                        os.environ[k] = v


if __name__ == "__main__":
    unittest.main()
