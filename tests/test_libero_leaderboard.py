"""Offline compliance tests for swm/libero_leaderboard.py."""
import os
import unittest
from unittest.mock import patch

from swm.libero_leaderboard import COMPLIANCE_FLAGS, check_compliance, dry_run


class LiberoLeaderboardTest(unittest.TestCase):
    def test_dry_run_all_10_goals_translate_cleanly(self):
        with patch.dict(os.environ):
            res = dry_run()
        self.assertTrue(res["ok"], res["mismatches"])
        self.assertEqual(res["n_tasks"], 10)
        for k, v in COMPLIANCE_FLAGS.items():
            self.assertEqual(res["flags"][k], v)

    def test_non_compliant_flag_rejected(self):
        with patch.dict(os.environ, {"SWM_SKILL_GEOM": "gt"}):
            with self.assertRaises(RuntimeError):
                check_compliance()


if __name__ == "__main__":
    unittest.main()
