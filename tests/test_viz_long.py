"""Long-horizon visualization case (swm/viz/case_long.py): every claim shown on the page is checked."""
import os
import unittest

from swm.predicates import seed_registry
from swm.viz.case_long import case_long


class LongTaskCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c = case_long(seed_registry())
        cls.d = {d["id"]: d for d in cls.c["demos"]}

    def test_repair_demo_learns_the_hidden_interlock(self):
        chk = self.c["check"]
        self.assertTrue(chk["d1_success"])
        self.assertEqual(chk["kb_distance_after"], 0)
        steps = self.d["d1"]["steps"]
        self.assertTrue(any(not s["success"] and s["action"] == "press_on" for s in steps))
        tags = {s["tag"] for s in steps}
        self.assertTrue({"重试", "干预", "干预下重试", "复现：撤回", "复现：重试"} <= tags)
        after = {r["action"]: r for r in self.c["rule_snapshots"][1]["rules"]}["press_on"]
        learned = [p for p in after["pre"] if p["status"] == "intervened"]
        self.assertEqual([p["lit"] for p in learned], [["not", "open", "?dev"]])
        before = {r["action"]: r for r in self.c["rule_snapshots"][0]["rules"]}["press_on"]
        self.assertNotIn(["not", "open", "?dev"], [p["lit"] for p in before["pre"]])

    def test_repaired_plan_runs_clean_and_disturbance_is_recovered(self):
        self.assertTrue(self.c["check"]["d2_success"])
        self.assertTrue(all(s["success"] for s in self.d["d2"]["steps"]))
        self.assertTrue(self.c["check"]["d3_success"])
        exo = [s for s in self.d["d3"]["steps"] if s["exo"]]
        self.assertEqual(len(exo), 1)
        self.assertFalse(self.c["check"]["d4_success"])          # open loop under the same disturbance
        self.assertTrue(any(not s["success"] for s in self.d["d4"]["steps"]))

    def test_partial_order_is_consistent_with_the_trace(self):
        pop = self.c["pop"]
        n = len(pop["steps"])
        pos = lambda x: -1 if x == "START" else (n if x == "GOAL" else x)
        for e in pop["edges"]:
            self.assertLess(pos(e["src"]), pos(e["dst"]), e)       # every constraint agrees with the plan order
        self.assertTrue(pop["unordered"])                          # some steps are free (two hands)
        self.assertIn([0, 1], pop["unordered"])                    # left takes the bottle ∥ right unscrews

    def test_subtask_transition_system_is_complete(self):
        ts = self.c["ts"]
        self.assertFalse(ts["truncated"])
        self.assertEqual(ts["stats"]["dead"], 0)
        self.assertTrue(ts["plan"])
        # the interlock prunes "press_on while the door is open"
        for e in ts["edges"]:
            if e["action"] == "press_on":
                src = ts["states"][e["src"]]["atoms"]
                self.assertNotIn(["open", "microwave"], src)


if __name__ == "__main__":
    unittest.main()


class LiberoCase(unittest.TestCase):
    """The LIBERO case is built from the recording in docs/libero/demo-episodes.json (no LIBERO needed)."""

    @classmethod
    def setUpClass(cls):
        from swm.viz.case_libero import DEMO, case_libero
        if not os.path.exists(DEMO):
            raise unittest.SkipTest("no LIBERO recording")
        cls.c = case_libero(seed_registry())

    def test_demos_match_the_recording(self):
        import json
        from swm.viz.case_libero import DEMO
        rec = {e["method"]: e for e in json.load(open(DEMO))["episodes"]}
        for d in self.c["demos"]:
            e = rec[d["id"]]
            self.assertEqual(len(d["states"]), len(d["steps"]) + 1)
            self.assertEqual(len(d["steps"]), len(e["log"]) - 1)
            self.assertEqual(d["kind"] == "demo", e["success"])
            self.assertEqual(sum(s["exo"] for s in d["steps"]), e["events"])

    def test_swm_recovers_and_open_loop_does_not(self):
        d = {x["id"]: x for x in self.c["demos"]}
        self.assertEqual(d["swm"]["kind"], "demo")
        self.assertEqual(d["open_loop"]["kind"], "failure")
        self.assertIn("重规划", [s["tag"] for s in d["swm"]["steps"]])

    def test_partial_order_is_consistent(self):
        pop = self.c["pop"]
        n = len(pop["steps"])
        pos = lambda x: -1 if x == "START" else (n if x == "GOAL" else x)
        for e in pop["edges"]:
            self.assertLess(pos(e["src"]), pos(e["dst"]))
