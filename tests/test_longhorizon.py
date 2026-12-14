"""Long-horizon evaluation (DESIGN §10.5): task generation, executor / disturbance model, methods."""
import random
import unittest

from swm.longhorizon import (BINS, OBJECTS, Planner, chart_html, disturb, disturbances, knowledge_base, make_tasks,
                             experiment, merge_shards, run, sample_goal, scene, summarize)
from swm.pddl import find_fast_downward
from swm.repair import satisfied

HAS_FD = find_fast_downward() is not None


@unittest.skipUnless(HAS_FD, "Fast Downward unavailable: in-process A* fallback cannot solve 16-30 step tasks")
class LongHorizon(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kb = knowledge_base()
        cls.pl = Planner(cls.kb, OBJECTS)
        cls.tasks = make_tasks(2, 7, cls.kb, cls.pl)

    def test_tasks_cover_every_length_bin_with_valid_plans(self):
        self.assertEqual({tuple(t["bin"]) for t in self.tasks}, set(BINS))
        for t in self.tasks:
            self.assertTrue(self.kb.validate(t["init"], t["plan"], t["goal"], OBJECTS)[0])

    def test_perfect_world_every_method_succeeds(self):
        for t in self.tasks:
            for m in ("open_loop", "step_retry", "swm"):
                r = run(m, self.kb, OBJECTS, t["init"], t["goal"], t["plan"], self.pl, 1.0, 0.0, random.Random(0), 999)
                self.assertTrue(r["success"], (m, t["L"]))

    def test_open_loop_decays_like_p_to_the_L(self):
        t = max(self.tasks, key=lambda t: t["L"])
        k = sum(run("open_loop", self.kb, OBJECTS, t["init"], t["goal"], t["plan"], self.pl, 0.9, 0.0,
                    random.Random(s), 999)["success"] for s in range(200))
        self.assertLess(abs(k / 200 - 0.9 ** t["L"]), 0.08)

    def test_closed_loop_absorbs_disturbances_that_break_the_others(self):
        long = [t for t in self.tasks if t["L"] >= 16]
        res = {m: [run(m, self.kb, OBJECTS, t["init"], t["goal"], t["plan"], self.pl, 0.9, 0.1, random.Random(s),
                       3 * t["L"] + 10)["success"] for t in long for s in range(4)] for m in ("step_retry", "swm")}
        self.assertEqual(sum(res["swm"]), len(res["swm"]))
        self.assertLess(sum(res["step_retry"]), len(res["step_retry"]))

    def test_disturbances_keep_invariants_and_spare_held_items(self):
        rng = random.Random(3)
        s = self.kb.derive(scene(rng), OBJECTS)
        for _ in range(150):
            acts = self.kb.applicable(s, OBJECTS)
            a, args = rng.choice(acts)
            s = self.kb.step(s, a, args, OBJECTS)
            held = {x[2] for x in s.relations if x[0] == "in_hand"}
            for kind, eargs in disturbances(s):
                self.assertNotIn(eargs[0], held)
            s2, _ = disturb(self.kb, OBJECTS, s, rng)
            self.assertEqual(self.kb.invariant_violations(s2, OBJECTS), [])
            s = s2

    def test_chart_embeds_the_summary(self):
        rows = [{"method": m, "p": 0.9, "q": 0.0, "task": t["id"], "L": t["L"], "bin": list(t["bin"]),
                 **run(m, self.kb, OBJECTS, t["init"], t["goal"], t["plan"], self.pl, 0.9, 0.0, random.Random(0), 99)}
                for t in self.tasks[:3] for m in ("open_loop", "step_retry", "swm")]
        html = chart_html({"config": {"per_bin": 2, "planner": "x"}, "summary": summarize(rows)}, rows=(0.9,), cols=(0.0,))
        self.assertNotIn("__DATA__", html)
        self.assertNotIn("__SUB__", html)
        self.assertIn('"method": "swm"', html)

    def test_shard_merge_recovers_full_result(self):
        import os, tempfile
        tmp = tempfile.mkdtemp()
        kw = dict(per_bin=1, seed=3, ps=(1.0,), qs=(0.0,))
        full = experiment(outdir=os.path.join(tmp, "full"), **kw)
        s0 = experiment(outdir=os.path.join(tmp, "full"), shard="0/2", **kw)
        s1 = experiment(outdir=os.path.join(tmp, "full"), shard="1/2", **kw)
        merged = merge_shards(outdir=os.path.join(tmp, "full"), k=2)
        self.assertEqual(len(full["rows"]), len(s0["rows"]) + len(s1["rows"]))
        self.assertEqual(len(full["rows"]), len(merged["rows"]))
        key = lambda r: (r["method"], r["p"], r["q"], r["task"], r["success"], r["steps"])
        self.assertEqual(sorted(map(key, full["rows"])), sorted(map(key, merged["rows"])))
        self.assertEqual(merged["summary"], full["summary"])

    def test_goals_are_reachable_compositions(self):
        rng = random.Random(1)
        for _ in range(10):
            goal = sample_goal(rng)
            items = [g[1] for g in goal if g[0] in ("in", "hanging")]
            self.assertEqual(len(items), len(set(items)))          # one module per item
            init = scene(rng)
            if goal and not satisfied(self.kb.derive(init, OBJECTS), goal):
                self.assertIsNotNone(self.pl(init, goal))


if __name__ == "__main__":
    unittest.main()
