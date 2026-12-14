"""LIBERO world (DESIGN §10.6): scripted skills, observation, episodes. Needs LIBERO (.venv-libero):
    MUJOCO_GL=disable .venv-libero/bin/python -m unittest tests.test_libero
Skipped wherever LIBERO is not installed. The visualizer case built from recordings is tested in
tests/test_viz_long.py and does not need LIBERO."""
import importlib.util
import os
import unittest

os.environ.setdefault("MUJOCO_GL", "disable")
HAS_LIBERO = importlib.util.find_spec("libero") is not None and importlib.util.find_spec("robosuite") is not None


@unittest.skipUnless(HAS_LIBERO, "LIBERO not installed (use .venv-libero)")
class LiberoSkills(unittest.TestCase):
    def test_nine_skills_in_physics(self):
        from swm.libero_world import LiberoWorld
        w = LiberoWorld(seed=0)
        expect = [("open", ("right", "top_drawer"), ("open", "top_drawer")),
                  ("pick_on", ("right", "bowl", "table"), ("in_hand", "right", "bowl")),
                  ("place_in", ("right", "bowl", "top_drawer"), ("in", "bowl", "top_drawer")),
                  ("close", ("right", "top_drawer"), ("closed", "top_drawer")),
                  ("rotate_on", ("right", "knob", "stove"), ("device_on", "stove")),
                  ("pick_on", ("right", "cheese", "table"), ("in_hand", "right", "cheese")),
                  ("place_on", ("right", "cheese", "plate"), ("on", "cheese", "plate")),
                  ("pick_on", ("right", "wine", "table"), ("in_hand", "right", "wine")),
                  ("place_on", ("right", "wine", "cabinet_top"), ("on", "wine", "cabinet_top"))]
        for a, args, fact in expect:
            w.execute(a, args)
            self.assertIn(fact, w.observe().relations, (a, args))
        s = w.observe().relations                                  # earlier effects persist
        self.assertIn(("in", "bowl", "top_drawer"), s)
        self.assertIn(("closed", "top_drawer"), s)

    def test_articulated_joint_follows_only_a_free_hand(self):
        from swm.libero_world import LiberoWorld
        w = LiberoWorld(seed=0)
        w.execute("pick_on", ("right", "bowl", "table"))
        self.assertIn(("in_hand", "right", "bowl"), w.observe().relations)
        w.execute("open", ("right", "top_drawer"))                 # holding the bowl: no grasp on the handle
        self.assertNotIn(("open", "top_drawer"), w.observe().relations)


@unittest.skipUnless(HAS_LIBERO, "LIBERO not installed (use .venv-libero)")
class LiberoEpisodes(unittest.TestCase):
    GOAL = [("on", "cheese", "plate"), ("device_on", "stove")]

    def test_every_method_succeeds_without_noise(self):
        from swm.libero_eval import run_episode
        for m in ("open_loop", "step_retry", "swm"):
            r = run_episode(m, self.GOAL, 3, 1.0, 0.0, 30)
            self.assertTrue(r["success"], m)
            self.assertEqual(r["steps"], r["L"])

    def test_disturbance_is_recovered_by_swm_only(self):
        from swm.libero_eval import run_episode
        # frequent disturbances; a given seed may not hit anything the task needs, so look at several
        res = {m: [run_episode(m, self.GOAL, s, 1.0, 0.5, 30) for s in range(3, 7)] for m in ("open_loop", "swm")}
        self.assertTrue(all(r["success"] for r in res["swm"]))
        self.assertGreater(sum(r["events"] for r in res["swm"]), 0)
        self.assertLess(sum(r["success"] for r in res["open_loop"]), len(res["open_loop"]))

    def test_noop_and_disturbance_keep_a_held_item(self):
        import random
        from swm.libero_eval import Episode
        ep = Episode(0)
        ep.w.execute("rotate_on", ("right", "knob", "stove"))
        ep.w.execute("pick_on", ("right", "bowl", "table"))
        ep.act("place_on", ("right", "bowl", "plate"), 0.0, random.Random(0))   # p = 0: injected no-op
        self.assertIn(("in_hand", "right", "bowl"), ep.observe().relations)
        self.assertEqual(ep.disturbances(ep.observe()), [("switch_off", "stove")])
        ep.disturb(random.Random(0))
        s = ep.observe().relations
        self.assertNotIn(("device_on", "stove"), s)
        self.assertIn(("in_hand", "right", "bowl"), s)

    def test_s2_drawer_thresholds(self):
        from swm.libero_eval import Episode
        ep = Episode(0)
        self.assertIn(("closed", "top_drawer"), ep.observe().relations)   # q = 0.000 at reset
        ep.w.execute("open", ("right", "top_drawer"))
        self.assertIn(("open", "top_drawer"), ep.observe().relations)


if __name__ == "__main__":
    unittest.main()


@unittest.skipUnless(HAS_LIBERO, "LIBERO not installed (use .venv-libero)")
class LiberoPerception(unittest.TestCase):
    """§10.9: the geometric perceiver (ray-cast RGB-D + masks, no object poses) agrees with the oracle."""

    def test_perceived_state_matches_oracle(self):
        from swm.libero_eval import Episode
        from swm.libero_perception import DEFAULT_TH, Perceiver, grounded_atoms
        ep = Episode(0, reuse=False)
        steps = [None, ("open", ("right", "top_drawer")), ("pick_on", ("right", "bowl", "table")),
                 ("place_in", ("right", "bowl", "top_drawer")), ("close", ("right", "top_drawer"))]
        for st in steps:
            if st:
                ep.w.execute(*st)
            T, U = Perceiver(ep.w, DEFAULT_TH).perceive()
            O = ep.oracle().relations
            wrong = [a for a in grounded_atoms() if a[0] != "device_on" and a not in U and (a in T) != (a in O)]
            self.assertEqual(wrong, [], st)
        # the bowl is shut inside the drawer now: unseen, so unknown per frame — inertia keeps it
        self.assertIn(("in", "bowl", "top_drawer"), U | T)
