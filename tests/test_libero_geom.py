"""Geometry line skill switches (2026-12-06): the defaults stay bit-identical, the new switches stay anchored.

    MUJOCO_GL=disable .venv-libero/bin/python -m unittest tests.test_libero_geom

Golden values: tools/geom/golden.py on commit bcb62f8 (before SWM_LIBERO_MARGIN / SWM_LIBERO_GRASP existed) and on
the commit adding these tests gave the same lines, with the contact-only skills and with the sticky-grasp assist.
They are exact hashes of MuJoCo's qpos, so they hold only for the Mac's .venv-libero (mujoco 2.3.7, robosuite
1.4.0); elsewhere the case is skipped. Skipped wherever LIBERO is not installed."""
import importlib.util
import os
import unittest

import numpy as np

os.environ.setdefault("MUJOCO_GL", "disable")
HAS_LIBERO = importlib.util.find_spec("libero") is not None and importlib.util.find_spec("robosuite") is not None


def _versions():
    import mujoco
    import robosuite
    return mujoco.__version__, robosuite.__version__


GOLDEN = {  # (skill, object, control steps, sha1(qpos)[:12]) after each skill of tools.geom.golden.SEQUENCE
    0: [("open", "top_drawer", 168, "3b2e991fe1de"), ("pick_on", "bowl", 404, "f61946d9595b"),
        ("place_in", "bowl", 549, "ee32d693060f"), ("close", "top_drawer", 828, "1daab3ea9898"),
        ("rotate_on", "knob", 1095, "ab1bbffbd4e7"), ("rotate_off", "knob", 1334, "121b5f79a167"),
        ("open", "middle_drawer", 1556, "29b586942b97"), ("close", "middle_drawer", 1870, "b9068e8f7937"),
        ("pick_on", "cheese", 2114, "6bd9a15adb16"), ("place_on", "cheese", 2234, "b3766da4adba")],
    1: [("open", "top_drawer", 335, "59a007257b7c"), ("pick_on", "bowl", 560, "3963c94ea884"),
        ("place_in", "bowl", 707, "3e191429964c"), ("close", "top_drawer", 980, "ead64448e726"),
        ("rotate_on", "knob", 1256, "2986882e03f7"), ("rotate_off", "knob", 1505, "de7b9a30c553"),
        ("open", "middle_drawer", 1949, "dfc319677646"), ("close", "middle_drawer", 2217, "f69d49a3c697"),
        ("pick_on", "cheese", 2461, "3f597b5c9c3a"), ("place_on", "cheese", 2581, "0a510bc9f182")],
}


@unittest.skipUnless(HAS_LIBERO, "LIBERO not installed (use .venv-libero)")
class GeomSkillSwitches(unittest.TestCase):
    def setUp(self):
        from swm.libero_world import LiberoWorld
        self.W = LiberoWorld
        self.saved = {k: getattr(LiberoWorld, k) for k in ("ASSIST", "MARGIN", "GRASP", "PROFILE")}

    def tearDown(self):
        for k, v in self.saved.items():
            setattr(self.W, k, v)

    def test_defaults_bit_identical(self):
        if _versions() != ("2.3.7", "1.4.0"):
            self.skipTest(f"golden hashes are for mujoco 2.3.7 / robosuite 1.4.0, not {_versions()}")
        from tools.geom.golden import run
        self.W.MARGIN, self.W.GRASP, self.W.PROFILE = 0, 0, os.environ.get("SWM_LIBERO_SKILLS", "v0")
        if self.W.PROFILE != "v0":
            self.skipTest("golden values use the default skill profile v0")
        for assist in (0, 1):
            self.W.ASSIST = assist
            with self.subTest(assist=assist):
                self.assertEqual(run(), GOLDEN[assist])

    def test_geometric_bowl_grasp_matches_the_old_constants(self):
        """SWM_LIBERO_GRASP=1 places the pinch by the bowl's size; on LIBERO's own bowl it must give the constants
        every run so far used: 3.2 cm toward +y from the centre, 0.5 cm above the body origin."""
        w = self.W(seed=0)
        r, h = w.rim("bowl")
        self.assertAlmostEqual(r - 0.015, 0.032, delta=0.0005)
        self.assertAlmostEqual(h - 0.047, 0.005, delta=0.0005)



class StateModelStatics(unittest.TestCase):
    """statics(sm=True): the state-model vocabulary of docs/state-model-item10.md §2; sm=False stays as it was."""

    def test_regions_and_fits(self):
        from swm.libero_scene import statics
        old, new = statics(pro=True, prior="generic"), statics(pro=True, prior="generic", sm=True)
        self.assertEqual(old - new, {("surface", "stove_front")})          # only the region stops being a support
        for r, s in (("stove_cook", "stove"), ("cabinet_top_side", "cabinet_top"), ("rack_region", "rack"),
                     ("stove_front", "table")):
            self.assertIn(("region", r), new)
            self.assertIn(("region_of", r, s), new)
            self.assertIn(("in_reach", "right", r), new)
        self.assertIn(("can_place", "bowl", "stove_cook"), new)
        self.assertIn(("can_place", "plate", "stove_front"), new)
        strict = statics(pro=True, prior="strict", sm=True)                 # regions follow their supports
        self.assertIn(("can_place", "wine", "rack_region"), strict)
        self.assertNotIn(("can_place", "bowl", "rack_region"), strict)
        self.assertIn(("fits_open", "bowl", "top_drawer"), new)            # measured (fits-v1, fits-sm)
        for d in ("middle_drawer", "bottom_drawer"):                        # wedged under the drawer above
            self.assertNotIn(("fits_open", "bowl", d), new)
        self.assertNotIn(("fits_open", "wine", "top_drawer"), new)

    def test_off_is_unchanged(self):
        from swm.libero_scene import statics
        for pro in (False, True):
            for prior in ("strict", "generic"):
                self.assertEqual(statics(pro=pro, prior=prior), statics(pro=pro, prior=prior, sm=False))



class RelaxedCut(unittest.TestCase):
    """libero_pro's state-model guard: a goal atom that delete-relaxed reachability cannot reach means no plan.
    Checked against Fast Downward (complete) on states built from every LIBERO-PRO goal and a few disturbances
    (an item's support undecided, an item in hand, a drawer open): whenever the guard cuts, FD finds no plan either."""

    def test_cut_implies_no_plan(self):
        from swm.pddl import find_fast_downward
        if find_fast_downward() is None:
            self.skipTest("Fast Downward not installed")
        from swm.libero_scene import SM_OBJECTS, statics
        from swm.longhorizon import Planner
        from swm.prior_domain import PriorDomain
        from swm.state import SymbolicState
        from swm.state_model import compile_goal
        kb = PriorDomain(state_model=True)
        plan = Planner(kb, SM_OBJECTS)
        st = statics(pro=True, prior="generic", sm=True)
        base = {("on", x, "table") for x in ("bowl", "plate", "cheese", "wine")} | \
               {("closed", d) for d in ("top_drawer", "middle_drawer", "bottom_drawer")} | {("device_off", "stove")}
        variants = {"start": base, "cheese_nowhere": base - {("on", "cheese", "table")},
                    "bowl_in_hand": (base - {("on", "bowl", "table")}) | {("in_hand", "right", "bowl")},
                    "top_open": (base - {("closed", "top_drawer")}) | {("open", "top_drawer")},
                    "wine_nowhere": base - {("on", "wine", "table")}}
        goals = [[("in", "bowl", "top_drawer")], [("in", "cheese", "top_drawer")], [("in", "wine", "top_drawer")],
                 [("on", "bowl", "plate")], [("on", "bowl", "stove")], [("on", "plate", "stove_front")],
                 [("in", "cheese", "bowl")], [("on", "wine", "rack")], [("not", "device_on", "stove")],
                 [("open", "middle_drawer")], [("on", "cheese", "rack")], [("in", "wine", "bowl")]]
        cuts = 0
        # with pick_any (state model, 2dc4020) an item with an undecided place can be picked again, so the "nowhere"
        # variants are reachable now; a static fact missing still cuts (the wine not known to be graspable)
        variants["wine_not_graspable"] = base
        for name, world in variants.items():
            facts = st - {("graspable", "wine")} if name == "wine_not_graspable" else st
            s = kb.derive(SymbolicState(frozenset(facts | world)), SM_OBJECTS)
            for g in goals:
                goal = [tuple(a) for a in compile_goal(g)]
                cut = [a for a in goal if not kb.relaxed_achievable(a, s, SM_OBJECTS)]
                if cut:
                    cuts += 1
                    self.assertIsNone(plan(s, goal), (name, g, cut))
        self.assertGreater(cuts, 0)            # the guard does fire (goals on a wine nobody can grasp)


class _StopFixture(unittest.TestCase):
    """A fake physical layer for the stop rules (state_model.evaluate mocked)."""

    def setUp(self):
        import types
        import numpy as np
        from swm import state_model as sm
        self.np, self.sm = np, sm
        self.saved = sm.evaluate
        sm.evaluate = lambda P, scene, atoms: {tuple(a): (None, 0.004, 0.015) for a in atoms}
        self.item = lambda pos, anomaly=None: types.SimpleNamespace(pos=np.array(pos, float), R=np.eye(3),
                                                                      anomaly=anomaly)
        self.world = lambda items, joints=None, settled=True: types.SimpleNamespace(
            _sm_P=types.SimpleNamespace(items=items, joints=joints or {}), _sm_scene=None, _sm_settled=settled)

    def tearDown(self):
        self.sm.evaluate = self.saved

    def post(self, true=(), unknown=()):
        from swm.state import SymbolicState
        return SymbolicState(frozenset(true), frozenset(unknown))


class BoundaryStop(_StopFixture):
    """libero_pro._boundary_stop: the third outcome "undecided at the boundary" (conditions agreed with the state-model
    line): same action twice, at rest, every goal atom true or undecided (one undecided, none false), no anomaly,
    alike outcomes (1 cm, 5 degrees, drawer 1 mm, knob 0.02 rad)."""

    def test_same_action_alike_outcome_stops(self):
        from swm.libero_pro import _boundary_stop
        goal = [("at", "cheese", "rack_region"), ("on", "cheese", "rack")]
        key, tries = ("place_at", ("right", "cheese", "rack_region", "rack")), {}
        post = self.post(unknown=goal)
        self.assertIsNone(_boundary_stop(self.world({"cheese": self.item([0, 0, 1])}), post, goal, key, tries))
        other = ("pick_any", ("right", "cheese"))         # another action in between does not reset the count
        _boundary_stop(self.world({"cheese": self.item([0.2, 0, 1])}), self.post(), goal, other, tries)
        hit = _boundary_stop(self.world({"cheese": self.item([0.005, 0, 1])}), post, goal, key, tries)
        self.assertIsNotNone(hit)
        self.assertEqual(len(hit["atoms"]), 2)

    def test_no_stop_when_moving_apart_false_anomalous_or_unsettled(self):
        from swm.libero_pro import _boundary_stop
        goal = [("at", "cheese", "rack_region")]
        key = ("place_at", ("right", "cheese", "rack_region", "rack"))
        post = self.post(unknown=goal)
        for second in (self.world({"cheese": self.item([0.03, 0, 1])}),            # 3 cm apart: keep trying
                       self.world({"cheese": self.item([0, 0, 1], "penetration")}),  # anomaly
                       self.world({"cheese": self.item([0, 0, 1])}, settled=False)):  # still moving
            tries = {}
            _boundary_stop(self.world({"cheese": self.item([0, 0, 1])}), post, goal, key, tries)
            self.assertIsNone(_boundary_stop(second, post, goal, key, tries))
        tries = {}                                                                     # a goal atom false
        _boundary_stop(self.world({"cheese": self.item([0, 0, 1])}), post, goal, key, tries)
        self.assertIsNone(_boundary_stop(self.world({"cheese": self.item([0, 0, 1])}), self.post(), goal, key, tries))

    def test_joint_tolerances(self):
        from swm.libero_pro import _boundary_stop
        goal = [("closed_strict", "top_drawer")]
        key, post = ("close", ("right", "top_drawer")), self.post(unknown=goal)
        tries = {}
        _boundary_stop(self.world({}, {"top_drawer": 0.0005}), post, goal, key, tries)
        self.assertIsNotNone(_boundary_stop(self.world({}, {"top_drawer": 0.0012}), post, goal, key, tries))
        tries = {}
        _boundary_stop(self.world({}, {"top_drawer": 0.0005}), post, goal, key, tries)
        self.assertIsNone(_boundary_stop(self.world({}, {"top_drawer": 0.0030}), post, goal, key, tries))


class NoProgressStop(_StopFixture):
    """libero_pro._no_progress_stop: the unified rule (state-model design §6) - the same action again, at rest, no
    anomaly, everything it and the goal involve where it was, goal not reached: skill_stuck if a goal atom is observed
    false, boundary_undecided if none is false and one is undecided."""

    def test_repeated_failed_pick_is_skill_stuck(self):
        from swm.libero_pro import _no_progress_stop
        goal = [("at", "cheese", "rack_region"), ("on", "cheese", "rack")]
        args = ("right", "cheese", "table")
        key, tries = ("pick_on", args), {}
        post = self.post(true=[("on", "cheese", "table")])                      # goal atoms false
        world = self.world({"cheese": self.item([-0.265, -0.077, 0.909])})
        self.assertIsNone(_no_progress_stop(world, post, goal, key, args, tries))
        out, rec = _no_progress_stop(world, post, goal, key, args, tries)
        self.assertEqual(out, "skill_stuck")
        self.assertEqual(len(rec["false_goal_atoms"]), 2)

    def test_boundary_and_no_stop_cases(self):
        from swm.libero_pro import _no_progress_stop
        goal = [("at", "cheese", "rack_region")]
        args = ("right", "cheese", "rack_region", "rack")
        key = ("place_at", args)
        tries = {}
        _no_progress_stop(self.world({"cheese": self.item([0, 0, 1])}), self.post(unknown=goal), goal, key, args, tries)
        out, rec = _no_progress_stop(self.world({"cheese": self.item([0.004, 0, 1])}), self.post(unknown=goal), goal,
                                     key, args, tries)
        self.assertEqual(out, "boundary_undecided")
        for second, post in ((self.world({"cheese": self.item([0, 0, 1])}), self.post(true=goal)),       # reached
                             (self.world({"cheese": self.item([0.03, 0, 1])}), self.post(unknown=goal)),  # moved
                             (self.world({"cheese": self.item([0, 0, 1], "penetration")}), self.post(unknown=goal)),
                             (self.world({"cheese": self.item([0, 0, 1])}, settled=False), self.post(unknown=goal))):
            tries = {}
            _no_progress_stop(self.world({"cheese": self.item([0, 0, 1])}), self.post(unknown=goal), goal, key, args,
                              tries)
            self.assertIsNone(_no_progress_stop(second, post, goal, key, args, tries))



class PointCloudGeometry(unittest.TestCase):
    """swm.pc_geom's pure parts (no simulator)."""

    def test_circle_fit_recovers_a_partial_rim(self):
        from swm.pc_geom import circle_fit
        th = np.linspace(0.2, 2.4, 60)                      # a third of the rim, as a camera sees a plate
        c, r = circle_fit(np.c_[0.3 + 0.057 * np.cos(th), -0.1 + 0.057 * np.sin(th)])
        self.assertAlmostEqual(r, 0.057, places=6)
        self.assertLess(np.linalg.norm(c - [0.3, -0.1]), 1e-6)

    def test_handle_memory(self):
        """The start's handle stands unless the drawer visibly moved out (or back towards shut, if it started open)."""
        from swm import pc_geom as G
        m = np.array([0.04, -0.13, 1.02])
        fix = {"handle": {"top_drawer": m}, "pull": np.array([0.0, 1.0, 0.0]), "q": {"top_drawer": 0.0}}
        orig = G.handle_estimate
        try:
            for seen, want in ((m + [0.09, 0.0, 0.0], m),                   # bar ends hidden: lateral drift
                               (m + [0.0, -0.03, 0.0], m),                  # only the drawer front seen
                               (None, m),
                               (m + [0.0, 0.15, 0.0], m + [0.0, 0.15, 0.0])):   # pulled out 15 cm
                G.handle_estimate = lambda cab, d, s=seen: None if s is None else np.asarray(s, dtype=float)
                np.testing.assert_allclose(G.handle_now(np.zeros((40, 3)), "top_drawer", fix), want)
            fix["q"]["top_drawer"] = -0.15                                  # started open: closing is seen
            G.handle_estimate = lambda cab, d: m + [0.0, -0.15, 0.0]
            np.testing.assert_allclose(G.handle_now(np.zeros((40, 3)), "top_drawer", fix), m + [0.0, -0.15, 0.0])
        finally:
            G.handle_estimate = orig

    def test_obstacles_fixtures_only(self):
        from swm.pc_geom import obstacle_boxes
        C = {"cabinet": np.array([[0.0, 0.0, 1.0]]), "bowl": np.array([[0.1, 0.0, 0.95]]),
             "cheese": np.array([[0.2, 0.0, 0.92]])}
        lo, _ = obstacle_boxes(C, "cheese")
        self.assertEqual(len(lo), 2)
        lo, hi = obstacle_boxes(C, "cheese", fixtures_only=True)
        self.assertEqual(len(lo), 1)
        self.assertTrue(np.all(lo[0] <= [0.0, 0.0, 1.0]) and np.all(hi[0] >= [0.0, 0.0, 1.0]))

    def test_knob_blob(self):
        """The knob among unclaimed points: the blob beside the burner box, not a bigger one too wide for a knob."""
        from swm.pc_geom import knob_blob
        rng = np.random.default_rng(0)
        st = np.c_[rng.uniform(-0.1, 0.1, 2000), rng.uniform(-0.08, 0.08, 2000), rng.uniform(0.90, 0.93, 2000)]
        knob = np.c_[rng.uniform(0.12, 0.16, 200), rng.uniform(-0.02, 0.02, 200), rng.uniform(0.91, 0.94, 200)]
        far = np.c_[rng.uniform(-0.08, 0.08, 900), rng.uniform(0.12, 0.20, 900), rng.uniform(0.91, 0.95, 900)]  # wide
        B = knob_blob(np.concatenate([knob, far]), st)
        self.assertIsNotNone(B)
        self.assertEqual(len(B), len(knob))
        self.assertIsNone(knob_blob(far, st))


@unittest.skipUnless(HAS_LIBERO, "LIBERO not installed (use .venv-libero)")
class HandOver(unittest.TestCase):
    """libero_pro.run_from_state (B2 hybrid execution): a mid-task state with the bowl in the hand is taken over as
    is - the state round-trips bit for bit, the hand keeps its grip, R0 is the official start's, S2 places first."""

    def setUp(self):
        from swm import libero_pro as P
        from swm.libero_world import LiberoWorld
        self.P, self.W = P, LiberoWorld
        self.saved = ({k: getattr(P, k) for k in ("STATE_MODEL", "STOP_UNDECIDED")},
                      {k: getattr(LiberoWorld, k) for k in ("ASSIST", "MARGIN", "GRASP", "CLEAR", "HOLD_ORACLE",
                                                            "PROFILE")})
        P.STATE_MODEL, P.STOP_UNDECIDED = True, True
        for k, v in dict(ASSIST=0, MARGIN=1, GRASP=1, CLEAR=1, HOLD_ORACLE=1, PROFILE="fast").items():
            setattr(LiberoWorld, k, v)

    def tearDown(self):
        for k, v in self.saved[0].items():
            setattr(self.P, k, v)
        for k, v in self.saved[1].items():
            setattr(self.W, k, v)

    def test_held_bowl(self):
        P = self.P
        t = next(x for x in P.tasks("orig") if x["name"] == "put_the_bowl_on_the_plate")
        inits = P.load_init(t["init"])
        w = self.W(bddl_path=t["bddl"], pro=True, init=inits[3])
        w.execute("pick_on", ("right", "bowl", "table"))
        self.assertTrue(w.holding("bowl"))
        w.move_to(w.eef + np.array([0.05, -0.05, 0.03]), 1.0, R_target=None)
        sf = w.env.sim.get_state().flatten().copy()
        w2 = self.W(bddl_path=t["bddl"], pro=True, init=inits[0])
        R0 = w2.R0.copy()
        w2.wrapper.set_init_state(sf)
        np.testing.assert_array_equal(w2.env.sim.get_state().flatten(), sf)
        r = P.run_from_state(t, sf, world=w2, budget=1)
        self.assertEqual(r["handoff"]["in_hand"], ["bowl"])
        self.assertTrue(r["handoff"]["gripper_closed"])
        self.assertEqual(len(r["final_state"]), len(sf))
        self.assertTrue(r["log"] and r["log"][0]["a"].startswith("place"))
        np.testing.assert_allclose(w2.R0, R0)


if __name__ == "__main__":
    unittest.main()
