"""LIBERO §18 executor binding (swm/libero_executor.py): atomic table, B1b InEntry contract, and Router fallback."""
import unittest
from unittest.mock import patch

import numpy as np

from swm.contracts import InEntry
from swm.executors import WORLD, ExecutorTable, Outcome, Pi05Executor, Router
from swm.libero_executor import LiberoAtomicSkills, LiberoRouterWorld, entry_contract, make_gtrack_rule_executor
from swm.prior_domain import PriorDomain
from swm.state import SymbolicState


class FakeLiberoWorld:
    def __init__(self):
        self.lib = {"bowl": "akita_black_bowl_1", "top_drawer": "wooden_cabinet_1_top_region"}
        self.pos = {"bowl": np.array([0.0, 0.0, 0.95]), "top_drawer": np.array([0.0, -0.2, 1.0])}
        self.R0 = np.eye(3)
        self.obs = {"robot0_eef_pos": np.array([0.0, 0.0, 1.3]), "robot0_eef_quat": np.array([0.0, 0.0, 0.0, 1.0])}
        self.calls = []
        self.fail_open = 0

    def _q2m(self, q):
        return np.eye(3)

    @property
    def eef(self):
        return np.array(self.obs["robot0_eef_pos"])

    def body_pos(self, name):
        for k, v in self.lib.items():
            if v == name:
                return self.pos[k]
        return self.pos[name]

    def execute(self, action, args):
        self.calls.append((action, tuple(args)))
        if action == "open" and self.fail_open > 0:
            self.fail_open -= 1
            return False
        return True

    def move_to(self, pos, grip=-1.0, R_target=None, **kw):
        self.calls.append(("move_to", np.round(pos, 3).tolist()))
        self.obs["robot0_eef_pos"] = np.asarray(pos, float)
        if R_target is not None:
            self.obs["robot0_eef_quat"] = np.array([0.0, 0.0, 0.0, 1.0])

    def step(self, dpos, grip=-1.0, R_target=None):
        self.calls.append(("step", np.round(dpos, 3).tolist(), grip))

    def gripper(self, grip, n=15):
        self.calls.append(("gripper", grip))

    def grasping(self, item):
        return True

    def holding(self, item):
        return True

    def settle(self, n=10, grip=-1.0):
        self.calls.append(("settle", n))

    def open_drawer_hook(self, drawer, travel=0.155):
        self.calls.append(("hook", drawer, travel))

    def drawer_q(self, drawer):
        return -0.15

    def rotate_to(self, R, grip=-1.0):
        self.calls.append(("rotate_to",))


class LiberoExecutorBinding(unittest.TestCase):
    def test_atomic_skills_drive_world(self):
        w = FakeLiberoWorld()
        sdk = LiberoAtomicSkills(w)
        self.assertTrue(sdk.move_to(None, target="bowl"))
        self.assertTrue(sdk.descend(None, dz=-0.08))
        self.assertTrue(sdk.grip(None, item="bowl"))
        self.assertTrue(sdk.hook_pull(None, handle="top_drawer", dist=0.16))
        self.assertEqual(w.calls[0][0], "move_to")
        self.assertIn(("hook", "top_drawer", 0.16), w.calls)

    def test_in_entry_contract_blocks_only_confident_F(self):
        w = FakeLiberoWorld()
        entry = InEntry()
        # wrist is at [0, 0, 1.3], drawer at [0, -0.2, 1.0] -> dp = [0, 0.2, 0.3]
        entry.add("open", [0.0, 0.2, 0.3], np.eye(3), 0.0, source="retry")
        contract, adjust = entry_contract(entry, {"open": 1}, w)
        self.assertFalse(contract("open", ("right", "top_drawer"), None))
        # non-entry skill -> always allowed
        self.assertTrue(contract("close", ("right", "top_drawer"), None))
        entry2 = InEntry()
        entry2.add("open", [0.0, 0.0, 0.0], np.eye(3), 1.0, source="funnel")
        c2, adj2 = entry_contract(entry2, {"open": 1}, w)
        self.assertTrue(c2("open", ("right", "top_drawer"), None))     # U: no neighbour nearby
        entry2.add("open", [0.0, 0.2, 0.3], np.eye(3), 0.9, source="funnel")
        self.assertTrue(c2("open", ("right", "top_drawer"), None))     # T
        adj2("open", ("right", "top_drawer"), None)
        self.assertIn(("rotate_to",), w.calls)

    def test_gtrack_rule_executor_and_router_switch(self):
        w = FakeLiberoWorld()
        kb = PriorDomain("generic")
        state = SymbolicState(frozenset({("closed", "top_drawer")}))
        rule = make_gtrack_rule_executor(w, lambda: SymbolicState(frozenset({("open", "top_drawer")})), kb=kb)
        out = rule.run("open", ("right", "top_drawer"), state)
        self.assertTrue(out.ok)
        self.assertIn(("open", ("right", "top_drawer")), w.calls)

        # press_on maps to rotate_on(h, knob)
        rule_k = make_gtrack_rule_executor(w, lambda: SymbolicState(frozenset({("device_on", "stove")})), kb=kb)
        self.assertTrue(rule_k.run("press_on", ("right", "knob", "stove"), state).ok)
        self.assertIn(("rotate_on", ("right", "knob")), w.calls)

        # Router: VLA fails twice on open -> switches to G-track RuleExecutor on the 3rd call
        class FailVLA:
            def run_skill(self, skill, args, ctx):
                return False

        w2 = FakeLiberoWorld()
        kb2 = PriorDomain("generic")
        s = SymbolicState(frozenset({("closed", "top_drawer")}))
        rule2 = make_gtrack_rule_executor(w2, lambda: SymbolicState(frozenset({("open", "top_drawer")})), kb=kb2)
        router = Router(ExecutorTable([Pi05Executor(lambda sk, a, st: False, skills=["open"]), rule2]),
                        switch_after=2, max_attempts=1)
        self.assertFalse(router.run_skill("open", None, ("right", "top_drawer"), s)[1].ok)
        self.assertFalse(router.run_skill("open", None, ("right", "top_drawer"), s)[1].ok)
        nxt, out, name = router.run_skill("open", None, ("right", "top_drawer"), s)
        self.assertTrue(out.ok)
        self.assertEqual(name, "rule")

    def test_libero_router_world_smoke(self):
        w = FakeLiberoWorld()
        kb = PriorDomain("generic")
        world = LiberoRouterWorld(w, lambda: SymbolicState(frozenset({("closed", "top_drawer")})), kb=kb)
        with patch("swm.libero_executor.make_gtrack_rule_executor") as mk:
            from swm.executors import RuleExecutor
            mk.return_value = RuleExecutor({"open": lambda a, s, wd: Outcome(True, SymbolicState(frozenset({("open", "top_drawer")})))})
            world = LiberoRouterWorld(w, lambda: SymbolicState(frozenset({("closed", "top_drawer")})), kb=kb)
            s2, ok = world.execute(SymbolicState(frozenset({("closed", "top_drawer")})), "open", ("right", "top_drawer"))
            self.assertTrue(ok)
            self.assertIn(("open", "top_drawer"), s2.relations)

    def test_libero_router_world_local_repair(self):
        w = FakeLiberoWorld()
        w._pc_cache = object()
        w._sam3_pc_key = object()
        kb = PriorDomain("generic")
        s = SymbolicState(frozenset({("closed", "top_drawer")}))
        goal_state = SymbolicState(frozenset({("open", "top_drawer")}))
        obs = {"state": s}

        def fake_repair(world, skill, args, effect_fn):
            obs["state"] = goal_state
            return {"repaired": bool(effect_fn(world)), "rounds": 1}

        with patch("swm.libero_executor.make_gtrack_rule_executor") as mk:
            from swm.executors import RuleExecutor
            mk.return_value = RuleExecutor({"open": lambda a, st, wd: Outcome(False, st)})
            world = LiberoRouterWorld(w, lambda: obs["state"], kb=kb, local_repair=True,
                                      repair_fn=fake_repair)
            s2, ok = world.execute(s, "open", ("right", "top_drawer"))
            self.assertTrue(ok)
            self.assertEqual(world.repair_attempts, 1)
            self.assertEqual(world.repair_successes, 1)
            self.assertIsNone(w._pc_cache)

            mk.return_value = RuleExecutor({"open": lambda a, st, wd: Outcome(True, st)})
            obs["state"] = s
            world2 = LiberoRouterWorld(w, lambda: obs["state"], kb=kb, local_repair=True,
                                       repair_fn=fake_repair)
            world2.execute(s, "open", ("right", "top_drawer"))
            self.assertEqual(world2.repair_attempts, 0)


if __name__ == "__main__":
    unittest.main()
