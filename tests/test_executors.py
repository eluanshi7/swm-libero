"""Executor layer (DESIGN §18.3): unified interface, gate3-diagnosis routing."""
import unittest

from swm.executors import (ENTRY, NOISE, SCOPE, WORLD, ExecutorTable, Outcome, Pi05Executor, Router,
                           RuleExecutor)


class ToyWorld:
    def __init__(self):
        self.calls = []


def ok_fn(args, state, world):
    world.calls.append(("rule", args))
    return Outcome(True, state, "done")


def flaky_policy(skill, args, state):
    return False


class Routing(unittest.TestCase):
    def _table(self, diagnose=None, contract=None, entry=None):
        pi05 = Pi05Executor(flaky_policy, skills=("pick", "place"))
        rule = RuleExecutor({"pick": ok_fn}, contract=contract, entry=entry)
        return Router(ExecutorTable([pi05, rule]), diagnose=diagnose)

    def test_k0_rule_switch_after_two_failures(self):
        r = self._table()
        s, out, name = r.run_skill("pick", None, ("right", "bowl"), "S", ToyWorld())
        self.assertTrue(out.ok)
        self.assertEqual(name, "rule")              # pi05 failed twice -> switched

    def test_scope_verdict_switches_immediately(self):
        r = self._table(diagnose=lambda sk, a, f: SCOPE)
        s, out, name = r.run_skill("pick", None, ("right", "bowl"), "S", ToyWorld())
        self.assertTrue(out.ok)
        self.assertEqual(name, "rule")

    def test_noise_verdict_retries_same_executor_then_budget(self):
        calls = []

        def counting_policy(sk, a, s):
            calls.append(1)
            return False

        pi05 = Pi05Executor(counting_policy, skills=("pick",))
        r = Router(ExecutorTable([pi05]), diagnose=lambda sk, a, f: NOISE, max_attempts=4)
        s, out, name = r.run_skill("pick", None, ("right", "bowl"), "S", ToyWorld())
        self.assertFalse(out.ok)
        self.assertEqual(len(calls), 4)             # noise -> never switches, retries until budget

    def test_world_verdict_never_switches(self):
        pi05 = Pi05Executor(flaky_policy, skills=("pick",))
        r = Router(ExecutorTable([pi05]), diagnose=lambda sk, a, f: WORLD)
        s, out, name = r.run_skill("pick", None, ("right", "bowl"), "S", ToyWorld())
        self.assertFalse(out.ok)
        self.assertEqual(name, "pi05")              # stays on the same executor, repair handles it

    def test_entry_verdict_adjusts_then_succeeds(self):
        adjusted = []

        def entry(sk, a, s):
            adjusted.append(1)
            return s + "+entry"

        def contract(sk, a, s):
            return "+entry" in s

        pi05 = Pi05Executor(flaky_policy, skills=("pick",))
        rule = RuleExecutor({"pick": ok_fn}, contract=contract, entry=entry)
        r = Router(ExecutorTable([pi05, rule]), diagnose=lambda sk, a, f: ENTRY)
        s, out, name = r.run_skill("pick", None, ("right", "bowl"), "S", ToyWorld())
        self.assertTrue(out.ok)
        self.assertEqual(name, "rule")
        self.assertEqual(len(adjusted), 1)          # contract failed -> entry adjustment -> retry

    def test_no_executor(self):
        r = self._table()
        s, out, name = r.run_skill("unknown_skill", None, (), "S", ToyWorld())
        self.assertFalse(out.ok)
        self.assertEqual(name, "none")


if __name__ == "__main__":
    unittest.main()
