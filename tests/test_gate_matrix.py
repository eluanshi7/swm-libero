"""Acceptance-rule matrix (docs/gate-matrix/plan.md): hidden-variable world, adapters, fake-intervention control."""
import random
import unittest

from swm.gate3 import fisher_greater
from swm.gate_matrix import (FakeIntervention, GatedFIAgent, HiddenWorld, LoftAgent, OlamAgent,
                             add_noop, run_once)
from swm.prior_domain import PriorDomain
from swm.state import SymbolicState
from swm.repair import SCENARIOS, _fault_interlock, kb_diff


STATIC_PRED = ("graspable", "surface", "openable", "pressable", "controls", "can_place", "in_reach",
                 "containable", "mates")


def _world(**kw):
    objs, sample = SCENARIOS["F1_interlock"][1]()
    truth = PriorDomain("generic")
    _fault_interlock(truth)
    truth.invalidate()
    w = HiddenWorld(truth, objs, 0.0, random.Random(0), {"open"}, **kw)
    base, _ = sample(random.Random(7))                      # a realistic state: statics included
    st = {a for a in base.relations if a[0] in STATIC_PRED}
    return w, truth, objs, st


def _state(truth, objs, st, *atoms):
    return truth.derive(SymbolicState(frozenset(set(st) | set(atoms))), objs)


class HiddenWorld_(unittest.TestCase):
    def test_sensitive_fails_when_hidden_bad_succeeds_when_ok(self):
        w, truth, objs, st = _world()
        s = _state(truth, objs, st, ("closed", "microwave"))    # all truth preconditions of open hold
        w.hidden["left"] = True
        _, ok = w.execute(s, "open", ("left", "microwave"))
        self.assertFalse(ok)                                        # hidden-variable failure
        w.hidden["left"] = False
        _, ok = w.execute(s, "open", ("left", "microwave"))
        self.assertTrue(ok)

    def test_non_sensitive_actions_unaffected_at_eps_zero(self):
        w, truth, objs, st = _world()
        for h in w.hidden:
            w.hidden[h] = True
        s = _state(truth, objs, st, ("open", "microwave"))
        _, ok = w.execute(s, "close", ("left", "microwave"))        # close is not in the sensitive set
        self.assertTrue(ok)

    def test_failures_are_correlated_across_consecutive_executions(self):
        w, truth, objs, st = _world()
        s = _state(truth, objs, st, ("closed", "microwave"))
        outs = [w.execute(s, "open", ("left", "microwave"))[1] for _ in range(400)]
        pairs = list(zip(outs[::2], outs[1::2]))                    # consecutive-execution pairs
        pa = sum(x for x, _ in pairs) / len(pairs)
        pb = sum(y for _, y in pairs) / len(pairs)
        joint = sum(x and y for x, y in pairs) / len(pairs)
        self.assertGreater(joint, pa * pb)                          # chain persistence -> positive correlation


class Adapters(unittest.TestCase):
    def _run(self, rule, scenario="F1_interlock", eps=0.0, hidden="none", seed=0, episodes=6):
        return run_once(scenario, rule, eps, hidden, seed, episodes=episodes)

    def test_gated_learns_the_interlock_at_eps_zero(self):
        r = self._run("gated", eps=0.0)
        self.assertTrue(r["accepted_correct"] >= 1)
        self.assertFalse(r["wrong_accept"])
        self.assertTrue(r["fixed"])

    def test_olam_learns_at_eps_zero(self):
        r = self._run("olam", eps=0.0)
        self.assertTrue(r["accepted_correct"] >= 1)
        self.assertTrue(r["fixed"])

    def test_loft_learns_with_frequency_at_eps_zero(self):
        r = self._run("loft", eps=0.0)
        self.assertTrue(r["accepted_correct"] >= 1)
        self.assertTrue(r["fixed"])

    def test_naive_patches_something_under_noise(self):
        r = self._run("naive", eps=0.2, episodes=8)
        self.assertGreaterEqual(r["n_patches"], 1)

    def test_every_rule_smoke(self):
        for rule in ("naive", "olam", "loft", "gated", "gated_fi"):
            r = self._run(rule, scenario="control", eps=0.1, hidden="pose", episodes=2)
            self.assertIn("steps", r)


class FakeIntervention_(unittest.TestCase):
    def test_fisher_direction(self):
        self.assertLess(fisher_greater((8, 8), (1, 8)), 0.01)       # group a clearly better -> small p
        self.assertGreater(fisher_greater((4, 8), (4, 8)), 0.05)    # equal -> not significant

    def test_pool_requires_min_evidence(self):
        fi = FakeIntervention()
        fi.real("a", ("x",), True)
        fi.real("a", ("x",), True)
        ok, _ = fi.check(_StubAgent(ok=True), "a", ("x",), None, None, 1, 40)
        self.assertFalse(ok)                    # 3 pooled encounters < MIN_EVIDENCE

    def test_accepts_when_real_dominates(self):
        fi = FakeIntervention()
        fi.pool[("a", ("x",))] = [8, 8, 0, 2]   # 8/8 real vs 0/2 sham, already pooled
        ok, _ = fi.check(_StubAgent(ok=False), "a", ("x",), None, None, 1, 40)
        self.assertTrue(ok)

    def test_rejects_when_sham_matches_real(self):
        fi = FakeIntervention()
        fi.pool[("a", ("x",))] = [4, 8, 4, 8]   # sham as good as the intervention
        ok, _ = fi.check(_StubAgent(ok=True), "a", ("x",), None, None, 1, 40)
        self.assertFalse(ok)


class _StubAgent:
    """Stand-in for FakeIntervention.check when no real world is needed: every execution succeeds iff `ok`."""
    def __init__(self, ok):
        self._ok = ok

    class kb:
        @staticmethod
        def action(name):
            return type("A", (), {"params": [("?h", "hand"), ("?x", "fixture")]})()

    steps = 0
    exp_steps = 0
    phase = ""

    def _exec(self, world, s, a, args):
        return s, self._ok


class Noop(unittest.TestCase):
    def test_add_noop_is_invisible_to_kb_diff(self):
        kb, truth = PriorDomain("generic"), PriorDomain("generic")
        add_noop(kb)
        add_noop(truth)
        self.assertEqual(kb_diff(kb, truth), [])


if __name__ == "__main__":
    unittest.main()
