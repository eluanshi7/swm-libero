"""Regression tests for the five 3-valued-logic fixes found in the 2026-12-03 MVP run
(teammate's swm_fixed/, merged back): rules / induce / verify / lint / state."""
import unittest

from swm import Rule, RuleSet, replay
from swm.induce import induce
from swm.lint import lint
from swm.predicates import seed_registry
from swm.state import SymbolicState
from swm.verify import Transition

OPEN = Rule("open", ["?d"], pre=[["closed", "?d"], ["handempty"]],
            add=[["open", "?d"]], delete=[["closed", "?d"]])
PUT = Rule("put", ["?o", "?d"], pre=[["holding", "?o"], ["not", "in", "?o", "?d"]],
           add=[["in", "?o", "?d"], ["handempty"]], delete=[["holding", "?o"]])


class RulesThreeValued(unittest.TestCase):
    def test_negated_pre_with_unknown_is_not_satisfied(self):
        # Before: `not in(o,d)` counted as satisfied when in(o,d) was U (unsafe).
        s = SymbolicState.of(("holding", "o"), unknown=[("in", "o", "d")])
        self.assertIn(("not", "in", "o", "d"), PUT.violated_pre(s, ("o", "d")))
        self.assertIsNone(PUT.apply(s, ("o", "d")))
        self.assertEqual(PUT.unknown_pre(s, ("o", "d")), [("not", "in", "o", "d")])
        self.assertEqual(PUT.definitely_violated_pre(s, ("o", "d")), [])

    def test_positive_pre_unknown(self):
        s = SymbolicState.of(("handempty",), unknown=[("closed", "d")])
        self.assertEqual(OPEN.violated_pre(s, ("d",)), [("closed", "d")])
        self.assertEqual(OPEN.unknown_pre(s, ("d",)), [("closed", "d")])
        self.assertEqual(OPEN.definitely_violated_pre(s, ("d",)), [])

    def test_apply_clears_written_atoms_from_unknown(self):
        s = SymbolicState.of(("closed", "d"), ("handempty",), unknown=[("open", "d"), ("on", "x", "t")])
        s2 = OPEN.apply(s, ("d",))
        self.assertTrue(s2.holds(("open", "d")))
        self.assertNotIn(("open", "d"), s2.unknown)          # effect makes it known
        self.assertIn(("on", "x", "t"), s2.unknown)          # untouched U stays U


class InduceUnknownAccounting(unittest.TestCase):
    def _data(self):
        out = []
        for i in range(10):
            d = f"d{i}"
            unk_post = [("open", d)] if i < 3 else []        # 3 post-states can't see the effect
            rel_post = [("handempty",)] + ([] if i < 3 else [("open", d)])
            out.append(Transition(SymbolicState.of(("closed", d), ("handempty",)), "open", (d,),
                                  SymbolicState.of(*rel_post, unknown=unk_post)))
        return out

    def test_unknown_effect_not_double_counted(self):
        [r] = induce(self._data(), type_of=lambda o: "drawer", min_support=0.8, unknown_refutes=False)
        self.assertIn(("open", "?0"), {tuple(l) for l in r.to_rule().add})

    def test_static_predicates_never_learned_as_effects(self):
        reg = seed_registry()
        data = [Transition(SymbolicState.of(("on", f"x{i}", "t"), ("handempty",)), "pick", (f"x{i}", "t"),
                           SymbolicState.of(("holding", f"x{i}"), ("graspable", f"x{i}")))
                for i in range(5)]
        [r] = induce(data, type_of=lambda o: "item" if o.startswith("x") else "table", registry=reg)
        self.assertNotIn("graspable", {l[0] for l in r.add})


class ReplayThreeValued(unittest.TestCase):
    def test_unknown_atoms_do_not_count_as_wrong_effect(self):
        s = SymbolicState.of(("closed", "d"), ("handempty",), ("on", "x", "t"))
        s_next = SymbolicState.of(("open", "d"), ("handempty",), unknown=[("on", "x", "t")])
        rep = replay(RuleSet([OPEN]), [Transition(s, "open", ("d",), s_next)])
        self.assertEqual(rep.accuracy, 1.0)

    def test_unknown_pre_is_not_a_pre_violation(self):
        s = SymbolicState.of(("handempty",), unknown=[("closed", "d")])
        s_next = SymbolicState.of(("open", "d"), ("handempty",))
        rep = replay(RuleSet([OPEN]), [Transition(s, "open", ("d",), s_next)])
        self.assertEqual(rep.accuracy, 1.0)


class LintNewChecks(unittest.TestCase):
    def test_unbound_variable_is_error(self):
        bad = Rule("pick", ["?o"], pre=[["on", "?o", "?y"]], add=[["holding", "?o"]], delete=[])
        kinds = {(i["kind"], i["severity"]) for i in lint([bad], seed_registry())}
        self.assertIn(("unbound_var", "error"), kinds)

    def test_static_effect_is_error(self):
        bad = Rule("break", ["?o"], pre=[], add=[], delete=[["graspable", "?o"]])
        kinds = {(i["kind"], i["severity"]) for i in lint([bad], seed_registry())}
        self.assertIn(("static_eff", "error"), kinds)


class BeliefKey(unittest.TestCase):
    def test_belief_key_distinguishes_unknown(self):
        a = SymbolicState.of(("open", "d"))
        b = SymbolicState.of(("open", "d"), unknown=[("in", "x", "d")])
        self.assertEqual(a.key(), b.key())
        self.assertNotEqual(a.belief_key(), b.belief_key())


if __name__ == "__main__":
    unittest.main()
