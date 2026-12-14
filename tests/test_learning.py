"""Induction (intersection / diff / intervention), transition system, POP, registry."""
import random
import unittest

from swm.domains import (BASKET_GOAL, KITCHEN_GOAL, KITCHEN_STATIC, basket, basket_init, blocks, kitchen,
                         kitchen_init)
from swm.induce import induce
from swm.pop import build_pop, order_across_demos
from swm.predicates import PredicateRegistry, PredicateSpec, seed_registry
from swm.rules import RuleSet
from swm.state import SymbolicState
from swm.toy_env import ToyTabletop
from swm.ts import compare, explore, plan_actions, recoverable, shortest_plan
from swm.verify import replay


def by_key(rules):
    return {(r.action, r.param_types): r for r in rules}


class InductionTests(unittest.TestCase):
    def test_spurious_precondition_removed_by_intervention(self):
        D = basket()
        plan = [("pick", ("soup", "table")), ("place_in", ("soup", "basket"))]
        demos = D.run(basket_init("table"), plan)
        before = by_key(induce(demos, D.type_of, D.constants))[("place_in", ("item", "basket"))]
        self.assertIn(("on", "?1", "table"), [p.lit for p in before.pre])
        iv = D.run(basket_init("shelf"), plan)
        after = by_key(induce(demos + iv, D.type_of, D.constants))[("place_in", ("item", "basket"))]
        self.assertNotIn(("on", "?1", "table"), [p.lit for p in after.pre])
        self.assertIn(("on", "?1", "table"), [p.lit for p in after.eliminated])

    def test_single_literal_failure_marks_necessary(self):
        D = kitchen()
        s0 = SymbolicState.of(("on", "bowl", "table"), ("closed", "drawer"), ("handempty",), *KITCHEN_STATIC)
        ok = D.run(s0, [("open", ("drawer",))])
        # holding the bowl: only handempty is missing among open's candidates
        held = D.run(s0, [("pick", ("bowl", "table")), ("open", ("drawer",))])
        self.assertFalse(held[-1].success)
        r = by_key(induce(ok + held, D.type_of, D.constants))[("open", ("drawer",))]
        status = {p.lit: p.status for p in r.pre}
        self.assertEqual(status[("handempty",)], "necessary")
        self.assertEqual(status[("closed", "?0")], "candidate")

    def test_static_predicates_tagged_from_registry(self):
        D = kitchen()
        data = D.explore(kitchen_init, 200, seed=0)
        r = by_key(induce(data, D.type_of, D.constants, seed_registry()))[("pick", ("item", "table"))]
        self.assertEqual({p.lit: p.status for p in r.pre}[("graspable", "?0")], "static")

    def test_blocks_variants_fix_table_clear_counterexample(self):
        D = blocks()
        data = D.explore(ToyTabletop(["a", "b", "c"]).initial, 300, seed=2)
        rules = induce(data, D.type_of, D.constants)
        keys = set(by_key(rules))
        self.assertIn(("pick", ("block", "table")), keys)
        self.assertIn(("pick", ("block", "block")), keys)
        rs = RuleSet([r.to_rule() for r in rules], D.type_of)
        self.assertEqual(replay(rs, data).accuracy, 1.0)  # incl. failed attempts predicted inapplicable


class TransitionSystemTests(unittest.TestCase):
    def setUp(self):
        D = self.D = kitchen()
        data = D.explore(kitchen_init, 600, seed=3)
        rng = random.Random(5)
        for _ in range(10):
            s = kitchen_init(rng)
            src = next(a[2] for a in s.relations if a[0] == "on" and a[1] == "bowl")
            t = D.attempt(s, "pick", ("bowl", src))
            data += [t, D.attempt(t.s_next, "drop", ("bowl",))]
        self.data = data
        self.rs = RuleSet([r.to_rule() for r in induce(data, D.type_of, D.constants)], D.type_of)
        self.init = SymbolicState.of(("on", "bowl", "table"), ("closed", "drawer"), ("handempty",), *KITCHEN_STATIC)

    def test_plan_and_dead_ends(self):
        ts = explore(self.rs, self.init, self.D.objects)
        plan = plan_actions(ts, shortest_plan(ts, KITCHEN_GOAL))
        self.assertEqual([a for a, _ in plan], ["open", "pick", "place_in", "close"])
        rec = recoverable(ts, KITCHEN_GOAL)
        dead = [s for i, s in enumerate(ts.states) if i not in rec]
        self.assertTrue(dead)
        self.assertTrue(all(s.holds(("on", "bowl", "floor")) for s in dead))

    def test_observed_subset_of_model(self):
        ts = explore(self.rs, self.init, self.D.objects)
        c = compare(ts, self.data)
        self.assertEqual(c.counterexamples, [])
        self.assertTrue(c.verified)


class POPTests(unittest.TestCase):
    def test_handempty_threat_orders_open_before_pick(self):
        D = kitchen()
        data = D.explore(kitchen_init, 600, seed=3)
        rs = RuleSet([r.to_rule() for r in induce(data, D.type_of, D.constants)], D.type_of)
        init = SymbolicState.of(("on", "bowl", "table"), ("closed", "drawer"), ("handempty",), *KITCHEN_STATIC)
        plan = [("open", ("drawer",)), ("pick", ("bowl", "table")), ("place_in", ("bowl", "drawer")),
                ("close", ("drawer",))]
        pop = build_pop(rs, init, plan, KITCHEN_GOAL)
        self.assertIn((0, 1), pop.order)  # open ≺ pick comes only from the threat
        self.assertTrue(any(t["order"] == (0, 1) and t["p"] == ("handempty",) for t in pop.threats))
        self.assertFalse(any(i == 0 and j == 1 for i, _, j in pop.causal))

    def test_independent_steps_are_unordered(self):
        from swm.rules import Rule
        rs = RuleSet([Rule("paint", ["?x"], pre=[], add=[["red", "?x"]])])
        pop = build_pop(rs, SymbolicState.of(), [("paint", ("a",)), ("paint", ("b",))], [("red", "a"), ("red", "b")])
        self.assertEqual(pop.unordered_pairs(), [(0, 1)])

    def test_order_across_demos(self):
        p1 = [("pick", ("soup", "t")), ("pick", ("sauce", "t"))]
        p2 = [("pick", ("sauce", "t")), ("pick", ("soup", "t"))]
        rel = order_across_demos([p1, p2])
        self.assertEqual(rel[0]["relation"], "varies")


class RegistryTests(unittest.TestCase):
    def test_seed_registry_and_checks(self):
        reg = seed_registry()
        self.assertEqual(reg.kind_of("graspable"), "static")
        self.assertEqual(reg.kind_of("left_of"), "derived")
        self.assertIsNone(reg.check_atom(("on", "a", "b")))
        self.assertIsNotNone(reg.check_atom(("on", "a")))
        with self.assertRaises(ValueError):
            PredicateRegistry([PredicateSpec("x", 1, "bogus")])

    def test_three_valued_state(self):
        s = SymbolicState.of(("on", "a", "b"), unknown=[("clear", "a")])
        self.assertTrue(s.value(("on", "a", "b")))
        self.assertIsNone(s.value(("clear", "a")))
        self.assertFalse(s.value(("clear", "b")))


if __name__ == "__main__":
    unittest.main()


class NoiseRobustnessTests(unittest.TestCase):
    def _data(self, per_task=12):
        from swm.domains import LIBERO_TASKS, libero_demo, libero_mini
        D = libero_mini()
        rng = random.Random(7)
        data = []
        for T in LIBERO_TASKS:
            for k in range(per_task):
                init, plan = libero_demo(D, T, rng, k)
                data += D.run(init, plan)
        return D, data

    def test_unknown_does_not_refute_when_tolerant(self):
        D, data = self._data(3)
        t = data[0]  # open(drawer) from T1
        masked = [type(t)(SymbolicState(t.s.relations - {("handempty",)}, frozenset({("handempty",)})),
                          t.action, t.args, t.s_next, t.success)] + data[1:]
        strict = by_key(induce(masked, D.type_of, D.constants))[("open", ("drawer",))]
        tolerant = by_key(induce(masked, D.type_of, D.constants, unknown_refutes=False))[("open", ("drawer",))]
        self.assertNotIn(("handempty",), [p.lit for p in strict.pre])
        self.assertIn(("handempty",), [p.lit for p in tolerant.pre])

    def test_robust_beats_strict_under_noise(self):
        from swm.domains import LIBERO_REFERENCE
        from swm.noise import perturb
        from swm.viz.cases import _score
        D, data = self._data(12)
        static = {"graspable", "reachable", "containable"}
        noisy = perturb(data, 0.05, seed=1, static_preds=static)
        strict = _score(induce(noisy, D.type_of, D.constants), LIBERO_REFERENCE, static)
        robust = _score(induce(noisy, D.type_of, D.constants, min_support=0.8, unknown_refutes=False),
                        LIBERO_REFERENCE, static)
        self.assertGreater(robust["pre_recall"], strict["pre_recall"])
        self.assertGreaterEqual(robust["eff_acc"], strict["eff_acc"])

    def test_perturb_is_consistent_per_keyframe(self):
        from swm.noise import perturb
        D, data = self._data(1)
        noisy = perturb(data, 0.2, seed=0, static_preds={"graspable", "reachable", "containable"})
        # consecutive transitions within a demo share the same perceived keyframe
        self.assertIs(noisy[0].s_next, noisy[1].s)


class PerceptionHarnessTests(unittest.TestCase):
    def test_harness_beats_per_frame_with_far_fewer_calls(self):
        from swm.domains import LIBERO_CONFUSABLE, LIBERO_REFERENCE, LIBERO_TASKS, libero_demo, libero_mini
        from swm.perception import simulate
        from swm.viz.cases import _score
        D = libero_mini()
        rng = random.Random(7)
        demos = []
        for T in LIBERO_TASKS:
            for k in range(4):
                init, plan = libero_demo(D, T, rng, k)
                demos.append((D.run(init, plan), sorted({o for g in T["goal"] for o in g[1:]})))
        static = {"graspable", "reachable", "containable"}
        res = {}
        for mode in ("per_frame", "event", "harness"):
            data, st = simulate(demos, mode, 0.1, 0, static, D.constants, LIBERO_CONFUSABLE)
            sc = _score(induce(data, D.type_of, D.constants, min_support=0.8, unknown_refutes=False),
                        LIBERO_REFERENCE, static)
            res[mode] = (sc["pre_recall"], st["vlm_calls"], st["spurious_changes"])
        self.assertGreater(res["harness"][0], res["per_frame"][0])
        self.assertLess(res["harness"][1] * 50, res["per_frame"][1])
        self.assertEqual(res["event"][2], 0)
        self.assertGreater(res["per_frame"][2], 0)

    def test_simulation_is_deterministic(self):
        from swm.domains import LIBERO_TASKS, libero_demo, libero_mini
        from swm.perception import simulate
        D = libero_mini()
        init, plan = libero_demo(D, LIBERO_TASKS[0], random.Random(1))
        demos = [(D.run(init, plan), ["bowl", "drawer"])]
        a = simulate(demos, "event", 0.2, 3, {"graspable", "reachable", "containable"})[0]
        b = simulate(demos, "event", 0.2, 3, {"graspable", "reachable", "containable"})[0]
        self.assertEqual([t.s.key() for t in a], [t.s.key() for t in b])


class LintAndSelfLabelTests(unittest.TestCase):
    def test_lint_flags_broken_rules(self):
        from swm.lint import lint
        from swm.rules import Rule
        reg = seed_registry()
        bad = [Rule("x", ["?0"], pre=[["holding", "?0"], ["not", "holding", "?0"]], add=[["left_of", "?0", "?0"]],
                    delete=[["left_of", "?0", "?0"]], param_types=["item"]),
               Rule("y", ["?0"], pre=[["on", "?0"]], add=[], delete=[], param_types=["item"])]
        kinds = {i["kind"] for i in lint(bad, reg, ["in"])}
        self.assertTrue({"self_contra", "add_del", "derived_eff", "arity", "no_effect", "unproducible"} <= kinds)

    def test_lint_clean_on_learned_rules(self):
        from swm.lint import lint
        D = kitchen()
        data = D.explore(kitchen_init, 600, seed=3)
        rules = [r.to_rule() for r in induce(data, D.type_of, D.constants, seed_registry())]
        self.assertEqual([i for i in lint(rules, seed_registry()) if i["severity"] == "error"], [])

    def test_execution_labels_are_accurate_and_reduce_errors(self):
        from swm.domains import LIBERO_CONFUSABLE, LIBERO_REFERENCE, LIBERO_TASKS, libero_demo, libero_mini
        from swm.perception import simulate
        from swm.selflabel import relabel, relevant_error
        D = libero_mini()
        rng = random.Random(7)
        demos = []
        for T in LIBERO_TASKS:
            for k in range(4):
                init, plan = libero_demo(D, T, rng, k)
                demos.append((D.run(init, plan), sorted({o for g in T["goal"] for o in g[1:]})))
        oracle = [d for d, _ in demos]
        lens = [len(d) for d in oracle]
        static = {"graspable", "reachable", "containable"}
        flat, _ = simulate(demos, "event", 0.1, 1, static, D.constants, LIBERO_CONFUSABLE)
        per = [flat[sum(lens[:j]):sum(lens[:j + 1])] for j in range(len(lens))]
        rules = induce(flat, D.type_of, D.constants, min_support=0.8, unknown_refutes=False)
        fixed, st = relabel(per, RuleSet([r.to_rule() for r in rules], D.type_of), oracle)
        self.assertGreater(st["labels"], 100)
        self.assertGreater(st["label_acc"], 0.95)
        before = relevant_error(per, oracle, LIBERO_REFERENCE, D.type_of)
        after = relevant_error(fixed, oracle, LIBERO_REFERENCE, D.type_of)
        self.assertLess(after["rel_unknown"], before["rel_unknown"])


class ReasoningAtScaleTests(unittest.TestCase):
    def test_learned_guidance_scales_and_plans_validate(self):
        from swm.viz.cases import case_kb
        r = case_kb(seed_registry())["kb"]["reasoning"]
        big = r["rows"][-1]["results"]                     # 12 unseen items
        self.assertFalse(big["bfs"]["valid"])              # blind search hits the expansion limit
        for m in ("gbfs_hadd", "gbfs_learned", "relevance_learned"):
            self.assertTrue(big[m]["valid"])               # validated against ground truth
            self.assertLess(big[m]["expanded"], 200)
        self.assertLess(big["relevance_learned"]["objects"], r["rows"][-1]["objects"])

    def test_lstsq_recovers_linear_weights(self):
        from swm.search import lstsq
        X = [[1.0, float(i), float(i * i % 7)] for i in range(30)]
        y = [2 + 0.5 * a + 3 * b for _, a, b in X]
        w = lstsq(X, y, ridge=0.0)
        self.assertAlmostEqual(w[1], 0.5, places=6)
        self.assertAlmostEqual(w[2], 3.0, places=6)


class OperatorSchemaTests(unittest.TestCase):
    def test_schema_self_check_passes(self):
        from swm.operator_schema import check
        self.assertEqual(check(), [])

    def test_reversibility_prior(self):
        from swm.operator_schema import reversibility
        self.assertEqual(reversibility("open"), "reversible")
        self.assertEqual(reversibility("cut"), "irreversible")
        self.assertEqual(reversibility("throw"), "conditional")
        self.assertEqual(reversibility("nonexistent"), "unknown")

    def test_mirror_check_catches_broken_inverse(self):
        import copy
        from swm import operator_schema as osch
        saved = copy.deepcopy(osch.SKILLS)
        try:
            close = next(s for s in osch.SKILLS if s["id"] == "close")
            close["variants"][0]["add"] = []
            self.assertTrue(any("mirror mismatch" in e for e in osch.check()))
        finally:
            osch.SKILLS[:] = saved
