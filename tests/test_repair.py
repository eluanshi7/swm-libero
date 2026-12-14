"""Self-repair loop (DESIGN §8.2): fault localisation, intervention, gate, and the noise asymmetry."""
import random
import unittest

from swm.prior_domain import L, PriorDomain
from swm.repair import (Agent, World, _fault_interlock, _fault_press, bfs_plan, kb_diff, run,
                        scene_lamp, scene_microwave)
from swm.state import SymbolicState


def microwave_running():
    objs, _ = scene_microwave()
    st = {("graspable", "bowl"), ("graspable", "cup"), ("surface", "table"), ("openable", "drawer"),
          ("openable", "microwave"), ("containable", "drawer"), ("containable", "microwave"),
          ("pressable", "button"), ("controls", "button", "microwave")}
    st |= {("can_place", x, d) for x in ("bowl", "cup") for d in ("table", "drawer", "microwave")}
    st |= {("in_reach", h, x) for h in ("left", "right") for x, t in objs.items() if t != "hand"}
    init = st | {("on", "cup", "table"), ("on", "bowl", "table"), ("closed", "drawer"), ("closed", "microwave"),
                 ("device_on", "microwave")}
    return objs, SymbolicState(frozenset(init)), [("in", "cup", "microwave"), ("closed", "microwave")]


def hands_full_cluttered():
    objs, _ = scene_lamp()
    init = {("graspable", "bowl"), ("graspable", "cup"), ("surface", "table"), ("pressable", "button"),
            ("controls", "button", "lamp"), ("in_hand", "left", "bowl"), ("in_hand", "right", "cup")}
    init |= {("in_reach", h, x) for h in ("left", "right") for x, t in objs.items() if t != "hand"}
    return objs, SymbolicState(frozenset(init)), [("device_on", "lamp")]


def setup(fault, objs, mode, eps=0.0, seed=0):
    kb, truth = PriorDomain(), PriorDomain()
    if fault:
        fault(truth)
        truth.invalidate()
    return Agent(kb, objs, mode, truth=truth), World(truth, objs, eps, random.Random(seed)), kb, truth


class Gate(unittest.TestCase):
    def test_failures_needed_follow_noise_bound(self):
        objs, _, _ = microwave_running()
        self.assertEqual(Agent(PriorDomain(), objs, eps_bound=0.2, alpha=0.01).m_fail, 3)   # 0.2^3 < 0.01
        self.assertEqual(Agent(PriorDomain(), objs, eps_bound=0.0).m_fail, 1)

    def test_missing_precondition_is_found_by_intervention(self):
        objs, init, goal = microwave_running()
        agent, world, kb, truth = setup(_fault_interlock, objs, "gated")
        self.assertEqual(len(kb_diff(kb, truth)), 1)
        res = agent.run_episode(world, init, goal)
        self.assertTrue(res.success)
        self.assertEqual(kb_diff(kb, truth), [])
        (p,) = agent.patches
        self.assertEqual((p.kind, p.action, p.lit, p.correct), ("add_pre", "open", ("not", "device_on", "?x"), True))
        self.assertIn(("not", "device_on", "?x"), [l.lit for l in kb.action("open").pre if l.status == "intervened"])
        self.assertGreater(res.experiment_steps, 0)          # press_off was executed as do(¬device_on)
        # the repaired KB now plans the interlock itself
        names = [a for a, _ in bfs_plan(kb, objs, init, goal)[0]]
        self.assertLess(names.index("press_off"), names.index("open"))

    def test_second_candidate_is_planned_from_the_current_state(self):
        """Two candidates: A = drawer not closed (cheap, irrelevant) is tried first and does not
        help; B = microwave not running must then be planned from the state A left behind, and the
        clean contrast is taken against that latest failing state (A stays true, only B flips)."""
        objs, init, goal = microwave_running()
        agent, world, kb, truth = setup(_fault_interlock, objs, "gated")
        A, B = ("not", "closed", "drawer"), ("not", "device_on", "?x")
        agent.candidates = lambda act, args, st: [A, B] if act.name == "open" else []
        seen = []
        real = agent._intervention_plan

        def spy(act, args, params, c, st):
            seen.append((c, ("open", "drawer") in st.relations))
            return real(act, args, params, c, st)
        agent._intervention_plan = spy
        res = agent.run_episode(world, init, goal)
        self.assertTrue(res.success)
        self.assertEqual([(p.kind, p.lit) for p in agent.patches], [("add_pre", B)])
        self.assertIn((B, True), seen)        # B planned after A had opened the drawer
        self.assertFalse(agent.rejected)      # not mistaken for a confounded contrast

    def test_without_repair_the_same_task_fails(self):
        objs, init, goal = microwave_running()
        agent, world, kb, truth = setup(_fault_interlock, objs, "none")
        res = agent.run_episode(world, init, goal)
        self.assertFalse(res.success)
        self.assertEqual(agent.patches, [])

    def test_spurious_precondition_removed_after_one_success(self):
        objs, init, goal = hands_full_cluttered()
        agent, world, kb, truth = setup(_fault_press, objs, "gated")
        self.assertIsNone(bfs_plan(kb, objs, init, goal)[0])          # prior says: impossible
        res = agent.run_episode(world, init, goal)
        self.assertTrue(res.success)
        (p,) = agent.patches
        self.assertEqual((p.kind, p.action, p.lit, p.correct), ("rm_pre", "press_on", ("hand_free", "?h"), True))

    def test_true_dead_end_is_not_relaxed_away(self):
        """Same situation, but the world really needs a free hand: the relaxation test fails and
        the KB keeps the literal (failures are inconclusive, so nothing is added either)."""
        objs, init, goal = hands_full_cluttered()
        agent, world, kb, truth = setup(None, objs, "gated")
        res = agent.run_episode(world, init, goal)
        self.assertFalse(res.success)
        self.assertEqual(agent.patches, [])
        self.assertIn(("press_on", ("hand_free", "?h")), agent.refuted_relax)

    def test_wrong_effect_needs_two_consistent_observations(self):
        res = run("F2_unscrew", "gated", 0.0, 0, episodes=8)
        kinds = {(p["kind"], p["action"], tuple(p["lit"]), p["correct"]) for p in res["patches"]}
        self.assertEqual(kinds, {("add_eff", "unscrew", ("on", "?x", "?y"), True),
                                 ("rm_eff", "unscrew", ("in_hand", "?h", "?x"), True)})
        self.assertEqual(res["final_diff"], [])
        self.assertIn("2 次一致观测", res["patches"][0]["evidence"])

    def test_noise_streak_does_not_become_a_rule_thanks_to_replication(self):
        """The F3 incident (seed 4): press_off failed 3× by noise with the hand free; every earlier
        success had happened with a full hand, so ¬hand_free looked like the explanation, and the
        retry after do(¬hand_free) happened to succeed. Replication (undo, retry m times) must
        refute it: one success with the hand free is conclusive."""
        objs, _, _ = hands_full_cluttered()
        agent, _, kb, truth = setup(_fault_press, objs, "gated")
        for n in ("press_on", "press_off"):                         # already repaired, as in seed 4
            kb.action(n).pre = [l for l in kb.action(n).pre if l.lit != ("hand_free", "?h")]
        kb.invalidate()
        base = {("graspable", "bowl"), ("graspable", "cup"), ("surface", "table"), ("pressable", "button"),
                ("controls", "button", "lamp"), ("can_place", "bowl", "table"), ("can_place", "cup", "table")}
        base |= {("in_reach", h, x) for h in ("left", "right") for x, t in objs.items() if t != "hand"}
        full = base | {("in_hand", "left", "bowl"), ("in_hand", "right", "cup"), ("device_on", "lamp")}
        prev = kb.derive(SymbolicState(frozenset(full)), objs)
        after = kb.derive(SymbolicState(frozenset(full - {("device_on", "lamp")})), objs)
        from swm.verify import Transition
        agent.experience.append(Transition(prev, "press_off", ("right", "button", "lamp"), after, True))

        class Streak(World):                                       # 3 noise failures, then reliable
            n = 0
            def execute(self, s, a, args):
                if a == "press_off" and self.n < 3:
                    self.n += 1
                    return self.dom.derive(s, self.objects), False
                return super().execute(s, a, args)
        world = Streak(truth, objs, 0.0, random.Random(0))
        init = SymbolicState(frozenset(base | {("on", "bowl", "table"), ("on", "cup", "table"), ("device_on", "lamp")}))
        res = agent.run_episode(world, init, [("not", "device_on", "lamp")])
        self.assertTrue(res.success)
        self.assertEqual(agent.patches, [])
        self.assertTrue(any("replication" in r["why"] for r in agent.rejected))

    def test_indistinguishable_candidates_become_one_class(self):
        """press_on with the door open: closing the door flips closed, ¬open and ¬accessible together,
        and no observation ever separated them. They form one class; the most permissive member
        (¬open: also true for a lamp, which has no door) is written, the others are recorded."""
        objs, init, _ = microwave_running()
        objs = dict(objs, lamp="fixture", switch="fixture")
        init = SymbolicState(frozenset((init.relations - {("closed", "microwave"), ("device_on", "microwave")})
                                       | {("open", "microwave"), ("pressable", "switch"), ("controls", "switch", "lamp"),
                                          ("in_reach", "left", "switch"), ("in_reach", "right", "switch")}))
        kb, truth = PriorDomain(), PriorDomain()
        for d in (kb, truth):
            d.action("open").pre.append(L("not", "device_on", "?x"))
        truth.action("press_on").pre.append(L("not", "open", "?dev"))
        for d in (kb, truth):
            d.invalidate()
        agent = Agent(kb, objs, "gated", truth=truth)
        res = agent.run_episode(World(truth, objs, 0.0, random.Random(0)), init, [("device_on", "microwave")])
        self.assertTrue(res.success)
        (p,) = agent.patches
        self.assertEqual((p.action, p.lit, p.correct), ("press_on", ("not", "open", "?dev"), True))
        self.assertIn("等价候选", p.evidence)
        self.assertEqual(kb_diff(kb, truth), [])
        lamp = kb.derive(init, objs)                 # the learned rule does not block a door-less device
        self.assertIn(("press_on", ("left", "switch", "lamp")), kb.applicable(lamp, objs))

    def test_relaxed_check_never_prunes_a_reachable_target(self):
        """Soundness of the pre-filter: whenever BFS reaches a literal, the relaxed check says yes."""
        objs, init, _ = microwave_running()
        kb = PriorDomain()
        s = kb.derive(init, objs)
        rng = random.Random(3)
        lits = [("open", "microwave"), ("closed", "drawer"), ("not", "device_on", "microwave"), ("in", "cup", "drawer"),
                ("not", "hand_free", "left"), ("hand_free", "right"), ("not", "accessible", "drawer"),
                ("open", "button"), ("closed", "button"), ("device_on", "button"), ("capped", "microwave")]
        for _ in range(12):
            for lit in lits:
                plan = bfs_plan(kb, objs, s, [lit], limit=4000)[0]
                if plan is not None:
                    self.assertTrue(kb.relaxed_achievable(lit, s, objs), lit)
            a, args = rng.choice(kb.applicable(s, objs))
            s = kb.step(s, a, args, objs)
        for lit in [("open", "button"), ("closed", "button"), ("device_on", "button"), ("capped", "microwave")]:
            self.assertFalse(kb.relaxed_achievable(lit, s, objs), lit)   # pruned: no action can ever do it

    def test_effect_already_true_is_not_a_counterexample(self):
        """A predicted add that already held before the step still holds after it: not 'missing'."""
        objs, _, _ = microwave_running()
        agent = Agent(PriorDomain(), objs, "naive")
        s = SymbolicState.of(("closed", "drawer"), ("open", "drawer"), ("openable", "drawer"))
        s2 = SymbolicState.of(("closed", "drawer"), ("open", "drawer"), ("openable", "drawer"))  # open not removed
        agent._on_wrong_effect("close", ("right", "drawer"), s, s2, SymbolicState.of(("closed", "drawer")))
        edits = {(p.kind, p.part, p.lit) for p in agent.patches}
        self.assertEqual(edits, {("rm_eff", "delete", ("open", "?x"))})

    def test_noise_does_not_become_a_rule(self):
        """Executor noise only: the gated agent never patches; the naive one learns noise."""
        objs, init, goal = microwave_running()
        init = SymbolicState(frozenset(a for a in init.relations if a != ("device_on", "microwave")))
        g_agent, g_world, g_kb, _ = setup(None, objs, "gated", eps=0.3, seed=1)
        n_agent, n_world, n_kb, _ = setup(None, objs, "naive", eps=0.3, seed=1)
        for _ in range(4):
            g_agent.run_episode(g_world, init, goal)
        self.assertEqual(g_agent.patches, [])
        n_agent.run_episode(n_world, init, goal)
        self.assertTrue(any(p.correct is False for p in n_agent.patches))
        # thrashing: the same literal is added and removed again
        edits = [(p.action, p.lit) for p in n_agent.patches]
        self.assertTrue(any(edits.count(e) > 1 for e in edits))

    def test_runs_are_reproducible(self):
        a = run("F1_interlock", "gated", 0.2, 3, episodes=5)
        b = run("F1_interlock", "gated", 0.2, 3, episodes=5)
        self.assertEqual(a["episodes"], b["episodes"])
        self.assertEqual(a["patches"], b["patches"])


    def test_same_state_failure_streak_reenters_diagnosis(self):
        """After an action succeeded once in a state, a long failure streak there must stop blind retries
        and re-enter diagnosis instead of spinning until the episode budget (§18.10/§18.13)."""
        objs, init, goal = microwave_running()
        agent, world, kb, truth = setup(None, objs, "gated", eps=0.0)
        agent.context = True
        agent.candidates = lambda act, args, st: []        # force unexplained once streak reaches m_fail
        r0 = agent.run_episode(world, init, goal, budget=40)
        self.assertTrue(r0.success)
        blocked = False

        class StuckWorld(World):
            def execute(self, s, action, args):
                if action == "open" and args[1] == "microwave":
                    return self.dom.derive(s, self.objects), False
                return super().execute(s, action, args)

        sw = StuckWorld(truth, objs, 0.0, random.Random(0))
        n0 = len(agent.experience)
        r1 = agent.run_episode(sw, init, goal, budget=40)
        self.assertEqual(r1.outcome, "unexplained")
        self.assertLessEqual(len(agent.experience) - n0, 6)   # a few physical attempts, not 40 blind retries
        self.assertLessEqual(r1.failures, 4)
        del blocked


if __name__ == "__main__":
    unittest.main()
