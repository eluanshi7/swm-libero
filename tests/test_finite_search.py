"""Validation of explicit search on finite, enumerable state spaces (DESIGN §6, §11 P1).

Ground truth is a brute-force enumeration of the toy domain's own step function (`Domain.step`),
which shares no code with the induced rules, `ts.explore`, or `search.Grounded`. Each check compares
the learned pipeline against that truth:

  * exhaustive induction  -> model reachable set == true reachable set
  * plans                 -> lengths of shortest_plan / BFS / A*(h_max) equal the true optimum,
                             and every returned plan executes on the true domain
  * h_max                 -> admissible on every reachable state
  * recoverable region    -> equals the true set of states that can reach the goal
  * partial induction     -> learned model never invents a transition (soundness), and any plan it
                             returns executes on the truth (completeness may still be missing)
  * truncation            -> reachability answers on a truncated graph raise, never silently 'no plan'
"""
import random
import unittest
from collections import deque

from swm.domains import BASKET_GOAL, KITCHEN_GOAL, basket, basket_init, kitchen, kitchen_init
from swm.induce import induce
from swm.rules import RuleSet
from swm.search import Grounded, bfs, best_first
from swm.state import SymbolicState
from swm.ts import TruncatedError, explore, recoverable, shortest_plan

INF = float("inf")


def truth_graph(D, init):
    """Brute-force reachable set of the true domain (commanded actions only)."""
    acts = D.ground_actions(commanded_only=True)
    start = frozenset(init.relations)
    seen, order, edges = {start}, [start], []
    q = deque([start])
    while q:
        u = q.popleft()
        for a, args in acts:
            r = D.actions[a][1](set(u), args)
            if r is None:
                continue
            v = frozenset(r)
            edges.append((u, a, args, v))
            if v not in seen:
                seen.add(v)
                order.append(v)
                q.append(v)
    return start, order, edges


def truth_dist_to_goal(order, edges, goal):
    """Exact distance (in actions) from every true state to the goal; absent = cannot reach."""
    rev = {}
    for u, _, _, v in edges:
        rev.setdefault(v, []).append(u)
    goals = {s for s in order if all(g in s for g in goal)}
    dist = {s: 0 for s in goals}
    q = deque(goals)
    while q:
        v = q.popleft()
        for u in rev.get(v, []):
            if u not in dist:
                dist[u] = dist[v] + 1
                q.append(u)
    return dist


def execute_on_truth(D, init_rel, plan):
    """Run a plan on the true domain; return the final true state or None if an action is illegal."""
    s = set(init_rel)
    for a, args in plan:
        r = D.actions[a][1](s, args)
        if r is None:
            return None
        s = set(r)
    return frozenset(s)


def induced_rules(D, data):
    return RuleSet([r.to_rule() for r in induce(data, D.type_of, D.constants)], D.type_of)


def exhaustive_data(D, order, acts):
    data = []
    for s in order:
        ss = SymbolicState(frozenset(s))
        for a, args in acts:
            data.append(D.attempt(ss, a, args))
    return data


class FiniteSearchValidation(unittest.TestCase):
    CASES = [
        # init_fn takes an rng (D.explore calls it with one); the concrete init is init_fn(random.Random(0))
        ("kitchen", kitchen, kitchen_init, KITCHEN_GOAL),
        ("basket", basket, lambda rng: basket_init(), BASKET_GOAL),
    ]

    @classmethod
    def setUpClass(cls):
        cls.truth = {}
        for name, mk, init_fn, goal in cls.CASES:
            D = mk()
            init = init_fn(random.Random(0))
            start, order, edges = truth_graph(D, init)
            cls.truth[name] = dict(D=D, init=init, start=start, order=order, edges=edges,
                                   goal=list(goal), dist=truth_dist_to_goal(order, edges, list(goal)))

    def test_exhaustive_model_equals_truth(self):
        for name, mk, _, _ in self.CASES:
            t = self.truth[name]
            D = t["D"]
            acts = D.ground_actions(commanded_only=True)
            rs = induced_rules(D, exhaustive_data(D, t["order"], acts))
            ts = explore(rs, t["init"], D.objects, max_states=10000)
            self.assertFalse(ts.truncated, name)
            model = {frozenset(s.relations) for s in ts.states}
            self.assertEqual(model, set(t["order"]), name)

    def test_plans_are_optimal_and_executable_on_truth(self):
        for name, mk, _, _ in self.CASES:
            t = self.truth[name]
            D, goal = t["D"], t["goal"]
            acts = D.ground_actions(commanded_only=True)
            rs = induced_rules(D, exhaustive_data(D, t["order"], acts))
            ts = explore(rs, t["init"], D.objects, max_states=10000)
            best = t["dist"][t["start"]]

            sp = shortest_plan(ts, goal)
            self.assertIsNotNone(sp, name)
            plan_ts = [(ts.edges[e][1], ts.edges[e][2]) for e in sp]
            self.assertEqual(len(plan_ts), best, name)
            final = execute_on_truth(D, t["start"], plan_ts)
            self.assertIsNotNone(final, name)
            self.assertTrue(all(g in final for g in goal), name)

            G = Grounded(rs, D.objects)
            bplan, _ = bfs(G, t["start"], goal)
            self.assertEqual(len(bplan), best, name)
            aplan, _ = best_first(G, t["start"], goal, lambda s: G.relaxed(s, goal)[0], weight_g=1.0)
            self.assertEqual(len(aplan), best, name)
            final = execute_on_truth(D, t["start"], aplan)
            self.assertIsNotNone(final, name)
            self.assertTrue(all(g in final for g in goal), name)

    def test_hmax_is_admissible_on_every_reachable_state(self):
        for name, mk, _, _ in self.CASES:
            t = self.truth[name]
            D, goal = t["D"], t["goal"]
            acts = D.ground_actions(commanded_only=True)
            rs = induced_rules(D, exhaustive_data(D, t["order"], acts))
            G = Grounded(rs, D.objects)
            for s in t["order"]:
                h = G.relaxed(s, goal)[0]
                d = t["dist"].get(s)
                if d is None:
                    self.assertEqual(h, INF, name)
                else:
                    self.assertLessEqual(h, d, f"{name}: h_max={h} > true distance {d}")

    def test_recoverable_region_equals_truth(self):
        for name, mk, _, _ in self.CASES:
            t = self.truth[name]
            D, goal = t["D"], t["goal"]
            acts = D.ground_actions(commanded_only=True)
            rs = induced_rules(D, exhaustive_data(D, t["order"], acts))
            ts = explore(rs, t["init"], D.objects, max_states=10000)
            rec = {frozenset(ts.states[i].relations) for i in recoverable(ts, goal)}
            self.assertEqual(rec, set(t["dist"].keys()), name)

    def test_unreachable_goal_has_no_plan_and_empty_region(self):
        name = "kitchen"
        t = self.truth[name]
        D = t["D"]
        goal = [("in", "bowl", "nowhere")]  # no such object: unreachable by construction
        acts = D.ground_actions(commanded_only=True)
        rs = induced_rules(D, exhaustive_data(D, t["order"], acts))
        ts = explore(rs, t["init"], D.objects, max_states=10000)
        self.assertIsNone(shortest_plan(ts, goal))
        self.assertEqual(recoverable(ts, goal), set())

    def test_partial_induction_is_sound_and_plans_execute(self):
        """Learning from few transitions may miss states (incomplete) but must not invent any."""
        for name, mk, init_fn, _ in self.CASES:
            t = self.truth[name]
            D, goal = t["D"], t["goal"]
            for n in (5, 10, 20, 40):
                for seed in range(3):
                    rs = induced_rules(D, D.explore(init_fn, n, seed=seed))
                    ts = explore(rs, t["init"], D.objects, max_states=10000)
                    model = {frozenset(s.relations) for s in ts.states}
                    self.assertTrue(model <= set(t["order"]), f"{name} n={n} seed={seed}: spurious states")
                    sp = shortest_plan(ts, goal)
                    if sp is not None:
                        plan = [(ts.edges[e][1], ts.edges[e][2]) for e in sp]
                        final = execute_on_truth(D, t["start"], plan)
                        self.assertIsNotNone(final, f"{name} n={n} seed={seed}: plan illegal on truth")
                        self.assertTrue(all(g in final for g in goal), f"{name} n={n} seed={seed}")

    def test_truncated_graph_raises_instead_of_answering_no(self):
        t = self.truth["kitchen"]
        D, goal = t["D"], t["goal"]
        acts = D.ground_actions(commanded_only=True)
        rs = induced_rules(D, exhaustive_data(D, t["order"], acts))
        ts = explore(rs, t["init"], D.objects, max_states=4)
        self.assertTrue(ts.truncated)
        with self.assertRaises(TruncatedError):
            shortest_plan(ts, goal)
        with self.assertRaises(TruncatedError):
            recoverable(ts, goal)
        # explicit opt-in: None means 'not found in the explored part', and the caller knows it
        self.assertIsNone(shortest_plan(ts, goal, allow_partial=True))


class LiberoMiniExhaustive(unittest.TestCase):
    """Larger domain with distractors: 20480 reachable states (about 13 s)."""

    def test_T2_exhaustive_model_equals_truth_and_plan_is_optimal(self):
        from swm.domains import LIBERO_TASKS, libero_mini
        task = next(t for t in LIBERO_TASKS if t["id"] == "T2")
        D = libero_mini()
        init = task["init"](random.Random(0))
        goal = task["goal"]
        start, order, edges = truth_graph(D, init)
        dist = truth_dist_to_goal(order, edges, goal)
        acts = D.ground_actions(commanded_only=True)
        rs = induced_rules(D, exhaustive_data(D, order, acts))
        ts = explore(rs, init, D.objects, max_states=50000)
        self.assertFalse(ts.truncated)
        self.assertEqual({frozenset(s.relations) for s in ts.states}, set(order))
        sp = shortest_plan(ts, goal)
        self.assertEqual(len(sp), dist[start])
        final = execute_on_truth(D, start, [(ts.edges[e][1], ts.edges[e][2]) for e in sp])
        self.assertTrue(all(g in final for g in goal))


if __name__ == "__main__":
    unittest.main()
