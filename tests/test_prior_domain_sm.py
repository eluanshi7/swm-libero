"""Prior domain under the state model (SWM_STATE_MODEL=1; docs/state-model-item10.md): LIBERO-aligned open / closed /
device states, strict goal predicates, regions apart from supports, and accessible_for (open to the end + fits).
With the switch off the domain is byte-identical to before (checked here and in tests/test_prior_domain.py)."""
import unittest

from swm.pddl import fast_downward, find_fast_downward, read_domain, write_domain, write_problem
from swm.prior_domain import PriorDomain, check_registry
from swm.state import SymbolicState

HAS_FD = find_fast_downward() is not None


class Structure(unittest.TestCase):
    def test_switch_off_is_the_old_domain(self):
        for prof in ("generic", "pi05"):
            a, b = PriorDomain(prof, state_model=False), PriorDomain(prof, state_model=False)
            self.assertNotIn("closed_strict", write_domain(a.pddl()))
            self.assertNotIn("place_at", [x.name for x in a.actions])
            self.assertEqual(write_domain(a.pddl()), write_domain(b.pddl()))

    def test_vocabulary_registered_and_round_trip(self):
        for prof in ("generic", "pi05"):
            P = PriorDomain(prof, state_model=True)
            self.assertEqual(check_registry(P), [])
            text = write_domain(P.pddl())
            for name in ("closed_strict", "device_off_strict", "accessible_for", "place_at", "fits_open", "pick_any",
                         "located"):
                self.assertIn(name, text)
            canon = lambda rs: {(r.name, tuple(map(tuple, r.pre)), tuple(map(tuple, r.add)), tuple(map(tuple, r.delete)))
                                for r in rs}
            self.assertEqual(canon(read_domain(text).rules), canon(P.pddl().rules))

    def test_half_open_drawer_violates_nothing(self):
        P = PriorDomain(state_model=True)
        objs = {"right": "hand", "drawer": "fixture"}
        self.assertEqual(P.invariant_violations(SymbolicState.of(("openable", "drawer")), objs), [])
        self.assertTrue(PriorDomain(state_model=False).invariant_violations(SymbolicState.of(("openable", "drawer")), objs))

    def test_accessible_for_is_three_valued(self):
        P = PriorDomain(state_model=True)
        objs = {"bowl": "item", "drawer": "fixture"}
        base = {("openable", "drawer"), ("fits_open", "bowl", "drawer")}
        s = P.derive(SymbolicState(frozenset(base | {("open", "drawer")})), objs)
        self.assertTrue(s.holds(("accessible_for", "drawer", "bowl")))
        s = P.derive(SymbolicState(frozenset(base), frozenset({("open", "drawer")})), objs)
        self.assertIsNone(s.value(("accessible_for", "drawer", "bowl")))
        s = P.derive(SymbolicState(frozenset({("openable", "drawer"), ("open", "drawer")})), objs)   # does not fit
        self.assertFalse(s.holds(("accessible_for", "drawer", "bowl")))


@unittest.skipUnless(HAS_FD, "Fast Downward not installed (pip install up-fast-downward)")
class Planning(unittest.TestCase):
    def plan(self, P, objs, init, goal):
        init = SymbolicState(frozenset(init))
        res = fast_downward(write_domain(P.pddl()), write_problem(P.pddl(), "p", objs, init, goal),
                            search="astar(blind())")
        if res.plan is not None:
            self.assertEqual(P.validate(init, res.plan, goal, objs), (True, "ok"))
        return None if res.plan is None else [a for a, _ in res.plan]

    def kitchen(self, extra=()):
        objs = {"right": "hand", "bowl": "item", "table": "fixture", "drawer": "fixture"}
        init = {("on", "bowl", "table"), ("openable", "drawer"), ("containable", "drawer"), ("surface", "table"),
                ("graspable", "bowl"), ("can_place", "bowl", "table"), ("can_place", "bowl", "drawer")}
        init |= {("in_reach", "right", x) for x in ("bowl", "table", "drawer")}
        return objs, init | set(extra)

    def test_turn_off_from_a_reset_knob(self):
        """A knob at q = 0 is off by the state model but not by LIBERO's strict q < 0: S2 must still turn it."""
        objs = {"right": "hand", "knob": "fixture", "stove": "fixture"}
        init = {("controls", "knob", "stove"), ("turnable", "knob"), ("in_reach", "right", "knob"),
                ("device_off", "stove")}
        self.assertEqual(self.plan(PriorDomain(state_model=True), objs, init, [("device_off_strict", "stove")]),
                         ["rotate_off"])

    def test_half_open_drawer_is_opened_before_putting_in(self):
        objs, init = self.kitchen({("fits_open", "bowl", "drawer")})       # neither open nor closed: half open
        self.assertEqual(self.plan(PriorDomain(state_model=True), objs, init, [("in", "bowl", "drawer")]),
                         ["open", "pick_on", "place_in"])

    def test_what_does_not_fit_is_not_put_in(self):
        objs, init = self.kitchen({("closed", "drawer")})                   # no fits_open(bowl, drawer)
        self.assertIsNone(self.plan(PriorDomain(state_model=True), objs, init, [("in", "bowl", "drawer")]))

    def test_closed_but_not_strictly_is_closed_again(self):
        objs, init = self.kitchen({("closed", "drawer")})
        self.assertEqual(self.plan(PriorDomain(state_model=True), objs, init, [("closed_strict", "drawer")]), ["close"])

    def test_region_goal_by_place_at(self):
        objs = {"right": "hand", "plate": "item", "table": "fixture", "stove_front": "fixture"}
        init = {("on", "plate", "table"), ("graspable", "plate"), ("surface", "table"), ("region", "stove_front"),
                ("region_of", "stove_front", "table"), ("can_place", "plate", "stove_front"),
                ("can_place", "plate", "table")}
        init |= {("in_reach", "right", x) for x in ("plate", "table", "stove_front")}
        plan = self.plan(PriorDomain(state_model=True), objs, init, [("at", "plate", "stove_front"), ("on", "plate", "table")])
        self.assertEqual(plan, ["pick_on", "place_at"])

    def test_pick_from_a_region_clears_at(self):
        objs = {"right": "hand", "plate": "item", "table": "fixture", "stove_front": "fixture"}
        init = {("on", "plate", "table"), ("at", "plate", "stove_front"), ("graspable", "plate"), ("surface", "table"),
                ("region", "stove_front"), ("region_of", "stove_front", "table"), ("can_place", "plate", "table")}
        init |= {("in_reach", "right", x) for x in ("plate", "table", "stove_front")}
        P = PriorDomain(state_model=True)
        self.assertEqual(self.plan(P, objs, init, [("in_hand", "right", "plate")]), ["pick_at"])
        s = P.step(SymbolicState(frozenset(init)), "pick_at", ("right", "plate", "stove_front", "table"), objs)
        self.assertFalse(s.holds(("at", "plate", "stove_front")))
        self.assertIsNone(P.step(SymbolicState(frozenset(init)), "pick_on", ("right", "plate", "table"), objs))

    def test_compiled_goal_is_plannable(self):
        """The planner's goal is the compiled goal itself (geometry line, item-10 note 2): centered and the support's
        region come from place_on / place_at."""
        from swm.state_model import compile_goal
        objs = {"right": "hand", "bowl": "item", "plate": "item", "cheese": "item", "table": "fixture",
                "stove": "fixture", "stove_cook": "fixture"}
        init = {("on", "bowl", "table"), ("on", "cheese", "table"), ("graspable", "bowl"), ("graspable", "cheese"),
                ("surface", "table"), ("surface", "plate"), ("containable", "bowl"),
                ("region", "stove_cook"), ("region_of", "stove_cook", "stove"),
                ("can_place", "bowl", "plate"), ("can_place", "bowl", "stove_cook"), ("can_place", "cheese", "bowl")}
        init |= {("in_reach", "right", x) for x in objs if x != "right"}
        P = PriorDomain(state_model=True)
        self.assertEqual(self.plan(P, objs, init, compile_goal([("on", "bowl", "plate")])), ["pick_on", "place_on_item"])
        self.assertEqual(self.plan(P, objs, init, compile_goal([("on", "bowl", "stove")])), ["pick_on", "place_at"])
        self.assertEqual(self.plan(P, objs, init, compile_goal([("in", "cheese", "bowl")])),   # geometry line's catch
                         ["pick_on", "place_in_item"])

    def test_pick_an_item_whose_place_is_undecided(self):
        """B2 (geometry line): a cheese box sliding on the rack's bars has every place atom undecided; the planner reads
        them as false, so only pick_any can take it up again. It is not offered when a place is known or the item is
        anomalous."""
        objs = {"right": "hand", "cheese": "item", "table": "fixture", "rack": "fixture", "rack_region": "fixture"}
        init = {("graspable", "cheese"), ("surface", "table"), ("surface", "rack"), ("region", "rack_region"),
                ("region_of", "rack_region", "rack"), ("can_place", "cheese", "rack_region"),
                ("can_place", "cheese", "table")}
        init |= {("in_reach", "right", x) for x in objs if x != "right"}
        P = PriorDomain(state_model=True)
        goal = [("at", "cheese", "rack_region"), ("on", "cheese", "rack")]
        self.assertEqual(self.plan(P, objs, init, goal), ["pick_any", "place_at"])
        self.assertIsNone(self.plan(P, objs, init | {("anomaly", "cheese")}, goal))
        known = init | {("on", "cheese", "table")}
        self.assertEqual(self.plan(P, objs, known, goal), ["pick_on", "place_at"])
        self.assertNotIn("pick_any", [a for a, _ in P.applicable(SymbolicState(frozenset(known)), objs)])
        s = P.derive(SymbolicState(frozenset(init), frozenset({("on", "cheese", "rack")})), objs)
        self.assertIsNone(s.value(("located", "cheese")))                  # three-valued: undecided, not false

    def test_no_centre_on_a_fixture(self):
        """centered is predicted only onto / into an item: a fixture target (table, drawer) has no centre to check."""
        P = PriorDomain(state_model=True)
        for name in ("place_on", "place_in"):
            a = P.action(name)
            self.assertEqual(dict(a.params)["?d"], "fixture")
            self.assertNotIn("centered", [l.lit[0] for l in a.add])
            self.assertIn("centered", [l.lit[0] for l in P.action(name + "_item").add])


if __name__ == "__main__":
    unittest.main()
