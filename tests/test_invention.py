"""Self-repair beyond the action's arguments (DESIGN §10.8), checked in a symbolic stand-in of the LIBERO scene:
a third-object constraint (open top drawer blocks picking the bowl from the table) must be learned as an
invented predicate + learned fact, and an executor-capability gap (middle drawer never opens) as a contract-layer
exception — not as a world rule. No physics needed."""
import random
import unittest

from swm.libero_scene import OBJECTS, statics
from swm.prior_domain import Invented, L, PriorDomain
from swm.repair import Agent, World, astar_plan
from swm.state import SymbolicState


class BlockedWorld(World):
    """True rules = the prior, plus: pick bowl from the table fails while the top drawer is open; opening the
    middle drawer always fails. Optional executor noise eps."""

    def execute(self, s, action, args):
        d = self.dom.derive(s, self.objects)
        if action == "pick_on" and args[1] == "bowl" and args[2] == "table" and ("open", "top_drawer") in d.relations:
            return d, False
        if action == "open" and args[1] == "middle_drawer":
            return d, False
        return super().execute(s, action, args)


def init_state():
    dyn = {("on", x, "table") for x in ("bowl", "cheese", "wine", "plate")}
    dyn |= {("closed", d) for d in ("top_drawer", "middle_drawer", "bottom_drawer")}
    return SymbolicState(frozenset(statics() | dyn))


def judge(kind, action, lit, fact):
    if kind == "invent":
        return action == "pick_on" and fact == ("open_blocks", "top_drawer", "bowl", "table")
    if kind == "exception":
        return action == "open" and fact == ("unsupported_open", "middle_drawer")
    return False


def planner(dom, objects, init, goal):
    return astar_plan(dom, objects, init, goal, limit=20000)


class TestInvention(unittest.TestCase):
    def test_domain_invented_predicate(self):
        kb = PriorDomain()
        kb.invented.append(Invented("blocked_if_open", "open_blocks", "open", True, ["thing"], ["item", "thing"]))
        kb.learned_facts.add(("open_blocks", "top_drawer", "bowl", "table"))
        kb.action("pick_on").pre.append(L("not", "blocked_if_open", "?x", "?s"))
        kb.invalidate()
        s = kb.derive(init_state(), OBJECTS)
        self.assertIsNotNone(kb.step(s, "pick_on", ("right", "bowl", "table"), OBJECTS))
        s_open = kb.derive(SymbolicState(frozenset((s.relations - {("closed", "top_drawer")}) | {("open", "top_drawer")})), OBJECTS)
        self.assertIsNone(kb.step(s_open, "pick_on", ("right", "bowl", "table"), OBJECTS))      # blocked
        self.assertIsNotNone(kb.step(s_open, "pick_on", ("right", "cheese", "table"), OBJECTS))  # others are not
        self.assertIn("(:derived (blocked_if_open", "\n".join(kb.pddl().axioms))

    def test_gated_learns_invention_and_exception(self):
        kb = PriorDomain()
        agent = Agent(kb, OBJECTS, mode="gated", planner=planner, context=True, exceptions=True, judge=judge)
        world = BlockedWorld(PriorDomain(), OBJECTS, eps=0.0, rng=random.Random(0))
        goal = [("in", "bowl", "top_drawer"), ("closed", "top_drawer")]
        r = agent.run_episode(world, init_state(), goal, budget=40)
        kinds = [(p.kind, p.correct) for p in agent.patches]
        self.assertIn(("invent", True), kinds, agent.log)
        self.assertTrue(all(c for _, c in kinds), kinds)                 # nothing wrong accepted
        self.assertTrue(r.success, agent.log)                            # replanned around it in the same episode
        # second episode: the learned rule is used from the start (no failure on the bowl)
        f0 = agent.failures
        r2 = agent.run_episode(world, init_state(), goal, budget=40)
        self.assertTrue(r2.success)
        self.assertEqual(agent.failures, 0)
        # executor gap: the middle drawer → contract exception, then a clean "no plan" (safe stop)
        r3 = agent.run_episode(world, init_state(), [("in", "cheese", "middle_drawer"), ("closed", "middle_drawer")], budget=40)
        self.assertFalse(r3.success)
        self.assertIn(("exception", True), [(p.kind, p.correct) for p in agent.patches], agent.log)
        self.assertEqual(r3.outcome, "no_plan")
        del f0

    def test_without_context_it_stays_unexplained(self):
        agent = Agent(PriorDomain(), OBJECTS, mode="gated", planner=planner)
        world = BlockedWorld(PriorDomain(), OBJECTS, eps=0.0, rng=random.Random(0))
        r = agent.run_episode(world, init_state(), [("in", "bowl", "top_drawer"), ("closed", "top_drawer")], budget=30)
        self.assertFalse(r.success)
        self.assertFalse(any(p.kind == "invent" for p in agent.patches))
        self.assertTrue(any("UNEXPLAINED" in x for x in agent.log))


if __name__ == "__main__":
    unittest.main()
