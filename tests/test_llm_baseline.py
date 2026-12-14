"""LLM baselines (DESIGN §10.7) with a fake LLM: the loop, parsing, legality and false-'done' accounting."""
import json
import random
import re
import unittest

from swm.llm_baseline import parse, run_llm, static_predicates, system_prompt, user_prompt
from swm.longhorizon import OBJECTS, knowledge_base, scene
from swm.repair import satisfied
from swm.state import SymbolicState

GOAL = [("in", "bowl", "drawer"), ("closed", "drawer")]
# a valid plan for GOAL from scene() (checked in test_plan_is_valid); in-process A* takes ~20 s in this kitchen
PLAN = [("pick_on", ("left", "bowl", "table")), ("open", ("right", "drawer")),
        ("place_in", ("left", "bowl", "drawer")), ("close", ("left", "drawer"))]
FACT = re.compile(r"(\w+)\(([^)]*)\)")


class FakeLLM:
    """Replies from a script: 'plan' = the next step of a plan from the current state (an oracle),
    or fixed replies. Reads the state back from the user prompt the way a real model would see it."""

    def __init__(self, kb, mode="plan", replies=None):
        self.kb, self.mode, self.replies, self.calls, self.plan = kb, mode, list(replies or []), 0, None

    def chat(self, system, user):
        self.calls += 1
        if self.mode == "fixed":
            content = self.replies.pop(0) if self.replies else '{"action": "done"}'
        else:
            facts = user.split("=== Current state")[1].split("===")[1].strip().split("\n")[0]
            rel = {(m.group(1), *[x.strip() for x in m.group(2).split(",")]) for m in FACT.finditer(facts)}
            fixed = {a for a in scene().relations if a[0] in STATICS}
            s = self.kb.derive(SymbolicState(frozenset(rel | fixed)), OBJECTS)
            if satisfied(s, GOAL):
                content = '{"action": "done"}' if "Actions allowed now" not in user else '{"choice": "done"}'
            else:
                if self.plan is None:                   # p = 1, q = 0 in these tests: replay a fixed plan
                    self.plan = list(PLAN)
                a, args = self.plan.pop(0)
                if "Actions allowed now" in user:
                    lines = user.split("=== Actions allowed now ===")[1].strip().split("\n")
                    i = next(n for n, ln in enumerate(lines, 1) if ln.split(". ", 1)[1] == f"{a}({', '.join(args)})")
                    content = json.dumps({"choice": i})
                else:
                    content = json.dumps({"action": a, "args": list(args)})
        return {"content": content, "finish": "stop", "reasoning_chars": 0, "prompt_tokens": len(system + user) // 4,
                "completion_tokens": 10, "seconds": 0.01}


KB = knowledge_base()
STATICS = static_predicates(KB)


class TestLLMBaseline(unittest.TestCase):
    def setUp(self):
        self.kb = KB
        self.init = scene(random.Random(1))

    def run_(self, method, llm, p=1.0, q=0.0, budget=20):
        sp = system_prompt(self.kb, OBJECTS, self.init, method == "llm_legal")
        return run_llm(method, llm, self.kb, OBJECTS, self.init, GOAL, p, q, random.Random(0), budget, sp)

    def test_plan_is_valid(self):
        ok, why = self.kb.validate(self.init, PLAN, GOAL, OBJECTS)
        self.assertTrue(ok, why)

    def test_parse(self):
        legal = [("open", ("left", "drawer")), ("pick_on", ("right", "bowl", "table"))]
        self.assertEqual(parse('think...\n{"choice": 2}', legal), ("pick_on", ("right", "bowl", "table")))
        self.assertEqual(parse('{"choice": "done"}', legal), "done")
        self.assertIsNone(parse('{"choice": 7}', legal))
        self.assertEqual(parse('x {"action": "open", "args": ["left", "drawer"]}', None), ("open", ("left", "drawer")))
        self.assertEqual(parse('{"action": "DONE"}', None), "done")
        self.assertIsNone(parse("I would open the drawer.", None))
        # format slips seen from the 4B are accepted when the intent is unambiguous
        self.assertEqual(parse('{"choice": "pick_on(right, bowl, table)}"', legal), ("pick_on", ("right", "bowl", "table")))
        self.assertIsNone(parse('{"choice": "pick_on(left, bowl, table)"}', legal))          # not in the list
        self.assertEqual(parse('{"action": "open(left, drawer)"}', None), ("open", ("left", "drawer")))
        self.assertEqual(parse('{"action": "done}', None), "done")
        self.assertEqual(parse('I will do open(left, drawer)', None, {"open"}), ("open", ("left", "drawer")))
        self.assertIsNone(parse('maybe f(x) first', None, {"open"}))

    def test_prompts_share_static_part(self):
        sp = system_prompt(self.kb, OBJECTS, self.init, False)
        self.assertIn("(:action pick_on", sp)
        self.assertIn("can_place(bowl, drawer)", sp)                       # fixed facts once, in the system part
        up = user_prompt(STATICS, self.kb.derive(self.init, OBJECTS), GOAL, [], None)
        self.assertNotIn("can_place", up)
        self.assertIn("closed(drawer)", up)
        self.assertEqual(sp, system_prompt(self.kb, OBJECTS, scene(random.Random(5)), False))   # cacheable

    def test_oracle_llm_succeeds_both_methods(self):
        for m in ("llm_rag", "llm_legal"):
            r = self.run_(m, FakeLLM(self.kb))
            self.assertTrue(r["success"], m)
            self.assertTrue(r["claimed_done"])
            self.assertFalse(r["false_done"])
            self.assertEqual(r["illegal"], 0)

    def test_illegal_and_unreadable_and_false_done(self):
        llm = FakeLLM(self.kb, "fixed", ['{"action": "place_in", "args": ["left", "bowl", "drawer"]}',  # not holding
                                         "no json here", '{"action": "done"}'])
        r = self.run_("llm_rag", llm)
        self.assertEqual((r["illegal"], r["invalid"], r["steps"]), (1, 1, 2))
        self.assertTrue(r["claimed_done"] and r["false_done"])
        self.assertFalse(r["success"])

    def test_budget_ends_episode(self):
        r = self.run_("llm_rag", FakeLLM(self.kb, "fixed", ['{"action": "nonsense", "args": []}'] * 50), budget=5)
        self.assertEqual((r["steps"], r["illegal"], r["claimed_done"]), (5, 5, False))


class TestMemory(unittest.TestCase):
    def test_reflect_parses_and_keeps_notes(self):
        from swm.h3_incomplete import reflect
        task = {"goal": GOAL}
        r = {"trace": ["1. open(left, drawer) -> state changed"], "success": False, "unmet": ["closed(drawer)"],
             "claimed_done": True, "steps": 1}

        class Notes:
            def __init__(self, content):
                self.content = content

            def _call(self, system, user, think, max_tokens):
                assert "closed(drawer)" in user and "(none)" in user
                return {"content": self.content}
        new = reflect(Notes("Here are my notes:\n- close the drawer at the end\n* check the goal before done\nthanks"),
                      "sys", [], task, r, False)
        self.assertEqual(new, ["- close the drawer at the end", "- check the goal before done"])
        self.assertEqual(reflect(Notes(""), "sys", [], task, r, False), [])          # nothing usable: keep old


if __name__ == "__main__":
    unittest.main()
