"""Offline checks for swm/semantic_eval.py: JSON extraction, goal suite, and Invented-rule gate."""
import unittest

from swm.semantic_eval import (blocking_suite, compile_invention, eval_invention, extract_json,
                               goal_suite)
from swm.goal_translate import compile_instruction


class SemanticEvalTest(unittest.TestCase):
    def test_extract_json(self):
        self.assertEqual(extract_json('```json\n{"a": 1}\n```'), {"a": 1})
        self.assertEqual(extract_json('prefix {"b": [1, 2]} suffix'), {"b": [1, 2]})
        self.assertIsNone(extract_json("no json here"))

    def test_goal_suite_expectations_with_mock(self):
        from swm.goal_translate import AmbiguousReference

        class MockTr:
            def __init__(self, spec):
                self.spec = spec

            def translate(self, instruction, state):
                if isinstance(self.spec, Exception):
                    raise self.spec
                return self.spec

        expected = {
            "G1": [("in", "bowl", "drawer"), ("closed", "drawer")],
            "G2": [("on", "cup", "table")],
            "G3": [("closed", "drawer")],
            "G4": [("clean", "bowl")],
            "G5": [("open", "bowl")],
            "G6": AmbiguousReference("碗", ["bowl", "bowl_2"]),
            "G7": [("in", "bowl", "drawer")],
            "G8": [("device_on", "button")],
            "G9": [("in", "cup", "microwave"), ("closed", "microwave")],
            "G10": [("open", "microwave")],
        }
        for c in goal_suite():
            chk = compile_instruction(c["instruction"], MockTr(expected[c["id"]]), c["dom"], c["objs"], c["state"])
            self.assertEqual(chk.status, c["expected"], f"{c['id']}: {chk.reason}")

    def test_invented_oracle_passes_all_families(self):
        for case in blocking_suite():
            if case["id"] == "B3_plate":
                prop = {"derived": "on_blocks_pick", "rel": "blocks_pick", "pred": "on", "when_true": True,
                        "ctx_types": ["item", "thing"], "var_types": ["item", "thing"], "guard": "",
                        "add_pre_to": "pick_on",
                        "facts": [["blocks_pick", "bowl", "plate", "plate", "table"]], "reason": "stacked bowl"}
            else:
                prop = {"derived": "open_blocks", "rel": "open_blocks", "pred": "open", "when_true": True,
                        "ctx_types": ["thing"], "var_types": [t for _, t in case["dom"].action(case["action"]).params if t != "hand"],
                        "guard": "", "add_pre_to": case["action"], "facts": [], "reason": "open fixture blocks"}
                # learned fact: drawer/blender/tank_cover blocks the target object
                tgt = case["blocked_args"][1] if case["action"] == "pick_on" else case["blocked_args"][2]
                fixture = "top_drawer" if case["id"] == "B1_drawer" else ("blender" if case["id"] == "B2_blender" else "tank_cover")
                if case["action"] == "pick_on":
                    prop["facts"] = [["open_blocks", fixture, "bowl", "table"]]
                else:
                    prop["var_types"] = ["thing", "thing"]
                    prop["facts"] = [["open_blocks", fixture, "button_b" if case["id"] == "B2_blender" else "button_c", tgt]]
            kb, msg = compile_invention(prop, case)
            self.assertIsNotNone(kb, f"{case['id']}: {msg}")
            res = eval_invention(kb, case)
            self.assertTrue(res["pass"], f"{case['id']}: {res}")

    def test_reserved_predicate_name_rejected(self):
        case = blocking_suite()[1]
        bad = {"derived": "pressable", "rel": "open_blocks", "pred": "open", "when_true": True,
               "ctx_types": ["thing"], "var_types": ["thing", "thing"], "guard": "",
               "add_pre_to": "press_on", "facts": [["open_blocks", "blender", "button_b", "blender"]]}
        kb, msg = compile_invention(bad, case)
        self.assertIsNone(kb)
        self.assertEqual(msg, "name_collision:pressable")


if __name__ == "__main__":
    unittest.main()
