"""Offline oracle checks for swm/ontology.py and swm/ontology_eval.py."""
import unittest

from swm.ontology import TEMPLATES
from swm.ontology_eval import eval_case, suite
from swm.semantic_eval import compile_invention


class OntologyEvalTest(unittest.TestCase):
    def test_templates_have_valid_structure(self):
        self.assertGreaterEqual(len(TEMPLATES), 8)
        kinds = {t["kind"] for t in TEMPLATES.values()}
        self.assertIn("blocking", kinds)
        self.assertIn("enabler_not_blocker", kinds)

    def test_oracle_passes_all_eight_scenarios(self):
        for case in suite():
            if case["template"].startswith(("T1", "T2")):
                if case["template"] == "T1_safety_interlock":
                    btn, dev = case["blocked_args"][1], case["blocked_args"][2]
                    prop = {"derived": f"blocked_if_open_{dev}", "rel": f"open_blocks_{dev}",
                            "pred": "open", "when_true": True, "ctx_types": ["thing"],
                            "var_types": ["thing", "thing"], "guard": "", "add_pre_to": "press_on",
                            "facts": [[f"open_blocks_{dev}", dev, btn, dev]]}
                else:
                    top, base, surf = case["blocked_args"][1], case["blocked_args"][1], case["blocked_args"][2]
                    top = next(o for o, t in case["objs"].items() if t == "item" and o != base)
                    prop = {"derived": f"blocked_by_item_on_{base}", "rel": "on_blocks_pick",
                            "pred": "on", "when_true": True, "ctx_types": ["item", "thing"],
                            "var_types": ["item", "thing"], "guard": "", "add_pre_to": "pick_on",
                            "facts": [["on_blocks_pick", top, base, base, surf]]}
                kb, msg = compile_invention(prop, case)
                self.assertIsNotNone(kb, f"{case['id']}: {msg}")
            else:
                prop = {"no_block": True}
            res = eval_case(case, prop)
            self.assertTrue(res["pass"], f"{case['id']}: {res}")

    def test_trap_rejects_false_invention(self):
        trap = [c for c in suite() if c["id"] == "E7_bottle_trap"][0]
        res = eval_case(trap, {"no_block": False, "pred": "open"})
        self.assertFalse(res["pass"])
        self.assertEqual(res["gate"], "false_invention")


if __name__ == "__main__":
    unittest.main()
