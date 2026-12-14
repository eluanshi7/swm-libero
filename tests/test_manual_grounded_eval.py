"""Offline oracle check for swm/manual_grounded_eval.py (manuals + microwave case)."""
import unittest

from swm.manual_grounded_eval import MANUALS, ONTOLOGY, all_cases
from swm.semantic_eval import compile_invention, eval_invention


class ManualGroundedEvalTest(unittest.TestCase):
    def test_manuals_cover_all_cases_and_oracle_passes(self):
        for case in all_cases():
            self.assertIn(case["id"], MANUALS)
            if case["id"] == "B3_plate":
                prop = {"derived": "blocked_by_item_on_plate", "rel": "on_blocks_pick", "pred": "on",
                        "when_true": True, "ctx_types": ["item", "thing"], "var_types": ["item", "thing"],
                        "guard": "", "add_pre_to": "pick_on",
                        "facts": [["on_blocks_pick", "bowl", "plate", "plate", "table"]]}
            else:
                btn = case["blocked_args"][1]
                dev = case["blocked_args"][2]
                prop = {"derived": f"blocked_if_open_{dev}", "rel": f"open_blocks_{dev}", "pred": "open",
                        "when_true": True, "ctx_types": ["thing"], "var_types": ["thing", "thing"],
                        "guard": "", "add_pre_to": "press_on",
                        "facts": [[f"open_blocks_{dev}", dev, btn, dev]]}
            kb, msg = compile_invention(prop, case)
            self.assertIsNotNone(kb, f"{case['id']}: {msg}")
            self.assertTrue(eval_invention(kb, case)["pass"], case["id"])
        for tpl in ONTOLOGY["templates"].values():
            self.assertTrue(tpl["derived_rule"])


if __name__ == "__main__":
    unittest.main()
