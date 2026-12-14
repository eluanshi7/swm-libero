"""Schema validation tests for the layered SWM knowledge graph (swm/kg_schema.py)."""
import copy
import unittest

from swm.kg_schema import LAYERS, SCHEMA_VERSION, validate_bundle
from swm.libero_kg import build_kg


class KgSchemaTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = build_kg()

    def test_built_bundle_passes_schema(self):
        self.assertEqual(self.bundle["schema_version"], SCHEMA_VERSION)
        self.assertEqual(self.bundle["kg_tier"], "domain_pack")
        for layer in LAYERS:
            self.assertIn(layer, self.bundle)
        self.assertEqual(validate_bundle(self.bundle), [])

    def test_rejects_missing_provenance_and_bad_channel(self):
        bad = copy.deepcopy(self.bundle)
        del bad["causal_and_diagnosis"]["rules"]["rule:L1_drawer_sweep_block"]["evidence_refs"]
        bad["causal_and_diagnosis"]["rules"]["rule:L2_support_stack_block"]["channel"] = "web_scrape"
        errs = validate_bundle(bad)
        self.assertTrue(any("evidence_refs" in e for e in errs))
        self.assertTrue(any("channel" in e for e in errs))

    def test_rejects_dangling_predicate_reference(self):
        bad = copy.deepcopy(self.bundle)
        bad["causal_and_diagnosis"]["rules"]["rule:L9_thin_site_under_semantics"]["predicates"].append("pred:teleport")
        self.assertTrue(any("pred:teleport" in e for e in validate_bundle(bad)))

    def test_rejects_unknown_template_and_bad_recipe_type(self):
        bad = copy.deepcopy(self.bundle)
        bad["causal_and_diagnosis"]["rules"]["rule:L1_drawer_sweep_block"]["template"] = "T99_nonexistent"
        bad["contracts"]["skill_recipes"]["recipe:SWM_LIBERO_MARGIN"]["value"] = "not_an_int"
        errs = validate_bundle(bad)
        self.assertTrue(any("T99_nonexistent" in e for e in errs))
        self.assertTrue(any("cannot be cast" in e for e in errs))

    def test_rejects_gt_fallback_protocol_and_flat_drift(self):
        bad = copy.deepcopy(self.bundle)
        bad["tasks_and_eval"]["evaluation_protocol"]["zero_gt_fallback_required"] = False
        bad["skill_recipes"].pop("SWM_LIBERO_MARGIN")
        errs = validate_bundle(bad)
        self.assertTrue(any("zero_gt_fallback_required" in e for e in errs))
        self.assertTrue(any("out of sync" in e for e in errs))

    def test_goal_task_objects_and_predicates_resolve(self):
        bad = copy.deepcopy(self.bundle)
        bad["tasks_and_eval"]["goal_tasks"]["task:put_the_bowl_on_the_stove"]["goal_atoms"][0][1] = "ghost_bowl"
        self.assertTrue(any("ghost_bowl" in e for e in validate_bundle(bad)))


if __name__ == "__main__":
    unittest.main()
