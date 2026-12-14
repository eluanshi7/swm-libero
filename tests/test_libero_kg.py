"""Coverage tests for the offline LIBERO / LIBERO-Pro knowledge graph (swm/libero_kg.py)."""
import unittest

from swm.libero_kg import GOAL_TASKS_10, build_kg, diagnose_failure, validate_coverage
from swm.libero_pro import NAME
from swm.libero_scene import SM_OBJECTS, canonical


class LiberoKgTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kg = build_kg()

    def test_full_coverage_zero_errors(self):
        self.assertEqual(validate_coverage(self.kg), [])
        self.assertEqual(set(self.kg["goal_tasks"]), set(GOAL_TASKS_10))
        self.assertEqual(len(GOAL_TASKS_10), 10)

    def test_every_object_has_sam3_prompt(self):
        for obj, typ in SM_OBJECTS.items():
            entry = self.kg["classes"][obj]
            if typ == "hand":
                self.assertIn("proprioception", entry["grounding"])
            else:
                self.assertTrue(entry["sam3_prompt"], obj)
            self.assertTrue(entry["is_a"], obj)

    def test_pro_renamed_instances_resolve_to_grounded_names(self):
        for pro_name in ("yellow_cabinet_1_top_region", "bigger_akita_black_bowl_1",
                         "white_bottle_1", "yellow_cabinet_1_middle_region"):
            canon = canonical(pro_name)
            self.assertIn(canon, NAME, pro_name)
            self.assertIn(NAME[canon], SM_OBJECTS)

    def test_unseen_part_rule_present(self):
        ids = {r["id"] for r in self.kg["libero_rules"]}
        self.assertIn("L8_unseen_part_grounding", ids)
        self.assertIn("L1_drawer_sweep_block", ids)

    def test_noise_vs_world_gap_triage_order(self):
        self.assertEqual(diagnose_failure({"unsure": True, "slip": True}), "D1_perception_unsure")
        self.assertEqual(diagnose_failure({"boundary_drift": True}), "D2_mask_boundary_drift")
        self.assertEqual(diagnose_failure({"entry_violated": True, "slip": True}), "D5_entry_pose_offset")
        self.assertEqual(diagnose_failure({"half_closed": True}), "D4_incomplete_closure")
        self.assertEqual(diagnose_failure({"slip": True, "prior_success": True, "fails": 1, "noise_streak": 4}),
                         "D3_grasp_slip")
        self.assertEqual(diagnose_failure({"slip": True, "prior_success": True, "fails": 4, "noise_streak": 4}),
                         "D7_persistent_model_gap")
        self.assertEqual(diagnose_failure({"anomaly": True}), "D6_contact_jam_or_oversize")
        self.assertEqual(diagnose_failure({}), "D7_persistent_model_gap")

    def test_v02_distilled_experiment_knowledge(self):
        self.assertEqual(self.kg["name"], "swm-libero-ontology-v1.1")
        rule_ids = {r["id"] for r in self.kg["libero_rules"]}
        for rid in ("L9_thin_site_under_semantics", "L10_strict_turnoff_contact_sweep",
                    "L11_place_cache_invalidation", "L12_macro_resource_precondition", "L14_dynamic_item_vocabulary"):
            self.assertIn(rid, rule_ids)
        self.assertEqual(diagnose_failure({"thin_site_ceiling": True}), "D9_thin_site_ceiling_misjudge")
        self.assertEqual(diagnose_failure({"stale_pose": True, "unsure": True}), "D8_stale_occluded_item_pose")
        self.assertEqual(diagnose_failure({"prompt_miss": True}), "D10_duplicate_or_small_prompt_miss")
        self.assertEqual(self.kg["skill_recipes"]["SWM_LIBERO_KNOB_OFF_SWEEP"]["value"], "1.2")
        self.assertGreaterEqual(len(self.kg["negative_results"]), 4)
        self.assertIn("gpu_sweet_spot", self.kg["compute_scheduling"])

    def test_v11_official_goal_distillation(self):
        tasks = self.kg["tasks_and_eval"]["goal_tasks"]
        total = sum(sum(t["official_goal_50init"].values()) for t in tasks.values())
        self.assertEqual(total, 1659)
        self.assertEqual(tasks["task:put_the_bowl_on_the_plate"]["verification_status"], "certified")
        rack = tasks["task:put_the_wine_bottle_on_the_rack"]
        self.assertEqual(rack["official_goal_50init"]["task"], 0)
        self.assertIn("distilled_note", rack)
        self.assertEqual(diagnose_failure({"clean_geometry_contact_fail": True}),
                         "D12_clean_geometry_contact_placement_gap")
        cand = self.kg["contracts"]["candidate_recipes"]["recipe:wine_rack_tilted_lay"]
        self.assertEqual(cand["verification_status"], "draft")
        self.assertFalse(cand["active_by_default"])
        run = self.kg["tasks_and_eval"]["evaluation_runs"]["eval:libero-pro-goal-official-2000-20261214"]
        self.assertEqual(run["fallback_episodes"], 33)

    def test_k9d_external_candidates_are_draft_only(self):
        cands = self.kg["contracts"]["candidate_recipes"]
        self.assertGreaterEqual(len(cands), 6)
        for cid, rec in cands.items():
            self.assertEqual(rec["verification_status"], "draft", cid)
            self.assertEqual(rec["channel"], "manual_prior", cid)
            self.assertFalse(rec["active_by_default"], cid)
            self.assertNotIn(cid.split(":", 1)[1], self.kg["skill_recipes"])
        strats = self.kg["causal_and_diagnosis"]["candidate_strategies"]
        for sid in ("strat:point_patch_reground_swap", "strat:long_wrist_turn_reach"):
            self.assertEqual(strats[sid]["verification_status"], "draft", sid)
            self.assertFalse(strats[sid]["active_by_default"], sid)


if __name__ == "__main__":
    unittest.main()
