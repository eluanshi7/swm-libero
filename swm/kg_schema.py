"""Lightweight schema and validator for the layered SWM offline knowledge graph (DESIGN §18.40).

Three knowledge tiers:
  1. meta_ontology: cross-domain templates and general triples (swm/ontology.py, docs/ontology/robot-kg.json)
  2. domain_pack: environment-specific classes, contracts, causal rules and skill recipes (libero-kg.json)
  3. instance_lineage: rollout traces and evaluation summaries distilled back into a domain_pack

Four layers inside a domain_pack:
  L1 ontology / L2 contracts / L3 causal_and_diagnosis / L4 tasks_and_eval

    from swm.kg_schema import validate_bundle
    errors = validate_bundle(bundle)
"""
from __future__ import annotations

from typing import Dict, List

from .ontology import TEMPLATES

SCHEMA_VERSION = "1.0"
KG_TIERS = ("meta_ontology", "domain_pack", "instance_lineage")
CHANNELS = ("manual_prior", "embodied_distilled")
VERIFICATION_STATUS = ("draft", "debug_verified", "heldout_verified", "certified")
LAYERS = ("ontology", "contracts", "causal_and_diagnosis", "tasks_and_eval")
DIAGNOSIS_CATEGORIES = ("perception_noise", "contact_noise", "entry", "scope", "world_gap", "infra")
RECIPE_TYPES = ("int", "float", "str")

LAYER_PREFIXES: Dict[str, str] = {
    "ontology.classes": "obj:",
    "ontology.predicates": "pred:",
    "contracts.skill_recipes": "recipe:",
    "causal_and_diagnosis.rules": "rule:",
    "causal_and_diagnosis.failure_modes": "diag:",
    "causal_and_diagnosis.negative_results": "neg:",
    "tasks_and_eval.goal_tasks": "task:",
}


def _check_provenance(tid: str, rec: dict, errors: List[str]) -> None:
    if rec.get("channel") not in CHANNELS:
        errors.append(f"{tid}: invalid or missing channel {rec.get('channel')!r}")
    if rec.get("verification_status") not in VERIFICATION_STATUS:
        errors.append(f"{tid}: invalid verification_status {rec.get('verification_status')!r}")
    refs = rec.get("evidence_refs")
    if not isinstance(refs, list) or not refs or not all(isinstance(x, str) and x for x in refs):
        errors.append(f"{tid}: evidence_refs must be a non-empty list of strings")
    if not rec.get("scope"):
        errors.append(f"{tid}: missing scope")


def _index(layer: dict, key: str, prefix: str, seen: Dict[str, str], errors: List[str]) -> dict:
    records = layer.get(key)
    if not isinstance(records, dict) or not records:
        errors.append(f"missing or empty layer section: {prefix.rstrip(':')} ({key})")
        return {}
    for tid, rec in records.items():
        if not tid.startswith(prefix):
            errors.append(f"typed id {tid!r} must start with {prefix!r}")
        if tid in seen:
            errors.append(f"duplicate typed id {tid!r} in {seen[tid]} and {key}")
        seen[tid] = key
        if not isinstance(rec, dict):
            errors.append(f"{tid}: record must be a dict")
            continue
        _check_provenance(tid, rec, errors)
    return records


def validate_bundle(bundle: dict) -> List[str]:
    """Validate a schema 1.0 knowledge bundle; returns a list of human-readable errors."""
    errors: List[str] = []
    if not isinstance(bundle, dict):
        return ["bundle must be a dict"]
    if bundle.get("schema_version") != SCHEMA_VERSION:
        errors.append(f"schema_version must be {SCHEMA_VERSION!r}, got {bundle.get('schema_version')!r}")
    if not bundle.get("name"):
        errors.append("missing bundle name")
    tier = bundle.get("kg_tier")
    if tier not in KG_TIERS:
        errors.append(f"invalid kg_tier {tier!r}")
    if tier == "domain_pack" and not bundle.get("extends"):
        errors.append("domain_pack must declare extends (meta-ontology id)")
    channels = bundle.get("channels", {})
    for ch in CHANNELS:
        if ch not in channels:
            errors.append(f"missing channel description: {ch}")
    for layer in LAYERS:
        if not isinstance(bundle.get(layer), dict):
            errors.append(f"missing top-level layer: {layer}")
    if errors:
        return errors

    seen: Dict[str, str] = {}
    ont = bundle["ontology"]
    classes = _index(ont, "classes", "obj:", seen, errors)
    preds = _index(ont, "predicates", "pred:", seen, errors)
    recipes = _index(bundle["contracts"], "skill_recipes", "recipe:", seen, errors)
    causal = bundle["causal_and_diagnosis"]
    rules = _index(causal, "rules", "rule:", seen, errors)
    diags = _index(causal, "failure_modes", "diag:", seen, errors)
    negs = _index(causal, "negative_results", "neg:", seen, errors)
    tasks = _index(bundle["tasks_and_eval"], "goal_tasks", "task:", seen, errors)

    for tid, rec in classes.items():
        if not isinstance(rec.get("is_a"), list) or not rec["is_a"]:
            errors.append(f"{tid}: is_a must be a non-empty list")

    for tid, rec in preds.items():
        sig = rec.get("signature")
        if not isinstance(sig, list) or not sig:
            errors.append(f"{tid}: missing predicate signature")
        if not rec.get("rule"):
            errors.append(f"{tid}: missing grounding rule")

    for tid, rec in recipes.items():
        if rec.get("type") not in RECIPE_TYPES:
            errors.append(f"{tid}: recipe type must be one of {RECIPE_TYPES}")
        else:
            try:
                cast = {"int": int, "float": float, "str": str}[rec["type"]]
                cast(rec.get("value"))
            except (TypeError, ValueError):
                errors.append(f"{tid}: value {rec.get('value')!r} cannot be cast to {rec['type']}")
        env_var = rec.get("env_var", tid.split(":", 1)[1])
        if not env_var.startswith("SWM_"):
            errors.append(f"{tid}: env_var {env_var!r} should start with SWM_")

    for tid, rec in rules.items():
        if rec.get("template") not in TEMPLATES:
            errors.append(f"{tid}: unknown ontology template {rec.get('template')!r}")
        for ref in rec.get("predicates", []):
            if ref not in preds:
                errors.append(f"{tid}: references unknown predicate {ref}")

    for tid, rec in diags.items():
        if rec.get("category") not in DIAGNOSIS_CATEGORIES:
            errors.append(f"{tid}: invalid diagnosis category {rec.get('category')!r}")
        if not rec.get("action") or not rec.get("anti_pattern"):
            errors.append(f"{tid}: diagnosis requires action and anti_pattern")

    for tid, rec in negs.items():
        if not rec.get("lesson"):
            errors.append(f"{tid}: negative result requires a lesson")

    for tid, rec in tasks.items():
        atoms = rec.get("goal_atoms")
        if not isinstance(atoms, list) or not atoms:
            errors.append(f"{tid}: goal_atoms must be a non-empty list")
            continue
        for atom in atoms:
            if not isinstance(atom, (list, tuple)) or not atom:
                errors.append(f"{tid}: malformed goal atom {atom!r}")
                continue
            if f"pred:{atom[0]}" not in preds:
                errors.append(f"{tid}: goal atom uses ungrounded predicate {atom[0]}")
            for obj in atom[1:]:
                if f"obj:{obj}" not in classes:
                    errors.append(f"{tid}: goal atom uses unknown object {obj}")

    proto = bundle["tasks_and_eval"].get("evaluation_protocol", {})
    if not proto.get("id", "").startswith("eval:"):
        errors.append("tasks_and_eval.evaluation_protocol.id must start with eval:")
    if not isinstance(proto.get("step_limits"), dict) or not proto["step_limits"]:
        errors.append("evaluation_protocol.step_limits must be a non-empty dict")
    if proto.get("zero_gt_fallback_required") is not True:
        errors.append("evaluation_protocol.zero_gt_fallback_required must be True")

    flat_pairs = [
        ("skill_recipes", recipes, "SWM_"),
        ("libero_rules", rules, "rule:"),
        ("failure_diagnosis", diags, "diag:"),
        ("goal_tasks", tasks, "task:"),
    ]
    for flat_key, nested, prefix in flat_pairs:
        flat = bundle.get(flat_key)
        if flat is not None and len(flat) != len(nested):
            errors.append(f"flat {flat_key} ({len(flat)}) out of sync with nested {prefix} ({len(nested)})")

    return errors
