"""Runtime loader for the versioned offline knowledge bundle (dual-channel offline → online transfer).

Loads the exported domain KG JSON (default: docs/ontology/libero-kg.json) so executors, worlds and diagnosis
tools can consume distilled knowledge directly instead of relying on hand-synced environment variables.
Schema 1.0 bundles (DESIGN §18.40) are validated on load and read from the four nested layers first.

    from swm.knowledge_bundle import load_bundle, apply_recipes_to_world, apply_recipes_to_env, diagnose
"""
from __future__ import annotations

import json
import os
from typing import Dict, Iterator, Optional, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_KG_PATH = os.path.join(ROOT, "docs", "ontology", "libero-kg.json")


def load_bundle(path: Optional[str] = None, validate: bool = True) -> dict:
    p = path or os.environ.get("SWM_KG_PATH") or DEFAULT_KG_PATH
    if not os.path.exists(p) or os.environ.get("SWM_KG_REBUILD") == "1":
        from .libero_kg import build_kg
        return build_kg()
    with open(p, encoding="utf-8") as f:
        bundle = json.load(f)
    if validate and bundle.get("schema_version"):
        from .kg_schema import validate_bundle
        errs = validate_bundle(bundle)
        if errs:
            raise ValueError(f"Invalid knowledge bundle {p}: " + "; ".join(errs))
    return bundle


def _iter_recipes(bundle: dict) -> Iterator[Tuple[str, str, dict]]:
    nested = bundle.get("contracts", {}).get("skill_recipes")
    if nested:
        for tid, rec in nested.items():
            yield tid, rec.get("env_var", tid.split(":", 1)[1]), rec
    else:
        for key, rec in bundle.get("skill_recipes", {}).items():
            yield key, key, rec


def _cast(rec: dict):
    t = rec.get("type", "str")
    v = rec["value"]
    if t == "int":
        return int(v)
    if t == "float":
        return float(v)
    return str(v)


def apply_recipes_to_env(bundle: Optional[dict] = None, env: Optional[dict] = None,
                         overrides: Optional[dict] = None) -> Dict[str, str]:
    """Apply SKILL_RECIPES to an environment mapping (existing explicit env vars take precedence)."""
    b = bundle or load_bundle()
    target = os.environ if env is None else env
    applied = {}
    for _, env_var, rec in _iter_recipes(b):
        if overrides and env_var in overrides:
            target[env_var] = str(overrides[env_var])
        elif env_var not in target:
            target[env_var] = str(rec["value"])
        applied[env_var] = str(target[env_var])
    return applied


def apply_recipes_to_world(world, bundle: Optional[dict] = None,
                           overrides: Optional[dict] = None) -> Dict[str, object]:
    """Apply SKILL_RECIPES as instance-level attributes on a LiberoWorld-like object (post-import safe)."""
    b = bundle or load_bundle()
    applied = {}
    for _, env_var, rec in _iter_recipes(b):
        attr = rec.get("attr")
        if not attr:
            continue
        if overrides and env_var in overrides:
            val = _cast({**rec, "value": str(overrides[env_var])})
        else:
            val = _cast(rec)
        setattr(world, attr, val)
        applied[attr] = val
    return applied


def _diagnosis_table(bundle: dict) -> list:
    nested = bundle.get("causal_and_diagnosis", {}).get("failure_modes")
    if nested:
        return [dict(rec, id=tid.split(":", 1)[1]) for tid, rec in nested.items()]
    return bundle.get("failure_diagnosis", [])


def _negative_results(bundle: dict) -> list:
    nested = bundle.get("causal_and_diagnosis", {}).get("negative_results")
    if nested:
        return [dict(rec, id=tid.split(":", 1)[1]) for tid, rec in nested.items()]
    return bundle.get("negative_results", [])


def diagnose(flags: dict, bundle: Optional[dict] = None) -> dict:
    """Query the KG failure-triage table and attach relevant negative-result lessons."""
    from .libero_kg import diagnose_failure
    b = bundle or load_bundle()
    did = diagnose_failure(flags)
    entry = next((d for d in _diagnosis_table(b) if d["id"] == did), {"id": did})
    return {"diagnosis": entry, "negative_results": _negative_results(b)}
