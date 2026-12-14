"""Bridge SWM with open robotics resources: instance-level KG template retrieval + GaP SKILL.md export.

    python -m swm.resource_bridge            → docs/ontology/{robot-kg.json, skills/<name>/SKILL.md}
    python -m swm.resource_bridge test-kettle → auto-retrieve template for an unseen kettle scene & query 35B
"""
from __future__ import annotations

import json
import os
from typing import Dict, List, Optional, Sequence, Tuple

from .hier_loop import ENTRY_SKILLS, TRANSLATOR
from .ontology import TEMPLATES

# Instance-level knowledge graph: (subject, relation, object) triples for common household/office items.
KG_TRIPLES: List[Tuple[str, str, str]] = [
    ("blender", "has_part", "lid"), ("blender", "is_a", "kitchen_appliance"),
    ("coffee_machine", "has_part", "tank_cover"), ("coffee_machine", "is_a", "kitchen_appliance"),
    ("microwave", "has_part", "door"), ("microwave", "is_a", "kitchen_appliance"),
    ("airfryer", "has_part", "basket"), ("airfryer", "is_a", "kitchen_appliance"),
    ("kettle", "has_part", "lid"), ("kettle", "is_a", "kitchen_appliance"),
    ("toaster", "has_part", "lever"), ("toaster", "is_a", "kitchen_appliance"),
    ("lid", "is_a", "cover"), ("tank_cover", "is_a", "cover"), ("door", "is_a", "cover"),
    ("basket", "is_a", "drawer"), ("top_drawer", "is_a", "drawer"), ("middle_drawer", "is_a", "drawer"),
    ("bowl", "is_a", "tableware"), ("plate", "is_a", "tableware"), ("cup", "is_a", "tableware"),
    ("book", "is_a", "office_item"), ("laptop", "is_a", "office_item"),
]

SKILL_DESCRIPTIONS = {
    "open": "Open a drawer, lid, or door via wrist alignment and hook pull. Use when a container or appliance part is closed.",
    "close": "Close a drawer, lid, or door by linear push and settling. Use when a part must be shut or latched before starting.",
    "pick_on": "Grasp an item resting on a support surface and lift it clear. Use when the item is top-accessible and uncovered.",
    "pick_in": "Grasp an item inside an open container and lift it out. Use when the container is open and uncapped.",
    "place_in": "Move a held item into an open container, release, and settle. Use when placing contents inside a receptacle.",
    "place_on": "Move a held item onto a support surface, release, and settle. Use when setting an item down on a surface.",
    "press_on": "Press a control button to activate a device. Use when all device safety covers or lids are closed.",
    "press_off": "Press a control button to deactivate a device. Use when stopping an active device.",
}

EXIT_CONDITIONS = {
    "pick_on": ["ok", "not_held", "blocked"],
    "pick_in": ["ok", "not_held", "capped"],
    "place_in": ["ok", "not_placed", "blocked"],
    "place_on": ["ok", "not_placed"],
    "open": ["ok", "entry_adjusted", "blocked"],
    "close": ["ok", "not_closed_strict"],
    "press_on": ["ok", "blocked", "no_effect"],
    "press_off": ["ok", "no_effect"],
}

ROBOATOM_MAPPING = {
    "episode_id": "SWM episode / rollout id",
    "task_id": "PDDL goal signature or natural-language task name",
    "segments": "compiled subtask macro expansion (one segment per action-layer operator)",
    "skill_label": "action-layer operator name (e.g. pick_on, place_in, open, close)",
    "description": "grounded operator call, e.g. 'pick_on(right, bowl, table)'",
    "start_frame / end_frame": "control-step span of the expanded TRANSLATOR atomic sequence",
}


def is_a(entity: str, category: str) -> bool:
    seen = set()
    cur = entity
    while cur not in seen:
        if cur == category:
            return True
        seen.add(cur)
        nxt = [o for s, r, o in KG_TRIPLES if s == cur and r == "is_a"]
        if not nxt:
            return False
        cur = nxt[0]
    return False


def retrieve_template(objects: Dict[str, str], manual: str, evidence: str = "") -> str:
    """Select an ontology template from scene objects + manual text without hardcoding a case id."""
    text = manual + " " + evidence
    if any(k in text for k in ("无任何", "无异常", "可直接", "未叠放")):
        return "T8_no_gap_negative"
    if any(k in text for k in ("只有打开", "才能往", "必要前提")):
        return "T6_open_required_for_access"
    if any(k in text for k in ("叠放", "上方", "移至一旁", "抽取底层")):
        return "T2_support_occlusion"
    covers = {o for o, t in objects.items() if is_a(o, "cover") or is_a(o, "drawer")}
    appliances = {o for o, t in objects.items() if is_a(o, "kitchen_appliance")}
    part_covers = {p for a in appliances for s, r, p in KG_TRIPLES
                   if s == a and r == "has_part" and (is_a(p, "cover") or is_a(p, "drawer"))}
    interlock_hit = ("关闭" in text or "打开" in text) and any(
        k in text for k in ("联锁", "未关闭", "打开状态", "关好", "推入关闭", "无响应", "无效", "无法", "未就绪", "锁定"))
    if (covers or part_covers) and interlock_hit:
        if any(is_a(o, "drawer") for o in covers) and "按钮" not in text:
            return "T3_drawer_sweep_occlusion"
        return "T1_safety_interlock"
    if appliances and "电源" in text:
        return "T5_power_prerequisite"
    return "T8_no_gap_negative"


def skill_bundle(skill: str, steps: Sequence[Tuple[str, dict]]) -> str:
    desc = SKILL_DESCRIPTIONS[skill]
    tools = sorted({name for name, _ in steps})
    lines = [
        "---",
        f"name: {skill}",
        f"description: {json.dumps(desc, ensure_ascii=False)}",
        "kind: skill",
        "gap:",
        f"  allowed_tools: {json.dumps(tools)}",
        f"  exit_conditions: {json.dumps(EXIT_CONDITIONS[skill])}",
        f"  entry_contract: {'required (InEntry)' if skill in ENTRY_SKILLS else 'none'}",
        "---",
        "",
        f"# {skill}",
        "",
        "## SDK atomic sequence (`AtomicSkills(sdk_call)`)",
        "",
    ]
    for i, (tool, kw) in enumerate(steps, 1):
        lines.append(f"{i}. `{tool}({json.dumps(kw, ensure_ascii=False)})`")
    lines += ["", "## Vertical contract", "",
              "- Goal atoms must be confirmed by observation (three-valued contract); U never refutes.",
              "- Effects are checked against the operator's declared `add` literals; side effects route to world-model repair.",
              ""]
    return "\n".join(lines)


def export_all(outdir: str = "docs/ontology") -> dict:
    os.makedirs(outdir, exist_ok=True)
    kg_path = os.path.join(outdir, "robot-kg.json")
    with open(kg_path, "w", encoding="utf-8") as f:
        json.dump({"triples": KG_TRIPLES, "templates": TEMPLATES, "roboatom_mapping": ROBOATOM_MAPPING},
                  f, ensure_ascii=False, indent=1)
    for skill, steps in TRANSLATOR.items():
        d = os.path.join(outdir, "skills", skill)
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "SKILL.md"), "w", encoding="utf-8") as f:
            f.write(skill_bundle(skill, steps))
    return {"kg": kg_path, "skills": len(TRANSLATOR)}


def test_kettle(url: str, key: str, model: str = "qwen4-35b-a3b") -> dict:
    from .ontology_eval import _appliance_case, eval_case, propose
    from .semantic_eval import call_chat, extract_json

    case = _appliance_case("E9_kettle", "kettle", "button_k", "open(kettle) 时按 button_k 无法加热，关闭壶盖后成功。")
    manual = "【电热水壶说明书】烧水前请确认壶盖已关闭。若壶盖处于打开状态，温控联锁会阻止加热，按下开关无效。"
    chosen = retrieve_template(case["objs"], manual, case["trace"])
    # Reuse propose() but with the auto-retrieved template injected into the case
    case["template"] = chosen
    prop, meta = propose(url, key, model, case, manual=manual)
    res = eval_case(case, prop)
    return {"auto_template": chosen, "pass": res["pass"], "gate": res["gate"], "proposal": prop}


def repair_with_feedback(url: str, key: str, model: str, case: dict, bad_prop: dict, gate_msg: str) -> dict:
    from .ontology_eval import eval_case
    from .semantic_eval import call_chat, extract_json

    act = case["dom"].action(bad_prop.get("add_pre_to", "press_on"))
    non_hand = [(p, t) for p, t in act.params if t != "hand"]
    prompt = (
        "你之前的符号规则提议未通过类型门控，请只修正错误字段，其余语义保持不变。\n"
        f"被门控拒绝的原因：{gate_msg}\n"
        f"目标动作 {act.name} 的非 hand 参数共 {len(non_hand)} 个：{json.dumps(non_hand, ensure_ascii=False)}，"
        f"因此 var_types 必须严格等于 {json.dumps([t for _, t in non_hand])}。\n"
        f"原提议：{json.dumps(bad_prop, ensure_ascii=False)}\n"
        "只输出修正后的完整 JSON。"
    )
    txt, dt, err = call_chat(url, key, model, prompt, max_tokens=700)
    fixed = extract_json(txt) if not err else None
    res = eval_case(case, fixed) if fixed else {"pass": False, "gate": "parse_error"}
    return {"first_gate": gate_msg, "repaired_gate": res["gate"], "pass": res["pass"],
            "repaired_proposal": fixed, "seconds": dt}


def main() -> int:
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "test-kettle":
        from .ontology_eval import _appliance_case, eval_case, propose
        from .semantic_eval import DEFAULT_URL
        key = os.environ.get("SWM_LLM_API_KEY")
        if not key:
            print("ERROR: SWM_LLM_API_KEY not set")
            return 2
        url = os.environ.get("SWM_LLM_URL", DEFAULT_URL)
        res = test_kettle(url, key)
        if not res["pass"] and res.get("proposal"):
            case = _appliance_case("E9_kettle", "kettle", "button_k", "")
            case["template"] = res["auto_template"]
            res["gate_feedback_repair"] = repair_with_feedback(url, key, "qwen4-35b-a3b", case,
                                                               res["proposal"], res["gate"])
        out = "outputs/experiments/semantic-eval/kettle-auto-kg.json"
        with open(out, "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=1)
        rep = res.get("gate_feedback_repair", {})
        print("KETTLE_AUTO_KG " + json.dumps({"auto_template": res["auto_template"], "first_gate": res["gate"],
                                              "repaired_gate": rep.get("repaired_gate"),
                                              "pass": rep.get("pass", res["pass"])}, ensure_ascii=False))
        return 0
    info = export_all()
    print("RESOURCE_BRIDGE_OK " + json.dumps(info, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
