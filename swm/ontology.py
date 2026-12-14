"""Human-curated manipulation ontology for knowledge-grounded semantic proposal (DESIGN §18.20).

Each template fixes predicate signatures, slot types, and naming rules so an LLM only instantiates
concrete scene objects instead of inventing free-form rule structures. Blocking templates compile via
swm.semantic_eval.compile_invention into swm.prior_domain.Invented axioms.
"""
from __future__ import annotations

from typing import Dict

from .prior_domain import PRED_TYPES, SM_PRED_TYPES

REGISTRY_TYPES = ["thing", "item", "fixture", "hand"]
RESERVED_PREDICATES = sorted({**PRED_TYPES, **SM_PRED_TYPES})

TEMPLATES: Dict[str, dict] = {
    "T1_safety_interlock": {
        "kind": "blocking",
        "description": "设备可动部件（盖/门/仓）未关闭时，禁止通过按钮启动该设备",
        "pred": "open", "when_true": True, "ctx_types": ["thing"],
        "block_action": "press_on", "var_types": ["thing", "thing"],
        "derived_rule": "起新名 blocked_if_open_<设备名>；rel 用 open_blocks_<设备名>；禁止复用保留谓词",
        "fact_pattern": ["open_blocks_<设备名>", "<部件对象>", "<按钮对象>", "<设备对象>"],
        "applies_when": "手册明确说明部件打开时启动无效/被联锁禁止",
        "do_not_apply_when": "手册要求先打开部件才能取放物品（此时 open 是前提而非阻挡）",
    },
    "T2_support_occlusion": {
        "kind": "blocking",
        "description": "底层物品上放置有其他物品时，禁止直接抓取底层物品",
        "pred": "on", "when_true": True, "ctx_types": ["item", "thing"],
        "block_action": "pick_on", "var_types": ["item", "thing"],
        "derived_rule": "起新名 blocked_by_item_on_<底层物>；rel 用 on_blocks_pick；禁止复用保留谓词",
        "fact_pattern": ["on_blocks_pick", "<上方物品>", "<底层物品>", "<底层物品>", "<支撑面>"],
        "fact_note": "on 两个参数(上方物品, 底层物品) + pick_on 两个非hand参数(底层物品, 支撑面)，共5项",
        "applies_when": "手册或现场证据表明叠放导致无法直接抓取底层物",
        "do_not_apply_when": "仅需把物品放入容器（不涉及叠放抓取）",
    },
    "T3_drawer_sweep_occlusion": {
        "kind": "blocking",
        "description": "抽屉/柜门打开时，仅当物品位于手掌碰撞区(in_sweep)内才阻挡抓取",
        "pred": "open", "when_true": True, "ctx_types": ["thing"],
        "block_action": "pick_on", "var_types": ["item", "thing"], "guard": "in_sweep",
        "derived_rule": "起新名 blocked_if_open_<抽屉名>；rel 用 open_blocks；guard 必须填 in_sweep",
        "fact_pattern": ["open_blocks", "<抽屉名>", "<物品名>", "<支撑面>"],
        "applies_when": "阻挡来自抽屉/柜门开启后的几何干涉，且需区分遮挡区内外的物品",
        "do_not_apply_when": "电器按钮联锁（用 T1，不需要 in_sweep）",
    },
    "T4_sealed_container_block": {
        "kind": "blocking",
        "description": "容器被瓶盖/塞子拧紧或插入(screwed/inserted → capped)时，阻挡从容器取物",
        "pred": "open", "when_true": False, "ctx_types": ["thing"],
        "block_action": "pick_in", "var_types": ["item", "thing"],
        "derived_rule": "起新名 blocked_unless_open_<容器名>；rel 用 closed_blocks_pick_in",
        "fact_pattern": ["closed_blocks_pick_in", "<容器名>", "<物品名>", "<容器名>"],
        "applies_when": "容器需要开盖后才能取用内部物品，且先验 accessible 未覆盖该取物动作",
        "do_not_apply_when": "place_in 已由 accessible_for 自动要求 open，不要再加重复阻挡",
    },
    "T5_power_prerequisite": {
        "kind": "blocking",
        "description": "主设备未通电(device_on=False)时，禁止按下功能键/执行加热",
        "pred": "device_on", "when_true": False, "ctx_types": ["thing"],
        "block_action": "press_on", "var_types": ["thing", "thing"],
        "derived_rule": "起新名 blocked_unless_power_<设备名>；rel 用 power_needed_by_<设备名>",
        "fact_pattern": ["power_needed_by_<设备名>", "<主设备>", "<功能键>", "<设备>"],
        "applies_when": "手册说明需先开主电源，才能启动加热/搅拌等功能",
        "do_not_apply_when": "主电源键本身就是 press_on 的目标（避免自锁死循环）",
    },
    "T6_open_required_for_access": {
        "kind": "enabler_not_blocker",
        "description": "打开容器/抽屉是取放物品的必要前提(enabler)，不是阻挡条件",
        "guidance": "若手册仅说明「先打开再取放」，不要提议 open_blocks；先验 accessible/accessible_for 已处理",
    },
    "T7_support_surface_for_placement": {
        "kind": "enabler_not_blocker",
        "description": "放置目标需要有承载面/可容纳属性(can_place/surface/containable)",
        "guidance": "缺少静态可供性属于场景建模问题，不应发明第三方阻挡谓词",
    },
    "T8_no_gap_negative": {
        "kind": "negative_control",
        "description": "现场执行无失败、手册无额外联锁约束时，不发明任何阻挡规则",
        "guidance": "输出 {\"no_block\": true}",
    },
}


def ontology_context(template_name: str) -> dict:
    return {
        "registry_types": REGISTRY_TYPES,
        "reserved_predicates": RESERVED_PREDICATES,
        "selected_template": {template_name: TEMPLATES[template_name]},
    }
