"""Offline knowledge graph for LIBERO-goal and LIBERO-Pro (DESIGN §18.23).

Covers object taxonomy + SAM3 prompts, fixture part hierarchy, predicate-to-sensor grounding contracts,
LIBERO-specific causal/geometric rules, and goal-atom coverage of all 10 LIBERO-goal tasks.

    python -m swm.libero_kg   → docs/ontology/libero-kg.json
"""
from __future__ import annotations

import json
import os
from typing import Dict, List

from .kg_schema import SCHEMA_VERSION, validate_bundle
from .libero_pro import NAME, SM_PREDS
from .libero_scene import CANON, SM_OBJECTS, statics
from .prior_domain import PRED_TYPES, SM_PRED_TYPES
from .resource_bridge import KG_TRIPLES, retrieve_template

LIBERO_CLASSES: Dict[str, dict] = {
    "right": {"is_a": ["hand", "robot_effector"], "sam3_prompt": None, "sim_names": ["robot0_gripper"],
              "grounding": "proprioception (eef pose + gripper aperture)"},
    "bowl": {"is_a": ["open_container", "tableware"], "sam3_prompt": "black bowl", "sim_names": ["akita_black_bowl_1", "bigger_akita_black_bowl_1"]},
    "plate": {"is_a": ["tableware", "flat_support"], "sam3_prompt": "white plate", "sim_names": ["plate_1"],
              "affordance_note": "flat plate is not top-graspable in strict prior; push instead of pick"},
    "cheese": {"is_a": ["food_package", "graspable_item"], "sam3_prompt": "cream cheese box", "sim_names": ["cream_cheese_1"]},
    "wine": {"is_a": ["bottle", "graspable_item"], "sam3_prompt": "wine bottle", "sim_names": ["wine_bottle_1", "white_bottle_1"]},
    "table": {"is_a": ["work_surface"], "sam3_prompt": "wooden table", "sim_names": ["main_table"]},
    "top_drawer": {"is_a": ["drawer", "receptacle"], "sam3_prompt": "top drawer", "sim_names": ["wooden_cabinet_1_top_region"]},
    "middle_drawer": {"is_a": ["drawer", "receptacle"], "sam3_prompt": "middle drawer", "sim_names": ["wooden_cabinet_1_middle_region"]},
    "bottom_drawer": {"is_a": ["drawer", "receptacle"], "sam3_prompt": "bottom drawer", "sim_names": ["wooden_cabinet_1_bottom_region"]},
    "cabinet_top": {"is_a": ["work_surface"], "sam3_prompt": "top of cabinet", "sim_names": ["wooden_cabinet_1_top_side"]},
    "stove": {"is_a": ["kitchen_appliance", "support_surface"], "sam3_prompt": "stove cooktop", "sim_names": ["flat_stove_1", "flat_stove_1_cook_region"]},
    "knob": {"is_a": ["control_knob"], "sam3_prompt": "stove knob", "sim_names": ["flat_stove_1_knob"]},
    "rack": {"is_a": ["storage_rack", "support_surface"], "sam3_prompt": "wine rack", "sim_names": ["wine_rack_1_top_region"]},
    "stove_front": {"is_a": ["named_region"], "region_of": "table", "sam3_prompt": "table area in front of stove",
                    "sim_names": ["main_table_stove_front_region"]},
    "stove_cook": {"is_a": ["named_region"], "region_of": "stove", "sam3_prompt": "stove burner center",
                   "sim_names": ["flat_stove_1_cook_region"]},
    "cabinet_top_side": {"is_a": ["named_region"], "region_of": "cabinet_top", "sam3_prompt": "cabinet top surface",
                         "sim_names": ["wooden_cabinet_1_top_side"]},
    "rack_region": {"is_a": ["named_region"], "region_of": "rack", "sam3_prompt": "wine rack slot",
                    "sim_names": ["wine_rack_1_top_region"]},
}

STRUCTURAL_TRIPLES = KG_TRIPLES + [
    ("wooden_cabinet_1", "has_part", "top_drawer"), ("wooden_cabinet_1", "has_part", "middle_drawer"),
    ("wooden_cabinet_1", "has_part", "bottom_drawer"), ("wooden_cabinet_1", "has_part", "cabinet_top"),
    ("flat_stove_1", "has_part", "knob"), ("flat_stove_1", "has_part", "stove_cook"),
    ("wine_rack_1", "has_part", "rack_region"), ("bowl", "can_contain", "cheese"),
]

PREDICATE_GROUNDING: Dict[str, dict] = {
    "in_hand": {"signature": ["hand", "item"], "channel": "proprioception+pointcloud",
                "rule": "gripper aperture < item width + wrist mask overlap", "exit": "not_held"},
    "on": {"signature": ["item", "thing"], "channel": "pointcloud_geometry",
           "rule": "item bottom z within contact band of support top plane and xy inside support OBB", "exit": "not_placed"},
    "in": {"signature": ["item", "thing"], "channel": "pointcloud_geometry",
           "rule": "item centre inside container inner cavity bounds below rim", "exit": "not_placed"},
    "at": {"signature": ["item", "thing"], "channel": "pointcloud_geometry",
           "rule": "item xy centre inside named 2D region polygon (LIBERO region goal)", "exit": "off_region"},
    "open": {"signature": ["thing"], "channel": "proprioception_qpos",
             "rule": "drawer slide joint q < -0.03 m (open enough for access)", "exit": "blocked"},
    "closed": {"signature": ["thing"], "channel": "proprioception_qpos",
               "rule": "drawer slide joint q > -0.005 m", "exit": "not_closed"},
    "closed_strict": {"signature": ["thing"], "channel": "proprioception_qpos",
                      "rule": "drawer slide joint q > 0.0015 m (strict LIBERO Close checker)", "exit": "not_closed_strict"},
    "device_on": {"signature": ["thing"], "channel": "proprioception_knob",
                  "rule": "stove knob rotation angle past ignition threshold", "exit": "no_effect"},
    "device_off": {"signature": ["thing"], "channel": "proprioception_knob",
                   "rule": "stove knob at rest angle", "exit": "no_effect"},
    "device_off_strict": {"signature": ["thing"], "channel": "proprioception_knob",
                          "rule": "knob within strict off deadband", "exit": "no_effect"},
    "centered": {"signature": ["item", "thing"], "channel": "pointcloud_geometry",
                 "rule": "xy distance between item centre and target centre < 0.03 m", "exit": "off_center"},
    "in_sweep": {"signature": ["item", "thing"], "channel": "pointcloud_geometry",
                 "rule": "item centre along pull axis -0.04..0.28 m from shut drawer front, lateral <= 0.16 m (margin 0.015 m)",
                 "exit": "blocked"},
    "hand_free": {"signature": ["hand"], "channel": "derived", "rule": "not exists x: in_hand(h, x)"},
    "graspable": {"signature": ["item"], "channel": "static_affordance", "rule": "item has non-flat graspable geometry"},
    "openable": {"signature": ["thing"], "channel": "static_affordance", "rule": "fixture has prismatic/hinge joint"},
    "containable": {"signature": ["thing"], "channel": "static_affordance", "rule": "fixture/item has inner cavity"},
    "fits_open": {"signature": ["item", "thing"], "channel": "static_geometry+margin",
                  "rule": "1x bowl fits top_drawer 9/9; PRO 1.5x bowl fits 7/9 (tilt ~20 deg at q=-0.142 -> check anomaly)"},
}

LIBERO_RULES = [
    {"id": "L1_drawer_sweep_block", "template": "T3_drawer_sweep_occlusion",
     "description": "top_drawer 打开且碗/奶酪位于 in_sweep 内时，pick_on 被手掌碰撞阻挡；先关抽屉或先移走物品",
     "verified_by": "runs-v2.jsonl / transfer-g1-guard.json / runs-g2-final-k1.jsonl"},
    {"id": "L2_support_stack_block", "template": "T2_support_occlusion",
     "description": "奶酪卡在碗里时直接抓碗失败且无法简单移开（场景 C）；gated/gated_fi 在此应保持 0 补丁",
     "verified_by": "runs-v2.jsonl (场景 C 0 错误补丁)"},
    {"id": "L3_flat_plate_push", "template": "T7_support_surface_for_placement",
     "description": "扁平盘子不可顶部抓取，推盘子到灶前(stove_front)应使用 push/move 原语而非 pick_on",
     "verified_by": "libero-goal-vlm-orig-30.json"},
    {"id": "L4_big_bowl_fit_margin", "template": "T4_sealed_container_block",
     "description": "LIBERO-Pro 1.5x 大碗放入顶层抽屉存在倾斜卡滞风险(fits_open 7/9)，需检查放置异常 anomaly 而非盲目重试",
     "verified_by": "libero_scene.FITS_OPEN 物理测量记录"},
    {"id": "L5_strict_closure_goal", "template": "T6_open_required_for_access",
     "description": "LIBERO BDDL 的 Close 目标编译为 closed_strict(q>0)，半开状态不算完成",
     "verified_by": "state_model.closed_strict"},
    {"id": "L6_region_vs_support", "template": "T7_support_surface_for_placement",
     "description": "灶台/柜顶/酒架目标同时含 at(x, region) 与 on(x, support)，区域不是独立支撑面",
     "verified_by": "libero-goal-vlm-orig-30.json 10/10 目标编译"},
    {"id": "L7_knob_stove_control", "template": "T5_power_prerequisite",
     "description": "controls(knob, stove)，转动旋钮开启灶台(device_on)",
     "verified_by": "libero-goal-vlm-orig-30.json turn_on_the_stove 3/3"},
    {"id": "L8_unseen_part_grounding", "template": "T8_no_gap_negative",
     "description": "当手册/规则提到物体表中没有的部件（如 tank_cover、drawer_handle）时，触发 SAM3 segment_text 补建实例并挂接 has_part",
     "verified_by": "ontology-eval.json E2_coffee fact_type_mismatch 诊断"},
    {"id": "L9_thin_site_under_semantics", "template": "T7_support_surface_for_placement",
     "description": "薄平面区域（stove_cook / stove_front / cabinet_top_side，size_z≈2 mm）的点云 at(x, region) 必须用 _under() "
                    "（site 局部系 size_z-0.005 < dz < size_z+0.10），禁止用带上表面天花板的 _in_box()，否则已放正物体会被误判为 F/U 反复重放",
     "verified_by": "DESIGN §18.36–18.37 / A12 / libero-leaderboard-v6 (300 步内 53.6%→71.1%)"},
    {"id": "L10_strict_turnoff_contact_sweep", "template": "T5_power_prerequisite",
     "description": "接触-only（ASSIST=0）严格关灶台（q<-0.002，机械限位 -0.005 rad）：单次 -1.2 rad 大角度逆转压过限位，"
                    "松爪后保持扭转斜向外撤 [0.04,0,0.08]；在限位保持并竖直抬手会把带棱旋钮蹭回正值",
     "verified_by": "SWM_LIBERO_KNOB_OFF_SWEEP=1.2；v4/v5/v6 task/object/lan 关灶台 60/60（约 179 步）"},
    {"id": "L11_place_cache_invalidation", "template": "T7_support_surface_for_placement",
     "description": "place() 过程中机械臂悬停遮挡碗/盘时缓存的 _mem_items 是陈旧位姿；抬手脱离后必须清除该物品记忆位姿与点云缓存，"
                    "否则观测器沿用放置前/空中位置导致误判重放",
     "verified_by": "efficiency-dev/task (50/50 clean_seg, 0 步数触顶)"},
    {"id": "L12_macro_resource_precondition", "template": "T8_no_gap_negative",
     "description": "STRIPS 组合宏时必须保留资源前件 hand_free（pick_on 会置 in_hand 使 hand_free 变假）；固定宏无法表达依赖中间状态的碰撞前提"
                    "（如 open 产生 in_sweep），动态遮挡场景必须回退到状态感知的原语规划",
     "verified_by": "runs-macro-phy.json / A11（修复前 0/15；修复后 orig 1/5 vs 原语 5/5）"},
    {"id": "L13_turnon_vs_turnoff_asymmetry", "template": "T5_power_prerequisite",
     "description": "LIBERO-Pro 中 task 套件的 turn_on_the_stove.bddl 实际目标是 Turnoff（q<0），swap 套件才是 Turnon（q>=0.5）；"
                    "接触摩擦对两个方向不对称，开灶台需单独防打滑处理",
     "verified_by": "v5/v6 逐任务审计（task 20/20 vs swap 11/50）"},
    {"id": "L14_dynamic_item_vocabulary", "template": "T8_no_gap_negative",
     "description": "非 Goal 套件（如 Spatial）缺少 cheese/wine 且含同名双实例（bowl_1/bowl_2）；物品词表、clear_z、free_spot、Scene.root "
                    "必须按 BDDL 实际物体过滤，双碗由 SAM3 连通域拆分 + 符号空间指代消解确定目标",
     "verified_by": "swm/spatial_ground.py / tests/test_spatial_ground.py / libero-spatial-dev"},
]

OFFICIAL_GOAL_50INIT = {
    "open_the_middle_drawer_of_the_cabinet": {"task": 50, "swap": 48, "object": 50, "lan": 50},
    "open_the_top_drawer_and_put_the_bowl_inside": {"task": 34, "swap": 40, "object": 29, "lan": 46},
    "push_the_plate_to_the_front_of_the_stove": {"task": 50, "swap": 29, "object": 37, "lan": 38},
    "put_the_bowl_on_the_plate": {"task": 50, "swap": 50, "object": 50, "lan": 50},
    "put_the_bowl_on_the_stove": {"task": 50, "swap": 49, "object": 50, "lan": 50},
    "put_the_bowl_on_top_of_the_cabinet": {"task": 50, "swap": 50, "object": 50, "lan": 50},
    "put_the_cream_cheese_in_the_bowl": {"task": 50, "swap": 15, "object": 49, "lan": 49},
    "put_the_wine_bottle_on_the_rack": {"task": 0, "swap": 15, "object": 8, "lan": 4},
    "put_the_wine_bottle_on_top_of_the_cabinet": {"task": 49, "swap": 50, "object": 49, "lan": 49},
    "turn_on_the_stove": {"task": 50, "swap": 24, "object": 49, "lan": 49},
}

TASK_DISTILLED_NOTES = {
    "put_the_wine_bottle_on_the_rack": "Obj/Lan 几何零回退 50/50 但成功仅 8/50、4/50（Task 0/50）：竖直插槽倾倒，斜搁板应躺放卡下沿挡边（见 D12）",
    "put_the_cream_cheese_in_the_bowl": "Task/Obj/Lan 49–50/50，但 Swap 仅 15/50：位置交换后碗沿空间关系变化叠加奶酪打滑，反复重试触顶",
    "turn_on_the_stove": "Task 50/50 满分（严格关灶台接触扭转有效）；Swap 24/50：开方向摩擦滞后/打滑，需腕部近看握把并过转复查",
    "push_the_plate_to_the_front_of_the_stove": "Task 50/50；Swap 29/50：位置交换后推盘路径与阻挡关系变化导致步数触顶",
    "open_the_top_drawer_and_put_the_bowl_inside": "四轴 29–46/50：开抽屉+抓碗+入屉长链路步数开销大，需斜向搬运与入口契约提效",
}

GOAL_TASKS_10 = {
    "open_the_middle_drawer_of_the_cabinet": [("open", "middle_drawer")],
    "push_the_plate_to_the_front_of_the_stove": [("at", "plate", "stove_front")],
    "open_the_top_drawer_and_put_the_bowl_inside": [("in", "bowl", "top_drawer")],
    "put_the_bowl_on_the_plate": [("on", "bowl", "plate"), ("centered", "bowl", "plate")],
    "put_the_bowl_on_the_stove": [("at", "bowl", "stove_cook"), ("on", "bowl", "stove")],
    "put_the_bowl_on_top_of_the_cabinet": [("at", "bowl", "cabinet_top_side"), ("on", "bowl", "cabinet_top")],
    "turn_on_the_stove": [("device_on", "stove")],
    "put_the_cream_cheese_in_the_bowl": [("in", "cheese", "bowl"), ("centered", "cheese", "bowl")],
    "put_the_wine_bottle_on_the_rack": [("at", "wine", "rack_region"), ("on", "wine", "rack")],
    "put_the_wine_bottle_on_top_of_the_cabinet": [("at", "wine", "cabinet_top_side"), ("on", "wine", "cabinet_top")],
}


FAILURE_DIAGNOSIS = [
    {"id": "D1_perception_unsure", "category": "perception_noise",
     "symptom": "VLM 或 SAM3 对关键原子输出 unsure / 掩码遮挡",
     "discriminating_observation": "atom in state.unknown (三值 U)",
     "diagnosis": "感知噪声：U 不反驳，禁止用预测填补目标原子",
     "action": "safe_probe / 换腕部视角重观测，不触发世界模型修复",
     "anti_pattern": "把 U 当 False 去删前提或发明谓词"},
    {"id": "D2_mask_boundary_drift", "category": "perception_noise",
     "symptom": "SAM3 柜体掩码略宽或边缘抖动导致 in_sweep 在边界跳变",
     "discriminating_observation": "item 距遮挡区边界 < 1.5 cm 余量带",
     "diagnosis": "感知噪声：边界带内判 U 或保守绕行，但需记录掩码偏差",
     "action": "应用 in_sweep 1.5 cm 余量带；若绕行仍成功则不修改知识库",
     "anti_pattern": "因一次边界误判删除 open_blocks 或放宽几何阈值"},
    {"id": "D3_grasp_slip", "category": "contact_noise",
     "symptom": "夹爪已闭合但 in_hand=False，物体仍可抓",
     "discriminating_observation": "同状态曾有成功记录，且连续失败次数 < noise_streak (m_fail)",
     "diagnosis": "接触噪声：抓取打滑/微小位姿偏差",
     "action": "原地重试至 noise_streak 上限；达到上限报 unexplained 停机",
     "anti_pattern": "同状态无限原地重试，或把偶发打滑学成新阻挡谓词"},
    {"id": "D4_incomplete_closure", "category": "contact_noise",
     "symptom": "抽屉看似关闭(closed=True)但 closed_strict=False",
     "discriminating_observation": "slide joint -0.005 < q <= 0.0015 m",
     "diagnosis": "接触/精度噪声：推入行程或稳定时间不足",
     "action": "增加 push 行程并 settle 后复检 closed_strict",
     "anti_pattern": "放宽 LIBERO 严格关闭目标或误删 close 前提"},
    {"id": "D5_entry_pose_offset", "category": "entry",
     "symptom": "技能执行无效果且手腕不在入口契约区",
     "discriminating_observation": "InEntry.eval(skill, dp, R) == F",
     "diagnosis": "入口位姿偏差，非世界模型缺口",
     "action": "执行 go_entry 调整手腕位姿后重试一次",
     "anti_pattern": "跳过契约检查直接归因于物理定律缺失"},
    {"id": "D6_contact_jam_or_oversize", "category": "scope",
     "symptom": "1.5x 大碗入屉倾斜卡滞(q=-0.142)或尺寸超出手爪",
     "discriminating_observation": "anomaly(item)=True 或 fits_open 边界样本",
     "diagnosis": "执行器/几何能力边界(SCOPE)",
     "action": "切换执行器(规则 ↔ π0.5)或调整放置姿态",
     "anti_pattern": "盲目重复相同轨迹或发明与位置无关的全局谓词"},
    {"id": "D7_persistent_model_gap", "category": "world_gap",
     "symptom": "入口正常、排除打滑与卡滞后失败仍稳定复现",
     "discriminating_observation": "InEntry=U/T, noise_streak 耗尽, 无 anomaly",
     "diagnosis": "世界模型知识缺口(WORLD)",
     "action": "交 repair.Agent 做干预实验，经 rm_confirm=2 跨回合确认后写入图谱",
     "anti_pattern": "单回合未确认即修改先验前提"},
    {"id": "D8_stale_occluded_item_pose", "category": "perception_noise",
     "symptom": "物体已放置，但观测位置仍停留在放置前/空中（z 明显高于支撑面）",
     "discriminating_observation": "place() 刚结束时 item 的 remembered/in-hand z 未更新，清空 _mem_items 后点云位置正确",
     "diagnosis": "机械臂悬停遮挡导致的陈旧记忆位姿，而非放置失败",
     "action": "place() 抬手后清除 _mem_items[item] 与 _pc_cache 再复检",
     "anti_pattern": "在未清缓存的情况下反复重放或修改世界模型"},
    {"id": "D9_thin_site_ceiling_misjudge", "category": "perception_noise",
     "symptom": "on(x, support)=T 且区域 XY 边距为正，但 at(x, region)=F/U 且 z_margin<0",
     "discriminating_observation": "site size_z 仅数毫米，p_z 比 site 上表面高 1–2 cm",
     "diagnosis": "误把薄支撑面的上表面当作高度上限（_in_box 语义错误）",
     "action": "改用 SM._under() 判定区域高度（上表面起向上 10 cm 内均有效）",
     "anti_pattern": "为通过错误高度检查而反复下压或放宽物理阈值"},
    {"id": "D10_duplicate_or_small_prompt_miss", "category": "perception_noise",
     "symptom": "同类双实例只分割出一个，或小物体（cookie_box / ramekin）被误分为 cheese 或漏检",
     "discriminating_observation": "geom_fallbacks 出现 item:bowl_2 / item:cookies / item:ramekin，且参照物缺失导致空间指代失败",
     "diagnosis": "SAM3 纯文本 top-1 分配与提示词覆盖不足",
     "action": "连通域拆分同类多实例；调试集标定提示词，必要时用 Grounding DINO 出框提示 SAM3",
     "anti_pattern": "在参照物回退真值的情况下跑留出集评测"},
    {"id": "D11_sam3_server_thread_exhaustion", "category": "infra",
     "symptom": "长时运行后吞吐骤降，worker SIGUSR1 栈停在 sam3_server.py poll，个别 sock 探活超时",
     "discriminating_observation": "SAM3 服务线程数从 99 膨胀至 250–420+；重启后探活恢复 <1s",
     "diagnosis": "基础设施：SAM3 服务未限制 PyTorch/OpenMP 线程导致上下文切换抖动与连接积压",
     "action": "sam3_hf_server 显式 torch.set_num_threads(1) + SIGUSR1 栈巡检 + 滚动重启 systemd 服务",
     "anti_pattern": "盲目增加 worker 并发或把服务排队误判为策略/世界模型退化"},
    {"id": "D12_clean_geometry_contact_placement_gap", "category": "contact_noise",
     "symptom": "SAM3 点云几何零回退（clean_seg 50/50），但放置反复倾倒或 Swap 后步数耗尽",
     "discriminating_observation": "geom_fallbacks 为空且 clean_seg=True，但 place 后目标谓词持续为 F/U；官方 2,000 回合中酒瓶上酒架 Obj/Lan 合规 50/50 而成功仅 8/50、4/50；Swap 触顶 228 次（占全部触顶 47%）",
     "diagnosis": "瓶颈在原子技能的接触放置方式与物理结构不匹配（酒架为斜搁板需躺放卡挡边而非竖直插槽），或 Swap 后目标空间关系变化引发重试风暴，而非感知或规划缺口",
     "action": "停止盲目符号重搜索；切换放置模式（斜搁板躺放 / 防倾覆捏取），或按三层架构将精细接触路由给底层 VLA；Swap 旋钮采用腕部近看 + 1.3 rad 过转复查",
     "anti_pattern": "在几何观测完全可靠时仍反复重放同一竖直插入轨迹，或把接触失败误判为感知/世界模型缺口"},
]


def diagnose_failure(flags: dict) -> str:
    """Ordered symbolic triage: perception U -> contact/entry/scope -> world-model repair."""
    if flags.get("clean_geometry_contact_fail"):
        return "D12_clean_geometry_contact_placement_gap"
    if flags.get("sam3_stall"):
        return "D11_sam3_server_thread_exhaustion"
    if flags.get("thin_site_ceiling"):
        return "D9_thin_site_ceiling_misjudge"
    if flags.get("stale_pose"):
        return "D8_stale_occluded_item_pose"
    if flags.get("prompt_miss"):
        return "D10_duplicate_or_small_prompt_miss"
    if flags.get("unsure") or flags.get("boundary_drift"):
        return "D2_mask_boundary_drift" if flags.get("boundary_drift") else "D1_perception_unsure"
    if flags.get("entry_violated"):
        return "D5_entry_pose_offset"
    if flags.get("half_closed"):
        return "D4_incomplete_closure"
    if flags.get("slip") and flags.get("prior_success") and flags.get("fails", 0) < flags.get("noise_streak", 4):
        return "D3_grasp_slip"
    if flags.get("anomaly") or flags.get("oversize"):
        return "D6_contact_jam_or_oversize"
    return "D7_persistent_model_gap"


SKILL_RECIPES = {
    "SWM_LIBERO_SKILLS": {"value": "fast", "attr": "PROFILE", "type": "str", "channel": "embodied_distilled",
                          "scope": "all_skills", "evidence": "v3–v6 统一配置"},
    "SWM_LIBERO_MARGIN": {"value": "1", "attr": "MARGIN", "type": "int", "channel": "embodied_distilled",
                          "scope": "close_drawer/turn_knob", "evidence": "关抽屉推至 +0.0017 抵框、关旋钮压过 -0.005 限位"},
    "SWM_LIBERO_KNOB_SEAT": {"value": "1", "attr": "KNOB_SEAT", "type": "int", "channel": "embodied_distilled",
                             "scope": "turn_knob(off)", "evidence": "静摩擦座位预紧 + 两段关旋钮"},
    "SWM_LIBERO_KNOB_OFF_SWEEP": {"value": "1.2", "attr": "KNOB_OFF_SWEEP", "type": "float", "channel": "embodied_distilled",
                                  "scope": "turn_knob(off, ASSIST=0)",
                                  "evidence": "task/object/lan 严格关灶台 60/60（约 179 步，此前 507 步假完成）"},
    "SWM_LIBERO_GRASP": {"value": "1", "attr": "GRASP", "type": "int", "channel": "embodied_distilled",
                         "scope": "pick", "evidence": "按碰撞几何定抓取点 + 障碍上方倾斜避让"},
    "SWM_LIBERO_CLEAR": {"value": "1", "attr": "CLEAR", "type": "int", "channel": "embodied_distilled",
                         "scope": "pick/place", "evidence": "从遮挡物下方滑出后再抬升，保持夹持姿态搬运"},
    "SWM_LIBERO_PLACE_LOW": {"value": "1", "attr": "PLACE_LOW", "type": "int", "channel": "embodied_distilled",
                             "scope": "place(wine/cheese/bowl)",
                             "evidence": "task 奶酪放碗由开发集 60% 提升至 100%（20/20）"},
}


NEGATIVE_RESULTS = [
    {"id": "NR1_online_llm_microop_repair", "channel": "embodied_distilled", "verdict": "shelved_default_off",
     "evidence": "v2 400 回合：35B 白名单微操作修复仅 1/74 成功，每次增加 1–2 分钟延迟",
     "lesson": "接触硬约束（窄槽倾倒、遮挡）应改底层技能或离线知识，而非在线 LLM 微操作修补"},
    {"id": "NR2_fixed_macro_dynamic_occlusion", "channel": "embodied_distilled", "verdict": "keep_primitives_fallback",
     "evidence": "runs-macro-phy.json：4 步宏在 task/swap 10/10，但在抽屉开挡碗的 orig 仅 1/5（原语规划 15/15）",
     "lesson": "宏只用于静态结构稳定的子任务，且必须保留原语回退与逐步契约校验"},
    {"id": "NR3_wallclock_timeout_under_contention", "channel": "embodied_distilled", "verdict": "use_step_budget_plus_watchdog",
     "evidence": "同种子 init 30–49：240s 墙钟超时降至 138/400（34.5%），1500 控制步预算恢复 303/400（75.8%）",
     "lesson": "共享 GPU 并发时墙钟会误杀慢速成功回合；防卡死用控制步预算 + SIGUSR1 看门狗"},
    {"id": "NR4_vram_oversubscription", "channel": "embodied_distilled", "verdict": "cap_3_sam3_12_14_workers",
     "evidence": "5×SAM3 + 12 worker 顶满 48 GB 触发 EGL/cuDNN 崩溃；3×SAM3 + 12–14 worker（约 38 GB）稳定",
     "lesson": "4090 48G 甜点位为 3 个 SAM3 实例 + 12–14 worker"},
]


def _k9d_recipe(description: str, scope: list, evidence: list) -> dict:
    return {
        "description": description,
        "channel": "manual_prior",
        "verification_status": "draft",
        "scope": scope,
        "evidence_refs": ["official-goal-2000 D12 audit", *evidence],
        "active_by_default": False,
    }


K9D_CANDIDATE_RECIPES = {
    "recipe:wine_rack_tilted_lay": _k9d_recipe(
        "斜搁板酒架放置：RANSAC 拟合 15°–55° 倾斜搁板并提取下沿挡边 edge 与上坡向量 u；从下坡侧水平抓瓶颈，"
        "抓起后转腕放躺，瓶底对准 edge + 0.045*u + (rb+0.003)*n + e_off*e，而非竖直插入窄槽",
        ["sim:libero-pro/goal_task", "sim:libero-pro/goal_object", "sim:libero-pro/goal_lan"],
        ["arXiv:2612.08663v1", "external_code_audit:K9D-v2 vrack.py"],
    ),
    "recipe:knob_wrist_close_look_verify": _k9d_recipe(
        "灶台旋钮：腕部相机近看完整握把（固定相机只见尖端），捏紧后旋转 1.3 rad 压过接触滞后，松手复查握把转角 >0.55 rad，"
        "不足则加深 4 mm 重捏；距底座 <0.32 m 时手腕倾斜 35° 防肘部卡死",
        ["sim:libero-pro/goal_swap"],
        ["arXiv:2612.08663v1", "external_code_audit:K9D-v2 vfixtures.py"],
    ),
    "recipe:box_face_aligned_pinch": _k9d_recipe(
        "方盒沿面捏取：对轮廓填充率 ≥70% 的盒状物体（牛奶盒、奶酪盒），捏取偏航限制在两个表面法向 ±20° 内，"
        "避免对角/棱角捏取导致挤压旋转滑脱",
        ["sim:libero-pro/goal_task", "sim:libero-pro/goal_swap"],
        ["arXiv:2612.08663v1", "external_code_audit:K9D-v2 FIX_LOG #7"],
    ),
    "recipe:slant_carry_clearance": _k9d_recipe(
        "无遮挡斜向搬运：当夹持物悬挂高度与下方障碍物满足净空时，将垂直抬升与水平移动合并为单段斜线轨迹，"
        "仅在必要时直抬；外部报告每次搬运平均节省约 8 控制步，可缓解 Swap 步数触顶",
        ["sim:libero-pro/goal_swap", "sim:libero-pro/goal_task"],
        ["arXiv:2612.08663v1", "external_code_audit:K9D-v2 FIX_LOG #6"],
    ),
    "recipe:rim_plate_hang_and_land_comp": _k9d_recipe(
        "盘沿捏持悬挂建模与落点补偿：盘沿捏取时盘子自然下垂约 40°（低于指尖约 8.6 cm），高位放置需按下垂模型规划；"
        "碗沿捏持放碗时手部向目标内收 0.7*(grip_offset - 4.1cm)（上限 2 cm）补偿扶正回弹",
        ["sim:libero-pro/goal_task", "sim:libero-pro/goal_object"],
        ["arXiv:2612.08663v1", "external_code_audit:K9D-v2 FIX_LOG #26,#32"],
    ),
    "recipe:last_steps_low_drop": _k9d_recipe(
        "末段步数兜底释放：回合仅剩最后 8 步且夹持物已在目标 XY 3 cm 内时直接松爪，避免慢速下降耗尽步数",
        ["sim:libero-pro/goal_task", "sim:libero-pro/goal_swap"],
        ["arXiv:2612.08663v1", "external_code_audit:K9D-v2 FIX_LOG #13"],
    ),
}

K9D_CANDIDATE_STRATEGIES = {
    "strat:point_patch_reground_swap": {
        "description": "Swap 布局 3D 点块滑窗重定位：以首帧物体点块（形状+Lab 颜色）在 ±8 cm、2 cm 网格滑窗匹配，"
                       "原地拟合 <0.7 时扩至 ±22 cm 且要求远匹配提升 >0.10；平分取最小位移，小零件联合周围上下文点匹配",
        "category": "perception_noise",
        "channel": "manual_prior",
        "verification_status": "draft",
        "scope": ["sim:libero-pro/goal_swap"],
        "evidence_refs": ["arXiv:2612.08663v1", "external_code_audit:K9D-v2 vground.py / FIX_LOG #38"],
        "active_by_default": False,
    },
    "strat:long_wrist_turn_reach": {
        "description": "远距放置腕限位绕行：当放置朝向会超出腕部关节限位（如 3.6 rad > 2.55 rad）时，在抓取点附近分三步反向整周转动，"
                       "以相同末端朝向避开远侧臂展死区",
        "category": "scope",
        "channel": "manual_prior",
        "verification_status": "draft",
        "scope": ["sim:libero-pro/goal_swap", "sim:libero-pro/goal_task"],
        "evidence_refs": ["arXiv:2612.08663v1", "external_code_audit:K9D-v2 FIX_LOG #41"],
        "active_by_default": False,
    },
    "strat:paired_general_fix_only": {
        "description": "通用修复配对准入门：任何技能修复不得针对特定任务/种子特判，须在开发种子上配对 A/B 测试且增益大于损失方可保留"
                       "（K9D 44 项修复保留 22、回滚 22，与本项目 §18.28 纪律一致）",
        "category": "world_gap",
        "channel": "manual_prior",
        "verification_status": "heldout_verified",
        "scope": ["methodology:evaluation"],
        "evidence_refs": ["DESIGN §18.28", "arXiv:2612.08663v1", "external_code_audit:K9D-v2 FIX_LOG"],
        "active_by_default": True,
    },
}

KNOWLEDGE_CHANNELS = {
    "manual_prior": {
        "name": "通道一：人类显式知识（自顶向下）",
        "sources": ["产品手册", "操作指南", "互联网文档", "专业书籍"],
        "pipeline": "手册 + 本体模板 → 35B 槽位实例化 → 符号门控编译（compile_invention / replay_equal）",
        "covers": ["物体分类与部件", "谓词接地契约", "领域因果/阻挡规则 L1–L8", "目标编译"],
        "role": "提供零样本任务逻辑与安全先验，无需先在仿真中试错",
    },
    "embodied_distilled": {
        "name": "通道二：具身实践知识（自底向上）",
        "sources": ["调试种子物理实验", "失败轨迹归因", "接触调参", "感知/调度事故复盘"],
        "pipeline": "实验验证 → 离线符号蒸馏 → 技能配方 / 感知契约 / 故障分诊 / 负结果",
        "covers": ["技能配方 SKILL_RECIPES", "规则 L9–L14", "故障分诊 D8–D10", "负结果 NEGATIVE_RESULTS", "算力调度纪律"],
        "role": "将抽象常识校准到具体机器人身体的接触与感知边界，在线直接加载复用",
    },
}


COMPUTE_SCHEDULING = {
    "gpu_sweet_spot": "3×SAM3 (~8 GB) + vLLM 4B (~24 GB) + 12–14 EGL workers (~38 GB total, GPU 100%)",
    "stall_localization": "run_watchdog.py + faulthandler.register(SIGUSR1) 零损伤抓取全部 worker 栈",
    "checkpoint_resume": "runs.jsonl 按 (kind, task, init, arm, local_repair, max_control_steps) 去重续跑",
    "official_eval_protocol": "每任务 50 官方初态 + 套件硬步数上限（Goal 300 / Spatial 220 / Object 280 / L10 520）",
    "sam3_thread_cap": "sam3_hf_server 必须 torch.set_num_threads(1)；长时运行若 sock 探活 >5s 或线程数 >150 则滚动重启（见 D11）",
}


RULE_PREDICATES = {
    "L1_drawer_sweep_block": ["pred:open", "pred:in_sweep", "pred:hand_free"],
    "L2_support_stack_block": ["pred:on", "pred:in"],
    "L3_flat_plate_push": ["pred:graspable", "pred:at"],
    "L4_big_bowl_fit_margin": ["pred:fits_open", "pred:in"],
    "L5_strict_closure_goal": ["pred:closed_strict", "pred:closed"],
    "L6_region_vs_support": ["pred:at", "pred:on"],
    "L7_knob_stove_control": ["pred:device_on", "pred:device_off"],
    "L8_unseen_part_grounding": [],
    "L9_thin_site_under_semantics": ["pred:at", "pred:on"],
    "L10_strict_turnoff_contact_sweep": ["pred:device_off_strict"],
    "L11_place_cache_invalidation": ["pred:on", "pred:at"],
    "L12_macro_resource_precondition": ["pred:hand_free", "pred:in_hand", "pred:open", "pred:in_sweep"],
    "L13_turnon_vs_turnoff_asymmetry": ["pred:device_on", "pred:device_off"],
    "L14_dynamic_item_vocabulary": ["pred:graspable", "pred:at"],
}

RULE_STATUS = {f"L{i}": "debug_verified" for i in range(1, 9)}
RULE_STATUS.update({
    "L9": "heldout_verified", "L10": "heldout_verified", "L11": "heldout_verified",
    "L12": "heldout_verified", "L13": "debug_verified", "L14": "debug_verified",
})

RECIPE_STATUS = {
    "SWM_LIBERO_KNOB_OFF_SWEEP": "heldout_verified",
    "SWM_LIBERO_PLACE_LOW": "heldout_verified",
    "SWM_LIBERO_MARGIN": "heldout_verified",
}

DIAG_EVIDENCE = {
    "D8_stale_occluded_item_pose": ["DESIGN §18.37", "efficiency-dev/task (50/50 clean_seg)"],
    "D9_thin_site_ceiling_misjudge": ["DESIGN §18.36–18.37", "A12 / libero-leaderboard-v6"],
    "D10_duplicate_or_small_prompt_miss": ["libero-spatial-dev", "swm/spatial_ground.py"],
}


def _build_layers(predicates: dict, rules: List[dict]) -> dict:
    sim_scope = ["sim:libero-goal", "sim:libero-pro"]
    ont_classes = {
        f"obj:{name}": {
            **cls,
            "channel": "manual_prior",
            "verification_status": "debug_verified",
            "scope": sim_scope,
            "evidence_refs": ["docs/ontology/libero-kg.json", "swm/libero_scene.py CANON/SM_OBJECTS"],
        }
        for name, cls in LIBERO_CLASSES.items()
    }
    ont_preds = {
        f"pred:{name}": {
            **PREDICATE_GROUNDING[name],
            "channel": "manual_prior" if PREDICATE_GROUNDING[name]["channel"] != "proprioception_knob" else "embodied_distilled",
            "verification_status": "heldout_verified" if name in ("closed_strict", "device_off_strict", "in_sweep") else "debug_verified",
            "scope": sim_scope,
            "evidence_refs": ["swm/state_model.py", "libero-goal-vlm-orig-30.json"],
        }
        for name in predicates
    }
    typed_rules = {
        f"rule:{r['id']}": {
            **r,
            "predicates": RULE_PREDICATES.get(r["id"], []),
            "verification_status": RULE_STATUS.get(r["id"].split("_")[0], "draft"),
            "scope": sim_scope,
            "evidence_refs": [r["verified_by"]],
        }
        for r in rules
    }
    typed_recipes = {
        f"recipe:{key}": {
            **rec,
            "env_var": key,
            "verification_status": RECIPE_STATUS.get(key, "debug_verified"),
            "scope": [f"sim:libero-pro/{s.strip()}" for s in rec["scope"].split("/")] if "/" in rec["scope"] else [rec["scope"]],
            "evidence_refs": [rec["evidence"]],
        }
        for key, rec in SKILL_RECIPES.items()
    }
    typed_diags = {
        f"diag:{d['id']}": {
            **d,
            "channel": "embodied_distilled",
            "verification_status": "debug_verified",
            "scope": sim_scope,
            "evidence_refs": DIAG_EVIDENCE.get(d["id"], [f"swm/libero_kg.py diagnose_failure({d['category']})"]),
        }
        for d in FAILURE_DIAGNOSIS
    }
    typed_negs = {
        f"neg:{n['id']}": {
            **n,
            "verification_status": "heldout_verified",
            "scope": ["sim:libero-pro", "infra:rtx4090-48g"],
            "evidence_refs": [n["evidence"]],
        }
        for n in NEGATIVE_RESULTS
    }
    typed_tasks = {
        f"task:{task}": {
            "task_id": task,
            "goal_atoms": [list(g) for g in goals],
            "channel": "manual_prior",
            "verification_status": (
                "certified" if min(OFFICIAL_GOAL_50INIT[task].values()) >= 48 else "heldout_verified"
            ),
            "scope": ["sim:libero-goal", "sim:libero-pro"],
            "evidence_refs": [
                "libero-goal-vlm-orig-30.json 10/10",
                "v6 四轴 800 回合 83.88%",
                "official-goal-2000 (init 0-49, 300-step cap)",
            ],
            "official_goal_50init": OFFICIAL_GOAL_50INIT[task],
            **({"distilled_note": TASK_DISTILLED_NOTES[task]} if task in TASK_DISTILLED_NOTES else {}),
        }
        for task, goals in GOAL_TASKS_10.items()
    }
    return {
        "ontology": {
            "classes": ont_classes,
            "predicates": ont_preds,
            "structural_triples": [list(t) for t in STRUCTURAL_TRIPLES],
            "pro_canon_keywords": CANON,
        },
        "contracts": {
            "skill_recipes": typed_recipes,
            "candidate_recipes": K9D_CANDIDATE_RECIPES,
            "resource_invariants": [
                "hand_free must be preserved when composing macros over pick_on/place_on",
                "strict closure (closed_strict / device_off_strict) is required by LIBERO BDDL checkers",
            ],
            "exit_conditions_ref": "swm/resource_bridge.py EXIT_CONDITIONS",
        },
        "causal_and_diagnosis": {
            "rules": typed_rules,
            "failure_modes": typed_diags,
            "negative_results": typed_negs,
            "candidate_strategies": K9D_CANDIDATE_STRATEGIES,
        },
        "tasks_and_eval": {
            "goal_tasks": typed_tasks,
            "perturbation_policy": {
                "task": "目标组合变化：由 check_goal 编译新目标，模板库不变",
                "swap": "物体位置/数量交换：重新运行 SAM3 + 点云求值，in_sweep 自动区分遮挡内外",
                "object": "实例外观/尺寸变化（如 1.5x 碗、白瓶、黄柜）：经 CANON 归一化 + L4 尺寸余量检查",
                "lan": "语言改写：由 35B/4B 目标翻译映射到同一 goal 原子",
            },
            "compute_scheduling": COMPUTE_SCHEDULING,
            "evaluation_protocol": {
                "id": "eval:libero-pro-official-v1",
                "init_states_per_task": 50,
                "step_limits": {"goal": 300, "spatial": 220, "object": 280, "l10": 520},
                "suites": ["task", "swap", "object", "lan"],
                "assist": 0,
                "local_repair": 0,
                "zero_gt_fallback_required": True,
                "evidence_refs": ["DESIGN §18.39", "libero-leaderboard-official-goal-*"],
            },
            "evaluation_runs": {
                "eval:libero-pro-goal-official-2000-20261214": {
                    "channel": "embodied_distilled",
                    "verification_status": "heldout_verified",
                    "scope": ["sim:libero-pro/goal"],
                    "evidence_refs": ["DESIGN §18.41", "DESIGN §18.42", "libero-leaderboard-official-goal-*"],
                    "modality": "rgbd_pointcloud_sam3",
                    "success": {"task": "433/500 (86.6%)", "swap": "370/500 (74.0%)",
                                "object": "421/500 (84.2%)", "lan": "435/500 (87.0%)",
                                "total": "1659/2000 (83.0%)", "four_cell_mean": "82.95%"},
                    "clean_compliance": "1967/2000 (98.4%); clean-subset success 1638/1967 (83.27%); strict lower bound 81.9%",
                    "seed_audit": {"heldout_init_0_29": "994/1200 (82.83%)", "tuned_init_30_49": "665/800 (83.12%)"},
                    "fallback_episodes": 33,
                    "failure_breakdown": {"step_budget": 240, "no_plan": 75, "episode_timeout": 23, "other": 3},
                },
            },
        },
    }


def build_kg() -> dict:
    st = statics(pro=True, prior="strict", sm=True)
    prior_ids = {f"L{i}" for i in range(1, 9)}
    rules = [dict(r, channel="manual_prior" if r["id"].split("_")[0] in prior_ids else "embodied_distilled")
             for r in LIBERO_RULES]
    predicates = {p: PREDICATE_GROUNDING[p] for p in sorted(set(SM_PREDS) | set(PREDICATE_GROUNDING))
                  if p in PREDICATE_GROUNDING}
    layers = _build_layers(predicates, rules)
    return {
        "name": "swm-libero-ontology-v1.1",
        "schema_version": SCHEMA_VERSION,
        "kg_tier": "domain_pack",
        "extends": "robot-kg",
        "scope": "LIBERO-goal (10 tasks) + LIBERO-Pro (task / swap / object / lan perturbations)",
        "channels": KNOWLEDGE_CHANNELS,
        **layers,
        "classes": LIBERO_CLASSES,
        "pro_canon_keywords": CANON,
        "triples": STRUCTURAL_TRIPLES,
        "predicates": predicates,
        "libero_rules": rules,
        "failure_diagnosis": [dict(d, channel="embodied_distilled") for d in FAILURE_DIAGNOSIS],
        "skill_recipes": SKILL_RECIPES,
        "negative_results": NEGATIVE_RESULTS,
        "compute_scheduling": COMPUTE_SCHEDULING,
        "goal_tasks": {k: [list(g) for g in v] for k, v in GOAL_TASKS_10.items()},
        "static_facts_count": len(st),
        "perturbation_policy": layers["tasks_and_eval"]["perturbation_policy"],
    }


def validate_coverage(kg: dict) -> List[str]:
    errors = validate_bundle(kg) if kg.get("schema_version") == SCHEMA_VERSION else []
    for o in SM_OBJECTS:
        if o not in kg["classes"]:
            errors.append(f"missing object class: {o}")
    for pred in SM_PREDS:
        if pred not in kg["predicates"]:
            errors.append(f"missing predicate grounding: {pred}")
    for task, goals in GOAL_TASKS_10.items():
        for g in goals:
            if g[0] not in kg["predicates"]:
                errors.append(f"task {task} uses ungrounded predicate {g[0]}")
            for obj in g[1:]:
                if obj not in SM_OBJECTS:
                    errors.append(f"task {task} uses unknown object {obj}")
    # Scene A vs Scene C vs stove retrieval sanity
    drawer_objs = {"top_drawer": "fixture", "bowl": "item", "table": "fixture"}
    if retrieve_template(drawer_objs, "抽屉未关闭时阻挡抓碗", "open(top_drawer) 时抓碗失败") != "T3_drawer_sweep_occlusion":
        errors.append("drawer occlusion retrieval mismatch")
    cats = {d["category"] for d in FAILURE_DIAGNOSIS}
    for req in ("perception_noise", "contact_noise", "entry", "scope", "world_gap"):
        if req not in cats:
            errors.append(f"missing diagnosis category: {req}")
    rule_ids = {r["id"] for r in LIBERO_RULES}
    for req in ("L9_thin_site_under_semantics", "L10_strict_turnoff_contact_sweep", "L12_macro_resource_precondition"):
        if req not in rule_ids:
            errors.append(f"missing v0.2 rule: {req}")
    diag_ids = {d["id"] for d in FAILURE_DIAGNOSIS}
    for req in ("D8_stale_occluded_item_pose", "D9_thin_site_ceiling_misjudge", "D10_duplicate_or_small_prompt_miss"):
        if req not in diag_ids:
            errors.append(f"missing v0.2 diagnosis: {req}")
    for flag in ("SWM_LIBERO_KNOB_OFF_SWEEP", "SWM_LIBERO_PLACE_LOW", "SWM_LIBERO_MARGIN"):
        if flag not in SKILL_RECIPES:
            errors.append(f"missing skill recipe: {flag}")
    if len(NEGATIVE_RESULTS) < 4 or not COMPUTE_SCHEDULING:
        errors.append("missing negative results or compute scheduling knowledge")
    return errors


def main() -> int:
    kg = build_kg()
    errs = validate_coverage(kg)
    os.makedirs("docs/ontology", exist_ok=True)
    out = "docs/ontology/libero-kg.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(kg, f, ensure_ascii=False, indent=1)
    print("LIBERO_KG_OK " + json.dumps({"path": out, "classes": len(kg["classes"]),
          "predicates": len(kg["predicates"]), "tasks": len(kg["goal_tasks"]), "errors": errs}, ensure_ascii=False))
    return 1 if errs else 0


if __name__ == "__main__":
    raise SystemExit(main())
