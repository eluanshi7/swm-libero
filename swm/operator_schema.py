"""Operator schema v0.1 — the "effect layer" on top of the skill library spec (技能库规范 v0.12).

The skill library defines *what the hand does* (verbs, boundaries, per-hand tracks).
This schema adds, per skill ID, what a world model needs:
  roles        parameter roles and where each is read from (objects / sentence / 2D target / proprio)
  queries      predicates to query at segment start AND end for the involved objects (a fixed set,
               not only the expected effect — querying only the expected effect would be circular)
  variants     effect / precondition HYPOTHESES per object-type variant (to be confirmed or refuted by
               data; never used as ground truth)
  success      observable end-of-segment criterion, taken from the skill card's end definition
  inverse      the reverse skill (R8) with a role mapping; used for mirror checks and reversibility
  reversible   reversible | conditional | irreversible  (prior for safe probing / irreversible-action metric)

Literals: ["pred", "?role", ...]; negation in pre as ["not", "pred", ...].
Roles: ?h hand, ?h2 other hand, ?x manipulated object, ?s source, ?d destination, ?y mating part,
       ?c container, ?m material, ?t tool, ?dev device affected through `controls`.
"""
from __future__ import annotations

import json
from typing import Dict, List, Optional

from .predicates import PredicateRegistry, seed_registry

SCHEMA_VERSION = "operator-schema-v0.1"
SKILL_LIB_VERSION = "skill-lib-v0.12"

ROLE_DOC = {
    "?h": ("执行手", "左 / 右末端（人手、夹爪、灵巧手）", "技能段所在的手轨"),
    "?h2": ("另一只手", "双手技能中的另一侧", "另一条手轨"),
    "?x": ("被操作物", "物品实例", "objects（需实例 ID）"),
    "?s": ("来源", "支撑面 / 容器 / 挂点", "句子 → 需结构化槽位"),
    "?d": ("目标", "支撑面 / 容器 / 挂点", "句子或 2D“目标容器” → 需结构化槽位"),
    "?y": ("配合件", "插座、瓶身、螺孔", "objects / 句子"),
    "?c": ("容器", "盛物容器", "objects / 句子"),
    "?m": ("物料", "液体、颗粒", "句子"),
    "?t": ("工具", "刀、勺、扫码枪", "objects（工具专属技能必填）"),
    "?dev": ("受影响设备", "经 controls(x, dev) 关联", "功能关系（交互确认）"),
}


def V(when: str, pre=(), add=(), delete=(), note: str = "") -> dict:
    return {"when": when, "pre": [list(p) for p in pre], "add": [list(a) for a in add],
            "del": [list(d) for d in delete], "note": note}


SKILLS: List[dict] = [
    # ---------------------------------------------------------------- A1 抓放搬运
    {"id": "pick", "zh": "拿起", "group": "grasp_place", "auto": True,
     "roles": ["?h", "?x", "?s"],
     "queries": [["in_hand", "?h", "?x"], ["hand_free", "?h"], ["on", "?x", "?s"], ["in", "?x", "?s"],
                 ["hanging", "?x", "?s"], ["clear", "?x"]],
     "variants": [
         V("来源是支撑面", [("hand_free", "?h"), ("on", "?x", "?s")],
           [("in_hand", "?h", "?x")], [("hand_free", "?h"), ("on", "?x", "?s")],
           "clear(?x)（上面没压东西）是常见的候选前提，待干预确认"),
         V("来源是容器", [("hand_free", "?h"), ("in", "?x", "?s")],
           [("in_hand", "?h", "?x")], [("hand_free", "?h"), ("in", "?x", "?s")],
           "若容器可开合，open(?s) 是候选前提"),
         V("来源是挂点", [("hand_free", "?h"), ("hanging", "?x", "?s")],
           [("in_hand", "?h", "?x")], [("hand_free", "?h"), ("hanging", "?x", "?s")],
           "技能库：从钩上取下记 Pick"),
     ],
     "success": "物品首次脱离原支撑并由该手稳定承托：in_hand(?h,?x) ∧ ¬on/in/hanging(?x,?s)",
     "inverse": {"skill": "place", "roles": {"?s": "?d"}}, "reversible": "reversible"},

    {"id": "place", "zh": "放置", "group": "grasp_place", "auto": True,
     "roles": ["?h", "?x", "?d"],
     "queries": [["in_hand", "?h", "?x"], ["hand_free", "?h"], ["on", "?x", "?d"], ["in", "?x", "?d"],
                 ["open", "?d"], ["can_place", "?x", "?d"]],
     "variants": [
         V("目标是支撑面", [("in_hand", "?h", "?x")],
           [("on", "?x", "?d"), ("hand_free", "?h")], [("in_hand", "?h", "?x")],
           "can_place(?x,?d)（派生，三态）可作为候选前提"),
         V("目标是容器", [("in_hand", "?h", "?x")],
           [("in", "?x", "?d"), ("hand_free", "?h")], [("in_hand", "?h", "?x")],
           "若容器可开合，open(?d) 是候选前提（LIBERO / 厨房用例中已由干预确认）"),
     ],
     "success": "物品在目标处获得支撑且该手释放：on/in(?x,?d) ∧ hand_free(?h)",
     "inverse": {"skill": "pick", "roles": {"?d": "?s"}}, "reversible": "reversible"},

    {"id": "throw", "zh": "扔", "group": "grasp_place", "auto": True,
     "roles": ["?h", "?x", "?d"],
     "queries": [["in_hand", "?h", "?x"], ["hand_free", "?h"], ["in", "?x", "?d"], ["on", "?x", "?d"]],
     "variants": [V("任意", [("in_hand", "?h", "?x")], [("hand_free", "?h")], [("in_hand", "?h", "?x")],
                    "落点不确定：段尾对 ?x 的位置记 U 并查询，不按意图推断")],
     "success": "松手：hand_free(?h)；落点由段尾查询确定",
     "inverse": None, "reversible": "conditional"},

    {"id": "hang", "zh": "挂", "group": "grasp_place", "auto": True,
     "roles": ["?h", "?x", "?d"],
     "queries": [["in_hand", "?h", "?x"], ["hand_free", "?h"], ["hanging", "?x", "?d"]],
     "variants": [V("目标是挂点", [("in_hand", "?h", "?x")],
                    [("hanging", "?x", "?d"), ("hand_free", "?h")], [("in_hand", "?h", "?x")])],
     "success": "挂稳并松手：hanging(?x,?d) ∧ hand_free(?h)",
     "inverse": {"skill": "pick", "roles": {"?d": "?s"}, "variant": "来源是挂点"}, "reversible": "reversible"},

    # ---------------------------------------------------------------- D 双手交接
    {"id": "handover", "zh": "递交", "group": "handover", "auto": True,
     "roles": ["?h", "?h2", "?x"],
     "queries": [["in_hand", "?h", "?x"], ["in_hand", "?h2", "?x"], ["hand_free", "?h"], ["hand_free", "?h2"]],
     "variants": [V("一手交给另一手", [("in_hand", "?h", "?x"), ("hand_free", "?h2")],
                    [("in_hand", "?h2", "?x"), ("hand_free", "?h")],
                    [("in_hand", "?h", "?x"), ("hand_free", "?h2")], "两只手轨都记 Handover，时间对齐")],
     "success": "物品由另一只手稳定承托，原手松开",
     "inverse": {"skill": "handover", "roles": {"?h": "?h2", "?h2": "?h"}}, "reversible": "reversible"},

    # ---------------------------------------------------------------- A3 开合
    {"id": "open", "zh": "打开", "group": "access", "auto": True,
     "roles": ["?h", "?x"],
     "queries": [["open", "?x"], ["closed", "?x"], ["hand_free", "?h"], ["in_hand", "?h", "?x"]],
     "variants": [
         V("铰接 / 滑动（抽屉、门、翻盖）", [("closed", "?x"), ("hand_free", "?h")],
           [("open", "?x")], [("closed", "?x")], "hand_free(?h) 在厨房用例中已由干预确认为必要；锁定状态是常见隐藏变量"),
         V("可取下的非螺纹盖（锅盖、笔帽）", [("closed", "?x"), ("hand_free", "?h")],
           [("open", "?x")], [("closed", "?x")], "盖子被取下时，段尾查询盖子是否 in_hand(?h, 盖子)"),
     ],
     "success": "达到可见打开状态：open(?x)；没打开时技能段应标失败",
     "inverse": {"skill": "close", "roles": {}}, "reversible": "reversible"},

    {"id": "close", "zh": "关闭", "group": "access", "auto": True,
     "roles": ["?h", "?x"],
     "queries": [["open", "?x"], ["closed", "?x"], ["hand_free", "?h"]],
     "variants": [V("铰接 / 滑动 / 盖", [("open", "?x"), ("hand_free", "?h")], [("closed", "?x")], [("open", "?x")],
                    "关闭前容器内物体的 in 关系应保持（惯性），可作为一致性检查")],
     "success": "达到可见关闭状态：closed(?x)",
     "inverse": {"skill": "open", "roles": {}}, "reversible": "reversible"},

    # ---------------------------------------------------------------- A4 装配与连接
    {"id": "insert", "zh": "插入", "group": "insertion", "auto": True,
     "roles": ["?h", "?x", "?y"],
     "queries": [["in_hand", "?h", "?x"], ["inserted", "?x", "?y"], ["hand_free", "?h"]],
     "variants": [V("插接 / 卡接 / 套接", [("in_hand", "?h", "?x")],
                    [("inserted", "?x", "?y"), ("hand_free", "?h")], [("in_hand", "?h", "?x")],
                    "插入后是否松手因任务而异：hand_free(?h) 作为待验证效果")],
     "success": "插到位：inserted(?x,?y)",
     "inverse": {"skill": "remove", "roles": {}}, "reversible": "reversible"},

    {"id": "remove", "zh": "拔出", "group": "insertion", "auto": True,
     "roles": ["?h", "?x", "?y"],
     "queries": [["in_hand", "?h", "?x"], ["inserted", "?x", "?y"], ["hand_free", "?h"]],
     "variants": [V("插接件脱离", [("inserted", "?x", "?y"), ("hand_free", "?h")],
                    [("in_hand", "?h", "?x")], [("inserted", "?x", "?y"), ("hand_free", "?h")])],
     "success": "配件脱离配合处并由手承托：in_hand(?h,?x) ∧ ¬inserted(?x,?y)",
     "inverse": {"skill": "insert", "roles": {}}, "reversible": "reversible"},

    {"id": "screw", "zh": "拧紧", "group": "rotation", "auto": True,
     "roles": ["?h", "?x", "?y"],
     "queries": [["screwed", "?x", "?y"], ["in_hand", "?h", "?x"], ["hand_free", "?h"]],
     "variants": [V("螺纹件", [], [("screwed", "?x", "?y")], [],
                    "常见候选前提：另一只手 in_hand / stabilizing ?y（双手协作），待数据确认")],
     "success": "螺纹件转紧：screwed(?x,?y)",
     "inverse": {"skill": "unscrew", "roles": {}}, "reversible": "reversible"},

    {"id": "unscrew", "zh": "拧开", "group": "rotation", "auto": True,
     "roles": ["?h", "?x", "?y"],
     "queries": [["screwed", "?x", "?y"], ["in_hand", "?h", "?x"], ["hand_free", "?h"]],
     "variants": [V("拧松 / 拧下", [("screwed", "?x", "?y")], [], [("screwed", "?x", "?y")],
                    "拧下时 ?x 进入手中：段尾查询 in_hand(?h,?x)")],
     "success": "螺纹件转松或拧下：¬screwed(?x,?y)",
     "inverse": {"skill": "screw", "roles": {}}, "reversible": "reversible"},

    # ---------------------------------------------------------------- A5 接触施力
    {"id": "push", "zh": "推", "group": "translation", "auto": True,
     "roles": ["?h", "?x"],
     "queries": [["on", "?x", "?s"], ["left_of", "?x", "?d"], ["front_of", "?x", "?d"]],
     "variants": [V("沿表面推动", [], [], [],
                    "支撑关系一般不变；位置变化体现在派生方位关系上，执行后由几何重算，不学习为效果")],
     "success": "物品沿表面位移（派生方位关系变化）",
     "inverse": {"skill": "pull", "roles": {}}, "reversible": "reversible"},

    {"id": "pull", "zh": "拉", "group": "translation", "auto": True,
     "roles": ["?h", "?x"],
     "queries": [["on", "?x", "?s"], ["left_of", "?x", "?d"], ["front_of", "?x", "?d"]],
     "variants": [V("朝自身拉动", [], [], [], "滑动开合（抽屉）按技能库归入 Open / Close")],
     "success": "物品朝执行者方向位移，未离开支撑",
     "inverse": {"skill": "push", "roles": {}}, "reversible": "reversible"},

    {"id": "press", "zh": "按压", "group": "press", "auto": True,
     "roles": ["?h", "?x", "?dev"],
     "queries": [["device_on", "?dev"], ["controls", "?x", "?dev"]],
     "variants": [V("按钮 / 开关", [("controls", "?x", "?dev")], [], [],
                    "远程效果：device_on(?dev) 翻转（开↔关）；?dev 经 controls 关联并纳入相关集合；controls 初始可为一对多假设，交互后确认")],
     "success": "机构动作：段尾查询 device_on(?dev) 是否变化",
     "inverse": {"skill": "press", "roles": {}}, "reversible": "conditional"},

    # ---------------------------------------------------------------- A2 姿态调整
    {"id": "rotate", "zh": "旋转", "group": "rotation", "auto": True,
     "roles": ["?h", "?x", "?dev"],
     "queries": [["device_on", "?dev"], ["controls", "?x", "?dev"]],
     "variants": [
         V("旋钮 / 转盘（控制设备）", [("controls", "?x", "?dev")], [], [],
           "远程效果同 Press：查询 device_on(?dev)"),
         V("在手里转个角度", [("in_hand", "?h", "?x")], [], [], "朝向变化属连续属性，不进入离散效果"),
     ],
     "success": "停止转动；设备类段尾查询设备状态",
     "inverse": {"skill": "rotate", "roles": {}}, "reversible": "reversible"},

    # ---------------------------------------------------------------- A9 物料与容器
    {"id": "pour", "zh": "倒", "group": "material_transfer", "auto": True,
     "roles": ["?h", "?c", "?d", "?m"],
     "queries": [["contains", "?c", "?m"], ["contains", "?d", "?m"], ["in_hand", "?h", "?c"]],
     "variants": [V("容器间转移", [("in_hand", "?h", "?c"), ("contains", "?c", "?m")],
                    [("contains", "?d", "?m")], [],
                    "源容器是否倒空取决于量（连续属性）；contains(?c,?m) 段尾查询，不预设删除")],
     "success": "物料进入目标：contains(?d,?m)",
     "inverse": None, "reversible": "irreversible"},

    # ---------------------------------------------------------------- A8 柔性物体
    {"id": "fold", "zh": "折叠", "group": "flexible_shape", "auto": True,
     "roles": ["?h", "?x"],
     "queries": [["folded", "?x"]],
     "variants": [V("柔性物品", [("not", "folded", "?x")], [("folded", "?x")], [],
                    "连续折同一物品算一段；折到什么程度算完成需在句子或成败字段中说明")],
     "success": "物品处于折叠状态：folded(?x)",
     "inverse": {"skill": "unfold", "roles": {}}, "reversible": "reversible"},

    {"id": "unfold", "zh": "展开", "group": "flexible_shape", "auto": True,
     "roles": ["?h", "?x"],
     "queries": [["folded", "?x"]],
     "variants": [V("柔性物品", [("folded", "?x")], [], [("folded", "?x")])],
     "success": "物品展开或铺开：¬folded(?x)",
     "inverse": {"skill": "fold", "roles": {}}, "reversible": "reversible"},

    # ---------------------------------------------------------------- B1 切割
    {"id": "cut", "zh": "切", "group": "separation", "auto": True,
     "roles": ["?h", "?x", "?t"],
     "queries": [["cut", "?x"], ["in_hand", "?h", "?t"], ["stabilizing", "?h2", "?x"]],
     "variants": [V("刃具切割", [("in_hand", "?h", "?t"), ("not", "cut", "?x")], [("cut", "?x")], [],
                    "另一只手 stabilizing(?h2,?x) 是常见候选前提（技能库：扶的手记 Stabilize）")],
     "success": "物品被切开：cut(?x)",
     "inverse": None, "reversible": "irreversible"},
]

# Persistent hand states and coverage states (not operators)
STATES = [
    {"skill": "hold", "zh": "握持", "maps_to": "in_hand(?h, ?x) 持续为真", "note": "Hold 不是算子，是两次操作之间的持续状态"},
    {"skill": "stabilize", "zh": "扶稳", "maps_to": "stabilizing(?h, ?x)", "note": "可作为双手协作的前提（切、拧、贴时另一只手扶住）"},
    {"skill": "no_operation", "zh": "无操作", "maps_to": "hand_free(?h)（若手未持物）", "note": "空手移动、收回"},
    {"skill": "occluded / out_of_frame / uncertain", "zh": "遮挡 / 出画面 / 不确定", "maps_to": "该手相关事实记 U",
     "note": "R12：看不见不等于没操作，不能当作 hand_free"},
]

PROCESS_SKILLS = [
    ("wipe", "擦拭"), ("sweep", "扫"), ("wash", "冲洗"), ("stir", "搅拌"), ("shake", "摇晃"),
    ("squeeze", "挤捏"), ("smooth", "抚平"), ("scoop", "舀"),
]

ANNOTATION_ASKS = [
    ("结构化角色槽位", "对抓放、开合、插拔、物料转移四组技能，在技能段上给出 obj / src / dst / tool 角色（物体名 + 实例 ID），不再只写进句子",
     "Place(x, 目标) 的“目标”是学习效果的必要参数"),
    ("技能段结果字段", "outcome ∈ {success, failed, partial} + 简短原因；没打开、没放稳、中途放弃都记 failed / partial",
     "失败样本是确认前提必要性的关键数据（干预）"),
    ("物体实例 ID", "同一集内同一物体在不同技能段、关键帧、2D 框上使用同一 ID",
     "把 Pick(杯子) 与 Place(杯子) 连成同一物体；区分外观相同的物体"),
]

ANNOTATION_EXAMPLE = {
    "skill": "place", "hand": "right", "start": 12.4, "end": 15.1,
    "roles": {"obj": {"name": "cup", "inst": "obj_03"}, "dst": {"name": "tray", "inst": "obj_07"}},
    "outcome": "success", "outcome_note": "",
    "sentence": "the right hand puts the blue cup onto the tray",
}


# ------------------------------------------------------------------ checks

def _lits(variant: dict) -> List[list]:
    out = []
    for k in ("pre", "add", "del"):
        for l in variant[k]:
            out.append(l[1:] if l[0] == "not" else l)
    return out


def check(registry: Optional[PredicateRegistry] = None) -> List[str]:
    """Schema self-checks: predicates registered with right arity; inverse pairs mirror each other."""
    reg = registry or seed_registry()
    by_id = {s["id"]: s for s in SKILLS}
    errs: List[str] = []
    for s in SKILLS:
        for q in s["queries"]:
            e = reg.check_atom(tuple(q))
            if e:
                errs.append(f"{s['id']} query {q}: {e}")
        for v in s["variants"]:
            for l in _lits(v):
                e = reg.check_atom(tuple(l))
                if e:
                    errs.append(f"{s['id']} [{v['when']}] {l}: {e}")
        inv = s.get("inverse")
        if not inv:
            continue
        other = by_id.get(inv["skill"])
        if other is None:
            errs.append(f"{s['id']}: inverse {inv['skill']} not in schema")
            continue
        mp = inv.get("roles", {})
        ren = lambda lit: [mp.get(t, t) for t in lit]
        v = s["variants"][0]
        target = [w for w in other["variants"] if w["when"] == inv.get("variant")] or other["variants"][:1]
        w = target[0]
        add, dele = {tuple(ren(l)) for l in v["add"]}, {tuple(ren(l)) for l in v["del"]}
        if add != {tuple(l) for l in w["del"]} or dele != {tuple(l) for l in w["add"]}:
            errs.append(f"mirror mismatch: {s['id']} vs {other['id']} "
                        f"(add {sorted(add)} / del {sorted(dele)} vs del {w['del']} / add {w['add']})")
    return errs


def reversibility(skill_id: str) -> str:
    for s in SKILLS:
        if s["id"] == skill_id:
            return s["reversible"]
    return "unknown"


def to_json() -> dict:
    return {"version": SCHEMA_VERSION, "skill_lib": SKILL_LIB_VERSION, "roles": ROLE_DOC, "skills": SKILLS,
            "states": STATES, "process_skills_excluded": PROCESS_SKILLS,
            "annotation_asks": ANNOTATION_ASKS, "annotation_example": ANNOTATION_EXAMPLE}
