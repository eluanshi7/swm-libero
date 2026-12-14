"""Predicate registry (DESIGN §4): one definition, many grounders, one calibration.

kind:
  primary  - changed by action effects; rules learn Pre/Eff over these.
  derived  - recomputed from primary predicates + geometry (never learned as effects).
  static   - type-level / affordance facts that do not change (e.g. graspable).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, Iterable, List, Optional, Tuple

from .state import Atom

KINDS = ("primary", "derived", "static")


@dataclass(frozen=True)
class PredicateSpec:
    name: str
    arity: int
    kind: str = "primary"
    category: str = ""          # physical | directional | placement | affordance | internal | proprio | functional | part
    frame: str = "world"        # world | object | none ; ego-frame relations are never stored
    definition: str = ""
    grounders: Tuple[str, ...] = ("sim_oracle",)

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"{self.name}: kind must be one of {KINDS}")


class PredicateRegistry:
    def __init__(self, specs: Iterable[PredicateSpec] = ()):
        self._specs: Dict[str, PredicateSpec] = {}
        for s in specs:
            self.register(s)

    def register(self, spec: PredicateSpec) -> None:
        if spec.name in self._specs:
            raise ValueError(f"duplicate predicate {spec.name}")
        self._specs[spec.name] = spec

    def get(self, name: str) -> Optional[PredicateSpec]:
        return self._specs.get(name)

    def __contains__(self, name: str) -> bool:
        return name in self._specs

    def names(self, kind: Optional[str] = None) -> List[str]:
        return [n for n, s in self._specs.items() if kind is None or s.kind == kind]

    def kind_of(self, name: str) -> str:
        s = self._specs.get(name)
        return s.kind if s else "primary"

    def check_atom(self, atom: Atom) -> Optional[str]:
        """Return an error string if the atom is not well-formed w.r.t. the registry."""
        s = self._specs.get(atom[0])
        if s is None:
            return f"unknown predicate {atom[0]}"
        if len(atom) - 1 != s.arity:
            return f"{atom[0]} expects arity {s.arity}, got {len(atom) - 1}"
        return None

    def to_json(self) -> List[dict]:
        return [dict(asdict(s), grounders=list(s.grounders)) for s in self._specs.values()]


def seed_registry() -> PredicateRegistry:
    """v1 seed vocabulary: LIBERO/BDDL-style physical predicates + RoboSpatial-aligned spatial ones."""
    G = ("sim_oracle", "robotspatial_3d", "qwen_vlm")
    return PredicateRegistry([
        PredicateSpec("on", 2, "primary", "physical", "world",
                      "x 底面与 y 顶面接触，且 x 质心投影落在 y 支撑区域内", G),
        PredicateSpec("in", 2, "primary", "physical", "world", "x 被容器 y 容纳（凹形容器不能只用 bbox 包含判断）", G),
        PredicateSpec("clear", 1, "primary", "physical", "world", "x 顶面上没有其他物体", G),
        PredicateSpec("open", 1, "primary", "internal", "none", "铰接物体处于打开状态", ("sim_oracle", "qwen_vlm")),
        PredicateSpec("closed", 1, "primary", "internal", "none", "铰接物体处于关闭状态", ("sim_oracle", "qwen_vlm")),
        PredicateSpec("holding", 1, "primary", "proprio", "none", "夹爪闭合且握持 x", ("sim_oracle", "proprio")),
        PredicateSpec("handempty", 0, "primary", "proprio", "none", "夹爪空闲", ("sim_oracle", "proprio")),
        PredicateSpec("in_hand", 2, "primary", "proprio", "none",
                      "手 h（左 / 右末端：人手、夹爪或灵巧手）正握持 x；双臂版的 holding", ("proprio", "hand_keypoints", "sim_oracle")),
        PredicateSpec("hand_free", 1, "derived", "proprio", "none",
                      "手 h 空闲：不存在任何 in_hand(h, ·)；双臂版的 handempty。先验领域中由公理计算、不作为效果学习；"
                      "本体感知测得的值用作一致性检查", ("axiom", "proprio", "hand_keypoints", "sim_oracle")),
        PredicateSpec("at_home", 1, "primary", "proprio", "none",
                      "手 h 处于技能入口位姿（初始 / home 位姿附近）；执行器契约：pi05 只在入口区域内可靠执行部分技能",
                      ("proprio", "sim_oracle")),
        PredicateSpec("stabilizing", 2, "primary", "proprio", "none", "手 h 扶住 / 按住由环境支撑的 x（技能库 Stabilize）", ("hand_keypoints", "proprio", "state_query")),
        PredicateSpec("inserted", 2, "primary", "physical", "none", "x 插接 / 卡接 / 套接在 y 上（插头、笔帽之外的插接件）", ("sim_oracle", "state_query")),
        PredicateSpec("screwed", 2, "primary", "physical", "none", "螺纹件 x 拧紧在 y 上（瓶盖、螺丝、螺母）", ("sim_oracle", "state_query")),
        PredicateSpec("hanging", 2, "primary", "physical", "none", "x 挂在挂点 y（钩、杆、架）上", ("sim_oracle", "robotspatial_3d", "state_query")),
        PredicateSpec("contains", 2, "primary", "physical", "none", "容器 c 中有物料 m（液体、颗粒）；量的多少另记连续属性", ("sim_oracle", "state_query")),
        PredicateSpec("folded", 1, "primary", "internal", "none", "柔性物体 x 处于折叠状态", ("sim_oracle", "state_query")),
        PredicateSpec("cut", 1, "primary", "internal", "none", "x 已被切开 / 分成多块（不可逆变化）", ("sim_oracle", "state_query")),
        PredicateSpec("device_on", 1, "primary", "internal", "none", "设备 x 处于开启 / 激活状态（按钮、开关的远程效果，经 controls 关联）", ("sim_oracle", "state_query")),
        PredicateSpec("graspable", 1, "static", "affordance", "none", "x 可被平行夹爪抓取", ("type_prior", "robotspatial_3d")),
        PredicateSpec("containable", 1, "static", "affordance", "none", "x 可容纳物体", ("type_prior", "robotspatial_3d")),
        PredicateSpec("reachable", 1, "static", "affordance", "world", "x 在机械臂工作空间内", ("sim_oracle", "robotspatial_3d")),
        PredicateSpec("in_reach", 2, "static", "affordance", "world",
                      "手 h 能够到 x（固定底座的桌面场景视为静态；移动底座时改为 primary）；双臂版的 reachable",
                      ("sim_oracle", "ik_check", "robotspatial_3d")),
        PredicateSpec("openable", 1, "static", "affordance", "none", "x 可开合（铰接 / 滑动 / 可取下的盖）", ("type_prior", "qwen_vlm")),
        PredicateSpec("surface", 1, "static", "affordance", "none", "x 有可放置物体的上表面（桌、盘、架）", ("type_prior", "robotspatial_3d")),
        PredicateSpec("hook", 1, "static", "affordance", "none", "x 是挂点（钩、杆、架）", ("type_prior", "qwen_vlm")),
        PredicateSpec("flexible", 1, "static", "affordance", "none", "x 是柔性物体（布、毛巾、衣物）", ("type_prior", "qwen_vlm")),
        PredicateSpec("cutting_tool", 1, "static", "affordance", "none", "x 是刃具（刀、剪）", ("type_prior",)),
        PredicateSpec("pressable", 1, "static", "affordance", "none", "x 是按钮 / 按键类部件", ("type_prior", "qwen_vlm")),
        PredicateSpec("turnable", 1, "static", "affordance", "none", "x 是旋钮 / 转盘类部件", ("type_prior", "qwen_vlm")),
        PredicateSpec("mates", 2, "static", "functional", "none", "x 可插接或拧到 y 上（插头-插座、瓶盖-瓶身）",
                      ("type_prior", "interaction")),
        PredicateSpec("controls", 2, "static", "functional", "none",
                      "x 的状态变化引起 y 的状态变化（如旋钮→灶眼）；可先作一对多假设，交互后确认（MomaGraph）",
                      ("interaction", "qwen_vlm")),
        PredicateSpec("part_of", 2, "static", "part", "none", "x 是 y 的部件（把手、旋钮、按钮）；技能参数常作用于部件",
                      ("sim_oracle", "robotspatial_3d", "qwen_vlm")),
        PredicateSpec("left_of", 2, "derived", "directional", "world",
                      "RoboSpatial configuration：x 在 y 左侧（world 系）", G),
        PredicateSpec("front_of", 2, "derived", "directional", "world",
                      "RoboSpatial configuration：x 在 y 前方（world 系）", G),
        PredicateSpec("capped", 1, "derived", "internal", "none",
                      "容器 x 上有拧上或插上的盖（公理：∃y screwed(y,x) ∨ inserted(y,x)）", ("axiom",)),
        PredicateSpec("accessible", 1, "derived", "internal", "none",
                      "容器 x 的开口可用：（不可开合或已打开）且没盖着（公理：(¬openable(x) ∨ open(x)) ∧ ¬capped(x)）", ("axiom",)),
        PredicateSpec("can_place", 2, "derived", "placement", "world",
                      "RoboSpatial compatibility：在 y 上模拟摆放 x 的 bbox，不相交且各轴余量 ≥10cm", G),
        # state model (docs/state-model.md §4, §9.3; swm/state_model.py is the definition, these are the PDDL names)
        PredicateSpec("closed_strict", 1, "primary", "internal", "none",
                      "LIBERO 判分器的严格'关'（抽屉 q > 0，边界带 1 mm）；只用于目标编译和 close 的效果", ("state_model",)),
        PredicateSpec("device_off", 1, "primary", "internal", "none",
                      "设备回到零位（旋钮 q ≤ 0.02，复位的 q = 0 算关）；0.02 < q < 0.5 是半转", ("state_model",)),
        PredicateSpec("device_off_strict", 1, "primary", "internal", "none",
                      "LIBERO 判分器的严格'关'（旋钮 q < 0，边界带 2 mrad）；只用于目标编译和关的效果", ("state_model",)),
        PredicateSpec("at", 2, "primary", "placement", "world",
                      "x 的中心在命名区域 r 内且放稳（不在手里）：区域谓词，与支撑谓词 on 正交", ("state_model",)),
        PredicateSpec("region", 1, "static", "placement", "world", "x 是地图上的命名区域（如灶台前），不是支撑物", ("map",)),
        PredicateSpec("region_of", 2, "static", "placement", "world", "区域 r 位于支撑物 s 上（如灶台前在桌面上）", ("map",)),
        PredicateSpec("fits_open", 2, "static", "placement", "none",
                      "c 打开后（开区间内任意开度，最小到 q = −0.142）放得进 x：按场景由物理放置测试给出（几何线 statics()），open_enough 的规划层形式", ("state_model",)),
        PredicateSpec("centered", 2, "primary", "placement", "world",
                      "x 放在 y 中央：水平中心距 < 3 cm（LIBERO check_ontop 的条件），边界带 5 mm", ("state_model",)),
        PredicateSpec("at_any", 1, "derived", "placement", "world", "x 在某个命名区域里（公理：∃r at(x, r)）", ("axiom",)),
        PredicateSpec("located", 1, "derived", "placement", "world",
                      "x 有已知的位置：某个 on / in / hanging / at 或 in_hand 判真（公理）；都未定时用 pick_any 拿起", ("axiom",)),
        PredicateSpec("anomaly", 1, "primary", "physical", "world",
                      "x 处于异常（离开工作区、穿模、静止却无支撑；设计稿 §4.7），退出规划", ("state_model",)),
        PredicateSpec("accessible_for", 2, "derived", "internal", "none",
                      "容器 c 能放进 / 取出 x：没盖着且（不可开合或（已开到底且 fits_open(x, c)））", ("axiom",)),
    ])
