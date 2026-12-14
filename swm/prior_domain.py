"""Declared prior domain v0.1 — the 19 skills of operator schema v0.1 as one bimanual PDDL domain
(DESIGN §5.7.2, §5.7.4, §5.7.9).

Layers
  world layer     what a skill requires of / changes in the object world (from the schema's variant
                  hypotheses, refined so that planning is closed)
  contract layer  what the executor requires of the robot: which hand, hand occupancy, reach; with the
                  executor profile "pi05" also the home-pose funnel `at_home` and the `retract` action
  axioms          hand_free, accessible — derived, never learned as effects
  invariants      checked in Python (`invariant_violations`); every action preserves them (tests)

Provenance of every literal
  declared   in the PDDL; from the skill card / operator schema / physical common sense
  assumed    in the PDDL; a closure choice the schema leaves open (e.g. `insert` releases the hand) —
             first to revise when data disagree
  candidate  NOT in the PDDL; a hypothesis for data or intervention to confirm (sidecar only)
Learning may confirm, refine or refute any of them; removing or rewriting a declared / assumed literal
goes through the gate (§8). `compare_learned` lines a learned knowledge base (e.g. the MVP's kb_v0)
up against this prior and classifies every difference.

Run `python -m swm.prior_domain` to regenerate docs/pddl/prior-v0.1-*.
"""
from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass, field
from itertools import product
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from .operator_schema import SCHEMA_VERSION, SKILLS
from .pddl import PddlDomain, domain_from_rules, ruleset_of
from .predicates import seed_registry
from .rules import Rule, RuleSet
from .state import Atom, SymbolicState

PRIOR_VERSION = "prior-domain-v0.1"
PROFILES = ("generic", "pi05")
DECLARED, ASSUMED, CANDIDATE = "declared", "assumed", "candidate"

TYPES = {"hand": "object", "thing": "object", "item": "thing", "fixture": "thing", "material": "object"}

PRED_TYPES: Dict[str, List[str]] = {
    "in_hand": ["hand", "item"], "hand_free": ["hand"], "in_reach": ["hand", "thing"],
    "on": ["item", "thing"], "in": ["item", "thing"], "hanging": ["item", "thing"],
    "inserted": ["item", "thing"], "screwed": ["item", "thing"],
    "open": ["thing"], "closed": ["thing"], "openable": ["thing"], "accessible": ["thing"],
    "graspable": ["item"], "surface": ["thing"], "containable": ["thing"], "hook": ["thing"],
    "flexible": ["item"], "cutting_tool": ["item"], "pressable": ["thing"], "turnable": ["thing"],
    "mates": ["item", "thing"], "controls": ["thing", "thing"], "device_on": ["thing"],
    "contains": ["thing", "material"], "folded": ["item"], "cut": ["item"], "capped": ["thing"],
    "can_place": ["item", "thing"],
}

AXIOMS = [
    "(:derived (hand_free ?h - hand) (not (exists (?x - item) (in_hand ?h ?x))))",
    "(:derived (capped ?c - thing) (exists (?x - item) (or (screwed ?x ?c) (inserted ?x ?c))))",
    "(:derived (accessible ?c - thing) (and (or (not (openable ?c)) (open ?c)) (not (capped ?c))))",
]
DERIVED = ("hand_free", "capped", "accessible")

# docs/state-model.md §9.3 / docs/state-model-item10.md, behind SWM_STATE_MODEL=1 (default 0: the domain is unchanged):
# open / closed / device_on aligned with LIBERO's checker (half open = neither), strict goal predicates, regions
# apart from supports (at), and "can x go in" as accessible_for(c, x) = not capped and (not openable or (open and
# fits_open(x, c))) — open_enough at the planning level: opened to the end, and x fits (a static geometric fact).
SM_PRED_TYPES: Dict[str, List[str]] = {
    "closed_strict": ["thing"], "device_off": ["thing"], "device_off_strict": ["thing"], "at": ["item", "thing"],
    "region": ["thing"], "region_of": ["thing", "thing"], "fits_open": ["item", "thing"],
    "accessible_for": ["thing", "item"], "centered": ["item", "thing"], "at_any": ["item"],
    "located": ["item"], "anomaly": ["item"], "in_sweep": ["item", "thing"],
}
SM_AXIOMS = [
    "(:derived (accessible_for ?c - thing ?x - item) (and (not (capped ?c)) "
    "(or (not (openable ?c)) (and (open ?c) (fits_open ?x ?c)))))",
    "(:derived (at_any ?x - item) (exists (?r - thing) (at ?x ?r)))",
    "(:derived (located ?x - item) (or (exists (?s - thing) (on ?x ?s)) (exists (?s - thing) (in ?x ?s)) "
    "(exists (?s - thing) (hanging ?x ?s)) (exists (?r - thing) (at ?x ?r)) (exists (?h - hand) (in_hand ?h ?x))))",
]
SM_DERIVED = ("accessible_for", "at_any", "located")
LOCATED_BY = ("on", "in", "hanging", "at")


def state_model_default() -> bool:
    return os.environ.get("SWM_STATE_MODEL", "0") == "1"


@dataclass
class Invented:
    """A predicate proposed by self-repair (DESIGN §8.2, §10.8) when a failure depends on a *third* object:
    e.g. in LIBERO's own layout the bowl cannot be picked from the table while the top drawer is open (the open
    drawer is in the palm's way), although the cheese can. Written as a general rule plus learned facts:

        rel(y, x1..xk)        learned static fact: "y, when (not) pred, blocks the action on x1..xk"
        derived(x1..xk)  :=   ∃y  rel(y, x1..xk) ∧ pred(y)        (when_true; else ¬pred(y))
        action pre       +=   ¬derived(?x1..?xk)

    The rule stays general; which object blocks which is a fact, so another layout only adds facts."""
    derived: str
    rel: str
    pred: str
    when_true: bool
    ctx_types: List[str]                 # argument types of the third-party fact pred(y0..)
    var_types: List[str]                 # the action's non-hand parameters it is about
    note: str = ""
    guard: str = ""                      # optional (item, ctx) predicate required for the rule to fire (e.g. in_sweep)

    def axiom(self) -> str:
        vs = " ".join(f"?v{i} - {t}" for i, t in enumerate(self.var_types))
        args = " ".join(f"?v{i}" for i in range(len(self.var_types)))
        ys = " ".join(f"?y{i} - {t}" for i, t in enumerate(self.ctx_types))
        yv = " ".join(f"?y{i}" for i in range(len(self.ctx_types)))
        cond = f"({self.pred} {yv})" if self.when_true else f"(not ({self.pred} {yv}))"
        g = f" ({self.guard} ?v0 ?y0)" if self.guard else ""
        return f"(:derived ({self.derived} {vs}) (exists ({ys}) (and ({self.rel} {yv} {args}) {cond}{g})))"

    def to_json(self) -> dict:
        return {"derived": self.derived, "rel": self.rel, "pred": self.pred, "when_true": self.when_true,
                "ctx_types": list(self.ctx_types), "var_types": list(self.var_types), "axiom": self.axiom(),
                "note": self.note, "guard": self.guard}

# where an item can be; at most one of these holds per item (invariant)
LOCATION_PREDS = ("on", "in", "hanging", "inserted", "screwed")

# cost by the schema's reversibility label (prefer reversible actions; DESIGN §5.7.6 uses -log p later)
COST = {"reversible": 1, "conditional": 2, "irreversible": 5}

# skills whose execution by pi05 needs the arm in the home-pose funnel (MVP 2026-12-03: only `open` was
# observed to fail from a non-home pose; the rest is to be measured with the skill-following matrix)
PI05_FUNNEL = ("open",)


@dataclass(frozen=True)
class Lit:
    lit: Tuple[str, ...]
    status: str = DECLARED
    source: str = "schema"      # schema | contract | physics | refined | mvp
    note: str = ""

    def to_json(self) -> dict:
        d = {"lit": list(self.lit), "status": self.status, "source": self.source}
        if self.note:
            d["note"] = self.note
        return d


def L(*lit: str, s: str = DECLARED, src: str = "schema", note: str = "") -> Lit:
    return Lit(tuple(lit), s, src, note)


@dataclass
class Act:
    name: str
    skill: str
    params: List[Tuple[str, str]]
    pre: List[Lit]
    add: List[Lit] = field(default_factory=list)
    delete: List[Lit] = field(default_factory=list)
    candidates: List[Lit] = field(default_factory=list)   # not in the PDDL
    note: str = ""

    def rule(self) -> Rule:
        return Rule(self.name, [p for p, _ in self.params], [list(l.lit) for l in self.pre],
                    [list(l.lit) for l in self.add], [list(l.lit) for l in self.delete],
                    [t for _, t in self.params])

    def to_json(self) -> dict:
        return {"name": self.name, "skill": self.skill, "params": [list(p) for p in self.params],
                "pre": [l.to_json() for l in self.pre], "add": [l.to_json() for l in self.add],
                "del": [l.to_json() for l in self.delete],
                "candidates": [l.to_json() for l in self.candidates], "note": self.note}


H, H2 = ("?h", "hand"), ("?h2", "hand")
REACH = lambda v, s=DECLARED: L("in_reach", "?h", v, s=s, src="contract")
FREE = lambda s=DECLARED, src="schema", note="": L("hand_free", "?h", s=s, src=src, note=note)


def _actions(sm: bool = False) -> List[Act]:
    A: List[Act] = []
    ACC = (lambda c, x, **kw: L("accessible_for", c, x, **kw)) if sm else (lambda c, x, **kw: L("accessible", c, **kw))
    # ---------------------------------------------------------------- A1 grasp / place
    for rel, sname, extra_pre, cands, note in (
        ("on", "on", [], [L("clear", "?x", s=CANDIDATE, note="上面没压东西；算子模式列为候选前提，待干预确认")], "来源是支撑面"),
        ("in", "in", [ACC("?s", "?x", s=ASSUMED, src="physics",
                          note="算子模式列为候选（可开合容器需先打开）；物理常识：关着的抽屉里拿不到")], [], "来源是容器"),
        ("hanging", "hanging", [], [], "来源是挂点（技能库：从钩上取下记 Pick）"),
    ):
        A.append(Act(f"pick_{sname}", "pick", [H, ("?x", "item"), ("?s", "thing")],
                     [FREE(), L(rel, "?x", "?s"), L("graspable", "?x"), REACH("?x")] + extra_pre,
                     [L("in_hand", "?h", "?x")], [L(rel, "?x", "?s")], cands, note))
    if sm:   # an item resting in a named region is picked with pick_at (which also clears at); pick_on clears centered
        for a in A:
            if a.name == "pick_on":
                a.pre.append(L("not", "at_any", "?x", src="refined", note="区域里的物品用 pick_at 拿起（同时删掉 at）"))
            if a.name in ("pick_on", "pick_in"):
                a.delete.append(L("centered", "?x", "?s", src="refined"))
        A.append(Act("pick_at", "pick", [H, ("?x", "item"), ("?r", "thing"), ("?s", "thing")],
                     [FREE(), L("at", "?x", "?r"), L("region_of", "?r", "?s", src="physics"), L("on", "?x", "?s"),
                      L("graspable", "?x"), REACH("?x")],
                     [L("in_hand", "?h", "?x")], [L("at", "?x", "?r"), L("on", "?x", "?s"), L("centered", "?x", "?s")],
                     [], "从命名区域里拿起：删掉 at、on 和 centered（设计稿 §4.0）"))
        # the state model leaves an item's place undecided at a boundary or while it slides (a cheese box on the
        # rack's bars); the planner reads undecided as false, so with no known place no pick_* applied and the item
        # could never be picked again (B2: 68 no-plan states). The skill only needs the item's pose.
        A.append(Act("pick_any", "pick", [H, ("?x", "item")],
                     [FREE(), L("not", "located", "?x", src="refined", note="位置原子都未定：没有已知的位置可删"),
                      L("not", "anomaly", "?x", src="refined", note="异常物体退出规划（设计稿 §4.7）"),
                      L("graspable", "?x"), REACH("?x")],
                     [L("in_hand", "?h", "?x")], [], [], "位置未定的物品也能拿起（技能只用物品的位姿）"))
    FITS = L("can_place", "?x", "?d", s=ASSUMED, src="physics",
             note="放得下：由几何层给出（RoboSpatial compatibility），规划期内视为静态、不计占用")
    if not sm:
        A.append(Act("place_on", "place", [H, ("?x", "item"), ("?d", "thing")],
                     [L("in_hand", "?h", "?x"), L("surface", "?d", src="physics"), FITS, REACH("?d")],
                     [L("on", "?x", "?d")], [L("in_hand", "?h", "?x")], [], "目标是支撑面"))
        A.append(Act("place_in", "place", [H, ("?x", "item"), ("?d", "thing")],
                     [L("in_hand", "?h", "?x"), L("containable", "?d", src="physics"),
                      ACC("?d", "?x", note="可开合容器须打开：LIBERO / 厨房用例已由干预确认"), FITS, REACH("?d")],
                     [L("in", "?x", "?d")], [L("in_hand", "?h", "?x")], [], "目标是容器"))
    else:    # STRIPS has no conditional effects: split by the target's type. Onto / into an item (plate, bowl) the
        # skill also centres x (LIBERO's On / In into a bowl need it); onto / into a fixture there is no centre.
        CEN = L("centered", "?x", "?d", s=ASSUMED, src="refined",
                note="放到物品（盘子、碗）中央：LIBERO 的 On 要求水平偏差 < 3 cm；观测判假时重新放")
        for suffix, dtype, cen in (("", "fixture", []), ("_item", "item", [CEN])):
            A.append(Act(f"place_on{suffix}", "place", [H, ("?x", "item"), ("?d", dtype)],
                         [L("in_hand", "?h", "?x"), L("surface", "?d", src="physics"), FITS, REACH("?d")],
                         [L("on", "?x", "?d")] + cen, [L("in_hand", "?h", "?x")], [], "目标是支撑面"))
            A.append(Act(f"place_in{suffix}", "place", [H, ("?x", "item"), ("?d", dtype)],
                         [L("in_hand", "?h", "?x"), L("containable", "?d", src="physics"),
                          ACC("?d", "?x", note="可开合容器须打开：LIBERO / 厨房用例已由干预确认"), FITS, REACH("?d")],
                         [L("in", "?x", "?d")] + cen, [L("in_hand", "?h", "?x")], [], "目标是容器"))
    if sm:   # a named region (e.g. in front of the stove) is not a support: put x on the region's support, inside it
        A.append(Act("place_at", "place", [H, ("?x", "item"), ("?r", "thing"), ("?s", "thing")],
                     [L("in_hand", "?h", "?x"), L("region", "?r", src="physics"), L("region_of", "?r", "?s", src="physics"),
                      L("can_place", "?x", "?r", s=ASSUMED, src="physics"), REACH("?r")],
                     [L("at", "?x", "?r"), L("on", "?x", "?s")], [L("in_hand", "?h", "?x")], [],
                     "目标是命名区域：区域谓词 at 与支撑谓词 on 分开（设计稿 §4.0、§9.3）"))
    A.append(Act("hang", "hang", [H, ("?x", "item"), ("?d", "thing")],
                 [L("in_hand", "?h", "?x"), L("hook", "?d", src="physics"), REACH("?d")],
                 [L("hanging", "?x", "?d")], [L("in_hand", "?h", "?x")]))
    # ---------------------------------------------------------------- D handover
    A.append(Act("handover", "handover", [H, H2, ("?x", "item")],
                 [L("in_hand", "?h", "?x"), L("hand_free", "?h2")],
                 [L("in_hand", "?h2", "?x")], [L("in_hand", "?h", "?x")], [], "两只手轨都记 Handover"))
    # ---------------------------------------------------------------- A3 open / close
    if sm:   # half open counts as neither: open what is not open, close what is not closed by LIBERO's strict rule
        A.append(Act("open", "open", [H, ("?x", "thing")],
                     [FREE(note="厨房用例已由干预确认为必要（单手）"), L("not", "open", "?x"),
                      L("openable", "?x", src="physics"), REACH("?x")],
                     [L("open", "?x")], [L("closed", "?x"), L("closed_strict", "?x")],
                     [L("unlocked", "?x", s=CANDIDATE, note="锁定状态是常见隐藏变量；词表中尚无该谓词")]))
        A.append(Act("close", "close", [H, ("?x", "thing")],
                     [FREE(), L("not", "closed_strict", "?x"), L("openable", "?x", src="physics"), REACH("?x")],
                     [L("closed", "?x"), L("closed_strict", "?x")], [L("open", "?x")], [],
                     "推到接触为止（几何线：q ≥ 0.0015），满足 LIBERO 的严格 q > 0"))
    else:
        A.append(Act("open", "open", [H, ("?x", "thing")],
                     [FREE(note="厨房用例已由干预确认为必要（单手）"), L("closed", "?x"), L("openable", "?x", src="physics"),
                      REACH("?x")],
                     [L("open", "?x")], [L("closed", "?x")],
                     [L("unlocked", "?x", s=CANDIDATE, note="锁定状态是常见隐藏变量；词表中尚无该谓词")]))
        A.append(Act("close", "close", [H, ("?x", "thing")],
                     [FREE(), L("open", "?x"), REACH("?x")], [L("closed", "?x")], [L("open", "?x")]))
    # ---------------------------------------------------------------- A4 insertion / rotation
    for name, rel, inv_note in (("insert", "inserted", "插入后是否松手因任务而异"),
                                ("screw", "screwed", "算子模式只写了 screwed 的增删；手的占用为闭合所需的选择")):
        hand_s = ASSUMED
        A.append(Act(name, name, [H, ("?x", "item"), ("?y", "thing")],
                     [L("in_hand", "?h", "?x", s=hand_s if name == "screw" else DECLARED,
                        src="refined" if name == "screw" else "schema"),
                      L("mates", "?x", "?y", src="physics"), REACH("?y")],
                     [L(rel, "?x", "?y")], [L("in_hand", "?h", "?x", s=hand_s, src="refined", note=inv_note)],
                     [L("stabilizing", "?h2", "?y", s=CANDIDATE,
                        note="另一只手扶住配合件（双手协作）；需要 ?h2 参数，待数据确认")] if name == "screw" else []))
    for name, rel in (("remove", "inserted"), ("unscrew", "screwed")):
        A.append(Act(name, name, [H, ("?x", "item"), ("?y", "thing")],
                     [L(rel, "?x", "?y"), FREE(s=ASSUMED if name == "unscrew" else DECLARED,
                                               src="refined" if name == "unscrew" else "schema"),
                      L("graspable", "?x", src="physics"), REACH("?x")],
                     [L("in_hand", "?h", "?x", s=ASSUMED if name == "unscrew" else DECLARED,
                        src="refined" if name == "unscrew" else "schema",
                        note="拧下时 ?x 进入手中（算子模式：段尾查询 in_hand）" if name == "unscrew" else "")],
                     [L(rel, "?x", "?y")]))
    # ---------------------------------------------------------------- A5 press / A2 rotate (device toggles)
    for skill, aff in (("press", "pressable"), ("rotate", "turnable")):
        for onoff in ("on", "off"):
            pre = [L("controls", "?b", "?dev"), L(aff, "?b", src="physics"),
                   FREE(s=ASSUMED, src="refined", note="按 / 拧部件时该手不持物"), REACH("?b")]
            if sm:   # a knob reset at q = 0 is not off by LIBERO's strict q < 0: turning it off is still to do
                pre.append(L("not", "device_on", "?dev") if onoff == "on" else L("not", "device_off_strict", "?dev"))
            else:
                pre.append(L("not", "device_on", "?dev") if onoff == "on" else L("device_on", "?dev"))
            eff = [L("device_on", "?dev", src="schema", note="远程效果：经 controls 关联")]
            offs = [L("device_off", "?dev", src="schema"), L("device_off_strict", "?dev", src="schema")] if sm else []
            A.append(Act(f"{skill}_{onoff}", skill, [H, ("?b", "thing"), ("?dev", "thing")], pre,
                         eff if onoff == "on" else offs, offs if onoff == "on" else eff, [],
                         "开↔关的翻转拆成两个 STRIPS 动作；controls 可先作一对多假设，交互后确认"))
    # ---------------------------------------------------------------- A9 material transfer
    A.append(Act("pour", "pour", [H, ("?c", "item"), ("?d", "thing"), ("?m", "material")],
                 [L("in_hand", "?h", "?c"), L("contains", "?c", "?m"),
                  L("accessible", "?c", src="physics", note="源容器开着、没盖着（2026-12-03 首次规划发现的漏洞）"),
                  L("containable", "?d", src="physics"), L("accessible", "?d", src="physics"), REACH("?d")],
                 [L("contains", "?d", "?m")], [], [],
                 "源容器是否倒空取决于量（连续属性）：不预设删除 contains(?c,?m)"))
    # ---------------------------------------------------------------- A8 flexible
    A.append(Act("fold", "fold", [H, ("?x", "item")],
                 [L("not", "folded", "?x"), L("flexible", "?x", src="physics"),
                  FREE(s=ASSUMED, src="refined"), REACH("?x")],
                 [L("folded", "?x")], [],
                 [L("hand_free", "?h2", s=CANDIDATE, note="双手折叠；需要 ?h2 参数，待数据确认")]))
    A.append(Act("unfold", "unfold", [H, ("?x", "item")],
                 [L("folded", "?x"), L("flexible", "?x", src="physics"), FREE(s=ASSUMED, src="refined"), REACH("?x")],
                 [], [L("folded", "?x")]))
    # ---------------------------------------------------------------- B1 separation
    A.append(Act("cut", "cut", [H, ("?x", "item"), ("?t", "item")],
                 [L("in_hand", "?h", "?t"), L("cutting_tool", "?t", src="physics"), L("not", "cut", "?x"),
                  REACH("?x")],
                 [L("cut", "?x")], [],
                 [L("stabilizing", "?h2", "?x", s=CANDIDATE, note="另一只手扶住（技能库：扶的手记 Stabilize）")]))
    return A


EXCLUDED = {
    "throw": "落点不确定（非确定效果）：需要 FOND / 观测；规划中不使用",
    "push": "只改变派生方位关系（left_of / front_of），没有离散效果：需几何层（PDDLStream）",
    "pull": "同 push；滑动开合（抽屉）按技能库归入 open / close",
}
EXCLUDED_VARIANTS = {"rotate": "在手里转个角度：朝向是连续属性，不进入离散效果"}

INVARIANTS = [
    "每只手至多握一件物品；每件物品至多在一只手里",
    "每件物品至多处于一个位置：in_hand / on / in / hanging / inserted / screwed 之一",
    "可开合物体 open 与 closed 恰有一个为真；不可开合物体两者都为假",
    "静态谓词不被任何动作改变",
    "关系不指向自身（on(x,x) 等）",
]


def _not3(v: Optional[bool]) -> Optional[bool]:
    return None if v is None else (not v)


def _or3(vs: Sequence[Optional[bool]]) -> Optional[bool]:
    return True if True in vs else (None if None in vs else False)


def _and3(vs: Sequence[Optional[bool]]) -> Optional[bool]:
    return False if False in vs else (None if None in vs else True)


class PriorDomain:
    """The declared prior domain for one executor profile."""

    def __init__(self, profile: str = "generic", state_model: Optional[bool] = None):
        if profile not in PROFILES:
            raise ValueError(f"profile must be one of {PROFILES}")
        self.profile = profile
        self.sm = state_model_default() if state_model is None else bool(state_model)
        self.actions = _actions(self.sm)
        if profile == "pi05":
            self._add_pi05_contract()
        self.reversible = {s["id"]: s["reversible"] for s in SKILLS}
        self.invented: List[Invented] = []                 # predicates proposed by self-repair (§8.2)
        self.learned_facts: set = set()                    # static facts learned by interaction (their `rel`)

    def derived_names(self) -> Tuple[str, ...]:
        return DERIVED + (SM_DERIVED if self.sm else ()) + tuple(i.derived for i in self.invented)

    # ---- executor contract ------------------------------------------------------------------
    def _add_pi05_contract(self) -> None:
        for a in self.actions:
            hands = [p for p, t in a.params if t == "hand"]
            moving = hands if a.skill == "handover" else hands[:1]
            for h in moving:
                a.delete.append(L("at_home", h, s=ASSUMED, src="mvp", note="执行技能后手臂离开入口位姿"))
            if a.skill in PI05_FUNNEL:
                a.pre.append(L("at_home", "?h", src="mvp",
                               note="MVP：pi05 在非初始位姿下开抽屉失败；回退后恢复 0%→60%"))
        self.actions.append(Act("retract", "retract", [H], [L("not", "at_home", "?h", src="mvp")],
                                [L("at_home", "?h", src="mvp")], [], [],
                                "回退到入口位姿（纯本体控制，不经 pi05）"))

    def invalidate(self) -> None:
        """Call after editing `actions` (e.g. a repair patch): drops cached groundings."""
        self.__dict__.pop("_ground_cache", None)

    # ---- views --------------------------------------------------------------------------------
    def rules(self) -> List[Rule]:
        return [a.rule() for a in self.actions]

    def action(self, name: str) -> Act:
        return next(a for a in self.actions if a.name == name)

    def cost(self, a: Act) -> int:
        return 1 if a.skill == "retract" else COST[self.reversible[a.skill]]

    def pddl(self) -> PddlDomain:
        preds = {p: t for p, t in PRED_TYPES.items()}
        if self.sm:
            preds.update(SM_PRED_TYPES)
        if self.profile == "pi05":
            preds["at_home"] = ["hand"]
        for i in self.invented:
            preds[i.rel] = list(i.ctx_types) + list(i.var_types)
            preds[i.derived] = list(i.var_types)
        for f in self.learned_facts:                       # learned static facts outside an invented relation
            preds.setdefault(f[0], ["object"] * (len(f) - 1))
        return domain_from_rules(f"swm-prior-v0-1-{self.profile}", self.rules(),
                                 axioms=AXIOMS + (SM_AXIOMS if self.sm else []) + [i.axiom() for i in self.invented],
                                 costs={a.name: self.cost(a) for a in self.actions},
                                 type_parents=dict(TYPES), predicate_types=preds, keep_names=True)

    def is_a(self, t: str, u: str) -> bool:
        while True:
            if t == u:
                return True
            if t not in TYPES or TYPES[t] == t:
                return False
            t = TYPES[t]

    def ruleset(self, objects: Dict[str, str]) -> RuleSet:
        return ruleset_of(self.pddl(), objects)

    # ---- derived predicates (3-valued, mirrors AXIOMS) ---------------------------------------
    def derive(self, state: SymbolicState, objects: Dict[str, str]) -> SymbolicState:
        names = self.derived_names()
        rel = {a for a in state.relations if a[0] not in names} | self.learned_facts
        unk = {a for a in state.unknown if a[0] not in names}
        base = SymbolicState(frozenset(rel), frozenset(unk))
        items = [o for o, t in objects.items() if self.is_a(t, "item")]
        for h in (o for o, t in objects.items() if t == "hand"):
            vals = [base.value(("in_hand", h, x)) for x in items]
            v = False if True in vals else (None if None in vals else True)
            self._put(rel, unk, ("hand_free", h), v)
        for c in (o for o, t in objects.items() if self.is_a(t, "thing")):
            capped = _or3([base.value((r, x, c)) for r in ("screwed", "inserted") for x in items if x != c])
            self._put(rel, unk, ("capped", c), capped)
            opened = _or3([_not3(base.value(("openable", c))), base.value(("open", c))])
            self._put(rel, unk, ("accessible", c), _and3([opened, _not3(capped)]))
            if self.sm:
                if c in items:
                    self._put(rel, unk, ("at_any", c), _or3([base.value(("at", c, r)) for r in objects if r != c]))
                    self._put(rel, unk, ("located", c), _or3(
                        [base.value((p, c, s)) for p in LOCATED_BY for s in objects if s != c] +
                        [base.value(("in_hand", h, c)) for h, t in objects.items() if t == "hand"]))
                for x in items:
                    if x != c:
                        fits = _or3([_not3(base.value(("openable", c))),
                                     _and3([base.value(("open", c)), base.value(("fits_open", x, c))])])
                        self._put(rel, unk, ("accessible_for", c, x), _and3([fits, _not3(capped)]))
        for inv in self.invented:                          # ∃ys rel(ys, xs) ∧ (¬)pred(ys), 3-valued
            k = len(inv.ctx_types)
            by_xs: Dict[tuple, list] = {}
            for f in self.learned_facts:
                if f[0] == inv.rel:
                    v = base.value((inv.pred, *f[1:1 + k]))
                    v = v if inv.when_true else _not3(v)
                    if inv.guard:
                        v = _and3([v, base.value((inv.guard, f[1 + k], f[1]))])
                    by_xs.setdefault(tuple(f[1 + k:]), []).append(v)
            for xs, vals in by_xs.items():
                self._put(rel, unk, (inv.derived, *xs), _or3(vals))
        return SymbolicState(frozenset(rel), frozenset(unk))

    @staticmethod
    def _put(rel: set, unk: set, atom: Atom, v: Optional[bool]) -> None:
        if v is True:
            rel.add(atom)
        elif v is None:
            unk.add(atom)

    # ---- execution in Python (for validation / random walks) ----------------------------------
    def groundings(self, a: Act, objects: Dict[str, str]) -> Iterable[Tuple[str, ...]]:
        pools = [[o for o, t in sorted(objects.items()) if self.is_a(t, pt)] for _, pt in a.params]
        for args in product(*pools):
            if len(set(args)) == len(args):
                yield args

    def static_groundings(self, state: SymbolicState, objects: Dict[str, str]) -> List[Tuple[Act, Rule, tuple]]:
        """Groundings whose static preconditions hold. Statics never change (invariant), so this is
        computed once per scene and cached — the instantiation-time pruning of DESIGN §5.7.3."""
        static = seed_registry().names("static")
        st = frozenset(a for a in state.relations if a[0] in static)
        key = (tuple(sorted(objects.items())), st)
        cache = self.__dict__.setdefault("_ground_cache", {})
        if key not in cache:
            out = []
            for a in self.actions:
                r = a.rule()
                spre = [l for l in r.pre if l[0] in static]
                for args in self.groundings(a, objects):
                    env = dict(zip(r.params, args))
                    if all(tuple(env.get(t, t) for t in l) in st for l in spre):
                        out.append((a, r, args))
            cache.clear()
            cache[key] = out
        return cache[key]

    def applicable(self, state: SymbolicState, objects: Dict[str, str]) -> List[Tuple[str, Tuple[str, ...]]]:
        s = self.derive(state, objects)
        return [(a.name, args) for a, r, args in self.static_groundings(s, objects) if not r.violated_pre(s, args)]

    def step(self, state: SymbolicState, action: str, args: Sequence[str],
             objects: Dict[str, str]) -> Optional[SymbolicState]:
        s = self.derive(state, objects)
        nxt = self.action(action).rule().apply(s, args)
        return None if nxt is None else self.derive(nxt, objects)

    def validate(self, init: SymbolicState, plan: Sequence[Tuple[str, Sequence[str]]], goal: Sequence[Atom],
                 objects: Dict[str, str], neg_goal: Sequence[Atom] = ()) -> Tuple[bool, str]:
        s = self.derive(init, objects)
        for i, (a, args) in enumerate(plan):
            r = self.action(a).rule()
            bad = r.violated_pre(s, args)
            if bad:
                return False, f"step {i}: {a}{tuple(args)} violates {bad}"
            s = self.derive(r.apply(s, args), objects)
        miss = [g for g in goal if not s.holds(g)] + [("not",) + tuple(g) for g in neg_goal if s.holds(g)]
        return (not miss), ("ok" if not miss else f"goal not reached: {miss}")

    def relaxed_achievable(self, lit: Sequence[str], state: SymbolicState, objects: Dict[str, str]) -> bool:
        """Optimistic (delete-relaxed) check that a ground literal can be made true from `state`.
        Negative and derived preconditions are ignored, so False is a proof of unreachability and
        True is only a hint. Derived literals are unfolded through the axioms (mirrors `derive`)."""
        static = set(seed_registry().names("static"))
        reach, deletable = set(state.relations), set()
        ground = [(r, args) for _, r, args in self.static_groundings(state, objects)]
        changed = True
        while changed:
            changed = False
            for r, args in ground:
                pres = [a for pos, a in r.ground_pre(args) if pos and a[0] not in DERIVED + SM_DERIVED]
                if all(a in reach for a in pres):
                    for a in r.ground_add(args):
                        if a not in reach:
                            reach.add(a)
                            changed = True
                    deletable.update(r.ground_del(args))
        neg = lit[0] == "not"
        atom = tuple(lit[1:]) if neg else tuple(lit)
        items = [o for o, t in objects.items() if self.is_a(t, "item")]
        can_true = lambda a: a in reach
        can_false = lambda a: a not in state.relations or a in deletable
        p, args = atom[0], atom[1:]
        if p == "hand_free":
            hs = [("in_hand", args[0], x) for x in items]
            return any(can_true(a) for a in hs) if neg else all(can_false(a) for a in hs)
        if p == "capped":
            cs = [(r, x, args[0]) for r in ("screwed", "inserted") for x in items]
            return all(can_false(a) for a in cs) if neg else any(can_true(a) for a in cs)
        if p == "accessible":
            c = args[0]
            capped_t = self.relaxed_achievable(("capped", c), state, objects)
            if neg:
                return (("openable", c) in state.relations and can_false(("open", c))) or capped_t
            return (("openable", c) not in state.relations or can_true(("open", c))) and \
                self.relaxed_achievable(("not", "capped", c), state, objects)
        if p == "accessible_for":
            c, x = args
            capped_t = self.relaxed_achievable(("capped", c), state, objects)
            fits = ("fits_open", x, c) in state.relations
            if neg:
                return (("openable", c) in state.relations and (can_false(("open", c)) or not fits)) or capped_t
            return (("openable", c) not in state.relations or (can_true(("open", c)) and fits)) and \
                self.relaxed_achievable(("not", "capped", c), state, objects)
        if p in static or p in ("region", "region_of", "fits_open"):
            return (atom not in state.relations) if neg else (atom in state.relations)
        return can_false(atom) if neg else can_true(atom)

    # ---- invariants ----------------------------------------------------------------------------
    def invariant_violations(self, state: SymbolicState, objects: Dict[str, str]) -> List[str]:
        R = state.relations
        bad = []
        held: Dict[str, List[str]] = {}
        where: Dict[str, List[Atom]] = {}
        for a in R:
            if a[0] == "in_hand":
                held.setdefault(a[1], []).append(a[2])
                where.setdefault(a[2], []).append(a)
            elif a[0] in LOCATION_PREDS:
                where.setdefault(a[1], []).append(a)
            if len(a) == 3 and a[1] == a[2]:
                bad.append(f"self relation {a}")
        bad += [f"hand {h} holds {xs}" for h, xs in held.items() if len(xs) > 1]
        bad += [f"item {x} in several places {sorted(ls)}" for x, ls in where.items() if len(ls) > 1]
        for o, t in objects.items():
            if not self.is_a(t, "thing"):
                continue
            n = (("open", o) in R) + (("closed", o) in R)
            if ("openable", o) in R and (n > 1 if self.sm else n != 1):     # state model: half open = neither
                bad.append(f"openable {o}: open/closed count {n}")
            if ("openable", o) not in R and n:
                bad.append(f"non-openable {o} has open/closed")
        return bad

    # ---- sidecar ----------------------------------------------------------------------------------
    def provenance(self) -> dict:
        covered = sorted({a.skill for a in self.actions} - {"retract"})
        return {"version": PRIOR_VERSION, "schema": SCHEMA_VERSION, "profile": self.profile,
                "types": TYPES, "axioms": AXIOMS, "invariants": INVARIANTS,
                "costs": {a.name: self.cost(a) for a in self.actions},
                "skills_covered": covered, "skills_excluded": EXCLUDED, "variants_excluded": EXCLUDED_VARIANTS,
                "actions": [a.to_json() for a in self.actions]}


def check_registry(prior: PriorDomain) -> List[str]:
    """Every literal (incl. candidates) uses a registered predicate with the right arity, except the
    candidate predicates the vocabulary does not have yet (reported separately)."""
    reg = seed_registry()
    errs = []
    for a in prior.actions:
        for l in a.pre + a.add + a.delete + a.candidates:
            atom = l.lit[1:] if l.lit[0] == "not" else l.lit
            e = reg.check_atom(atom)
            if e and not (l.status == CANDIDATE and atom[0] not in reg):
                errs.append(f"{a.name}: {l.lit}: {e}")
    return errs


def missing_vocabulary(prior: PriorDomain) -> List[str]:
    reg = seed_registry()
    return sorted({(l.lit[1:] if l.lit[0] == "not" else l.lit)[0] for a in prior.actions for l in a.candidates
                   if (l.lit[1:] if l.lit[0] == "not" else l.lit)[0] not in reg})


# =============================================================================== learned KB comparison

# learned (single-arm) action -> (prior action, learned param -> prior role)
LEARNED_ACTION_MAP = {
    "open": ("open", {"?0": "?x"}),
    "close": ("close", {"?0": "?x"}),
    "pick": ("pick_on", {"?0": "?x", "?1": "?s"}),
    "place_in": ("place_in", {"?0": "?x", "?1": "?d"}),
    "place_on": ("place_on", {"?0": "?x", "?1": "?d"}),
}
# single-arm predicates -> bimanual (the acting hand ?h); MVP's handempty / holding came from the right
# gripper signal, so mapping them to the acting hand assumes the right hand acted
LEARNED_PRED_MAP = {"holding": ("in_hand", "?h"), "handempty": ("hand_free", "?h"), "reachable": ("in_reach", "?h")}

VERDICT_DOC = {
    "agree": "两边一致（世界层）；但学习侧只有成功样本，必要性未经检验",
    "agree_derived": "学到的效果落在先验的派生谓词上，与公理一致；该文字今后不再作为效果学习",
    "agree_axiom": "学到的 open(?d) 正是先验 accessible(?d) 在可开合类型上的展开",
    "static_mismatch": "静态 / 类型先验的差异（两边都是声明，不是数据）：对齐类型先验表即可",
    "prior_only_untested": "先验有、数据词表里没有该谓词：这批数据无法检验",
    "prior_only_refuted": "先验有、数据词表里有、但学习结果没有：真实冲突，进入门控",
    "learned_only": "学习结果有、先验没有：候选新增，进入门控",
}
GATE = {"prior_only_refuted", "learned_only"}


def _map_lit(lit: Sequence[str], pmap: Dict[str, str]) -> Tuple[str, ...]:
    neg = lit[0] == "not"
    atom = list(lit[1:] if neg else lit)
    head, args = atom[0], [pmap.get(a, a) for a in atom[1:]]
    if head in LEARNED_PRED_MAP:
        head, hand = LEARNED_PRED_MAP[head]
        args = [hand] + args
    out = (head, *args)
    return ("not",) + out if neg else out


def compare_learned(kb: dict, prior: Optional[PriorDomain] = None) -> dict:
    """Line a learned KB (swm-kb-v0.1 JSON, e.g. kb_v0_real_agibot.json) up against the prior."""
    prior = prior or PriorDomain("generic")
    reg = seed_registry()
    learned_vocab = {p["name"] for p in kb.get("predicate_registry", [])}
    vocab_mapped = {LEARNED_PRED_MAP.get(p, (p,))[0] for p in learned_vocab}
    type_aff = kb.get("static_affordances", {})
    rows, coverage = [], []
    for r in kb["rules"]:
        if r["name"] not in LEARNED_ACTION_MAP:
            rows.append({"learned": r["name"], "prior": None, "part": "action", "lit": None,
                         "verdict": "learned_only", "note": "先验中没有对应动作"})
            continue
        pname, pmap = LEARNED_ACTION_MAP[r["name"]]
        act = prior.action(pname)
        ptypes = dict(zip([pmap.get(p, p) for p in r["params"]], r.get("param_types") or []))
        stats = {tuple(s["lit"]): s for s in r.get("pre_stats", [])}
        coverage.append({"learned": f"{r['name']}({', '.join(r.get('param_types') or [])})", "prior": pname,
                         "n_success": r.get("n_success"), "n_fail": r.get("n_fail")})
        for part, learned_lits, prior_lits in (("pre", r["pre"], act.pre), ("add", r["add"], act.add),
                                               ("del", r["del"], act.delete)):
            mapped = {}
            for l in learned_lits:
                mapped[_map_lit(l, pmap)] = l
            plits = {l.lit: l for l in prior_lits if l.lit[0] != "at_home" and l.lit[-1:] != ("?h2",)}
            for ml, orig in mapped.items():
                head = ml[1] if ml[0] == "not" else ml[0]
                st = stats.get(tuple(orig)) if part == "pre" else None  # kb_v0 keeps statistics for preconditions only
                sup = (f"{st['count']} (U:{st['unknown']}, F:{st['false']})" if st else "")
                row = {"learned": r["name"], "prior": pname, "part": part, "lit": list(ml),
                       "learned_lit": list(orig), "support": sup}
                if ml in plits:
                    row["verdict"] = "agree" if reg.kind_of(head) != "static" else "static_match"
                    row["prior_status"] = plits[ml].status
                elif reg.kind_of(head) == "derived" and part != "pre":
                    row["verdict"] = "agree_derived"
                elif head == "open" and ("accessible", *ml[1:]) in plits and \
                        "openable" in _affordances(ptypes.get(ml[1]), type_aff):
                    row["verdict"] = "agree_axiom"
                    row["prior_status"] = plits[("accessible", *ml[1:])].status
                elif reg.kind_of(head) == "static":
                    row["verdict"] = "static_mismatch"
                    by = implied_by(prior, act, ml)
                    row["note"] = (f"被先验前提 {_fmt(by)} 蕴含（所有产生它的动作都要求该静态文字），冗余"
                                   if by else "学习侧的静态文字来自 MVP 的类型先验表，不是数据")
                else:
                    row["verdict"] = "learned_only"
                rows.append(row)
            for pl, plit in plits.items():
                if pl in mapped:
                    continue
                head = pl[1] if pl[0] == "not" else pl[0]
                if pl[0] == "accessible" and any(m[:1] == ("open",) and m[1:] == pl[1:] for m in mapped):
                    continue
                if part != "pre" and reg.kind_of(head) == "derived":
                    continue
                row = {"learned": r["name"], "prior": pname, "part": part, "lit": list(pl),
                       "prior_status": plit.status, "source": plit.source}
                if reg.kind_of(head) == "static":
                    row["verdict"] = "static_mismatch"
                elif head not in vocab_mapped and reg.kind_of(head) != "derived":
                    row["verdict"] = "prior_only_untested"
                elif reg.kind_of(head) == "derived":
                    row["verdict"] = "prior_only_untested"
                    row["note"] = ("公理派生：数据侧未计算该公理" if head in DERIVED
                                   else "几何派生：数据侧没有几何层，未计算")
                else:
                    row["verdict"] = "prior_only_refuted"
                rows.append(row)
    learned_names = {LEARNED_ACTION_MAP[r["name"]][0] for r in kb["rules"] if r["name"] in LEARNED_ACTION_MAP}
    untested = [a.name for a in prior.actions if a.name not in learned_names]
    counts: Dict[str, int] = {}
    for row in rows:
        counts[row["verdict"]] = counts.get(row["verdict"], 0) + 1
    return {"kb_id": kb.get("kb_id"), "prior": PRIOR_VERSION, "profile": prior.profile, "rows": rows,
            "coverage": coverage, "prior_actions_without_data": untested, "counts": counts,
            "gate": [row for row in rows if row["verdict"] in GATE],
            "all_n_fail_zero": all((r.get("n_fail") or 0) == 0 for r in kb["rules"])}


def _fmt(l: Sequence[str]) -> str:
    return "¬" + _fmt(l[1:]) if l[0] == "not" else f"{l[0]}({', '.join(l[1:])})"


def implied_by(prior: PriorDomain, act: Act, lit: Sequence[str]) -> Optional[Tuple[str, ...]]:
    """Is the static literal `lit` (e.g. graspable(?x)) implied by another precondition Q of `act`
    through Q's achievers? True when every prior action that adds Q's predicate either requires
    `lit` on the corresponding variable or requires Q itself on it (preservation, e.g. handover).
    Assumes the initial state satisfies the same (true of any state produced by the prior)."""
    if lit[0] == "not" or len(lit) != 2:
        return None
    v = lit[1]
    for q in (l.lit for l in act.pre):
        if q[0] == "not" or v not in q[1:] or q[0] == lit[0]:
            continue
        i = q.index(v)
        adders = [(b, a) for b in prior.actions for a in (l.lit for l in b.add) if a[0] == q[0]]
        if not adders:
            continue
        ok = True
        for b, a in adders:
            u = a[i]
            pre = {l.lit for l in b.pre}
            if (lit[0], u) in pre:
                continue
            if any(x[0] == q[0] and len(x) == len(q) and x[i] == u for x in pre):
                continue
            ok = False
            break
        if ok:
            return tuple(q)
    return None


def _affordances(t: Optional[str], type_aff: Dict[str, List[str]]) -> List[str]:
    # MVP type-prior table lacks `openable`; drawers are openable by definition
    out = list(type_aff.get(t or "", []))
    if t in ("drawer", "cabinet", "door", "box", "fridge", "microwave"):
        out.append("openable")
    return out


def comparison_markdown(cmp: dict) -> str:
    lit = lambda l: "" if l is None else ("¬" + lit(l[1:]) if l[0] == "not" else f"{l[0]}({', '.join(l[1:])})")
    out = [f"# {cmp['kb_id']} 对照 先验领域 v0.1（{cmp['profile']}）", "",
           "由 `python -m swm.prior_domain` 生成。学习侧的单手谓词已映射为双臂版：`holding(x)` → `in_hand(?h, x)`，"
           "`handempty()` → `hand_free(?h)`，`reachable(x)` → `in_reach(?h, x)`（?h = 执行手；MVP 取的是右夹爪信号）。", "",
           "## 判定说明", "", "| 判定 | 含义 | 条数 |", "|---|---|---|"]
    for v, doc in VERDICT_DOC.items():
        out.append(f"| `{v}` | {doc} | {cmp['counts'].get(v, 0)} |")
    if cmp["counts"].get("static_match"):
        out.append(f"| `static_match` | 静态文字两边一致 | {cmp['counts']['static_match']} |")
    out += ["", "## 逐条对照", "", "学习支持度 = 成功样本中该前提为真的次数（U = 未知，F = 为假）；kb_v0 只给前提记了统计。", "",
            "| 学习算子 | 先验动作 | 部分 | 文字 | 学习支持度 | 先验状态 | 判定 | 说明 |",
            "|---|---|---|---|---|---|---|---|"]
    for r in cmp["rows"]:
        out.append(f"| {r['learned']} | {r['prior'] or '—'} | {r['part']} | {lit(r['lit'])} | {r.get('support', '')} "
                   f"| {r.get('prior_status', '')} | `{r['verdict']}` | {r.get('note', '')} |")
    out += ["", "## 进入门控的条目", ""]
    out += [f"- {r['learned']} → {r['prior']}：{r['part']} {lit(r['lit'])}（`{r['verdict']}`）" for r in cmp["gate"]] or ["- 无"]
    out += ["", "## 证据等级与覆盖", ""]
    for c in cmp["coverage"]:
        out.append(f"- {c['learned']} → `{c['prior']}`：成功 {c['n_success']}，失败 {c['n_fail']}")
    if cmp["all_n_fail_zero"]:
        out.append("- **所有学习算子的失败样本数都是 0**：一致的前提只是上界候选，必要性要靠失败或单条件干预样本确认（§5.3、§9）。")
    out.append(f"- 先验中**没有任何数据覆盖**的动作（{len(cmp['prior_actions_without_data'])} 个）："
               + "、".join(f"`{a}`" for a in cmp["prior_actions_without_data"]))
    return "\n".join(out) + "\n"


# =============================================================================== example + export

def example_problem() -> Tuple[Dict[str, str], SymbolicState, List[Atom]]:
    """A long, multi-skill tidy-up task: 'put the bowl in the drawer and close it, fill the cup with the
    water in the bottle and cap the bottle again, fold the towel, hang the mug, and turn the stove on'."""
    objects = {"left": "hand", "right": "hand",
               "bowl": "item", "cup": "item", "bottle": "item", "cap": "item", "towel": "item", "mug": "item",
               "table": "fixture", "drawer": "fixture", "hook": "fixture", "knob": "fixture", "stove": "fixture",
               "water": "material"}
    things = [o for o, t in objects.items() if t in ("item", "fixture")]
    init = {("on", x, "table") for x in ("bowl", "cup", "bottle", "towel", "mug")}
    init |= {("screwed", "cap", "bottle"), ("contains", "bottle", "water"), ("closed", "drawer"),
             ("openable", "drawer"), ("containable", "drawer"), ("containable", "cup"), ("containable", "bottle"),
             ("surface", "table"), ("hook", "hook"), ("flexible", "towel"), ("mates", "cap", "bottle"),
             ("turnable", "knob"), ("controls", "knob", "stove")}
    init |= {("graspable", x) for x in ("bowl", "cup", "bottle", "cap", "towel", "mug")}
    init |= {("in_reach", h, x) for h in ("left", "right") for x in things}
    init |= {("can_place", x, "table") for x in ("bowl", "cup", "bottle", "cap", "towel", "mug")}
    init |= {("can_place", x, "drawer") for x in ("bowl", "cup", "cap", "towel", "mug")}
    goal = [("in", "bowl", "drawer"), ("closed", "drawer"), ("contains", "cup", "water"),
            ("screwed", "cap", "bottle"), ("folded", "towel"), ("hanging", "mug", "hook"), ("device_on", "stove")]
    return objects, SymbolicState(frozenset(init)), goal


def export(outdir: str = "docs/pddl", kb_path: str = "data/external/kb_v0_real_agibot.json") -> None:
    from .pddl import write_domain, write_problem
    os.makedirs(outdir, exist_ok=True)
    for prof in PROFILES:
        P = PriorDomain(prof)
        open(os.path.join(outdir, f"prior-v0.1-{prof}-domain.pddl"), "w").write(write_domain(P.pddl()))
        with open(os.path.join(outdir, f"prior-v0.1-{prof}-provenance.json"), "w") as f:
            json.dump(P.provenance(), f, ensure_ascii=False, indent=1)
    P = PriorDomain("generic")
    objs, init, goal = example_problem()
    prob = write_problem(P.pddl(), "tidy-up", objs, init, goal)
    open(os.path.join(outdir, "prior-v0.1-example-tidy.pddl"), "w").write(prob)
    if os.path.exists(kb_path):
        cmp = compare_learned(json.load(open(kb_path)), P)
        open(os.path.join(outdir, "kb_v0-vs-prior-v0.1.md"), "w").write(comparison_markdown(cmp))
        print("comparison:", cmp["counts"])
    try:
        from .pddl import fast_downward, write_domain as wd
        res = fast_downward(wd(P.pddl()), prob, alias="lama-first")
        ok = P.validate(init, res.plan or [], goal, objs)
        print(f"example: {len(res.plan) if res.plan else None} steps, expanded {res.expanded}, "
              f"{res.seconds:.2f}s, valid={ok}")
        for a, args in res.plan or []:
            print("  ", a, *args)
    except RuntimeError as e:
        print("Fast Downward unavailable:", e)


if __name__ == "__main__":  # pragma: no cover
    export(*sys.argv[1:])
