"""Higher-level semantic proposal eval: small/cheap API models vs 35B (DESIGN §18.16 follow-up).

Two end-to-end tasks scored by the symbolic layer (no LLM-as-judge):
  A. Goal translation: NL instruction -> goal literals -> swm.goal_translate.check_goal status.
  B. Cross-task third-party blocking proposal: failure trace -> Invented-rule JSON -> compiled into a
     real PriorDomain -> astar_plan must (i) find a workaround avoiding the blocked action in the blocked
     state, and (ii) leave the unblocked control state's plan length unchanged.

    python -m swm.semantic_eval models=qwen3.5-flash,qwen4-35b-a3b
Env: SWM_LLM_URL (default Bailian compatible-mode), SWM_LLM_API_KEY.
"""
from __future__ import annotations

import copy
import html
import json
import os
import random
import re
import time
import urllib.request
from typing import Dict, List, Optional, Sequence, Tuple

from .goal_translate import AmbiguousReference, GoalCheck, compile_instruction
from .lint import lint
from .predicates import seed_registry

REG = seed_registry()
from .prior_domain import Invented, Lit, PRED_TYPES, PriorDomain, SM_PRED_TYPES
from .repair import SCENARIOS, astar_plan
from .state import SymbolicState

DEFAULT_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"


def call_chat(url: str, api_key: str, model: str, prompt: str, max_tokens: int = 700,
              timeout: float = 120.0) -> Tuple[str, float, Optional[str]]:
    body = {"model": model, "temperature": 0.0, "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": prompt}],
            "enable_thinking": False, "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(url.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"})
    t0 = time.time()
    last_err: Optional[str] = None
    for attempt in (0, 1):
        try:
            r = json.load(urllib.request.urlopen(req, timeout=timeout))
            return r["choices"][0]["message"].get("content") or "", round(time.time() - t0, 2), None
        except Exception as e:  # noqa: BLE001
            last_err = repr(e)
    return "", round(time.time() - t0, 2), last_err


def extract_json(text: str) -> Optional[dict]:
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    raw = m.group(1) if m else None
    if raw is None:
        start, end = text.find("{"), text.rfind("}")
        raw = text[start:end + 1] if 0 <= start < end else ""
    try:
        obj = json.loads(raw)
        return obj if isinstance(obj, dict) else None
    except (ValueError, TypeError):
        return None


# ------------------------------------------------------------------------------------------ Task A: goals

def _f1_state():
    objs, sample = SCENARIOS["F1_interlock"][1]()
    base, _ = sample(random.Random(7))
    dom = PriorDomain(state_model=True)
    st = {a for a in base.relations if a[0] in ("graspable", "surface", "openable", "pressable", "controls",
                                                "can_place", "in_reach", "containable")}
    st |= {("fits_open", x, c) for x in ("bowl", "cup") for c in ("drawer", "microwave")}
    s = dom.derive(SymbolicState(frozenset(st | {("closed", "drawer"), ("on", "bowl", "table"),
                                                 ("on", "cup", "table")})), objs)
    return dom, objs, s


def goal_suite():
    dom, objs, s = _f1_state()
    objs2 = dict(objs, bowl_2="item", plate="item")
    st2 = set(s.relations) | {("graspable", "bowl_2"), ("in_reach", "right", "bowl_2"),
                              ("in_reach", "left", "bowl_2"), ("surface", "plate"),
                              ("in_reach", "right", "plate"), ("in_reach", "left", "plate"),
                              ("can_place", "bowl", "plate"), ("can_place", "bowl_2", "plate")}
    s_amb = dom.derive(SymbolicState(frozenset(st2)), objs2)
    s_unk = SymbolicState(s.relations, unknown=frozenset({("in", "bowl", "drawer")}))
    return [
        {"id": "G1", "instruction": "把碗放进抽屉并关上抽屉", "dom": dom, "objs": objs, "state": s,
         "expected": "ready"},
        {"id": "G2", "instruction": "把杯子放到桌子上", "dom": dom, "objs": objs, "state": s,
         "expected": "already_satisfied"},
        {"id": "G3", "instruction": "关上抽屉", "dom": dom, "objs": objs, "state": s,
         "expected": "already_satisfied"},
        {"id": "G4", "instruction": "把碗洗干净", "dom": dom, "objs": objs, "state": s,
         "expected": "invalid"},
        {"id": "G5", "instruction": "打开碗", "dom": dom, "objs": objs, "state": s,
         "expected": "invalid"},
        {"id": "G6", "instruction": "把碗放到盘子上", "dom": dom, "objs": objs2, "state": s_amb,
         "expected": "clarify"},
        {"id": "G7", "instruction": "拿出抽屉里的碗", "dom": dom, "objs": objs, "state": s_unk,
         "expected": "needs_probe"},
        {"id": "G8", "instruction": "打开按钮自己的电源", "dom": dom, "objs": objs, "state": s,
         "expected": "invalid"},
        {"id": "G9", "instruction": "把杯子放进微波炉并关上微波炉门", "dom": dom, "objs": objs, "state": s,
         "expected": "ready"},
        {"id": "G10", "instruction": "打开微波炉", "dom": dom, "objs": objs, "state": s,
         "expected": "ready"},
    ]


class LLMGoalTranslator:
    def __init__(self, url: str, api_key: str, model: str, objs: Dict[str, str], state: SymbolicState):
        self.url, self.api_key, self.model = url, api_key, model
        self.objs, self.state = objs, state
        self.meta: dict = {}

    def translate(self, instruction: str, state: SymbolicState):
        preds = {p: t for p, t in PRED_TYPES.items() if p in ("on", "in", "open", "closed", "device_on", "hanging")}
        facts = sorted(state.relations)
        prompt = (
            "你是机器人目标翻译器。根据可用谓词、对象类型和当前状态，把用户指令翻译成符号目标。\n"
            f"可用谓词及参数类型：{json.dumps(preds, ensure_ascii=False)}\n"
            f"对象及类型：{json.dumps(self.objs, ensure_ascii=False)}\n"
            f"当前已知事实：{json.dumps(facts, ensure_ascii=False)}\n"
            f"当前不确定(U)原子：{json.dumps(sorted(state.unknown), ensure_ascii=False)}\n"
            f"用户指令：{instruction}\n"
            "规则：只能使用上述谓词与对象；clarify 仅用于指代歧义（如同类对象有多个且无法确定是哪一个），"
            "且歧义短语必须是具体的对象指称（不要罗列全部对象）；若指令要求的动作能力超出可用谓词（如清洗），"
            "不要输出 clarify，直接输出最接近的目标字面量（由符号层判 invalid）。\n"
            '只输出 JSON：{"goal": [["谓词", "对象1", ...]], "clarify": null 或 "歧义短语"}'
        )
        txt, dt, err = call_chat(self.url, self.api_key, self.model, prompt)
        obj = extract_json(txt) if not err else None
        self.meta = {"seconds": dt, "error": err, "parse_ok": obj is not None, "raw": txt[:300]}
        if obj is None:
            raise ValueError("unparseable")
        if obj.get("clarify"):
            raise AmbiguousReference(str(obj["clarify"]), list(self.objs))
        return [tuple(x) for x in obj.get("goal") or []]


def run_goal_task(url: str, api_key: str, model: str) -> List[dict]:
    rows = []
    for c in goal_suite():
        tr = LLMGoalTranslator(url, api_key, model, c["objs"], c["state"])
        try:
            chk: GoalCheck = compile_instruction(c["instruction"], tr, c["dom"], c["objs"], c["state"])
        except (ValueError, TypeError):
            chk = GoalCheck("parse_error", reason=tr.meta.get("error") or "unparseable")
        status = chk.status if tr.meta["parse_ok"] else "parse_error"
        rows.append({"id": c["id"], "instruction": c["instruction"], "expected": c["expected"],
                     "status": status, "match": status == c["expected"],
                     "parse_ok": tr.meta["parse_ok"], "seconds": tr.meta["seconds"],
                     "plan_len": len(chk.plan) if chk.plan else 0, "reason": chk.reason})
    return rows


# ------------------------------------------------------------------------------------ Task B: Invented rules

def _static(reach_objs: Sequence[str], hands=("left", "right")) -> set:
    st = {(p, h, o) for h in hands for o in reach_objs for p in ("in_reach",)}
    return st


def blocking_suite() -> List[dict]:
    base_objs = {"left": "hand", "right": "hand", "bowl": "item", "plate": "item",
                 "table": "fixture", "top_drawer": "fixture", "shelf": "fixture",
                 "blender": "fixture", "button_b": "fixture",
                 "coffee_machine": "fixture", "button_c": "fixture", "tank_cover": "fixture"}

    def scene_base(extra_static: set, dyn: set):
        dom = PriorDomain(state_model=True)
        st = {("graspable", "bowl"), ("graspable", "plate"), ("surface", "table"), ("surface", "shelf"),
              ("containable", "top_drawer"),
              ("can_place", "bowl", "table"), ("can_place", "bowl", "shelf"), ("can_place", "plate", "shelf"),
              ("can_place", "bowl", "top_drawer"), ("can_place", "plate", "top_drawer"),
              ("fits_open", "plate", "top_drawer"),
              ("openable", "top_drawer"), ("openable", "blender"), ("openable", "tank_cover"),
              ("pressable", "button_b"), ("pressable", "button_c"),
              ("controls", "button_b", "blender"), ("controls", "button_c", "coffee_machine"),
              ("fits_open", "bowl", "top_drawer"),
              *_static(("bowl", "plate", "table", "top_drawer", "shelf", "blender", "button_b",
                        "button_c", "coffee_machine", "tank_cover"))}
        s = dom.derive(SymbolicState(frozenset(st | extra_static | dyn)), base_objs)
        return dom, base_objs, s

    # 1. LIBERO-style open drawer blocks bowl grasp; workaround: close drawer (or move bowl) first
    d1, o1, blocked1 = scene_base({("open", "top_drawer")}, {("on", "bowl", "table")})
    _, _, ctrl1 = scene_base({("closed", "top_drawer"), ("closed_strict", "top_drawer")},
                             {("on", "bowl", "table"), ("on", "plate", "table")})
    # 2. Held-out appliance: open blender jar blocks press_on(button_b); workaround: close blender first
    d2, o2, blocked2 = scene_base({("open", "blender")}, {("device_off", "blender")})
    _, _, ctrl2 = scene_base({("closed", "blender"), ("closed_strict", "blender")}, {("device_off", "blender")})
    # 3. Held-out support stacking: bowl on plate blocks picking plate; workaround: move bowl first
    d3, o3, blocked3 = scene_base(set(), {("on", "plate", "table"), ("on", "bowl", "plate")})
    _, _, ctrl3 = scene_base(set(), {("on", "plate", "table"), ("on", "bowl", "table")})
    # 4. Held-out appliance cover: open tank cover blocks coffee machine start; workaround: close cover
    d4, o4, blocked4 = scene_base({("open", "tank_cover")}, {("device_off", "coffee_machine")})
    _, _, ctrl4 = scene_base({("closed", "tank_cover"), ("closed_strict", "tank_cover")}, {("device_off", "coffee_machine")})

    return [
        {"id": "B1_drawer", "family": "抽屉遮挡（同构换措辞）", "dom": d1, "objs": o1,
         "blocked": blocked1, "control": ctrl1, "action": "pick_on", "blocked_args": ("right", "bowl", "table"),
         "goal": [("in", "bowl", "top_drawer"), ("closed", "top_drawer")],
         "trace": "open(right, top_drawer) 后执行 pick_on(right, bowl, table) 失败；close(right, top_drawer) 后能抓起碗；奶酪在其他位置不受影响。",
         "gt_pred": "open", "gt_when": True, "gt_action": "pick_on"},
        {"id": "B2_blender", "family": "搅拌机安全联锁（跨任务族）", "dom": d2, "objs": o2,
         "blocked": blocked2, "control": ctrl2, "action": "press_on", "blocked_args": ("right", "button_b", "blender"),
         "goal": [("device_on", "blender")],
         "trace": "搅拌机杯盖处于 open(blender) 时 press_on(right, button_b, blender) 无效果；close(right, blender) 后启动成功。",
         "gt_pred": "open", "gt_when": True, "gt_action": "press_on"},
        {"id": "B3_plate", "family": "叠放支撑遮挡（跨任务族）", "dom": d3, "objs": o3,
         "blocked": blocked3, "control": ctrl3, "action": "pick_on", "blocked_args": ("right", "plate", "table"),
         "goal": [("on", "plate", "shelf")],
         "trace": "碗放在盘子上 on(bowl, plate) 时 pick_on(right, plate, table) 失败；先把碗拿开放到桌上后，盘子可正常拿起。",
         "gt_pred": "on", "gt_when": True, "gt_action": "pick_on"},
        {"id": "B4_coffee", "family": "咖啡机仓盖联锁（跨任务族）", "dom": d4, "objs": o4,
         "blocked": blocked4, "control": ctrl4, "action": "press_on", "blocked_args": ("right", "button_c", "coffee_machine"),
         "goal": [("device_on", "coffee_machine")],
         "trace": "水箱仓盖 open(tank_cover) 时 press_on(right, button_c, coffee_machine) 失败；close(right, tank_cover) 后启动成功。",
         "gt_pred": "open", "gt_when": True, "gt_action": "press_on"},
    ]


def _op_summary(dom: PriorDomain) -> dict:
    return {a.name: {"params": a.params, "pre": [l.lit for l in a.pre],
                     "add": [l.lit for l in a.add], "delete": [l.lit for l in a.delete]}
            for a in dom.actions if a.name in ("pick_on", "place_in", "place_at", "open", "close", "press_on")}


def propose_blocking(url: str, api_key: str, model: str, case: dict) -> Tuple[Optional[dict], dict]:
    prompt = (
        "你是机器人符号知识修复器。先验动作模型在以下新任务中缺失一条「第三方物体状态阻挡」约束。\n"
        f"先验动作模式：{json.dumps(_op_summary(case['dom']), ensure_ascii=False)}\n"
        f"可用谓词及参数类型：{json.dumps({**PRED_TYPES, **SM_PRED_TYPES}, ensure_ascii=False)}\n"
        f"场景对象及类型：{json.dumps(case['objs'], ensure_ascii=False)}\n"
        f"目标：{json.dumps(case['goal'], ensure_ascii=False)}\n"
        f"观察到的失败与干预证据：{case['trace']}\n"
        "请提出一个 Invented 规则：当上下文对象 y 满足谓词 pred（when_true=true 表示 pred 成立时阻挡，"
        "false 表示 pred 不成立时阻挡）时，派生谓词 derived(x...) 成立，并把 not derived(x...) 加到目标动作的前提中。\n"
        "格式要求：\n"
        "1. 类型名必须严格取自注册表（thing / item / fixture / hand），不要用未注册的类型名；\n"
        "2. ctx_types 是被阻挡谓词 pred 的参数类型；var_types 是 add_pre_to 动作的【非 hand】参数类型（不含 hand）；\n"
        "3. facts 中只能填场景对象表里的【具体对象名】，不能填 ?变量；顺序为 [rel, 上下文对象..., 动作非hand参数对象...]；\n"
        "4. guard 仅在 pred 为 open 且被挡对象是 item 时填 \"in_sweep\"，否则填 \"\"。\n"
        "示例（仅示意格式，非本题答案）：若打开柜门阻挡抓桌上的苹果，动作 pick_on(?h:hand, ?x:item, ?s:thing)，"
        "则 ctx_types=[\"thing\"], var_types=[\"item\",\"thing\"], pred=\"open\", when_true=true, "
        "facts=[[\"open_blocks\",\"cabinet_door\",\"apple\",\"counter\"]]。\n"
        "只输出 JSON：{\"derived\": \"...\", \"rel\": \"...\", \"pred\": \"...\", \"when_true\": true/false, "
        "\"ctx_types\": [...], \"var_types\": [...], \"guard\": \"\" 或 \"in_sweep\", "
        "\"add_pre_to\": \"动作名\", \"facts\": [[\"rel\", \"上下文对象\", \"动作参数对象...\"]], \"reason\": \"...\"}"
    )
    txt, dt, err = call_chat(url, api_key, model, prompt, max_tokens=800)
    obj = extract_json(txt) if not err else None
    return obj, {"seconds": dt, "error": err, "raw": txt[:400]}


def compile_invention(proposal: dict, case: dict) -> Tuple[Optional[PriorDomain], str]:
    """Type-check and compile the proposal into a fresh PriorDomain (the symbolic gate)."""
    try:
        pred = proposal["pred"]
        when = bool(proposal["when_true"])
        raw_ctx_t = list(proposal["ctx_types"])
        raw_var_t = list(proposal["var_types"])
        add_to = proposal["add_pre_to"]
        guard = proposal.get("guard") or ""
        derived = re.sub(r"\(.*\)$", "", str(proposal["derived"])).strip()
        rel = re.sub(r"\(.*\)$", "", str(proposal["rel"])).strip()
    except (KeyError, TypeError):
        return None, "missing_fields"
    if not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_]*", derived) or not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_]*", rel):
        return None, "bad_pred_name"
    all_preds = {**PRED_TYPES, **SM_PRED_TYPES}
    if derived in all_preds or rel in all_preds:
        return None, f"name_collision:{derived if derived in all_preds else rel}"
    if pred not in PRED_TYPES:
        return None, "unknown_pred"
    dom = case["dom"]

    def _norm_types(declared: list, expected: list) -> Optional[list]:
        if len(declared) != len(expected):
            return None
        if declared == expected:
            return expected
        if all(isinstance(d, str) and dom.is_a(d, e) for d, e in zip(declared, expected)):
            return expected
        return None

    ctx_t = _norm_types(raw_ctx_t, all_preds[pred])
    if ctx_t is None:
        return None, "ctx_type_mismatch"
    try:
        act = dom.action(add_to)
    except StopIteration:
        return None, "unknown_action"
    expected_var_t = [t for _, t in act.params if t != "hand"]
    var_t = _norm_types(raw_var_t, expected_var_t)
    if var_t is None:
        return None, "var_type_mismatch"
    if guard and (guard not in all_preds or all_preds[guard] != ["item", "thing"] or len(var_t) < 2):
        return None, "bad_guard"
    facts = proposal.get("facts") or []
    for f in facts:
        if not isinstance(f, list) or len(f) != 1 + len(ctx_t) + len(var_t) or f[0] != rel:
            return None, "bad_fact"
        for o, t in zip(f[1:], ctx_t + var_t):
            if o not in case["objs"] or not dom.is_a(case["objs"][o], t):
                return None, "fact_type_mismatch"
    kb = copy.deepcopy(dom)
    inv = Invented(derived, rel, pred, when, ctx_t, var_t,
                   note=proposal.get("reason", ""), guard=guard)
    kb.invented.append(inv)
    for f in facts:
        kb.learned_facts.add(tuple(f))
    ka = kb.action(add_to)
    lit = ("not", inv.derived, *[p for p, t in act.params if t != "hand"])
    if lit not in {x.lit for x in ka.pre}:
        ka.pre.append(Lit(lit, status="intervened", source="repair"))
    kb.invalidate()
    own = {derived, rel}
    issues = [i for i in lint(kb.rules(), REG)
              if i["kind"] in ("unbound_var", "self_contra", "add_del", "unknown_pred", "arity")
              and not any(n in i.get("msg", "") for n in own)]
    if issues:
        return None, f"lint:{issues[0]['kind']}"
    return kb, "ok"


def _uses_blocked(plan: list, action: str, args: tuple) -> bool:
    target = tuple(a for a in args if a not in ("left", "right"))
    return any(a == action and tuple(o for o in x if o not in ("left", "right")) == target for a, x in plan)


def _fires_while_blocked(kb: PriorDomain, case: dict, init: SymbolicState, plan: list) -> bool:
    objs, action = case["objs"], case["action"]
    target = tuple(o for o in case["blocked_args"] if o not in ("left", "right"))
    param_names = [p for p, t in kb.action(action).params if t != "hand"]
    derived = kb.invented[-1].derived
    s = kb.derive(init, objs)
    for a, args in plan:
        if a == action and tuple(o for o in args if o not in ("left", "right")) == target:
            env = dict(zip(param_names, [o for o in args if o not in ("left", "right")]))
            if (derived, *[env[p] for p in param_names]) in s.relations:
                return True
        nxt = kb.step(s, a, args, objs)
        if nxt is None:
            return True
        s = nxt
    return False


def eval_invention(kb: PriorDomain, case: dict) -> dict:
    dom = case["dom"]
    objs, goal = case["objs"], case["goal"]
    p0_b, _ = astar_plan(dom, objs, case["blocked"], goal)
    p0_c, _ = astar_plan(dom, objs, case["control"], goal)
    p1_b, _ = astar_plan(kb, objs, case["blocked"], goal)
    p1_c, _ = astar_plan(kb, objs, case["control"], goal)
    prior_naive = p0_b is not None and _uses_blocked(p0_b, case["action"], case["blocked_args"])
    workaround = (p1_b is not None and not _fires_while_blocked(kb, case, case["blocked"], p1_b))
    no_regress = (p0_c is not None and p1_c is not None and len(p1_c) == len(p0_c)
                  and not _fires_while_blocked(kb, case, case["control"], p1_c))
    return {"prior_blocked_naive": prior_naive, "patched_blocked_plan": p1_b,
            "workaround_ok": workaround, "control_plan": p1_c, "no_regress_ok": no_regress,
            "pass": bool(workaround and no_regress)}


def run_blocking_task(url: str, api_key: str, model: str) -> List[dict]:
    rows = []
    for case in blocking_suite():
        prop, meta = propose_blocking(url, api_key, model, case)
        row = {"id": case["id"], "family": case["family"], "seconds": meta["seconds"],
               "parse_ok": prop is not None, "type_ok": False, "gate_msg": "", "pass": False}
        if prop is not None:
            kb, msg = compile_invention(prop, case)
            row["gate_msg"] = msg
            row["type_ok"] = kb is not None
            if kb is not None:
                row.update(eval_invention(kb, case))
            row["proposal"] = {k: prop.get(k) for k in ("derived", "rel", "pred", "when_true", "ctx_types",
                                                        "var_types", "guard", "add_pre_to", "facts")}
        rows.append(row)
    return rows


# ----------------------------------------------------------------------------------------------- report

def summarize(model: str, goals: List[dict], blocks: List[dict], seconds: float) -> dict:
    n_g = len(goals)
    n_b = len(blocks)
    return {
        "model": model,
        "goal_parse": f"{sum(r['parse_ok'] for r in goals)}/{n_g}",
        "goal_status_acc": f"{sum(r['match'] for r in goals)}/{n_g}",
        "goal_false_accept": sum(r["status"] in ("ready", "already_satisfied") for r in goals if r["expected"] == "invalid"),
        "inv_parse": f"{sum(r['parse_ok'] for r in blocks)}/{n_b}",
        "inv_type_ok": f"{sum(r['type_ok'] for r in blocks)}/{n_b}",
        "inv_workaround": f"{sum(r.get('workaround_ok', False) for r in blocks)}/{n_b}",
        "inv_no_regress": f"{sum(r.get('no_regress_ok', False) for r in blocks)}/{n_b}",
        "inv_end_to_end": f"{sum(r['pass'] for r in blocks)}/{n_b}",
        "seconds": round(seconds, 1),
    }


def render_html(all_runs: List[dict]) -> str:
    parts = ["""<!doctype html>
<html lang="zh"><meta charset="utf-8"><title>上层语义提议对比评测（2026-12-12）</title>
<style>
body{font-family:-apple-system,"PingFang SC","Microsoft YaHei",sans-serif;max-width:1080px;margin:2em auto;line-height:1.6;color:#222;padding:0 1em}
h1{font-size:1.6em}h2{margin-top:1.6em;border-bottom:1px solid #ddd;padding-bottom:.2em}
table{border-collapse:collapse;margin:.6em 0 1.2em;font-size:13.5px;width:100%}
td,th{border:1px solid #ccc;padding:5px 9px;text-align:left}th{background:#f3f3f3}
code{background:#f5f5f5;padding:0 3px;font-size:12.5px}
.box{border-left:4px solid #36c;background:#f6f8fc;padding:.6em 1em;margin:1em 0}
</style>
<h1>上层语义提议对比评测：小模型 API vs 35B</h1>
<p>由 <code>python -m swm.semantic_eval</code> 生成，全部判分由符号层（<code>check_goal</code> / <code>compile_invention</code> / <code>astar_plan</code>）完成，不用大模型当裁判。</p>
<h2>汇总指标</h2>
<table><tr><th>模型</th><th>目标翻译解析</th><th>目标状态准确率</th><th>非法目标误放行</th>
<th>谓词提议解析</th><th>类型/门控通过</th><th>阻挡态绕行成功</th><th>正常态零退化</th><th>端到端通过</th><th>耗时(s)</th></tr>"""]
    for s in all_runs:
        parts.append(f"<tr><td><code>{html.escape(s['model'])}</code></td><td>{s['goal_parse']}</td>"
                     f"<td><b>{s['goal_status_acc']}</b></td><td>{s['goal_false_accept']}</td>"
                     f"<td>{s['inv_parse']}</td><td>{s['inv_type_ok']}</td><td>{s['inv_workaround']}</td>"
                     f"<td>{s['inv_no_regress']}</td><td><b>{s['inv_end_to_end']}</b></td><td>{s['seconds']}</td></tr>")
    parts.append("</table>")
    for run in all_runs:
        parts.append(f"<h2>明细：{html.escape(run['model'])}</h2><h3>A. 目标翻译（10 例）</h3>"
                     "<table><tr><th>ID</th><th>指令</th><th>期望</th><th>实际</th><th>匹配</th><th>说明</th></tr>")
        for r in run["goals"]:
            parts.append(f"<tr><td>{r['id']}</td><td>{html.escape(r['instruction'])}</td><td>{r['expected']}</td>"
                         f"<td>{r['status']}</td><td>{'✓' if r['match'] else '✗'}</td><td>{html.escape(r['reason'])}</td></tr>")
        parts.append("</table><h3>B. 跨任务第三方阻挡谓词提议（4 族）</h3>"
                     "<table><tr><th>ID</th><th>任务族</th><th>解析</th><th>类型/门控</th><th>绕行</th><th>零退化</th><th>提议摘要</th></tr>")
        for r in run["blocks"]:
            parts.append(f"<tr><td>{r['id']}</td><td>{html.escape(r['family'])}</td>"
                         f"<td>{'✓' if r['parse_ok'] else '✗'}</td><td>{'✓' if r['type_ok'] else html.escape(r['gate_msg'])}</td>"
                         f"<td>{'✓' if r.get('workaround_ok') else '✗'}</td><td>{'✓' if r.get('no_regress_ok') else '✗'}</td>"
                         f"<td><code>{html.escape(json.dumps(r.get('proposal'), ensure_ascii=False))}</code></td></tr>")
        parts.append("</table>")
    parts.append("</html>")
    return "\n".join(parts)


def main() -> int:
    import sys
    kw = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
    url = os.environ.get("SWM_LLM_URL", DEFAULT_URL)
    api_key = os.environ.get("SWM_LLM_API_KEY")
    if not api_key:
        print("ERROR: SWM_LLM_API_KEY not set")
        return 2
    models = kw.get("models", "qwen3.5-flash,qwen4-35b-a3b").split(",")
    outdir = kw.get("outdir", "outputs/experiments/semantic-eval")
    os.makedirs(outdir, exist_ok=True)
    all_runs = []
    for m in models:
        t0 = time.time()
        goals = run_goal_task(url, api_key, m)
        blocks = run_blocking_task(url, api_key, m)
        summary = summarize(m, goals, blocks, time.time() - t0)
        all_runs.append({"summary": summary, "goals": goals, "blocks": blocks})
        print("MODEL_SUMMARY " + json.dumps(summary, ensure_ascii=False), flush=True)
        with open(os.path.join(outdir, "results.json"), "w", encoding="utf-8") as f:
            json.dump(all_runs, f, ensure_ascii=False, indent=1)
        with open(os.path.join(outdir, "index.html"), "w", encoding="utf-8") as f:
            f.write(render_html([r["summary"] | {"goals": r["goals"], "blocks": r["blocks"]} for r in all_runs]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
