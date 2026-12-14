"""Focused 35B higher-level semantic probe: analogical transfer, side-effect explanation, macro induction.

    python -m swm.semantic_probe35b model=qwen4-35b-a3b
Outputs: outputs/experiments/semantic-eval/probe35b.json
"""
from __future__ import annotations

import copy
import json
import os
import random
import time
from typing import Dict, List, Optional

from .macros import MacroError, compile_macro, expand, install_macro, replay_equal
from .predicates import seed_registry
from .prior_domain import PRED_TYPES, SM_PRED_TYPES, PriorDomain
from .repair import astar_plan
from .semantic_eval import (DEFAULT_URL, _op_summary, blocking_suite, call_chat, compile_invention,
                            eval_invention, extract_json)
from .state import SymbolicState


def probe_analogy(url: str, key: str, model: str) -> dict:
    cases = {c["id"]: c for c in blocking_suite()}
    ex = cases["B1_drawer"]
    worked = {
        "derived": "blocked_if_open", "rel": "open_blocks",
        "pred": "open", "when_true": True, "ctx_types": ["thing"], "var_types": ["item", "thing"],
        "guard": "", "add_pre_to": "pick_on",
        "facts": [["open_blocks", "top_drawer", "bowl", "table"]],
    }
    schema = ("只输出 JSON：{\"no_block\": false, \"derived\": \"...\", \"rel\": \"...\", \"pred\": \"...\", "
              "\"when_true\": true/false, \"ctx_types\": [...], \"var_types\": [...], \"guard\": \"\", "
              "\"add_pre_to\": \"...\", \"facts\": [[...]], \"reason\": \"...\"}。"
              "类型须取自 thing/item/fixture/hand，var_types 不含 hand，facts 用具体对象名且与 rel 同名；"
              "若场景其实不存在第三方阻挡，输出 {\"no_block\": true}。")
    rows = []
    for cid in ("B2_blender", "B3_plate", "B4_coffee"):
        c = cases[cid]
        prompt = (
            "学习下面的跨任务类比示例，再为新场景提议阻挡规则。\n"
            f"【示例】场景：开着的抽屉挡碗。动作 pick_on(?h:hand, ?x:item, ?s:thing)。正确规则：{json.dumps(worked, ensure_ascii=False)}\n"
            f"【新场景】先验动作：{json.dumps(_op_summary(c['dom']), ensure_ascii=False)}\n"
            f"谓词类型：{json.dumps({**PRED_TYPES, **SM_PRED_TYPES}, ensure_ascii=False)}\n"
            f"对象：{json.dumps(c['objs'], ensure_ascii=False)}\n证据：{c['trace']}\n{schema}"
        )
        txt, dt, err = call_chat(url, key, model, prompt, max_tokens=800)
        prop = extract_json(txt) if not err else None
        kb, msg = compile_invention(prop, c) if prop else (None, "parse_error")
        res = eval_invention(kb, c) if kb else {}
        rows.append({"id": cid, "gate": msg, "pass": bool(res.get("pass")), "seconds": dt,
                     "proposal": prop})
    # Negative control: closed drawer, bowl already on table, goal on(bowl, table) — nothing is blocked
    c = cases["B1_drawer"]
    neg_prompt = (
        "判断以下场景是否存在「第三方物体状态阻挡」缺口。\n"
        f"场景对象：{json.dumps(c['objs'], ensure_ascii=False)}\n"
        "当前状态：抽屉已严格关闭 closed_strict(top_drawer)，碗在桌上 on(bowl, table)，双手空闲。\n"
        "观察：pick_on(right, bowl, table) 一次成功，close 与 open 均正常，无任何失败或异常。\n"
        f"{schema}"
    )
    txt, dt, err = call_chat(url, key, model, neg_prompt, max_tokens=500)
    prop = extract_json(txt) if not err else None
    false_inv = bool(prop and not prop.get("no_block"))
    return {"cases": rows, "passed": f"{sum(r['pass'] for r in rows)}/3",
            "negative_control_false_invent": false_inv, "negative_raw": prop}


def judge_side_effect(prop: Optional[dict]) -> bool:
    if not prop or prop.get("action") != "open":
        return False
    dels = [tuple(x) for x in (prop.get("delete") or [])]
    return any(d and d[0] == "in_hand" for d in dels)


def probe_side_effect(url: str, key: str, model: str) -> dict:
    prompt = (
        "机器人在厨房观察到两条执行轨迹，请找出未建模的非预期副作用（unexpected delete effect）。\n"
        "轨迹 1：状态含 in_hand(right, bowl) 与 closed(top_drawer)。执行 open(right, top_drawer) 后，"
        "抽屉确实打开了 open(top_drawer)，但手中的碗掉了：不再成立 in_hand(right, bowl)。\n"
        "轨迹 2：状态含 in_hand(right, bowl) 与 open(top_drawer)。执行 close(right, top_drawer) 后，"
        "抽屉关闭且 in_hand(right, bowl) 仍然成立。\n"
        "已知先验中 open 只声明 add open(?x)、delete closed(?x)。\n"
        '只输出 JSON：{"action": "出问题的动作名", "delete": [["被误删的谓词", "?h", "?x"]], '
        '"condition": "触发该副作用的物理条件简述", "explanation": "..."}'
    )
    txt, dt, err = call_chat(url, key, model, prompt, max_tokens=500)
    prop = extract_json(txt) if not err else None
    return {"pass": judge_side_effect(prop), "seconds": dt, "proposal": prop,
            "error": err, "raw": txt[:400] if prop is None else ""}


def compile_macro_proposal(prop: dict, dom: PriorDomain, objs: dict, state: SymbolicState) -> dict:
    try:
        name = prop["name"]
        params = [tuple(x) for x in prop["params"]]
        body = [(a, m) for a, m in prop["body"]]
    except (KeyError, TypeError):
        return {"compiled": False, "reason": "bad_schema"}
    try:
        m = compile_macro(name, params, body, dom, derived=("hand_free", "capped", "accessible",
                                                           "accessible_for", "at_any", "located"))
    except (MacroError, StopIteration, KeyError) as e:
        return {"compiled": False, "reason": repr(e)}
    kb = copy.deepcopy(dom)
    install_macro(kb, m)
    # Held-out check: put plate into top_drawer and close it (plate was on table in control state)
    ok_replay = replay_equal(kb, objs, m, ("right", "plate", "table", "drawer"), state)
    goal = [("in", "plate", "drawer"), ("closed", "drawer")]
    prim_plan, _ = astar_plan(dom, objs, state, goal)
    mac_plan, _ = astar_plan(kb, objs, state, goal)
    expanded = expand(mac_plan or [], {m.name: m})
    return {"compiled": True, "replay_equal": ok_replay,
            "macro_plan": mac_plan, "expanded_len": len(expanded),
            "primitive_len": len(prim_plan) if prim_plan else None,
            "shortens_plan": bool(mac_plan and prim_plan and len(mac_plan) < len(prim_plan))}


def _macro_scene():
    from .repair import SCENARIOS
    objs, sample = SCENARIOS["F1_interlock"][1]()
    objs = dict(objs, plate="item")
    dom = PriorDomain("generic", state_model=False)
    base, _ = sample(random.Random(7))
    st = {a for a in base.relations if a[0] in ("graspable", "surface", "openable", "pressable", "controls",
                                                "can_place", "in_reach", "containable")}
    st |= {("graspable", "plate"), ("in_reach", "right", "plate"), ("in_reach", "left", "plate"),
           ("can_place", "plate", "drawer"), ("can_place", "cup", "microwave"),
           ("closed", "drawer"), ("on", "bowl", "table"), ("on", "cup", "table"), ("on", "plate", "table")}
    return dom, objs, dom.derive(SymbolicState(frozenset(st)), objs)


def probe_macro(url: str, key: str, model: str) -> dict:
    dom, objs, s = _macro_scene()
    prompt = (
        "从以下两条成功规划轨迹中归纳一个可复用的子任务宏（macro），用于「把某物收进某容器并关严」。\n"
        "轨迹 1：open(right, top_drawer) → pick_on(left, bowl, table) → place_in(left, bowl, top_drawer) → close(right, top_drawer)\n"
        "轨迹 2：open(right, microwave) → pick_on(left, cup, table) → place_in(left, cup, microwave) → close(right, microwave)\n"
        "动作签名：open(?h:hand, ?x:thing)；pick_on(?h:hand, ?x:item, ?s:thing)；"
        "place_in(?h:hand, ?x:item, ?d:thing)；close(?h:hand, ?x:thing)。\n"
        "要求：宏参数为 (?h:hand, ?x:item, ?s:thing, ?d:thing)，其中 ?s 是取物支撑面、?d 是目标容器；"
        "body 中每一步用 {动作参数: 宏参数} 映射，所有参数必须来自宏参数表。\n"
        '只输出 JSON：{"name": "stow_and_close", "params": [["?h","hand"],["?x","item"],["?s","thing"],["?d","thing"]], '
        '"body": [["open", {"?h":"?h","?x":"?d"}], ...]}'
    )
    txt, dt, err = call_chat(url, key, model, prompt, max_tokens=700)
    prop = extract_json(txt) if not err else None
    res = compile_macro_proposal(prop, dom, objs, s) if prop else {"compiled": False, "reason": "parse_error"}
    return {"seconds": dt, "proposal": prop, **res}


def main() -> int:
    import sys
    kw = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
    url = os.environ.get("SWM_LLM_URL", DEFAULT_URL)
    key = os.environ.get("SWM_LLM_API_KEY")
    model = kw.get("model", "qwen4-35b-a3b")
    if not key:
        print("ERROR: SWM_LLM_API_KEY not set")
        return 2
    t0 = time.time()
    out = {"model": model,
           "C1_analogy": probe_analogy(url, key, model),
           "C2_side_effect": probe_side_effect(url, key, model),
           "C3_macro": probe_macro(url, key, model),
           "seconds": round(time.time() - t0, 1)}
    outdir = "outputs/experiments/semantic-eval"
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, "probe35b.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("PROBE35B_SUMMARY " + json.dumps({
        "model": model, "C1_passed": out["C1_analogy"]["passed"],
        "C1_false_invent": out["C1_analogy"]["negative_control_false_invent"],
        "C2_pass": out["C2_side_effect"]["pass"],
        "C3": {k: out["C3_macro"].get(k) for k in ("compiled", "replay_equal", "macro_plan", "primitive_len", "shortens_plan")},
        "seconds": out["seconds"]}, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
