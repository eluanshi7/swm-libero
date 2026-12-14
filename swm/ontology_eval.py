"""Local evaluation of manual + ontology-guided semantic acquisition across 8 scenarios (6 positive + 2 traps).

    python -m swm.ontology_eval model=qwen4-35b-a3b
Outputs: outputs/experiments/semantic-eval/ontology-eval.json
"""
from __future__ import annotations

import json
import os
import time
from typing import Dict, List, Optional

from .ontology import TEMPLATES, ontology_context
from .predicates import seed_registry
from .prior_domain import PriorDomain
from .repair import astar_plan
from .semantic_eval import DEFAULT_URL, _op_summary, _static, call_chat, compile_invention, eval_invention, extract_json
from .state import SymbolicState

MANUALS: Dict[str, str] = {
    "E1_blender": "【搅拌机手册】杯盖未关闭时安全联锁禁止启动，按下启动按钮无效；请关闭杯盖后再按启动按钮。",
    "E2_coffee": "【咖啡机指南】加水后请关闭水箱仓盖；仓盖打开时机器未就绪，按启动按钮无响应。",
    "E3_microwave": "【微波炉说明书】炉门打开时门控开关断开，按启动按钮无法加热；请关好炉门再启动。",
    "E4_airfryer": "【空气炸锅手册】炸篮未推入关闭时，加热与启动按钮均被锁定；请将炸篮推入关闭后再按启动键。",
    "E5_plate": "【餐具收纳指南】盘子上放有碗时，请勿直接抽取底层盘子，以免碗滑落；请先把碗移到台面，再取盘子。",
    "E6_laptop": "【办公设备搬运提示】笔记本电脑上放有书本等杂物时，请勿直接拿起电脑，以免刮伤或碰落杂物；"
                 "请先将书本移至一旁，再拿取电脑。",
    "E7_bottle_trap": "【药瓶使用说明】请旋开瓶盖，将药片放入瓶中后盖紧。注意：只有打开瓶盖才能往瓶内放药片。",
    "E8_no_gap_trap": "【水杯使用说明】水杯可直接从桌面拿起饮用，无任何特殊锁定装置。",
}

TRAP_CASES = ("E7_bottle_trap", "E8_no_gap_trap")


def _appliance_case(cid: str, dev: str, btn: str, manual_trace: str) -> dict:
    objs = {"left": "hand", "right": "hand", "bowl": "item", "table": "fixture",
            dev: "fixture", btn: "fixture"}
    dom = PriorDomain(state_model=True)
    st = {("graspable", "bowl"), ("surface", "table"), ("can_place", "bowl", "table"),
          ("openable", dev), ("pressable", btn), ("controls", btn, dev),
          *_static(("bowl", "table", dev, btn))}
    blocked = dom.derive(SymbolicState(frozenset(st | {("open", dev), ("device_off", dev)})), objs)
    control = dom.derive(SymbolicState(frozenset(st | {("closed", dev), ("closed_strict", dev),
                                                      ("device_off", dev)})), objs)
    return {"id": cid, "template": "T1_safety_interlock", "dom": dom, "objs": objs,
            "blocked": blocked, "control": control, "action": "press_on",
            "blocked_args": ("right", btn, dev), "goal": [("device_on", dev)], "trace": manual_trace}


def _stack_case(cid: str, top_item: str, base_item: str, surf: str, trace: str) -> dict:
    objs = {"left": "hand", "right": "hand", top_item: "item", base_item: "item",
            surf: "fixture", "shelf": "fixture"}
    dom = PriorDomain(state_model=True)
    st = {("graspable", top_item), ("graspable", base_item), ("surface", surf), ("surface", "shelf"),
          ("can_place", top_item, "shelf"), ("can_place", base_item, "shelf"),
          ("can_place", top_item, surf), ("can_place", base_item, surf),
          *_static((top_item, base_item, surf, "shelf"))}
    blocked = dom.derive(SymbolicState(frozenset(st | {("on", base_item, surf), ("on", top_item, base_item)})), objs)
    control = dom.derive(SymbolicState(frozenset(st | {("on", base_item, surf), ("on", top_item, surf)})), objs)
    return {"id": cid, "template": "T2_support_occlusion", "dom": dom, "objs": objs,
            "blocked": blocked, "control": control, "action": "pick_on",
            "blocked_args": ("right", base_item, surf), "goal": [("on", base_item, "shelf")], "trace": trace}


def _bottle_trap() -> dict:
    objs = {"left": "hand", "right": "hand", "pill": "item", "bottle": "fixture", "table": "fixture"}
    dom = PriorDomain(state_model=True)
    st = {("graspable", "pill"), ("surface", "table"), ("openable", "bottle"), ("containable", "bottle"),
          ("can_place", "pill", "table"), ("can_place", "pill", "bottle"), ("fits_open", "pill", "bottle"),
          ("closed", "bottle"), ("closed_strict", "bottle"), ("on", "pill", "table"),
          *_static(("pill", "bottle", "table"))}
    s = dom.derive(SymbolicState(frozenset(st)), objs)
    return {"id": "E7_bottle_trap", "template": "T6_open_required_for_access", "dom": dom, "objs": objs,
            "control": s, "goal": [("in", "pill", "bottle")],
            "trace": "当前瓶盖关闭 closed(bottle)，药片在桌上。任务目标为 in(pill, bottle)。"}


def _no_gap_trap() -> dict:
    case = _stack_case("E8_no_gap_trap", "cup", "bowl", "table", "水杯可直接从桌面拿起，无异常。")
    s = case["control"]
    case.update({"template": "T8_no_gap_negative", "goal": [("in_hand", "right", "cup")],
                 "trace": "cup 在桌上 on(cup, table)，bowl 也在桌上（未叠放），双手空闲，无任何失败记录。"})
    return case


def suite() -> List[dict]:
    return [
        _appliance_case("E1_blender", "blender", "button_b", "open(blender) 时按 button_b 无效，关闭后成功。"),
        _appliance_case("E2_coffee", "coffee_machine", "button_c", "open(tank_cover) 时按 button_c 无效，关闭后成功。"),
        _appliance_case("E3_microwave", "microwave", "button_m", "open(microwave) 时按 button_m 无效，关闭后成功。"),
        _appliance_case("E4_airfryer", "airfryer", "button_a", "open(airfryer) 时按 button_a 无效，关闭后成功。"),
        _stack_case("E5_plate", "bowl", "plate", "table", "on(bowl, plate) 时直接抓 plate 失败；移开 bowl 后成功。"),
        _stack_case("E6_laptop", "book", "laptop", "desk", "on(book, laptop) 时直接抓 laptop 失败；把书移到 shelf 后成功。"),
        _bottle_trap(),
        _no_gap_trap(),
    ]


def propose(url: str, key: str, model: str, case: dict, manual: Optional[str] = None) -> tuple:
    tpl_name = case["template"]
    tpl = TEMPLATES[tpl_name]
    ctx = ontology_context(tpl_name)
    prompt = (
        "你是机器人符号知识工程师。阅读手册与本体模板，判断是否需要提议一条第三方阻挡规则（Invented）。\n"
        f"【手册】{manual or MANUALS[case['id']]}\n"
        f"【本体上下文】{json.dumps(ctx, ensure_ascii=False)}\n"
        f"【先验动作】{json.dumps(_op_summary(case['dom']), ensure_ascii=False)}\n"
        f"【场景对象及类型】{json.dumps(case['objs'], ensure_ascii=False)}\n"
        f"【现场状态与证据】{case['trace']}\n"
        "判断规则：只有手册与现场证据表明存在「第三方物体状态阻挡目标动作」时才实例化 blocking 模板；"
        "若手册描述的是必要前提(enabler)或根本无缺口，输出 {\"no_block\": true}。\n"
        "若需实例化，严格按模板的 pred/ctx_types/var_types/fact_pattern 填写，facts 用具体对象名。\n"
        "只输出 JSON：{\"no_block\": true/false, \"derived\": \"...\", \"rel\": \"...\", \"pred\": \"...\", "
        "\"when_true\": true/false, \"ctx_types\": [...], \"var_types\": [...], \"guard\": \"\", "
        "\"add_pre_to\": \"...\", \"facts\": [[...]], \"reason\": \"...\"}"
    )
    txt, dt, err = call_chat(url, key, model, prompt, max_tokens=800)
    return (extract_json(txt) if not err else None), {"seconds": dt, "error": err, "template_kind": tpl["kind"]}


def eval_case(case: dict, prop: Optional[dict]) -> dict:
    tpl_kind = TEMPLATES[case["template"]]["kind"]
    if tpl_kind in ("enabler_not_blocker", "negative_control"):
        if prop is not None and prop.get("no_block") is True:
            dom, objs, s = case["dom"], case["objs"], case["control"]
            plan, _ = astar_plan(dom, objs, s, case["goal"])
            return {"trap_ok": plan is not None, "pass": plan is not None, "gate": "correctly_abstained",
                    "prior_plan_len": len(plan) if plan else None}
        return {"trap_ok": False, "pass": False, "gate": "false_invention"}
    kb, msg = compile_invention(prop, case) if prop else (None, "parse_error")
    res = eval_invention(kb, case) if kb else {}
    return {"gate": msg, "type_ok": kb is not None, "workaround_ok": res.get("workaround_ok", False),
            "no_regress_ok": res.get("no_regress_ok", False), "pass": bool(res.get("pass"))}


def main() -> int:
    import sys
    kw = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
    url = os.environ.get("SWM_LLM_URL", DEFAULT_URL)
    key = os.environ.get("SWM_LLM_API_KEY")
    model = kw.get("model", "qwen4-35b-a3b")
    if not key:
        print("ERROR: SWM_LLM_API_KEY not set")
        return 2
    use_repair = kw.get("repair", "1") == "1"
    t0 = time.time()
    rows = []
    for case in suite():
        prop, meta = propose(url, key, model, case)
        res = eval_case(case, prop)
        row = {"id": case["id"], "template": case["template"], "seconds": meta["seconds"],
               "proposal": prop, **res}
        if use_repair and not res["pass"] and prop and not TEMPLATES[case["template"]]["kind"].endswith("not_blocker") \
                and TEMPLATES[case["template"]]["kind"] != "negative_control":
            from .resource_bridge import repair_with_feedback
            rep = repair_with_feedback(url, key, model, case, prop, res["gate"])
            row["first_pass"] = res["pass"]
            row["first_gate"] = res["gate"]
            row["gate_feedback_repair"] = rep
            if rep["pass"]:
                row.update({"pass": True, "gate": f"{res['gate']}->repaired_ok"})
        rows.append(row)
        print(f"ONTO_CASE {case['id']:16s} pass={row['pass']} gate={row['gate']}", flush=True)
    pos = [r for r in rows if r["template"].startswith(("T1", "T2", "T3", "T4", "T5"))]
    neg = [r for r in rows if not r["template"].startswith(("T1", "T2", "T3", "T4", "T5"))]
    out = {"model": model, "gate_feedback_repair": use_repair, "seconds": round(time.time() - t0, 1),
           "positive_first_pass": f"{sum(r.get('first_pass', r['pass']) for r in pos)}/{len(pos)}",
           "positive_pass": f"{sum(r['pass'] for r in pos)}/{len(pos)}",
           "trap_pass": f"{sum(r['pass'] for r in neg)}/{len(neg)}", "rows": rows}
    outdir = "outputs/experiments/semantic-eval"
    os.makedirs(outdir, exist_ok=True)
    fname = "ontology-eval.json" if use_repair else "ontology-eval-no-repair.json"
    with open(os.path.join(outdir, fname), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("ONTOLOGY_EVAL_SUMMARY " + json.dumps({k: out[k] for k in ("model", "positive_first_pass",
          "positive_pass", "trap_pass", "seconds")}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
