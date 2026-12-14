"""Knowledge-grounded semantic acquisition: product manuals + ontology templates vs blind proposal.

    python -m swm.manual_grounded_eval model=qwen4-35b-a3b
Outputs: outputs/experiments/semantic-eval/manual-grounded.json
"""
from __future__ import annotations

import json
import os
import time
from typing import Dict, List, Optional, Tuple

from .predicates import seed_registry
from .prior_domain import PRED_TYPES, SM_PRED_TYPES, PriorDomain
from .semantic_eval import (DEFAULT_URL, _op_summary, _static, blocking_suite, call_chat,
                            compile_invention, eval_invention, extract_json)
from .state import SymbolicState

MANUALS: Dict[str, str] = {
    "B2_blender": "【搅拌机使用手册·安全须知】启动前请确保搅拌杯盖已完全关闭。若杯盖处于打开状态，"
                  "安全联锁会阻止电机启动，此时按下启动按钮无效。请先关闭杯盖，再按启动按钮。",
    "B3_plate": "【厨房餐具收纳指南】请勿在碗碟叠放状态下直接抽取底层盘子：若盘子上放有碗，直接抓取底层盘子"
                "会导致上层碗具滑落。正确做法是先将上方的碗拿到台面等空旷处，再抓取底层盘子。",
    "B4_coffee": "【咖啡机快速指南·使用前准备】向水箱加水后，请确认水箱仓盖已关闭。若水箱仓盖处于打开状态，"
                 "机器判定未就绪，按下启动按钮不会启动。请关闭水箱仓盖后再按启动按钮。",
    "B5_microwave": "【微波炉产品说明书·安全联锁】放入食物后请务必关好炉门。若炉门处于打开状态，"
                    "门控开关断开，按下启动按钮无法开始加热。关闭炉门后即可正常启动。",
}

ONTOLOGY = {
    "registry_types": ["thing", "item", "fixture", "hand"],
    "reserved_predicates": sorted({**PRED_TYPES, **SM_PRED_TYPES}),
    "templates": {
        "T1_safety_interlock": {
            "description": "设备可动部件未关闭时，禁止通过按钮启动该设备",
            "pred": "open", "when_true": True, "ctx_types": ["thing"],
            "block_action": "press_on", "var_types": ["thing", "thing"],
            "derived_rule": "起一个新名字 blocked_if_open_<设备名>，禁止复用 open/pressable 等保留谓词",
            "fact_pattern": ["open_blocks_<设备名>", "<部件对象>", "<按钮对象>", "<设备对象>"],
        },
        "T2_support_occlusion": {
            "description": "底层物品上放置有其他物品时，禁止直接抓取底层物品",
            "pred": "on", "when_true": True, "ctx_types": ["item", "thing"],
            "block_action": "pick_on", "var_types": ["item", "thing"],
            "derived_rule": "起一个新名字 blocked_by_item_on_<底层物>，禁止复用 on/pick_on 等保留谓词",
            "fact_pattern": ["on_blocks_pick", "<上方物品>", "<底层物品>", "<底层物品>", "<支撑面>"],
            "fact_note": "on 有两个参数(上方物品, 底层物品)，pick_on 有两个非hand参数(底层物品, 支撑面)，共5项",
        },
    },
}


def microwave_case() -> dict:
    objs = {"left": "hand", "right": "hand", "bowl": "item", "plate": "item",
            "table": "fixture", "top_drawer": "fixture", "shelf": "fixture",
            "microwave": "fixture", "button_m": "fixture"}
    dom = PriorDomain(state_model=True)
    st = {("graspable", "bowl"), ("graspable", "plate"), ("surface", "table"), ("surface", "shelf"),
          ("can_place", "bowl", "table"), ("openable", "microwave"), ("pressable", "button_m"),
          ("controls", "button_m", "microwave"),
          *_static(("bowl", "plate", "table", "shelf", "microwave", "button_m"))}
    blocked = dom.derive(SymbolicState(frozenset(st | {("open", "microwave"), ("device_off", "microwave")})), objs)
    control = dom.derive(SymbolicState(frozenset(st | {("closed", "microwave"), ("closed_strict", "microwave"),
                                                      ("device_off", "microwave")})), objs)
    return {"id": "B5_microwave", "family": "微波炉门控联锁（新任务族）", "dom": dom, "objs": objs,
            "blocked": blocked, "control": control, "action": "press_on",
            "blocked_args": ("right", "button_m", "microwave"), "goal": [("device_on", "microwave")],
            "trace": "微波炉炉门 open(microwave) 时 press_on(right, button_m, microwave) 无效果；"
                     "close(right, microwave) 后启动成功。"}


def all_cases() -> List[dict]:
    base = [c for c in blocking_suite() if c["id"] in MANUALS]
    return base + [microwave_case()]


def propose_with_context(url: str, key: str, model: str, case: dict, use_kg: bool) -> Tuple[Optional[dict], dict]:
    kg_text = ""
    if use_kg:
        tpl_name = "T2_support_occlusion" if case["id"] == "B3_plate" else "T1_safety_interlock"
        kg = dict(ONTOLOGY, selected_template={tpl_name: ONTOLOGY["templates"][tpl_name]})
        kg_text = f"\n参考本体与因果模板（优先按模板实例化，参数类型须严格匹配）：\n{json.dumps(kg, ensure_ascii=False)}\n"
    prompt = (
        "你是机器人符号知识工程师。请阅读产品/操作手册，把其中的安全或使用约束提取为一条 Invented 阻挡规则。\n"
        f"【手册内容】{MANUALS[case['id']]}\n"
        f"{kg_text}"
        f"【先验动作】{json.dumps(_op_summary(case['dom']), ensure_ascii=False)}\n"
        f"【场景对象及类型】{json.dumps(case['objs'], ensure_ascii=False)}\n"
        f"【现场观察】{case['trace']}\n"
        "格式要求：类型名严格取自 thing/item/fixture/hand；ctx_types 是阻挡谓词的参数类型；"
        "var_types 是 add_pre_to 动作的非 hand 参数类型（注意 press_on 有按钮和设备两个参数）；"
        "facts 只能填具体对象名，且首元素必须与 rel 完全一致。\n"
        "只输出 JSON：{\"derived\": \"...\", \"rel\": \"...\", \"pred\": \"...\", \"when_true\": true/false, "
        "\"ctx_types\": [...], \"var_types\": [...], \"guard\": \"\", \"add_pre_to\": \"...\", "
        "\"facts\": [[...]], \"reason\": \"...\"}"
    )
    txt, dt, err = call_chat(url, key, model, prompt, max_tokens=800)
    return (extract_json(txt) if not err else None), {"seconds": dt, "error": err}


def run_eval(url: str, key: str, model: str) -> dict:
    out = {"model": model, "conditions": {}}
    for cond, use_kg in (("manual_only", False), ("manual_plus_kg", True)):
        rows = []
        for case in all_cases():
            prop, meta = propose_with_context(url, key, model, case, use_kg)
            row = {"id": case["id"], "seconds": meta["seconds"], "parse_ok": prop is not None,
                   "gate": "", "pass": False}
            if prop is not None:
                kb, msg = compile_invention(prop, case)
                row["gate"] = msg
                if kb is not None:
                    row.update(eval_invention(kb, case))
                row["proposal"] = prop
            rows.append(row)
        out["conditions"][cond] = {
            "type_ok": f"{sum(r['gate'] == 'ok' for r in rows)}/{len(rows)}",
            "end_to_end": f"{sum(r['pass'] for r in rows)}/{len(rows)}",
            "rows": rows,
        }
    return out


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
    res = run_eval(url, key, model)
    res["seconds"] = round(time.time() - t0, 1)
    outdir = "outputs/experiments/semantic-eval"
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, "manual-grounded.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print("MANUAL_EVAL_SUMMARY " + json.dumps({
        "model": model,
        **{c: {"type_ok": v["type_ok"], "end_to_end": v["end_to_end"]} for c, v in res["conditions"].items()},
        "seconds": res["seconds"]}, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
