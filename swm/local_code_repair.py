"""ASPIRE-inspired local code repair: 35B proposes a bounded JSON sequence of atomic micro-ops (no arbitrary Python).

    python -m swm.local_code_repair test init=40
Env: SWM_LLM_API_KEY (35B API), SWM_LIBERO_ASSIST=0, SWM_SKILL_GEOM=seg.
"""
from __future__ import annotations

import json
import math
import os
from typing import Dict, List, Optional

import numpy as np

from .semantic_eval import DEFAULT_URL, call_chat, extract_json

MAX_OPS = 10
BOUNDS = {
    "descend": (-0.10, 0.0),
    "lift": (0.0, 0.15),
    "shift_dx": (-0.15, 0.15),
    "shift_dy": (-0.15, 0.15),
    "tilt_deg": (-35.0, 35.0),
    "twist_deg": (-120.0, 120.0),
    "settle_steps": (1, 30),
    "above": (0.02, 0.20),
}
ALLOWED_TOOLS = {"move_to", "descend", "lift", "shift", "tilt", "twist", "gripper", "settle", "reobserve"}


def validate_plan(plan: list) -> Optional[str]:
    """Static safety gate: whitelist tools, step cap, and numeric parameter bounds."""
    if not isinstance(plan, list) or not plan or len(plan) > MAX_OPS:
        return f"bad_length:{0 if not isinstance(plan, list) else len(plan)}"
    for op in plan:
        if not isinstance(op, dict) or op.get("tool") not in ALLOWED_TOOLS:
            return f"bad_tool:{op.get('tool') if isinstance(op, dict) else op}"
        t = op["tool"]
        try:
            if t == "move_to":
                if not isinstance(op.get("target"), str) or not op["target"]:
                    return "bad_move_target"
                lo, hi = BOUNDS["above"]
                if not (lo <= float(op.get("above", 0.08)) <= hi):
                    return "out_of_bounds:above"
                if float(op.get("grip", -1)) not in (-1.0, 1.0):
                    return "bad_gripper_sign"
            elif t in ("descend", "lift"):
                v = float(op["dz"])
                lo, hi = BOUNDS[t]
                if not (lo <= v <= hi):
                    return f"out_of_bounds:{t}:{v}"
                if float(op.get("grip", -1)) not in (-1.0, 1.0):
                    return "bad_gripper_sign"
            elif t == "shift":
                for k, bk in (("dx", "shift_dx"), ("dy", "shift_dy")):
                    v = float(op[k])
                    lo, hi = BOUNDS[bk]
                    if not (lo <= v <= hi):
                        return f"out_of_bounds:{k}:{v}"
                if float(op.get("grip", -1)) not in (-1.0, 1.0):
                    return "bad_gripper_sign"
            elif t in ("tilt", "twist"):
                v = float(op["deg"])
                lo, hi = BOUNDS[f"{t}_deg"]
                if not (lo <= v <= hi):
                    return f"out_of_bounds:{t}:{v}"
                if float(op.get("grip", 1 if t == "twist" else -1)) not in (-1.0, 1.0):
                    return "bad_gripper_sign"
            elif t == "gripper":
                if float(op["sign"]) not in (-1.0, 1.0):
                    return "bad_gripper_sign"
            elif t == "settle":
                n = int(op["steps"])
                lo, hi = BOUNDS["settle_steps"]
                if not (lo <= n <= hi):
                    return f"out_of_bounds:settle:{n}"
        except (KeyError, TypeError, ValueError):
            return f"bad_params:{t}"
    return None


def _rot_y(deg: float) -> np.ndarray:
    th = math.radians(deg)
    c, s = math.cos(th), math.sin(th)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def _rot_z(deg: float) -> np.ndarray:
    th = math.radians(deg)
    c, s = math.cos(th), math.sin(th)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _landmark(w, name: Optional[str]):
    if not name:
        return None
    if name == "knob":
        return np.asarray(w._g_knob(), dtype=float)
    if name == "item":
        return None
    try:
        return w._g_target(name)
    except Exception:
        return None


def execute_plan(w, plan: list, item: Optional[str] = None, dest: Optional[str] = None) -> List[str]:
    """Execute validated micro-ops through LiberoWorld's OSC controller + proprioception."""
    done = []
    R_cur = w.R0
    grip_cur = -1.0
    for op in plan:
        t = op["tool"]
        if t == "move_to":
            tgt_name = op["target"]
            if tgt_name == "item" or (item and tgt_name == item):
                from .pc_geom import ITEM_ORIGIN
                e = w._g_item(item) if item in w.movable else None
                o = ITEM_ORIGIN.get(item, (0.0, 0.0, 0.0))
                tgt = np.array([e["c_xy"][0] + o[0], e["c_xy"][1] + o[1], e["top_z"]]) if e else None
            else:
                tgt = _landmark(w, dest)
            if tgt is not None:
                pos = np.asarray(tgt, dtype=float) + np.array([0.0, 0.0, float(op.get("above", 0.08))])
                R_cur = w.R0
                grip_cur = float(op.get("grip", -1))
                w.transit(pos, grip_cur, R_target=R_cur)
        elif t in ("descend", "lift"):
            dz = float(op["dz"])
            grip_cur = float(op.get("grip", grip_cur))
            w.move_to(w.eef + np.array([0.0, 0.0, dz]), grip_cur, max_steps=40, R_target=R_cur)
        elif t == "shift":
            d = np.array([float(op["dx"]), float(op["dy"]), 0.0])
            grip_cur = float(op.get("grip", grip_cur))
            w.move_to(w.eef + d, grip_cur, max_steps=40, R_target=R_cur)
        elif t == "tilt":
            R_cur = _rot_y(float(op["deg"])) @ R_cur
            grip_cur = float(op.get("grip", grip_cur))
            w.rotate_to(R_cur, grip_cur, max_steps=60)
        elif t == "twist":
            R_cur = _rot_z(float(op["deg"])) @ R_cur
            grip_cur = float(op.get("grip", 1.0))
            w.rotate_to(R_cur, grip_cur, max_steps=60)
        elif t == "gripper":
            grip_cur = float(op["sign"])
            w.gripper(grip_cur, 15, R_target=R_cur)
        elif t == "settle":
            for _ in range(int(op["steps"])):
                w.step(np.zeros(3), grip_cur, R_target=R_cur)
        elif t == "reobserve":
            w._pc_cache = None
            w._sam3_pc_key = None
        done.append(t)
    return done


FAILURE_MODES = (
    "失败模式对照表（先判断属于哪一类，再选修法）：\n"
    "1. 持物未释放(still_holding=True)：松爪后物体仍被夹住或粘在指上 → gripper(-1) + settle(8) + lift(0.04)。\n"
    "2. 放置偏移/未进目标区(item_pos_after 与 target_est 的 xy 偏差 > 2cm)：先 lift(0.03) 脱离接触，shift 补偿偏差方向"
    "（注意 shift 是补偿物体相对目标的误差），再 descend(-0.03) + settle(8) + gripper(-1)。\n"
    "3. 高放倾倒/弹落(item_pos_after 的 z 掉回桌面或偏离目标)：降低释放高度，接近支撑面后再 gripper(-1) + settle(10)。\n"
    "4. 上方遮挡碰撞：tilt(±15~25) 侧倾手腕避让后再 descend。\n"
    "5. 旋钮/按压未生效：先 move_to(target=dest, above=0.08) 回到目标上方，再 descend(-0.07) 下压接触、"
    "gripper(1) 夹住，然后 twist(-70) 逆时针转动，最后 gripper(-1) + lift(0.06)。\n"
    "6. 抓取滑脱/空爪放置（held_items 为空且 item_pos_est 仍停在原桌面或半路上）：必须重新夹取再低放，完整序列："
    "move_to(target=item, above=0.10, grip=-1) → descend(-0.07, grip=-1) → gripper(1) → lift(0.06) → "
    "move_to(target=dest, above=0.10, grip=1) → descend(-0.07, grip=1) → gripper(-1) → lift(0.06)。"
)


def propose_repair(url: str, api_key: str, model: str, skill: str, args, trace: List[str],
                   geom: dict) -> tuple:
    prompt = (
        "你是机器人接触技能修复器。一个原子技能未通过效果契约，请根据【前后点云差分】判断失败模式，给出不超过 10 步（含 reobserve）的局部恢复微操作。\n"
        f"失败技能：{skill}{list(args)}\n"
        f"历史尝试：{json.dumps(trace[-4:], ensure_ascii=False)}\n"
        f"前后点云与本体感觉差分（无仿真真值）：{json.dumps(geom, ensure_ascii=False)}\n"
        f"{FAILURE_MODES}\n"
        "微操作及控制步成本（优先用 move_to 按点云回位，避免盲目长距离 shift）：\n"
        "- {\"tool\":\"move_to\",\"target\":\"dest 或 item\",\"above\":0.08,\"grip\":-1}（按点云估计回到目标上方，约 60~100 步）\n"
        "- {\"tool\":\"descend\",\"dz\":-0.03,\"grip\":-1}（-0.10..0 米，约 40 步；grip: -1 张开 / 1 闭合）\n"
        "- {\"tool\":\"lift\",\"dz\":0.05}（0..0.15 米，约 40 步）\n"
        "- {\"tool\":\"shift\",\"dx\":0.01,\"dy\":-0.01}（各 -0.15..0.15 米，世界系水平微调，约 40 步）\n"
        "- {\"tool\":\"tilt\",\"deg\":15}（-35..35 度，前后俯仰，约 30 步）\n"
        "- {\"tool\":\"twist\",\"deg\":-60}（-120..120 度，绕竖直轴旋转手腕，约 30 步；关旋钮用负角度）\n"
        "- {\"tool\":\"gripper\",\"sign\":-1}（-1 张开，1 闭合，约 15 步）\n"
        "- {\"tool\":\"settle\",\"steps\":10}（1..30 步）\n"
        "- {\"tool\":\"reobserve\"}（清空点云缓存重新感知）\n"
        "示例1（放置偏移/倾倒）：{\"ops\":[{\"tool\":\"move_to\",\"target\":\"item\",\"above\":0.08,\"grip\":-1},"
        "{\"tool\":\"descend\",\"dz\":-0.05,\"grip\":1},{\"tool\":\"lift\",\"dz\":0.02},"
        "{\"tool\":\"gripper\",\"sign\":-1},{\"tool\":\"settle\",\"steps\":10}],\"reason\":\"重新夹取并低放\"}\n"
        "示例2（旋钮未关严）：{\"ops\":[{\"tool\":\"move_to\",\"target\":\"dest\",\"above\":0.08,\"grip\":-1},"
        "{\"tool\":\"descend\",\"dz\":-0.07,\"grip\":-1},{\"tool\":\"gripper\",\"sign\":1},"
        "{\"tool\":\"twist\",\"deg\":-70},{\"tool\":\"gripper\",\"sign\":-1},{\"tool\":\"lift\",\"dz\":0.06}],\"reason\":\"回位下压夹紧并逆时针关旋钮\"}\n"
        "只输出 JSON：{\"ops\": [...], \"reason\": \"...\"}"
    )
    txt, dt, err = call_chat(url, api_key, model, prompt, max_tokens=700)
    obj = extract_json(txt) if not err else None
    return (obj or {}).get("ops") if obj else None, {"seconds": dt, "raw": txt[:300], "reason": (obj or {}).get("reason")}


def summarize_geom(w, item: str, dest: str, before: Optional[dict] = None) -> dict:
    def r3(v):
        return None if v is None else [round(float(x), 4) for x in np.asarray(v)[:3]]
    tgt = _landmark(w, dest)
    ipos = None
    if item in getattr(w, "movable", ()):
        try:
            ipos = w._g_pos(item)
        except Exception:
            ipos = None
    try:
        held_list = [x for x in w.movable if w._g_inhand(x) is not None and w.grasping(x)]
    except Exception:
        held_list = []
    cur = {"eef": r3(w.eef), "eef_to_target_xy": (None if tgt is None else
           round(float(np.linalg.norm((w.eef - tgt)[:2])), 4)),
           "item_pos_est": r3(ipos), "target_est": r3(tgt),
           "held_items": held_list, "finger_gap": round(float(w.finger_gap()), 4),
           "geom_fallbacks": dict(w.geom_log.get("fallback", {}))}
    if before is not None and cur["item_pos_est"] and before.get("item_pos_est"):
        cur["item_delta"] = [round(a - b, 4) for a, b in zip(cur["item_pos_est"], before["item_pos_est"])]
    if before is not None and cur["eef"] and before.get("eef"):
        cur["eef_delta"] = [round(a - b, 4) for a, b in zip(cur["eef"], before["eef"])]
    return cur


def attempt_repair(w, skill: str, args, effect_fn, url: str, api_key: str, model: str = "qwen4-35b-a3b",
                   max_rounds: int = 2) -> dict:
    """Try up to `max_rounds` of 35B-proposed micro-op plans until `effect_fn(w)` holds."""
    if skill.startswith("place"):
        item, dest = args[1], args[2]
    elif skill in ("rotate_off", "press_off", "rotate_on", "press_on"):
        item, dest = None, "knob"
    else:
        item, dest = args[1] if len(args) > 1 else None, args[1] if len(args) > 1 else None
    before = summarize_geom(w, item, dest)
    trace = [f"initial skill {skill}{list(args)} failed effect contract"]
    for rnd in range(1, max_rounds + 1):
        geom = summarize_geom(w, item, dest, before=before)
        ops, meta = propose_repair(url, api_key, model, skill, args, trace, geom)
        err = validate_plan(ops) if ops else "parse_error"
        if err:
            trace.append(f"round {rnd} rejected by static gate: {err} raw={meta.get('raw', '')[:120]}")
            continue
        execute_plan(w, ops, item=item, dest=dest)
        w.settle(8, -1.0)
        w._pc_cache = None
        w._sam3_pc_key = None
        ok = bool(effect_fn(w))
        trace.append(f"round {rnd} executed {[o['tool'] for o in ops]} reason={meta.get('reason')} -> effect_ok={ok}")
        if ok:
            return {"repaired": True, "rounds": rnd, "ops": ops, "reason": meta["reason"], "trace": trace}
    return {"repaired": False, "rounds": max_rounds, "trace": trace}
