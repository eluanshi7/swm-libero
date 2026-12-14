"""Which direction of a perception error is on the wrong side (docs/state-model.md §12.6, item 3).

DRAFT v0, judged from the domain (the prior domain under SWM_STATE_MODEL=1 and the compiled goals), before the
model-checking pilot (§12.7) computes it state by state. A wrong-side error lets S2 act on a false belief in a way
it does not notice or cannot undo (it declares a task done that is not, or puts an item into a closed drawer, or
moves while holding something it thinks it has let go of). A right-side error only costs steps: the next
observation disagrees with the prediction and S2 replans.

Atoms are the VLM's questions in the old vocabulary (swm.libero_perception.grounded_atoms(pro=True)); the goal is
the episode's task goal in the same vocabulary (libero_pro task["goal"]: atoms, ("not", "device_on", x) for "turn
off"). Pure Python, no simulator.
"""
from __future__ import annotations

from typing import Iterable, Sequence, Tuple

WRONG, RIGHT = "wrong", "right"
FN, FP = "FN", "FP"          # FN: true seen as false (missed); FP: false seen as true (false alarm)
DRAWERS = ("top_drawer", "middle_drawer", "bottom_drawer")

REASON = {
    "goal_fp": "目标原子误报：S2 以为任务已完成就停下，LIBERO 判失败",
    "goal_fn": "目标原子漏报：S2 重做，多花步数；重做可能扰动已完成的状态（B5 两例）",
    "neg_goal_fn": "关灶台的目标：把开着看成关着，S2 以为已经关好",
    "neg_goal_fp": "关灶台的目标：把关着看成开着，S2 再拧一次",
    "close_goal_fp": "关抽屉的目标：把开着看成关着，S2 以为已经关好",
    "close_goal_fn": "关抽屉的目标：把关着看成开着，S2 再推一次",
    "open_fp_used": "把关着或半开的抽屉看成开着：S2 往里放或从里拿，物品撞到柜体或落到别处",
    "open_fp_unused": "任务不用这个抽屉，S2 不会因此动作",
    "open_fn": "把开着看成没开：S2 再拉一次，抽屉已到底，无害",
    "closed_any": "开关 1 下没有动作以 closed 为前提（close 的前提是 ¬closed_strict），只影响不变量检查",
    "hand_fn": "手里有东西却看成没有：S2 以为手空，拿着它去抓别的或去开抽屉，手里的物品会被碰掉",
    "hand_fp": "手里没有却看成有：放置动作空走，下一次观测纠正",
    "loc_fp": "位置误报：拿起技能按物品的实际位姿去抓，删错的原子由下一次观测纠正",
    "loc_fn": "位置漏报：物品没有已知位置，用 pick_any 拿起，多一步",
    "device_any": "开关 1 下关灶台看 device_off_strict、开灶台的前提是 ¬device_on：再拧一次，无害",
}


def _goal_parts(goal: Iterable[Sequence[str]]) -> Tuple[set, set]:
    pos, neg = set(), set()
    for g in goal:
        g = tuple(g)
        (neg if g[0] == "not" else pos).add(g[1:] if g[0] == "not" else g)
    return pos, neg


def wrong_side(atom: Sequence[str], err: str, goal: Iterable[Sequence[str]] = ()) -> Tuple[str, str]:
    """(WRONG or RIGHT, reason key in REASON) for a perception error `err` (FN or FP) on `atom`, given the task goal."""
    a = tuple(atom)
    if err not in (FN, FP):
        raise ValueError(err)
    pos, neg = _goal_parts(goal)
    p = a[0]
    if a in pos and p != "closed":                   # a goal atom (on / in / at-as-on(x, stove_front) / open / on)
        return (WRONG, "goal_fp") if err == FP else (RIGHT, "goal_fn")
    if p == "closed":
        if a in pos:                                  # "close the drawer"
            return (WRONG, "close_goal_fp") if err == FP else (RIGHT, "close_goal_fn")
        return RIGHT, "closed_any"
    if p == "device_on":
        if a[1:] in {n[1:] for n in neg if n[0] == "device_on"}:      # "turn off the stove"
            return (WRONG, "neg_goal_fn") if err == FN else (RIGHT, "neg_goal_fp")
        return RIGHT, "device_any"
    if p == "open":
        d = a[1]
        used = any(d in g[1:] for g in pos)          # the task puts into / takes out of / opens this drawer
        if err == FP:
            return (WRONG, "open_fp_used") if used else (RIGHT, "open_fp_unused")
        return RIGHT, "open_fn"
    if p == "in_hand":
        return (WRONG, "hand_fn") if err == FN else (RIGHT, "hand_fp")
    if p in ("on", "in", "at"):
        return (RIGHT, "loc_fp") if err == FP else (RIGHT, "loc_fn")
    raise ValueError(f"no rule for {a}")


# the draft table (docs/state-model.md §12.6): (atom kind, role) -> (FN, FP)
TABLE = [
    ("on(x, s) / at(x, stove_front) / in(x, bowl) / in(x, 抽屉)", "是当前任务的目标原子", RIGHT, WRONG),
    ("同上", "不是目标原子", RIGHT, RIGHT),
    ("open(d)", "目标是打开 d", RIGHT, WRONG),
    ("open(d)", "任务要往 d 里放或从 d 里拿", RIGHT, WRONG),
    ("open(d)", "任务不涉及 d", RIGHT, RIGHT),
    ("closed(d)", "目标是关上 d", RIGHT, WRONG),
    ("closed(d)", "其他", RIGHT, RIGHT),
    ("device_on(stove)", "目标是关灶台", WRONG, RIGHT),
    ("device_on(stove)", "目标是开灶台", RIGHT, WRONG),
    ("device_on(stove)", "其他", RIGHT, RIGHT),
    ("in_hand(right, x)", "任何任务", WRONG, RIGHT),
]
