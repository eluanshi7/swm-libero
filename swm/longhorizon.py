"""Long-horizon evaluation, part 1 (DESIGN §10.5): task success vs task length — SWM closed loop vs
open-loop execution, with an unreliable executor and exogenous disturbances. No LLM involved.

World: prior domain v0.1 (bimanual) + the two microwave interlocks learned in §8.2, in a larger kitchen.
The knowledge base equals the true rules, so the experiment isolates *execution*: what goes wrong is
the executor (a step fails with probability 1-p) and the world (after each step, with probability q a
person changes something). Tasks are random compositions of goal modules; their length L is the length
of the nominal plan.

Methods (same knowledge base, same planner):
  open_loop    plan once, execute every step blindly (an end-to-end policy chaining skills)
  step_retry   each skill checks its own success and retries up to 3 times; never replans
  swm          observe after every step, compare with the prediction, replan from the observed state on
               any deviation; finish only when the goal holds
"""
from __future__ import annotations

import json
import math
import os
import random
import sys
import time
from typing import Dict, List, Optional, Tuple

from .pddl import AXIOM_SAFE_SEARCH, fast_downward, find_fast_downward, write_domain, write_problem
from .prior_domain import L, PriorDomain
from .repair import astar_plan, satisfied
from .state import SymbolicState

Goal = List[Tuple[str, ...]]
Step = Tuple[str, Tuple[str, ...]]
METHODS = ("open_loop", "step_retry", "swm")

ITEMS = ["bowl", "plate", "apple", "spoon", "fork", "banana", "cup", "mug", "towel", "bottle", "cap"]
STORABLE = ["bowl", "plate", "apple", "spoon", "fork", "banana"]
OBJECTS = {"left": "hand", "right": "hand", **{x: "item" for x in ITEMS},
           "table": "fixture", "drawer": "fixture", "microwave": "fixture", "button": "fixture",
           "hook": "fixture", "basket": "fixture", "water": "material"}
OPENABLE = ("drawer", "microwave")


def knowledge_base() -> PriorDomain:
    kb = PriorDomain()
    kb.action("open").pre.append(L("not", "device_on", "?x", s="intervened", src="repair", note="§8.2 F1"))
    kb.action("press_on").pre.append(L("not", "open", "?dev", s="intervened", src="repair", note="§8.2 长任务演示"))
    kb.invalidate()
    return kb


def scene(rng: Optional[random.Random] = None) -> SymbolicState:
    rng = rng or random.Random(0)
    st = {("graspable", x) for x in ITEMS}
    st |= {("surface", "table"), ("openable", "drawer"), ("openable", "microwave"), ("containable", "drawer"),
           ("containable", "microwave"), ("containable", "basket"), ("containable", "cup"), ("containable", "bottle"),
           ("mates", "cap", "bottle"), ("pressable", "button"), ("controls", "button", "microwave"),
           ("hook", "hook"), ("flexible", "towel")}
    st |= {("can_place", x, "table") for x in ITEMS}
    st |= {("can_place", x, c) for x in STORABLE for c in ("drawer", "basket")}
    st |= {("can_place", x, "microwave") for x in ("cup", "mug", "bowl", "plate")}
    st |= {("in_reach", h, x) for h in ("left", "right") for x, t in OBJECTS.items() if t in ("item", "fixture")}
    dyn = {("on", x, "table") for x in ITEMS if x != "cap"}
    dyn |= {("screwed", "cap", "bottle"), ("contains", "bottle", "water"), ("closed", "drawer"), ("closed", "microwave")}
    if rng.random() < 0.5:
        dyn.add(("device_on", "microwave"))
    return SymbolicState(frozenset(st | dyn))


# ------------------------------------------------------------------------------ tasks

def sample_goal(rng: random.Random) -> Goal:
    """A random composition of goal modules (each item used by at most one module)."""
    goal: Goal = []
    free = list(STORABLE)
    rng.shuffle(free)
    n_drawer = rng.randint(0, 4)
    n_basket = rng.randint(0, 3)
    for x in free[:n_drawer]:
        goal.append(("in", x, "drawer"))
    if n_drawer:
        goal.append(("closed", "drawer"))
    for x in free[n_drawer:n_drawer + n_basket]:
        goal.append(("in", x, "basket"))
    if rng.random() < 0.5:
        goal += [("in", "mug", "microwave"), ("closed", "microwave"), ("device_on", "microwave")]
    elif rng.random() < 0.5:
        goal.append(("hanging", "mug", "hook"))
    if rng.random() < 0.5:
        goal += [("contains", "cup", "water"), ("screwed", "cap", "bottle"), ("on", "bottle", "table")]
    if rng.random() < 0.5:
        goal.append(("folded", "towel"))
    return goal


class Planner:
    """Fast Downward (lama-first) on the PDDL export; weighted A* in-process if FD is unavailable."""

    def __init__(self, kb: PriorDomain, objects: Dict[str, str]):
        self.kb, self.objects = kb, objects
        self.fd = find_fast_downward() is not None
        self.domain = write_domain(kb.pddl()) if self.fd else None
        self.calls, self.seconds = 0, 0.0

    def __call__(self, s: SymbolicState, goal: Goal) -> Optional[List[Step]]:
        t0 = time.time()
        self.calls += 1
        try:
            if self.fd:
                prob = write_problem(self.kb.pddl(), "t", self.objects, SymbolicState(s.relations), goal)
                res = fast_downward(self.domain, prob, search=AXIOM_SAFE_SEARCH, timeout=120)
                return [(a, tuple(args)) for a, args in res.plan] if res.plan is not None else None
            return astar_plan(self.kb, self.objects, s, goal)[0]
        finally:
            self.seconds += time.time() - t0


# ------------------------------------------------------------------------------ world: executor + people

def execute(kb: PriorDomain, objects, s: SymbolicState, a: str, args, p: float, rng: random.Random):
    """The true rules (= KB here) with an unreliable executor: a step fails with prob 1-p (no change)."""
    d = kb.derive(s, objects)
    r = kb.action(a).rule()
    if r.violated_pre(d, args) or rng.random() >= p:
        return d, False
    return kb.derive(r.apply(d, args), objects), True


def disturbances(s: SymbolicState) -> List[Tuple[str, Tuple[str, ...]]]:
    """What a person nearby could do now (never touches what a hand holds)."""
    R = s.relations
    ev = [("close", (c,)) for c in OPENABLE if ("open", c) in R]
    ev += [("take_out", (a[1], a[2])) for a in R if a[0] == "in" and a[2] in ("drawer", "microwave", "basket")
           and ("closed", a[2]) not in R]
    ev += [("knock_off", (a[1], a[2])) for a in R if a[0] == "hanging"]
    ev += [("switch_off", (a[1],)) for a in R if a[0] == "device_on"]
    ev += [("unfold", (a[1],)) for a in R if a[0] == "folded"]
    return sorted(ev)


def disturb(kb: PriorDomain, objects, s: SymbolicState, rng: random.Random):
    ev = disturbances(s)
    if not ev:
        return s, None
    kind, args = rng.choice(ev)
    R = set(s.relations)
    if kind == "close":
        R -= {("open", args[0])}
        R |= {("closed", args[0])}
    elif kind == "take_out":
        R -= {("in", args[0], args[1])}
        R |= {("on", args[0], "table")}
    elif kind == "knock_off":
        R -= {("hanging", args[0], args[1])}
        R |= {("on", args[0], "table")}
    elif kind == "switch_off":
        R -= {("device_on", args[0])}
    elif kind == "unfold":
        R -= {("folded", args[0])}
    return kb.derive(SymbolicState(frozenset(R)), objects), (kind, args)


# ------------------------------------------------------------------------------ methods

def run(method: str, kb: PriorDomain, objects, init: SymbolicState, goal: Goal, nominal: List[Step],
        planner: Planner, p: float, q: float, rng: random.Random, budget: int) -> dict:
    s = kb.derive(init, objects)
    steps = fails = replans = events = 0

    def after_step(st):
        nonlocal events
        if rng.random() < q:
            st2, ev = disturb(kb, objects, st, rng)
            if ev:
                events += 1
                return st2
        return st

    if method in ("open_loop", "step_retry"):
        tries = 1 if method == "open_loop" else 3
        for a, args in nominal:
            for _ in range(tries):
                if steps >= budget:
                    break
                s, ok = execute(kb, objects, s, a, args, p, rng)
                steps += 1
                fails += not ok
                s = after_step(s)
                if ok:
                    break
        return {"success": satisfied(s, goal), "steps": steps, "fails": fails, "replans": 0, "events": events}

    plan = list(nominal)
    while steps < budget:
        if satisfied(s, goal):
            break
        if not plan:                                   # plan finished but the goal does not hold
            plan = planner(s, goal) or []
            replans += 1
            if not plan:
                break
        a, args = plan.pop(0)
        pred = kb.step(s, a, args, objects)
        s2, ok = execute(kb, objects, s, a, args, p, rng)
        steps += 1
        fails += not ok
        s3 = after_step(s2)
        if not ok or pred is None or s3.relations != pred.relations:
            plan = planner(s3, goal) or []             # deviation: replan from the observed state
            replans += 1
        s = s3
    return {"success": satisfied(s, goal), "steps": steps, "fails": fails, "replans": replans, "events": events}


# ------------------------------------------------------------------------------ experiment

BINS = [(1, 5), (6, 10), (11, 15), (16, 20), (21, 30)]


def make_tasks(per_bin: int, seed: int, kb: PriorDomain, planner: Planner) -> List[dict]:
    rng = random.Random(seed)
    tasks, counts, tries = [], {b: 0 for b in BINS}, 0
    while min(counts.values()) < per_bin and tries < per_bin * 400:
        tries += 1
        init = scene(rng)
        goal = sample_goal(rng)
        if not goal or satisfied(kb.derive(init, OBJECTS), goal):
            continue
        plan = planner(init, goal)
        if not plan:
            continue
        b = next((b for b in BINS if b[0] <= len(plan) <= b[1]), None)
        if b is None or counts[b] >= per_bin:
            continue
        ok, why = kb.validate(init, plan, goal, OBJECTS)
        assert ok, why
        counts[b] += 1
        tasks.append({"id": len(tasks), "init": init, "goal": goal, "plan": plan, "L": len(plan), "bin": b})
    return tasks


def experiment(per_bin: int = 40, seed: int = 0, ps=(1.0, 0.95, 0.9, 0.8), qs=(0.0, 0.05, 0.1),
               outdir: str = "docs/longhorizon", shard: str = "0/1") -> dict:
    """shard="i/k" runs only tasks with index % k == i and writes to "<outdir>.shard<i>-of-<k>"
    (default "0/1" = unchanged behavior: all tasks, <outdir>). Run k shards in parallel, then
    `python -m swm.longhorizon merge=<k>` to recombine into <outdir>."""
    kb = knowledge_base()
    planner = Planner(kb, OBJECTS)
    t0 = time.time()
    tasks = make_tasks(per_bin, seed, kb, planner)
    si, sk = (int(x) for x in shard.split("/"))
    if sk > 1:
        tasks = [t for j, t in enumerate(tasks) if j % sk == si]
        outdir = f"{outdir}.shard{si}-of-{sk}"
    print(f"{len(tasks)} tasks in {time.time() - t0:.0f}s (planner calls {planner.calls})", flush=True)
    rows = []
    for p in ps:
        for q in qs:
            for m in METHODS:
                for t in tasks:
                    rng = random.Random(f"{seed}-{t['id']}-{p}-{q}")   # deterministic per (task, p, q)
                    budget = 3 * t["L"] + 10
                    r = run(m, kb, OBJECTS, t["init"], t["goal"], t["plan"], planner, p, q, rng, budget)
                    rows.append({"method": m, "p": p, "q": q, "task": t["id"], "L": t["L"], "bin": list(t["bin"]), **r})
            print(f"p={p} q={q} done ({time.time() - t0:.0f}s, planner {planner.calls} calls)", flush=True)
    out = {"config": {"per_bin": per_bin, "seed": seed, "ps": list(ps), "qs": list(qs), "bins": BINS,
                      "planner": "Fast Downward（lazy greedy + FF，否定公理近似）" if planner.fd else "weighted A*",
                      "budget": "3L + 10 steps"},
           "tasks": [{"id": t["id"], "L": t["L"], "goal": [list(g) for g in t["goal"]]} for t in tasks],
           "rows": rows, "summary": summarize(rows)}
    _write_outputs(outdir, out)
    return out


def _write_outputs(outdir: str, out: dict) -> None:
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, "curve-v0.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    with open(os.path.join(outdir, "curve-v0.md"), "w", encoding="utf-8") as f:
        f.write(report(out))
    with open(os.path.join(outdir, "curve-v0.html"), "w", encoding="utf-8") as f:
        f.write(chart_html(out))


def merge_shards(outdir: str = "docs/longhorizon", k: int = 1) -> dict:
    """Recombine <outdir>.shard<i>-of-<k> (i = 0..k-1) into <outdir>: concatenate rows,
    recompute the summary, write curve-v0.{json,md,html}. Requires all k shards to have run
    with the same per_bin/seed/ps/qs."""
    parts = []
    for i in range(k):
        with open(os.path.join(f"{outdir}.shard{i}-of-{k}", "curve-v0.json"), encoding="utf-8") as f:
            parts.append(json.load(f))
    out = {"config": {**parts[0]["config"], "shard": f"merged/{k}"},
           "tasks": [t for p in parts for t in p["tasks"]],
           "rows": [r for p in parts for r in p["rows"]]}
    out["rows"].sort(key=lambda r: (r["p"], r["q"], r["method"], r["task"]))
    out["summary"] = summarize(out["rows"])
    _write_outputs(outdir, out)
    print(f"merged {k} shards -> {outdir} ({len(out['rows'])} rows)", flush=True)
    return out


def wilson(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    ph = k / n
    d = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / d
    h = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def summarize(rows: List[dict]) -> List[dict]:
    groups: Dict[tuple, List[dict]] = {}
    for r in rows:
        groups.setdefault((r["p"], r["q"], r["method"], tuple(r["bin"])), []).append(r)
    out = []
    for (p, q, m, b), xs in sorted(groups.items()):
        k = sum(x["success"] for x in xs)
        lo, hi = wilson(k, len(xs))
        out.append({"p": p, "q": q, "method": m, "bin": list(b), "n": len(xs), "success": k / len(xs),
                    "ci": [lo, hi], "mean_L": sum(x["L"] for x in xs) / len(xs),
                    "steps": sum(x["steps"] for x in xs) / len(xs), "replans": sum(x["replans"] for x in xs) / len(xs),
                    "events": sum(x["events"] for x in xs) / len(xs)})
    return out


def report(out: dict) -> str:
    cfg = out["config"]
    MZ = {"open_loop": "开环", "step_retry": "单步重试", "swm": "SWM 闭环"}
    lines = ["# 长任务：成功率随任务步数（SWM 对比开环，无大模型）", "",
             f"由 `python -m swm.longhorizon` 生成。规划器：{cfg['planner']}；每个步数区间 {cfg['per_bin']} 个任务；"
             f"步数预算 {cfg['budget']}；p = 每一步执行成功率，q = 每一步之后发生外部扰动的概率。知识库与真实规则一致。", ""]
    S = out["summary"]
    for p in cfg["ps"]:
        for q in cfg["qs"]:
            lines += [f"## p = {p}，q = {q}", "",
                      "| 步数区间 | 平均步数 L | " + " | ".join(MZ[m] for m in METHODS) + " | SWM 平均重规划 |",
                      "|---|---|" + "---|" * len(METHODS) + "---|"]
            for b in cfg["bins"]:
                cells, rp, mL = [], "", ""
                for m in METHODS:
                    r = next((x for x in S if x["p"] == p and x["q"] == q and x["method"] == m and x["bin"] == list(b)), None)
                    if r is None:
                        cells.append("—")
                        continue
                    cells.append(f"{100 * r['success']:.0f}% [{100 * r['ci'][0]:.0f}, {100 * r['ci'][1]:.0f}]")
                    mL = f"{r['mean_L']:.1f}"
                    if m == "swm":
                        rp = f"{r['replans']:.1f}"
                lines.append(f"| {b[0]}–{b[1]} | {mL} | " + " | ".join(cells) + f" | {rp} |")
            lines.append("")
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------------------ chart

CHART_TEMPLATE = r"""<!doctype html>
<html lang="zh"><head><meta charset="utf-8"><title>长任务：成功率随任务步数</title>
<style>
.viz-root{--s-swm:light-dark(#2a78d6,#3987e5);--s-retry:light-dark(#eb6834,#d95926);--s-open:light-dark(#1baf7a,#199e70);
  --grid:light-dark(#e1e0d9,#2c2c2a);--axis:light-dark(#c3c2b7,#383835);--muted-ink:#898781;
  font-family:var(--font-sans,system-ui,-apple-system,"PingFang SC",sans-serif);color:var(--foreground,#0b0b0b);
  background:var(--background,#fcfcfb);padding:14px 16px 10px;font-size:13px}
.viz-root h1{font-size:15px;margin:0 0 4px;font-weight:600}
.viz-root .sub{color:var(--muted-foreground,#52514e);margin:0 0 10px;line-height:1.5}
.legend{display:flex;gap:18px;flex-wrap:wrap;margin:0 0 8px;color:var(--foreground,#0b0b0b)}
.legend span{display:inline-flex;align-items:center;gap:6px}
.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px 14px}
.panel{background:var(--card,#fcfcfb);border:1px solid var(--border,#e1e0d9);border-radius:8px;padding:6px 6px 2px;position:relative}
.panel .t{font-size:12px;color:var(--muted-foreground,#52514e);margin:0 0 2px 4px}
svg text{fill:var(--muted-foreground,#52514e);font-size:10.5px}
.tip{position:absolute;pointer-events:none;background:var(--popover,#fff);color:var(--popover-foreground,#0b0b0b);
  border:1px solid var(--border,#e1e0d9);border-radius:6px;padding:6px 8px;font-size:12px;line-height:1.5;box-shadow:0 2px 8px rgba(0,0,0,.12);display:none;z-index:2;white-space:nowrap}
details{margin-top:10px}summary{cursor:pointer;color:var(--muted-foreground,#52514e)}
table{border-collapse:collapse;margin-top:6px;font-size:12px}th,td{border-bottom:1px solid var(--border,#e1e0d9);padding:3px 8px;text-align:right}
th:first-child,td:first-child{text-align:left}
</style></head>
<body><div class="viz-root" id="root">
<h1>长任务：任务成功率随任务步数（SWM 闭环 / 单步重试 / 开环）</h1>
<p class="sub">__SUB__</p>
<div class="legend" id="legend"></div>
<div class="grid" id="grid"></div>
<details><summary>数据表（每格：成功率 [95% 置信区间]，n = 任务数）</summary><div id="table"></div></details>
</div>
<script>
const DATA = __DATA__;
const SERIES = [["swm","SWM 闭环","--s-swm","circle"],["step_retry","单步重试","--s-retry","square"],["open_loop","开环","--s-open","triangle"]];
const ROWS = __ROWS__, COLS = __COLS__;
const W = 300, H = 200, M = {l: 34, r: 10, t: 8, b: 36}, XMAX = __XMAX__;
const ns = "http://www.w3.org/2000/svg";
const el = (n, a, p) => { const e = document.createElementNS(ns, n); for (const k in a) e.setAttribute(k, a[k]); p && p.appendChild(e); return e; };
const X = v => M.l + (W - M.l - M.r) * v / XMAX, Y = v => M.t + (H - M.t - M.b) * (1 - v);
const pick = (p, q, m) => DATA.filter(r => r.p === p && r.q === q && r.method === m).sort((a, b) => a.mean_L - b.mean_L);
function marker(shape, x, y, g, col) {
  const ring = "var(--card,#fcfcfb)";
  if (shape === "circle") return el("circle", {cx: x, cy: y, r: 4.2, fill: col, stroke: ring, "stroke-width": 2}, g);
  if (shape === "square") return el("rect", {x: x - 4, y: y - 4, width: 8, height: 8, rx: 1.5, fill: col, stroke: ring, "stroke-width": 2}, g);
  return el("path", {d: `M${x},${y - 5} L${x + 4.6},${y + 3.6} L${x - 4.6},${y + 3.6} Z`, fill: col, stroke: ring, "stroke-width": 2, "stroke-linejoin": "round"}, g);
}
const lg = document.getElementById("legend");
for (const [, name, v, shape] of SERIES) {
  const s = document.createElement("span"); const svg = el("svg", {width: 26, height: 12}, s);
  el("line", {x1: 1, y1: 6, x2: 25, y2: 6, stroke: `var(${v})`, "stroke-width": 2}, svg); marker(shape, 13, 6, svg, `var(${v})`);
  s.appendChild(document.createTextNode(name)); lg.appendChild(s);
}
{ const s = document.createElement("span"); const svg = el("svg", {width: 26, height: 12}, s);
  el("line", {x1: 1, y1: 6, x2: 25, y2: 6, stroke: "var(--muted-ink)", "stroke-width": 1.5, "stroke-dasharray": "4 3"}, svg);
  s.appendChild(document.createTextNode("开环理论值 pᴸ（q = 0）")); lg.appendChild(s); }
const grid = document.getElementById("grid"); grid.style.gridTemplateColumns = `repeat(${COLS.length}, minmax(0, 1fr))`;
for (const p of ROWS) for (const q of COLS) {
  const panel = document.createElement("div"); panel.className = "panel";
  panel.innerHTML = `<div class="t">执行成功率 p = ${p} · 扰动概率 q = ${q}</div>`;
  const svg = el("svg", {viewBox: `0 0 ${W} ${H}`, width: "100%"}, panel);
  for (const v of [0, .25, .5, .75, 1]) {
    el("line", {x1: M.l, x2: W - M.r, y1: Y(v), y2: Y(v), stroke: v === 0 ? "var(--axis)" : "var(--grid)", "stroke-width": 1}, svg);
    el("text", {x: M.l - 5, y: Y(v) + 3.5, "text-anchor": "end"}, svg).textContent = `${v * 100}%`;
  }
  for (const v of __XTICKS__) el("text", {x: X(v), y: H - M.b + 13, "text-anchor": "middle"}, svg).textContent = v;
  el("text", {x: (M.l + W - M.r) / 2, y: H - 3, "text-anchor": "middle"}, svg).textContent = "任务步数 L";
  if (q === 0 && p < 1) {
    let d = ""; for (let L = 1; L <= XMAX; L += 0.5) d += `${d ? "L" : "M"}${X(L)},${Y(Math.pow(p, L))}`;
    el("path", {d, fill: "none", stroke: "var(--muted-ink)", "stroke-width": 1.5, "stroke-dasharray": "4 3"}, svg);
  }
  for (const [m, , v] of SERIES) {
    const pts = pick(p, q, m); if (!pts.length) continue;
    const band = pts.map(r => `${X(r.mean_L)},${Y(r.ci[1])}`).concat(pts.slice().reverse().map(r => `${X(r.mean_L)},${Y(r.ci[0])}`));
    el("polygon", {points: band.join(" "), fill: `var(${v})`, opacity: 0.09}, svg);
  }
  for (const [m, , v, shape] of SERIES.slice().reverse()) {          // SWM drawn last = on top where lines coincide
    const pts = pick(p, q, m); if (!pts.length) continue;
    el("polyline", {points: pts.map(r => `${X(r.mean_L)},${Y(r.success)}`).join(" "), fill: "none", stroke: `var(${v})`, "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round"}, svg);
    for (const r of pts) marker(shape, X(r.mean_L), Y(r.success), svg, `var(${v})`);
  }
  const cross = el("line", {y1: M.t, y2: H - M.b, stroke: "var(--axis)", "stroke-width": 1, visibility: "hidden"}, svg);
  const tip = document.createElement("div"); tip.className = "tip"; panel.appendChild(tip);
  const bins = pick(p, q, "swm");
  svg.addEventListener("mousemove", e => {
    const b = svg.getBoundingClientRect(), x = (e.clientX - b.left) * W / b.width;
    let best = bins[0]; for (const r of bins) if (Math.abs(X(r.mean_L) - x) < Math.abs(X(best.mean_L) - x)) best = r;
    cross.setAttribute("x1", X(best.mean_L)); cross.setAttribute("x2", X(best.mean_L)); cross.setAttribute("visibility", "visible");
    const rows = SERIES.map(([m, name]) => { const r = pick(p, q, m).find(z => z.bin[0] === best.bin[0]);
      return r ? `${name}：<b>${(100 * r.success).toFixed(0)}%</b> <span style="opacity:.7">[${(100 * r.ci[0]).toFixed(0)}–${(100 * r.ci[1]).toFixed(0)}]</span>` : ""; });
    tip.innerHTML = `步数 ${best.bin[0]}–${best.bin[1]}（平均 ${best.mean_L.toFixed(1)}，n = ${best.n}）<br>${rows.join("<br>")}`
      + (q === 0 && p < 1 ? `<br><span style="opacity:.7">理论 pᴸ ≈ ${(100 * Math.pow(p, best.mean_L)).toFixed(0)}%</span>` : "");
    tip.style.display = "block";
    const px = (X(best.mean_L) / W) * b.width; tip.style.left = Math.min(px + 12, b.width - tip.offsetWidth) + "px"; tip.style.top = "26px";
  });
  svg.addEventListener("mouseleave", () => { tip.style.display = "none"; cross.setAttribute("visibility", "hidden"); });
  grid.appendChild(panel);
}
const ps = [...new Set(DATA.map(r => r.p))].sort((a, b) => b - a), qs = [...new Set(DATA.map(r => r.q))].sort();
const binsAll = [...new Set(DATA.map(r => r.bin.join("–")))];
let html = "<table><tr><th>p</th><th>q</th><th>方法</th>" + binsAll.map(b => `<th>${b} 步</th>`).join("") + "</tr>";
for (const p of ps) for (const q of qs) for (const [m, name] of SERIES) {
  html += `<tr><td>${p}</td><td>${q}</td><td style="text-align:left">${name}</td>` + binsAll.map(b => {
    const r = DATA.find(z => z.p === p && z.q === q && z.method === m && z.bin.join("–") === b);
    return `<td>${r ? `${(100 * r.success).toFixed(0)}% [${(100 * r.ci[0]).toFixed(0)}–${(100 * r.ci[1]).toFixed(0)}] n=${r.n}` : "—"}</td>`; }).join("") + "</tr>";
}
document.getElementById("table").innerHTML = html + "</table>";
</script></body></html>"""


def chart_html(out: dict, rows=(1.0, 0.9, 0.8), cols=(0.0, 0.05, 0.1), xmax: int = 30, title: str = "",
               sub: str = "") -> str:
    cfg = out["config"]
    sub = sub or (f"每个步数区间 {cfg['per_bin']} 个随机组合任务（双臂厨房，先验领域 v0.1）；p = 执行器每一步成功的概率，"
           f"q = 每一步之后有人改动环境的概率；阴影 = 95% Wilson 置信区间；知识库与真实规则一致，所以差别只来自执行方式。"
           f"规划器：{cfg['planner']}。")
    ticks = list(range(0, xmax + 1, 5 if xmax > 15 else 2))
    html = (CHART_TEMPLATE.replace("__DATA__", json.dumps(out["summary"], ensure_ascii=False))
            .replace("__ROWS__", json.dumps(list(rows))).replace("__COLS__", json.dumps(list(cols)))
            .replace("__XMAX__", str(xmax)).replace("__XTICKS__", json.dumps(ticks)).replace("__SUB__", sub))
    if title:
        html = html.replace("长任务：任务成功率随任务步数（SWM 闭环 / 单步重试 / 开环）", title)
    return html


if __name__ == "__main__":  # pragma: no cover
    kw = {}
    for a in sys.argv[1:]:
        k, v = a.split("=")
        kw[k] = int(v) if v.isdigit() else v
    if "merge" in kw:
        merge_shards(k=kw.pop("merge"), **{k2: v for k2, v in kw.items() if k2 == "outdir"})
    else:
        experiment(**kw)
