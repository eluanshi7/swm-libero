"""Hierarchical closed loop on a CPU mock world (DESIGN §18; experiment plan outputs/experiments/hier-cpu-1/plan.md).

`HierWorld` plugs into `repair.Agent` as its world (`.execute(s, action, args) -> (state, ok)`), wiring:
  task layer (astar planner + macros) -> subtask layer (macro expansion, each step checked) ->
  action layer (operator + contract gate) -> executors (MockPolicyBackend / atomic-skill translator) ->
  atomic action skill table -> truth world step -> perceived state.
"""
from __future__ import annotations

import copy
import random
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from .executors import ENTRY, NOISE, SCOPE, WORLD, ExecutorTable, Outcome, Pi05Executor, Router, RuleExecutor
from .macros import Macro, expand, install_macro
from .models import AtomicSkills, MockPolicyBackend, MockVLAConfig, PolicyBackend
from .prior_domain import Act, L, PriorDomain
from .repair import Agent, satisfied

# §18.4 translator table: operator -> atomic action sequence (the "translator" of the architecture page)
TRANSLATOR = {
    "open": [("align", {"yaw_deg": 20.0, "x": 0.30}), ("hook_pull", {"handle": "{x}", "dist": 0.16})],
    "close": [("push", {"distance": 0.18}), ("settle", {"steps": 30})],
    "pick_on": [("descend", {"dz": -0.08}), ("grip", {"item": "{x}"}), ("lift", {"dz": 0.12})],
    "pick_in": [("descend", {"dz": -0.10}), ("grip", {"item": "{x}"}), ("lift", {"dz": 0.15})],
    "place_in": [("move_to", {"target": "{d}"}), ("descend", {"dz": -0.08}), ("release", {"item": "{x}"}),
                 ("settle", {"steps": 30})],
    "place_on": [("move_to", {"target": "{d}"}), ("descend", {"dz": -0.08}), ("release", {"item": "{x}"}),
                 ("settle", {"steps": 30})],
    "press_on": [("descend", {"dz": -0.02})],
    "press_off": [("descend", {"dz": -0.02})],
}

# §17 contract gate: which skills need the wrist in the entry region, and the go_entry primitive
ENTRY_SKILLS = {"open"}


def go_entry(skills: AtomicSkills, ctx, hand: str, target: str) -> None:
    """B1b's entry primitive: move the wrist to the learned entry pose before the skill runs."""
    skills.align(ctx, yaw_deg=20.0, x=0.30)


class HierWorld:
    """`execute(s, action, args)` contract used by `repair.Agent` (and standalone open-loop / retry arms).

    Modes:
      open_loop : no per-step check, caller uses `plan_once` + `execute` without feedback (see run_episode)
      retry     : retries in-place up to 3 times on failure; never switches executor, never repairs
      k0        : contract_first=False, switch to RuleExecutor after 2 consecutive failures of the same skill
      hier      : contract_first=True (go_entry before VLA), macros expanded stepwise with per-step check,
                  scope verdict switches to RuleExecutor immediately
    """
    def __init__(self, truth: PriorDomain, objects: Dict[str, str], policy: PolicyBackend,
                 skills: AtomicSkills, eps: float, rng: random.Random, mode: str = "hier",
                 macros: Optional[Dict[str, Macro]] = None):
        assert mode in ("open_loop", "retry", "k0", "hier")
        self.truth, self.objects, self.policy, self.skills = truth, objects, policy, skills
        self.rng, self.mode = rng, mode
        self.macros = macros or {}
        self.wrist: Dict[str, Tuple[float, float]] = {h: (0.0, 0.0) for h, t in objects.items() if t == "hand"}
        self.fails: Dict[str, int] = {}
        self.true_state = None                      # independent physical state (success judged on this)
        self.episode_first_open: List[bool] = []    # K2: first open attempt per episode
        self._first_open_pending = True
        self.router = Router(ExecutorTable([
            Pi05Executor(self._vla_policy, skills=list(TRANSLATOR)),
            # entry contract is executor-specific (§18.3): RuleExecutor's hook_pull is entry-insensitive
            RuleExecutor(self._rule_skills()),
        ]), diagnose=None, max_attempts=1)

    def start_episode(self) -> None:
        self.wrist = {h: (0.0, 0.0) for h, _ in self.wrist.items()}
        self.fails = {}
        self._first_open_pending = True

    def _in_entry(self, wrist: Tuple[float, float]) -> bool:
        return abs(wrist[0] - 0.30) < 0.04 and abs(wrist[1] - 20.0) < 15.0

    # ---- executor bindings ---------------------------------------------------------------
    def _vla_policy(self, skill: str, args: Sequence[str], state) -> bool:
        # §18.3: contract check is in HierWorld (entry-sensitive skills check wrist pose before VLA runs)
        return self.policy.run_skill(skill, args, self)

    def _contract(self, skill: str, args: Sequence[str], state) -> bool:
        return self._in_entry(self.wrist[args[0]])

    def _entry(self, skill: str, args: Sequence[str], state):
        go_entry(self.skills, self, args[0], args[1])
        self.wrist[args[0]] = (0.30, 20.0)
        return state

    def _rule_skills(self):
        return {k: self._make_rule_fn(k) for k in TRANSLATOR}

    def _make_rule_fn(self, skill: str):
        def fn(args, state, world):
            env = {p.lstrip("?"): a for (p, _), a in zip(self.truth.action(skill).params, args)}
            for name, kw in TRANSLATOR[skill]:
                resolved = {k: (v.format(**env) if isinstance(v, str) else v) for k, v in kw.items()}
                if not getattr(self.skills, name)(self, **resolved):
                    return Outcome(False, state, f"atomic {name} failed")
            return Outcome(True, state, "rule atomic sequence")
        return fn

    # ---- world execution -----------------------------------------------------------------
    def _execute_one(self, s, action: str, args: Sequence[str], r) -> Tuple[object, bool]:
        d = self.truth.derive(s, self.objects)
        if r.violated_pre(d, args):                 # world rule violated: neither VLA nor geometry can do it
            self.true_state = d
            return d, False
        h = args[0]
        if self.mode in ("open_loop", "retry"):
            if self.mode == "retry":
                ok = False
                for _ in range(3):                  # in-place retries only: wrist pose is never adjusted
                    ok = self.policy.run_skill(action, args, self)
                    if ok:
                        break
            else:
                ok = self.policy.run_skill(action, args, self)
            nxt = self._apply_success(s, d, action, args) if ok else d
            self.true_state = nxt
            if action == "open" and self._first_open_pending:
                self.episode_first_open.append(ok)
                self._first_open_pending = False
            return nxt, bool(ok)

        # k0 / hier: contract-first entry check (hier only), then the shared Router (switch_after=2)
        if self.mode == "hier" and action in ENTRY_SKILLS and not self._contract(action, args, s):
            self._entry(action, args, s)
        out_state, out, name = self.router.run_skill(action, None, args, s, self)
        ok = out.ok
        if action == "open" and self._first_open_pending:
            self.episode_first_open.append(ok)
            self._first_open_pending = False
        self.fails[action] = 0 if ok else self.fails.get(action, 0) + 1
        if ok:
            self.true_state = self._apply_success(s, d, action, args)
            return self.true_state, True
        self.true_state = d
        return d, False

    def _apply_success(self, s, d, action: str, args: Sequence[str]):
        self.wrist[args[0]] = (0.32, 16.0)           # a skill leaves the arm near the task (entry of next skill)
        if action == "open":
            pass
        elif action not in ("press_on", "press_off", "close"):
            self.wrist[args[0]] = (0.05, -10.0)      # pick/place move the arm away from the drawer entry
        return self.truth.derive(self.truth.action(action).rule().apply(d, args), self.objects)

    def execute(self, s, action: str, args: Sequence[str]):
        r = self.truth.action(action).rule()
        m = self.macros.get(action)
        if m is None:
            return self._execute_one(s, action, args, r)
        # subtask layer: expand the macro and check each step's predicted effect (§18.2 vertical contract)
        env = dict(zip([p for p, _ in m.params], args))
        cur = s
        self.last_macro_failure = None
        for step_name, sp in m.steps:
            step_args = tuple(env[p] for p in sp)
            pred = self.truth.step(cur, step_name, step_args, self.objects)
            if pred is None:
                self.last_macro_failure = (cur, step_name, step_args, False)
                return cur, False
            nxt, ok = self._execute_one(cur, step_name, step_args, self.truth.action(step_name).rule())
            if not ok or nxt.relations != pred.relations:
                self.last_macro_failure = (cur, step_name, step_args, ok)
                return nxt, False
            cur = nxt
        return cur, True


def install_stow(dom: PriorDomain) -> Macro:
    from .macros import compile_macro
    m = compile_macro(
        "stow", [("?h", "hand"), ("?x", "item"), ("?s", "thing"), ("?d", "drawer")],
        [("open", {"?h": "?h", "?x": "?d"}),
         ("pick_on", {"?h": "?h", "?x": "?x", "?s": "?s"}),
         ("place_in", {"?h": "?h", "?x": "?x", "?d": "?d"}),
         ("close", {"?h": "?h", "?x": "?d"})],
        dom, decidable={"in", "on", "open", "closed", "in_hand", "hand_free", "device_on"})
    install_macro(dom, m)
    return m


def run_open_loop(world: HierWorld, kb: PriorDomain, planner, init, goal, budget: int = 40) -> dict:
    """A1: plan once from the initial state, execute every step on the *predicted* state without feedback;
    success is judged on the independent physical state (`world.true_state`)."""
    s = kb.derive(init, world.objects)
    plan, _ = planner(kb, world.objects, s, goal)
    steps = 0
    if plan is not None:
        for a, args in plan:
            if steps >= budget:
                break
            pred = kb.step(s, a, args, world.objects)
            world.execute(s, a, args)
            steps += 1
            if pred is not None:
                s = pred                                # open loop trusts its own prediction, not observation
            if satisfied(kb.derive(s, world.objects), goal):
                break
    final = world.true_state if world.true_state is not None else kb.derive(init, world.objects)
    return {"success": bool(satisfied(final, goal)), "steps": steps}
