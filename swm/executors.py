"""Executor layer (DESIGN §18.3): one interface for Pi05Executor / RuleExecutor / BotExecutor, and routing
driven by the gate3 three-way diagnosis (noise -> retry same executor; entry region -> adjust entry then retry;
out of scope -> switch executor; world-model gap -> stop, hand the failure to repair — executors never change
the world model).

Symbol-world testable: `run_skill` talks to executors through `contract_ok` / `run` only; the world and the
diagnosis callable are injected. LIBERO / pi0.5 bindings attach behind the same interface later (§18.6).

    table = ExecutorTable([Pi05Executor(policy), RuleExecutor(skills)])
    router = Router(table, diagnose=my_pool_diagnose)
    state, outcome, name = router.run_skill("pick", op, ("right", "bowl"), state, world)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

# verdicts from the gate (gate3.diagnose): what a failure MEANS, decides what routing may do
NOISE, ENTRY, SCOPE, WORLD = "noise", "entry", "scope", "world"


@dataclass
class Outcome:
    ok: bool
    state: object = None                    # observed symbolic state after the attempt
    detail: str = ""


class Executor:
    """Action-layer executor. `contract_ok` is the §17 contract gate (in_entry / fits / in_scope...)
    evaluated on the current state; `run` performs the skill (policy rollout / atomic-function calls)
    and returns the observed state. `adjust_entry` is the entry-region remedy (go_entry / funnel)."""
    name = "abstract"

    def supports(self, skill: str) -> bool:
        raise NotImplementedError

    def contract_ok(self, skill: str, args: Sequence[str], state) -> bool:
        return True

    def adjust_entry(self, skill: str, args: Sequence[str], state):
        return state

    def run(self, skill: str, args: Sequence[str], state, world=None) -> Outcome:
        raise NotImplementedError


class Pi05Executor(Executor):
    """Frozen VLA: the contract renders as a language subtask; macro granularity chosen by the
    skill-following matrix (§6.3.3). Here: a policy callable injected by the caller."""
    name = "pi05"

    def __init__(self, policy: Callable[[str, Sequence[str], object], bool], skills: Sequence[str]):
        self.policy, self.skills = policy, set(skills)

    def supports(self, skill: str) -> bool:
        return skill in self.skills

    def run(self, skill, args, state, world=None) -> Outcome:
        ok = self.policy(skill, args, state)
        return Outcome(ok, state, "pi05 rollout")


class RuleExecutor(Executor):
    """Fully symbolic executor (§18.3): perception -> geometric/rule checks -> atomic action function
    calls (move, grip, release, push, turn). `skills` maps a skill name to fn(args, state, world) -> Outcome."""
    name = "rule"

    def __init__(self, skills: Dict[str, Callable], contract: Optional[Callable] = None,
                 entry: Optional[Callable] = None):
        self.skills = dict(skills)
        self.contract = contract                # (skill, args, state) -> bool
        self.entry = entry                      # (skill, args, state) -> state

    def supports(self, skill: str) -> bool:
        return skill in self.skills

    def contract_ok(self, skill, args, state) -> bool:
        return self.contract(skill, args, state) if self.contract else True

    def adjust_entry(self, skill, args, state):
        return self.entry(skill, args, state) if self.entry else state

    def run(self, skill, args, state, world=None) -> Outcome:
        return self.skills[skill](args, state, world)


class BotExecutor(Executor):
    """RoboSkills `bot` geometry tools (SAM3 segmentation, grasp/place poses, collision-free planning).
    `fn` calls the tools and returns Outcome; state bookkeeping stays in the caller's namespace."""
    name = "bot"

    def __init__(self, fn: Callable[[str, Sequence[str], object], Outcome], skills: Sequence[str]):
        self.fn, self.skills = fn, set(skills)

    def supports(self, skill: str) -> bool:
        return skill in self.skills

    def run(self, skill, args, state, world=None) -> Outcome:
        return self.fn(skill, args, state)


class ExecutorTable:
    """Skill -> ordered executor candidates. Order = preference (default first, e.g. pi05)."""
    def __init__(self, executors: Sequence[Executor]):
        self.executors = list(executors)

    def candidates(self, skill: str) -> List[Executor]:
        return [e for e in self.executors if e.supports(skill)]


class Router:
    """Route one skill call. On failure, a gate3-style `diagnose(pool_entries) -> verdict` decides:
    noise -> retry the same executor; entry -> adjust_entry then retry; scope -> next executor whose
    contract passes; world -> stop and return the failure for the repair loop (never switches).
    Without a diagnose callable, the K0 v1.1 rule applies: default executor, switch after
    `switch_after` consecutive failures of the same skill."""

    def __init__(self, table: ExecutorTable, diagnose: Optional[Callable] = None, switch_after: int = 2,
                 max_attempts: int = 8):
        self.table, self.diagnose, self.switch_after, self.max_attempts = table, diagnose, switch_after, max_attempts
        self.consecutive_failures: Dict[str, int] = {}

    def run_skill(self, skill: str, op, args: Sequence[str], state, world=None) -> Tuple[object, Outcome, str]:
        cands = self.table.candidates(skill)
        if not cands:
            return state, Outcome(False, state, f"no executor supports {skill}"), "none"
        idx = min(len(cands) - 1, self.consecutive_failures.get(skill, 0) // self.switch_after)
        fails, tried_entry = 0, False
        for _ in range(self.max_attempts):
            ex = cands[min(idx, len(cands) - 1)]
            # contract first (§17): a failed contract gate means entry-region, not a world error
            if not ex.contract_ok(skill, args, state):
                if not tried_entry:
                    tried_entry = True
                    state = ex.adjust_entry(skill, args, state)
                    continue
                idx, tried_entry = idx + 1, False
                continue
            out = ex.run(skill, args, state, world)
            state = out.state if out.state is not None else state
            if out.ok:
                self.consecutive_failures[skill] = 0
                return state, out, ex.name
            fails = self.consecutive_failures[skill] = self.consecutive_failures.get(skill, 0) + 1
            if self.diagnose is not None:
                verdict = self.diagnose(skill, args, fails)
                if verdict == WORLD:
                    return state, Outcome(False, state, "world-model gap -> repair"), ex.name
                if verdict == SCOPE or (verdict == ENTRY and tried_entry):
                    idx, tried_entry = idx + 1, False
                    continue
                if verdict == ENTRY:
                    tried_entry = True
                    state = ex.adjust_entry(skill, args, state)
                    continue
                # noise: retry same executor
            elif fails >= self.switch_after:
                idx, fails = idx + 1, 0               # keep persistent count so the next call stays on the new executor
        return state, Outcome(False, state, "routing budget exhausted"), cands[min(idx, len(cands) - 1)].name


def gate_diagnose(pool, q0: float, alpha: float = 0.01) -> str:
    """Adapt gate3.diagnose to Router verdicts (§18.3): NOISE/ENTRY/SCOPE map 1:1; EDIT (the candidate is
    real) and OPEN (inconclusive) both mean 'stop routing, hand the failure to world-model repair'."""
    from . import gate3
    v = gate3.diagnose(pool, q0, alpha)
    return {"noise": NOISE, "entry": ENTRY, "scope": SCOPE}.get(v, WORLD)
