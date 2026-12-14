"""LIBERO binding for the §18 executor layer: G-track no-assist skills behind RuleExecutor, B1b's InEntry
contract gate, and a repair.World-compatible loop that observes through the fine-tuned VLM (swm.vlm_loop.VlmObserver).

    export SWM_LIBERO_ASSIST=0 SWM_OBSERVE=vlm SWM_STATE_MODEL=1
    export SWM_VLM_URL=http://127.0.0.1:8300/v1 SWM_VLM_MODEL=qwen35-4b-v6sm
    python -m swm.libero_executor smoke
"""
from __future__ import annotations

import math
import os
from typing import Callable, Dict, Optional, Sequence

import numpy as np

from .contracts import InEntry
from .executors import ExecutorTable, Outcome, Pi05Executor, Router, RuleExecutor
from .hier_loop import TRANSLATOR
from .models import AtomicSkills
from .prior_domain import Act, L, PriorDomain
from .repair import World, satisfied
from .state import SymbolicState

REF = PriorDomain("generic")


class LiberoAtomicSkills(AtomicSkills):
    """Atomic action table (§18.3) driving LiberoWorld's OSC controller; used by go_entry and the translator."""

    def __init__(self, world=None):
        self.w = world
        super().__init__(sdk_call=self._dispatch if world is not None else None)

    def _dispatch(self, name: str, **kw) -> bool:
        w = self.w
        if name == "move_to":
            t = kw["target"]
            if isinstance(t, str) and t in w.lib:
                pos = w.body_pos(w.lib[t]) + np.array([0.0, 0.0, 0.10])
            else:
                pos = np.asarray(t, float) if not isinstance(t, str) else np.array([float(x) for x in t.split(",")])
            w.move_to(pos, grip=-1.0)
            return True
        if name == "align":
            eef = w.eef
            pos = eef + np.array([float(kw.get("x", 0.30)) - 0.30, 0.0, 0.0])
            yaw = math.radians(float(kw.get("yaw_deg", 20.0)))
            c, s = math.cos(yaw), math.sin(yaw)
            R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ w.R0
            w.move_to(pos, grip=-1.0, R_target=R)
            return True
        if name == "descend":
            w.step(np.array([0.0, 0.0, float(kw["dz"])]), grip=-1.0)
            return True
        if name == "grip":
            w.gripper(1.0, n=15)
            return bool(w.grasping(kw["item"]) or w.holding(kw["item"]))
        if name == "lift":
            w.step(np.array([0.0, 0.0, float(kw["dz"])]), grip=1.0)
            return True
        if name == "release":
            w.gripper(-1.0, n=15)
            return True
        if name == "push":
            w.step(np.array([0.0, -float(kw["distance"]), 0.0]), grip=-1.0)
            return True
        if name == "turn":
            yaw = math.radians(float(kw["angle_deg"]))
            c, s = math.cos(yaw), math.sin(yaw)
            R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ w._q2m(w.obs["robot0_eef_quat"])
            w.rotate_to(R, grip=-1.0)
            return True
        if name == "hook_pull":
            w.open_drawer_hook(kw["handle"], travel=float(kw.get("dist", 0.155)))
            return w.drawer_q(kw["handle"]) < -0.03
        if name == "settle":
            w.settle(int(kw.get("steps", 10)), -1.0)
            return True
        raise NotImplementedError(name)


def entry_contract(entry: InEntry, item_of_skill: Dict[str, str], world):
    """Three-valued contract adapter (§17): only a confident 'F' blocks execution; 'U' never refutes."""

    def _rel(skill: str, args: Sequence[str]):
        item = args[item_of_skill[skill]]
        dp = world.eef - world.body_pos(world.lib[item])
        R = world._q2m(world.obs["robot0_eef_quat"])
        return entry.eval(skill, dp, R)

    def contract(skill: str, args: Sequence[str], state) -> bool:
        if skill not in item_of_skill:
            return True
        return _rel(skill, args)[0] != "F"

    def adjust(skill: str, args: Sequence[str], state):
        if skill not in item_of_skill:
            return state
        R = entry.entry_orientation(skill)
        if R is not None:
            world.rotate_to(R, grip=-1.0)
        else:
            LiberoAtomicSkills(world).align(None, yaw_deg=20.0, x=0.30)
        return state

    return contract, adjust


def make_gtrack_rule_executor(world, observe_fn: Callable, entry: Optional[InEntry] = None,
                              item_of_skill: Optional[Dict[str, str]] = None, kb: Optional[PriorDomain] = None,
                              objects: Optional[dict] = None, goal: Sequence[Sequence[str]] = ()) -> RuleExecutor:
    """G-track skills (SWM_LIBERO_ASSIST=0) as a RuleExecutor; success uses the state model's three-valued filter
    (libero_pro §item-10: undecided atoms predicted true are filled in, except goal atoms which must be observed)."""
    from .libero_scene import SM_OBJECTS
    dom = kb or REF
    objs = objects or (SM_OBJECTS if getattr(dom, "sm", False) else None)
    goal_set = {tuple(g) for g in goal}
    skills: Dict[str, Callable] = {}

    def _make(skill: str):
        def fn(args, state, w):
            pred = dom.step(state, skill, tuple(args), objs) if objs is not None else None
            if skill in ("press_on", "press_off", "rotate_on", "rotate_off"):
                onoff = "rotate_on" if skill.endswith("_on") else "rotate_off"
                world.execute(onoff, (args[0], args[1]))
            else:
                world.execute(skill, tuple(args))
            post = observe_fn()
            env = dict(zip([p for p, _ in dom.action(skill).params], args))
            intent = {tuple(env.get(t, t) for t in lit.lit) for lit in dom.action(skill).add}
            if pred is not None and objs is not None:
                fill = (post.unknown & intent) - goal_set
                if fill:
                    post = dom.derive(SymbolicState(frozenset(post.relations | fill), post.unknown - fill), objs)
            ok = intent <= post.relations
            return Outcome(ok, post, f"gtrack:{skill}")
        return fn

    supported = {"pick_on", "pick_in", "pick_hanging", "pick_at", "pick_any",
                 "place_on", "place_in", "place_at", "place_on_item", "place_in_item",
                 "open", "close", "press_on", "press_off", "rotate_on", "rotate_off"}
    names = {a.name for a in dom.actions}
    for k in sorted(supported | set(TRANSLATOR)):
        if k in names:
            skills[k] = _make(k)
    contract, adjust = entry_contract(entry, item_of_skill or {"pick_on": 1, "pick_in": 1, "open": 1},
                                      world) if entry is not None else (None, None)
    return RuleExecutor(skills, contract=contract, entry=adjust)


class LiberoRouterWorld(World):
    """`repair.Agent`-compatible world: state comes from `observe_fn` (VLM or oracle), skills run through the
    §18 Router (default executor first, RuleExecutor fallback), and the world model itself is never edited here."""

    def __init__(self, world, observe_fn: Callable, kb: Optional[PriorDomain] = None,
                 policy=None, entry: Optional[InEntry] = None, switch_after: int = 2,
                 objects: Optional[dict] = None, goal: Sequence[Sequence[str]] = (), max_attempts: int = 1,
                 local_repair: bool = False, max_repairs: int = 2, observer=None,
                 repair_fn: Optional[Callable] = None, repair_kwargs: Optional[dict] = None):
        self.w = world
        self.observe_fn = observe_fn
        self.kb = kb or PriorDomain("generic")
        rule = make_gtrack_rule_executor(world, observe_fn, entry=entry, kb=self.kb, objects=objects, goal=goal)
        executors = []
        if policy is not None:
            executors.append(Pi05Executor(lambda skill, args, state: self._run_vla(policy, skill, args),
                                          skills=list(rule.skills)))
        executors.append(rule)
        self.router = Router(ExecutorTable(executors), switch_after=switch_after, max_attempts=max_attempts)
        self.last_executor = "rule"
        self.local_repair = local_repair
        self.max_repairs = max_repairs
        self.observer = observer
        self.repair_fn = repair_fn
        self.repair_kwargs = repair_kwargs or {}
        self.repair_attempts = 0
        self.repair_successes = 0
        self.repair_log: list = []

    def _intent_holds(self, skill: str, args: Sequence[str], state: SymbolicState) -> bool:
        env = dict(zip([p for p, _ in self.kb.action(skill).params], args))
        return all(tuple(env.get(t, t) for t in lit.lit) in state.relations
                   for lit in self.kb.action(skill).add)

    def _run_vla(self, policy, skill: str, args: Sequence[str]) -> bool:
        done_fn = lambda: self._intent_holds(skill, args, self.observe_fn())
        if not policy.run_skill(skill, args, self.w, done_fn=done_fn):
            return False
        return done_fn()

    def _try_local_repair(self, action: str, args: Sequence[str]):
        if self.repair_fn is None:
            from .local_code_repair import attempt_repair
            fn = lambda w, sk, ar, eff: attempt_repair(w, sk, ar, eff, **self.repair_kwargs)
        else:
            fn = self.repair_fn
        effect = lambda w: self._intent_holds(action, args, self.observe_fn())
        res = fn(self.w, action, args, effect)
        self.repair_attempts += 1
        self.repair_log.append({"skill": action, "args": list(args), "repaired": bool(res.get("repaired")),
                                "rounds": res.get("rounds")})
        if not res.get("repaired"):
            return None, False
        self.repair_successes += 1
        if action in ("rotate_off", "press_off") and hasattr(self.observer, "_prop_knob_off"):
            self.observer._prop_knob_off = self.w.steps
        elif action in ("rotate_on", "press_on") and hasattr(self.observer, "_prop_knob_off"):
            self.observer._prop_knob_off = None
        self.w._pc_cache = None
        self.w._sam3_pc_key = None
        nxt = self.observe_fn()
        return nxt, self._intent_holds(action, args, nxt)

    def execute(self, s: SymbolicState, action: str, args: Sequence[str]):
        nxt, out, name = self.router.run_skill(action, None, tuple(args), s, self.w)
        self.last_executor = name
        if (not out.ok and self.local_repair and self.repair_attempts < self.max_repairs
                and bool(self.router.table.candidates(action))):
            try:
                rep_state, rep_ok = self._try_local_repair(action, args)
                if rep_state is not None and rep_ok:
                    return rep_state, True
            except Exception as exc:
                self.repair_log.append({"skill": action, "error": repr(exc)})
        return nxt, out.ok


SKILL_PROMPTS = {
    "pick_on": "pick up the {x}", "pick_in": "pick up the {x} from the {s}", "pick_at": "pick up the {x}",
    "pick_any": "pick up the {x}", "place_on": "put the {x} on the {d}", "place_in": "put the {x} in the {d}",
    "place_on_item": "put the {x} on the {d}", "place_in_item": "put the {x} in the {d}",
    "place_at": "put the {x} on the {s}", "open": "open the {x}", "close": "close the {x}",
    "press_on": "turn on the stove", "press_off": "turn off the stove",
    "rotate_on": "turn on the stove", "rotate_off": "turn off the stove",
}


class OpenPiLiberoPolicy:
    """Real π0.5 backend (PolicyBackend protocol) for LiberoWorld via openpi's websocket server (:8041)."""

    def __init__(self, host: str = "127.0.0.1", port: int = 8041, replan_steps: int = 5, max_steps: int = 150):
        from .models import OpenPiBackend
        self.client = OpenPiBackend(host, port).client
        self.replan_steps, self.max_steps = replan_steps, max_steps

    def _obs(self, w, prompt: str) -> dict:
        from robosuite.utils.transform_utils import quat2axisangle
        g = w.env.robots[0].gripper
        adr = [w.env.sim.model.jnt_qposadr[w.env.sim.model.joint_name2id(j)] for j in g.joints]
        gq = np.array([w.env.sim.data.qpos[a] for a in adr])
        imgs = [np.ascontiguousarray(w.env.sim.render(camera_name=c, height=256, width=256)[::-1])
                for c in ("agentview", "robot0_eye_in_hand")]
        return {"observation/image": imgs[0], "observation/wrist_image": imgs[1],
                "observation/state": np.concatenate([w.eef, quat2axisangle(w.obs["robot0_eef_quat"]), gq]),
                "prompt": prompt}

    def run_skill(self, skill: str, args: Sequence[str], w, done_fn: Optional[Callable[[], bool]] = None) -> bool:
        names = {"bowl": "black bowl", "cheese": "cream cheese box", "wine": "wine bottle",
                 "plate": "white plate", "top_drawer": "top drawer", "middle_drawer": "middle drawer",
                 "bottom_drawer": "bottom drawer"}
        env = dict(zip(["h", "x", "s", "d"], list(args) + ["", ""]))
        env = {k: names.get(v, v) for k, v in env.items()}
        prompt = SKILL_PROMPTS.get(skill, skill).format(**env)
        for k in range(self.max_steps // self.replan_steps):
            chunk = self.client.infer(self._obs(w, prompt))["actions"]
            for a in chunk[: self.replan_steps]:
                w.step(np.asarray(a[:3]), float(a[6]))
            if done_fn is not None and k % 2 == 1 and done_fn():
                return True
        return True


def smoke(task_name: str = "put_the_bowl_on_the_stove", init_i: int = 0) -> dict:
    """Single-episode closed loop on LIBERO-goal through the §18 Router + RuleExecutor + VlmObserver."""
    from . import libero_pro as LP
    from .libero_scene import SM_OBJECTS, statics
    from .libero_world import LiberoWorld
    from .longhorizon import Planner
    from .state_model import compile_goal
    from .vlm_loop import VlmObserver

    task = next(t for t in LP.tasks("orig") if t["name"] == task_name)
    world = LiberoWorld(bddl_path=task["bddl"], pro=True, render=True, init=LP.load_init(task["init"])[init_i])
    world.static_facts = statics(pro=True, prior="generic", sm=True)
    kb = PriorDomain(state_model=True)
    goal = [tuple(g) for g in compile_goal(task["goal"])]
    obs = VlmObserver(world, SM_OBJECTS)
    observe = lambda: kb.derive(LP._vlm_observe(world, obs, goal, SM_OBJECTS), SM_OBJECTS)
    rw = LiberoRouterWorld(world, observe, kb=kb, objects=SM_OBJECTS, goal=goal)
    planner = Planner(kb, SM_OBJECTS)
    s = observe()
    plan = planner(SymbolicState(s.relations), goal) or []
    steps, trace = 0, []
    while plan and steps < 40 and not satisfied(kb.derive(world.observe(), SM_OBJECTS), goal):
        a, args = plan.pop(0)
        s, ok = rw.execute(s, a, args)
        steps += 1
        trace.append({"action": a, "args": list(args), "ok": ok, "executor": rw.last_executor,
                      "vlm_calls": VlmObserver.calls})
    final = world.observe()
    return {"task": task_name, "steps": steps, "success": satisfied(kb.derive(final, SM_OBJECTS), goal),
            "vlm_calls": VlmObserver.calls, "vlm_seconds": round(VlmObserver.seconds, 2), "trace": trace}


if __name__ == "__main__":  # pragma: no cover
    import json
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "smoke":
        print(json.dumps(smoke(), ensure_ascii=False, indent=1))
