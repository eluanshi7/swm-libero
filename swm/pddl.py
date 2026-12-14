"""PDDL interchange for the knowledge base (DESIGN §5.7).

PDDL is the *canonical on-disk form* of the operator knowledge base; the Python structures in
`rules.py` stay the internal form used for learning, on-demand expansion, 3-valued monitoring and
visualisation. This module converts both ways and calls Fast Downward, so off-the-shelf planning
tools (planners, validators, learned-heuristic planners) can be used directly.

Supported subset (what `Rule` can express, plus pass-through extras):
  :strips :typing :negative-preconditions :equality      <- Rule pre / add / del / param_types
  :action-costs                                          <- per-action cost (e.g. -log P(success))
  :derived-predicates                                    <- raw `(:derived ...)` axioms, passed through

Conventions
  * Parameters are renamed positionally to ?a0, ?a1, ... (PDDL variables must start with a letter).
  * Action variants (same name, different param types) become `name__type1__type2`; the suffix is
    stripped again when a plan is read back.
  * Our grounding uses distinct objects per action (permutations); this is made explicit in PDDL
    with `(not (= ?ai ?aj))` for every pair of parameters whose types can coincide.
  * PDDL is closed-world and two-valued. A state with U atoms cannot be exported faithfully;
    `unknown="error"` (default) refuses, `"drop"` treats U as false (optimistic only for negative
    preconditions — use for analysis, never for execution). The knowledge compilation for U
    (kt/kf predicates + observe actions, DESIGN §5.7.5) is a separate step.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from itertools import combinations
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

from .rules import Rule, RuleSet
from .state import Atom, SymbolicState

SExpr = Union[str, list]
VARIANT_SEP = "__"


class PddlError(ValueError):
    pass


# --------------------------------------------------------------------------- data model

@dataclass
class PddlDomain:
    name: str
    rules: List[Rule]
    types: Dict[str, str] = field(default_factory=dict)          # type -> parent type
    predicates: Dict[str, List[str]] = field(default_factory=dict)  # name -> arg types
    constants: Dict[str, str] = field(default_factory=dict)      # constant -> type
    axioms: List[str] = field(default_factory=list)              # raw "(:derived ...)" blocks
    costs: Dict[str, float] = field(default_factory=dict)        # action name (or variant name) -> cost

    # ---- naming ---------------------------------------------------------------------------
    def pddl_name(self, r: Rule) -> str:
        variants = [x for x in self.rules if x.name == r.name]
        if len(variants) <= 1:
            return r.name
        return VARIANT_SEP.join([r.name] + list(r.param_types or ["object"] * len(r.params)))

    def cost_of(self, r: Rule) -> Optional[float]:
        return self.costs.get(self.pddl_name(r), self.costs.get(r.name))

    def derived_names(self) -> List[str]:
        out = []
        for ax in self.axioms:
            body = parse_sexpr(ax)
            if isinstance(body, list) and len(body) >= 2 and body[0] == ":derived":
                out.append(body[1][0])
        return out

    def supertypes(self, t: str) -> List[str]:
        chain = [t]
        while chain[-1] in self.types and self.types[chain[-1]] != chain[-1]:
            chain.append(self.types[chain[-1]])
        return chain

    def may_coincide(self, t1: str, t2: str) -> bool:
        return t1 in self.supertypes(t2) or t2 in self.supertypes(t1)


def domain_from_rules(name: str, rules: Sequence[Rule], type_of: Optional[Callable[[str], str]] = None,
                      constants: Iterable[str] = (), axioms: Iterable[str] = (),
                      costs: Optional[Dict[str, float]] = None,
                      type_parents: Optional[Dict[str, str]] = None,
                      predicate_types: Optional[Dict[str, List[str]]] = None,
                      keep_names: bool = False) -> PddlDomain:
    """Build a PDDL domain from rules. Predicate argument types default to `object` (typing of the
    action parameters already prunes grounding); pass `predicate_types` to be stricter.
    Parameters are renamed ?a0, ?a1, ... unless `keep_names` (hand-written domains with role names)."""
    if keep_names:
        bad = [p for r in rules for p in r.params if not re.fullmatch(r"\?[a-z][a-z0-9_-]*", p)]
        if bad:
            raise PddlError(f"parameter names are not valid PDDL variables: {sorted(set(bad))}")
    else:
        rules = [_positional(r) for r in rules]
    tof = type_of or (lambda o: "object")
    consts = {c: _t(tof(c)) for c in constants}
    types: Dict[str, str] = dict(type_parents or {})
    for r in rules:
        for t in r.param_types or []:
            types.setdefault(_t(t), "object")
    preds: Dict[str, List[str]] = {}
    for r in rules:
        for lit in list(r.pre) + list(r.add) + list(r.delete):
            atom = lit[1:] if lit[0] == "not" else lit
            ar = len(atom) - 1
            if atom[0] in preds and len(preds[atom[0]]) != ar:
                raise PddlError(f"predicate {atom[0]} used with arities {len(preds[atom[0]])} and {ar}")
            preds.setdefault(atom[0], ["object"] * ar)
            for tok in atom[1:]:
                if not tok.startswith("?") and tok not in consts:
                    consts[tok] = _t(tof(tok))
    for t in consts.values():
        types.setdefault(t, "object")
    types.pop("object", None)
    for ax in axioms:  # derived predicates are declared from the axiom head
        head = parse_sexpr(ax)[1]
        preds[head[0]] = list(_typed_list(head[1:]).values())
    if predicate_types:
        preds.update(predicate_types)
    return PddlDomain(name, rules, types, preds, consts, list(axioms), dict(costs or {}))


def _t(t: Optional[str]) -> str:
    return "object" if t in (None, "obj", "") else t


def _positional(r: Rule) -> Rule:
    """Rename parameters to ?a0, ?a1, ... (constants untouched)."""
    ren = {p: f"?a{i}" for i, p in enumerate(r.params)}
    f = lambda lit: [ren.get(x, x) for x in lit]
    return Rule(r.name, [ren[p] for p in r.params], [f(l) for l in r.pre], [f(l) for l in r.add],
                [f(l) for l in r.delete], list(r.param_types) if r.param_types else None)


# --------------------------------------------------------------------------- writing

def _lit(lit: Sequence[str]) -> str:
    if lit[0] == "not":
        return f"(not {_lit(lit[1:])})"
    return "(" + " ".join(lit) + ")"


def _conj(parts: List[str], indent: str) -> str:
    if not parts:
        return "()"
    if len(parts) == 1:
        return parts[0]
    return "(and " + ("\n" + indent + "     ").join(parts) + ")"


def write_domain(D: PddlDomain) -> str:
    use_cost = bool(D.costs)
    req = [":strips", ":typing", ":negative-preconditions", ":equality"]
    if D.axioms:
        req.append(":derived-predicates")
    if use_cost:
        req.append(":action-costs")
    out = [f"(define (domain {D.name})", f"  (:requirements {' '.join(req)})"]
    if D.types:
        by_parent: Dict[str, List[str]] = {}
        for t, p in sorted(D.types.items()):
            by_parent.setdefault(p, []).append(t)
        out.append("  (:types " + "  ".join(f"{' '.join(ts)} - {p}" for p, ts in sorted(by_parent.items())) + ")")
    if D.constants:
        by_t: Dict[str, List[str]] = {}
        for c, t in sorted(D.constants.items()):
            by_t.setdefault(t, []).append(c)
        out.append("  (:constants " + "  ".join(f"{' '.join(cs)} - {t}" for t, cs in sorted(by_t.items())) + ")")
    out.append("  (:predicates")
    for p, ts in sorted(D.predicates.items()):
        args = " ".join(f"?x{i} - {t}" for i, t in enumerate(ts))
        out.append(f"    ({p}{' ' + args if args else ''})")
    out.append("  )")
    if use_cost:
        out.append("  (:functions (total-cost) - number)")
    for ax in D.axioms:
        out.append("  " + ax.strip())
    for r in D.rules:
        ptypes = [_t(t) for t in (r.param_types or ["object"] * len(r.params))]
        params = " ".join(f"{p} - {t}" for p, t in zip(r.params, ptypes))
        pre = [_lit(l) for l in r.pre]
        pre += [f"(not (= {r.params[i]} {r.params[j]}))" for i, j in combinations(range(len(r.params)), 2)
                if D.may_coincide(ptypes[i], ptypes[j])]
        eff = [_lit(l) for l in r.add] + [_lit(["not"] + list(l)) for l in r.delete]
        c = D.cost_of(r)
        if use_cost:
            eff.append(f"(increase (total-cost) {_num(c if c is not None else 1)})")
        out += [f"  (:action {D.pddl_name(r)}",
                f"    :parameters ({params})",
                f"    :precondition {_conj(pre, '    ')}",
                f"    :effect {_conj(eff, '    ')})"]
    out.append(")")
    return "\n".join(out) + "\n"


def _num(x: float) -> str:
    return str(int(x)) if float(x).is_integer() else f"{x:.6g}"


def write_problem(D: PddlDomain, name: str, objects: Dict[str, str], init: SymbolicState,
                  goal: Sequence[Atom], unknown: str = "error", neg_goal: Sequence[Atom] = ()) -> str:
    """objects: object -> type (constants of the domain are skipped). Init atoms over predicates the
    domain does not mention are dropped (they cannot matter to any action)."""
    if init.unknown:
        if unknown == "error":
            raise PddlError(f"state has {len(init.unknown)} unknown atoms; PDDL is two-valued "
                            "(use unknown='drop' for analysis, or the K-compilation)")
        if unknown != "drop":
            raise PddlError(f"unknown policy {unknown!r}")
    derived = set(D.derived_names())
    objs = {o: _t(t) for o, t in objects.items() if o not in D.constants}
    for o, t in objs.items():
        if t != "object" and t not in D.types:
            raise PddlError(f"object {o} has type {t} unknown to the domain")
    by_t: Dict[str, List[str]] = {}
    for o, t in sorted(objs.items()):
        by_t.setdefault(t, []).append(o)
    facts = sorted(a for a in init.relations if a[0] in D.predicates and a[0] not in derived)
    for a in facts:
        for o in a[1:]:
            if o not in objs and o not in D.constants:
                raise PddlError(f"init atom {a} mentions undeclared object {o}")
    out = [f"(define (problem {name}) (:domain {D.name})",
           "  (:objects " + "  ".join(f"{' '.join(os_)} - {t}" for t, os_ in sorted(by_t.items())) + ")",
           "  (:init"]
    out += [f"    {_lit(a)}" for a in facts]
    if D.costs:
        out.append("    (= (total-cost) 0)")
    out.append("  )")
    g = [_lit(a) for a in goal] + [_lit(["not"] + list(a)) for a in neg_goal]
    out.append(f"  (:goal {_conj(g, '  ')})")
    if D.costs:
        out.append("  (:metric minimize (total-cost))")
    out.append(")")
    return "\n".join(out) + "\n"


# --------------------------------------------------------------------------- reading

def parse_sexpr(text: str) -> SExpr:
    text = re.sub(r";[^\n]*", "", text)
    toks = re.findall(r"\(|\)|[^\s()]+", text.lower())
    stack: List[list] = [[]]
    for tok in toks:
        if tok == "(":
            stack.append([])
        elif tok == ")":
            if len(stack) == 1:
                raise PddlError("unbalanced ')'")
            done = stack.pop()
            stack[-1].append(done)
        else:
            stack[-1].append(tok)
    if len(stack) != 1 or len(stack[0]) != 1:
        raise PddlError("unbalanced parentheses or several top-level expressions")
    return stack[0][0]


def _typed_list(xs: Sequence[str]) -> Dict[str, str]:
    """`a b - t c - u d` -> {a: t, b: t, c: u, d: object}"""
    out: Dict[str, str] = {}
    pending: List[str] = []
    i = 0
    while i < len(xs):
        if xs[i] == "-":
            t = xs[i + 1]
            if isinstance(t, list):
                raise PddlError("(either ...) types are not supported")
            for p in pending:
                out[p] = t
            pending, i = [], i + 2
        else:
            pending.append(xs[i])
            i += 1
    for p in pending:
        out[p] = "object"
    return out


def _unparse(x: SExpr) -> str:
    return x if isinstance(x, str) else "(" + " ".join(_unparse(y) for y in x) + ")"


def _conjuncts(x: SExpr) -> List[list]:
    if x == [] or x is None:
        return []
    if isinstance(x, list) and x and x[0] == "and":
        return [c for y in x[1:] for c in _conjuncts(y)]
    return [x]


def _read_lit(x: list, where: str) -> Optional[List[str]]:
    """PDDL literal -> our literal; None for (not (= ..)) distinctness constraints."""
    if x and x[0] == "not":
        inner = x[1]
        if inner and inner[0] == "=":
            return None
        return ["not"] + _read_lit(inner, where)
    if not x or not all(isinstance(t, str) for t in x) or x[0] in ("or", "exists", "forall", "when", "imply", "="):
        raise PddlError(f"{where}: unsupported construct {_unparse(x)}")
    return list(x)


def read_domain(text: str) -> PddlDomain:
    d = parse_sexpr(text)
    if not (isinstance(d, list) and d[0] == "define"):
        raise PddlError("not a PDDL define")
    name = d[1][1]
    types: Dict[str, str] = {}
    consts: Dict[str, str] = {}
    preds: Dict[str, List[str]] = {}
    axioms: List[str] = []
    costs: Dict[str, float] = {}
    rules: List[Rule] = []
    for sec in d[2:]:
        head = sec[0]
        if head == ":types":
            types.update(_typed_list(sec[1:]))
        elif head == ":constants":
            consts.update(_typed_list(sec[1:]))
        elif head == ":predicates":
            for p in sec[1:]:
                preds[p[0]] = list(_typed_list(p[1:]).values())
        elif head == ":derived":
            axioms.append(_unparse(sec))
        elif head == ":action":
            aname = sec[1]
            kv = {sec[i]: sec[i + 1] for i in range(2, len(sec) - 1, 2)}
            params = _typed_list(kv.get(":parameters", []))
            pre = [l for l in (_read_lit(c, aname) for c in _conjuncts(kv.get(":precondition"))) if l]
            add, dele, cost = [], [], None
            for c in _conjuncts(kv.get(":effect")):
                if c[0] == "increase":
                    cost = float(c[2]) if isinstance(c[2], str) else None
                    continue
                lit = _read_lit(c, aname)
                (dele.append(lit[1:]) if lit[0] == "not" else add.append(lit))
            base = aname.split(VARIANT_SEP)[0]
            ptypes = list(params.values())
            rules.append(Rule(base, list(params), pre, add, dele,
                              None if all(t == "object" for t in ptypes) else ptypes))
            if cost is not None:
                costs[aname] = cost
    types.pop("object", None)
    return PddlDomain(name, rules, types, preds, consts, axioms, costs)


def read_problem(text: str) -> Tuple[Dict[str, str], SymbolicState, List[Atom], List[Atom]]:
    """-> (objects, init, positive goal atoms, negative goal atoms)"""
    d = parse_sexpr(text)
    objs: Dict[str, str] = {}
    init: List[Atom] = []
    goal, neg = [], []
    for sec in d[2:]:
        if sec[0] == ":objects":
            objs.update(_typed_list(sec[1:]))
        elif sec[0] == ":init":
            init += [tuple(x) for x in sec[1:] if x[0] != "="]
        elif sec[0] == ":goal":
            for c in _conjuncts(sec[1]):
                lit = _read_lit(c, "goal")
                (neg.append(tuple(lit[1:])) if lit[0] == "not" else goal.append(tuple(lit)))
    return objs, SymbolicState(frozenset(init)), goal, neg


def ruleset_of(D: PddlDomain, objects: Optional[Dict[str, str]] = None) -> RuleSet:
    """A RuleSet that types arguments like the PDDL problem would (constants + objects).
    Axioms are not executable here — derived predicates must be supplied by the caller."""
    typing = dict(D.constants)
    typing.update(objects or {})
    return RuleSet(D.rules, lambda o: typing.get(o, "object"), is_a=lambda t, u: u in D.supertypes(t))


# --------------------------------------------------------------------------- planners

def find_fast_downward() -> Optional[str]:
    """Path to fast-downward.py: $SWM_FAST_DOWNWARD, else the copy bundled with up-fast-downward."""
    p = os.environ.get("SWM_FAST_DOWNWARD")
    if p and os.path.exists(p):
        return p
    # Locate the package without importing it: its __init__ pulls in unified_planning and its engines,
    # which are not needed just to find the driver script.
    import importlib.util
    spec = importlib.util.find_spec("up_fast_downward")
    if spec is None or not spec.submodule_search_locations:
        return None
    pkg_dir = list(spec.submodule_search_locations)[0]
    p = os.path.join(pkg_dir, "downward", "fast-downward.py")
    return p if os.path.exists(p) else None


@dataclass
class PlanResult:
    plan: Optional[List[Tuple[str, tuple]]]
    raw: List[str]
    expanded: Optional[int]
    seconds: float
    log_tail: str = ""


# Satisficing search that stays fast on domains with negated derived predicates (hand_free = no in_hand,
# accessible = ... ∧ ¬capped). FD's heuristics by default compute negated axioms exactly
# (axioms=approximate_negative_cycles), which FD documents can explode combinatorially: with 11 items a
# 2-step task did not finish in minutes under lama-first. approximate_negative only loosens the heuristic;
# plans stay valid (we replay them against our rules anyway).
AXIOM_SAFE_SEARCH = "lazy_greedy([ff(axioms=approximate_negative)],preferred=[ff(axioms=approximate_negative)])"


def fast_downward(domain: str, problem: str, alias: str = "lama-first", timeout: float = 120.0,
                  search: Optional[str] = None) -> PlanResult:
    """Run Fast Downward on PDDL text. `alias`: lama-first (satisficing) | seq-opt-lmcut (optimal) ...
    or pass a raw `search` string, e.g. "astar(lmcut())". Action variant suffixes are stripped."""
    import time
    fd = find_fast_downward()
    if fd is None:
        raise RuntimeError("Fast Downward not found (pip install up-fast-downward, or set SWM_FAST_DOWNWARD)")
    with tempfile.TemporaryDirectory() as tmp:
        dp, pp = os.path.join(tmp, "domain.pddl"), os.path.join(tmp, "problem.pddl")
        for path, text in ((dp, domain), (pp, problem)):
            with open(path, "w") as f:
                f.write(text)
        cmd = [sys.executable, fd]
        cmd += (["--alias", alias, dp, pp] if search is None else [dp, pp, "--search", search])
        t0 = time.time()
        proc = subprocess.Popen(cmd, cwd=tmp, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                start_new_session=(os.name == "posix"))
        try:
            stdout, stderr = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            if os.name == "posix":
                import signal
                try:
                    os.killpg(proc.pid, signal.SIGKILL)   # fast-downward.py spawns translate.py + downward grandchildren
                except ProcessLookupError:
                    pass
            else:
                proc.kill()
            proc.communicate()
            raise
        r = subprocess.CompletedProcess(cmd, proc.returncode, stdout, stderr)
        dt = time.time() - t0
        log = r.stdout + r.stderr
        m = re.findall(r"Expanded (\d+) state", log)
        expanded = int(m[-1]) if m else None
        if r.returncode >= 30:  # translator / search input or critical error
            raise PddlError(f"Fast Downward exit {r.returncode}:\n" + log[-2000:])
        plans = sorted(f for f in os.listdir(tmp) if f.startswith("sas_plan"))
        if not plans:  # 10/11/12 = unsolvable / incomplete search failed; 2x = out of resources
            return PlanResult(None, [], expanded, dt, log[-800:])
        planfile = os.path.join(tmp, plans[-1])  # anytime configs write sas_plan.1, .2, ... (last = best)
        with open(planfile) as f:
            raw = [l.strip() for l in f if l.strip() and not l.startswith(";")]
    plan = []
    for line in raw:
        toks = line.strip("()").split()
        plan.append((toks[0].split(VARIANT_SEP)[0], tuple(toks[1:])))
    return PlanResult(plan, raw, expanded, dt, log[-800:])


def validate(rules: RuleSet, init: SymbolicState, plan: Sequence[Tuple[str, tuple]],
             goal: Sequence[Atom], neg_goal: Sequence[Atom] = ()) -> Tuple[bool, str]:
    """Replay a plan against our rules (an independent check of the PDDL round trip).
    For PDDL-level validation use VAL or unified-planning's sequential_plan_validator."""
    s = init
    for i, (a, args) in enumerate(plan):
        r = rules.match(a, args)
        if r is None:
            return False, f"step {i}: no rule for {a}{args}"
        bad = r.violated_pre(s, args)
        if bad:
            return False, f"step {i}: {a}{args} violates {bad}"
        s = r.apply(s, args)
    miss = [g for g in goal if not s.holds(g)] + [("not",) + g for g in neg_goal if s.holds(g)]
    return (not miss), ("ok" if not miss else f"goal not reached: {miss}")


# --------------------------------------------------------------------------- demo / export

def _demo(outdir: str = "docs/pddl") -> None:  # pragma: no cover - exercised manually
    """Export induced knowledge bases of the toy domains to PDDL and compare planners."""
    import random
    import time
    from .domains import (KITCHEN_GOAL, LIBERO_TASKS, kitchen, kitchen_init, libero_demo, libero_mini)
    from .induce import induce
    from .search import Grounded, bfs

    os.makedirs(outdir, exist_ok=True)
    D = kitchen()
    rs_rules = [r.to_rule() for r in induce(D.explore(kitchen_init, 600, seed=3), D.type_of, D.constants)]
    PD = domain_from_rules("swm-kitchen", rs_rules, D.type_of, D.constants)
    init = kitchen_init(random.Random(0))
    dom, prob = write_domain(PD), write_problem(PD, "kitchen-t1", D.types, init, KITCHEN_GOAL)
    open(os.path.join(outdir, "kitchen-domain.pddl"), "w").write(dom)
    open(os.path.join(outdir, "kitchen-t1.pddl"), "w").write(prob)
    res = fast_downward(dom, prob)
    print("kitchen  FD:", res.plan, f"{res.seconds:.2f}s")

    L = libero_mini()
    rng = random.Random(0)
    demos = []
    for task in LIBERO_TASKS:
        for k in range(8):
            init, plan = libero_demo(L, task, rng, k)
            demos += L.run(init, plan)
    rules = [r.to_rule() for r in induce(demos, L.type_of, L.constants)]
    PL = domain_from_rules("swm-libero-mini", rules, L.type_of, L.constants)
    open(os.path.join(outdir, "libero-mini-domain.pddl"), "w").write(write_domain(PL))
    rs = RuleSet(rules, L.type_of)
    for task in LIBERO_TASKS:
        init = task["init"](random.Random(1))
        prob = write_problem(PL, f"libero-{task['id'].lower()}", L.types, init, task["goal"])
        open(os.path.join(outdir, f"libero-{task['id'].lower()}.pddl"), "w").write(prob)
        t0 = time.time()
        ours, exp = bfs(Grounded(rs, L.objects), init.relations, task["goal"])
        t_ours = time.time() - t0
        fd = fast_downward(write_domain(PL), prob, alias="seq-opt-lmcut")
        ok, why = validate(rs, init, fd.plan or [], task["goal"])
        print(f"{task['id']}: ours bfs len={len(ours) if ours else None} expanded={exp} {t_ours:.3f}s | "
              f"FD lmcut len={len(fd.plan) if fd.plan else None} expanded={fd.expanded} {fd.seconds:.2f}s | "
              f"valid={ok}")


if __name__ == "__main__":  # pragma: no cover
    _demo(*sys.argv[1:])
