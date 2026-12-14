"""Model backends (swm/models.py) and the §18 hierarchical loop (swm/hier_loop.py)."""
import random
import unittest

from swm.hier_exp import run_one
from swm.hier_loop import HierWorld, install_stow
from swm.models import (AtomicSkills, MockPerceiver, MockPolicyBackend, MockVLAConfig, MockVLMBackend,
                        SimAtomicSkills)
from swm.prior_domain import PriorDomain
from swm.repair import SCENARIOS
from swm.state import SymbolicState


class ModelBackends(unittest.TestCase):
    def test_mock_vlm_confident_wrong_and_unsure(self):
        v = MockVLMBackend(lambda q: True, error_rate=1.0, seed=0)
        r = v.ask("open(drawer)?")
        self.assertEqual(r.answer, "no")
        self.assertLess(r.p_yes, 0.02)                      # confident wrong answer (§17 dangerous side)
        u = MockVLMBackend(lambda q: True, unsure_rate=1.0, seed=0)
        self.assertEqual(u.ask("open(drawer)?").answer, "unsure")
        p = MockPerceiver(MockVLMBackend(lambda q: True))
        self.assertEqual(p.ask_atom(("open", "drawer"))[0], "T")

    def test_http_vlm_api_key_and_logprobs_fallback(self):
        import io, json, urllib.error
        from unittest.mock import patch
        from swm.models import HttpVLMBackend
        seen = []

        class FakeResp(io.BytesIO):
            def __enter__(self): return self
            def __exit__(self, *a): pass

        def fake_open(req, timeout=None):
            seen.append((req.headers.get("Authorization"), json.loads(req.data)))
            if "logprobs" in seen[-1][1]:
                raise urllib.error.HTTPError(req.full_url, 400, "no logprobs", hdrs=None, fp=io.BytesIO(b"{}"))
            return FakeResp(json.dumps({"choices": [{"message": {"content": json.dumps({"Q1": "yes"})}, "logprobs": None}]}).encode())

        with patch("urllib.request.urlopen", fake_open):
            r = HttpVLMBackend(url="http://x/v1", model="qwen4-35b-a3b", api_key="sk-test").ask("open(drawer)?")
        self.assertEqual(r.answer, "yes")
        self.assertIsNone(r.p_yes)                        # logprobs unsupported -> graceful fallback
        self.assertEqual(seen[0][0], "Bearer sk-test")
        self.assertNotIn("logprobs", seen[1][1])
        self.assertFalse(seen[1][1]["enable_thinking"])

    def test_http_vlm_openai_dict_logprobs(self):
        import io, json
        from unittest.mock import patch
        from swm.models import HttpVLMBackend
        lp = {"content": [
            {"token": '{"Q1":', "logprob": -0.1, "top_logprobs": []},
            {"token": ' "yes"', "logprob": -0.01, "top_logprobs": [
                {"token": ' "yes"', "logprob": -0.01}, {"token": ' "no"', "logprob": -5.0}]},
            {"token": "}", "logprob": -0.1, "top_logprobs": []}]}
        payload = {"choices": [{"message": {"content": json.dumps({"Q1": "yes"})}, "logprobs": lp}]}

        class FakeResp(io.BytesIO):
            def __enter__(self): return self
            def __exit__(self, *a): pass

        with patch("urllib.request.urlopen", lambda *a, **kw: FakeResp(json.dumps(payload).encode())):
            r = HttpVLMBackend(url="http://x/v1", model="qwen35-4b").ask("Is the sky blue?")
        self.assertEqual(r.answer, "yes")
        self.assertIsNotNone(r.p_yes)
        self.assertGreater(r.p_yes, 0.99)

    def test_atomic_skills_log_and_sdk_hook(self):
        calls = []
        from swm.models import AtomicSkills
        sdk = AtomicSkills(sdk_call=lambda name, **kw: calls.append((name, kw)) or True)
        sdk.align(None, yaw_deg=20.0)
        self.assertEqual(calls[0][0], "align")
        sim = SimAtomicSkills()
        sim.grip(None, item="bowl")
        self.assertEqual(sim.calls[0], ("grip", {"item": "bowl"}))

    def test_mock_vla_entry_sensitivity(self):
        objs, _ = SCENARIOS["F1_interlock"][1]()
        pol = MockPolicyBackend(MockVLAConfig(eps=0.0, entry_fail=1.0), seed=0)
        ctx = type("C", (), {"wrist": {"left": (0.0, 0.0), "right": (0.0, 0.0)}})()
        self.assertFalse(pol.run_skill("open", ("left", "drawer"), ctx))
        ctx.wrist["left"] = (0.30, 20.0)
        self.assertTrue(pol.run_skill("open", ("left", "drawer"), ctx))
        self.assertTrue(pol.run_skill("close", ("left", "drawer"), ctx))  # not entry-sensitive


class HierLoop(unittest.TestCase):
    def _base(self):
        objs, sample = SCENARIOS["F1_interlock"][1]()
        base, _ = sample(random.Random(7))
        st = {a for a in base.relations if a[0] in ("graspable", "surface", "openable", "pressable", "controls",
                                                    "can_place", "in_reach", "containable")}
        return objs, st

    def test_contract_first_prevents_entry_failure(self):
        objs, st = self._base()
        tr = PriorDomain("generic")
        init = SymbolicState(frozenset(set(st) | {("closed", "drawer")}))
        w = HierWorld(tr, objs, MockPolicyBackend(MockVLAConfig(eps=0.0, entry_fail=1.0), seed=0),
                      SimAtomicSkills(), 0.0, random.Random(0), mode="hier")
        s = tr.derive(init, objs)
        s2, ok = w.execute(s, "open", ("right", "drawer"))
        self.assertTrue(ok)                                # contract gate moved wrist to entry first
        self.assertEqual(w.episode_first_open, [True])
        self.assertIn(("align", {"yaw_deg": 20.0, "x": 0.30}), w.skills.calls)

    def test_k0_without_contract_first_switches_to_rule(self):
        objs, st = self._base()
        tr = PriorDomain("generic")
        init = SymbolicState(frozenset(set(st) | {("closed", "drawer")}))
        w = HierWorld(tr, objs, MockPolicyBackend(MockVLAConfig(eps=0.0, entry_fail=1.0), seed=0),
                      SimAtomicSkills(), 0.0, random.Random(0), mode="k0")
        s = tr.derive(init, objs)
        self.assertFalse(w.execute(s, "open", ("right", "drawer"))[1])   # 1st VLA attempt: entry failure
        self.assertFalse(w.execute(s, "open", ("right", "drawer"))[1])   # 2nd consecutive failure
        self.assertEqual(w.episode_first_open, [False])
        self.assertTrue(w.execute(s, "open", ("right", "drawer"))[1])    # 3rd attempt uses RuleExecutor
        self.assertGreater(len(w.skills.calls), 0)                       # hook_pull atomic sequence ran

    def test_stow_macro_stepwise_dispatch(self):
        objs, st = self._base()
        tr = PriorDomain("generic")
        m = install_stow(tr)
        w = HierWorld(tr, objs, MockPolicyBackend(MockVLAConfig(eps=0.0), seed=0), SimAtomicSkills(), 0.0,
                      random.Random(0), mode="hier", macros={"stow": m})
        s2, ok = w.execute(tr.derive(SymbolicState(frozenset(st | {("on", "bowl", "table"), ("closed", "drawer")})), objs),
                           "stow", ("right", "bowl", "table", "drawer"))
        self.assertTrue(ok)
        self.assertIn(("in", "bowl", "drawer"), s2.relations)
        self.assertIn(("closed", "drawer"), s2.relations)
        self.assertEqual(len(w.skills.calls), 1)           # VLA executes skills internally; only go_entry is atomic
        # translator path: RuleExecutor emits the atomic sequence for pick_on
        out = w._make_rule_fn("pick_on")(("right", "bowl", "table"), s2, w)
        self.assertTrue(out.ok)
        self.assertEqual([n for n, _ in w.skills.calls[-3:]], ["descend", "grip", "lift"])

    def test_macro_is_read_only_and_failure_attributes_to_primitive(self):
        from swm.repair import Agent, astar_plan
        objs, st = self._base()
        kb, tr = PriorDomain("generic"), PriorDomain("generic")
        m = install_stow(kb)
        install_stow(tr)
        w = HierWorld(tr, objs, MockPolicyBackend(MockVLAConfig(eps=0.0, entry_fail=1.0), seed=0),
                      SimAtomicSkills(), 0.0, random.Random(0), mode="hier", macros={"stow": m})
        ag = Agent(kb, objs, mode="gated", eps_bound=0.2, truth=tr, planner=astar_plan,
                   macro_bodies={"stow": m})
        init = SymbolicState(frozenset(st | {("closed", "drawer"), ("on", "bowl", "table")}))
        ag.run_episode(w, init, [("in", "bowl", "drawer"), ("closed", "drawer")], budget=40)
        patched_actions = {p.action for p in ag.patches}
        self.assertNotIn("stow", patched_actions)
        self.assertEqual(kb.action("stow").pre, tr.action("stow").pre)   # macro contract untouched

    def test_macro_preconditions_refresh_after_primitive_repair(self):
        from swm.macros import refresh_macros
        from swm.repair import Agent, astar_plan
        objs, st = self._base()
        kb, tr = PriorDomain("generic"), PriorDomain("generic")
        m = install_stow(kb)
        install_stow(tr)
        ag = Agent(kb, objs, mode="gated", eps_bound=0.2, truth=tr, planner=astar_plan,
                   macro_bodies={"stow": m})
        # simulate the gate learning `not device_on` on the primitive `open`
        from swm.prior_domain import L
        kb.action("open").pre.append(L("not", "device_on", "?x", src="repair"))
        refresh_macros(kb, {"stow": m})
        self.assertIn(("not", "device_on", "?d"), {l.lit for l in kb.action("stow").pre})

    def test_experiment_smoke_all_arms(self):
        r = run_one(eps=0.1, seed=0, episodes=3)
        self.assertEqual(set(r), {"open_loop", "vla_retry", "k0_switch", "hier_full"})
        self.assertEqual(r["hier_full"]["wrong_patches"], 0)


if __name__ == "__main__":
    unittest.main()
