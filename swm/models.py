"""Model backends for the hierarchical loop (DESIGN §18): one protocol per external model, with a
stdlib HTTP implementation for rented GPUs and a scripted mock implementation for CPU-only tests.

Swap path when compute arrives (no business-logic changes):
  VLM    : MockVLMBackend   -> HttpVLMBackend    (env SWM_LLM_URL / SWM_LLM_MODEL, OpenAI-compatible)
  policy : MockPolicyBackend-> OpenPiBackend     (env SWM_OPENPI_HOST / SWM_OPENPI_PORT, openpi websocket)
  skills : SimAtomicSkills  -> SDKAtomicSkills   (real SDKAtomicSkills(sdk_call) -> sdk_call(name, **kw))

Interfaces:
  VLMBackend.ask(question, image=None, logprobs=True) -> VLMReply(answer, p_yes)
  PolicyBackend.infer(obs) -> dict          (openpi obs: {"prompt": str, "state": dict, "image": ...})
  PolicyBackend.run_skill(skill, args, ctx) -> bool   (contract-level skill call)
  AtomicSkills.<fn>(ctx, **kwargs) -> bool    (atomic functions; raise SkillFailed on failure)
  PerceptionBackend.observe(atoms, ctx) -> {atom: ("T"|"F"|"U", rho, delta)}  (§17 margin semantics)
"""
from __future__ import annotations

import base64
import json
import math
import os
import random
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple


class SkillFailed(RuntimeError):
    pass


# ============================================================================== VLM

@dataclass
class VLMReply:
    answer: str                            # "yes" | "no" | "unsure"
    p_yes: Optional[float] = None
    seconds: float = 0.0


class VLMBackend:
    def ask(self, question: str, image: Optional[str] = None, logprobs: bool = True) -> VLMReply:
        raise NotImplementedError


class HttpVLMBackend(VLMBackend):
    """OpenAI-compatible vLLM chat endpoint with image + token logprobs for p(yes) (swm/vlm_perception.py)."""
    def __init__(self, url: Optional[str] = None, model: Optional[str] = None, timeout: float = 300.0,
                 api_key: Optional[str] = None):
        self.url = (url or os.environ.get("SWM_LLM_URL", "http://127.0.0.1:8300/v1")).rstrip("/")
        self.model = model or os.environ.get("SWM_LLM_MODEL", "qwen35-4b")
        self.api_key = api_key or os.environ.get("SWM_LLM_API_KEY")
        self.timeout = timeout

    def ask(self, question: str, image: Optional[str] = None, logprobs: bool = True) -> VLMReply:
        from .vlm_perception import answer_probs
        prompt = f'Answer with a JSON object {{"Q1": "yes" or "no" or "unsure"}}. Question: {question}'
        content: List[dict] = [{"type": "text", "text": prompt}]
        if image:
            content.append({"type": "image_url", "image_url": {"url": image}})
        body = {"model": self.model, "temperature": 0.0, "max_tokens": 64,
                "logprobs": bool(logprobs), "top_logprobs": 5,
                "enable_thinking": False,
                "messages": [{"role": "user", "content": content}],
                "chat_template_kwargs": {"enable_thinking": False}}
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        t0 = time.time()
        for attempt in (0, 1):
            req = urllib.request.Request(self.url + "/chat/completions", data=json.dumps(body).encode(),
                                         headers=headers)
            try:
                r = json.load(urllib.request.urlopen(req, timeout=self.timeout))
                break
            except urllib.error.HTTPError as e:
                if attempt == 0 and e.code == 400 and body.pop("logprobs", None) is not None:
                    body.pop("top_logprobs", None)          # some API endpoints reject logprobs
                    continue
                raise
        msg = r["choices"][0]["message"]
        text = msg.get("content") or ""
        m = re.search(r'"Q1":\s*"(yes|no|unsure)"', text)
        ans = m.group(1) if m else ("yes" if text.strip().lower().startswith("yes") else
                                    "no" if text.strip().lower().startswith("no") else "unsure")
        lp = r["choices"][0].get("logprobs")
        if isinstance(lp, dict):                         # OpenAI / vLLM >= 0.10 format: {"content": [...]}
            lp = lp.get("content")
        py = (answer_probs(text, lp) if isinstance(lp, list) and lp and isinstance(lp[0], dict) else {}).get("Q1")
        return VLMReply(ans, py, time.time() - t0)


class MockVLMBackend(VLMBackend):
    """Scripted VLM: reads ground truth via `truth_fn(question)`, flips with `error_rate`, answers "unsure"
    with `unsure_rate` (including confident wrong answers with p_yes ~ 0.99, the §17 dangerous-side failure)."""

    def __init__(self, truth_fn: Callable[[str], bool], error_rate: float = 0.0, unsure_rate: float = 0.0,
                 seed: int = 0):
        self.truth_fn, self.error_rate, self.unsure_rate = truth_fn, error_rate, unsure_rate
        self.rng = random.Random(seed)
        self.calls = 0

    def ask(self, question: str, image: Optional[str] = None, logprobs: bool = True) -> VLMReply:
        t0 = time.time()
        self.calls += 1
        if self.rng.random() < self.unsure_rate:
            return VLMReply("unsure", 0.5, time.time() - t0)
        val = self.truth_fn(question)
        if self.rng.random() < self.error_rate:
            val = not val
        return VLMReply("yes" if val else "no", 0.99 if val else 0.01, time.time() - t0)


# ============================================================================== π0.5 policy

class PolicyBackend:
    """openpi-compatible: infer(obs) with obs = {"prompt": str, "state": dict, ...}."""
    def infer(self, obs: Dict[str, Any]) -> Dict[str, Any]:
        raise NotImplementedError

    def run_skill(self, skill: str, args: Sequence[str], ctx) -> bool:
        """Contract-level skill call on a mock world `ctx`; returns ok. Real binding runs action chunks
        through the controller until the skill's termination check or timeout."""
        raise NotImplementedError


class OpenPiBackend(PolicyBackend):
    """Real openpi websocket policy (lazy import; only needed when rented GPU service is running)."""
    def __init__(self, host: Optional[str] = None, port: Optional[int] = None):
        from openpi_client.websocket_client_policy import WebsocketClientPolicy  # type: ignore
        self.client = WebsocketClientPolicy(
            host or os.environ.get("SWM_OPENPI_HOST", "127.0.0.1"),
            int(port or os.environ.get("SWM_OPENPI_PORT", "8041")))

    def infer(self, obs: Dict[str, Any]) -> Dict[str, Any]:
        return self.client.infer(obs)


@dataclass
class MockVLAConfig:
    eps: float = 0.1                # in-distribution sampling noise (§8.2: retryable)
    entry_fail: float = 0.85        # P(fail on open | wrist NOT in the drawer's entry region) (B1: 8% vs 92%)
    entry_skills: Tuple[str, ...] = ("open",)
    wrist_start: Tuple[float, float] = (0.0, 0.0)   # (x, yaw_deg); entry region: |x - 0.30| < 0.04, yaw ~ 20°


class MockPolicyBackend(PolicyBackend):
    """Frozen π0.5 mock: succeeds with prob 1 - eps in-distribution; for entry-sensitive skills, fails
    with `entry_fail` when the wrist is outside the entry region (NOT visible in the world preconditions)."""

    def __init__(self, cfg: Optional[MockVLAConfig] = None, seed: int = 0):
        self.cfg = cfg or MockVLAConfig()
        self.rng = random.Random(seed)
        self.calls = 0

    def infer(self, obs: Dict[str, Any]) -> Dict[str, Any]:
        return {"actions": []}          # real controller loop lives behind run_skill for the mock world

    def _in_entry(self, wrist: Tuple[float, float]) -> bool:
        return abs(wrist[0] - 0.30) < 0.04 and abs(wrist[1] - 20.0) < 15.0

    def run_skill(self, skill: str, args: Sequence[str], ctx) -> bool:
        self.calls += 1
        h = args[0]
        wrist = ctx.wrist[h]
        if skill in self.cfg.entry_skills and not self._in_entry(wrist):
            return self.rng.random() >= self.cfg.entry_fail
        return self.rng.random() >= self.cfg.eps


# ============================================================================== atomic action skill table

class AtomicSkills:
    """Atomic functions bound to a robot/SDK. Real binding: sdk_call(name, **kwargs)."""
    def __init__(self, sdk_call: Optional[Callable] = None):
        self.sdk_call = sdk_call
        self.calls: List[Tuple[str, dict]] = []

    def _log(self, name: str, **kw) -> bool:
        self.calls.append((name, kw))
        if self.sdk_call is not None:
            return bool(self.sdk_call(name, **kw))
        return self._sim(name, **kw)

    def _sim(self, name: str, **kw) -> bool:
        raise NotImplementedError

    def move_to(self, ctx, target: str) -> bool: return self._log("move_to", target=target)
    def align(self, ctx, yaw_deg: float = 20.0, x: float = 0.30) -> bool: return self._log("align", yaw_deg=yaw_deg, x=x)
    def descend(self, ctx, dz: float) -> bool: return self._log("descend", dz=dz)
    def grip(self, ctx, item: str) -> bool: return self._log("grip", item=item)
    def lift(self, ctx, dz: float) -> bool: return self._log("lift", dz=dz)
    def release(self, ctx, item: str) -> bool: return self._log("release", item=item)
    def push(self, ctx, distance: float) -> bool: return self._log("push", distance=distance)
    def turn(self, ctx, angle_deg: float) -> bool: return self._log("turn", angle_deg=angle_deg)
    def hook_pull(self, ctx, handle: str, dist: float) -> bool: return self._log("hook_pull", handle=handle, dist=dist)
    def settle(self, ctx, steps: int = 30) -> bool: return self._log("settle", steps=steps)


class SimAtomicSkills(AtomicSkills):
    """Mock robot SDK: drives the physical wrist state of `ctx`. Entry alignment = B1b's go_entry primitive
    (move wrist to (x=0.30, yaw=20°)); hook_pull = the §10.13 geometric drawer hook (entry-insensitive)."""
    def _sim(self, name: str, **kw) -> bool:
        return True


# ============================================================================== perception

@dataclass
class MockPerceiver:
    """Wraps a VLMBackend with §17 margin semantics: logprob confidence below 0.95 -> U, else T/F."""
    vlm: VLMBackend
    tau: float = 0.95

    def ask_atom(self, atom: Tuple[str, ...]) -> Tuple[str, float, float]:
        r = self.vlm.ask(f"Is {atom[0]}({', '.join(atom[1:])}) true?")
        if r.answer == "unsure" or r.p_yes is None:
            return "U", 0.0, self.tau
        rho = (r.p_yes - 0.5) if r.answer == "yes" else (r.p_yes - 0.5)
        return ("T" if r.p_yes >= self.tau else "F" if r.p_yes <= 1 - self.tau else "U"), rho, 1 - self.tau
