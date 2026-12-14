"""S2's LIBERO-PRO closed loop with the fine-tuned VLM as its perception (DESIGN §10.12, closed-loop step).

The loop is libero_pro.run_episode unchanged: S2 observes through libero_perception.PerceivedObserver, which fills
what perception leaves unknown from the action model's prediction (or inertia). Only the perceiver differs:
VlmPerceiver renders the two cameras (as the training data was rendered) and asks a vLLM-served model the 45
questions of the LIBERO-PRO vocabulary. To leave the SAM3 line's files (§10.11) untouched, this module points
libero_pro's stage-2 hook at VlmPerceiver (at import, so it also holds in the spawned workers) and runs its
experiment() as is. Skills still read simulator poses (compliance rule 2 is not met yet).

  source /root/swm-run/env-pro.sh; export SWM_LIBERO_PRO_DATA=/root/swm-run/libero-pro-data SWM_LIBERO_ASSIST=0
  SWM_VLM_URL=http://127.0.0.1:8331/v1 SWM_VLM_MODEL=q35-4b-v2 \\
    python -m swm.vlm_loop run kind=task,swap,object,lan prior=generic n=10 procs=16 out=docs/libero/vlm-loop-v2.json
  SWM_VLM_URL=... python -m swm.vlm_loop one kind=task name=put_the_wine_bottle_on_the_rack i=0     # smoke test
"""
from __future__ import annotations

import base64
import io
import json
import os
import sys
import time
import urllib.request

from . import libero_pro as LP
from . import libero_seg as LS
from .vlm_perception import CAMS, SYSTEM, answer_probs, parse, prompt, questions, to_atoms

URL = os.environ.get("SWM_VLM_URL", "http://127.0.0.1:8331/v1")
MODEL = os.environ.get("SWM_VLM_MODEL", "q35-4b-v2")
PRO_Q = int(os.environ.get("SWM_VLM_Q45", "1"))          # 1: the 45 PRO-vocabulary questions (v2 models)
SIZE = 512


class VlmPerceiver:
    """perceive() -> (true atoms, unknown atoms) from one VLM call on the current frames of both cameras."""
    calls = 0
    seconds = 0.0
    unsure = 0

    def __init__(self, world, th=None):
        self.w = world

    def _frames(self):
        import numpy as np
        from PIL import Image
        sim = self.w.env.sim
        ctx = getattr(sim, "_render_context_offscreen", None)
        if ctx is not None:
            ctx.vopt.geomgroup[0] = 0                        # OSMesa draws collision geoms otherwise (as in training)
        out = []
        for cam in CAMS:
            img = np.ascontiguousarray(sim.render(camera_name=cam, width=SIZE, height=SIZE)[::-1])
            b = io.BytesIO()
            Image.fromarray(img).save(b, "JPEG", quality=92)  # training frames were JPEG q92 too
            out.append("data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode())
        return out

    def perceive(self):
        content = [{"type": "image_url", "image_url": {"url": u}} for u in self._frames()]
        content.append({"type": "text", "text": prompt(PRO_Q)})
        body = json.dumps({"model": MODEL, "temperature": 0.0, "max_tokens": 1024,
                           "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}],
                           "chat_template_kwargs": {"enable_thinking": False}}).encode()
        t0 = time.time()
        for attempt in range(5):
            try:
                req = urllib.request.Request(URL.rstrip("/") + "/chat/completions", data=body,
                                             headers={"Content-Type": "application/json"})
                text = json.load(urllib.request.urlopen(req, timeout=300))["choices"][0]["message"]["content"] or ""
                break
            except Exception:                                   # noqa: BLE001 — server busy: retry, then all unknown
                if attempt == 4:
                    text = ""
                time.sleep(3 * (attempt + 1))
        ans = parse(text, len(questions(PRO_Q)))
        T, U = to_atoms(ans, PRO_Q)
        VlmPerceiver.calls += 1
        VlmPerceiver.seconds += time.time() - t0
        VlmPerceiver.unsure += len(U)
        return T, U


# ------------------------------------------------------------------------------ observer for the state-model loop

TAU = float(os.environ.get("SWM_VLM_TAU", "0"))       # >0: answers with max(p, 1-p) below it become unknown (logprobs)
DERIVED = {"closed": "open", "device_off": "device_on"}
# The strict variants are NOT derived: device_off_strict (q <= -0.002, LIBERO's "turned off") — not device_on already
# holds at q = 0, which LIBERO counts as not off, so S2 would stop early on "turn off the stove" (scheduler
# 2026-12-07); closed_strict likewise (LIBERO's strict q > 0; a pushed-in drawer rests at q ~ -0.005, where the oracle
# itself says undetermined — PPU smoke test 2026-12-07). Both stay unknown.


class VlmObserver:
    """S2's observation in the state-model closed loop (B5 configuration, SWM_OBSERVE=vlm in libero_pro): the
    fine-tuned VLM answers the 45 questions on both cameras; the answers become a SymbolicState over the same atoms
    the oracle observer (state_model.to_symbolic) judges. Mapping (docs/state-model.md §4.2, agreed with the geometry
    and state-model lines 2026-12-07):
      asked directly    in_hand(right, x), on(x, s) for s in table / plate / stove / cabinet_top / rack,
                        in(x, bowl), in(x, drawer), open(d), device_on(stove); on(x, stove_front) -> at(x, stove_front)
      derived           closed(d) = not open(d); device_off(stove) = not device_on(stove)
      not asked         everything else (closed_strict, device_off_strict, centered, at(x, other regions), on(x, floor / another
                        item), ...) -> unknown
    No simulator truth is used for any atom. With SWM_VLM_TAU > 0, low-confidence answers (p(yes) from logprobs)
    and the atoms derived from them are unknown too.
      obs = VlmObserver(world, objects); state = obs(world, atoms=None)   # atoms: the oracle observer's atom list
    """
    calls = 0
    seconds = 0.0
    failed = 0

    def __init__(self, world, objects=None):
        self.w, self.objects = world, objects
        self.qs = [a for _, a in questions(1)]
        self.last = {}

    def _ask(self):
        content = [{"type": "image_url", "image_url": {"url": u}} for u in VlmPerceiver(self.w)._frames()]
        content.append({"type": "text", "text": prompt(1, 1)})
        body = {"model": MODEL, "temperature": 0.0, "max_tokens": 1024,
                "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}],
                "chat_template_kwargs": {"enable_thinking": False}}
        if TAU:
            body |= {"logprobs": True, "top_logprobs": 5}
        data = json.dumps(body).encode()
        t0 = time.time()
        for attempt in range(5):
            try:
                req = urllib.request.Request(URL.rstrip("/") + "/chat/completions", data=data,
                                             headers={"Content-Type": "application/json"})
                c = json.load(urllib.request.urlopen(req, timeout=300))["choices"][0]
                text = c["message"]["content"] or ""
                p = answer_probs(text, (c.get("logprobs") or {}).get("content") or []) if TAU else {}
                break
            except Exception:                                   # noqa: BLE001 — server busy: retry, then all unknown
                if attempt == 4:
                    text, p = "", {}
                    VlmObserver.failed += 1
                time.sleep(3 * (attempt + 1))
        VlmObserver.calls += 1
        VlmObserver.seconds += time.time() - t0
        ans = parse(text, len(self.qs))
        out = {}
        for i, a in enumerate(self.qs):
            v = ans.get(i)
            py = p.get(f"Q{i + 1}")
            if v not in ("yes", "no") or (TAU and py is not None and max(py, 1 - py) < TAU):
                out[a] = None
            else:
                out[a] = v == "yes"
        self.last = {"raw": text, "p_yes": p}
        return out

    @staticmethod
    def _sm_atom(a):
        return ("at", a[1], "stove_front") if a[0] == "on" and a[2] == "stove_front" else a

    def __call__(self, world=None, atoms=None):
        from .state import SymbolicState
        if world is not None:
            self.w = world
        vals = {self._sm_atom(a): v for a, v in self._ask().items() if a[0] != "closed"}
        if atoms is None:
            atoms = list(vals) + [(k, a[1]) for a in vals for k, base in DERIVED.items() if a[0] == base]
        rel, unk = set(), set()
        for a in map(tuple, atoms):
            if a[0] in DERIVED:
                v = vals.get((DERIVED[a[0]], a[1]), None)
                v = None if v is None else not v
            else:
                v = vals.get(a, None)
            if v is True:
                rel.add(a)
            elif v is None:
                unk.add(a)
        return SymbolicState(frozenset(rel), frozenset(unk))


# the hook: libero_pro.run_episode builds PerceivedObserver(world, SEG_TH, cls=SegPerceiver, pro=True) when
# OBSERVE == "seg" and renders the world for it; both are read at call time, so patching here suffices
_orig_run_episode = LP.run_episode


def _run_episode(*a, **kw):
    VlmPerceiver.calls = VlmPerceiver.unsure = 0
    VlmPerceiver.seconds = 0.0
    r = _orig_run_episode(*a, **kw)
    r["observe"] = f"vlm:{MODEL}"
    r["vlm"] = {"calls": VlmPerceiver.calls, "seconds": round(VlmPerceiver.seconds, 1),
                "unknown_atoms": VlmPerceiver.unsure}
    return r


def _install_hook():
    """The v2-era loop (PerceivedObserver + VlmPerceiver). Only when this module runs the loop itself (run / one, and
    in its spawned workers via SWM_VLM_LOOP_HOOK=1): importing VlmObserver must not touch libero_pro."""
    os.environ["SWM_VLM_LOOP_HOOK"] = "1"
    LP.OBSERVE = "seg"
    LS.SegPerceiver = VlmPerceiver
    LP.run_episode = _run_episode


if os.environ.get("SWM_VLM_LOOP_HOOK") == "1":
    _install_hook()


def run(kind: str = "task,swap,object,lan", prior: str = "generic", n: int = 10, procs: int = 16,
        out: str = "docs/libero/vlm-loop-v2.json", chunk: int = 5) -> dict:
    res = LP.experiment(kinds=tuple(kind.split(",")), priors=tuple(prior.split(",")), n=n, procs=procs,
                        out=out, chunk=chunk)
    res["config"]["observe"] = f"vlm:{MODEL}"
    res["config"]["protocol"] = (f"S2 observes through the fine-tuned VLM {MODEL} ({'45' if PRO_Q else '35'} "
                                 "questions, both cameras, one call per observation); unknown atoms filled by the "
                                 "action model's prediction; skills still read simulator poses")
    json.dump(res, open(out, "w"), indent=1)
    return res


if __name__ == "__main__":  # pragma: no cover
    _install_hook()
    kw = dict(a.split("=", 1) for a in sys.argv[2:])
    if sys.argv[1] == "one":
        t = next(t for t in LP.tasks(kw.get("kind", "task")) if t["name"] == kw["name"])
        r = LP.run_episode(t, int(kw.get("i", 0)), kw.get("prior", "generic"))
        print(json.dumps({k: v for k, v in r.items() if k != "log"}, indent=1))
        for e in r.get("log", []):
            print(e)
    elif sys.argv[1] == "run":
        run(kind=kw.get("kind", "task,swap,object,lan"), prior=kw.get("prior", "generic"), n=int(kw.get("n", 10)),
            procs=int(kw.get("procs", 16)), out=kw.get("out", "docs/libero/vlm-loop-v2.json"),
            chunk=int(kw.get("chunk", 5)))
