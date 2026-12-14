"""Zero-shot VLM perception on LIBERO keyframes (DESIGN §10.12; §10.11 is SAM3 text segmentation): before fine-tuning a VLM on
MuJoCo ground truth, measure what the off-the-shelf small (4B) and large (35B-A3B) models already get right.

Same states and same scoring as the geometric stage (swm/libero_perception.py, states-v0.json): every grounded atom
gets yes / no / unsure from the VLM, scored per predicate (unknown rate, wrong rate, accuracy on decided atoms).

  render  (PPU, venv-libero, OSMesa)  states → agentview + wrist JPGs + oracle atoms
  query   (anywhere with HTTP to a vLLM OpenAI endpoint)  one request per state, both images, all questions at once
  report  summary table (and the geometric stage side by side)

    source /path/to/workspace/env.sh; python -m swm.vlm_perception render every=2 size=512 procs=12
    python -m swm.vlm_perception query url=http://127.0.0.1:8300/v1 model=qwen35-4b workers=16
"""
from __future__ import annotations

import base64
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from typing import Dict, List, Optional, Tuple

from .libero_perception import OUT, grounded_atoms, score

IMG_DIR = os.path.join(OUT, "frames")
CAMS = ("agentview", "robot0_eye_in_hand")

# ------------------------------------------------------------------------------ render (Linux, OpenGL)


def _render_chunk(args) -> List[dict]:
    states, size = args
    import imageio
    import numpy as np
    from .libero_world import LiberoWorld
    out, w, key0 = [], None, None
    for st in states:
        key = (st["seed"], st["layout"])
        if key != key0:
            w, key0 = LiberoWorld(seed=st["seed"], layout=st["layout"], render=True), key
            w.env.sim._render_context_offscreen.vopt.geomgroup[0] = 0     # OSMesa draws collision geoms otherwise
        sim = w.env.sim
        sim.data.qpos[:] = np.asarray(st["qpos"])
        sim.data.qvel[:] = np.asarray(st["qvel"])
        sim.forward()
        w.env._post_process()                   # toggles the burner's visual site (stove on/off)
        sim.forward()
        files = {}
        for cam in CAMS:
            img = np.ascontiguousarray(sim.render(camera_name=cam, width=size, height=size)[::-1])
            rel = f"s{st['seed']}_{int(st['layout'])}_k{st['k']:02d}_{cam.split('_')[-1]}.jpg"
            imageio.imwrite(os.path.join(IMG_DIR, rel), img, quality=92)
            files[cam] = rel
        out.append({"seed": st["seed"], "layout": st["layout"], "k": st["k"], "after": st["after"],
                    "oracle": st["atoms"], "images": files})
    return out


def render(every: int = 2, size: int = 512, procs: int = 12) -> str:
    """Every `every`-th episode of states-v0.json (all its states), rendered from both cameras."""
    from multiprocessing import get_context
    states = json.load(open(os.path.join(OUT, "states-v0.json")))["states"]
    by_ep: Dict[tuple, list] = {}
    for s in states:
        by_ep.setdefault((s["seed"], s["layout"]), []).append(s)
    eps = [by_ep[k] for k in sorted(by_ep)][::every]
    os.makedirs(IMG_DIR, exist_ok=True)
    t0 = time.time()
    with get_context("spawn").Pool(min(procs, len(eps))) as pool:
        rows = [r for part in pool.imap_unordered(_render_chunk, [(e, size) for e in eps]) for r in part]
    rows.sort(key=lambda r: (r["seed"], r["k"]))
    path = os.path.join(OUT, "frames.json")
    with open(path, "w") as f:
        json.dump({"size": size, "every": every, "rows": rows}, f)
    print(f"{len(rows)} states from {len(eps)} episodes in {time.time() - t0:.0f}s → {path}", flush=True)
    return path


def _render_pro_chunk(args) -> List[dict]:
    states, size = args
    import imageio
    import numpy as np
    from . import libero_pro as LP
    from .libero_world import LiberoWorld
    out, w, key0 = [], None, None
    for st in states:
        key = (st["kind"], st["task"], st["i"])
        if key != key0:
            task = LP.tasks(st["kind"])[st["task"]]
            w = LiberoWorld(bddl_path=task["bddl"], pro=True, init=LP.load_init(task["init"])[st["i"]], render=True)
            w.env.sim._render_context_offscreen.vopt.geomgroup[0] = 0
            key0 = key
        sim = w.env.sim
        sim.data.qpos[:] = np.asarray(st["qpos"])
        sim.data.qvel[:] = np.asarray(st["qvel"])
        sim.forward()
        w.env._post_process()
        sim.forward()
        files = {}
        for cam in CAMS:
            img = np.ascontiguousarray(sim.render(camera_name=cam, width=size, height=size)[::-1])
            rel = f"pro_{st['kind']}_t{st['task']}_i{st['i']:02d}_k{st['k']:02d}_{cam.split('_')[-1]}.jpg"
            imageio.imwrite(os.path.join(IMG_DIR, rel), img, quality=92)
            files[cam] = rel
        out.append({"seed": st["seed"], "layout": False, "k": st["k"], "after": st["after"], "kind": st["kind"],
                    "task": st["task"], "name": st["name"], "oracle": st["atoms"], "images": files, "pro": True})
    return out


def render_pro(size: int = 512, procs: int = 6, states: str = "pro-states-v0.json", out: str = "frames-pro.json") -> str:
    """Tier (c) of §10.12: LIBERO-PRO official initial states, test only (anti-leakage rule 1). The object kind needs
    LIBERO-PRO's own libero package on the path (its variant assets): source /root/swm-run/env-pro.sh."""
    from multiprocessing import get_context
    states = [s for f in states.split(",") for s in json.load(open(os.path.join(OUT, f)))["states"]]
    by: Dict[tuple, list] = {}
    for s in states:
        by.setdefault((s["kind"], s["task"], s["i"]), []).append(s)
    os.makedirs(IMG_DIR, exist_ok=True)
    t0 = time.time()
    with get_context("spawn").Pool(min(procs, len(by))) as pool:
        rows = [r for part in pool.imap_unordered(_render_pro_chunk, [(v, size) for _, v in sorted(by.items())])
                for r in part]
    rows.sort(key=lambda r: (r["seed"], r["k"]))
    path = os.path.join(OUT, out)
    with open(path, "w") as f:
        json.dump({"size": size, "rows": rows}, f)
    print(f"{len(rows)} PRO states from {len(by)} episodes in {time.time() - t0:.0f}s → {path}", flush=True)
    return path


def _collect_pro_kind_job(a):
    from . import libero_pro as LP
    from .libero_seg import _collect_pro_job           # the SAM3 line's collector (§10.11), used as is
    if a[0] not in LP.KINDS:                            # its episode key is KINDS.index(kind); task / swap keep 0 / 1
        LP.KINDS = tuple(LP.KINDS) + tuple(k for k in ("object", "lan") if k not in LP.KINDS)
    return _collect_pro_job(a)


EXT_INITS = [i for i in range(50) if i not in (0, 17, 33)][::3]     # 16 more official inits, none used before


def collect_pro_kind(kind: str = "object", n: int = 3, procs: int = 10, out: str = "", inits: str = "") -> str:
    """Tier (c) states of one more LIBERO-PRO kind (n official inits per task, oracle closed loop), the same way
    pro-states-v0.json was made for task + swap. Test only. kind=object needs LIBERO-PRO's libero package:
    source /root/swm-run/env-pro.sh; SWM_LIBERO_PRO_DATA=/root/swm-run/libero-pro-data."""
    from multiprocessing import get_context
    from . import libero_pro as LP
    idx = EXT_INITS if inits == "ext" else [round(j * 50 / n) for j in range(n)]     # ext: enlarge tier (c)
    jobs = [(kind, ti, i) for ti in range(len(LP.tasks(kind))) for i in idx]
    t0 = time.time()
    with get_context("spawn").Pool(min(procs, len(jobs))) as pool:
        recs = [r for part in pool.map(_collect_pro_kind_job, jobs, chunksize=1) for r in part]
    path = os.path.join(OUT, out or f"pro-states-{kind}.json")
    with open(path, "w") as f:
        json.dump({"config": {"n": n, "kinds": [kind]}, "states": recs}, f)
    print(f"{len(recs)} states from {len(jobs)} {kind} episodes in {time.time() - t0:.0f}s → {path}", flush=True)
    return path


# ------------------------------------------------------------------------------ questions

# Appearance words, not LIBERO's asset names: SAM3 on the same frames (DESIGN §10.11) finds "metal bowl" 0.93 IoU vs
# "black bowl" 0.77, "blue box" 0.90 vs "cream cheese" 0.00, "black cabinet" 0.93.
NAME_COLOUR = {"bowl": "the metal bowl", "plate": "the white plate", "cheese": "the small blue box (cream cheese)",
        "wine": "the wine bottle", "table": "the tabletop", "stove": "the flat stove",
        "cabinet_top": "the top of the black cabinet",
        "top_drawer": "the top drawer of the black cabinet", "middle_drawer": "the middle drawer of the black cabinet",
        "bottom_drawer": "the bottom drawer of the black cabinet",
        # LIBERO-PRO vocabulary (v2): both exist in the original LIBERO-goal scene too
        "rack": "the wooden wine rack", "stove_front": "the area of the tabletop just in front of the flat stove"}


# v4 (user 2026-12-06): the same questions without colour words, so a recoloured object (LIBERO-PRO's yellow cabinet,
# red cream cheese) is not named by a colour it no longer has. Category nouns only.
NAME_PLAIN = {"bowl": "the bowl", "plate": "the plate", "cheese": "the cream cheese box", "wine": "the wine bottle",
              "table": "the tabletop", "stove": "the stove", "cabinet_top": "the top of the cabinet",
              "top_drawer": "the top drawer of the cabinet", "middle_drawer": "the middle drawer of the cabinet",
              "bottom_drawer": "the bottom drawer of the cabinet", "rack": "the wine rack",
              "stove_front": "the area of the tabletop just in front of the stove"}


NAME = NAME_COLOUR                      # the v1-v3 wording (older report scripts import it under this name)


def questions(pro: int = 0, plain: int = 0) -> List[Tuple[str, tuple]]:
    """One question per grounded atom; open/closed share one question (closed = not open). pro=1: LIBERO-PRO's
    vocabulary (45 questions: + plate in hand, on rack / in front of the stove, wine in the bowl); pro=0: the 35 the
    v1 models were trained and tested on. plain=1: no colour words (v4); the atoms and their order are unchanged."""
    NAME = NAME_PLAIN if plain else NAME_COLOUR
    qs = []
    for a in grounded_atoms(pro=bool(pro)):
        p = a[0]
        if p == "closed":
            continue
        if p == "in_hand":
            q = f"Is the robot gripper holding {NAME[a[2]]} (lifted, not just touching it)?"
        elif p == "open":
            q = f"Is {NAME[a[1]]} open (pulled out)?"
        elif p == "device_on":
            q = "Is the stove turned on?"
        elif p == "on":
            q = f"Is {NAME[a[1]]} resting directly on {NAME[a[2]]}?"
        elif p == "in":
            q = f"Is {NAME[a[1]]} inside {NAME[a[2]]}?"
        else:
            raise ValueError(a)
        qs.append((q, a))
    return qs


SYSTEM = ("You are the perception module of a robot. You see a tabletop kitchen scene from two cameras: image 1 is a "
          "fixed front camera, image 2 is the camera on the robot's wrist. Answer every question about the CURRENT "
          "state with exactly one of \"yes\", \"no\", \"unsure\". Say \"unsure\" when the images do not let you "
          "decide (occluded, out of view, ambiguous) — a wrong answer is much worse than \"unsure\".")


def prompt(pro: int = 0, plain: int = 0) -> str:
    lines = [f"Q{i + 1}: {q}" for i, (q, _) in enumerate(questions(pro, plain))]
    return ("\n".join(lines) + "\n\nReply with only a JSON object mapping each question id to its answer, e.g. "
            "{\"Q1\": \"no\", \"Q2\": \"yes\", ...}.")


def parse(text: str, n: int) -> Dict[int, str]:
    m = re.search(r"\{.*\}", text, re.S)
    out = {}
    if m:
        try:
            d = json.loads(m.group(0))
            for k, v in d.items():
                i = int(re.sub(r"\D", "", str(k)) or 0) - 1
                v = str(v).strip().lower()
                if 0 <= i < n and v in ("yes", "no", "unsure"):
                    out[i] = v
        except (ValueError, json.JSONDecodeError):
            pass
    return out


def to_atoms(ans: Dict[int, str], pro: int = 0) -> Tuple[set, set]:
    """yes → true, no → false, unsure / missing → unknown; open's answer also decides closed."""
    T, U = set(), set()
    for i, (_, a) in enumerate(questions(pro)):
        v = ans.get(i, "unsure")
        partner = ("closed",) + a[1:] if a[0] == "open" else None
        if v == "unsure":
            U.add(a)
            if partner:
                U.add(partner)
        elif v == "yes":
            T.add(a)
        elif partner:
            T.add(partner)
    return T, U


# ------------------------------------------------------------------------------ query


def _b64(path: str) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(open(path, "rb").read()).decode()


_ANSWER = re.compile(r'"(Q\d+)": "(yes|no|unsure)"')


def answer_probs(content: str, logprobs: list) -> Dict[str, float]:
    """p(yes) per question from the chat-completion logprobs (top-k alternatives of the token that starts each answer
    word): the yes / no candidates (any quote / space prefix) renormalised between themselves. Questions whose answer
    token cannot be located are left out."""
    import math
    spans, pos = [], 0
    for t in logprobs:
        spans.append((pos, pos + len(t["token"])))
        pos += len(t["token"])
    out = {}
    for m in _ANSWER.finditer(content):
        start = m.start(2)
        j = next((i for i, (a, b) in enumerate(spans) if a <= start < b), None)
        if j is None:
            continue
        py = pn = 0.0
        for alt in logprobs[j].get("top_logprobs") or [logprobs[j]]:
            w = alt["token"].strip().strip('"').strip()
            if w == "yes":
                py += math.exp(alt["logprob"])
            elif w == "no":
                pn += math.exp(alt["logprob"])
        if py + pn > 0:
            out[m.group(1)] = py / (py + pn)
    return out


def ask(url: str, model: str, row: dict, max_tokens: int = 1024, timeout: float = 300, pro: int = 0,
        plain: int = 0, logprobs: int = 0) -> dict:
    content = [{"type": "image_url", "image_url": {"url": _b64(os.path.join(IMG_DIR, row["images"][c]))}} for c in CAMS]
    content.append({"type": "text", "text": prompt(pro, plain)})
    body = {"model": model, "temperature": 0.0, "max_tokens": max_tokens,
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}],
            "chat_template_kwargs": {"enable_thinking": False}}
    if logprobs:                                # p(yes) per question (DESIGN §10.12, confidence re-evaluation)
        body |= {"logprobs": True, "top_logprobs": logprobs}
    data = json.dumps(body).encode()
    for attempt in range(4):
        t0 = time.time()
        try:
            req = urllib.request.Request(url.rstrip("/") + "/chat/completions", data=data,
                                         headers={"Content-Type": "application/json"})
            r = json.load(urllib.request.urlopen(req, timeout=timeout))
            c, u = r["choices"][0], r.get("usage", {})
            out = {"content": c["message"].get("content") or "", "finish": c.get("finish_reason"),
                   "prompt_tokens": u.get("prompt_tokens", 0), "completion_tokens": u.get("completion_tokens", 0),
                   "seconds": time.time() - t0}
            if logprobs:
                out["p_yes"] = answer_probs(out["content"], (c.get("logprobs") or {}).get("content") or [])
            return out
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if attempt == 3:
                raise
            time.sleep(5 * (attempt + 1))
    raise RuntimeError("unreachable")


# test sets: "" original LIBERO (tier b), "pro" PRO task + swap (tier c, v1), "pro2" PRO task + swap + object (tier c, v2)
TESTS = {"": ("frames.json", "vlm-"), "pro": ("frames-pro.json", "pro-vlm-"), "pro2": ("frames-pro2.json", "pro2-vlm-"),
         "val6": ("frames-val6.json", "val6-vlm-")}   # v6's validation split (swm/vlm_conf.py build_val), k = 10 k + aug


def _frames(test: str) -> str:
    return os.path.join(OUT, TESTS[test][0])


def _out(test: str, model: str, pro: int = 0, plain: int = 0) -> str:
    return os.path.join(OUT, f"{TESTS[test][1]}{model}{'-q45' if pro else ''}{'p' if plain else ''}.jsonl")


def query(url: str = "http://127.0.0.1:8300/v1", model: str = "qwen35-4b", workers: int = 16,
          limit: int = 0, test: str = "", pro: int = 0, plain: int = 0, logprobs: int = 0) -> str:
    """test: which frames (TESTS); pro: which question set is asked (0 = the v1 35, 1 = the PRO vocabulary's 45).
    logprobs=k: also p(yes) per question from the top-k token alternatives (file name gets "-lp").
    Rows of a PRO test set carry "pro": True, so score() uses the PRO vocabulary — atoms never asked count as "no"."""
    from concurrent.futures import ThreadPoolExecutor
    rows = json.load(open(_frames(test)))["rows"]
    if limit:
        rows = rows[:limit]
    n = len(questions(pro))
    path = _out(test, model, pro, plain)
    if logprobs:
        path = path[:-6] + "-lp.jsonl"
    done = set()
    if os.path.exists(path):
        done = {(r["seed"], r["layout"], r["k"]) for r in map(json.loads, open(path))}
    todo = [r for r in rows if (r["seed"], r["layout"], r["k"]) not in done]
    print(f"{len(todo)} states to query ({len(done)} done), model={model}", flush=True)
    t0 = time.time()

    def one(row):
        r = ask(url, model, row, pro=pro, plain=plain, logprobs=logprobs)
        ans = parse(r["content"], n)
        T, U = to_atoms(ans, pro)
        return {**{k: row[k] for k in ("seed", "layout", "k", "after", "oracle")}, "pro": test.startswith("pro"),
                "asked": ("q45" if pro else "q35") + ("p" if plain else ""), "kind": row.get("kind", "libero"),
                "true": sorted(map(list, T)), "unknown": sorted(map(list, U)), "answered": len(ans),
                "raw": r["content"], **{k: r[k] for k in ("finish", "prompt_tokens", "completion_tokens", "seconds")},
                **({"p_yes": r.get("p_yes", {})} if logprobs else {})}

    with open(path, "a") as f, ThreadPoolExecutor(workers) as ex:
        for i, rec in enumerate(ex.map(one, todo)):
            f.write(json.dumps(rec) + "\n")
            f.flush()
            if (i + 1) % 20 == 0:
                print(f"  {i + 1}/{len(todo)}  {time.time() - t0:.0f}s", flush=True)
    print(f"done in {time.time() - t0:.0f}s → {path}", flush=True)
    return path


# ------------------------------------------------------------------------------ report


def latency(url: str, model: str, n: int = 10, pro: int = 0, plain: int = 0) -> dict:
    """Single-stream latency (one request at a time): what one perception call costs the robot."""
    rows = json.load(open(os.path.join(OUT, "frames.json")))["rows"][:n]
    secs = [ask(url, model, r, pro=pro, plain=plain)["seconds"] for r in rows]
    secs.sort()
    return {"model": model, "n": n, "median_s": secs[len(secs) // 2], "max_s": secs[-1]}


def report(models: str = "", test: str = "") -> dict:
    pre = TESTS[test][1]
    names = models.split(",") if models else sorted(
        f[len(pre):-6] for f in os.listdir(OUT) if f.startswith(pre) and f.endswith(".jsonl"))
    res = {}
    if not test:
        keys = {(r["seed"], r["layout"], r["k"]) for r in json.load(open(_frames(test)))["rows"]}
        geo = json.load(open(os.path.join(OUT, "geometric-v0.json")))["rows"]
        res["geometric (sim masks)"] = {"summary": score([r for r in geo if (r["seed"], r["layout"], r["k"]) in keys]),
                                        "n_states": len(keys)}
    for m in names:
        rows = [json.loads(l) for l in open(_out(test, m))]
        secs = sorted(r["seconds"] for r in rows)
        res[m] = {"summary": score(rows), "n_states": len(rows),
                  "parse_fail": sum(r["answered"] < len(questions(str(r.get("asked", "")).startswith("q45"))) for r in rows),
                  "median_s_batched": secs[len(secs) // 2] if secs else None}
    with open(os.path.join(OUT, f"{pre}summary.json" if test else "vlm-zero-shot.json"), "w") as f:
        json.dump(res, f, indent=1)
    for m, r in res.items():
        print(f"== {m}  states={r['n_states']}" + (f"  parse_fail={r['parse_fail']}" if "parse_fail" in r else ""))
        for s in r["summary"]:
            print(f"  {s['pred']:10s} U={100 * s['unknown_rate']:5.1f}% wrong={100 * s['wrong_rate']:5.1f}% "
                  f"acc(decided)={100 * s['acc_decided']:5.1f}% recall(true)={100 * s['recall_true']:5.1f}% "
                  f"(true n={s['n_true']})")
    return res


if __name__ == "__main__":  # pragma: no cover
    cmd = sys.argv[1]
    kw = {}
    for a in sys.argv[2:]:
        k, v = a.split("=", 1)
        kw[k] = int(v) if v.isdigit() else v
    fn = {"render": render, "render_pro": render_pro, "collect_pro_kind": collect_pro_kind, "query": query,
          "report": report, "latency": latency}[cmd]
    out = fn(**kw)
    if cmd == "latency":
        print(out)
