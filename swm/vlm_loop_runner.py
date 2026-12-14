"""libero_pro.experiment's episodes, run robustly on a shared machine (L20, 2026-12-07): workers start STAGGER seconds
apart (many processes initialising EGL at once crash), each episode has a watchdog (TIMEOUT s), and a crashed or hung
worker breaks only its own episodes — they are rerun from scratch in a fresh pool (whole episodes, never resumed) and
listed in the output ("reruns"). Rows are libero_pro._job's rows, unchanged, so the result pairs with
libero_pro.experiment's output episode by episode. Only the job list (kinds, tasks, inits) is optional (smoke checks).

    python -m swm.vlm_loop_runner run kind=task,swap n=50 procs=16 out=... [tasks=name1,name2] [inits=0-19]
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool

STAGGER = float(os.environ.get("SWM_LOOP_STAGGER", "8"))
TIMEOUT = float(os.environ.get("SWM_LOOP_TIMEOUT", "1800"))
_SLOT = None


def _init(slot):
    global _SLOT
    _SLOT = slot
    with slot.get_lock():
        k = slot.value
        slot.value += 1
    time.sleep(k * STAGGER)


def _run(job):
    from . import libero_pro as LP
    return LP._job(job)


def run(kind: str = "task,swap", prior: str = "generic", n: int = 50, procs: int = 16, out: str = "loop.json",
        tasks: str = "", inits: str = "") -> dict:
    from . import libero_pro as LP
    kinds = tuple(kind.split(","))
    names = set(tasks.split(",")) if tasks else None
    if inits:
        a, b = (int(x) for x in inits.split("-"))
        idx = list(range(a, b + 1))
    else:
        idx = list(range(n))
    jobs = [(t, [i], p) for k in kinds for t in LP.tasks(k) if names is None or t["name"] in names
            for p in prior.split(",") for i in idx]
    todo = list(range(len(jobs)))                 # job indices still to run (whole episodes)
    rows, reruns, t0, tries = [], [], time.time(), {}
    while todo:
        slot = mp.get_context("spawn").Value("i", 0)
        queue, fut, failed = list(todo), {}, []
        with ProcessPoolExecutor(procs, mp_context=mp.get_context("spawn"), initializer=_init, initargs=(slot,)) as ex:
            while queue or fut:
                while queue and len(fut) < procs:       # at most one episode per worker in flight: its start time is known
                    j = queue.pop(0)
                    fut[ex.submit(_run, jobs[j])] = (j, time.time() + (STAGGER * procs if len(rows) == 0 else 0))
                done, _ = wait(list(fut), timeout=30, return_when=FIRST_COMPLETED)
                broke = False
                for f in done:
                    j, _ = fut.pop(f)
                    try:
                        got = f.result()
                        err = [r for r in got if "error" in r]
                        if err and tries.get(j, 0) < 2:          # an episode that raised: rerun it whole (twice at most)
                            tries[j] = tries.get(j, 0) + 1
                            failed.append((j, "episode error: " + err[0]["error"][:250]))
                            queue.append(j)
                            continue
                        rows += got
                        todo.remove(j)
                    except BrokenProcessPool:
                        failed.append((j, "worker crashed (pool broken)"))
                        broke = True
                    except Exception as e:                       # noqa: BLE001 — the episode raised: rerun it
                        failed.append((j, f"{type(e).__name__}: {e}"[:300]))
                hung = [(f, j) for f, (j, ts) in fut.items() if time.time() - ts > TIMEOUT]
                if broke or hung:
                    failed += [(j, "timeout") for _, j in hung]
                    failed += [(j, "pool torn down") for f, (j, _) in fut.items() if all(j != h for _, h in hung)]
                    for p in list((getattr(ex, "_processes", None) or {}).values()):
                        p.kill()
                    fut.clear()
                    break
                if done:
                    print(f"{len(rows)}/{len(jobs)} episodes, {time.time() - t0:.0f}s", flush=True)
        for j, why in failed:
            reruns.append({"job": j, "kind": jobs[j][0].get("kind"), "task": jobs[j][0]["name"], "i": jobs[j][1],
                           "why": why})
        if todo:
            print(f"rerunning {len(todo)} episodes in a fresh pool ({len(failed)} failed)", flush=True)
    res = {"config": {"kinds": list(kinds), "priors": prior.split(","), "n": len(idx), "observe": LP.OBSERVE,
                      "state_model": LP.STATE_MODEL, "procs": procs, "stagger_s": STAGGER, "timeout_s": TIMEOUT,
                      "switches": {k: v for k, v in sorted(os.environ.items()) if k.startswith("SWM_")}},
           "rows": rows, "reruns": reruns, "seconds": time.time() - t0}
    json.dump(res, open(out, "w"), indent=1)
    print(f"done: {len(rows)} episodes, {len(reruns)} reruns, {time.time() - t0:.0f}s → {out}", flush=True)
    return res


if __name__ == "__main__":  # pragma: no cover
    kw = dict(a.split("=", 1) for a in sys.argv[2:])
    kw = {k: int(v) if v.isdigit() else v for k, v in kw.items()}
    {"run": run}[sys.argv[1]](**kw)
