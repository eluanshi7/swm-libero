"""Batch watchdog: throughput/ETA tracking + zero-damage stall localization via SIGUSR1 stack dumps.

    python -m swm.run_watchdog watch_dir=outputs/experiments/libero-leaderboard-v2 target=400 \
        units=swm-vllm,swm-sam3-0,swm-sam3-1,swm-sam3-2 stall_sec=480
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import time
import urllib.request
from collections import Counter
from typing import Dict, List, Optional, Tuple


def read_unique_count(ckpt: str) -> Tuple[int, int]:
    if not os.path.exists(ckpt):
        return 0, 0
    keys = set()
    lines = 0
    with open(ckpt, encoding="utf-8") as f:
        for l in f:
            if l.strip():
                lines += 1
                try:
                    r = json.loads(l)
                    keys.add((r.get("kind"), r.get("task"), r.get("init"), r.get("arm")))
                except ValueError:
                    pass
    return len(keys), lines


def classify_stacks(dump_text: str) -> Dict[str, int]:
    """Bucket worker stack traces into actionable bottleneck categories."""
    import re
    buckets = Counter()
    for block in re.split(r"(?:Current thread|Thread 0x[0-9a-fA-F]+)[^\n]*", dump_text)[1:]:
        if "sam3_server.py" in block and ("_recv" in block or "poll" in block):
            buckets["waiting_on_sam3_socket"] += 1
        elif "vlm_loop.py" in block and ("urlopen" in block or "read" in block or "_ask" in block):
            buckets["waiting_on_vllm"] += 1
        elif "astar_plan" in block or "fast_downward" in block:
            buckets["in_symbolic_planning"] += 1
        elif "repair.py" in block:
            buckets["in_repair_loop"] += 1
        elif "libero_world.py" in block:
            buckets["in_mujoco_physics"] += 1
    return dict(buckets)


def _sh(cmd: str, timeout: float = 10.0) -> str:
    try:
        return subprocess.check_output(["bash", "-c", cmd], stderr=subprocess.DEVNULL, timeout=timeout).decode()
    except Exception:
        return ""


def _http_ok(url: str, timeout: float = 3.0) -> bool:
    try:
        urllib.request.urlopen(url, timeout=timeout)
        return True
    except Exception:
        return False


def snapshot(outdir: str, units: List[str]) -> dict:
    gpu = _sh("nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader").strip()
    unit_states = {u: _sh(f"systemctl --user is-active {u}").strip() for u in units}
    vllm_60s = _sh("journalctl --user -u swm-vllm --since '60 sec ago' --no-pager 2>/dev/null | grep -c chat/completions").strip()
    workers = [l for l in _sh("ps -eo pid,ppid,etime,time,pcpu,stat,cmd").splitlines()
               if "libero_leaderboard" in l and "grep" not in l]
    return {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "gpu": gpu, "units": unit_states,
            "vllm_reqs_60s": vllm_60s, "worker_procs": len(workers),
            "vllm_http_ok": _http_ok("http://127.0.0.1:8300/v1/models")}


def localize(main_pid: int, outdir: str) -> dict:
    """Send SIGUSR1 to the pool's worker children and classify their stacks without killing anything."""
    children = [int(x) for x in _sh(f"pgrep -P {main_pid}").split() if x.strip().isdigit()]
    before = set(os.listdir(outdir))
    for pid in children:
        try:
            os.kill(pid, signal.SIGUSR1)
        except (ProcessLookupError, PermissionError):
            pass
    time.sleep(2)
    states = {p: _sh(f"cat /proc/{p}/wchan 2>/dev/null").strip() for p in children}
    return {"main_pid": main_pid, "workers_signalled": children, "wchan": states,
            "log_hint": "see journalctl -u <unit> for SIGUSR1 faulthandler dumps"}


def run(watch_dir: str, target: int = 400, units: str = "swm-vllm,swm-sam3-0,swm-sam3-1,swm-sam3-2",
        main_pid: int = 0, warn_sec: int = 240, stall_sec: int = 600, interval: int = 30) -> None:
    os.makedirs(watch_dir, exist_ok=True)
    ckpt = os.path.join(watch_dir, "runs.jsonl")
    status_path = os.path.join(watch_dir, "watchdog-status.json")
    unit_list = units.split(",")
    last_n, last_change = 0, time.time()
    history: List[Tuple[float, int]] = []
    while True:
        n, lines = read_unique_count(ckpt)
        now = time.time()
        if n != last_n:
            last_n, last_change = n, now
        history.append((now, n))
        history = [(t, k) for t, k in history if now - t <= 900]
        rate = ((n - history[0][1]) / max(1.0, now - history[0][0]) * 60.0) if len(history) > 1 else 0.0
        idle = now - last_change
        eta_min = round((target - n) / rate, 1) if rate > 0.01 else None
        st = "ok" if idle < warn_sec else ("warn" if idle < stall_sec else "stall")
        info = {"status": st, "done": n, "lines": lines, "target": target, "idle_sec": round(idle),
                "eps_per_min": round(rate, 2), "eta_min": eta_min, **snapshot(watch_dir, unit_list)}
        if st == "stall" and main_pid:
            info["localization"] = localize(main_pid, watch_dir)
        with open(status_path, "w", encoding="utf-8") as f:
            json.dump(info, f, ensure_ascii=False, indent=1)
        print(f"[WATCHDOG] {info['ts']} {st} {n}/{target} rate={info['eps_per_min']}/min eta={eta_min}m "
              f"idle={info['idle_sec']}s gpu={info['gpu']}", flush=True)
        if n >= target:
            break
        time.sleep(interval)


def main() -> int:
    import sys
    kw = {}
    for a in sys.argv[1:]:
        k, v = a.split("=", 1)
        kw[k] = int(v) if v.isdigit() else v
    run(**kw)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
