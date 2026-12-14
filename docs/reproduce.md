# Reproducing SWM on LIBERO-Pro Goal

## 1. Hardware & Software

- **GPU node used for M14:** 1× NVIDIA RTX 4090 48 GB, 32 CPU cores, 128 GB RAM, Ubuntu 22.04.
- **CPU-only audit:** any x86_64 machine with Python ≥ 3.10 (no GPU or MuJoCo required).
- **Models:**
  - Perception VLM: Qwen3.5-4B served via vLLM with LoRA adapter `qwen35-4b-v6sm` (predicate error rate 8.10% → 1.07%).
  - Segmentation: SAM3 (`sam3_hf_server.py` / `sam3_server.py`) producing masks for RGB-D point-cloud geometry (`SWM_SKILL_GEOM=seg`).
  - Optional VLA route: frozen `π0.5` (`SWM_LIBERO_ASSIST=0`).

## 2. Benchmark Data

Download `bddl_files` and `init_files` from the official [LIBERO-Pro Hugging Face dataset](https://huggingface.co/datasets/zhouxueyang/LIBERO-Pro) (CC-BY-4.0) and point `SWM_LIBERO_PRO_DATA` to that directory.

## 3. Compliance Contract

`swm.libero_leaderboard` enforces and audits:

- `SWM_GOAL_FROM=language`: goals are compiled from natural-language instructions; BDDL goals are used only by the simulator's independent success check.
- `SWM_LIBERO_ASSIST=0`: no sticky grasps or applied external forces.
- `SWM_SKILL_GEOM=seg`: skill geometry is estimated from SAM3 masks + RGB-D point clouds; any fallback to simulator poses is logged per episode in `geom_fallbacks`.
- `SWM_STATE_MODEL=1`: explicit state-model predicates enabled.

## 4. Official Goal Evaluation (2,000 Episodes)

```bash
export SWM_LIBERO_PRO_DATA=/path/to/libero-pro-data
python -m swm.libero_leaderboard dry_run=0 \
  kinds=task,swap,object,lan init_start=0 n=50 procs=6 \
  local_repair=0 max_control_steps=300 episode_timeout_sec=600 \
  outdir=results/official_goal
```

Aggregate outputs (`summary.json`, `tables.json`) are provided in `results/`. Per-episode logs are available from the authors upon request for benchmark verification.

## 5. Prebuilt Binary Notes

In the `swm-libero-linux-x86_64` distribution, the core geometric prior and search/gating modules (`swm/pc_geom`, `swm/search`, `swm/repair`, `swm/gate3`) are shipped as compiled Cython extensions for **Linux x86_64 / CPython 3.10**, while the evaluation harness (`swm/libero_leaderboard.py`), state model, and perception interfaces remain readable Python source for compliance auditing. The pure-source distribution supports any Python ≥ 3.10 platform.

## 6. Docker Smoke Check (CPU)

```bash
docker build -t swm-libero .
docker run --rm swm-libero
```
