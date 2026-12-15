# Symbolic World Models (SWM) for Robot Manipulation

**🌐 Project Page & Interactive Symbolic Replay:** [https://erikishere.com/swm/](https://erikishere.com/swm/)

[![Symbolic World Models for Robot Manipulation — Evogenesis SWM](assets/poster.jpg)](https://erikishere.com/swm/)

**Object Foundation / 物演之原 (Evogenesis)** — reproducible research code for *Knowledge-Guided Hierarchical Neuro-Symbolic World Model for Robot Manipulation* (manuscript in preparation for ICML / IROS 2027).

SWM restricts vision-language models (VLMs) to **perception compilation** and **offline knowledge proposal**. Online decisions are made by a **hierarchical symbolic planner** (Task-level PDDL / partial-order search → Subtask-level vertical-contract macros → Action-level Pre/Eff operators) guarded by **three-valued contract gates (T / U / F)**. Execution is routed to deterministic geometric skills (`RuleExecutor`) or a frozen VLA (`π0.5`). Experience is distilled **offline** into a versioned four-layer knowledge bundle (`libero-kg v1.1`, Schema 1.0) — zero strategy fine-tuning and zero online LLM calls at runtime.

## LIBERO-Pro Goal Results (Official Protocol)

**Headline:** **82.95% mean success** across the four published LIBERO-Goal perturbation cells (**1,659 / 2,000 episodes = 83.0%**), with **0 strategy fine-tuning**, **0 runtime LLM calls**, and **98.4% zero-ground-truth-fallback compliance** — outperforming the best published RGB VLA by **+36.0 pts on Pos** and **+77.6 pts on Task**.

**Protocol:** 10 tasks × 50 official initial states (init 0–49) per cell × **300 control-step hard cap** (`Goal = 300` steps). Goals compiled from natural language (`SWM_GOAL_FROM=language`), physics assistance disabled (`SWM_LIBERO_ASSIST=0`), no online code repair (`local_repair=0`). VLA numbers are from the [official LIBERO-Pro leaderboard](https://github.com/Zxy-MLlab/LIBERO-PRO) (RGB-only).

| LIBERO-Goal Cell | Perturbation | **SWM (Ours, RGB-D + SAM3)** | π0.5 (RGB) | OpenVLA (RGB) | x-VLA (RGB) |
|---|---|---:|---:|---:|---:|
| **Goal (Obj)** | Object appearance / scale | **84.2%** (421/500) | 97.0% | 96.0% | 68.0% |
| **Goal (Pos)** | Object position swap | **74.0%** (370/500) | 38.0% | 0.0% | 1.0% |
| **Goal (Sem)** | Instruction paraphrase | **87.0%** (435/500) | 97.0% | 98.0% | 98.0% |
| **Goal (Task)** | Redefined task logic | **86.6%** (433/500) | 0.0% | 0.0% | 9.0% |
| **4-Cell Mean** | Unweighted mean of 4 cells | **82.95%** (1,659/2,000) | 58.0% | 48.5% | 44.0% |

### Efficiency & Compliance Summary

| Metric | SWM Result |
|---|---|
| Total physical success (300-step hard cap) | **1,659 / 2,000 (83.0%)** — all successes completed within 300 steps |
| Zero-fallback compliance | **1,967 / 2,000 (98.4%)**; clean-subset success **83.27%** (1,638/1,967) |
| Strict zero-fallback lower bound | **81.9%** (1,638/2,000, counting all 33 fallback episodes as failures) |
| Held-out seeds (`init 0–29`, 1,200 eps) vs tuning (`init 30–49`, 800 eps) | **82.83%** vs **83.12%** (no seed overfitting) |
| Mean control steps (successful episodes) | Task 182.6 · Pos 213.8 · Obj 194.4 · Sem 202.5 |
| Online cost | **$0 API** · **0 online LLM calls** · ~0.08 s CPU symbolic re-planning |

> **Modality & scope note:** SWM uses **RGB-D point clouds** (simulator depth + SAM3 segmentation) and proprioception, whereas the VLA baselines above use RGB only. Of the 33 fallback episodes (1.65%, mostly on the slippery cream cheese), 21 succeeded (63.6%) — lower than the clean subset. `Goal (Env)` is an optional fifth axis not pre-packaged in the official HF dataset; the full LIBERO-Pro `Total` spans 4 suites × 5 axes (10,000 episodes), while this release reports the complete published Goal suite.
>
> **Metric notes:** Zero wrong patches is verified on the oracle-gated self-repair ablations (M2 / M6: scene-C wrong patches = 0). In the archived `results/official_goal/*_summary.json` files, `wrong_patches: 86` counts online repair patches that had no symbolic oracle label (`correct=None` in physical evaluation; reported as `unlabeled_patches` in the current `libero_leaderboard.py`). The ~0.08 s CPU planning figure is from the Fast Downward symbolic-domain benchmark (§10.5).

### Mechanism & Ablation Highlights (see `results/tables.md`)

| Component | Without / Baseline | With SWM | Takeaway |
|---|---|---|---|
| Contract gate + `rm_confirm=2` (A1–A3) | Ungated rules: 5/5 wrong accepts, up to 115 wrong patches | **0 wrong patches** in v2 oracle; scene-C wrong patches 0 | Prevents noise from becoming false world-model edits |
| Perception LoRA (A5) | Frozen 4B: 8.10% atom error; 0/12 closed-loop successes | **1.07% atom error** (7.5× lower); 5/5 seeds invent `open_blocks` | ~1% predicate accuracy is the threshold for self-repair |
| Online 35B code repair vs step budget (A10) | 35B micro-repair: **1/74** success; 240 s wall-clock timeout: 34.5% | Pure symbolic planner + step budget: **75.8%** on same seeds | Contact bottlenecks need geometric/VLA skills, not online LLM code patches |
| Point-cloud region semantics (A12) | `_in_box` ceiling check: 53.6% within 300 steps | `_under` aligned with physics: **71.1%** within 300 steps (83.9%) | Geometric predicates must match physical semantics exactly |
| Gated self-evolution (M4) | Prior KB on 5 novel same-family tasks: **0/5** (10 failures) | Evolved KB without repair: **5/5** (1 failure) | Offline knowledge accumulation generalizes to new tasks |

## Quick Start (CPU Only)

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e .
python -m swm.libero_leaderboard dry_run=1          # compliance & NL-goal compilation audit
python -m unittest discover -s tests -q              # unit tests
```

For GPU / MuJoCo evaluation on LIBERO-Pro, see [`docs/reproduce.md`](docs/reproduce.md).

## License

MIT License (see `LICENSE`). LIBERO and LIBERO-Pro task files are distributed under CC-BY-4.0 by their respective authors.
