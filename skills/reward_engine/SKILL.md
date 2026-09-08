---
name: reward-engine
description: Formulates multi-objective reinforcement learning reward signals based on syntax validation, execution correctness, assertion passing, and user ratings.
---

# Reward Engine Skill

## Purpose
Translates code execution diagnostics into calibrated scalar and vector reward signals for RL fine-tuning (DPO/PPO).

## Capabilities
- Computes weighted rewards across syntax, runtime success, unit tests, and style.
- Penalizes runtime exceptions, timeouts, and syntax defects.
- Calibrates preference margins for DPO pair construction ($y_{chosen}$ vs $y_{rejected}$).
