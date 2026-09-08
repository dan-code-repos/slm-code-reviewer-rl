---
name: kaggle-pipeline
description: Automates headless Kaggle dataset creation/updates, GPU kernel dispatching, execution status tracking, and output artifact downloading.
---

# Kaggle Pipeline Skill

## Purpose
Provides automated, headless cloud execution on Kaggle GPUs for retraining the Small Language Model.

## Capabilities
- Authenticates using the configured Kaggle access token or API credentials.
- Creates and updates Kaggle Datasets with DPO preference pairs.
- Configures and pushes GPU-enabled Kaggle Kernels (`enable_gpu: true`).
- Polls execution status headlessly (`queued` -> `running` -> `complete`).
- Downloads trained LoRA weights from Kaggle kernel outputs.
