---
name: self-healer
description: Automated diagnostic engine that detects and resolves environment, credential, network, sandbox, and training failures without human intervention.
---

# Self-Healer Skill

## Purpose
Provides self-correcting diagnostics and automatic remediation for common failure modes across the local Ollama instance, sandbox execution, buffer integrity, and Kaggle API.

## Capabilities
- Detects and strips UTF-8 BOM and corrupt characters from Kaggle tokens.
- Verifies Ollama connectivity and triggers model pulls when missing.
- Cleans zombie sandbox processes and orphaned temporary files.
- Validates SQLite schema integrity and repairs broken buffer indexes.
