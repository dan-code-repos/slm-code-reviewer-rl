---
name: ollama-manager
description: Controls local Ollama daemon, model inspection, code generation streaming, and dynamic Modelfile creation for model hot-swapping.
---

# Ollama Manager Skill

## Purpose
Manages all interactions with the local Small Language Model (SLM) running on Ollama (`http://localhost:11434`).

## Capabilities
- Verifies Ollama service health and lists installed models.
- Pulls required models (e.g. `qwen2.5-coder:1.5b`).
- Streams completions from the `/api/generate` endpoint.
- Builds and updates custom model tags via `ollama create -f Modelfile`.
- Applies fine-tuned LoRA adapters directly to the local model instance.
