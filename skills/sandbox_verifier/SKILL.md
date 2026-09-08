---
name: sandbox-verifier
description: Validates Python code syntax via AST, cleans markdown formatting, and safely executes generated code in isolated subprocesses with timeout protection.
---

# Sandbox Verifier Skill

## Purpose
Provides secure, isolated verification of generated Python code without compromising host stability.

## Capabilities
- Markdown code block extraction (` ```python ... ``` `).
- Syntax parsing and AST error localization.
- Isolated subprocess execution with strict timeout limits (default: 5.0 seconds).
- Assertion counting and test evaluation.
- Execution metric collection (duration, stdout, stderr, exception types).
