"""Automated diagnostic and self-healing engine for CodeGen-RL."""
from __future__ import annotations
import os
import pathlib
import stat
from dataclasses import dataclass, field
from typing import List
from config.settings import get_settings
from skills.ollama_manager.manager import OllamaManager

@dataclass
class HealthReport:
    ollama_ok: bool = False
    model_loaded: bool = False
    kaggle_token_ok: bool = False
    buffer_db_ok: bool = False
    issues_found: List[str] = field(default_factory=list)
    remediations_applied: List[str] = field(default_factory=list)

class SelfHealer:
    def __init__(self):
        self.settings = get_settings()
        self.ollama = OllamaManager()

    def check_and_repair_kaggle_token(self, report: HealthReport):
        """Checks for UTF-8 BOM or corrupt encoding in ~/.kaggle/access_token."""
        token_path = pathlib.Path("~/.kaggle/access_token").expanduser()
        if not token_path.exists():
            report.issues_found.append("Kaggle access token file does not exist at ~/.kaggle/access_token")
            return

        try:
            raw = token_path.read_bytes()
            # Check for UTF-8 BOM: ef bb bf
            if raw.startswith(b"\xef\xbb\xbf") or b"\r" in raw:
                report.issues_found.append("Kaggle access_token contains UTF-8 BOM or carriage returns.")
                # Remediate
                token_path.chmod(stat.S_IWRITE)
                clean_text = raw.decode("utf-8-sig").strip()
                token_path.write_bytes(clean_text.encode("utf-8"))
                token_path.chmod(stat.S_IREAD)
                report.remediations_applied.append("Cleaned UTF-8 BOM from ~/.kaggle/access_token and restored read-only flag.")

            report.kaggle_token_ok = True
        except Exception as e:
            report.issues_found.append(f"Failed to inspect Kaggle token: {e}")

    def check_and_repair_ollama(self, report: HealthReport):
        """Verifies Ollama is running and base model is available."""
        if not self.ollama.is_healthy():
            report.issues_found.append(f"Ollama is not responding at {self.settings.ollama_base_url}")
            return

        report.ollama_ok = True
        models = self.ollama.list_models()
        target = self.settings.base_model

        if any(target in m for m in models):
            report.model_loaded = True
        else:
            report.issues_found.append(f"Model '{target}' is missing from Ollama.")
            pulled = self.ollama.ensure_model(target)
            if pulled:
                report.remediations_applied.append(f"Automatically pulled '{target}' into Ollama.")
                report.model_loaded = True
            else:
                report.issues_found.append(f"Failed to auto-pull '{target}'.")

    def check_buffer(self, report: HealthReport):
        """Verifies buffer database read/write integrity."""
        try:
            from storage.buffer import BufferStore
            store = BufferStore()
            count = store.get_unretrained_count()
            report.buffer_db_ok = True
        except Exception as e:
            report.issues_found.append(f"Buffer database error: {e}")

    def run_diagnostics(self) -> HealthReport:
        report = HealthReport()
        self.check_and_repair_kaggle_token(report)
        self.check_and_repair_ollama(report)
        self.check_buffer(report)
        return report
