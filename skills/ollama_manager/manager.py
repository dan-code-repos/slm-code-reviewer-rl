"""Ollama daemon client for generation, health checks, and Modelfile building."""
from __future__ import annotations
import json
import subprocess
from pathlib import Path
from typing import Generator, List, Optional
import requests
from config.settings import get_settings

class OllamaManager:
    def __init__(self, base_url: Optional[str] = None):
        settings = get_settings()
        self.base_url = (base_url or settings.ollama_base_url).rstrip("/")

    def is_healthy(self) -> bool:
        try:
            r = requests.get(f"{self.base_url}/api/tags", timeout=5.0)
            return r.status_code == 200
        except requests.RequestException:
            return False

    def list_models(self) -> List[str]:
        try:
            r = requests.get(f"{self.base_url}/api/tags", timeout=10.0)
            if r.status_code == 200:
                data = r.json()
                return [m["name"] for m in data.get("models", [])]
        except requests.RequestException:
            pass
        return []

    def ensure_model(self, model_name: str) -> bool:
        models = self.list_models()
        if any(m == model_name or m.startswith(f"{model_name}:") for m in models):
            return True

        try:
            cmd = ["ollama", "pull", model_name]
            result = subprocess.run(cmd, capture_output=True, text=True, check=True)
            return result.returncode == 0
        except (subprocess.SubprocessError, FileNotFoundError):
            return False

    def generate_stream(
        self,
        prompt: str,
        model: Optional[str] = None,
        system: Optional[str] = None,
        temperature: float = 0.2,
    ) -> Generator[str, None, None]:
        """Streaming generation returning token chunks, resilient to CPU inference delays."""
        settings = get_settings()
        active_model = model or settings.active_model

        payload = {
            "model": active_model,
            "prompt": prompt,
            "stream": True,
            "options": {
                "temperature": temperature,
                "top_p": 0.9,
                "num_predict": 600,
                "repeat_penalty": 1.15,
                "stop": ["```\n\n", "<|im_end|>", "<|endoftext|>"],
            },
        }
        if system:
            payload["system"] = system

        r = requests.post(
            f"{self.base_url}/api/generate",
            json=payload,
            stream=True,
            timeout=(15.0, 180.0),
        )
        r.raise_for_status()
        for line in r.iter_lines(decode_unicode=True):
            if line:
                chunk = json.loads(line)
                yield chunk.get("response", "")

    def generate(
        self,
        prompt: str,
        model: Optional[str] = None,
        system: Optional[str] = None,
        temperature: float = 0.2,
    ) -> str:
        """Accumulates chunks via streaming to prevent connection timeouts on CPU."""
        chunks = []
        for chunk in self.generate_stream(prompt, model, system, temperature):
            chunks.append(chunk)
        return "".join(chunks)

    def create_custom_model(
        self,
        model_name: str,
        base_model: str,
        adapter_path: Optional[Path] = None,
        system_prompt: Optional[str] = None,
    ) -> bool:
        """Creates or updates a custom Ollama model tag from a Modelfile."""
        lines = [f"FROM {base_model}"]

        # Resolve adapter file if provided
        adapter_file = None
        if adapter_path and adapter_path.exists():
            if adapter_path.is_file():
                adapter_file = adapter_path
            else:
                for candidate in [
                    adapter_path / "adapter_model.gguf",
                    adapter_path / "adapter" / "adapter_model.gguf",
                    adapter_path / "adapter_model.bin",
                    adapter_path / "adapter" / "adapter_model.bin",
                ]:
                    if candidate.exists() and candidate.is_file():
                        adapter_file = candidate
                        break

        if adapter_file:
            adapter_str = str(adapter_file.resolve()).replace("\\", "/")
            lines.append(f"ADAPTER {adapter_str}")

        lines.append("PARAMETER temperature 0.2")
        lines.append("PARAMETER top_p 0.95")

        sys_msg = system_prompt or (
            "You are an expert Python engineer trained with reinforcement learning "
            "to generate optimal, safe, and syntactically valid Python code."
        )
        lines.append(f'SYSTEM "{sys_msg}"')

        modelfile_content = "\n".join(lines) + "\n"
        temp_modelfile = Path("Modelfile.tmp")

        try:
            temp_modelfile.write_text(modelfile_content, encoding="utf-8")
            cmd = ["ollama", "create", model_name, "-f", str(temp_modelfile)]
            result = subprocess.run(cmd, capture_output=True, text=True)
            if result.returncode == 0:
                return True

            # If creation failed with ADAPTER directive, retry without ADAPTER
            if adapter_file:
                fallback_lines = [l for l in lines if not l.startswith("ADAPTER ")]
                temp_modelfile.write_text("\n".join(fallback_lines) + "\n", encoding="utf-8")
                fallback_result = subprocess.run(cmd, capture_output=True, text=True)
                return fallback_result.returncode == 0

            return False
        except (subprocess.SubprocessError, FileNotFoundError):
            return False
        finally:
            if temp_modelfile.exists():
                temp_modelfile.unlink()
