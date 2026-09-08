"""Headless Kaggle API client for dataset and GPU kernel management."""
from __future__ import annotations
import json
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional
from config.settings import get_settings

class KagglePipelineClient:
    def __init__(self):
        settings = get_settings()
        self.dataset_slug = settings.kaggle_dataset_slug
        self.kernel_slug = settings.kaggle_kernel_slug
        self.gpu_enabled = settings.kaggle_gpu_enabled
        self.mock = settings.mock_kaggle
        self._api = None
        self._username: Optional[str] = None

    @property
    def api(self):
        if self._api is None and not self.mock:
            import kaggle
            self._api = kaggle.api
        return self._api

    def get_username(self) -> str:
        if self.mock:
            return "mock_user"
        if self._username:
            return self._username

        # Try from config or API
        try:
            user = self.api.config_values.get("username")
            if user:
                self._username = user
                return user
        except Exception:
            pass

        # Try to infer from access token introspection
        try:
            import kaggle.api.kaggle_api_extended
            token = self.api.config_values.get("token")
            if token:
                username = self.api._introspect_token(token)
                if username:
                    self._username = username
                    return username
        except Exception:
            pass

        # Default fallback
        self._username = "default_user"
        return self._username

    def upload_dataset(self, data_folder: Path, version_notes: str = "New training batch") -> str:
        """Creates or updates a Kaggle dataset containing the training batch."""
        if self.mock:
            return f"{self.get_username()}/{self.dataset_slug}"

        username = self.get_username()
        dataset_id = f"{username}/{self.dataset_slug}"
        meta_file = data_folder / "dataset-metadata.json"

        meta_payload = {
            "title": "Code Generator RL Feedback Dataset",
            "id": dataset_id,
            "licenses": [{"name": "CC0-1.0"}],
        }
        meta_file.write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")

        try:
            # Check if dataset exists
            self.api.dataset_status(dataset_id)
            # If exists, push new version
            self.api.dataset_create_version(
                folder=str(data_folder),
                version_notes=version_notes,
                quiet=False,
            )
        except Exception:
            # If not exists or error, create new
            try:
                self.api.dataset_create_new(
                    folder=str(data_folder),
                    public=False,
                    quiet=False,
                )
            except Exception as e:
                # If already exists error, retry as version
                if "already exists" in str(e).lower():
                    self.api.dataset_create_version(
                        folder=str(data_folder),
                        version_notes=version_notes,
                        quiet=False,
                    )
                else:
                    raise e

        return dataset_id

    def normalize_kernel_id(self, kernel_id: str) -> str:
        """Normalizes any kernel reference (e.g. /code/user/slug, https://kaggle.com/code/user/slug) to '{username}/{slug}'."""
        clean = kernel_id.strip()
        if "kaggle.com/code/" in clean:
            clean = clean.split("kaggle.com/code/")[-1]
        elif clean.startswith("/code/"):
            clean = clean[len("/code/"):]
        elif clean.startswith("code/"):
            clean = clean[len("code/"):]
        clean = clean.strip("/")
        parts = clean.split("/")
        if len(parts) >= 2:
            return f"{parts[0]}/{parts[1]}"
        elif len(parts) == 1 and parts[0]:
            return f"{self.get_username()}/{parts[0]}"
        return f"{self.get_username()}/{self.kernel_slug}"

    def push_kernel(self, kernel_dir: Path, script_name: str = "train_dpo.py") -> str:
        """Configures and pushes a GPU training kernel to Kaggle."""
        username = self.get_username()
        kernel_id = f"{username}/{self.kernel_slug}"

        if self.mock:
            return kernel_id

        meta_file = kernel_dir / "kernel-metadata.json"
        meta_payload = {
            "id": kernel_id,
            "title": self.kernel_slug,
            "code_file": script_name,
            "language": "python",
            "kernel_type": "script",
            "is_private": True,
            "enable_gpu": self.gpu_enabled,
            "enable_internet": True,
            "dataset_sources": [f"{username}/{self.dataset_slug}"],
            "competition_sources": [],
            "kernel_sources": [],
        }
        meta_file.write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")

        response = self.api.kernels_push(str(kernel_dir))
        if hasattr(response, "error") and response.error:
            raise RuntimeError(f"Kaggle kernel push failed: {response.error}")
        if hasattr(response, "ref") and response.ref:
            return self.normalize_kernel_id(response.ref)
        return kernel_id

    def poll_kernel_status(
        self,
        kernel_id: str,
        timeout_seconds: int = 1800,
        poll_interval: int = 15,
        status_callback: Optional[Callable[[str], None]] = None,
    ) -> str:
        """Polls Kaggle kernel status until completion, failure, or timeout."""
        clean_kernel_id = self.normalize_kernel_id(kernel_id)
        if self.mock:
            if status_callback:
                status_callback("running (mock)")
                time.sleep(1)
                status_callback("complete (mock)")
            return "complete"

        start = time.time()
        while time.time() - start < timeout_seconds:
            try:
                status_obj = self.api.kernels_status(clean_kernel_id)
                # Extract status string
                status = getattr(status_obj, "status", None)
                if status is None and isinstance(status_obj, dict):
                    status = status_obj.get("status")
                status_str = str(status).lower() if status else "unknown"
            except Exception as e:
                # Handle initial queue/propagation delay or transient API error
                first_line = str(e).splitlines()[0] if str(e) else "unknown"
                status_str = f"queued / propagating ({first_line[:50]})"

            if status_callback:
                status_callback(status_str)

            if "complete" in status_str:
                return "complete"
            if "error" in status_str or "failed" in status_str:
                return "error"
            if "cancel" in status_str:
                return "canceled"

            time.sleep(poll_interval)

        return "timeout"

    def download_outputs(self, kernel_id: str, download_dir: Path) -> Path:
        """Downloads artifacts (LoRA adapter / weights) from the finished kernel."""
        download_dir.mkdir(parents=True, exist_ok=True)
        clean_kernel_id = self.normalize_kernel_id(kernel_id)
        if self.mock:
            # Create a mock adapter file
            mock_file = download_dir / "adapter_config.json"
            mock_file.write_text(json.dumps({"base_model": "qwen2.5-coder:1.5b", "mock": True}), encoding="utf-8")
            return download_dir

        self.api.kernels_output(clean_kernel_id, path=str(download_dir))
        return download_dir
