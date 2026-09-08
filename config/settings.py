"""Centralized application settings using Pydantic Settings."""
from __future__ import annotations
from pathlib import Path
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    # Continuous Retraining Trigger
    retrain_threshold: int = Field(
        default=5,
        description="Number of user interactions before triggering headless retraining on Kaggle."
    )
    
    # Ollama Local SLM Configuration
    ollama_base_url: str = Field(
        default="http://localhost:11434",
        description="Base URL for the local Ollama instance."
    )
    base_model: str = Field(
        default="qwen2.5-coder:1.5b",
        description="Base model to pull and fine-tune."
    )
    active_model: str = Field(
        default="qwen2.5-coder:1.5b",
        description="Currently active model tag in Ollama."
    )
    custom_model_alias: str = Field(
        default="code-generator-rl:latest",
        description="Alias for the fine-tuned model created in Ollama."
    )

    # Kaggle API Configuration
    kaggle_dataset_slug: str = Field(
        default="codegen-rl-dataset",
        description="Kaggle dataset slug to push interaction batches to."
    )
    kaggle_kernel_slug: str = Field(
        default="codegen-rl-trainer",
        description="Kaggle kernel slug executing the training job."
    )
    kaggle_gpu_enabled: bool = Field(
        default=True,
        description="Enable GPU on Kaggle kernel (T4 or P100)."
    )
    mock_kaggle: bool = Field(
        default=False,
        description="If True, simulates Kaggle cloud runs locally for rapid testing."
    )

    # Storage Paths
    data_dir: Path = Field(
        default=Path("data"),
        description="Directory for local training data and model artifacts."
    )
    buffer_file: Path = Field(
        default=Path("data/feedback_buffer.jsonl"),
        description="Persistent JSONL file storing interaction records."
    )
    db_file: Path = Field(
        default=Path("data/feedback_buffer.db"),
        description="SQLite database file for transactional state and counters."
    )

    # Sandbox Constraints
    sandbox_timeout_seconds: float = Field(
        default=5.0,
        description="Execution timeout in seconds for generated code."
    )
    max_repair_attempts: int = Field(
        default=3,
        description="Maximum number of consecutive self-healing repair attempts when sandbox execution fails."
    )

    model_config = SettingsConfigDict(
        env_prefix="CODEGEN_",
        env_file=".env",
        extra="ignore"
    )

_settings: Settings | None = None

def get_settings() -> Settings:
    global _settings
    if _settings is None:
        _settings = Settings()
        _settings.data_dir.mkdir(parents=True, exist_ok=True)
    return _settings
