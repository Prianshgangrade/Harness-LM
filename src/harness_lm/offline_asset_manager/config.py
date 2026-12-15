"""YAML configuration loader and offline environment policy enforcement."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from harness_lm.contracts import (
    EdgeError,
    EdgeRuntimeError,
    ErrorCode,
    IndexType,
    RetrievalMode,
)


class OfflineSettings(BaseModel):
    """Air-gapped environment and manifest flags."""

    model_config = ConfigDict(extra="forbid")

    enforce_env: bool = True
    hf_hub_offline: bool = True
    transformers_offline: bool = True
    hf_datasets_offline: bool = True
    disable_telemetry: bool = True
    verify_sha256_on_startup: bool = True
    manifest_path: str = "models/manifest.json"


class HardwareSettings(BaseModel):
    """Host CPU/RAM/VRAM budget ceilings."""

    model_config = ConfigDict(extra="forbid")

    profile: Literal["auto", "standard_4gb", "compact_edge", "cpu_only"] = "auto"
    max_ram_mb: float = Field(default=4096.0, gt=256.0)
    max_vram_mb: float = Field(default=4096.0, ge=0.0)
    vram_reserve_mb: float = Field(default=512.0, ge=0.0)
    cpu_threads_cap: int = Field(default=6, ge=1, le=64)


class RetrieverVariantConfig(BaseModel):
    """ONNX retriever binary + fast tokenizer pair."""

    model_config = ConfigDict(extra="forbid")

    onnx_path: str
    tokenizer_json: str


class RerankerSettings(BaseModel):
    """Optional Stage-2 local Cross-Encoder settings."""

    model_config = ConfigDict(extra="forbid")

    enabled_by_default: bool = False
    local_dir: str = "models/cross_encoder/ms-marco-MiniLM-L-6-v2"
    device: Literal["cpu"] = "cpu"


class RetrieverSettings(BaseModel):
    """Hybrid FAISS + BM25 + ONNX retriever configuration."""

    model_config = ConfigDict(extra="forbid")

    default_variant: str = "medqa_ft_int8"
    variants: dict[str, RetrieverVariantConfig]
    max_length: int = Field(default=256, ge=32, le=512)
    batch_size: int = Field(default=32, ge=1, le=32)
    onnx_providers: list[str] = Field(default_factory=lambda: ["CPUExecutionProvider"])
    index_root: str = "indexes"
    default_index_type: IndexType = "hnsw"
    default_mode: RetrievalMode = "hybrid"
    rrf_k: int = Field(default=60, ge=1, le=200)
    semantic_weight: float = Field(default=1.0, ge=0.0, le=5.0)
    lexical_weight: float = Field(default=0.35, ge=0.0, le=5.0)
    min_semantic_confidence: float = Field(default=0.40, ge=0.0, le=1.0)
    reranker: RerankerSettings = Field(default_factory=RerankerSettings)


class LLMModelConfig(BaseModel):
    """Single GGUF model execution budget."""

    model_config = ConfigDict(extra="forbid")

    gguf_path: str
    n_ctx: int = Field(default=1024, ge=256, le=4096)
    n_batch: int = Field(default=512, ge=32, le=1024)
    max_gpu_layers: int = Field(default=0, ge=0, le=64)
    use_mmap: bool = True
    reserved_output_tokens: int = Field(default=192, ge=32, le=512)
    prompt_format: Literal["instruct", "chatml"] = "instruct"


class LLMSettings(BaseModel):
    """GGUF LLM registry and fallback profile selection."""

    model_config = ConfigDict(extra="forbid")

    default_model: str = "phi2_q4"
    fallback_compact_model: str = "tinyllama_q4"
    models: dict[str, LLMModelConfig]


class ApiSettings(BaseModel):
    """Local FastAPI server bind & timeout settings."""

    model_config = ConfigDict(extra="forbid")

    host: str = "127.0.0.1"
    port: int = Field(default=8000, ge=1, le=65535)
    request_timeout_sec: int = Field(default=120, ge=5, le=600)


class EdgeConfig(BaseModel):
    """Root validated configuration schema loaded from config/edge_config.yaml."""

    model_config = ConfigDict(extra="forbid")

    version: int = Field(default=1, ge=1)
    offline: OfflineSettings = Field(default_factory=OfflineSettings)
    hardware: HardwareSettings = Field(default_factory=HardwareSettings)
    retriever: RetrieverSettings
    llm: LLMSettings
    api: ApiSettings = Field(default_factory=ApiSettings)

    def resolve_path(self, raw_path: str | Path, project_root: Path | None = None) -> Path:
        """Resolve a config-relative path deterministically against the project root."""
        root = project_root or find_project_root()
        candidate = Path(raw_path)
        return candidate if candidate.is_absolute() else (root / candidate).resolve()


def find_project_root(start_path: str | Path | None = None) -> Path:
    """Locate HARNESS-LM repository root by walking parent directories."""
    origin = Path(start_path).resolve() if start_path is not None else Path(__file__).resolve()
    current = origin if origin.is_dir() else origin.parent
    for directory in (current, *current.parents):
        if (directory / "pyproject.toml").exists() or (directory / "GEMINI.md").exists():
            return directory
        if (directory / "config" / "edge_config.yaml").exists():
            return directory
    return Path.cwd().resolve()


def enforce_offline_env(settings: OfflineSettings | None = None) -> dict[str, str]:
    """Enforce air-gapped environment flags in the current process."""
    cfg = settings or OfflineSettings()
    applied: dict[str, str] = {}
    if not cfg.enforce_env:
        return applied

    mapping = {
        "HF_HUB_OFFLINE": "1" if cfg.hf_hub_offline else "0",
        "TRANSFORMERS_OFFLINE": "1" if cfg.transformers_offline else "0",
        "HF_DATASETS_OFFLINE": "1" if cfg.hf_datasets_offline else "0",
        "HF_HUB_DISABLE_TELEMETRY": "1" if cfg.disable_telemetry else "0",
        "STREAMLIT_BROWSER_GATHER_USAGE_STATS": "false" if cfg.disable_telemetry else "true",
    }
    for key, val in mapping.items():
        os.environ[key] = val
        applied[key] = val
    return applied


def verify_offline_env_active(settings: OfflineSettings | None = None) -> bool:
    """Return True if required Hugging Face offline guards are active in os.environ."""
    cfg = settings or OfflineSettings()
    if cfg.hf_hub_offline and os.environ.get("HF_HUB_OFFLINE") != "1":
        return False
    if cfg.transformers_offline and os.environ.get("TRANSFORMERS_OFFLINE") != "1":
        return False
    return not (cfg.hf_datasets_offline and os.environ.get("HF_DATASETS_OFFLINE") != "1")


def load_edge_config(
    config_path: str | Path | None = None,
    project_root: Path | None = None,
) -> tuple[EdgeConfig, Path]:
    """Load, validate, and enforce offline settings for config/edge_config.yaml."""
    root = find_project_root(project_root or config_path)
    resolved_path = (
        (Path(config_path) if Path(config_path).is_absolute() else (root / config_path))
        if config_path is not None
        else (root / "config" / "edge_config.yaml")
    ).resolve()

    if not resolved_path.exists():
        raise EdgeRuntimeError(
            EdgeError(
                code=ErrorCode.ASSET_MISSING,
                component="offline-asset-manager",
                message=f"Missing edge configuration file at '{resolved_path}'.",
                recoverable=False,
                details={"config_path": str(resolved_path)},
            )
        )

    try:
        raw_payload = yaml.safe_load(resolved_path.read_text(encoding="utf-8"))
        if not isinstance(raw_payload, dict):
            raise TypeError("Configuration root must be a YAML mapping.")
        cfg = EdgeConfig.model_validate(raw_payload)
    except (yaml.YAMLError, ValidationError, TypeError, ValueError) as exc:
        raise EdgeRuntimeError(
            EdgeError(
                code=ErrorCode.VALIDATION_ERROR,
                component="offline-asset-manager",
                message=f"Invalid configuration in '{resolved_path}': {exc}",
                recoverable=False,
                details={"config_path": str(resolved_path)},
            )
        ) from exc

    enforce_offline_env(cfg.offline)
    return cfg, root
