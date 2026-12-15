"""High-level OfflineAssetManager orchestrating config, hardware probe, and manifest verification."""

from __future__ import annotations

import logging
import time
from pathlib import Path

import psutil

from harness_lm.contracts import (
    AssetManifestReport,
    EdgeError,
    EdgeRuntimeError,
    ErrorCode,
    HardwareProfile,
)
from harness_lm.offline_asset_manager.config import (
    EdgeConfig,
    LLMModelConfig,
    RetrieverVariantConfig,
    load_edge_config,
)
from harness_lm.offline_asset_manager.hardware import probe_hardware
from harness_lm.offline_asset_manager.manifest import verify_manifest

logger = logging.getLogger(__name__)


class OfflineAssetManager:
    """Single source of truth for verified local models, indexes, and edge budgets."""

    def __init__(
        self,
        config: EdgeConfig,
        project_root: Path,
        hardware: HardwareProfile,
        manifest_report: AssetManifestReport,
        cold_start_ms: float,
        memory_delta_mb: float,
    ) -> None:
        self.config = config
        self.project_root = project_root
        self.hardware = hardware
        self.manifest_report = manifest_report
        self.cold_start_ms = cold_start_ms
        self.memory_delta_mb = memory_delta_mb
        self._asset_index: dict[str, str] = {
            item.asset_id: item.resolved_path for item in manifest_report.assets if item.exists
        }

    @classmethod
    def initialize(
        cls,
        config_path: str | Path | None = None,
        project_root: Path | None = None,
        strict: bool = True,
        force_cpu: bool = False,
    ) -> OfflineAssetManager:
        """Load config, enforce offline flags, probe hardware, and verify manifest checksums."""
        proc = psutil.Process()
        rss_before_mb = float(proc.memory_info().rss) / (1024.0 * 1024.0)
        t0 = time.perf_counter()

        cfg, root = load_edge_config(config_path=config_path, project_root=project_root)
        hardware = probe_hardware(cfg.hardware, force_cpu=force_cpu)
        manifest_file = cfg.resolve_path(cfg.offline.manifest_path, project_root=root)

        report = verify_manifest(
            manifest_path=manifest_file,
            project_root=root,
            hardware=hardware,
            verify_hashes=cfg.offline.verify_sha256_on_startup,
        )

        if strict and not report.all_required_valid:
            first_error = next((item.error for item in report.assets if item.error is not None), None)
            if first_error is not None:
                raise EdgeRuntimeError(first_error)
            raise EdgeRuntimeError(
                EdgeError(
                    code=ErrorCode.ASSET_MISSING,
                    component="offline-asset-manager",
                    message="One or more required offline assets failed verification.",
                    recoverable=False,
                )
            )

        cold_start_ms = (time.perf_counter() - t0) * 1000.0
        rss_after_mb = float(proc.memory_info().rss) / (1024.0 * 1024.0)
        memory_delta_mb = max(0.0, rss_after_mb - rss_before_mb)

        logger.info(
            "OfflineAssetManager ready (profile=%s, assets_ok=%s, verify=%.2f ms, rss=%.1f MB, delta=+%.2f MB).",
            hardware.profile_name,
            report.all_required_valid,
            cold_start_ms,
            rss_after_mb,
            memory_delta_mb,
        )

        return cls(
            config=cfg,
            project_root=root,
            hardware=hardware,
            manifest_report=report,
            cold_start_ms=round(cold_start_ms, 2),
            memory_delta_mb=round(memory_delta_mb, 2),
        )

    def resolve_retriever_paths(self, variant: str | None = None) -> tuple[Path, Path]:
        """Return verified local `(onnx_path, tokenizer_json_path)` for a configured retriever variant."""
        selected_key = variant or self.config.retriever.default_variant
        spec: RetrieverVariantConfig | None = self.config.retriever.variants.get(selected_key)
        if spec is None:
            raise EdgeRuntimeError(
                EdgeError(
                    code=ErrorCode.VALIDATION_ERROR,
                    component="offline-asset-manager",
                    message=f"Unknown retriever variant '{selected_key}'.",
                    details={"available_variants": list(self.config.retriever.variants.keys())},
                )
            )

        onnx_path = self.config.resolve_path(spec.onnx_path, self.project_root)
        tokenizer_path = self.config.resolve_path(spec.tokenizer_json, self.project_root)
        for label, p in (("onnx_path", onnx_path), ("tokenizer_json", tokenizer_path)):
            if not p.exists():
                raise EdgeRuntimeError(
                    EdgeError(
                        code=ErrorCode.ASSET_MISSING,
                        component="offline-asset-manager",
                        message=f"Retriever {label} missing at '{p}'. Remote download is forbidden.",
                        recoverable=False,
                        details={"variant": selected_key, "path": str(p)},
                    )
                )
        return onnx_path, tokenizer_path

    def resolve_llm_spec(self, model_id: str | None = None) -> tuple[str, LLMModelConfig, Path, int]:
        """Resolve local GGUF path and hardware-safe `n_gpu_layers` for the active profile."""
        if model_id is not None:
            selected_id = model_id
        elif self.hardware.profile_name == "compact_edge":
            selected_id = self.config.llm.fallback_compact_model
        else:
            selected_id = self.config.llm.default_model

        spec = self.config.llm.models.get(selected_id)
        if spec is None:
            raise EdgeRuntimeError(
                EdgeError(
                    code=ErrorCode.VALIDATION_ERROR,
                    component="offline-asset-manager",
                    message=f"Unknown LLM profile '{selected_id}'.",
                    details={"available_models": list(self.config.llm.models.keys())},
                )
            )

        gguf_path = self.config.resolve_path(spec.gguf_path, self.project_root)
        if not gguf_path.exists():
            raise EdgeRuntimeError(
                EdgeError(
                    code=ErrorCode.ASSET_MISSING,
                    component="offline-asset-manager",
                    message=f"GGUF weights for '{selected_id}' missing at '{gguf_path}'.",
                    recoverable=False,
                    details={"model_id": selected_id, "path": str(gguf_path)},
                )
            )

        effective_gpu_layers = min(spec.max_gpu_layers, self.hardware.recommended_n_gpu_layers)
        if spec.max_gpu_layers > 0 and effective_gpu_layers < spec.max_gpu_layers:
            logger.warning(
                "Capping '%s' n_gpu_layers from %d -> %d based on free VRAM (%.1f MB).",
                selected_id,
                spec.max_gpu_layers,
                effective_gpu_layers,
                self.hardware.free_vram_mb,
            )

        return selected_id, spec, gguf_path, effective_gpu_layers

    def resolve_reranker_dir(self) -> Path:
        """Return verified local directory path for the Stage-2 Cross-Encoder (`local_files_only=True`)."""
        local_dir = self.config.resolve_path(self.config.retriever.reranker.local_dir, self.project_root)
        if not local_dir.exists() or not (local_dir / "config.json").exists():
            raise EdgeRuntimeError(
                EdgeError(
                    code=ErrorCode.ASSET_MISSING,
                    component="offline-asset-manager",
                    message=(
                        f"Local Cross-Encoder bundle not found at '{local_dir}'. "
                        "Remote Hub fetch is disabled in offline mode."
                    ),
                    recoverable=True,
                    details={"local_dir": str(local_dir)},
                )
            )
        return local_dir

    def resolve_index_dir(self, corpus_id: str, variant: str | None = None, index_type: str | None = None) -> Path:
        """Return deterministic local folder path for persisted FAISS + BM25 index artifacts."""
        root_idx = self.config.resolve_path(self.config.retriever.index_root, self.project_root)
        v = variant or self.config.retriever.default_variant
        t = index_type or self.config.retriever.default_index_type
        return root_idx / f"{corpus_id}_{v}_{t}"
