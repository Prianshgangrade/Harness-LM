"""Offline Asset Manager package: config, hardware budgets, and SHA-256 manifest verification."""

from harness_lm.contracts import (
    AssetEntry,
    AssetManifest,
    AssetManifestReport,
    AssetStatus,
    EdgeError,
    EdgeRuntimeError,
    ErrorCode,
    HardwareProfile,
)
from harness_lm.offline_asset_manager.config import (
    ApiSettings,
    EdgeConfig,
    HardwareSettings,
    LLMModelConfig,
    LLMSettings,
    OfflineSettings,
    RerankerSettings,
    RetrieverSettings,
    RetrieverVariantConfig,
    enforce_offline_env,
    find_project_root,
    load_edge_config,
    verify_offline_env_active,
)
from harness_lm.offline_asset_manager.hardware import probe_hardware
from harness_lm.offline_asset_manager.manager import OfflineAssetManager
from harness_lm.offline_asset_manager.manifest import (
    compute_sha256,
    load_manifest,
    verify_manifest,
    write_manifest,
)

__all__ = [
    "ApiSettings",
    "AssetEntry",
    "AssetManifest",
    "AssetManifestReport",
    "AssetStatus",
    "EdgeConfig",
    "EdgeError",
    "EdgeRuntimeError",
    "ErrorCode",
    "HardwareProfile",
    "HardwareSettings",
    "LLMModelConfig",
    "LLMSettings",
    "OfflineAssetManager",
    "OfflineSettings",
    "RerankerSettings",
    "RetrieverSettings",
    "RetrieverVariantConfig",
    "compute_sha256",
    "enforce_offline_env",
    "find_project_root",
    "load_edge_config",
    "load_manifest",
    "probe_hardware",
    "verify_manifest",
    "verify_offline_env_active",
    "write_manifest",
]
