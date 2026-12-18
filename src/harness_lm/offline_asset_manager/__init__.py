"""Offline asset manager: edge config, SHA-256 manifest verification, torch-free hardware probe and model selection
(context/02 section 8)."""

from harness_lm.offline_asset_manager.edge_config import (
    ConfidenceThresholds,
    EdgeConfig,
    default_edge_config_yaml,
    load_edge_config,
)
from harness_lm.offline_asset_manager.hardware import (
    GpuInfo,
    HardwareReport,
    gpu_layers_for,
    parse_nvidia_smi,
    probe_gpu,
    probe_hardware,
)
from harness_lm.offline_asset_manager.manager import LLMChoice, OfflineAssetManager
from harness_lm.offline_asset_manager.manifest import (
    AssetVerifier,
    Manifest,
    ManifestEntry,
    entry_for,
    load_manifest,
    sha256_file,
    write_manifest,
)

__all__ = [
    "AssetVerifier",
    "ConfidenceThresholds",
    "EdgeConfig",
    "GpuInfo",
    "HardwareReport",
    "LLMChoice",
    "Manifest",
    "ManifestEntry",
    "OfflineAssetManager",
    "default_edge_config_yaml",
    "entry_for",
    "gpu_layers_for",
    "load_edge_config",
    "load_manifest",
    "parse_nvidia_smi",
    "probe_gpu",
    "probe_hardware",
    "sha256_file",
    "write_manifest",
]
