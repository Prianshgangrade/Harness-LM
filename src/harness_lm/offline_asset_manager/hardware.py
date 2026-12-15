"""Host hardware discovery and 4 GB RAM/VRAM edge profile selection."""

from __future__ import annotations

import logging
import os

import psutil

from harness_lm.contracts import HardwareProfile, HardwareProfileName
from harness_lm.offline_asset_manager.config import HardwareSettings

logger = logging.getLogger(__name__)


def _probe_cuda_device() -> tuple[bool, str | None, float, float]:
    """Probe CUDA availability and free/total VRAM without failing if unavailable."""
    try:
        import torch

        if not torch.cuda.is_available():
            return False, None, 0.0, 0.0
        props = torch.cuda.get_device_properties(0)
        free_bytes, total_bytes = torch.cuda.mem_get_info(0)
        return (
            True,
            str(props.name),
            float(total_bytes) / (1024.0 * 1024.0),
            float(free_bytes) / (1024.0 * 1024.0),
        )
    except (ImportError, OSError, RuntimeError, AttributeError) as exc:
        logger.warning("CUDA VRAM probe failed (%s); falling back deterministically to CPU execution.", exc)
        return False, None, 0.0, 0.0


def probe_hardware(settings: HardwareSettings, force_cpu: bool = False) -> HardwareProfile:
    """Inspect CPU, RAM, and GPU VRAM and emit a deterministic edge profile."""
    cpu_count = max(1, int(os.cpu_count() or 1))
    recommended_n_threads = min(cpu_count, settings.cpu_threads_cap)

    vm = psutil.virtual_memory()
    total_ram_mb = float(vm.total) / (1024.0 * 1024.0)
    available_ram_mb = float(vm.available) / (1024.0 * 1024.0)

    if force_cpu or settings.profile == "cpu_only" or settings.max_vram_mb <= 0.0:
        cuda_available = False
        gpu_name = None
        total_vram_mb = 0.0
        free_vram_mb = 0.0
    else:
        cuda_available, gpu_name, total_vram_mb, free_vram_mb = _probe_cuda_device()

    recommended_n_gpu_layers = 0
    if cuda_available:
        usable_vram_mb = free_vram_mb - settings.vram_reserve_mb
        if usable_vram_mb >= 1024.0 and total_vram_mb <= settings.max_vram_mb + 256.0:
            recommended_n_gpu_layers = min(32, max(0, int(usable_vram_mb // 64.0)))
        elif usable_vram_mb >= 1024.0:
            recommended_n_gpu_layers = min(32, max(0, int((settings.max_vram_mb - settings.vram_reserve_mb) // 64.0)))
        else:
            logger.warning(
                "Free GPU VRAM (%.1f MB) leaves insufficient headroom beyond reserve (%.1f MB); "
                "staying deterministically on CPU threads.",
                free_vram_mb,
                settings.vram_reserve_mb,
            )

    profile_name: HardwareProfileName
    if settings.profile != "auto":
        profile_name = settings.profile
    elif available_ram_mb < settings.max_ram_mb:
        logger.warning(
            "Available system RAM (%.1f MB) is below standard edge threshold (%.1f MB); "
            "selecting compact_edge (TinyLlama 1.1B) profile.",
            available_ram_mb,
            settings.max_ram_mb,
        )
        profile_name = "compact_edge"
    elif cuda_available and recommended_n_gpu_layers > 0:
        profile_name = "standard_4gb"
    else:
        profile_name = "cpu_only"

    return HardwareProfile(
        profile_name=profile_name,
        cpu_count=cpu_count,
        total_ram_mb=round(total_ram_mb, 2),
        available_ram_mb=round(available_ram_mb, 2),
        cuda_available=cuda_available,
        gpu_name=gpu_name,
        total_vram_mb=round(total_vram_mb, 2),
        free_vram_mb=round(free_vram_mb, 2),
        recommended_n_threads=recommended_n_threads,
        recommended_n_gpu_layers=recommended_n_gpu_layers,
    )
