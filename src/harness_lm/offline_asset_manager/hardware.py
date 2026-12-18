"""Torch-free hardware probe and llama.cpp GPU-layer budget (context/02 section 8, context/04 section 9).

RAM comes from psutil; VRAM from pynvml when importable, else `nvidia-smi`, and only when some configured model may
use the GPU. Nothing here imports torch: probing must stay cheap and must not pull a 2 GB framework into the runtime.
"""

from __future__ import annotations

import contextlib
import logging
import math
import os
import shutil
import subprocess
import time
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict

from harness_lm.config import resolve_n_gpu_layers

if TYPE_CHECKING:
    from harness_lm.offline_asset_manager.edge_config import LLMEntry

__all__ = ["GpuInfo", "HardwareReport", "gpu_layers_for", "parse_nvidia_smi", "probe_gpu", "probe_hardware"]

logger = logging.getLogger(__name__)

_NVIDIA_SMI_ARGS = ("--query-gpu=memory.free,memory.total,name", "--format=csv,noheader,nounits")


class GpuInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    available: bool
    name: str | None = None
    total_vram_mb: float = 0.0
    free_vram_mb: float = 0.0
    source: Literal["nvidia-smi", "pynvml", "none"] = "none"


class HardwareReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cpu_count: int
    total_ram_mb: float
    available_ram_mb: float
    gpu: GpuInfo | None = None
    llama_gpu_offload: bool | None = None
    probe_ms: float = 0.0


_NO_GPU = GpuInfo(available=False)


def parse_nvidia_smi(output: str) -> GpuInfo:
    """Parse `nvidia-smi --query-gpu=memory.free,memory.total,name --format=csv,noheader,nounits` (first GPU)."""
    for line in (output or "").splitlines():
        if not line.strip():
            continue
        parts = [p.strip() for p in line.split(",", 2)]
        if len(parts) < 3:
            break
        try:
            free, total = float(parts[0]), float(parts[1])
        except ValueError:
            break
        return GpuInfo(
            available=True, name=parts[2] or None, total_vram_mb=total, free_vram_mb=free, source="nvidia-smi"
        )
    return _NO_GPU.model_copy()


def _probe_pynvml() -> GpuInfo:
    import pynvml  # optional; ImportError handled by the caller

    pynvml.nvmlInit()
    try:
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
        name = pynvml.nvmlDeviceGetName(handle)
        if isinstance(name, bytes):
            name = name.decode("utf-8", errors="replace")
        mib = 1024.0 * 1024.0
        return GpuInfo(
            available=True,
            name=str(name),
            total_vram_mb=float(mem.total) / mib,
            free_vram_mb=float(mem.free) / mib,
            source="pynvml",
        )
    finally:
        with contextlib.suppress(Exception):  # best effort
            pynvml.nvmlShutdown()


def _probe_nvidia_smi(timeout_s: float) -> GpuInfo:
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return _NO_GPU.model_copy()
    proc = subprocess.run(
        [exe, *_NVIDIA_SMI_ARGS], capture_output=True, text=True, timeout=timeout_s, check=False, encoding="utf-8"
    )
    if proc.returncode != 0:
        return _NO_GPU.model_copy()
    return parse_nvidia_smi(proc.stdout)


def probe_gpu(timeout_s: float = 2.0) -> GpuInfo:
    """First GPU's VRAM via pynvml (if importable) else nvidia-smi; any failure -> available False. Never raises."""
    try:
        return _probe_pynvml()
    except ImportError:
        pass
    except Exception as exc:  # NVML present but failing (no driver, no device)
        logger.info("pynvml GPU probe failed (%s); trying nvidia-smi.", exc)
    try:
        return _probe_nvidia_smi(timeout_s)
    except Exception as exc:  # missing binary, timeout, decode error
        logger.info("nvidia-smi GPU probe failed (%s); assuming no GPU.", exc)
        return _NO_GPU.model_copy()


def _llama_gpu_offload() -> bool | None:
    """Whether the installed llama-cpp-python build can offload to a GPU; None when llama_cpp is unavailable."""
    from harness_lm.edge_llm_engine import supports_gpu_offload

    return supports_gpu_offload()


def probe_hardware(*, want_gpu: bool) -> HardwareReport:
    """CPU/RAM always; GPU + llama.cpp offload support only when `want_gpu`."""
    t0 = time.perf_counter()
    import psutil

    vm = psutil.virtual_memory()
    mib = 1024.0 * 1024.0
    gpu: GpuInfo | None = None
    offload: bool | None = None
    if want_gpu:
        gpu = probe_gpu()
        offload = _llama_gpu_offload()
    return HardwareReport(
        cpu_count=max(1, os.cpu_count() or 1),
        total_ram_mb=float(vm.total) / mib,
        available_ram_mb=float(vm.available) / mib,
        gpu=gpu,
        llama_gpu_offload=offload,
        probe_ms=(time.perf_counter() - t0) * 1000.0,
    )


def gpu_layers_for(
    entry: LLMEntry,
    gguf_size_mb: float,
    gpu: GpuInfo | None,
    llama_gpu_offload: bool | None,
    vram_reserve_mb: int,
) -> int:
    """llama.cpp `n_gpu_layers` (context/04 section 9).

    HARNESS_LM_N_GPU_LAYERS wins; else 0 when the model allows no GPU layers, there is no GPU (pass `gpu=None` for the
    `cpu_only` profile) or llama.cpp cannot offload; else min(max_gpu_layers, n_layers,
    floor((free_vram_mb - vram_reserve_mb) / (gguf_size_mb / n_layers))), floored at 0.
    """
    env = resolve_n_gpu_layers()
    if env is not None:
        return env
    if entry.max_gpu_layers == 0 or gpu is None or not gpu.available or llama_gpu_offload is not True:
        return 0
    cap = min(entry.max_gpu_layers, entry.n_layers)
    if gguf_size_mb <= 0:
        return cap
    per_layer_mb = gguf_size_mb / entry.n_layers
    fit = math.floor((gpu.free_vram_mb - vram_reserve_mb) / per_layer_mb)
    return max(0, min(cap, fit))
