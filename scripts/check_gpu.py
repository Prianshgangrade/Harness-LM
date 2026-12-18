"""Probe the GPU setup for HARNESS-LM training and Phi-2 offload.

Prints the torch version, CUDA availability, every CUDA device with its VRAM, and whether the installed
llama-cpp-python build supports GPU offload. It is a probe, not a check: it exits 0 even without CUDA
(training then runs on the CPU) and only exits non-zero when torch itself cannot be imported.

    python scripts/check_gpu.py
"""

from __future__ import annotations

import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

import argparse


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Report torch/CUDA devices and llama.cpp GPU-offload support (exit 0 even without a GPU)."
    )
    return parser


def _report_torch() -> int:
    """Print torch/CUDA details. Returns 1 when torch is missing, else 0."""
    try:
        import torch
    except ImportError as exc:
        print(f"PyTorch: not installed ({exc}). Install the train extra or requirements-gpu.txt.")
        return 1

    print(f"PyTorch version: {torch.__version__}")
    print(f"PyTorch CUDA build: {torch.version.cuda or 'none (CPU build)'}")
    _report_transformers()
    available = torch.cuda.is_available()
    print(f"CUDA available: {available}")
    if not available:
        print("No CUDA GPU detected. Training will run on the CPU unless you install requirements-gpu.txt.")
        return 0

    count = torch.cuda.device_count()
    print(f"GPU count: {count}")
    for index in range(count):
        props = torch.cuda.get_device_properties(index)
        print(f"GPU {index}: {props.name}")
        print(f"  Compute capability: {props.major}.{props.minor}")
        print(f"  VRAM: {props.total_memory / 1e9:.2f} GB")
        arch = f"sm_{props.major}{props.minor}"
        arch_list = list(getattr(torch.cuda, "get_arch_list", lambda: [])())
        if arch_list and arch not in arch_list and not any(a.startswith("compute_") for a in arch_list):
            print(
                f"  WARNING: this torch build has no kernels for {arch} (built for {', '.join(arch_list)}). "
                "Install a newer CUDA build, e.g. cu128 for RTX 50-series (see requirements-gpu.txt)."
            )
    print(f"Current CUDA device: {torch.cuda.current_device()}")
    return 0


def _report_transformers() -> None:
    """transformers 5.x silently disables PyTorch when torch is too old; training would then fail at load."""
    try:
        import transformers
        from transformers.utils import is_torch_available
    except ImportError:
        print("transformers: not installed (needed for training; install requirements-gpu.txt).")
        return
    ok = bool(is_torch_available())
    print(f"transformers {transformers.__version__}: PyTorch support {'enabled' if ok else 'DISABLED'}")
    if not ok:
        print("  WARNING: transformers cannot use this torch build (torch>=2.6 required); training will fail.")


def _report_llama_cpp() -> None:
    """Print whether llama-cpp-python is importable and can offload layers to a GPU."""
    try:
        import llama_cpp
    except ImportError:
        print("llama-cpp-python: not installed (Phi-2 generation unavailable; retrieval still works).")
        return
    version = getattr(llama_cpp, "__version__", "unknown")
    supports = getattr(llama_cpp, "llama_supports_gpu_offload", None)
    if supports is None:
        print(f"llama-cpp-python {version}: GPU offload support unknown (no llama_supports_gpu_offload).")
        return
    try:
        offload = bool(supports())
    except Exception as exc:  # noqa: BLE001 - a probe must not crash on a broken native build
        print(f"llama-cpp-python {version}: GPU offload query failed ({exc}).")
        return
    print(f"llama-cpp-python {version}: GPU offload supported: {offload}")
    if not offload:
        print("  (CPU build; HARNESS_LM_N_GPU_LAYERS has no effect)")


def main(argv: list[str] | None = None) -> int:
    """Run the probe; returns the process exit code."""
    _build_parser().parse_args(argv)
    rc = _report_torch()
    _report_llama_cpp()
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
