"""Quick GPU probe for the HARNESS-LM setup."""

from __future__ import annotations

import sys

import torch


def main() -> int:
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")

    if not torch.cuda.is_available():
        print("No CUDA GPU detected. Training will run on CPU unless you switch to a CUDA-enabled environment.")
        return 0

    device_count = torch.cuda.device_count()
    print(f"GPU count: {device_count}")

    for index in range(device_count):
        properties = torch.cuda.get_device_properties(index)
        vram_gb = properties.total_memory / 1e9
        print(f"GPU {index}: {properties.name}")
        print(f"  Compute capability: {properties.major}.{properties.minor}")
        print(f"  VRAM: {vram_gb:.2f} GB")

    current_index = torch.cuda.current_device()
    print(f"Current CUDA device: {current_index}")
    print(f"GPU Name: {torch.cuda.get_device_name(current_index)}")
    print(f"Current device capability: {torch.cuda.get_device_capability(current_index)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
