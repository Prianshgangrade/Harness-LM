"""Convert merged Hugging Face Qwen checkpoint into Q4_K_M GGUF via llama.cpp toolchain."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert HF model directory to Q4_K_M GGUF.")
    parser.add_argument("--hf-dir", default="outputs/qwen15b_med_merged")
    parser.add_argument("--fp16-gguf", default="outputs/qwen2.5-1.5b-med-qlora.f16.gguf")
    parser.add_argument("--quant-gguf", default="models/llms/qwen2.5-1.5b-med-qlora.Q4_K_M.gguf")
    parser.add_argument("--quant-type", default="Q4_K_M")
    parser.add_argument("--convert-script", default="tools/llama_cpp/convert_hf_to_gguf.py")
    parser.add_argument("--quantize-bin", default="tools/llama_cpp/bin/llama-quantize.exe")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    hf_dir = Path(args.hf_dir).resolve()
    fp16_gguf = Path(args.fp16_gguf).resolve()
    quant_gguf = Path(args.quant_gguf).resolve()
    convert_script = Path(args.convert_script).resolve()
    quantize_bin = Path(args.quantize_bin).resolve()

    if not hf_dir.exists():
        raise FileNotFoundError(f"Merged HF model directory not found: {hf_dir}")
    if not convert_script.exists():
        raise FileNotFoundError(f"Missing convert script: {convert_script}")
    if not quantize_bin.exists():
        raise FileNotFoundError(f"Missing llama-quantize binary: {quantize_bin}")

    fp16_gguf.parent.mkdir(parents=True, exist_ok=True)
    quant_gguf.parent.mkdir(parents=True, exist_ok=True)

    print(f"[1/2] Converting {hf_dir} -> FP16 GGUF ({fp16_gguf})...")
    subprocess.run(
        [
            sys.executable,
            str(convert_script),
            str(hf_dir),
            "--outfile",
            str(fp16_gguf),
            "--outtype",
            "f16",
        ],
        check=True,
    )

    print(f"[2/2] Quantizing {fp16_gguf} -> {args.quant_type} ({quant_gguf})...")
    subprocess.run(
        [
            str(quantize_bin),
            str(fp16_gguf),
            str(quant_gguf),
            args.quant_type,
        ],
        check=True,
    )

    size_mb = quant_gguf.stat().st_size / (1024.0 * 1024.0)
    print(f"GGUF export complete: {quant_gguf} ({size_mb:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
