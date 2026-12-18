"""Quantize an FP32 ONNX student encoder to dynamic INT8 (QInt8, per-channel) and record the sizes.

Defaults come from `harness_lm.config.Paths` (distilled student; `--variant medqa` for the MedQA student,
`--variant rationale` for the optional MedMCQA rationale student). Size keys follow context/03 section 6.
The sizes (MB = 1e6 bytes) are merged into `Paths().artifact_sizes` under the variant name, keeping other keys,
only when the output is the variant's shipped INT8 path; any other `--output-model` gets an `artifact_sizes.json`
next to it instead, so smoke runs never overwrite the shipped record.

    python scripts/quantize_onnx.py [--variant distilled|medqa|rationale] [--input-model FP32.onnx] [--output-model INT8.onnx]
"""

from __future__ import annotations

import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

import argparse  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402

QUANTIZATION_LABEL = "dynamic QInt8 per-channel"
VARIANTS = ("distilled", "medqa", "rationale")


def _default_paths(variant: str) -> tuple[Path, Path]:
    from harness_lm.config import Paths

    p = Paths()
    if variant == "medqa":
        return p.medqa_onnx_fp32, p.medqa_onnx_int8
    if variant == "rationale":
        return p.rationale_onnx_fp32, p.rationale_onnx_int8
    return p.distilled_onnx_fp32, p.distilled_onnx_int8


def _merge_sizes(sizes_path: Path, variant: str, record: dict) -> None:
    """Merge `{variant: record}` into the sizes JSON atomically, keeping every other key."""
    data: dict = {}
    if sizes_path.is_file():
        data = json.loads(sizes_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"{sizes_path} does not hold a JSON object.")
    data[variant] = record
    sizes_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = sizes_path.with_name(sizes_path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, sizes_path)


def main(argv: list[str] | None = None) -> int:
    """Quantize the FP32 model, print sizes, and record them; returns the process exit code."""
    parser = argparse.ArgumentParser(description="Quantize an FP32 ONNX text encoder to dynamic INT8 (QInt8).")
    parser.add_argument("--variant", choices=VARIANTS, default="distilled", help="Which student's default paths.")
    parser.add_argument("--input-model", type=Path, default=None, help="FP32 ONNX model (default: by variant).")
    parser.add_argument("--output-model", type=Path, default=None, help="INT8 ONNX output (default: by variant).")
    args = parser.parse_args(argv)

    from harness_lm.config import Paths
    from harness_lm.onnx_utils import quantize_onnx_int8

    default_in, default_out = _default_paths(args.variant)
    input_path: Path = args.input_model or default_in
    output_path: Path = args.output_model or default_out

    if not input_path.is_file():
        print(
            f"Error: input model {input_path} does not exist. Export it first (scripts/distill.py or "
            f"scripts/finetune_medqa.py).",
            file=sys.stderr,
        )
        return 1
    if input_path.resolve() == output_path.resolve():
        print("Error: --output-model must differ from --input-model.", file=sys.stderr)
        return 1

    print(f"Quantizing {input_path} -> {output_path} ({QUANTIZATION_LABEL}) ...")
    try:
        quantize_onnx_int8(input_path, output_path, per_channel=True)
    except Exception as exc:  # report and fail loudly
        print(f"Error: quantization failed: {exc}", file=sys.stderr)
        return 1

    fp32_mb = input_path.stat().st_size / 1e6
    int8_mb = output_path.stat().st_size / 1e6
    reduction = (1.0 - int8_mb / fp32_mb) * 100.0 if fp32_mb > 0 else 0.0
    print(f"FP32 size: {fp32_mb:.2f} MB")
    print(f"INT8 size: {int8_mb:.2f} MB")
    print(f"Size reduction: {reduction:.1f}%")

    record = {
        "fp32_mb": round(fp32_mb, 3),
        "int8_mb": round(int8_mb, 3),
        "reduction_pct": round(reduction, 2),
        "quantization": QUANTIZATION_LABEL,
    }
    # Only the shipped output (the variant's default INT8 path) updates the shipped size record; quantizing any
    # other model (smoke / synthetic) records its sizes next to that output instead.
    shipped = output_path.resolve() == default_out.resolve()
    sizes_path = Paths().artifact_sizes if shipped else output_path.parent / Paths().artifact_sizes.name
    try:
        _merge_sizes(sizes_path, args.variant, record)
    except (OSError, ValueError) as exc:
        print(f"Error: could not update {sizes_path}: {exc}", file=sys.stderr)
        return 1
    print(f"Recorded sizes for {args.variant!r} in {sizes_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
