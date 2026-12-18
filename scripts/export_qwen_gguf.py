"""Convert the merged QLoRA Qwen-med checkpoint to a quantized GGUF with a llama.cpp checkout (context/02 section 22).

Steps: ``<python> DIR/convert_hf_to_gguf.py HF_DIR --outfile <out>.f16.gguf --outtype f16`` then
``<llama-quantize> <out>.f16.gguf OUT QUANT``; on success the GGUF's ``llm:qwen_med`` entry is upserted into
``models/manifest.json`` (unless ``--no-manifest``) and the post-export evaluation command is printed.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

from harness_lm.config import LLAMA_CPP_REPO_URL, LLAMA_CPP_TAG, Paths
from harness_lm.offline_asset_manager import entry_for, load_manifest, write_manifest

ASSET_ID = "llm:qwen_med"
CONVERT_SCRIPT = "convert_hf_to_gguf.py"
QUANTIZE_NAMES = ("llama-quantize", "llama-quantize.exe")
# Documented locations of the quantize binary relative to the llama.cpp dir, in search order.
QUANTIZE_DIRS = ("build/bin/Release", "build/bin", "bin", ".")
EVAL_COMMAND = "python scripts/eval_clinical_rag.py --configs qwen_med_closed,qwen_med_med_knowledge"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    paths = Paths()
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--llama-cpp-dir", required=True, help="llama.cpp source checkout with a built llama-quantize")
    p.add_argument("--hf-dir", default=str(paths.qlora_merged_dir))
    p.add_argument("--out", default=str(paths.qwen_med_gguf))
    p.add_argument("--quant-type", default="Q4_K_M")
    p.add_argument("--keep-f16", action="store_true", help="keep the intermediate f16 GGUF")
    p.add_argument("--no-manifest", action="store_true", help="do not upsert the models/manifest.json entry")
    p.add_argument("--python", default=sys.executable, help="interpreter for convert_hf_to_gguf.py")
    return p.parse_args(argv)


def find_convert_script(llama_cpp_dir: Path) -> Path | None:
    script = Path(llama_cpp_dir) / CONVERT_SCRIPT
    return script if script.is_file() else None


def find_quantize_binary(llama_cpp_dir: Path) -> Path | None:
    """First existing ``llama-quantize[.exe]`` among the documented locations (Windows and Linux naming)."""
    root = Path(llama_cpp_dir)
    for sub in QUANTIZE_DIRS:
        for name in QUANTIZE_NAMES:
            candidate = root / sub / name
            if candidate.is_file():
                return candidate
    return None


def build_instructions() -> str:
    """How to obtain and build the pinned llama.cpp release."""
    return "\n".join(
        [
            f"llama.cpp is required: {LLAMA_CPP_REPO_URL} (tag {LLAMA_CPP_TAG}). Build it with:",
            f"  git clone --branch {LLAMA_CPP_TAG} --depth 1 {LLAMA_CPP_REPO_URL} llama.cpp",
            "  cmake -S llama.cpp -B llama.cpp/build",
            "  cmake --build llama.cpp/build --config Release --target llama-quantize",
            "  pip install -r llama.cpp/requirements/requirements-convert_hf_to_gguf.txt",
            "then pass --llama-cpp-dir llama.cpp",
        ]
    )


def f16_path_for(out: Path) -> Path:
    """``<dir>/<name without .gguf>.f16.gguf`` next to the final GGUF."""
    stem = out.name[: -len(".gguf")] if out.name.lower().endswith(".gguf") else out.name
    return out.with_name(f"{stem}.f16.gguf")


def upsert_manifest(gguf: Path, paths: Paths) -> Path:
    """Replace any entry with the same asset id or path by a fresh entry for ``gguf``; returns the manifest path."""
    entry = entry_for(gguf, asset_id=ASSET_ID, kind="gguf", paths=paths)
    manifest = load_manifest(paths.manifest)
    entries = [] if manifest is None else list(manifest.entries)
    entries = [e for e in entries if e.asset_id != ASSET_ID and e.path != entry.path]
    entries.append(entry)
    return write_manifest(entries, paths.manifest)


def _run(cmd: list[str]) -> int:
    print("$ " + " ".join(cmd), flush=True)
    return subprocess.run(cmd, check=False).returncode


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    paths = Paths()
    llama_dir = Path(args.llama_cpp_dir)
    convert = find_convert_script(llama_dir) if llama_dir.is_dir() else None
    quantize = find_quantize_binary(llama_dir) if llama_dir.is_dir() else None
    if convert is None or quantize is None:
        missing = [] if llama_dir.is_dir() else [f"directory {llama_dir}"]
        if llama_dir.is_dir() and convert is None:
            missing.append(f"{llama_dir / CONVERT_SCRIPT}")
        if llama_dir.is_dir() and quantize is None:
            where = ", ".join(f"{sub}/{QUANTIZE_NAMES[0]}[.exe]" for sub in QUANTIZE_DIRS)
            missing.append(f"the quantize binary (looked in {where})")
        print(f"Missing: {'; '.join(missing)}.\n{build_instructions()}", file=sys.stderr)
        return 1
    hf_dir = Path(args.hf_dir)
    if not (hf_dir / "config.json").is_file():
        print(f"Merged HF model not found in {hf_dir}: run scripts/finetune_qwen_qlora.py first.", file=sys.stderr)
        return 1

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    f16 = f16_path_for(out)
    rc = _run([args.python, str(convert), str(hf_dir), "--outfile", str(f16), "--outtype", "f16"])
    if rc != 0 or not f16.is_file():
        print(f"convert_hf_to_gguf.py failed (exit {rc}).", file=sys.stderr)
        return 1
    try:
        rc = _run([str(quantize), str(f16), str(out), args.quant_type])
        if rc != 0 or not out.is_file():
            print(f"llama-quantize failed (exit {rc}).", file=sys.stderr)
            return 1
    finally:
        if not args.keep_f16:
            f16.unlink(missing_ok=True)

    print(f"GGUF written: {out} ({out.stat().st_size / 2**20:.2f} MB)")
    if not args.no_manifest:
        try:
            manifest = upsert_manifest(out, paths)
            print(f"Manifest entry {ASSET_ID} upserted in {manifest}")
        except ValueError as exc:  # --out outside the repository root
            print(f"Manifest not updated: {exc}", file=sys.stderr)
    print(f"Next: evaluate it with\n  {EVAL_COMMAND}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
