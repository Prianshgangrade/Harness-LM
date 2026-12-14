#!/usr/bin/env python3
"""Local environment verifier for HARNESS-LM (the analogue of a cloud `verify_*` script).

    python harness/verify_local.py <check> [<check> ...]
    python harness/verify_local.py all          # every check that does not need a GPU or Phi-2
    python harness/verify_local.py hardware     # gpu + phi2 + llama + medqa-splits

Checks
  python        interpreter is 3.10-3.12 (3.13+/3.14 lack wheels for parts of the stack)
  deps          core runtime deps import: numpy, faiss, onnxruntime, tokenizers
  ml-deps       optional ML deps import: torch, transformers, sentence_transformers
  artifacts     committed INT8 student encoders + tokenizers + MedQA val split exist and look sane
  onnx          each committed student encodes text to unit-norm 384-d vectors on CPU
  phi2          models/phi-2.Q4_K_M.gguf exists, is > 1 GB and starts with the GGUF magic bytes
  llama         llama_cpp imports (llama-cpp-python installed)
  gpu           torch sees a CUDA device (prints name and VRAM)
  medqa-splits  data/medqa_raw/{train,val,test}.jsonl exist (needed for training + leakage-free evaluation)

Exit 0 when every requested check passes, 1 otherwise. Read-only: never downloads or writes anything.
"""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path
from typing import Callable, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from harness_lm.config import EMBEDDING_DIM, Paths, student_variants  # noqa: E402

PATHS = Paths(root=ROOT)
Result = Tuple[bool, str]


def check_python() -> Result:
    v = sys.version_info
    ok = (3, 10) <= (v.major, v.minor) <= (3, 12)
    return ok, f"Python {v.major}.{v.minor}.{v.micro} ({sys.executable})" + ("" if ok else " - use 3.10-3.12")


def _imports(names: List[str]) -> Result:
    missing, found = [], []
    for name in names:
        try:
            mod = importlib.import_module(name)
            found.append(f"{name} {getattr(mod, '__version__', '?')}")
        except Exception as exc:  # noqa: BLE001 - report any import failure
            missing.append(f"{name} ({type(exc).__name__}: {exc})")
    if missing:
        return False, "missing: " + "; ".join(missing)
    return True, ", ".join(found)


def check_deps() -> Result:
    return _imports(["numpy", "faiss", "onnxruntime", "tokenizers"])


def check_ml_deps() -> Result:
    return _imports(["torch", "transformers", "sentence_transformers"])


def check_artifacts() -> Result:
    problems: List[str] = []
    for v in student_variants(PATHS):
        if not v.onnx_path.is_file():
            problems.append(f"missing {v.onnx_path.relative_to(ROOT)}")
            continue
        size_mb = v.onnx_path.stat().st_size / 1e6
        if not 5 < size_mb < 60:
            problems.append(f"{v.onnx_path.name} is {size_mb:.1f} MB (expected ~22 MB INT8)")
        for name in ("tokenizer.json", "tokenizer_config.json", "config.json"):
            if not (v.hf_dir / name).is_file():
                problems.append(f"missing {(v.hf_dir / name).relative_to(ROOT)}")
    val = PATHS.medqa_split("val")
    if not val.is_file():
        problems.append(f"missing {val.relative_to(ROOT)}")
    else:
        with val.open(encoding="utf-8") as fh:
            rows = [json.loads(line) for line in fh if line.strip()]
        keys = {"question", "answer", "answer_idx", "options"}
        if not rows or not keys <= set(rows[0]):
            problems.append(f"{val.name} rows lack keys {sorted(keys)}")
    return (not problems), ("; ".join(problems) if problems else "students, tokenizers and MedQA val present")


def check_onnx() -> Result:
    try:
        import numpy as np
        import onnxruntime as ort
        from tokenizers import Tokenizer

        from harness_lm.onnx_utils import encode_onnx_texts
    except Exception as exc:  # noqa: BLE001
        return False, f"imports failed: {exc}"
    notes: List[str] = []
    for v in student_variants(PATHS):
        if not v.exists():
            return False, f"{v.key}: artifacts missing"
        session = ort.InferenceSession(str(v.onnx_path), providers=["CPUExecutionProvider"])
        tok = Tokenizer.from_file(str(v.tokenizer_json))
        emb = encode_onnx_texts(["mitral stenosis", "INT8 quantization on edge CPUs"], tok, session)
        norms = np.linalg.norm(emb, axis=1)
        if emb.shape != (2, EMBEDDING_DIM) or not np.allclose(norms, 1.0, atol=1e-3):
            return False, f"{v.key}: shape {emb.shape}, norms {norms}"
        notes.append(f"{v.key} ok {emb.shape}")
    return True, ", ".join(notes)


def check_phi2() -> Result:
    p = PATHS.phi2_gguf
    if not p.is_file():
        return False, f"missing {p.relative_to(ROOT)} - run: python scripts/download_model.py"
    size_gb = p.stat().st_size / 1e9
    with p.open("rb") as fh:
        magic = fh.read(4)
    if magic != b"GGUF" or size_gb < 1.0:
        return False, f"{p.name}: magic={magic!r}, size={size_gb:.2f} GB (corrupt or partial download)"
    return True, f"{p.name} {size_gb:.2f} GB"


def check_llama() -> Result:
    return _imports(["llama_cpp"])


def check_gpu() -> Result:
    try:
        import torch
    except Exception as exc:  # noqa: BLE001
        return False, f"torch not importable: {exc}"
    if not torch.cuda.is_available():
        return False, f"torch {torch.__version__}: CUDA not available (CPU-only build or no NVIDIA driver)"
    props = torch.cuda.get_device_properties(0)
    return (
        True,
        f"{props.name}, {props.total_memory / 1e9:.1f} GB VRAM, torch {torch.__version__}, CUDA {torch.version.cuda}",
    )


def check_medqa_splits() -> Result:
    missing = [s for s in ("train", "val", "test") if not PATHS.medqa_split(s).is_file()]
    if missing:
        return False, f"missing splits {missing} - run: python scripts/download_medqa.py"
    return True, "train/val/test present"


CHECKS: Dict[str, Callable[[], Result]] = {
    "python": check_python,
    "deps": check_deps,
    "ml-deps": check_ml_deps,
    "artifacts": check_artifacts,
    "onnx": check_onnx,
    "phi2": check_phi2,
    "llama": check_llama,
    "gpu": check_gpu,
    "medqa-splits": check_medqa_splits,
}
GROUPS = {
    "all": ["python", "deps", "ml-deps", "artifacts", "onnx"],
    "hardware": ["gpu", "phi2", "llama", "medqa-splits"],
}


def main(argv: List[str]) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except (AttributeError, OSError):
            pass
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 2
    names: List[str] = []
    for arg in argv:
        names.extend(GROUPS.get(arg, [arg]))
    unknown = [n for n in names if n not in CHECKS]
    if unknown:
        print(f"unknown check(s): {unknown}; known: {sorted(CHECKS)} + groups {sorted(GROUPS)}")
        return 2
    failed = 0
    for name in names:
        try:
            ok, msg = CHECKS[name]()
        except Exception as exc:  # noqa: BLE001 - a crashing check is a failing check
            ok, msg = False, f"{type(exc).__name__}: {exc}"
        failed += 0 if ok else 1
        print(f"{'PASS' if ok else 'FAIL'}  {name:<13} {msg}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
