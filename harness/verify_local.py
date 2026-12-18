#!/usr/bin/env python3
"""Local environment verifier for HARNESS-LM (the analogue of a cloud `verify_*` script).

    python harness/verify_local.py <check> [<check> ...]
    python harness/verify_local.py all          # every check that does not need a GPU or Phi-2
    python harness/verify_local.py hardware     # gpu + phi2 + llama + medqa-splits
    python harness/verify_local.py offline-smoke     # TOL-008 (subprocess, socket guard on)
    python harness/verify_local.py offline-generate  # LLM-010 (needs Phi-2; subprocess, socket guard on)

Checks
  python        interpreter is 3.10-3.12 (3.13+/3.14 lack wheels for parts of the stack)
  deps          core runtime deps import: numpy, faiss, onnxruntime, tokenizers, pydantic, yaml, psutil
  ml-deps       optional ML deps import: torch, transformers, sentence_transformers
  artifacts     committed INT8 student encoders + tokenizers + MedQA val split exist and look sane
  onnx          each committed student encodes text to unit-norm 384-d vectors on CPU
  phi2          models/phi-2.Q4_K_M.gguf exists, is > 1 GB and starts with the GGUF magic bytes
  llama         llama_cpp imports (llama-cpp-python installed)
  gpu           torch sees a CUDA device (prints name and VRAM)
  medqa-splits  data/medqa_raw/{train,val,test}.jsonl exist (needed for training + leakage-free evaluation)
  edge-config   config/edge_config.yaml validates, default corpus is medqa-memory, required encoder files exist
  manifest      models/manifest.json absent (PASS, unverified mode) or every entry matches its file and every
                pinned asset equals config.PINNED_SHA256
  offline-smoke in a subprocess with HARNESS_LM_SOCKET_GUARD=1 + HF offline env: RagOrchestrator retrieval-only on
                the default corpus (fallback printed), IN_DOMAIN_PROBES confident, OFF_DOMAIN_PROBE not confident
                under calibrated thresholds, no OfflineViolationError, current + peak RSS of that process
  offline-generate  same, plus one Phi-2 answer with telemetry (needs the GGUF + llama-cpp-python)

Exit 0 when every requested check passes, 1 otherwise. Never downloads anything; offline-smoke may write the
FAISS index cache under outputs/ (the same cache every surface uses).
"""

from __future__ import annotations

import importlib
import json
import os
import subprocess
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
    return _imports(["numpy", "faiss", "onnxruntime", "tokenizers", "pydantic", "yaml", "psutil"])


def check_ml_deps() -> Result:
    return _imports(["torch", "transformers", "sentence_transformers"])


def _optional_encoders() -> set[str]:
    from harness_lm.offline_asset_manager import load_edge_config

    cfg = load_edge_config(paths=PATHS)
    return {k for k, entry in cfg.retriever.encoders.items() if entry.optional}


def check_artifacts() -> Result:
    problems: List[str] = []
    optional = _optional_encoders()
    for v in student_variants(PATHS):
        if v.key in optional and not v.onnx_path.is_file():
            continue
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
    optional = _optional_encoders()
    for v in student_variants(PATHS):
        if v.key in optional and not v.exists():
            notes.append(f"{v.key} optional (absent)")
            continue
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


def check_edge_config() -> Result:
    from harness_lm.config import DEFAULT_CORPUS
    from harness_lm.offline_asset_manager import load_edge_config

    cfg = load_edge_config(paths=PATHS)
    problems: List[str] = []
    if cfg.retriever.default_corpus != DEFAULT_CORPUS:
        problems.append(f"default_corpus is {cfg.retriever.default_corpus!r}, expected {DEFAULT_CORPUS!r}")
    for key, entry in cfg.retriever.encoders.items():
        if entry.optional:
            continue
        for rel in (entry.onnx, entry.tokenizer_dir):
            if not cfg.resolve(rel, PATHS).exists():
                problems.append(f"encoder {key}: missing {rel}")
    calibrated = sorted(cfg.retriever.confidence)
    note = f"default corpus {cfg.retriever.default_corpus}, calibrated pairs {calibrated or 'none (uncalibrated)'}"
    return (not problems), ("; ".join(problems) if problems else note)


def check_manifest() -> Result:
    from harness_lm.config import PINNED_SHA256
    from harness_lm.offline_asset_manager import AssetVerifier, load_manifest

    manifest = load_manifest(PATHS.manifest)
    if manifest is None:
        return True, f"no {PATHS.relative(PATHS.manifest)} (unverified mode; run scripts/prepare_offline_bundle.py)"
    verifier = AssetVerifier(manifest, verify=True, strict=False, paths=PATHS)
    problems: List[str] = []
    for entry in manifest.entries:
        status = verifier.check(PATHS.root / entry.path, asset_id=entry.asset_id)
        if not status.verified:
            problems.append(f"{entry.asset_id}: {status.code} {status.message}")
        pin = PINNED_SHA256.get(entry.path)
        if pin is not None and pin != entry.sha256:
            problems.append(f"{entry.path}: manifest sha256 differs from config.PINNED_SHA256")
    if problems:
        return False, "; ".join(problems)
    return True, f"{len(manifest.entries)} manifest entries verified"


def _offline_child(generate: bool) -> int:
    """Runs inside the guarded subprocess: everything measured here is this process's own work."""
    from harness_lm.config import IN_DOMAIN_PROBES, OFF_DOMAIN_PROBE
    from harness_lm.contracts import RagQueryRequest, RetrieveRequest
    from harness_lm.errors import OfflineViolationError
    from harness_lm.offline import socket_guard_active
    from harness_lm.rag_orchestrator import RagOrchestrator, memory_usage_mb

    def progress(done: int, total: int) -> None:
        print(f"indexing: {done}/{total} ({100 * done // max(total, 1)}%)", file=sys.stderr, flush=True)

    failures: List[str] = []
    try:
        orc = RagOrchestrator.from_config(load_llm=generate)
        if not socket_guard_active():
            failures.append("socket guard not active although HARNESS_LM_SOCKET_GUARD=1")
        report = orc.build_index(progress=progress)
        print(
            f"corpus {report.corpus} ({report.num_documents} docs, fallback={report.fallback}, "
            f"from_cache={report.loaded_from_cache}, {report.seconds:.1f}s)"
        )
        if report.warning:
            print(f"warning: {report.warning}")
        for query, want in [(q, True) for q in IN_DOMAIN_PROBES] + [(OFF_DOMAIN_PROBE, False)]:
            resp = orc.retrieve(RetrieveRequest(query=query))
            pair = f"{resp.encoder}/{resp.corpus}"
            if pair not in orc.assets.config.retriever.confidence:
                failures.append(f"uncalibrated confidence thresholds for {pair} (run scripts/calibrate_confidence.py)")
            c = resp.confidence
            print(
                f"{'in ' if want else 'off'} confident={c.confident} cos={c.max_semantic_score:.3f} "
                f"bm25={c.max_bm25_score:.1f} cov={c.query_term_coverage:.2f} :: {query[:60]}"
            )
            if c.confident != want:
                failures.append(f"probe {'in' if want else 'off'}-domain confident={c.confident}: {query[:50]}")
        if generate:
            if orc.engine is None:
                failures.append(f"no LLM loaded: {orc.llm_reason}")
            else:
                ans = orc.query(RagQueryRequest(query=IN_DOMAIN_PROBES[0]))
                t = ans.telemetry
                print(
                    f"model {ans.model_id}: {len(ans.answer)} chars, cited {ans.cited_indices}, abstained "
                    f"{ans.abstained}, ttft {t.ttft_ms:.0f} ms, {t.tokens_per_s:.1f} tok/s"
                )
                if not ans.abstained and t.tokens_per_s <= 0:
                    failures.append("generation produced no tokens")
        rss, peak = memory_usage_mb()
        print(f"rss {rss:.0f} MB, peak rss {peak:.0f} MB (this process)")
        orc.close()
    except OfflineViolationError as exc:
        failures.append(f"OfflineViolationError: {exc}")
    for f in failures:
        print(f"FAIL: {f}", file=sys.stderr)
    return 1 if failures else 0


def _run_guarded(child: str) -> Result:
    env = dict(os.environ)
    env.update(
        {
            "HARNESS_LM_SOCKET_GUARD": "1",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "HF_DATASETS_OFFLINE": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "PYTHONIOENCODING": "utf-8",
        }
    )
    env.pop("HARNESS_LM_ALLOW_NETWORK", None)
    proc = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), child],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=3600,
    )
    out = (proc.stdout or "").strip()
    err = [ln for ln in (proc.stderr or "").splitlines() if not ln.startswith("indexing:")]
    print(out)
    if proc.returncode != 0:
        return False, "; ".join(err[-5:]) or f"exit {proc.returncode}"
    return True, "offline run OK (see lines above)"


def check_offline_smoke() -> Result:
    return _run_guarded("_offline-smoke-child")


def check_offline_generate() -> Result:
    return _run_guarded("_offline-generate-child")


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
    "edge-config": check_edge_config,
    "manifest": check_manifest,
    "offline-smoke": check_offline_smoke,
    "offline-generate": check_offline_generate,
}
GROUPS = {
    "all": ["python", "deps", "ml-deps", "artifacts", "onnx", "edge-config", "manifest"],
    "hardware": ["gpu", "phi2", "llama", "medqa-splits"],
}


def main(argv: List[str]) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except (AttributeError, OSError):
            pass
    if argv and argv[0] in ("_offline-smoke-child", "_offline-generate-child"):
        return _offline_child(generate=argv[0] == "_offline-generate-child")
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
