"""One-time offline bundle preparer and cryptographic manifest generator for HARNESS-LM.

Consolidates existing local models, INT8 ONNX encoders, tokenizers, FAISS
indexes, and optional cached cross-encoder weights into the canonical portable
layout (`models/`, `indexes/`, `data/`) without bloating dev-only FP32 `.onnx`
or `.safetensors` checkpoints, and writes `models/manifest.json`.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

from harness_lm.contracts import AssetEntry, AssetKind, EdgeRuntimeError
from harness_lm.offline_asset_manager.config import (
    enforce_offline_env,
    load_edge_config,
)
from harness_lm.offline_asset_manager.hardware import probe_hardware
from harness_lm.offline_asset_manager.manifest import (
    compute_sha256,
    verify_manifest,
    write_manifest,
)

# Dev-only retriever checkpoints intentionally excluded from minimal runtime bundles.
EXCLUDED_FILENAMES = frozenset(
    {
        "model.safetensors",
        "student_encoder.onnx",
        "medqa_student.onnx",
    }
)


def _link_or_copy(src: Path, dst: Path, force_copy: bool = False) -> str:
    """Hardlink when possible inside workspace (0 extra disk space), or copy cleanly."""
    if not src.exists():
        raise FileNotFoundError(f"Source asset not found: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        if src.stat().st_size == dst.stat().st_size and (
            os.path.samefile(src, dst) or compute_sha256(src) == compute_sha256(dst)
        ):
            return "unchanged"
        dst.unlink()

    if not force_copy:
        try:
            os.link(src, dst)
            return "hardlinked"
        except OSError:
            pass
    shutil.copy2(src, dst)
    return "copied"


def _find_cached_cross_encoder_snapshot() -> Path | None:
    """Locate pre-cached local cross-encoder snapshot in HuggingFace Hub cache without network calls."""
    hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    snapshots_root = hf_home / "hub" / "models--cross-encoder--ms-marco-MiniLM-L-6-v2" / "snapshots"
    if not snapshots_root.exists():
        return None
    candidates = sorted(d for d in snapshots_root.iterdir() if d.is_dir() and (d / "config.json").exists())
    return candidates[-1] if candidates else None


def prepare_bundle(project_root: Path, force_copy: bool = False) -> tuple[list[AssetEntry], dict[str, str]]:
    """Populate canonical `models/` & `indexes/` layout and emit verified AssetEntry list."""
    actions: dict[str, str] = {}

    file_mappings: list[tuple[str, AssetKind, Path, Path, bool]] = [
        (
            "medqa_ft_int8_onnx",
            "onnx_int8",
            project_root / "outputs" / "medqa_student_quantized.onnx",
            project_root / "models" / "retrievers" / "medqa_minilm_int8" / "model_quantized.onnx",
            True,
        ),
        (
            "medqa_ft_tokenizer",
            "tokenizer",
            project_root / "outputs" / "medqa_student_hf" / "tokenizer.json",
            project_root / "models" / "retrievers" / "medqa_minilm_int8" / "tokenizer.json",
            True,
        ),
        (
            "distilled_int8_onnx",
            "onnx_int8",
            project_root / "outputs" / "harness_lm" / "student_onnx" / "student_encoder_quantized.onnx",
            project_root / "models" / "retrievers" / "distilled_minilm_int8" / "model_quantized.onnx",
            False,
        ),
        (
            "distilled_tokenizer",
            "tokenizer",
            project_root / "outputs" / "harness_lm" / "student_hf" / "tokenizer.json",
            project_root / "models" / "retrievers" / "distilled_minilm_int8" / "tokenizer.json",
            False,
        ),
        (
            "med_rationale_int8_onnx",
            "onnx_int8",
            project_root / "outputs" / "medqa_rationale_student_quantized.onnx",
            project_root / "models" / "retrievers" / "med_rationale_int8" / "model_quantized.onnx",
            False,
        ),
        (
            "med_rationale_tokenizer",
            "tokenizer",
            project_root / "outputs" / "medqa_rationale_student_hf" / "tokenizer.json",
            project_root / "models" / "retrievers" / "med_rationale_int8" / "tokenizer.json",
            False,
        ),
        (
            "phi2_q4_gguf",
            "gguf_llm",
            project_root / "models" / "phi-2.Q4_K_M.gguf",
            project_root / "models" / "llms" / "phi-2.Q4_K_M.gguf",
            True,
        ),
        (
            "tinyllama_q4_gguf",
            "gguf_llm",
            project_root / "models" / "tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf",
            project_root / "models" / "llms" / "tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf",
            False,
        ),
        (
            "qwen25_15b_med_q4_gguf",
            "gguf_llm",
            project_root / "models" / "llms" / "qwen2.5-1.5b-med-qlora.Q4_K_M.gguf",
            project_root / "models" / "llms" / "qwen2.5-1.5b-med-qlora.Q4_K_M.gguf",
            False,
        ),
        (
            "medqa_val_corpus",
            "corpus",
            project_root / "data" / "medqa_raw" / "val.jsonl",
            project_root / "data" / "medqa_raw" / "val.jsonl",
            True,
        ),
        (
            "med_knowledge_corpus",
            "corpus",
            project_root / "data" / "med_knowledge_corpus.jsonl",
            project_root / "data" / "med_knowledge_corpus.jsonl",
            False,
        ),
    ]

    entries: list[AssetEntry] = []
    for asset_id, kind, src, dst, required in file_mappings:
        if not src.exists():
            if required:
                raise FileNotFoundError(f"Required local source asset '{asset_id}' missing at '{src}'.")
            continue
        if src.resolve() != dst.resolve():
            actions[asset_id] = _link_or_copy(src, dst, force_copy=force_copy)
        else:
            actions[asset_id] = "in_place"

        entries.append(
            AssetEntry(
                asset_id=asset_id,
                kind=kind,
                relative_path=dst.relative_to(project_root).as_posix(),
                sha256=compute_sha256(dst),
                size_bytes=int(dst.stat().st_size),
                required=required,
            )
        )

    # Copy tokenizer metadata sidecars (excluding dev-only safetensors/FP32 ONNX)
    for src_dir, dst_dir in (
        (project_root / "outputs" / "medqa_student_hf", project_root / "models" / "retrievers" / "medqa_minilm_int8"),
        (
            project_root / "outputs" / "harness_lm" / "student_hf",
            project_root / "models" / "retrievers" / "distilled_minilm_int8",
        ),
    ):
        if src_dir.exists():
            for name in ("config.json", "tokenizer_config.json"):
                cand = src_dir / name
                if cand.exists() and cand.name not in EXCLUDED_FILENAMES:
                    _link_or_copy(cand, dst_dir / name, force_copy=force_copy)

    # Mirror locally cached cross-encoder if available on disk (zero network access)
    ce_snapshot = _find_cached_cross_encoder_snapshot()
    ce_target_dir = project_root / "models" / "cross_encoder" / "ms-marco-MiniLM-L-6-v2"
    if ce_snapshot is not None:
        for file_item in sorted(ce_snapshot.iterdir()):
            if file_item.is_file() and file_item.name not in ("medqa_student.onnx", "student_encoder.onnx"):
                _link_or_copy(file_item, ce_target_dir / file_item.name, force_copy=force_copy)
        cfg_file = ce_target_dir / "config.json"
        if cfg_file.exists():
            entries.append(
                AssetEntry(
                    asset_id="cross_encoder_config",
                    kind="reranker",
                    relative_path=cfg_file.relative_to(project_root).as_posix(),
                    sha256=compute_sha256(cfg_file),
                    size_bytes=int(cfg_file.stat().st_size),
                    required=False,
                )
            )
        weights_file = ce_target_dir / "model.safetensors"
        if weights_file.exists():
            entries.append(
                AssetEntry(
                    asset_id="cross_encoder_weights",
                    kind="reranker",
                    relative_path=weights_file.relative_to(project_root).as_posix(),
                    sha256=compute_sha256(weights_file),
                    size_bytes=int(weights_file.stat().st_size),
                    required=False,
                )
            )
            actions["cross_encoder"] = "mirrored_from_local_cache"

    return entries, actions


def main() -> int:
    enforce_offline_env()
    parser = argparse.ArgumentParser(description="Prepare and verify HARNESS-LM offline runtime bundle.")
    parser.add_argument("--config", default="config/edge_config.yaml", help="Path to edge_config.yaml")
    parser.add_argument("--check-only", action="store_true", help="Verify manifest strictly offline without writes")
    parser.add_argument("--copy", action="store_true", help="Copy files instead of hardlinking when bundling")
    args = parser.parse_args()

    try:
        cfg, root = load_edge_config(args.config)
    except EdgeRuntimeError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 1

    manifest_path = cfg.resolve_path(cfg.offline.manifest_path, project_root=root)

    if not args.check_only:
        entries, actions = prepare_bundle(root, force_copy=args.copy)
        write_manifest(entries, manifest_path)

        # Build or verify SHA-256 keyed FAISS + BM25 indexes under indexes/
        from harness_lm.hybrid_retriever.corpus import load_corpus_documents
        from harness_lm.hybrid_retriever.encoder import OnnxTextEncoder
        from harness_lm.vector_store import FaissVectorStore

        for variant_name in ("medqa_ft_int8", "med_rationale_int8"):
            if variant_name not in cfg.retriever.variants:
                continue
            onnx_p = cfg.resolve_path(cfg.retriever.variants[variant_name].onnx_path, root)
            tok_p = cfg.resolve_path(cfg.retriever.variants[variant_name].tokenizer_json, root)
            if not (onnx_p.exists() and tok_p.exists()):
                continue
            onnx_sha = compute_sha256(onnx_p)
            corpora_for_variant = (
                ["demo", "medqa_val", "med_knowledge"]
                if variant_name == "medqa_ft_int8" and (root / "data" / "med_knowledge_corpus.jsonl").exists()
                else (["demo", "medqa_val"] if variant_name == "medqa_ft_int8" else (["med_knowledge"] if (root / "data" / "med_knowledge_corpus.jsonl").exists() else []))
            )
            with OnnxTextEncoder(onnx_p, tok_p, max_length=cfg.retriever.max_length, batch_size=cfg.retriever.batch_size) as enc:
                for corpus_id in corpora_for_variant:
                    idx_dir = cfg.resolve_path(cfg.retriever.index_root, root) / f"{corpus_id}_{variant_name}_hnsw"
                    docs = load_corpus_documents(corpus_id, root, compact_medqa=True)
                    loaded_ok = False
                    if (idx_dir / FaissVectorStore.INDEX_FILENAME).exists() and (
                        idx_dir / FaissVectorStore.METADATA_FILENAME
                    ).exists():
                        try:
                            existing = FaissVectorStore.load(idx_dir)
                            loaded_ok = existing.matches(docs, model_signature=onnx_sha, index_type="hnsw")
                        except (OSError, KeyError, ValueError, RuntimeError):
                            loaded_ok = False
                    if not loaded_ok:
                        emb = enc.encode(docs)
                        FaissVectorStore(index_type="hnsw").build(docs, emb, model_signature=onnx_sha).save(idx_dir)
                        actions[f"{corpus_id}_{variant_name}_hnsw"] = "built_compact_sha256_index"
                    else:
                        actions[f"{corpus_id}_{variant_name}_hnsw"] = "verified_cache"

                    for fname, asset_key in (
                        ("index.faiss", f"{corpus_id}_{variant_name}_hnsw_index"),
                        ("metadata.json", f"{corpus_id}_{variant_name}_hnsw_meta"),
                    ):
                        fpath = idx_dir / fname
                        entries.append(
                            AssetEntry(
                                asset_id=asset_key,
                                kind="faiss_index",
                                relative_path=fpath.relative_to(root).as_posix(),
                                sha256=compute_sha256(fpath),
                                size_bytes=int(fpath.stat().st_size),
                                required=False,
                            )
                        )
        write_manifest(entries, manifest_path)
        print(f"Prepared offline bundle ({len(entries)} manifest entries) -> {manifest_path}")
        for key, status in sorted(actions.items()):
            print(f"  - {key}: {status}")

    hw = probe_hardware(cfg.hardware)
    try:
        report = verify_manifest(manifest_path=manifest_path, project_root=root, hardware=hw, verify_hashes=True)
    except EdgeRuntimeError as exc:
        print(f"Manifest verification error: {exc}", file=sys.stderr)
        return 1

    print(
        f"Manifest check: all_required_valid={report.all_required_valid}, "
        f"verified={sum(1 for a in report.assets if a.verified_sha256)}/{len(report.assets)}, "
        f"elapsed={report.cold_start_verify_ms:.2f} ms, profile={hw.profile_name}"
    )
    if not report.all_required_valid:
        for item in report.assets:
            if item.error is not None:
                print(f"  FAILED: {item.error.code.value} -> {item.error.message}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
