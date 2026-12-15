"""End-to-end air-gapped verification suite for HARNESS-LM edge invariants.

Activates `harness.offline_guard` before any ML imports, verifies local asset
manifest & hardware budgets, runs 5 deterministic test queries (4 grounded +
1 unanswerable out-of-domain abstention probe), checks citations and latency,
and exits non-zero with exact failure diffs if any invariant is violated.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from harness.offline_guard import (  # noqa: E402
    OfflineViolationError,
    disable_offline_guard,
    enable_offline_guard,
    is_offline_guard_active,
)

# Activate socket & HF offline guards BEFORE importing transformers / pipeline code.
enable_offline_guard()

import psutil  # noqa: E402


DEFAULT_TEST_CASES: List[Dict[str, Any]] = [
    {
        "id": "Q1_ONNX_EDGE",
        "query": "How do ONNX quantization and edge inference work?",
        "expect_abstain": False,
        "expected_terms": ["onnx", "int8", "edge", "quantization"],
    },
    {
        "id": "Q2_CONTRASTIVE",
        "query": "How does contrastive learning treat positive and negative examples?",
        "expect_abstain": False,
        "expected_terms": ["contrastive", "positive", "negative"],
    },
    {
        "id": "Q3_VECTOR_SEARCH",
        "query": "How do vector search and dense retrieval find relevant passages?",
        "expect_abstain": False,
        "expected_terms": ["vector", "retrieval", "neural"],
    },
    {
        "id": "Q4_ORGANIC_FARMING",
        "query": "How does organic farming grow crops naturally?",
        "expect_abstain": False,
        "expected_terms": ["organic", "fertilizers", "pesticides"],
    },
    {
        "id": "Q5_OOD_ABSTAIN",
        "query": "What is the orbital eccentricity of Neptune's moon Triton in radians?",
        "expect_abstain": True,
        "expected_terms": [],
    },
]

_CITATION_RE = re.compile(r"\[\d+\]")


def _sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def verify_manifest_and_config(
    config_path: Path,
    manifest_path: Path,
) -> Tuple[List[str], Dict[str, Any]]:
    """Verify portable config + cryptographic manifest integrity."""
    failures: List[str] = []
    meta: Dict[str, Any] = {"config_found": config_path.exists(), "manifest_found": manifest_path.exists()}

    if not config_path.exists():
        failures.append(
            f"[ASSET_CONFIG_MISSING] Expected edge config at '{config_path}' (see context/03-module-contracts.md)."
        )

    if not manifest_path.exists():
        failures.append(
            f"[MANIFEST_MISSING] Expected SHA-256 asset manifest at '{manifest_path}' (see context/04-model-manifest.md)."
        )
        return failures, meta

    try:
        manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
        assets = manifest_data.get("assets", [])
    except Exception as exc:
        failures.append(f"[MANIFEST_INVALID] Failed parsing '{manifest_path}': {exc}")
        return failures, meta

    if not assets:
        failures.append(f"[MANIFEST_EMPTY] '{manifest_path}' lists 0 assets.")
        return failures, meta

    verified_count = 0
    for entry in assets:
        asset_id = entry.get("asset_id", "<unknown>")
        rel_path = entry.get("relative_path", "")
        expected_hash = entry.get("sha256", "")
        expected_size = entry.get("size_bytes")
        required = bool(entry.get("required", True))
        target = ROOT_DIR / rel_path

        if not target.exists():
            if required:
                failures.append(f"[ASSET_MISSING] Required asset '{asset_id}' missing at '{target}'.")
            continue

        actual_size = target.stat().st_size
        if expected_size is not None and actual_size != int(expected_size):
            failures.append(
                f"[ASSET_SIZE_MISMATCH] '{asset_id}' expected {expected_size} bytes, got {actual_size} bytes."
            )
            continue

        if expected_hash and expected_hash != "<64-hex-sha256>":
            actual_hash = _sha256_file(target)
            if actual_hash != expected_hash:
                failures.append(
                    f"[ASSET_CHECKSUM_MISMATCH] '{asset_id}' expected sha256={expected_hash[:12]}..., got {actual_hash[:12]}..."
                )
                continue
        verified_count += 1

    meta["verified_assets"] = verified_count
    return failures, meta


def _measure_vram_mb() -> float:
    try:
        import torch

        if torch.cuda.is_available():
            return float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0))
    except Exception:
        pass
    return 0.0


def _run_target_orchestrator_queries(
    max_latency_ms: float,
    max_tokens: int,
) -> Tuple[List[str], List[Dict[str, Any]]]:
    """Run queries through refactored RagOrchestrator if implemented."""
    from harness_lm.orchestrator import RagOrchestrator  # type: ignore[import-not-found]
    from harness_lm.contracts import RagQueryRequest, RetrieveRequest  # type: ignore[import-not-found]

    failures: List[str] = []
    reports: List[Dict[str, Any]] = []
    orchestrator = RagOrchestrator.from_default_config()

    try:
        for case in DEFAULT_TEST_CASES:
            req = RagQueryRequest(
                query=case["query"],
                retrieval=RetrieveRequest(query=case["query"], corpus_id="demo", top_k=5, mode="hybrid"),
                max_output_tokens=max_tokens,
                abstain_on_low_confidence=True,
                stream=False,
            )
            t0 = time.perf_counter()
            resp = orchestrator.query(req)
            wall_ms = (time.perf_counter() - t0) * 1000.0

            citations_count = len(resp.citations)
            has_inline_citation = bool(_CITATION_RE.search(resp.answer)) or citations_count > 0
            reports.append(
                {
                    "id": case["id"],
                    "abstained": resp.abstained,
                    "retrieval_ms": round(resp.latency.retrieval_ms, 2),
                    "ttft_ms": round(resp.latency.ttft_ms, 2),
                    "tokens_per_sec": round(resp.latency.tokens_per_sec, 2),
                    "wall_ms": round(wall_ms, 2),
                    "prompt_tokens": resp.prompt_tokens_used,
                    "n_ctx": resp.n_ctx,
                    "citations": citations_count,
                }
            )

            if resp.abstained != case["expect_abstain"]:
                failures.append(
                    f"[{case['id']}] expected abstained={case['expect_abstain']}, got abstained={resp.abstained} "
                    f"(reason={resp.confidence.reason!r})"
                )

            if not case["expect_abstain"]:
                if not resp.answer.strip():
                    failures.append(f"[{case['id']}] generated empty answer.")
                if not has_inline_citation or citations_count == 0:
                    failures.append(f"[{case['id']}] answer missing grounded citations.")
                if wall_ms > max_latency_ms:
                    failures.append(
                        f"[{case['id']}] latency {wall_ms:.1f} ms exceeded ceiling {max_latency_ms:.1f} ms."
                    )
    finally:
        if hasattr(orchestrator, "close"):
            orchestrator.close()

    return failures, reports


def _run_baseline_pipeline_queries(
    max_latency_ms: float,
    max_tokens: int,
) -> Tuple[List[str], List[Dict[str, Any]]]:
    """Run queries through current baseline RAGPipeline and report strict invariant diffs."""
    from harness_lm.pipeline import RAGPipeline

    failures: List[str] = []
    reports: List[Dict[str, Any]] = []
    pipeline: Optional[RAGPipeline] = None

    try:
        pipeline = RAGPipeline(retrieval_mode="hybrid")
        for case in DEFAULT_TEST_CASES:
            t0 = time.perf_counter()
            results = pipeline.retrieve(case["query"], top_k=5, use_reranker=False, mode="hybrid")
            retrieval_ms = (time.perf_counter() - t0) * 1000.0
            conf = pipeline.check_confidence(results)

            if not results:
                failures.append(f"[{case['id']}] retrieval returned 0 passages.")
                continue

            top = results[0]
            for key in ("score", "semantic_score", "bm25_score"):
                val = float(top[key])
                if not math.isfinite(val):
                    failures.append(f"[{case['id']}] non-finite retrieval metric '{key}={val}'.")
            if float(top["score"]) <= 0.0:
                failures.append(f"[{case['id']}] expected positive RRF score, got {top['score']}.")

            t1 = time.perf_counter()
            answer = pipeline.generate_answer(
                case["query"],
                [item["text"] for item in results[:3]],
                confident=bool(conf["confident"]),
                abstain_on_low_confidence=True,
            )
            gen_ms = (time.perf_counter() - t1) * 1000.0
            total_ms = retrieval_ms + gen_ms
            abstained = not bool(conf["confident"])

            reports.append(
                {
                    "id": case["id"],
                    "abstained": abstained,
                    "top_rrf": round(float(top["score"]), 4),
                    "top_cos": round(float(top["semantic_score"]), 4),
                    "top_bm25": round(float(top["bm25_score"]), 2),
                    "retrieval_ms": round(retrieval_ms, 2),
                    "generation_ms": round(gen_ms, 2),
                    "total_ms": round(total_ms, 2),
                    "answer_preview": answer[:90],
                }
            )

            if abstained != case["expect_abstain"]:
                failures.append(
                    f"[{case['id']}] expected abstained={case['expect_abstain']}, got abstained={abstained} "
                    f"(conf={conf})"
                )

            if not case["expect_abstain"]:
                if not answer.strip():
                    failures.append(f"[{case['id']}] generated empty answer.")
                if not _CITATION_RE.search(answer):
                    failures.append(
                        f"[{case['id']}] [GROUNDING_GAP] generated answer lacks inline source citations (e.g. [1])."
                    )
                if total_ms > max_latency_ms:
                    failures.append(
                        f"[{case['id']}] latency {total_ms:.1f} ms exceeded ceiling {max_latency_ms:.1f} ms."
                    )
            elif total_ms > max_latency_ms:
                failures.append(f"[{case['id']}] abstention took {total_ms:.1f} ms > {max_latency_ms:.1f} ms.")
    finally:
        llm = getattr(pipeline, "llm", None) if pipeline is not None else None
        if llm is not None and hasattr(llm, "close"):
            llm.close()

    return failures, reports


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify HARNESS-LM offline & edge-budget invariants.")
    parser.add_argument("--config", default="config/edge_config.yaml", help="Path to edge_config.yaml")
    parser.add_argument("--manifest", default="models/manifest.json", help="Path to models/manifest.json")
    parser.add_argument("--max-ram-mb", type=float, default=4096.0, help="Peak process RSS ceiling (MB)")
    parser.add_argument("--max-vram-mb", type=float, default=4096.0, help="Peak CUDA VRAM ceiling (MB)")
    parser.add_argument("--max-latency-ms", type=float, default=30000.0, help="Max per-query warm latency (ms)")
    parser.add_argument("--max-tokens", type=int, default=180, help="Max output tokens")
    args = parser.parse_args()

    all_failures: List[str] = []
    proc = psutil.Process()

    try:
        if not is_offline_guard_active():
            all_failures.append("[GUARD_INACTIVE] offline_guard failed to activate.")

        manifest_failures, manifest_meta = verify_manifest_and_config(
            ROOT_DIR / args.config,
            ROOT_DIR / args.manifest,
        )
        all_failures.extend(manifest_failures)

        try:
            try:
                query_failures, query_reports = _run_target_orchestrator_queries(
                    max_latency_ms=args.max_latency_ms,
                    max_tokens=args.max_tokens,
                )
                engine_mode = "rag-orchestrator"
            except ImportError:
                query_failures, query_reports = _run_baseline_pipeline_queries(
                    max_latency_ms=args.max_latency_ms,
                    max_tokens=args.max_tokens,
                )
                engine_mode = "baseline-pipeline"

            all_failures.extend(query_failures)
        except OfflineViolationError as exc:
            all_failures.append(f"[OFFLINE_NETWORK_VIOLATION] {exc}")
            query_reports = []
            engine_mode = "aborted"
        except Exception as exc:
            all_failures.append(f"[PIPELINE_INIT_OR_RUN_ERROR] {type(exc).__name__}: {exc}")
            query_reports = []
            engine_mode = "failed"

        rss_mb = float(proc.memory_info().rss / (1024.0 * 1024.0))
        vram_mb = _measure_vram_mb()
        if rss_mb > args.max_ram_mb:
            all_failures.append(f"[RAM_BUDGET_EXCEEDED] Peak RSS {rss_mb:.1f} MB > limit {args.max_ram_mb:.1f} MB.")
        if vram_mb > args.max_vram_mb:
            all_failures.append(
                f"[VRAM_BUDGET_EXCEEDED] Peak VRAM {vram_mb:.1f} MB > limit {args.max_vram_mb:.1f} MB."
            )

        summary = {
            "offline_guard_active": is_offline_guard_active(),
            "engine_mode": engine_mode,
            "manifest": manifest_meta,
            "rss_mb": round(rss_mb, 2),
            "peak_vram_mb": round(vram_mb, 2),
            "queries": query_reports,
            "failures": all_failures,
        }
        print(json.dumps(summary, indent=2, ensure_ascii=False))

        if all_failures:
            print("\nFAILED OFFLINE INVARIANTS:", file=sys.stderr)
            for item in all_failures:
                print(f" - {item}", file=sys.stderr)
            return 1
        return 0
    finally:
        disable_offline_guard()


if __name__ == "__main__":
    raise SystemExit(main())
