"""Root offline CLI entrypoint for HARNESS-LM RagOrchestrator."""

from __future__ import annotations

import os

for _env_key, _env_val in (
    ("HF_HUB_OFFLINE", "1"),
    ("TRANSFORMERS_OFFLINE", "1"),
    ("HF_DATASETS_OFFLINE", "1"),
    ("HF_HUB_DISABLE_TELEMETRY", "1"),
):
    os.environ.setdefault(_env_key, _env_val)

import argparse
import sys

from harness_lm.contracts import EdgeRuntimeError, RagQueryRequest, RetrieveRequest
from harness_lm.rag_orchestrator import RagOrchestrator


def main() -> int:
    parser = argparse.ArgumentParser(description="HARNESS-LM 100% Offline Edge RAG CLI")
    parser.add_argument(
        "--query",
        default="How do we speed up and compress models for edge devices?",
        help="User search query",
    )
    parser.add_argument(
        "--corpus",
        default="demo",
        choices=["demo", "med_knowledge", "medqa_val"],
        help="Indexed corpus ID",
    )
    parser.add_argument(
        "--variant",
        default=None,
        choices=["medqa_ft_int8", "distilled_int8", "med_rationale_int8"],
        help="ONNX retriever variant (defaults by corpus)",
    )
    parser.add_argument("--reranker", action="store_true", help="Enable Stage-2 local cross-encoder reranking")
    parser.add_argument("--mode", default="hybrid", choices=["hybrid", "semantic", "bm25"], help="Retrieval mode")
    parser.add_argument("--top-k", type=int, default=5, help="Number of retrieval candidates")
    parser.add_argument("--max-tokens", type=int, default=160, help="Max LLM completion tokens")
    parser.add_argument("--no-abstain", action="store_true", help="Disable low-confidence abstention")
    parser.add_argument("--force-cpu", action="store_true", help="Force CPU execution without GPU probing")
    parser.add_argument("--json", action="store_true", help="Emit full RagQueryResponse as JSON")
    args = parser.parse_args()

    resolved_variant = args.variant or ("med_rationale_int8" if args.corpus == "med_knowledge" else "medqa_ft_int8")

    try:
        with RagOrchestrator.from_default_config(
            force_cpu=args.force_cpu,
            preload_corpora=(args.corpus,) if resolved_variant == "medqa_ft_int8" else (),
        ) as orchestrator:
            req = RagQueryRequest(
                query=args.query,
                retrieval=RetrieveRequest(
                    query=args.query,
                    corpus_id=args.corpus,
                    retriever_variant=resolved_variant,
                    mode=args.mode,
                    top_k=args.top_k,
                    use_reranker=args.reranker,
                ),
                max_output_tokens=args.max_tokens,
                abstain_on_low_confidence=not args.no_abstain,
            )
            resp = orchestrator.query(req)
    except EdgeRuntimeError as exc:
        print(exc.error.model_dump_json(indent=2), file=sys.stderr)
        return 1

    if args.json:
        print(resp.model_dump_json(indent=2))
        return 0

    print("=" * 64)
    print(f"MODEL: {resp.model_id} | CORPUS: {args.corpus} | MODE: {args.mode} | ABSTAINED: {resp.abstained}")
    print(
        f"TIMINGS: retrieval={resp.latency.retrieval_ms:.2f}ms | ttft={resp.latency.ttft_ms:.2f}ms | "
        f"gen={resp.latency.llm_generation_ms:.2f}ms ({resp.latency.tokens_per_sec:.1f} tok/s) | "
        f"prompt_tokens={resp.prompt_tokens_used}/{resp.n_ctx}"
    )
    print("-" * 64)
    print(f"ANSWER:\n{resp.answer}")
    if resp.citations:
        print("-" * 64)
        print("CITATIONS:")
        for cit in resp.citations:
            print(f"  [{cit.ref_index}] (doc={cit.doc_id}, cos={cit.semantic_score:.3f}, bm25={cit.bm25_score:.2f}) {cit.snippet}")
    print("=" * 64)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
