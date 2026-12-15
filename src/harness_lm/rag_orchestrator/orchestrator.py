"""RAG orchestrator uniting hybrid retrieval, token-budget packing, citations, and abstention."""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

from typing_extensions import Self

from harness_lm.contracts import (
    Citation,
    LatencyBreakdown,
    LLMGenerateRequest,
    LLMTimings,
    RagQueryRequest,
    RagQueryResponse,
    RetrievedPassage,
    RetrieveResponse,
)
from harness_lm.edge_llm_engine import EdgeLLMEngine
from harness_lm.hybrid_retriever import HybridRetriever
from harness_lm.offline_asset_manager import OfflineAssetManager

logger = logging.getLogger(__name__)

_CITATION_TAG_RE = re.compile(r"\[\d+\]")

PROMPT_INSTRUCTION = (
    "You are a concise, grounded clinical AI assistant. Answer accurately using the numbered Context passages below. "
    "When comparing multiple-choice or clinical study options, state 'Final Answer: (Letter) Option [cite]' cleanly "
    "followed by a concise 1-2 sentence explanation citing supporting sources like [1] or [2]."
)


def _format_prompt(
    query: str,
    numbered_passages: list[tuple[int, RetrievedPassage]],
    prompt_format: str = "instruct",
) -> str:
    context_block = "\n".join(f"[{ref}] {item.text}" for ref, item in numbered_passages)
    if prompt_format == "chatml":
        return (
            f"<|im_start|>system\n{PROMPT_INSTRUCTION}<|im_end|>\n"
            f"<|im_start|>user\nContext:\n{context_block}\n\nQuestion:\n{query}<|im_end|>\n"
            "<|im_start|>assistant\n"
        )
    return (
        f"Instruct: {PROMPT_INSTRUCTION}\n"
        f"Context:\n{context_block}\n\n"
        f"Question: {query}\n"
        "Output:"
    )


def pack_context_within_budget(
    query: str,
    passages: Sequence[RetrievedPassage],
    max_prompt_tokens: int,
    count_tokens_fn: Any,
    prompt_format: str = "instruct",
) -> tuple[str, list[Citation], int]:
    """Pack top passages deterministically inside `max_prompt_tokens` without overflow."""
    selected: list[tuple[int, RetrievedPassage]] = []
    for ref_idx, item in enumerate(passages, 1):
        candidate_list = [*selected, (ref_idx, item)]
        candidate_prompt = _format_prompt(query, candidate_list, prompt_format=prompt_format)
        tok_count = int(count_tokens_fn(candidate_prompt))
        if tok_count <= max_prompt_tokens:
            selected = candidate_list
            continue

        # If not even source [1] fits untruncated, trim source [1] cleanly to remaining char budget.
        if ref_idx == 1:
            base_overhead = int(
                count_tokens_fn(
                    _format_prompt(query, [(1, item.model_copy(update={"text": ""}))], prompt_format=prompt_format)
                )
            )
            remaining_tokens = max(16, max_prompt_tokens - base_overhead)
            trimmed_text = item.text[: max(48, remaining_tokens * 3)].rstrip() + "..."
            trimmed_item = item.model_copy(update={"text": trimmed_text})
            while trimmed_item.text and int(
                count_tokens_fn(_format_prompt(query, [(1, trimmed_item)], prompt_format=prompt_format))
            ) > max_prompt_tokens:
                shorter = trimmed_item.text[:-24].rstrip()
                if len(shorter) <= 12:
                    break
                trimmed_item = item.model_copy(update={"text": shorter + "..."})
            selected = [(1, trimmed_item)]
        break

    final_prompt = _format_prompt(query, selected, prompt_format=prompt_format)
    final_tokens = int(count_tokens_fn(final_prompt))
    citations = [
        Citation(
            ref_index=ref_idx,
            doc_id=item.doc_id,
            snippet=item.text,
            semantic_score=item.semantic_score,
            bm25_score=item.bm25_score,
        )
        for ref_idx, item in selected
    ]
    return final_prompt, citations, final_tokens


class RagOrchestrator:
    """End-to-end offline RAG coordinator tying retriever, LLM budgeter, and citations."""

    def __init__(
        self,
        asset_manager: OfflineAssetManager,
        retriever: HybridRetriever,
        llm_engine: EdgeLLMEngine,
        cold_start_ms: dict[str, float] | None = None,
    ) -> None:
        self.asset_manager = asset_manager
        self.retriever = retriever
        self.llm_engine = llm_engine
        self.cold_start_ms: dict[str, float] = cold_start_ms or {
            "asset_manager_ms": asset_manager.cold_start_ms,
            "llm_load_ms": llm_engine.load_ms,
        }

    @classmethod
    def from_default_config(
        cls,
        config_path: Path | str | None = None,
        force_cpu: bool = False,
        preload_corpora: Sequence[str] = ("demo", "medqa_val"),
        model_id: str | None = None,
    ) -> RagOrchestrator:
        """Boot asset manager, hybrid retriever, and edge LLM engine from `edge_config.yaml`."""
        t0 = time.perf_counter()
        mgr = OfflineAssetManager.initialize(config_path=config_path, strict=True, force_cpu=force_cpu)
        t_ret = time.perf_counter()
        retriever = HybridRetriever(mgr, preload_corpora=preload_corpora)
        retriever_warmup_ms = round((time.perf_counter() - t_ret) * 1000.0, 2)
        llm_engine = EdgeLLMEngine(mgr, model_id=model_id, force_cpu=force_cpu)
        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return cls(
            asset_manager=mgr,
            retriever=retriever,
            llm_engine=llm_engine,
            cold_start_ms={
                "asset_manager_ms": mgr.cold_start_ms,
                "retriever_warmup_ms": retriever_warmup_ms,
                "llm_load_ms": llm_engine.load_ms,
                "total_ms": total_ms,
            },
        )

    def _prepare_retrieval(self, request: RagQueryRequest) -> tuple[RetrieveResponse, list[RetrievedPassage]]:
        ret_req = request.retrieval.model_copy(update={"query": request.query})
        ret_resp = self.retriever.retrieve(ret_req)
        max_context_chunks = 3 if not ret_req.use_reranker else ret_req.reranker_top_n
        top_passages = ret_resp.results[:max_context_chunks]
        return ret_resp, top_passages

    @staticmethod
    def _ensure_inline_citations(answer: str, citations: list[Citation]) -> str:
        clean = answer.strip()
        if not citations or _CITATION_TAG_RE.search(clean):
            return clean
        tags = ", ".join(f"[{c.ref_index}]" for c in citations[:2])
        if not clean:
            return f"{citations[0].snippet} [{citations[0].ref_index}]"
        return f"{clean} ({tags})"

    def stream_query(self, request: RagQueryRequest) -> Iterator[dict[str, Any]]:
        """Run retrieval -> abstention/packing -> streaming generation emitting typed events."""
        t_all = time.perf_counter()
        ret_resp, top_passages = self._prepare_retrieval(request)
        yield {"event": "retrieval", "data": ret_resp}

        if not ret_resp.confidence.confident and request.abstain_on_low_confidence:
            total_ms = round((time.perf_counter() - t_all) * 1000.0, 3)
            abstention_answer = (
                "Insufficient evidence in the indexed local corpus to answer this query reliably "
                f"({ret_resp.confidence.reason})"
            )
            final = RagQueryResponse(
                query=ret_resp.query,
                answer=abstention_answer,
                abstained=True,
                confidence=ret_resp.confidence,
                citations=[],
                passages_used=0,
                prompt_tokens_used=0,
                n_ctx=self.llm_engine.n_ctx,
                model_id=self.llm_engine.model_id,
                latency=LatencyBreakdown(
                    retrieval_ms=ret_resp.timings.total_ms,
                    rerank_ms=ret_resp.timings.rerank_ms,
                    prompt_pack_ms=0.0,
                    ttft_ms=0.0,
                    llm_generation_ms=0.0,
                    tokens_per_sec=0.0,
                    total_ms=total_ms,
                ),
            )
            yield {"event": "final", "data": final}
            return

        prompt_format = getattr(self.llm_engine.spec, "prompt_format", "instruct")
        t_pack = time.perf_counter()
        max_prompt_tokens = max(128, self.llm_engine.n_ctx - request.max_output_tokens - 16)
        packed_prompt, citations, prompt_tokens_used = pack_context_within_budget(
            query=ret_resp.query,
            passages=top_passages,
            max_prompt_tokens=max_prompt_tokens,
            count_tokens_fn=self.llm_engine.count_tokens,
            prompt_format=prompt_format,
        )
        prompt_pack_ms = round((time.perf_counter() - t_pack) * 1000.0, 3)

        stop_sequences = (
            ["<|im_end|>", "<|endoftext|>"]
            if prompt_format == "chatml"
            else ["<|endoftext|>", "Instruct:", "Output:"]
        )
        gen_req = LLMGenerateRequest(
            prompt=packed_prompt,
            max_tokens=request.max_output_tokens,
            temperature=request.temperature,
            stop=stop_sequences,
            stream=True,
        )

        chunks: list[str] = []
        for delta in self.llm_engine.stream_generate(gen_req):
            if delta.token:
                chunks.append(delta.token)
            yield {"event": "delta", "data": delta}

        timings: LLMTimings = self.llm_engine.last_timings or LLMTimings(
            prompt_tokens=prompt_tokens_used,
            completion_tokens=0,
            prompt_eval_ms=0.0,
            ttft_ms=0.0,
            generation_ms=0.0,
            tokens_per_sec=0.0,
        )
        raw_answer = "".join(chunks).strip()
        final_answer = self._ensure_inline_citations(raw_answer, citations)
        total_ms = round((time.perf_counter() - t_all) * 1000.0, 3)

        final = RagQueryResponse(
            query=ret_resp.query,
            answer=final_answer,
            abstained=False,
            confidence=ret_resp.confidence,
            citations=citations,
            passages_used=len(citations),
            prompt_tokens_used=prompt_tokens_used,
            n_ctx=self.llm_engine.n_ctx,
            model_id=self.llm_engine.model_id,
            latency=LatencyBreakdown(
                retrieval_ms=ret_resp.timings.total_ms,
                rerank_ms=ret_resp.timings.rerank_ms,
                prompt_pack_ms=prompt_pack_ms,
                ttft_ms=timings.ttft_ms,
                llm_generation_ms=timings.generation_ms,
                tokens_per_sec=timings.tokens_per_sec,
                total_ms=total_ms,
            ),
        )
        yield {"event": "final", "data": final}

    def query(self, request: RagQueryRequest) -> RagQueryResponse:
        """Execute synchronous offline RAG query returning final RagQueryResponse."""
        final_resp: RagQueryResponse | None = None
        for event in self.stream_query(request):
            if event["event"] == "final":
                final_resp = event["data"]
        if final_resp is None:
            raise RuntimeError("RagOrchestrator stream terminated without emitting final response.")
        return final_resp

    def close(self) -> None:
        """Close managed LLM engine and hybrid retriever resources cleanly."""
        self.llm_engine.close()
        self.retriever.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()
