"""RagOrchestrator: asset manager -> hybrid retriever -> confidence gate -> prompt packing -> engine -> citations
(context/02 section 17, context/01 section 3).

* Retrieval goes through `HybridRetriever.retrieve` (-> `RAGPipeline`'s single retrieval path); prompts through
  `RAGPipeline.prepare_prompt` (the single packing path) with the selected model's
  `EdgeConfig.generation_settings(model_id)`, so `llm.max_query_tokens`, `context_safety_margin` and the free-form
  temperature / max_tokens of the edge config apply; a request's `max_tokens` / `temperature` override them.
* The answer is the RAW engine text (never rewritten, never replaced by passage text, nothing appended); the
  sources are exactly the passages that were in the prompt, numbered as in the prompt; `cited_indices` are the valid
  `[n]` / `[Document n]` markers of the answer (context/04 section 7). Not confident + `abstain` -> the engine is not
  called and the answer is `ABSTAIN_MESSAGE`.
* `query` and `stream_query` share one event generator, so both produce the same response. Closing a stream (also
  before its first token) sets the engine's cancel event and closes the engine iterator: the engine lock is free
  afterwards. Exceptions propagate to the caller.
* Without an engine the orchestrator is retrieval-only: `retrieve` works, `query` / `stream_query` raise
  `EngineNotReadyError`, `health()` reports `degraded` / `retrieval_only` and the reason (D4).
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Any, Literal

from harness_lm import offline
from harness_lm.config import CORPUS_MEDQA_MEMORY, CORPUS_MEDQA_MEMORY_DEMO, GenerationSettings, Paths
from harness_lm.contracts import (
    HealthResponse,
    MetricsResponse,
    QueryTelemetry,
    RagQueryRequest,
    RagQueryResponse,
    RetrieveRequest,
    RetrieveResponse,
    Source,
)
from harness_lm.corpora import CorpusInfo, available_corpora, load_custom_corpus
from harness_lm.data import DOWNLOAD_COMMAND
from harness_lm.errors import EngineNotReadyError, HarnessError
from harness_lm.generation import Generator
from harness_lm.hybrid_retriever import HybridRetriever, IndexBuildReport
from harness_lm.hybrid_retriever.retriever import uncalibrated_warning
from harness_lm.offline_asset_manager import OfflineAssetManager, load_edge_config
from harness_lm.pipeline import ProgressFn, RAGPipeline
from harness_lm.prompts import ABSTAIN_MESSAGE, neutralize_untrusted, parse_citations
from harness_lm.rag_orchestrator.telemetry import QueryMetrics, memory_usage_mb

__all__ = ["COMPONENT", "RagOrchestrator", "StreamEvent"]

logger = logging.getLogger(__name__)

COMPONENT = "rag_orchestrator"
LLM_DISABLED_REASON = "LLM loading disabled (retrieval-only)"
_RETRIEVAL_FIELDS = ("query", "corpus", "encoder", "mode", "index_type", "top_k", "use_reranker")


@dataclass(frozen=True)
class StreamEvent:
    """One event of `RagOrchestrator.stream_query`: `retrieval` (RetrieveResponse), `token` (str), `done`
    (RagQueryResponse)."""

    type: Literal["retrieval", "token", "done"]
    data: Any


def _ms(start: float, end: float | None = None) -> float:
    return max(0.0, ((time.perf_counter() if end is None else end) - start) * 1000.0)


def _stat(stats: Any, name: str) -> Any:
    return getattr(stats, name, None) if stats is not None else None


class RagOrchestrator:
    """Service object behind the CLI, the dashboard and the local API (dependency-injected, D3)."""

    def __init__(
        self,
        assets: OfflineAssetManager,
        retriever: HybridRetriever,
        engine: Generator | None,
        *,
        llm_reason: str = "",
    ) -> None:
        self.assets = assets
        self.retriever = retriever
        self.engine: Generator | None = engine
        self.model_id: str | None = str(getattr(engine, "model_id", None) or "unknown") if engine is not None else None
        if engine is None:
            self.llm_reason = llm_reason or getattr(assets, "llm_reason", "") or "no LLM loaded"
        else:
            self.llm_reason = llm_reason or getattr(assets, "llm_reason", "") or ""
        self.warnings: list[str] = []  # startup warnings (shown by health())
        self._metrics = QueryMetrics()
        self._close_lock = threading.Lock()
        self._closed = False

    # ------------------------------------------------------------------------------------------ construction
    @classmethod
    def from_config(
        cls,
        config_path: str | Path | None = None,
        *,
        load_llm: bool = True,
        model: str | None = None,
        paths: Paths | None = None,
        reranker: bool | None = None,
    ) -> RagOrchestrator:
        """Load everything from the edge config. Applies the offline env (if `offline.enforce_env`) and the optional
        socket guard first. A missing / unusable LLM never raises (retrieval-only, `llm_reason` set); raises
        `AssetError` only when no encoder is usable. `reranker` None -> `retriever.reranker.enabled`."""
        paths = paths or Paths()
        cfg = load_edge_config(config_path, paths=paths)
        if cfg.offline.enforce_env:
            offline.apply_offline_env()
        offline.maybe_enable_socket_guard(cfg.offline.socket_guard)
        assets = OfflineAssetManager(cfg, paths=paths)
        assets.encoder_variant(None)  # AssetError when no configured encoder is usable

        startup_warnings: list[str] = []
        rr = None
        if cfg.retriever.reranker.enabled if reranker is None else reranker:
            rr = RAGPipeline._load_reranker(assets, paths)  # the pipeline's verified loader; None + warning
            if rr is None:
                startup_warnings.append("cross-encoder re-ranker unavailable; re-ranking disabled")
        retriever = HybridRetriever(assets, reranker=rr)

        engine = None
        reason = ""
        if not load_llm:
            reason = LLM_DISABLED_REASON
        else:
            try:
                engine = assets.load_llm(model)
            except HarnessError as exc:
                reason = exc.message
            except Exception as exc:  # any LLM failure degrades to retrieval-only (D4)
                reason = f"LLM failed to load: {type(exc).__name__}: {exc}"
            if engine is None:
                reason = reason or assets.llm_reason or "no usable LLM"
                logger.warning("Running retrieval-only: %s", reason)
        orc = cls(assets, retriever, engine, llm_reason=reason)
        orc.warnings.extend(startup_warnings)
        return orc

    # ------------------------------------------------------------------------------------------ helpers
    def _generation_settings(self) -> GenerationSettings:
        """The selected model's edge-config settings; an engine whose model id is not configured (an injected
        generator) gets the default model's settings (its template is read from the engine by `pack_prompt`)."""
        cfg = self.assets.config
        model_id = self.model_id if self.model_id in cfg.llm.models else cfg.llm.default_model
        return cfg.generation_settings(model_id, self.assets.paths)

    def _require_engine(self) -> Generator:
        if self.engine is None:
            raise EngineNotReadyError(
                f"No LLM loaded ({self.llm_reason}); retrieval is available, generation is not.",
                component=COMPONENT,
                details={"llm_reason": self.llm_reason},
            )
        return self.engine

    @staticmethod
    def _retrieve_request(request: RagQueryRequest) -> RetrieveRequest:
        return RetrieveRequest(**request.model_dump(include=set(_RETRIEVAL_FIELDS)))

    def _events(self, request: RagQueryRequest, cancel: threading.Event) -> Iterator[StreamEvent]:
        """The single query path: retrieval, token*, done (see the module docstring)."""
        t0 = time.perf_counter()
        engine = self._require_engine()
        retrieval = self.retriever.retrieve(self._retrieve_request(request))
        yield StreamEvent("retrieval", retrieval)
        warnings = list(retrieval.warnings)
        confident = retrieval.confidence.confident
        rt = retrieval.timings

        if request.abstain and not confident:
            total = _ms(t0)
            rss, peak = memory_usage_mb()
            yield StreamEvent(
                "done",
                RagQueryResponse(
                    query=request.query,
                    corpus=retrieval.corpus,
                    corpus_fallback=retrieval.corpus_fallback,
                    model_id=self.model_id,
                    answer=ABSTAIN_MESSAGE,
                    abstained=True,
                    answer_empty=False,
                    model_cited=False,
                    cited_indices=[],
                    sources=[],
                    confidence=retrieval.confidence,
                    query_truncated=False,
                    passages_dropped=0,
                    finish_reason=None,
                    telemetry=QueryTelemetry(
                        cold=retrieval.cold,
                        encode_ms=rt.encode_ms,
                        search_ms=rt.search_ms,
                        rerank_ms=rt.rerank_ms,
                        total_ms=total,
                        rss_mb=rss,
                        peak_rss_mb=peak,
                    ),
                    warnings=warnings,
                ),
            )
            return

        pipeline, _ = self.retriever.pipeline_for(request.corpus, request.encoder, request.index_type)
        t_build = time.perf_counter()
        prepared = pipeline.prepare_prompt(
            request.query,
            [p.text for p in retrieval.passages],
            kind="freeform",
            confident=confident,
            generator=engine,
            settings=self._generation_settings(),
            max_tokens=request.max_tokens,
            temperature=request.temperature,
        )
        prompt_build_ms = _ms(t_build)
        # prepare_prompt keeps the non-blank passages in rank order (neutralised, the last one possibly cut):
        # source n is the n-th of them, with the text the model actually saw.
        in_prompt = [p for p in retrieval.passages if neutralize_untrusted(p.text).strip()][: len(prepared.passages)]

        pieces: list[str] = []
        t_first: float | None = None
        stream: Callable[..., Iterator[str]] | None = getattr(engine, "stream", None)
        if callable(stream):
            it = stream(
                prepared.prompt,
                max_tokens=prepared.max_tokens,
                temperature=prepared.temperature,
                stop=prepared.stop,
                cancel=cancel,
            )
            try:
                for piece in it:
                    if not piece:
                        continue
                    if t_first is None:
                        t_first = time.perf_counter()
                    pieces.append(piece)
                    yield StreamEvent("token", piece)
            finally:  # early close / error: the engine sees `cancel` (set by the caller) and its iterator closes
                close = getattr(it, "close", None)
                if callable(close):
                    close()
        else:
            text = engine.generate(
                prepared.prompt, max_tokens=prepared.max_tokens, temperature=prepared.temperature, stop=prepared.stop
            )
            t_first = time.perf_counter()
            if text:
                pieces.append(text)
                yield StreamEvent("token", text)
        t_end = time.perf_counter()
        answer = "".join(pieces)

        # engine telemetry (EdgeLLMEngine.last_stats; read right after our call finished)
        stats = getattr(engine, "last_stats", None)
        generation_ms = _stat(stats, "generation_ms")
        if generation_ms is None:
            generation_ms = _ms(t_first, t_end) if t_first is not None else 0.0
        completion_tokens = _stat(stats, "completion_tokens")
        if completion_tokens is None:
            completion_tokens = len(pieces)
        prompt_tokens = _stat(stats, "prompt_tokens")
        if prompt_tokens is None:
            prompt_tokens = prepared.prompt_tokens
        tokens_per_s = completion_tokens / (generation_ms / 1000.0) if generation_ms > 0 else 0.0
        finish_reason = _stat(stats, "finish_reason") or "stop"

        cited = parse_citations(answer, len(in_prompt))
        sources = [
            Source(
                index=i,
                doc_id=p.doc_id,
                text=prepared.passages[i - 1],
                semantic_score=p.semantic_score,
                bm25_score=p.bm25_score,
                rerank_score=p.rerank_score,
                cited=i in cited,
            )
            for i, p in enumerate(in_prompt, start=1)
        ]
        rss, peak = memory_usage_mb()
        telemetry = QueryTelemetry(
            cold=retrieval.cold,
            encode_ms=rt.encode_ms,
            search_ms=rt.search_ms,
            rerank_ms=rt.rerank_ms,
            prompt_build_ms=prompt_build_ms,
            lock_wait_ms=max(0.0, float(_stat(stats, "lock_wait_ms") or 0.0)),
            prompt_eval_ms=max(0.0, float(_stat(stats, "prompt_eval_ms") or 0.0)),
            ttft_ms=_ms(t0, t_first if t_first is not None else t_end),
            generation_ms=max(0.0, float(generation_ms)),
            total_ms=_ms(t0),
            prompt_tokens=max(0, int(prompt_tokens)),
            completion_tokens=max(0, int(completion_tokens)),
            tokens_per_s=max(0.0, float(tokens_per_s)),
            rss_mb=rss,
            peak_rss_mb=peak,
        )
        yield StreamEvent(
            "done",
            RagQueryResponse(
                query=request.query,
                corpus=retrieval.corpus,
                corpus_fallback=retrieval.corpus_fallback,
                model_id=self.model_id,
                answer=answer,
                abstained=False,
                answer_empty=not answer.strip(),
                model_cited=bool(cited),
                cited_indices=cited,
                sources=sources,
                confidence=retrieval.confidence,
                query_truncated=prepared.query_truncated,
                passages_dropped=prepared.passages_dropped,
                finish_reason=str(finish_reason),
                telemetry=telemetry,
                warnings=warnings,
            ),
        )

    def _record_done(self, response: RagQueryResponse, index: str) -> None:
        t = response.telemetry
        self._metrics.query_done(
            cold=t.cold,
            index=index,
            total_ms=t.total_ms,
            abstained=response.abstained,
            ttft_ms=t.ttft_ms,
            tokens_per_s=t.tokens_per_s,
        )

    @staticmethod
    def _index_key(retrieval: RetrieveResponse | None) -> str:
        if retrieval is None:
            return "unknown"
        return f"{retrieval.corpus}/{retrieval.encoder}/{retrieval.index_type}"

    # ------------------------------------------------------------------------------------------ public API
    def retrieve(self, request: RetrieveRequest) -> RetrieveResponse:
        """Retrieval only (works without an LLM)."""
        self._metrics.request("retrieve")
        try:
            return self.retriever.retrieve(request)
        except Exception:
            self._metrics.error()
            raise

    def query(self, request: RagQueryRequest) -> RagQueryResponse:
        """Retrieve, gate, pack and generate; `EngineNotReadyError` when no engine is loaded."""
        self._metrics.request("query")
        cancel = threading.Event()
        events = self._events(request, cancel)
        retrieval: RetrieveResponse | None = None
        try:
            for event in events:
                if event.type == "retrieval":
                    retrieval = event.data
                elif event.type == "done":
                    self._record_done(event.data, self._index_key(retrieval))
                    return event.data
        except Exception:
            self._metrics.error()
            raise
        finally:
            cancel.set()
            events.close()
        raise RuntimeError("query finished without a done event")  # pragma: no cover - _events always ends with done

    def stream_query(self, request: RagQueryRequest) -> Iterator[StreamEvent]:
        """`retrieval`, then `token`* (only when not abstained), then `done` (done.answer == "".join(tokens)).

        `EngineNotReadyError` is raised by this call itself (before any event). Closing the returned iterator
        (`close()` / GeneratorExit, at any point) cancels generation; exceptions propagate to the caller.
        """
        self._metrics.request("query")
        try:
            self._require_engine()
        except Exception:
            self._metrics.error()
            raise
        return self._stream(request)

    def _stream(self, request: RagQueryRequest) -> Iterator[StreamEvent]:
        cancel = threading.Event()
        events = self._events(request, cancel)
        retrieval: RetrieveResponse | None = None
        try:
            for event in events:
                if event.type == "retrieval":
                    retrieval = event.data
                elif event.type == "done":
                    self._record_done(event.data, self._index_key(retrieval))
                yield event
        except Exception:
            self._metrics.error()
            raise
        finally:
            cancel.set()  # no-op after a completed stream; cancels the engine worker when closed early
            events.close()

    def register_custom_corpus(self, text: str) -> CorpusInfo:
        """Parse an uploaded / CLI-read text corpus and register it with the retriever (never from a request)."""
        info = load_custom_corpus(text)
        self.retriever.register_custom_corpus(info)
        return info

    def build_index(
        self, corpus: str | None = None, *, progress: ProgressFn | None = None, rebuild: bool = False
    ) -> IndexBuildReport:
        """Build or load an index now (default corpus when `corpus` is None), reporting progress."""
        return self.retriever.build_index(corpus, progress=progress, rebuild=rebuild)

    def _default_corpus_state(self) -> tuple[str, bool, str | None]:
        """(effective default corpus, fallback?, fallback warning) without loading the corpus."""
        paths = self.assets.paths
        default = self.assets.config.retriever.default_corpus
        if default == CORPUS_MEDQA_MEMORY and not available_corpora(paths)[CORPUS_MEDQA_MEMORY]:
            train = paths.medqa_split("train")
            try:
                rel = paths.relative(train)
            except ValueError:
                rel = train.as_posix()
            warning = (
                f"MedQA train split not found ({rel}); using the MedQA val-half demo memory. Run: {DOWNLOAD_COMMAND}"
            )
            return CORPUS_MEDQA_MEMORY_DEMO, True, warning
        return default, False, None

    def health(self) -> HealthResponse:
        cfg = self.assets.config
        effective, fallback, fallback_warning = self._default_corpus_state()
        encoder = cfg.retriever.default_encoder
        calibrated = f"{encoder}/{effective}" in cfg.retriever.confidence
        warnings = list(self.warnings)
        if self.engine is None:
            warnings.append(f"retrieval-only: {self.llm_reason}")
        if fallback_warning:
            warnings.append(fallback_warning)
        if not calibrated:
            warnings.append(uncalibrated_warning(encoder, effective))
        rss, peak = memory_usage_mb()
        return HealthResponse(
            status="ok" if self.engine is not None else "degraded",
            mode="full" if self.engine is not None else "retrieval_only",
            model_id=self.model_id,
            llm_reason=self.llm_reason,
            default_corpus=cfg.retriever.default_corpus,
            corpus_fallback=fallback,
            loaded_indexes=self.retriever.loaded_indexes(),
            indexes_building=self.retriever.building_indexes(),
            confidence_calibrated=calibrated,
            manifest_present=bool(self.assets.verifier.manifest_present),
            strict=cfg.manifest.strict,
            offline_env=offline.offline_env_active(),
            socket_guard=offline.socket_guard_active(),
            rss_mb=rss,
            peak_rss_mb=peak,
            cold_start_ms=self._cold_start_ms(),
            warnings=warnings,
        )

    def _cold_start_ms(self) -> dict[str, float]:
        out = {k: float(v) for k, v in getattr(self.assets, "cold_start_ms", {}).items()}
        out.update(self._metrics.snapshot()["cold_start_ms"])
        return out

    def metrics(self) -> MetricsResponse:
        snap = self._metrics.snapshot()
        snap["cold_start_ms"] = self._cold_start_ms()
        rss, peak = memory_usage_mb()
        return MetricsResponse(**snap, rss_mb=rss, peak_rss_mb=peak)

    def close(self) -> None:
        """Close the engine and the retriever (idempotent)."""
        with self._close_lock:
            if self._closed:
                return
            self._closed = True
        close = getattr(self.engine, "close", None)
        if callable(close):
            close()
        self.retriever.close()

    def __enter__(self) -> RagOrchestrator:
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        self.close()
