"""Retrieval-augmented QA pipeline with injected encoder, reranker and generator (context/02 §8).

`RAGPipeline` wires the pieces of the inference data flow (context/01 §3):

    query -> encoder.encode -> FaissVectorStore.search (semantic | bm25 | hybrid RRF)
          -> [reranker.score + rerank.rerank]  (optional)
          -> assess_retrieval_confidence -> abstain (no generator call) or
          -> prompt fitted to n_ctx with the generator's tokenizer -> generator.generate -> RAGAnswer

Every collaborator is injected (decision D3), so tests use fakes. `RAGPipeline.from_defaults` does the real
loading and degrades to retrieval-only when Phi-2 / llama_cpp / the cross-encoder are unavailable (D4).
This module imports no heavy dependency at top level (rule B1).
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypedDict

from harness_lm.config import (
    RERANKER_MODEL,
    RETRIEVAL_MODES,
    GenerationSettings,
    Paths,
    RerankSettings,
    RetrievalSettings,
    available_student_variants,
    default_student_variant,
    student_variants,
)
from harness_lm.data import DEMO_DOCUMENTS
from harness_lm.generation import GeneratorUnavailableError, parse_option_letter
from harness_lm.prompts import (
    ABSTAIN_MESSAGE,
    NO_ANSWER_MESSAGE,
    STOP_FREEFORM,
    STOP_MCQ,
    build_freeform_prompt,
    build_mcq_prompt,
    fit_passages_to_budget,
)
from harness_lm.rerank import rerank
from harness_lm.vector_store import FaissVectorStore, assess_retrieval_confidence

logger = logging.getLogger(__name__)

__all__ = [
    "DEMO_DOCUMENTS",
    "GeneratorUnavailableError",
    "RAGAnswer",
    "RAGPipeline",
    "RetrievalResult",
]


class RetrievalResult(TypedDict, total=False):
    """Shape of one retrieved passage (a plain dict produced by `FaissVectorStore.search`)."""

    index: int
    text: str
    score: float
    semantic_score: float
    bm25_score: float
    retrieval_mode: str
    rerank_score: float  # only present when the result was re-ranked


@dataclass
class RAGAnswer:
    """Result of `RAGPipeline.answer`."""

    text: str
    passages: list[dict]
    confidence: dict
    abstained: bool
    timings_ms: dict[str, float] = field(default_factory=dict)  # keys: retrieve, rerank, generate, total
    prompt_tokens: int | None = None


def _ms(start: float) -> float:
    return (time.perf_counter() - start) * 1000.0


class RAGPipeline:
    """Hybrid retrieval + optional re-ranking + confidence gate + optional generation.

    Args:
        encoder: object with `encode(texts) -> ndarray` (unit rows) and a `signature` string
            (`onnx_utils.OnnxEncoder` or a test fake).
        settings: retrieval settings (mode, top_k, RRF, confidence thresholds, index parameters).
        reranker: optional `rerank.Reranker`; when set, `retrieve` re-ranks by default.
        rerank_settings: how many candidates to re-rank (`candidates`) and how many to keep (`keep`).
        generator: optional `generation.Generator`; without it the pipeline is retrieval-only.
        generation_settings: sampling / budget settings for free-form and MCQ generation.
    """

    def __init__(
        self,
        encoder: Any,
        settings: RetrievalSettings | None = None,
        *,
        reranker: Any = None,
        rerank_settings: RerankSettings | None = None,
        generator: Any = None,
        generation_settings: GenerationSettings | None = None,
    ) -> None:
        self.encoder = encoder
        self.settings = settings or RetrievalSettings()
        self.reranker = reranker
        self.rerank_settings = rerank_settings or RerankSettings()
        self.generator = generator
        self.generation_settings = generation_settings or GenerationSettings()
        self.store: FaissVectorStore | None = None
        self.corpus: list[str] = []

    # ---------------------------------------------------------------- indexing
    def index_corpus(
        self, documents: Sequence[str], index_dir: str | Path | None = None, force_rebuild: bool = False
    ) -> bool:
        """Index `documents` (reusing a matching cache in `index_dir`); returns True if loaded from cache.

        With `index_dir=None` the index is built in memory and nothing is written to disk.
        """
        docs = [str(d) for d in documents]
        if not docs:
            raise ValueError("Cannot index an empty corpus.")
        s = self.settings
        store, from_cache = FaissVectorStore.load_or_build(
            docs,
            self.encoder.encode,
            index_dir=index_dir,
            index_type=s.index_type,
            model_signature=str(getattr(self.encoder, "signature", "")),
            force_rebuild=force_rebuild,
            hnsw_m=s.hnsw_m,
            ef_construction=s.hnsw_ef_construction,
            ef_search=s.hnsw_ef_search,
        )
        self.store = store
        self.corpus = list(store.documents)
        logger.info(
            "Indexed %d documents (%s, %s).", len(self.corpus), s.index_type, "cache" if from_cache else "built"
        )
        return from_cache

    def _require_store(self) -> FaissVectorStore:
        if self.store is None or not self.store.is_built:
            raise RuntimeError("No corpus is indexed. Call index_corpus(documents) first.")
        return self.store

    # ---------------------------------------------------------------- retrieval
    def _retrieve_timed(
        self, query: str, top_k: int | None, mode: str | None, use_reranker: bool | None
    ) -> tuple[list[dict], float, float]:
        """Retrieve (and optionally re-rank); returns `(results, retrieve_ms, rerank_ms)`."""
        store = self._require_store()
        s = self.settings
        mode = mode or s.mode
        if mode not in RETRIEVAL_MODES:
            raise ValueError(f"Unsupported retrieval mode {mode!r}; expected one of {RETRIEVAL_MODES}.")
        if top_k is not None and top_k < 1:
            raise ValueError("top_k must be >= 1.")

        do_rerank = self.reranker is not None if use_reranker is None else bool(use_reranker)
        if do_rerank and self.reranker is None:
            logger.warning("Re-ranking requested but no reranker is loaded; returning un-reranked results.")
            do_rerank = False

        if do_rerank:
            keep = top_k if top_k is not None else self.rerank_settings.keep
            n_retrieve = max(self.rerank_settings.candidates, keep)
        else:
            keep = top_k if top_k is not None else s.top_k
            n_retrieve = keep

        start = time.perf_counter()
        query_embedding = None
        if mode != "bm25":  # bm25 mode never touches the encoder
            query_embedding = self.encoder.encode([query])
        results = store.search(
            query_embedding=query_embedding,
            top_k=n_retrieve,
            query_text=query,
            mode=mode,
            rrf_k=s.rrf_k,
            semantic_weight=s.semantic_weight,
            lexical_weight=s.lexical_weight,
            candidate_pool=max(3 * n_retrieve, s.min_candidate_pool),
        )
        retrieve_ms = _ms(start)

        rerank_ms = 0.0
        if do_rerank and results:
            start = time.perf_counter()
            assert self.reranker is not None
            scores = self.reranker.score(query, [r["text"] for r in results])
            results = rerank(results, scores, keep)
            rerank_ms = _ms(start)
        return results[:keep], retrieve_ms, rerank_ms

    def retrieve(
        self, query: str, top_k: int | None = None, mode: str | None = None, use_reranker: bool | None = None
    ) -> list[dict]:
        """Retrieve passages for `query`.

        `mode` defaults to `settings.mode`; `"bm25"` never calls the encoder. `use_reranker=None` re-ranks iff a
        reranker is set. Without re-ranking at most `top_k` (default `settings.top_k`) results are returned. With
        re-ranking, `max(rerank_settings.candidates, keep)` candidates are retrieved, scored by the reranker and
        the best `keep` are returned, where `keep = top_k` if given, else `rerank_settings.keep`; each re-ranked
        result carries `"rerank_score"`.
        """
        results, _, _ = self._retrieve_timed(query, top_k, mode, use_reranker)
        return results

    def check_confidence(self, results: Sequence[dict], query: str) -> dict:
        """Apply the abstention rule (context/04 §4) with the thresholds from `settings`."""
        return assess_retrieval_confidence(
            results,
            query,
            min_semantic_score=self.settings.min_semantic_confidence,
            min_bm25_score=self.settings.min_bm25_confidence,
            bm25=self.store.bm25 if self.store is not None else None,
        )

    # ---------------------------------------------------------------- generation
    def _require_generator(self) -> Any:
        if self.generator is None:
            raise GeneratorUnavailableError(
                "No generator is loaded (Phi-2 GGUF or llama-cpp-python missing); retrieval-only mode. "
                "Run `python scripts/download_model.py` and install the `llm` extra to enable answers."
            )
        return self.generator

    def _fit_prompt(self, build: Callable[[Sequence[str]], str], passages: Sequence[str], max_tokens: int) -> str:
        """Build a prompt whose passages fit `n_ctx - max_tokens - scaffold - context_safety_margin` tokens.

        The token count uses the generator's own tokenizer. As a final guard, lower-ranked passages are dropped
        until `count_tokens(prompt) + max_tokens <= n_ctx` (per-passage headers are not part of the scaffold).
        """
        generator = self._require_generator()
        count = generator.count_tokens
        n_ctx = int(generator.n_ctx)
        if not passages:
            return build(())
        # Measure the WITH-context template (an empty passage list switches to the closed-book template):
        # `scaffold` covers the "Context:" block, the first "[Document 1]" header and the end marker; `per_doc`
        # is the header + separator overhead of every further passage.
        scaffold = max(0, count(build(["x"])) - count("x"))
        per_doc = max(0, count(build(["x", "x"])) - count(build(["x"])) - count("x"))
        budget = (
            n_ctx
            - max_tokens
            - scaffold
            - per_doc * (len(passages) - 1)
            - int(self.generation_settings.context_safety_margin)
        )
        fitted = fit_passages_to_budget(list(passages), count, budget)
        prompt = build(fitted)
        while fitted and count(prompt) + max_tokens > n_ctx:
            fitted = fitted[:-1]
            prompt = build(fitted)
        if len(fitted) < len(passages):
            logger.debug("Context budget kept %d of %d passages.", len(fitted), len(passages))
        return prompt

    def answer(
        self,
        query: str,
        *,
        top_k: int | None = None,
        mode: str | None = None,
        use_reranker: bool | None = None,
        abstain_on_low_confidence: bool = True,
    ) -> RAGAnswer:
        """Retrieve, gate on retrieval confidence and generate a free-form answer.

        Raises `GeneratorUnavailableError` when no generator is set. When retrieval is not confident and
        `abstain_on_low_confidence` is True, returns `ABSTAIN_MESSAGE` (abstained=True) without calling the
        generator. A whitespace-only completion becomes `NO_ANSWER_MESSAGE`.
        """
        generator = self._require_generator()
        total_start = time.perf_counter()
        results, retrieve_ms, rerank_ms = self._retrieve_timed(query, top_k, mode, use_reranker)
        confidence = self.check_confidence(results, query)

        if not confidence["confident"] and abstain_on_low_confidence:
            return RAGAnswer(
                text=ABSTAIN_MESSAGE,
                passages=results,
                confidence=confidence,
                abstained=True,
                timings_ms={
                    "retrieve": retrieve_ms,
                    "rerank": rerank_ms,
                    "generate": 0.0,
                    "total": _ms(total_start),
                },
            )

        gs = self.generation_settings
        start = time.perf_counter()
        prompt = self._fit_prompt(
            lambda ps: build_freeform_prompt(query, ps, confident=bool(confidence["confident"])),
            [r["text"] for r in results],
            gs.max_tokens,
        )
        prompt_tokens = int(generator.count_tokens(prompt))
        raw = generator.generate(prompt, max_tokens=gs.max_tokens, temperature=gs.temperature, stop=STOP_FREEFORM)
        generate_ms = _ms(start)
        text = str(raw).strip() or NO_ANSWER_MESSAGE
        return RAGAnswer(
            text=text,
            passages=results,
            confidence=confidence,
            abstained=False,
            timings_ms={
                "retrieve": retrieve_ms,
                "rerank": rerank_ms,
                "generate": generate_ms,
                "total": _ms(total_start),
            },
            prompt_tokens=prompt_tokens,
        )

    def answer_mcq(
        self,
        question: str,
        options: Sequence[tuple[str, str]] | Sequence[Mapping[str, str]],
        passages: Sequence[str] = (),
    ) -> tuple[str | None, str]:
        """Answer a multiple-choice question; returns `(parsed letter or None, raw model output)`.

        Greedy decoding (`temperature=0.0`), `STOP_MCQ`, `generation_settings.mcq_max_tokens`; `passages` are
        fitted to the context window with the generator's tokenizer. `passages=()` is the closed-book variant.
        Raises `GeneratorUnavailableError` when no generator is set.
        """
        generator = self._require_generator()
        max_tokens = int(self.generation_settings.mcq_max_tokens)
        prompt = self._fit_prompt(lambda ps: build_mcq_prompt(question, options, ps), list(passages), max_tokens)
        raw = str(generator.generate(prompt, max_tokens=max_tokens, temperature=0.0, stop=STOP_MCQ))
        return parse_option_letter(raw, options), raw

    # ---------------------------------------------------------------- factory
    @classmethod
    def from_defaults(
        cls,
        variant_key: str | None = None,
        *,
        settings: RetrievalSettings | None = None,
        load_reranker: bool = False,
        load_generator: bool = True,
        generation_settings: GenerationSettings | None = None,
        paths: Paths | None = None,
    ) -> RAGPipeline:
        """Load the committed INT8 student encoder and, optionally, the cross-encoder and Phi-2.

        `variant_key` selects a student (`"medqa_ft"` / `"distilled"`; default: the preferred existing one).
        Raises `ValueError` for an unknown key and `FileNotFoundError` when the encoder files are missing.
        Reranker / generator load failures are logged as warnings and leave that component `None`
        (retrieval-only degradation, decision D4).
        """
        from harness_lm.onnx_utils import OnnxEncoder

        paths = paths or Paths()
        settings = settings or RetrievalSettings()
        generation_settings = generation_settings or GenerationSettings()
        rerank_settings = RerankSettings()

        if variant_key is None:
            variant = default_student_variant(paths)
        else:
            known = {v.key: v for v in student_variants(paths)}
            if variant_key not in known:
                raise ValueError(f"Unknown encoder variant {variant_key!r}; expected one of {sorted(known)}.")
            available = available_student_variants(paths)
            if variant_key not in available:
                v = known[variant_key]
                raise FileNotFoundError(
                    f"Encoder variant {variant_key!r} not found: {v.onnx_path} + {v.tokenizer_json}"
                )
            variant = available[variant_key]
        encoder = OnnxEncoder.from_variant(
            variant, max_length=settings.max_length, batch_size=settings.encode_batch_size
        )

        reranker = None
        if load_reranker:
            from harness_lm.rerank import CrossEncoderReranker

            model = None if rerank_settings.model == RERANKER_MODEL else rerank_settings.model
            try:
                reranker = CrossEncoderReranker(model, paths=paths)
            except Exception as exc:  # optional component: never disable retrieval
                logger.warning("Cross-encoder re-ranker unavailable (%s); re-ranking disabled.", exc)
                reranker = None

        generator = None
        if load_generator:
            from harness_lm.generation import LlamaCppGenerator

            try:
                generator = LlamaCppGenerator(generation_settings, paths=paths)
            except (FileNotFoundError, GeneratorUnavailableError) as exc:
                logger.warning("Generator unavailable (%s); running retrieval-only.", exc)
                generator = None

        return cls(
            encoder,
            settings,
            reranker=reranker,
            rerank_settings=rerank_settings,
            generator=generator,
            generation_settings=generation_settings,
        )
