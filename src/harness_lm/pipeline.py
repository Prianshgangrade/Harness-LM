"""Retrieval-augmented QA pipeline with injected encoder, reranker and generator (context/02 section 15).

`RAGPipeline` wires the pieces of the inference data flow (context/01 section 3):

    query -> encoder.encode -> FaissVectorStore.search (semantic | bm25 | hybrid RRF)
          -> [reranker.score + rerank.rerank]  (optional)
          -> assess_retrieval_confidence -> abstain (no generator call) or
          -> pack_prompt (neutralised, fitted to n_ctx with the generator's tokenizer) -> generator.generate

Single paths (CLAUDE.md working protocol 6):

* `RAGPipeline.retrieve` is the ONLY retrieval path.
* `pack_prompt` is the ONLY prompt-packing path (context/04 section 6.4); `RAGPipeline.prepare_prompt`, `answer`,
  `answer_mcq_with` and the orchestrator all call it.
* `answer_mcq_with` is the ONLY MCQ answer path. It takes the generator as an argument, so a shared pipeline is
  never mutated and can serve several engines concurrently.

Every collaborator is injected (decision D3), so tests use fakes. `RAGPipeline.from_defaults` does the real
loading through the offline asset manager (manifest rules apply) and degrades to retrieval-only when the GGUF,
llama_cpp or the cross-encoder is unavailable (D4). This module imports no heavy dependency at top level (B1).
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, TypedDict

from harness_lm.config import (
    RERANKER_MODEL,
    RETRIEVAL_MODES,
    GenerationSettings,
    Paths,
    RerankSettings,
    RetrievalSettings,
)
from harness_lm.data import DEMO_DOCUMENTS
from harness_lm.errors import AssetError, ConfigError, ContextOverflowError, GeneratorUnavailableError
from harness_lm.generation import parse_option_letter
from harness_lm.prompts import (
    ABSTAIN_MESSAGE,
    NO_ANSWER_MESSAGE,
    build_freeform_prompt,
    build_mcq_prompt,
    fit_passages_to_budget,
    neutralize_untrusted,
    stops_for,
    truncate_to_tokens,
)
from harness_lm.rerank import rerank
from harness_lm.vector_store import FaissVectorStore, assess_retrieval_confidence

if TYPE_CHECKING:
    from harness_lm.offline_asset_manager import OfflineAssetManager

logger = logging.getLogger(__name__)

__all__ = [
    "DEMO_DOCUMENTS",
    "GeneratorUnavailableError",
    "PreparedPrompt",
    "ProgressFn",
    "RAGAnswer",
    "RAGPipeline",
    "RetrievalResult",
    "answer_mcq_with",
    "pack_prompt",
]

ProgressFn = Callable[[int, int], None]
"""`progress(done, total)` callback forwarded to `encoder.encode` while indexing (context/02 section 10)."""

PromptKind = Literal["freeform", "mcq"]
Options = Sequence[tuple[str, str]] | Sequence[Mapping[str, str]]

_NO_GENERATOR_MESSAGE = (
    "No generator is loaded (GGUF model or llama-cpp-python missing); retrieval-only mode. "
    "Run `python scripts/download_model.py` and install the `llm` extra to enable answers."
)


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
    """Result of `RAGPipeline.answer`; `timings_ms` keys: encode, search, retrieve, rerank, generate, total."""

    text: str
    passages: list[dict]
    confidence: dict
    abstained: bool
    timings_ms: dict[str, float] = field(default_factory=dict)
    prompt_tokens: int | None = None


@dataclass(frozen=True)
class PreparedPrompt:
    """A prompt packed for one generator by `pack_prompt`.

    `passages` are the (neutralised, possibly truncated) passages that are in the prompt, in rank order: source
    `n` of the prompt is `passages[n - 1]`. `prompt_tokens + max_tokens <= generator.n_ctx` always holds.
    """

    prompt: str
    passages: list[str]
    prompt_tokens: int
    max_tokens: int
    stop: tuple[str, ...]
    temperature: float
    query_truncated: bool
    passages_dropped: int
    template: str
    style: str


def _ms(start: float) -> float:
    return (time.perf_counter() - start) * 1000.0


def _option_keys(options: Options) -> str:
    """Option letters in order (`(key, value)` tuples or `{"key", "value"}` dicts), upper-cased."""
    keys = []
    for opt in options:
        key = opt["key"] if isinstance(opt, Mapping) else opt[0]
        keys.append(str(key).strip().upper())
    return "".join(keys)


# ------------------------------------------------------------------------------------------------ packing
def pack_prompt(
    generator: Any,
    query: str,
    passages: Sequence[str],
    *,
    settings: GenerationSettings,
    kind: PromptKind = "freeform",
    options: Options | None = None,
    confident: bool = True,
    max_tokens: int | None = None,
    temperature: float | None = None,
) -> PreparedPrompt:
    """Pack `query` (+ `options` for MCQ) and as many ranked `passages` as fit into `generator`'s context window.

    THE packing path (context/04 section 6.4). Pure apart from `generator.count_tokens` and thread-safe (no shared
    mutable state). The template, MCQ style and MCQ answer budget come from the generator's `template`,
    `mcq_style` and `mcq_max_tokens` attributes (fallback: `settings`); every other number comes from `settings`.

    1. Untrusted text (query, options, passages) is neutralised. Free-form: a query longer than
       `settings.max_query_tokens` keeps its END (`query_truncated=True`). MCQ: question and options are never cut.
    2. `budget = n_ctx - max_tokens - tokens(prompt without passages) - context_safety_margin`; `budget <= 0`
       raises `ContextOverflowError`.
    3. Passages are fitted in rank order to what remains after the context-block overhead (the "Context:" header,
       one `[Document n]` header per passage, the end marker); lower-ranked passages are dropped first.
    4. The final prompt is checked: `count_tokens(prompt) + max_tokens <= n_ctx`, else `ContextOverflowError`.

    `max_tokens` defaults to `settings.max_tokens` (free-form) / the generator's `mcq_max_tokens` (MCQ);
    `temperature` to `settings.temperature` (free-form) / `0.0` (MCQ, greedy).
    """
    if kind not in ("freeform", "mcq"):
        raise ValueError(f"kind must be 'freeform' or 'mcq', got {kind!r}.")
    template = str(getattr(generator, "template", None) or settings.template)
    style = str(getattr(generator, "mcq_style", None) or settings.mcq_style)
    count: Callable[[str], int] = generator.count_tokens
    n_ctx = int(generator.n_ctx)

    if kind == "mcq":
        if not options:
            raise ValueError("pack_prompt(kind='mcq') needs at least one option.")
        mcq_max = getattr(generator, "mcq_max_tokens", None) or settings.mcq_max_tokens
        out_tokens = int(max_tokens if max_tokens is not None else mcq_max)
        temp = float(temperature if temperature is not None else 0.0)
    else:
        out_tokens = int(max_tokens if max_tokens is not None else settings.max_tokens)
        temp = float(temperature if temperature is not None else settings.temperature)
    if out_tokens < 1:
        raise ValueError(f"max_tokens must be >= 1, got {out_tokens}.")

    # 1. query (neutralised before counting: neutralisation can add tokens)
    q = neutralize_untrusted(str(query)).strip()
    query_truncated = False
    if kind == "freeform" and count(q) > settings.max_query_tokens:
        q, query_truncated = truncate_to_tokens(q, count, settings.max_query_tokens, keep="end")

    def render(ps: Sequence[str]) -> str:
        if kind == "mcq":
            assert options is not None
            return build_mcq_prompt(q, options, ps, template=template, style=style)  # type: ignore[arg-type]
        return build_freeform_prompt(q, ps, confident, template=template)

    # 2. scaffold (the prompt without passages)
    scaffold = render(())
    scaffold_tokens = count(scaffold)
    budget = n_ctx - out_tokens - scaffold_tokens - int(settings.context_safety_margin)
    if budget <= 0:
        raise ContextOverflowError(
            f"The {kind} prompt without passages ({scaffold_tokens} tokens) plus max_tokens={out_tokens} and the "
            f"safety margin does not fit n_ctx={n_ctx}.",
            component="pipeline",
            details={
                "kind": kind,
                "n_ctx": n_ctx,
                "max_tokens": out_tokens,
                "scaffold_tokens": scaffold_tokens,
                "context_safety_margin": int(settings.context_safety_margin),
            },
        )

    # 3. passages: neutralised, rank order; header costs measured with the generator's own tokenizer
    cleaned = [neutralize_untrusted(str(p)).strip() for p in passages]
    cleaned = [p for p in cleaned if p]
    fitted: list[str] = []
    if cleaned:
        unit = count("x")
        one = count(render(["x"]))
        block = max(0, one - scaffold_tokens - unit)  # "Context:" + first header + end marker (+ instruction delta)
        per_doc = max(0, count(render(["x", "x"])) - one - unit)  # every further "[Document n]" header

        def cost(text: str) -> int:
            return count(text) + per_doc

        fitted = fit_passages_to_budget(cleaned, cost, budget - block + per_doc)

    # 4. final guard: tokenisation across boundaries may differ from the per-piece counts
    prompt = render(fitted)
    prompt_tokens = count(prompt)
    while fitted and prompt_tokens + out_tokens > n_ctx:
        fitted = fitted[:-1]
        prompt = render(fitted)
        prompt_tokens = count(prompt)
    if prompt_tokens + out_tokens > n_ctx:
        raise ContextOverflowError(
            f"Prompt ({prompt_tokens} tokens) + max_tokens={out_tokens} exceeds n_ctx={n_ctx}.",
            component="pipeline",
            details={"kind": kind, "n_ctx": n_ctx, "max_tokens": out_tokens, "prompt_tokens": prompt_tokens},
        )
    dropped = len(passages) - len(fitted)
    if dropped:
        logger.debug("Context budget kept %d of %d passages.", len(fitted), len(passages))
    return PreparedPrompt(
        prompt=prompt,
        passages=list(fitted),
        prompt_tokens=prompt_tokens,
        max_tokens=out_tokens,
        stop=tuple(stops_for(template, kind, style)),
        temperature=temp,
        query_truncated=query_truncated,
        passages_dropped=dropped,
        template=template,
        style=style,
    )


def answer_mcq_with(
    generator: Any,
    question: str,
    options: Options,
    passages: Sequence[str] = (),
    *,
    settings: GenerationSettings,
    letters: str | None = None,
) -> tuple[str | None, str]:
    """Answer one multiple-choice question with `generator`; returns `(parsed letter or None, raw output)`.

    `pack_prompt(kind="mcq")` -> `generator.generate` (greedy `temperature=0.0`, `stops_for(template, "mcq",
    style)`, the generator's `mcq_max_tokens`) -> `parse_option_letter(raw, options, letters or the option keys,
    style)`. `passages=()` is the closed-book variant. `ContextOverflowError` propagates (the evaluator records it
    as a context overflow); `GeneratorUnavailableError` when `generator` is None.
    """
    if generator is None:
        raise GeneratorUnavailableError(_NO_GENERATOR_MESSAGE, component="pipeline")
    prepared = pack_prompt(generator, question, passages, settings=settings, kind="mcq", options=options)
    raw = str(
        generator.generate(
            prepared.prompt,
            max_tokens=prepared.max_tokens,
            temperature=prepared.temperature,
            stop=list(prepared.stop),
        )
    )
    allowed = letters if letters else _option_keys(options)
    return parse_option_letter(raw, options, allowed, prepared.style), raw  # type: ignore[arg-type]


# ------------------------------------------------------------------------------------------------ pipeline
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
        self,
        documents: Sequence[str],
        index_dir: str | Path | None = None,
        force_rebuild: bool = False,
        *,
        progress: ProgressFn | None = None,
    ) -> bool:
        """Index `documents` (reusing a matching cache in `index_dir`); returns True if loaded from cache.

        With `index_dir=None` the index is built in memory and nothing is written to disk. `progress(done, total)`
        is forwarded to `encoder.encode(texts, progress=progress)` only when given, so encoders without a
        `progress` parameter keep working.
        """
        docs = [str(d) for d in documents]
        if not docs:
            raise ValueError("Cannot index an empty corpus.")
        s = self.settings
        encoder = self.encoder
        encode_fn: Callable[[list[str]], Any]
        if progress is None:
            encode_fn = encoder.encode
        else:

            def encode_fn(texts: list[str]) -> Any:
                return encoder.encode(texts, progress=progress)

        store, from_cache = FaissVectorStore.load_or_build(
            docs,
            encode_fn,
            index_dir=index_dir,
            index_type=s.index_type,
            model_signature=str(getattr(encoder, "signature", "")),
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
        """Retrieve (and optionally re-rank); returns `(results, retrieve_ms, rerank_ms)` (kept for the CLI)."""
        results, timings = self._retrieve_split(query, top_k, mode, use_reranker)
        return results, timings["retrieve"], timings["rerank"]

    def _retrieve_split(
        self, query: str, top_k: int | None, mode: str | None, use_reranker: bool | None
    ) -> tuple[list[dict], dict[str, float]]:
        """Retrieve (and optionally re-rank); returns `(results, {"encode","search","retrieve","rerank"} ms)`."""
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
        encode_ms = _ms(start)
        start = time.perf_counter()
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
        search_ms = _ms(start)

        rerank_ms = 0.0
        if do_rerank and results:
            start = time.perf_counter()
            assert self.reranker is not None
            scores = self.reranker.score(query, [r["text"] for r in results])
            results = rerank(results, scores, keep)
            rerank_ms = _ms(start)
        timings = {
            "encode": encode_ms,
            "search": search_ms,
            "retrieve": encode_ms + search_ms,
            "rerank": rerank_ms,
        }
        return results[:keep], timings

    def retrieve(
        self, query: str, top_k: int | None = None, mode: str | None = None, use_reranker: bool | None = None
    ) -> list[dict]:
        """Retrieve passages for `query` (the ONLY retrieval path).

        `mode` defaults to `settings.mode`; `"bm25"` never calls the encoder. `use_reranker=None` re-ranks iff a
        reranker is set. Without re-ranking at most `top_k` (default `settings.top_k`) results are returned. With
        re-ranking, `max(rerank_settings.candidates, keep)` candidates are retrieved, scored by the reranker and
        the best `keep` are returned, where `keep = top_k` if given, else `rerank_settings.keep`; each re-ranked
        result carries `"rerank_score"`.
        """
        results, _ = self._retrieve_split(query, top_k, mode, use_reranker)
        return results

    def check_confidence(
        self,
        results: Sequence[dict],
        query: str,
        *,
        min_semantic_score: float | None = None,
        min_bm25_score: float | None = None,
        min_term_coverage: float | None = None,
    ) -> dict:
        """Apply the abstention rule (context/04 section 4) with `settings` defaults or explicit thresholds."""
        return assess_retrieval_confidence(
            results,
            query,
            min_semantic_score=self.settings.min_semantic_confidence
            if min_semantic_score is None
            else min_semantic_score,
            min_bm25_score=self.settings.min_bm25_confidence if min_bm25_score is None else min_bm25_score,
            min_term_coverage=self.settings.min_term_coverage if min_term_coverage is None else min_term_coverage,
            bm25=self.store.bm25 if self.store is not None else None,
        )

    # ---------------------------------------------------------------- generation
    def _require_generator(self, generator: Any = None) -> Any:
        chosen = generator if generator is not None else self.generator
        if chosen is None:
            raise GeneratorUnavailableError(_NO_GENERATOR_MESSAGE, component="pipeline")
        return chosen

    def prepare_prompt(
        self,
        query: str,
        passages: Sequence[str],
        *,
        kind: PromptKind = "freeform",
        options: Options | None = None,
        confident: bool = True,
        generator: Any = None,
        settings: GenerationSettings | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> PreparedPrompt:
        """`pack_prompt` with `generator or self.generator` and `settings or self.generation_settings`.

        Raises `GeneratorUnavailableError` when neither generator is set. Never mutates the pipeline.
        """
        return pack_prompt(
            self._require_generator(generator),
            query,
            passages,
            settings=settings or self.generation_settings,
            kind=kind,
            options=options,
            confident=confident,
            max_tokens=max_tokens,
            temperature=temperature,
        )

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
        generator. Otherwise the generator is called once with the packed prompt, the template's free-form stops
        and the free-form temperature; a whitespace-only completion becomes `NO_ANSWER_MESSAGE` (any other output
        is returned as generated, without surrounding whitespace).
        """
        generator = self._require_generator()
        total_start = time.perf_counter()
        results, timings = self._retrieve_split(query, top_k, mode, use_reranker)
        confidence = self.check_confidence(results, query)

        if not confidence["confident"] and abstain_on_low_confidence:
            timings.update(generate=0.0, total=_ms(total_start))
            return RAGAnswer(
                text=ABSTAIN_MESSAGE, passages=results, confidence=confidence, abstained=True, timings_ms=timings
            )

        start = time.perf_counter()
        prepared = self.prepare_prompt(
            query,
            [r["text"] for r in results],
            kind="freeform",
            confident=bool(confidence["confident"]),
            generator=generator,
        )
        raw = generator.generate(
            prepared.prompt,
            max_tokens=prepared.max_tokens,
            temperature=prepared.temperature,
            stop=list(prepared.stop),
        )
        timings.update(generate=_ms(start), total=_ms(total_start))
        return RAGAnswer(
            text=str(raw).strip() or NO_ANSWER_MESSAGE,
            passages=results,
            confidence=confidence,
            abstained=False,
            timings_ms=timings,
            prompt_tokens=prepared.prompt_tokens,
        )

    def answer_mcq(
        self,
        question: str,
        options: Options,
        passages: Sequence[str] = (),
        *,
        generator: Any = None,
        settings: GenerationSettings | None = None,
        letters: str | None = None,
    ) -> tuple[str | None, str]:
        """`answer_mcq_with(generator or self.generator, ..., settings or self.generation_settings, letters)`.

        Returns `(parsed letter or None, raw model output)`; `passages=()` is the closed-book variant. Never mutates
        the pipeline, so one shared pipeline can serve several engines concurrently.
        """
        return answer_mcq_with(
            self._require_generator(generator),
            question,
            options,
            passages,
            settings=settings or self.generation_settings,
            letters=letters,
        )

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
        assets: OfflineAssetManager | None = None,
        model: str | None = None,
    ) -> RAGPipeline:
        """Load the encoder, and optionally the LLM and the cross-encoder, through the offline asset manager.

        * Encoder: `assets.load_encoder(variant_key)` (verified against `models/manifest.json` when present).
          `variant_key` None = the configured default (falling back to the next usable one); an unknown key raises
          `ValueError`, a missing / refused encoder `AssetError` (a `FileNotFoundError`).
        * Generator: `generation_settings.model_path` set -> that GGUF (verified by the asset manager's verifier,
          loaded with those settings); otherwise `assets.load_llm(model)` (installed + verified models only).
          Any failure -> logged warning naming the reason, generator None (retrieval-only, D4).
        * Reranker: `assets.reranker_dir()` (verified local copy) when it exists, else the HF-cache model; a refused
          copy or a load failure -> logged warning, reranker None.

        Retrieval / rerank / generation settings default to the edge config's (`assets.config`).
        """
        if assets is None:
            from harness_lm.offline_asset_manager import OfflineAssetManager

            assets = OfflineAssetManager(paths=paths)
        paths = paths or assets.paths
        cfg = assets.config
        settings = settings or cfg.retrieval_settings()
        rerank_settings = cfg.rerank_settings()

        if variant_key is not None and variant_key not in cfg.retriever.encoders:
            raise ValueError(
                f"Unknown encoder variant {variant_key!r}; expected one of {sorted(cfg.retriever.encoders)}."
            )
        encoder = assets.load_encoder(variant_key, workers=settings.encode_workers)

        reranker = cls._load_reranker(assets, paths) if load_reranker else None

        generator = None
        if load_generator:
            generator, loaded_settings = cls._load_generator(assets, paths, generation_settings, model)
            if generation_settings is None:
                generation_settings = loaded_settings

        return cls(
            encoder,
            settings,
            reranker=reranker,
            rerank_settings=rerank_settings,
            generator=generator,
            generation_settings=generation_settings,
        )

    @staticmethod
    def _load_reranker(assets: OfflineAssetManager, paths: Paths) -> Any:
        """Verified local cross-encoder copy, else the HF-cache model; None (+ warning) when unavailable."""
        local_dir = assets.config.resolve(assets.config.retriever.reranker.local_dir, paths)
        verified = assets.reranker_dir()
        if verified is None and local_dir.is_dir() and any(p.is_file() for p in local_dir.rglob("*")):
            logger.warning("Cross-encoder copy at %s was refused by the manifest; re-ranking disabled.", local_dir)
            return None
        from harness_lm.rerank import CrossEncoderReranker

        try:
            return CrossEncoderReranker(verified if verified is not None else RERANKER_MODEL, paths=paths)
        except Exception as exc:  # optional component: never disable retrieval
            logger.warning("Cross-encoder re-ranker unavailable (%s); re-ranking disabled.", exc)
            return None

    @staticmethod
    def _load_generator(
        assets: OfflineAssetManager,
        paths: Paths,
        generation_settings: GenerationSettings | None,
        model: str | None,
    ) -> tuple[Any, GenerationSettings | None]:
        """`(engine or None, the loaded model's settings or None)`; every failure is a logged warning."""
        explicit = generation_settings.model_path if generation_settings is not None else None
        try:
            if explicit is not None:
                assert generation_settings is not None
                path = generation_settings.resolved_model_path(paths)
                assets.verifier.require(path, asset_id=f"llm:{model or 'custom'}")
                from harness_lm.edge_llm_engine import LlamaCppGenerator

                return LlamaCppGenerator(generation_settings, paths=paths), generation_settings
            engine = assets.load_llm(model)
            if engine is None:
                reason = getattr(assets, "llm_reason", "") or "no usable model"
                logger.warning("Generator unavailable (%s); running retrieval-only.", reason)
                return None, None
            return engine, assets.config.generation_settings(engine.model_id, paths)
        except (AssetError, ConfigError, FileNotFoundError, GeneratorUnavailableError) as exc:
            logger.warning("Generator unavailable (%s); running retrieval-only.", exc)
            return None, None
