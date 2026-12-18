"""HybridRetriever: per-(corpus, encoder, index type) `RAGPipeline`s behind one service object (context/02 section 16).

* Every pipeline is built through `RAGPipeline.index_corpus` (-> `FaissVectorStore.load_or_build`) into
  `Paths.index_dir(ui.index_name(corpus, encoder, index_type))`; a matching cache is loaded, a stale / corrupt one is
  rebuilt (never a permanent error, decision D8).
* Locking: `self._lock` only guards the bookkeeping dicts and is never held while loading a corpus, an encoder or
  an index. Each pipeline key has its own build lock, so 8 threads asking for the same corpus trigger exactly one
  build while other keys build concurrently. One encoder per encoder key is shared by every corpus; it has no
  whole-call lock (02 section 10), so a 1-row query encode runs while a 10k-row index build is in progress.
* Retrieval goes through the pipeline's ONLY retrieval path; confidence uses the calibrated thresholds of the
  (encoder, effective corpus) pair (`EdgeConfig.retriever.thresholds_for`, 04 section 4.1).
* Custom corpora are registered in-process (`register_custom_corpus`) and kept in an LRU of
  `CUSTOM_CORPUS_CACHE_SIZE`; the least recently used one is dropped (registration + in-memory pipelines; its
  on-disk cache stays) when a fifth is registered.
"""

from __future__ import annotations

import dataclasses
import logging
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from types import TracebackType
from typing import TYPE_CHECKING, Any

from harness_lm.config import CUSTOM_CORPUS_CACHE_SIZE, INDEX_TYPES, RerankSettings, RetrievalSettings
from harness_lm.contracts import (
    Confidence,
    Passage,
    RetrievalTimings,
    RetrieveRequest,
    RetrieveResponse,
)
from harness_lm.corpora import CorpusInfo, is_custom_key, load_corpus
from harness_lm.errors import ConfigError, CorpusUnavailableError, ErrorCode, HarnessError
from harness_lm.pipeline import ProgressFn, RAGPipeline
from harness_lm.ui import index_name

if TYPE_CHECKING:
    from harness_lm.offline_asset_manager import OfflineAssetManager

__all__ = ["RERANKER_UNAVAILABLE_WARNING", "HybridRetriever", "IndexBuildReport", "uncalibrated_warning"]

logger = logging.getLogger(__name__)

RERANKER_UNAVAILABLE_WARNING = "reranker unavailable: returning un-reranked results"
PipelineKey = tuple[str, str, str]  # (effective corpus key, encoder key, index type)


def uncalibrated_warning(encoder: str, corpus: str) -> str:
    """The warning every surface shows for a pair without calibrated thresholds (04 section 4.1)."""
    return (
        f"uncalibrated confidence thresholds for {encoder}/{corpus} (global defaults in use; run "
        f"python scripts/calibrate_confidence.py --encoder {encoder} --corpus {corpus})"
    )


@dataclass(frozen=True)
class IndexBuildReport:
    """What `build_index` did for one (corpus, encoder, index type)."""

    corpus: str
    encoder: str
    index_type: str
    num_documents: int
    loaded_from_cache: bool
    seconds: float
    index_dir: str
    fallback: bool
    warning: str | None


@dataclass
class _Entry:
    pipeline: RAGPipeline
    info: CorpusInfo
    loaded_from_cache: bool
    seconds: float
    index_dir: str
    cold: bool = True  # True until the first retrieve on this index


def _key_str(key: PipelineKey) -> str:
    return "/".join(key)


class HybridRetriever:
    """Index cache + retrieval service over `RAGPipeline` (see the module docstring for the locking model)."""

    def __init__(
        self,
        assets: OfflineAssetManager,
        *,
        settings: RetrievalSettings | None = None,
        rerank_settings: RerankSettings | None = None,
        reranker: Any = None,
        encoder_factory: Callable[[str], Any] | None = None,
    ) -> None:
        self.assets = assets
        self.paths = assets.paths
        self.settings = settings or assets.config.retrieval_settings()
        self.rerank_settings = rerank_settings or assets.config.rerank_settings()
        self.reranker = reranker
        self._custom_factory = encoder_factory is not None
        self._encoder_factory: Callable[[str], Any] = encoder_factory or self._load_encoder
        self._lock = threading.Lock()
        self._entries: dict[PipelineKey, _Entry] = {}
        self._build_locks: dict[PipelineKey, threading.Lock] = {}
        self._building: dict[PipelineKey, int] = {}
        self._encoders: dict[str, Any] = {}
        self._encoder_locks: dict[str, threading.Lock] = {}
        self._corpora: dict[str, CorpusInfo] = {}
        self._corpus_locks: dict[str, threading.Lock] = {}
        self._custom: OrderedDict[str, CorpusInfo] = OrderedDict()
        self._closed = False

    # ------------------------------------------------------------------------------------------ helpers
    def _load_encoder(self, key: str) -> Any:
        return self.assets.load_encoder(key, workers=self.settings.encode_workers)

    def _named_lock(self, table: dict, name: Any) -> threading.Lock:
        with self._lock:
            lock = table.get(name)
            if lock is None:
                lock = table[name] = threading.Lock()
            return lock

    def _resolve_encoder_key(self, encoder: str | None) -> str:
        encoders = self.assets.config.retriever.encoders
        if encoder is None:
            if self._custom_factory:
                return self.assets.config.retriever.default_encoder
            return self.assets.encoder_variant(None).key  # default, or the next usable encoder (logged)
        if encoder not in encoders:
            raise ConfigError(
                f"Unknown encoder {encoder!r}; configured: {sorted(encoders)}.",
                component="hybrid_retriever",
                details={"errors": [{"loc": "encoder", "msg": f"unknown encoder {encoder!r}"}]},
            )
        return encoder

    def _resolve_index_type(self, index_type: str | None) -> str:
        value = index_type or self.settings.index_type
        if value not in INDEX_TYPES:
            raise ConfigError(
                f"Unknown index type {value!r}; expected one of {list(INDEX_TYPES)}.",
                component="hybrid_retriever",
                details={"errors": [{"loc": "index_type", "msg": f"unknown index type {value!r}"}]},
            )
        return value

    def _encoder(self, key: str) -> Any:
        with self._lock:
            enc = self._encoders.get(key)
        if enc is not None:
            return enc
        with self._named_lock(self._encoder_locks, key):
            with self._lock:
                enc = self._encoders.get(key)
            if enc is None:
                enc = self._encoder_factory(key)
                with self._lock:
                    self._encoders[key] = enc
            return enc

    def _corpus(self, requested: str | None, *, reload: bool = False) -> CorpusInfo:
        key = requested if requested is not None else self.assets.config.retriever.default_corpus
        if is_custom_key(key):
            with self._lock:
                info = self._custom.get(key)
                if info is not None:
                    self._custom.move_to_end(key)
            if info is None:
                raise CorpusUnavailableError(
                    f"Custom corpus {key!r} is not registered in this process (custom corpora are registered by the "
                    f"CLI or the app, never by a request).",
                    component="hybrid_retriever",
                    details={"corpus": key},
                )
            return info
        with self._lock:
            info = self._corpora.get(key)
        if info is not None and not reload:
            return info
        with self._named_lock(self._corpus_locks, key):
            with self._lock:
                info = self._corpora.get(key)
            if info is None or reload:
                info = load_corpus(key, self.paths)
                with self._lock:
                    self._corpora[key] = info
            return info

    # ------------------------------------------------------------------------------------------ public API
    def register_custom_corpus(self, info: CorpusInfo) -> str:
        """Register a `corpora.load_custom_corpus` result; returns its key. Evicts the LRU custom corpus (and its
        in-memory pipelines; the on-disk cache stays) beyond `CUSTOM_CORPUS_CACHE_SIZE`."""
        if not is_custom_key(info.key):
            raise ValueError(f"not a custom corpus key: {info.key!r}")
        with self._lock:
            self._custom[info.key] = info
            self._custom.move_to_end(info.key)
            while len(self._custom) > CUSTOM_CORPUS_CACHE_SIZE:
                evicted, _ = self._custom.popitem(last=False)
                for pkey in [k for k in self._entries if k[0] == evicted]:
                    del self._entries[pkey]
                logger.info("Custom corpus %s dropped from the in-memory LRU.", evicted)
        return info.key

    def building_indexes(self) -> list[str]:
        """`"<corpus>/<encoder>/<type>"` of every index that is being built right now (sorted)."""
        with self._lock:
            return sorted(_key_str(k) for k, n in self._building.items() if n > 0)

    def loaded_indexes(self) -> dict[str, int]:
        """`"<corpus>/<encoder>/<type>"` -> number of documents, for every index held in memory."""
        with self._lock:
            return {_key_str(k): len(e.pipeline.corpus) for k, e in sorted(self._entries.items())}

    def _entry_for(
        self,
        corpus: str | None,
        encoder: str | None,
        index_type: str | None,
        *,
        progress: ProgressFn | None,
        rebuild: bool,
    ) -> tuple[PipelineKey, _Entry, CorpusInfo]:
        if self._closed:
            raise RuntimeError("HybridRetriever is closed.")
        info = self._corpus(corpus, reload=rebuild)
        enc_key = self._resolve_encoder_key(encoder)
        itype = self._resolve_index_type(index_type)
        pkey: PipelineKey = (info.key, enc_key, itype)
        with self._lock:
            entry = self._entries.get(pkey)
        if entry is not None and not rebuild:
            return pkey, entry, info
        with self._named_lock(self._build_locks, pkey):
            with self._lock:
                entry = self._entries.get(pkey)
            if entry is not None and not rebuild:  # built by another thread while we waited
                return pkey, entry, info
            with self._lock:
                self._building[pkey] = self._building.get(pkey, 0) + 1
            try:
                entry = self._build(pkey, info, progress=progress, rebuild=rebuild)
            finally:
                with self._lock:
                    self._building[pkey] -= 1
                    if not self._building[pkey]:
                        del self._building[pkey]
            with self._lock:
                if is_custom_key(info.key) and info.key not in self._custom:
                    logger.info("Custom corpus %s was evicted during its build; not cached in memory.", info.key)
                else:
                    self._entries[pkey] = entry
            return pkey, entry, info

    def _build(self, pkey: PipelineKey, info: CorpusInfo, *, progress: ProgressFn | None, rebuild: bool) -> _Entry:
        corpus_key, enc_key, itype = pkey
        index_dir = self.paths.index_dir(index_name(corpus_key, enc_key, itype))
        t0 = time.perf_counter()
        try:
            encoder = self._encoder(enc_key)
            pipeline = RAGPipeline(
                encoder,
                dataclasses.replace(self.settings, index_type=itype),
                reranker=self.reranker,
                rerank_settings=self.rerank_settings,
            )
            from_cache = pipeline.index_corpus(info.documents, index_dir, force_rebuild=rebuild, progress=progress)
        except HarnessError:
            raise
        except Exception as exc:
            raise HarnessError(
                f"Building the index {_key_str(pkey)} failed: {exc}",
                code=ErrorCode.INDEX_BUILD_FAILED,
                component="hybrid_retriever",
                details={"index": _key_str(pkey)},
            ) from exc
        n = len(pipeline.corpus)
        if from_cache and progress is not None:
            progress(n, n)  # a cache load completes the progress bar too
        seconds = time.perf_counter() - t0
        logger.info(
            "Index %s: %d documents %s in %.1f s.", _key_str(pkey), n, "loaded" if from_cache else "built", seconds
        )
        try:
            rel_dir = self.paths.relative(index_dir)
        except ValueError:
            rel_dir = index_dir.as_posix()
        return _Entry(pipeline=pipeline, info=info, loaded_from_cache=from_cache, seconds=seconds, index_dir=rel_dir)

    def pipeline_for(
        self,
        corpus: str | None = None,
        encoder: str | None = None,
        index_type: str | None = None,
        *,
        progress: ProgressFn | None = None,
        rebuild: bool = False,
    ) -> tuple[RAGPipeline, CorpusInfo]:
        """The (cached) pipeline of a corpus / encoder / index type and the corpus it indexes.

        `corpus` None -> `assets.config.retriever.default_corpus`; registry keys or registered custom keys only.
        `progress(done, total)` is forwarded to the encoder during a build (and called once with `(n, n)` after a
        cache load). `rebuild=True` reloads the corpus and re-encodes it, ignoring any cache.
        """
        _, entry, info = self._entry_for(corpus, encoder, index_type, progress=progress, rebuild=rebuild)
        return entry.pipeline, info

    def build_index(
        self,
        corpus: str | None = None,
        encoder: str | None = None,
        index_type: str | None = None,
        *,
        progress: ProgressFn | None = None,
        rebuild: bool = False,
    ) -> IndexBuildReport:
        """Build (or load) an index now; reports what happened when the index was built or loaded."""
        pkey, entry, info = self._entry_for(corpus, encoder, index_type, progress=progress, rebuild=rebuild)
        return IndexBuildReport(
            corpus=pkey[0],
            encoder=pkey[1],
            index_type=pkey[2],
            num_documents=len(entry.pipeline.corpus),
            loaded_from_cache=entry.loaded_from_cache,
            seconds=round(entry.seconds, 3),
            index_dir=entry.index_dir,
            fallback=info.fallback,
            warning=info.warning,
        )

    def retrieve(self, request: RetrieveRequest) -> RetrieveResponse:
        """Retrieve passages for a validated request (index built or loaded on first use)."""
        t0 = time.perf_counter()
        pkey, entry, info = self._entry_for(
            request.corpus, request.encoder, request.index_type, progress=None, rebuild=False
        )
        corpus_key, enc_key, itype = pkey
        pipeline = entry.pipeline
        warnings: list[str] = []
        if info.warning:
            warnings.append(info.warning)
        thresholds = self.assets.config.retriever.thresholds_for(enc_key, corpus_key)
        if f"{enc_key}/{corpus_key}" not in self.assets.config.retriever.confidence:
            warnings.append(uncalibrated_warning(enc_key, corpus_key))
        use_reranker = bool(request.use_reranker)
        if use_reranker and pipeline.reranker is None:
            warnings.append(RERANKER_UNAVAILABLE_WARNING)
            use_reranker = False
        mode = request.mode or self.settings.mode

        # the pipeline's single retrieval path, with its encode / search / rerank split
        results, timings = pipeline._retrieve_split(request.query, request.top_k, mode, use_reranker)
        conf = pipeline.check_confidence(
            results,
            request.query,
            min_semantic_score=thresholds.min_semantic,
            min_bm25_score=thresholds.min_bm25,
            min_term_coverage=thresholds.min_coverage,
        )
        with self._lock:
            cold = entry.cold
            entry.cold = False
        passages = [
            Passage(
                rank=rank,
                doc_id=int(r["index"]),
                text=str(r["text"]),
                score=float(r["score"]),
                semantic_score=float(r.get("semantic_score", 0.0)),
                bm25_score=float(r.get("bm25_score", 0.0)),
                rerank_score=float(r["rerank_score"]) if "rerank_score" in r else None,
                retrieval_mode=str(r.get("retrieval_mode", mode)),
            )
            for rank, r in enumerate(results, start=1)
        ]
        return RetrieveResponse(
            query=request.query,
            corpus=corpus_key,
            corpus_label=info.label,
            corpus_fallback=info.fallback,
            encoder=enc_key,
            index_type=itype,
            mode=mode,
            num_documents=len(pipeline.corpus),
            loaded_from_cache=entry.loaded_from_cache,
            cold=cold,
            passages=passages,
            confidence=Confidence(
                confident=bool(conf["confident"]),
                max_semantic_score=float(conf["max_semantic_score"]),
                max_bm25_score=float(conf["max_bm25_score"]),
                query_term_coverage=float(conf["query_term_coverage"]),
                reason=str(conf["reason"]),
            ),
            timings=RetrievalTimings(
                encode_ms=timings["encode"],
                search_ms=timings["search"],
                rerank_ms=timings["rerank"],
                total_ms=(time.perf_counter() - t0) * 1000.0,
            ),
            warnings=warnings,
        )

    def close(self) -> None:
        """Drop every pipeline and close the encoders this retriever created (idempotent)."""
        with self._lock:
            self._closed = True
            encoders = list(self._encoders.values())
            self._encoders.clear()
            self._entries.clear()
            self._corpora.clear()
            self._custom.clear()
        for enc in encoders:
            close = getattr(enc, "close", None)
            if callable(close):
                close()

    def __enter__(self) -> HybridRetriever:
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        self.close()
