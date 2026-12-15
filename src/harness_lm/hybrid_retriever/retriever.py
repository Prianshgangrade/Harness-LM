"""Typed HybridRetriever integrating ONNX MiniLM, FAISS HNSW/Flat, Okapi BM25 RRF, and local Reranker."""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from pathlib import Path

from typing_extensions import Self

from harness_lm.contracts import (
    ConfidenceAssessment,
    EdgeError,
    EdgeRuntimeError,
    ErrorCode,
    IndexType,
    RetrievalTimings,
    RetrievedPassage,
    RetrieveRequest,
    RetrieveResponse,
)
from harness_lm.hybrid_retriever.corpus import load_corpus_documents
from harness_lm.hybrid_retriever.encoder import OnnxTextEncoder
from harness_lm.hybrid_retriever.reranker import LocalCrossEncoderReranker
from harness_lm.offline_asset_manager import OfflineAssetManager, compute_sha256
from harness_lm.vector_store import FaissVectorStore, assess_retrieval_confidence

logger = logging.getLogger(__name__)


class HybridRetriever:
    """Offline hybrid semantic + BM25 retriever strictly typed to RetrieveResponse."""

    def __init__(
        self,
        asset_manager: OfflineAssetManager,
        preload_corpora: Sequence[str] = (),
        strict_cache: bool = True,
    ) -> None:
        self.asset_manager = asset_manager
        self.strict_cache = strict_cache
        self._encoders: dict[str, OnnxTextEncoder] = {}
        self._onnx_hashes: dict[str, str] = {}
        self._stores: dict[tuple[str, str, IndexType, str], tuple[FaissVectorStore, bool]] = {}
        self._reranker: LocalCrossEncoderReranker | None = None

        # Warm default encoder immediately cleanly without loading torch.
        self._get_encoder(asset_manager.config.retriever.default_variant)
        for corpus_id in preload_corpora:
            self.get_or_build_store(
                corpus_id=corpus_id,
                variant=asset_manager.config.retriever.default_variant,
                index_type=asset_manager.config.retriever.default_index_type,
            )

    def _get_encoder(self, variant: str) -> OnnxTextEncoder:
        if variant not in self._encoders:
            onnx_path, tok_path = self.asset_manager.resolve_retriever_paths(variant)
            self._onnx_hashes[variant] = compute_sha256(onnx_path)
            ret_cfg = self.asset_manager.config.retriever
            self._encoders[variant] = OnnxTextEncoder(
                onnx_path=onnx_path,
                tokenizer_json=tok_path,
                max_length=ret_cfg.max_length,
                batch_size=ret_cfg.batch_size,
                providers=ret_cfg.onnx_providers,
                intra_op_threads=self.asset_manager.hardware.recommended_n_threads,
            )
        return self._encoders[variant]

    def get_store_counts(self) -> dict[str, int]:
        """Return `{corpus_key: ntotal}` for loaded FAISS indexes."""
        return {
            f"{corpus_id}:{variant}:{idx_type}": int(store.index.ntotal)
            for (corpus_id, variant, idx_type, _), (store, _) in self._stores.items()
            if store.index is not None
        }

    def get_or_build_store(
        self,
        corpus_id: str,
        variant: str,
        index_type: IndexType,
        documents_override: Sequence[str] | None = None,
        force_rebuild: bool = False,
        index_dir_override: Path | None = None,
    ) -> tuple[FaissVectorStore, bool]:
        """Load persisted SHA-256 validated index or build & save deterministically."""
        encoder = self._get_encoder(variant)
        onnx_sha = self._onnx_hashes[variant]
        index_dir = index_dir_override or self.asset_manager.resolve_index_dir(
            corpus_id=corpus_id,
            variant=variant,
            index_type=index_type,
        )
        cache_key = (corpus_id, variant, index_type, str(index_dir))
        if not force_rebuild and cache_key in self._stores:
            cached_store, _ = self._stores[cache_key]
            if documents_override is None:
                return cached_store, True
            docs_override = list(documents_override)
            if cached_store.matches(docs_override, model_signature=onnx_sha, index_type=index_type):
                return cached_store, True
            docs = docs_override
        else:
            docs = (
                list(documents_override)
                if documents_override is not None
                else load_corpus_documents(corpus_id, self.asset_manager.project_root, compact_medqa=True)
            )

        if not force_rebuild and (index_dir / FaissVectorStore.INDEX_FILENAME).exists():
            try:
                loaded_store = FaissVectorStore.load(index_dir)
                if not loaded_store.matches(docs, model_signature=onnx_sha, index_type=index_type):
                    if self.strict_cache:
                        raise EdgeRuntimeError(
                            EdgeError(
                                code=ErrorCode.INDEX_CORRUPTED,
                                component="hybrid-retriever",
                                message=(
                                    f"Cached index at '{index_dir}' failed ONNX SHA-256 or corpus_hash check."
                                ),
                                recoverable=True,
                                details={"index_dir": str(index_dir), "expected_sha256": onnx_sha},
                            )
                        )
                else:
                    self._stores[cache_key] = (loaded_store, True)
                    return loaded_store, True
            except EdgeRuntimeError:
                raise
            except (OSError, KeyError, ValueError, RuntimeError, TypeError) as exc:
                if self.strict_cache:
                    raise EdgeRuntimeError(
                        EdgeError(
                            code=ErrorCode.INDEX_CORRUPTED,
                            component="hybrid-retriever",
                            message=f"Corrupted persisted FAISS index in '{index_dir}': {exc}",
                            recoverable=True,
                            details={"index_dir": str(index_dir)},
                        )
                    ) from exc

        embeddings = encoder.encode(docs)
        built_store = FaissVectorStore(index_type=index_type).build(docs, embeddings, model_signature=onnx_sha)
        built_store.save(index_dir)
        self._stores[cache_key] = (built_store, True)
        return built_store, False

    def _get_reranker(self) -> LocalCrossEncoderReranker:
        if self._reranker is None:
            rerank_cfg = self.asset_manager.config.retriever.reranker
            try:
                resolved_dir = self.asset_manager.resolve_reranker_dir()
            except EdgeRuntimeError:
                resolved_dir = self.asset_manager.config.resolve_path(
                    rerank_cfg.local_dir,
                    self.asset_manager.project_root,
                )
            self._reranker = LocalCrossEncoderReranker(local_dir=resolved_dir, device=rerank_cfg.device)
        return self._reranker

    def retrieve(
        self,
        request: RetrieveRequest,
        documents_override: Sequence[str] | None = None,
        index_dir_override: Path | None = None,
    ) -> RetrieveResponse:
        """Execute hybrid/semantic/bm25 retrieval and return strictly validated RetrieveResponse."""
        clean_query = request.query.strip()
        if not clean_query:
            raise EdgeRuntimeError(
                EdgeError(
                    code=ErrorCode.VALIDATION_ERROR,
                    component="hybrid-retriever",
                    message="Query cannot be empty or whitespace.",
                )
            )

        t_total_start = time.perf_counter()
        store, loaded_from_cache = self.get_or_build_store(
            corpus_id=request.corpus_id,
            variant=request.retriever_variant,
            index_type=request.index_type,
            documents_override=documents_override,
            index_dir_override=index_dir_override,
        )

        encoder = self._get_encoder(request.retriever_variant)
        t_enc = time.perf_counter()
        query_emb = None if request.mode == "bm25" else encoder.encode([clean_query])
        encode_ms = (time.perf_counter() - t_enc) * 1000.0 if query_emb is not None else 0.0

        t_search = time.perf_counter()
        raw_hits = store.search(
            query_embedding=query_emb,
            top_k=request.top_k,
            query_text=clean_query,
            mode=request.mode,
            rrf_k=request.rrf_k,
            semantic_weight=request.semantic_weight,
            lexical_weight=request.lexical_weight,
        )
        search_ms = (time.perf_counter() - t_search) * 1000.0

        rerank_ms = 0.0
        ordered_hits = list(raw_hits)
        if request.use_reranker and ordered_hits:
            t_rerank = time.perf_counter()
            reranker = self._get_reranker()
            scores = reranker.score_pairs(clean_query, [item["text"] for item in ordered_hits])
            for item, r_score in zip(ordered_hits, scores):
                item["rerank_score"] = r_score
            ordered_hits.sort(key=lambda item: float(item.get("rerank_score", 0.0)), reverse=True)
            ordered_hits = ordered_hits[: request.reranker_top_n]
            rerank_ms = (time.perf_counter() - t_rerank) * 1000.0

        passages = [
            RetrievedPassage(
                doc_id=int(item["index"]),
                rank=rank,
                text=str(item["text"]),
                score=float(item["score"]),
                semantic_score=float(item["semantic_score"]),
                bm25_score=float(item["bm25_score"]),
                rerank_score=float(item["rerank_score"]) if "rerank_score" in item else None,
                retrieval_mode=request.mode,
            )
            for rank, item in enumerate(ordered_hits, 1)
        ]

        raw_conf = assess_retrieval_confidence(ordered_hits, min_semantic_score=request.min_semantic_confidence)
        confidence = ConfidenceAssessment(
            confident=bool(raw_conf["confident"]),
            max_semantic_score=float(raw_conf["max_semantic_score"]),
            max_bm25_score=float(raw_conf["max_bm25_score"]),
            threshold_used=request.min_semantic_confidence,
            reason=str(raw_conf["reason"]),
        )
        total_ms = (time.perf_counter() - t_total_start) * 1000.0

        return RetrieveResponse(
            query=clean_query,
            corpus_id=request.corpus_id,
            retriever_variant=request.retriever_variant,
            index_type=request.index_type,
            index_loaded_from_cache=loaded_from_cache,
            total_indexed_docs=len(store.documents),
            results=passages,
            confidence=confidence,
            timings=RetrievalTimings(
                encode_ms=round(encode_ms, 3),
                search_ms=round(search_ms, 3),
                rerank_ms=round(rerank_ms, 3),
                total_ms=round(total_ms, 3),
            ),
        )

    def close(self) -> None:
        """Explicitly release ONNX encoder sessions, optional reranker, and store refs."""
        for enc in self._encoders.values():
            enc.close()
        self._encoders.clear()
        self._stores.clear()
        if self._reranker is not None:
            self._reranker.close()
            self._reranker = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()
