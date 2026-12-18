"""Offline dense + lexical retrieval: FAISS (HNSW / Flat, inner product on unit vectors) and Okapi BM25.

Implements context/02 §9 + Appendix A.3, context/03 §5 and context/04 §3-4:

* `BM25Index`: Okapi BM25 (k1=1.5, b=0.75, IDF `log((N - df + 0.5)/(df + 0.5) + 1)`) over
  `tokenize_lexical` terms (no raw-token fallback for stopword-only text).
* `rrf_fuse`: weighted Reciprocal Rank Fusion, `sum_i w_i / (k + rank_i)`.
* `FaissVectorStore`: semantic, BM25 and hybrid (RRF) search; every result reports the exact cosine and the
  full-corpus BM25 score; atomic, checksummed persistence via `faiss.serialize_index` (works in non-ASCII
  directories on Windows); `load_or_build` reuses a cache only for an identical corpus/encoder/index config.
* `assess_retrieval_confidence`: the abstention rule of context/04 §4.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import math
import os
import re
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import faiss
import numpy as np

from harness_lm.config import INDEX_TYPES, RETRIEVAL_MODES, IndexType, RetrievalMode

logger = logging.getLogger(__name__)

__all__ = [
    "IndexType",
    "RetrievalMode",
    "BM25Index",
    "FaissVectorStore",
    "assess_retrieval_confidence",
    "build_model_signature",
    "compute_corpus_hash",
    "l2_normalize",
    "rrf_fuse",
    "tokenize_lexical",
]

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    {
        "a", "about", "after", "all", "also", "am", "an", "and", "any", "are", "as", "at", "be", "been",
        "being", "but", "by", "can", "could", "did", "do", "does", "for", "from", "had", "has", "have",
        "he", "her", "his", "how", "i", "if", "in", "into", "is", "it", "its", "just", "may", "me",
        "might", "must", "my", "of", "on", "or", "our", "shall", "she", "should", "so", "some", "such",
        "tell", "than", "that", "the", "their", "them", "then", "there", "these", "they", "this", "those",
        "to", "us", "very", "was", "we", "were", "what", "when", "where", "which", "who", "whom", "why",
        "will", "with", "would", "you", "your",
    }
)  # fmt: skip


# ------------------------------------------------------------------------------------------------ lexical
def tokenize_lexical(text: str) -> list[str]:
    """Lowercase `[a-z0-9]+` tokens with stopwords removed; a stopword-only text yields `[]`."""
    return [tok for tok in _TOKEN_RE.findall(str(text).lower()) if tok not in _STOPWORDS]


class BM25Index:
    """In-memory Okapi BM25 index (context/04 §3)."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        if k1 < 0 or not 0.0 <= b <= 1.0:
            raise ValueError("BM25 requires k1 >= 0 and 0 <= b <= 1.")
        self.k1 = float(k1)
        self.b = float(b)
        self.num_docs: int = 0
        self.avgdl: float = 0.0
        self.doc_lengths: np.ndarray = np.empty(0, dtype=np.float32)
        self.doc_freq: dict[str, int] = {}
        self.idf: dict[str, float] = {}
        self.inverted_index: dict[str, list[tuple[int, int]]] = {}

    def build(self, documents: Sequence[str]) -> BM25Index:
        """Index `documents` (term frequencies, document lengths, IDF); returns `self`."""
        docs = list(documents)
        self.num_docs = len(docs)
        self.doc_freq = {}
        self.idf = {}
        self.inverted_index = {}
        lengths = np.zeros(self.num_docs, dtype=np.float32)
        for doc_idx, text in enumerate(docs):
            tokens = tokenize_lexical(text)
            lengths[doc_idx] = float(len(tokens))
            for term, tf in Counter(tokens).items():
                self.doc_freq[term] = self.doc_freq.get(term, 0) + 1
                self.inverted_index.setdefault(term, []).append((doc_idx, tf))
        self.doc_lengths = lengths
        self.avgdl = float(lengths.mean()) if self.num_docs else 0.0
        n = self.num_docs
        self.idf = {term: math.log((n - df + 0.5) / (df + 0.5) + 1.0) for term, df in self.doc_freq.items()}
        return self

    def _query_terms(self, query: str) -> list[str]:
        """Unique query terms (first-occurrence order) that exist in the vocabulary."""
        return [t for t in dict.fromkeys(tokenize_lexical(query)) if t in self.idf]

    def score_all(self, query: str) -> np.ndarray:
        """BM25 score of every document for `query` (float32, length `num_docs`); unique query terms."""
        scores = np.zeros(self.num_docs, dtype=np.float64)
        if self.num_docs == 0 or self.avgdl <= 0.0:
            return scores.astype(np.float32)
        for term in self._query_terms(query):
            idf = self.idf[term]
            for doc_idx, tf in self.inverted_index[term]:
                norm = 1.0 - self.b + self.b * (float(self.doc_lengths[doc_idx]) / self.avgdl)
                scores[doc_idx] += idf * (tf * (self.k1 + 1.0)) / (tf + self.k1 * norm)
        return scores.astype(np.float32)

    def search(self, query: str, top_k: int = 10) -> list[tuple[int, float]]:
        """Up to `top_k` `(doc_index, score)` pairs with score > 0, descending (ties by document index)."""
        if top_k <= 0 or self.num_docs == 0:
            return []
        scores = self.score_all(query)
        positive = np.flatnonzero(scores > 0.0)
        if positive.size == 0:
            return []
        order = positive[np.argsort(-scores[positive], kind="stable")][:top_k]
        return [(int(i), float(scores[i])) for i in order]

    def max_query_score(self, query: str) -> float:
        """Upper bound of any document's score: `sum idf(t) * (k1 + 1)` over unique in-vocabulary query terms."""
        return float(sum(self.idf[t] * (self.k1 + 1.0) for t in self._query_terms(query)))


# ------------------------------------------------------------------------------------------------ helpers
def l2_normalize(vectors: Any) -> np.ndarray:
    """Return a C-contiguous float32 2-D copy with unit-norm rows; zero rows stay zero; 1-D input -> 1 row."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2:
        raise ValueError(f"Expected a 1-D or 2-D embedding array, got shape {arr.shape}.")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    out = arr / np.where(norms > 1e-12, norms, 1.0)
    return np.ascontiguousarray(out, dtype=np.float32)


def compute_corpus_hash(documents: Sequence[str], index_type: str, model_signature: str = "", hnsw_m: int = 32) -> str:
    """Deterministic SHA-256 over the corpus (length-prefixed UTF-8) and the index configuration.

    `hnsw_m` only contributes for HNSW indexes.
    """
    hasher = hashlib.sha256()
    header = {
        "index_type": index_type,
        "model_signature": model_signature,
        "hnsw_m": int(hnsw_m) if index_type == "hnsw" else None,
        "num_documents": len(documents),
    }
    hasher.update(json.dumps(header, sort_keys=True).encode("utf-8"))
    for doc in documents:
        encoded = str(doc).encode("utf-8")
        hasher.update(len(encoded).to_bytes(8, "little"))
        hasher.update(encoded)
    return hasher.hexdigest()


def build_model_signature(*paths: str | Path) -> str:
    """Deprecated compatibility helper: content-hash signature of files (`sha256[:16]` each, `|`-joined).

    New code uses `harness_lm.onnx_utils.model_signature` / `OnnxEncoder.signature`, which also include
    `max_length`. Kept only so legacy imports keep working; does not depend on paths or mtimes.
    """
    parts: list[str] = []
    for raw in paths:
        path = Path(raw)
        if path.is_file():
            h = hashlib.sha256()
            with path.open("rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 20), b""):
                    h.update(chunk)
            parts.append(h.hexdigest()[:16])
        else:
            parts.append("missing")
    return "|".join(parts)


def rrf_fuse(ranked_lists: Sequence[Sequence[int]], weights: Sequence[float], k: int = 60) -> list[tuple[int, float]]:
    """Weighted Reciprocal Rank Fusion: `score(d) = sum_i w_i / (k + rank_i(d))` (ranks are 1-based).

    Returns `(doc_id, score)` sorted by score descending; ties go to the document that appears first when
    reading the lists in order (earlier list, then better rank). Duplicate ids inside one list count once
    (at their best rank).
    """
    if len(ranked_lists) != len(weights):
        raise ValueError(f"Got {len(ranked_lists)} ranked lists but {len(weights)} weights.")
    if k <= 0:
        raise ValueError("RRF k must be > 0.")
    if any(w < 0 for w in weights):
        raise ValueError("RRF weights must be non-negative.")
    scores: dict[int, float] = {}
    first_seen: dict[int, tuple[int, int]] = {}
    for list_idx, (ranking, weight) in enumerate(zip(ranked_lists, weights, strict=True)):
        seen: set[int] = set()
        for rank, doc in enumerate(ranking, start=1):
            if doc in seen:
                continue
            seen.add(doc)
            scores[doc] = scores.get(doc, 0.0) + float(weight) / (k + rank)
            first_seen.setdefault(doc, (list_idx, rank))
    return sorted(scores.items(), key=lambda item: (-item[1], first_seen[item[0]]))


# ------------------------------------------------------------------------------------------------ confidence
def assess_retrieval_confidence(
    results: Sequence[dict[str, Any]],
    query: str | None = None,
    *,
    min_semantic_score: float = 0.40,
    min_bm25_score: float = 3.0,
    min_term_coverage: float = 0.5,
    bm25: BM25Index | None = None,
) -> dict[str, Any]:
    """Decide whether `results` support answering `query` (context/04 §4).

    confident = max_cosine >= min_semantic_score
                or (max_bm25 >= min_bm25_score and query_term_coverage >= min_term_coverage)
    `query_term_coverage` = share of the query's unique lexical terms present in the top result's text
    (`results[0]`). Results without semantic evidence (all `semantic_score` == 0, i.e. BM25 mode without an
    embedding) are judged on the lexical clause only. When `bm25` and `query` are given, `max_bm25` is the
    full-corpus BM25 of the returned documents recomputed with that index. No results -> not confident.
    """
    if not results:
        return {
            "confident": False,
            "max_semantic_score": 0.0,
            "max_bm25_score": 0.0,
            "query_term_coverage": 0.0,
            "reason": "No candidate passages were retrieved.",
        }

    sem_scores = [float(r.get("semantic_score", 0.0) or 0.0) for r in results]
    has_semantic = any(s != 0.0 for s in sem_scores)
    max_sem = max(sem_scores)

    bm25_scores = [float(r.get("bm25_score", 0.0) or 0.0) for r in results]
    if bm25 is not None and query is not None:
        corpus_scores = bm25.score_all(query)
        for i, r in enumerate(results):
            idx = r.get("index")
            if isinstance(idx, (int, np.integer)) and 0 <= int(idx) < corpus_scores.shape[0]:
                bm25_scores[i] = float(corpus_scores[int(idx)])
    max_bm25 = max(bm25_scores)

    coverage = 0.0
    query_terms = set(tokenize_lexical(query)) if query else set()
    if query_terms:
        top_terms = set(tokenize_lexical(str(results[0].get("text", ""))))
        coverage = len(query_terms & top_terms) / len(query_terms)

    semantic_ok = has_semantic and max_sem >= min_semantic_score
    lexical_ok = max_bm25 >= min_bm25_score and coverage >= min_term_coverage
    confident = bool(semantic_ok or lexical_ok)

    if semantic_ok:
        reason = f"Semantic match: max cosine {max_sem:.3f} >= {min_semantic_score:.2f}."
    elif lexical_ok:
        reason = (
            f"Lexical match: max BM25 {max_bm25:.2f} >= {min_bm25_score:.2f} and "
            f"query-term coverage {coverage:.2f} >= {min_term_coverage:.2f}."
        )
    else:
        sem_part = f"max cosine {max_sem:.3f} < {min_semantic_score:.2f}" if has_semantic else "no semantic scores"
        reason = (
            f"Low retrieval confidence ({sem_part}; max BM25 {max_bm25:.2f}, query-term coverage "
            f"{coverage:.2f}). The corpus may not cover this query."
        )
    return {
        "confident": confident,
        "max_semantic_score": float(max_sem),
        "max_bm25_score": float(max_bm25),
        "query_term_coverage": float(coverage),
        "reason": reason,
    }


# ------------------------------------------------------------------------------------------------ store
def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    """Write `data` to `<path>.tmp` with Python file IO, flush + fsync, then `os.replace` onto `path`."""
    tmp = path.with_name(path.name + ".tmp")
    try:
        with open(tmp, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp.unlink(missing_ok=True)
        raise


class FaissVectorStore:
    """FAISS (inner product on unit vectors) + BM25 hybrid store with checksummed persistence."""

    INDEX_FILENAME = "index.faiss"
    METADATA_FILENAME = "metadata.json"
    FORMAT_VERSION = 2
    METRIC = "inner_product_unit_vectors"

    def __init__(
        self,
        index_type: IndexType = "hnsw",
        hnsw_m: int = 32,
        ef_construction: int = 200,
        ef_search: int = 64,
    ) -> None:
        if index_type not in INDEX_TYPES:
            raise ValueError(f"Unsupported index_type {index_type!r}; expected one of {INDEX_TYPES}.")
        if hnsw_m < 2 or ef_construction < 1 or ef_search < 1:
            raise ValueError("hnsw_m must be >= 2 and ef_construction / ef_search >= 1.")
        self.index_type: IndexType = index_type
        self.hnsw_m = int(hnsw_m)
        self.ef_construction = int(ef_construction)
        self.ef_search = int(ef_search)
        self.index: Any = None
        self.bm25: BM25Index = BM25Index()
        self.documents: list[str] = []
        self.dim: int = 0
        self.corpus_hash: str = ""
        self.model_signature: str = ""

    # ---------------------------------------------------------------- state
    @property
    def is_built(self) -> bool:
        """True when a non-empty index holds exactly one vector per document."""
        return self.index is not None and len(self.documents) > 0 and int(self.index.ntotal) == len(self.documents)

    def _create_index(self, dim: int) -> Any:
        if self.index_type == "hnsw":
            index = faiss.IndexHNSWFlat(dim, self.hnsw_m, faiss.METRIC_INNER_PRODUCT)
            index.hnsw.efConstruction = self.ef_construction
            index.hnsw.efSearch = self.ef_search
            return index
        return faiss.IndexFlatIP(dim)

    def set_ef_search(self, ef_search: int) -> None:
        """Set the HNSW search breadth (no-op for Flat indexes)."""
        if ef_search < 1:
            raise ValueError("ef_search must be >= 1.")
        self.ef_search = int(ef_search)
        if self.index is not None and hasattr(self.index, "hnsw"):
            self.index.hnsw.efSearch = self.ef_search

    def build(self, documents: Sequence[str], embeddings: Any, model_signature: str = "") -> FaissVectorStore:
        """Index `documents` with their dense `embeddings` (L2-normalised here) and build BM25; returns `self`."""
        docs = [str(d) for d in documents]
        if not docs:
            raise ValueError("Cannot build FaissVectorStore from an empty document list.")
        vectors = l2_normalize(embeddings)
        if vectors.shape[0] != len(docs):
            raise ValueError(f"Document count ({len(docs)}) does not match embedding rows ({vectors.shape[0]}).")
        if vectors.shape[1] < 1:
            raise ValueError("Embeddings must have at least one dimension.")
        if not np.all(np.isfinite(vectors)):
            raise ValueError("Embeddings contain NaN or infinite values.")
        dim = int(vectors.shape[1])
        index = self._create_index(dim)
        index.add(vectors)
        self.index = index
        self.bm25 = BM25Index().build(docs)
        self.documents = docs
        self.dim = dim
        self.model_signature = model_signature
        self.corpus_hash = compute_corpus_hash(docs, self.index_type, model_signature, self.hnsw_m)
        logger.debug("Built %s index over %d documents (dim=%d)", self.index_type, len(docs), dim)
        return self

    def matches(
        self,
        documents: Sequence[str],
        model_signature: str = "",
        index_type: IndexType | None = None,
        hnsw_m: int | None = None,
    ) -> bool:
        """True iff this store indexes exactly `documents` with the same encoder signature and index config.

        `index_type` / `hnsw_m` default to this store's own values; `hnsw_m` is only compared for HNSW.
        """
        if not self.is_built:
            return False
        target_type = index_type or self.index_type
        if target_type != self.index_type:
            return False
        target_m = self.hnsw_m if hnsw_m is None else int(hnsw_m)
        if target_type == "hnsw" and target_m != self.hnsw_m:
            return False
        docs = [str(d) for d in documents]
        return self.corpus_hash == compute_corpus_hash(docs, target_type, model_signature, target_m)

    # ---------------------------------------------------------------- search
    def _query_vector(self, query_embedding: Any) -> np.ndarray:
        query_vec = l2_normalize(query_embedding)
        if query_vec.shape[0] != 1:
            raise ValueError(f"Expected a single query embedding, got shape {query_vec.shape}.")
        if query_vec.shape[1] != self.dim:
            raise ValueError(f"Query embedding dim ({query_vec.shape[1]}) does not match index dim ({self.dim}).")
        return query_vec

    def _exact_cosines(self, query_vec: np.ndarray, doc_ids: Sequence[int]) -> np.ndarray:
        """Exact cosine of the query with the stored (unit) vectors of `doc_ids` via `index.reconstruct`."""
        if not doc_ids:
            return np.empty(0, dtype=np.float32)
        vecs = np.vstack([np.asarray(self.index.reconstruct(int(i)), dtype=np.float32) for i in doc_ids])
        return (vecs @ query_vec[0]).astype(np.float32)

    def _semantic_ranking(self, query_vec: np.ndarray, k: int) -> list[int]:
        _, ids = self.index.search(query_vec, k)
        return [int(i) for i in ids[0] if 0 <= int(i) < len(self.documents)]

    def search(
        self,
        query_embedding: Any = None,
        top_k: int = 10,
        query_text: str | None = None,
        mode: RetrievalMode = "semantic",
        rrf_k: int = 60,
        semantic_weight: float = 1.0,
        lexical_weight: float = 1.0,
        candidate_pool: int | None = None,
    ) -> list[dict[str, Any]]:
        """Search in `mode` 'semantic' (FAISS), 'bm25' or 'hybrid' (weighted RRF of both rankings).

        Each result: `{"index","text","score","semantic_score","bm25_score","retrieval_mode"}`.
        `semantic_score` is the exact cosine whenever `query_embedding` is given (else 0.0); `bm25_score` is the
        full-corpus BM25 whenever `query_text` is given (else 0.0); `score` is the cosine (semantic), BM25
        (bm25) or RRF score (hybrid). Hybrid uses a per-list pool of `candidate_pool or max(3*top_k, 50)`,
        capped at the corpus size. `top_k <= 0` returns []; `top_k > N` returns at most N results.
        """
        if not self.is_built:
            raise RuntimeError("FaissVectorStore is empty. Call build() or load() before searching.")
        if mode not in RETRIEVAL_MODES:
            raise ValueError(f"Unsupported retrieval mode {mode!r}; expected one of {RETRIEVAL_MODES}.")
        query_vec = self._query_vector(query_embedding) if query_embedding is not None else None
        if mode in ("semantic", "hybrid") and query_vec is None:
            raise ValueError(f"query_embedding is required for mode={mode!r}.")
        if mode in ("bm25", "hybrid") and query_text is None:
            raise ValueError(f"query_text is required for mode={mode!r}.")
        if candidate_pool is not None and candidate_pool < 1:
            raise ValueError("candidate_pool must be >= 1.")
        if top_k <= 0:
            return []

        n = int(self.index.ntotal)
        k = min(int(top_k), n)
        bm25_all = self.bm25.score_all(query_text) if query_text is not None else None

        if mode == "semantic":
            assert query_vec is not None
            ids = self._semantic_ranking(query_vec, k)
            cos = self._exact_cosines(query_vec, ids)
            order = np.argsort(-cos, kind="stable")
            ids = [ids[i] for i in order]
            scores = [float(cos[i]) for i in order]
        elif mode == "bm25":
            assert query_text is not None
            hits = self.bm25.search(query_text, top_k=k)
            ids = [doc for doc, _ in hits]
            scores = [score for _, score in hits]
        else:
            assert query_vec is not None and query_text is not None
            pool = min(candidate_pool if candidate_pool is not None else max(3 * k, 50), n)
            sem_ids = self._semantic_ranking(query_vec, pool)
            lex_ids = [doc for doc, _ in self.bm25.search(query_text, top_k=pool)]
            fused = rrf_fuse([sem_ids, lex_ids], [semantic_weight, lexical_weight], k=rrf_k)[:k]
            ids = [doc for doc, _ in fused]
            scores = [score for _, score in fused]

        cosines = self._exact_cosines(query_vec, ids) if query_vec is not None else None
        results: list[dict[str, Any]] = []
        for pos, doc_idx in enumerate(ids):
            results.append(
                {
                    "index": int(doc_idx),
                    "text": self.documents[doc_idx],
                    "score": float(scores[pos]),
                    "semantic_score": float(cosines[pos]) if cosines is not None else 0.0,
                    "bm25_score": float(bm25_all[doc_idx]) if bm25_all is not None else 0.0,
                    "retrieval_mode": mode,
                }
            )
        return results

    # ---------------------------------------------------------------- persistence
    def _metadata(self, index_sha256: str) -> dict[str, Any]:
        return {
            "format_version": self.FORMAT_VERSION,
            "index_type": self.index_type,
            "metric": self.METRIC,
            "dim": self.dim,
            "hnsw_m": self.hnsw_m,
            "ef_construction": self.ef_construction,
            "ef_search": self.ef_search,
            "model_signature": self.model_signature,
            "corpus_hash": self.corpus_hash,
            "index_sha256": index_sha256,
            "num_documents": len(self.documents),
            "documents": self.documents,
        }

    def save(self, index_dir: str | Path) -> Path:
        """Atomically persist to `index_dir`: `index.faiss` (serialized bytes) first, `metadata.json` last.

        Each file is written to `<name>.tmp` and moved into place with `os.replace`; the metadata records the
        SHA-256 of the index bytes so a torn save is detected on load. Returns the directory.
        """
        if not self.is_built:
            raise RuntimeError("Cannot save an empty FaissVectorStore.")
        target = Path(index_dir)
        target.mkdir(parents=True, exist_ok=True)
        data = faiss.serialize_index(self.index).tobytes()
        _atomic_write_bytes(target / self.INDEX_FILENAME, data)
        meta = json.dumps(self._metadata(_sha256_bytes(data)), ensure_ascii=False, indent=2)
        _atomic_write_bytes(target / self.METADATA_FILENAME, meta.encode("utf-8"))
        logger.info("Saved %s index (%d documents) to %s", self.index_type, len(self.documents), target)
        return target

    @classmethod
    def load(cls, index_dir: str | Path) -> FaissVectorStore:
        """Load a folder written by `save`.

        Raises FileNotFoundError when a file is missing and ValueError on a format-version, checksum,
        document-count, dimension or corpus-hash mismatch, or malformed metadata.
        """
        source = Path(index_dir)
        index_path = source / cls.INDEX_FILENAME
        meta_path = source / cls.METADATA_FILENAME
        if not index_path.is_file() or not meta_path.is_file():
            raise FileNotFoundError(f"FAISS index files not found in {source}.")
        try:
            metadata = json.loads(meta_path.read_bytes().decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Malformed {meta_path}: {exc}") from exc
        if not isinstance(metadata, dict):
            raise ValueError(f"Malformed {meta_path}: expected a JSON object.")
        version = metadata.get("format_version")
        if version != cls.FORMAT_VERSION:
            raise ValueError(
                f"Unsupported index format_version {version!r} in {source} (expected {cls.FORMAT_VERSION})."
            )
        try:
            index_type = metadata["index_type"]
            documents = [str(d) for d in metadata["documents"]]
            num_documents = int(metadata["num_documents"])
            dim = int(metadata["dim"])
            expected_sha = str(metadata["index_sha256"])
            hnsw_m = int(metadata["hnsw_m"])
            ef_construction = int(metadata["ef_construction"])
            ef_search = int(metadata["ef_search"])
            model_sig = str(metadata.get("model_signature", ""))
            corpus_hash = str(metadata["corpus_hash"])
        except (KeyError, TypeError) as exc:
            raise ValueError(f"Malformed {meta_path}: {exc!r}") from exc

        data = index_path.read_bytes()
        if _sha256_bytes(data) != expected_sha:
            raise ValueError(f"Index checksum mismatch in {source}: index.faiss does not match metadata.json.")
        store = cls(index_type=index_type, hnsw_m=hnsw_m, ef_construction=ef_construction, ef_search=ef_search)
        index = faiss.deserialize_index(np.frombuffer(data, dtype=np.uint8))
        if not (int(index.ntotal) == num_documents == len(documents)):
            raise ValueError(
                f"Document count mismatch in {source}: index has {index.ntotal} vectors, metadata says "
                f"num_documents={num_documents} with {len(documents)} documents."
            )
        if int(index.d) != dim:
            raise ValueError(f"Dimension mismatch in {source}: index d={index.d}, metadata dim={dim}.")
        if (index_type == "hnsw") != hasattr(index, "hnsw"):
            raise ValueError(f"Index type mismatch in {source}: metadata says {index_type!r}.")
        if compute_corpus_hash(documents, index_type, model_sig, hnsw_m) != corpus_hash:
            raise ValueError(f"Corpus hash mismatch in {source}: metadata documents/config were altered.")
        store.index = index
        store.documents = documents
        store.dim = dim
        store.model_signature = model_sig
        store.corpus_hash = corpus_hash
        store.bm25 = BM25Index().build(documents)
        store.set_ef_search(ef_search)
        return store

    @classmethod
    def load_or_build(
        cls,
        documents: Sequence[str],
        encode_fn: Callable[[list[str]], Any],
        index_dir: str | Path | None = None,
        index_type: IndexType = "hnsw",
        model_signature: str = "",
        force_rebuild: bool = False,
        hnsw_m: int = 32,
        ef_construction: int = 200,
        ef_search: int = 64,
    ) -> tuple[FaissVectorStore, bool]:
        """Reuse the cache in `index_dir` iff it matches (corpus, signature, index type, HNSW M); else build.

        Returns `(store, loaded_from_cache)`. The requested `ef_search` is applied to a loaded HNSW index.
        Unreadable/corrupt caches are logged (warning) and rebuilt; a failing save is logged, not raised.
        """
        docs = [str(d) for d in documents]
        target = Path(index_dir) if index_dir is not None else None
        has_cache = target is not None and (
            (target / cls.INDEX_FILENAME).exists() or (target / cls.METADATA_FILENAME).exists()
        )
        if target is not None and has_cache and not force_rebuild:
            try:
                cached = cls.load(target)
            except Exception as exc:  # corrupt / foreign / partial cache: rebuild
                logger.warning("Ignoring FAISS cache at %s (%s); rebuilding.", target, exc)
            else:
                if cached.matches(docs, model_signature, index_type, hnsw_m):
                    cached.set_ef_search(ef_search)
                    logger.info("Loaded FAISS cache from %s", target)
                    return cached, True
                logger.info("FAISS cache at %s is stale (corpus/encoder/index config differ); rebuilding.", target)

        store = cls(index_type=index_type, hnsw_m=hnsw_m, ef_construction=ef_construction, ef_search=ef_search)
        store.build(docs, encode_fn(docs), model_signature=model_signature)
        if target is not None:
            try:
                store.save(target)
            except Exception as exc:
                logger.warning("Could not save FAISS cache to %s (%s); continuing without a cache.", target, exc)
        return store, False
