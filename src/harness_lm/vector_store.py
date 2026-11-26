"""Offline FAISS + BM25 Hybrid Vector Store for HARNESS-LM semantic & lexical retrieval."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Tuple, Union

import faiss
import numpy as np

IndexType = Literal["hnsw", "flat"]
RetrievalMode = Literal["hybrid", "semantic", "bm25"]

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    {
        "a", "about", "an", "and", "are", "as", "at", "be", "by", "can", "do",
        "does", "for", "from", "how", "i", "in", "is", "it", "me", "my", "of",
        "on", "or", "tell", "that", "the", "this", "to", "was", "what", "when",
        "where", "which", "who", "why", "will", "with", "you", "your",
    }
)


def tokenize_lexical(text: str) -> List[str]:
    """Tokenize text into lowercase alphanumeric terms while filtering common stopwords."""
    raw_tokens = _TOKEN_RE.findall(text.lower())
    filtered = [tok for tok in raw_tokens if tok not in _STOPWORDS]
    return filtered if filtered else raw_tokens


class BM25Index:
    """Lightweight in-memory Okapi BM25 lexical index with zero external dependencies."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.num_docs: int = 0
        self.avgdl: float = 0.0
        self.doc_lengths: np.ndarray = np.empty(0, dtype=np.float32)
        self.idf: Dict[str, float] = {}
        self.inverted_index: Dict[str, List[Tuple[int, int]]] = {}

    def build(self, documents: Sequence[str]) -> "BM25Index":
        """Build inverted index and IDF weights for a document corpus."""
        docs = list(documents)
        self.num_docs = len(docs)
        self.idf = {}
        self.inverted_index = {}

        if self.num_docs == 0:
            self.avgdl = 0.0
            self.doc_lengths = np.empty(0, dtype=np.float32)
            return self

        lengths = np.zeros(self.num_docs, dtype=np.float32)
        doc_freq: Counter[str] = Counter()

        for doc_idx, text in enumerate(docs):
            tokens = tokenize_lexical(text)
            lengths[doc_idx] = float(len(tokens))
            term_counts = Counter(tokens)
            for term, freq in term_counts.items():
                doc_freq[term] += 1
                self.inverted_index.setdefault(term, []).append((doc_idx, freq))

        self.doc_lengths = lengths
        self.avgdl = float(lengths.mean()) if self.num_docs > 0 else 0.0

        for term, df in doc_freq.items():
            # Standard Robertson/Sparck-Jones IDF smoothed to stay positive.
            self.idf[term] = math.log((self.num_docs - df + 0.5) / (df + 0.5) + 1.0)
        return self

    def score_all(self, query: str) -> np.ndarray:
        """Compute BM25 relevance scores across all indexed documents for a query."""
        scores = np.zeros(self.num_docs, dtype=np.float32)
        if self.num_docs == 0 or self.avgdl <= 0.0:
            return scores

        for term in tokenize_lexical(query):
            postings = self.inverted_index.get(term)
            if not postings:
                continue
            idf = self.idf[term]
            for doc_idx, tf in postings:
                dl = float(self.doc_lengths[doc_idx])
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl))
                scores[doc_idx] += idf * ((tf * (self.k1 + 1.0)) / denom)
        return scores

    def search(self, query: str, top_k: int = 10) -> List[Tuple[int, float]]:
        """Return up to top_k (doc_index, score) pairs with strictly positive BM25 scores."""
        if top_k <= 0 or self.num_docs == 0:
            return []
        scores = self.score_all(query)
        positive_indices = np.flatnonzero(scores > 0.0)
        if positive_indices.size == 0:
            return []
        positive_scores = scores[positive_indices]
        order = np.argsort(positive_scores)[::-1][:top_k]
        return [(int(positive_indices[pos]), float(positive_scores[pos])) for pos in order]


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """Return C-contiguous float32 vectors normalized to unit L2 norm."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2:
        raise ValueError(f"Expected 1D or 2D embedding array, got shape {arr.shape}.")

    arr = np.ascontiguousarray(arr, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe_norms = np.where(norms > 1e-12, norms, 1.0)
    normalized = arr / safe_norms
    return np.ascontiguousarray(normalized, dtype=np.float32)


def compute_corpus_hash(
    documents: Sequence[str],
    index_type: str,
    model_signature: str = "",
    hnsw_m: int = 32,
) -> str:
    """Compute a deterministic SHA-256 fingerprint for corpus + index configuration."""
    hasher = hashlib.sha256()
    header = json.dumps(
        {
            "index_type": index_type,
            "model_signature": model_signature,
            "hnsw_m": hnsw_m if index_type == "hnsw" else None,
            "num_documents": len(documents),
        },
        sort_keys=True,
    )
    hasher.update(header.encode("utf-8"))
    for doc in documents:
        encoded = doc.encode("utf-8")
        hasher.update(len(encoded).to_bytes(8, "little"))
        hasher.update(encoded)
    return hasher.hexdigest()


def build_model_signature(*paths: Union[str, Path]) -> str:
    """Build a lightweight file signature (path, size, mtime_ns) for cache invalidation."""
    entries: List[str] = []
    for raw_path in paths:
        path = Path(raw_path)
        if path.exists():
            stat = path.stat()
            entries.append(f"{path.as_posix()}:{stat.st_size}:{stat.st_mtime_ns}")
        else:
            entries.append(f"{path.as_posix()}:missing")
    return "|".join(entries)


def assess_retrieval_confidence(
    results: Sequence[Dict[str, Any]],
    min_semantic_score: float = 0.40,
) -> Dict[str, Any]:
    """Assess whether retrieved candidates actually cover the query or are out-of-domain."""
    if not results:
        return {
            "confident": False,
            "max_semantic_score": 0.0,
            "max_bm25_score": 0.0,
            "reason": "No candidate passages were retrieved.",
        }

    max_sem = max(float(item.get("semantic_score", item.get("score", 0.0))) for item in results)
    max_bm25 = max(float(item.get("bm25_score", 0.0)) for item in results)
    confident = (max_sem >= min_semantic_score) or (max_bm25 > 0.0)

    reason = (
        "Strong semantic or lexical match found in corpus."
        if confident
        else (
            f"Low retrieval confidence (max cosine={max_sem:.3f} < {min_semantic_score:.2f} "
            "and no non-stopword BM25 keyword overlap). Corpus may not cover this query."
        )
    )
    return {
        "confident": confident,
        "max_semantic_score": max_sem,
        "max_bm25_score": max_bm25,
        "reason": reason,
    }


class FaissVectorStore:
    """In-process FAISS + BM25 hybrid vector store for offline semantic & lexical search."""

    INDEX_FILENAME = "index.faiss"
    METADATA_FILENAME = "metadata.json"

    def __init__(
        self,
        index_type: IndexType = "hnsw",
        hnsw_m: int = 32,
        ef_construction: int = 200,
        ef_search: int = 64,
    ) -> None:
        if index_type not in ("hnsw", "flat"):
            raise ValueError(f"Unsupported index_type '{index_type}'. Use 'hnsw' or 'flat'.")
        self.index_type: IndexType = index_type
        self.hnsw_m = hnsw_m
        self.ef_construction = ef_construction
        self.ef_search = ef_search

        self.index: Optional[faiss.Index] = None
        self.bm25: BM25Index = BM25Index()
        self.documents: List[str] = []
        self.dim: int = 0
        self.corpus_hash: str = ""
        self.model_signature: str = ""

    @property
    def is_built(self) -> bool:
        """Return True if a FAISS index is populated and matches stored documents."""
        return self.index is not None and self.index.ntotal == len(self.documents) and len(self.documents) > 0

    def _create_index(self, dim: int) -> faiss.Index:
        if self.index_type == "hnsw":
            index = faiss.IndexHNSWFlat(dim, self.hnsw_m, faiss.METRIC_INNER_PRODUCT)
            index.hnsw.efConstruction = self.ef_construction
            index.hnsw.efSearch = self.ef_search
            return index
        return faiss.IndexFlatIP(dim)

    def build(
        self,
        documents: Sequence[str],
        embeddings: np.ndarray,
        model_signature: str = "",
    ) -> "FaissVectorStore":
        """Build the FAISS and BM25 indexes from documents and their dense embeddings."""
        docs = list(documents)
        if not docs:
            raise ValueError("Cannot build FaissVectorStore from an empty document list.")

        vectors = l2_normalize(embeddings)
        if vectors.shape[0] != len(docs):
            raise ValueError(
                f"Document count ({len(docs)}) does not match embedding rows ({vectors.shape[0]})."
            )

        dim = int(vectors.shape[1])
        index = self._create_index(dim)
        index.add(vectors)

        self.index = index
        self.bm25 = BM25Index().build(docs)
        self.documents = docs
        self.dim = dim
        self.model_signature = model_signature
        self.corpus_hash = compute_corpus_hash(
            docs,
            index_type=self.index_type,
            model_signature=model_signature,
            hnsw_m=self.hnsw_m,
        )
        return self

    def matches(
        self,
        documents: Sequence[str],
        model_signature: str = "",
        index_type: Optional[IndexType] = None,
    ) -> bool:
        """Check whether this store already indexes the exact same corpus and config."""
        if not self.is_built:
            return False
        target_type = index_type or self.index_type
        if target_type != self.index_type:
            return False
        expected_hash = compute_corpus_hash(
            documents,
            index_type=target_type,
            model_signature=model_signature,
            hnsw_m=self.hnsw_m,
        )
        return self.corpus_hash == expected_hash

    def _validate_query_embedding(self, query_embedding: np.ndarray) -> np.ndarray:
        query_vec = l2_normalize(query_embedding)
        if query_vec.shape[0] != 1:
            raise ValueError(f"Expected a single query embedding, got shape {query_vec.shape}.")
        if query_vec.shape[1] != self.dim:
            raise ValueError(
                f"Query embedding dim ({query_vec.shape[1]}) does not match index dim ({self.dim})."
            )
        return query_vec

    def _cosine_score_doc(self, query_vec: np.ndarray, doc_idx: int) -> float:
        """Compute exact cosine similarity for a specific indexed vector via FAISS reconstruct."""
        if self.index is None:
            return 0.0
        doc_vec = np.asarray(self.index.reconstruct(doc_idx), dtype=np.float32)
        return float(np.dot(query_vec[0], doc_vec))

    def _search_semantic(self, query_vec: np.ndarray, k: int) -> List[Tuple[int, float]]:
        assert self.index is not None
        scores, indices = self.index.search(query_vec, k)
        hits: List[Tuple[int, float]] = []
        for idx, score in zip(indices[0], scores[0]):
            doc_idx = int(idx)
            if 0 <= doc_idx < len(self.documents):
                hits.append((doc_idx, float(score)))
        return hits

    def search(
        self,
        query_embedding: Optional[np.ndarray] = None,
        top_k: int = 10,
        query_text: Optional[str] = None,
        mode: RetrievalMode = "semantic",
        rrf_k: int = 60,
        semantic_weight: float = 1.0,
        lexical_weight: float = 0.35,
    ) -> List[Dict[str, Any]]:
        """Search the store using 'semantic' (FAISS), 'bm25', or 'hybrid' (RRF) retrieval."""
        if not self.is_built or self.index is None:
            raise RuntimeError("FaissVectorStore is empty. Call build() or load() before searching.")
        if mode not in ("semantic", "bm25", "hybrid"):
            raise ValueError(f"Unsupported retrieval mode '{mode}'. Use 'semantic', 'bm25', or 'hybrid'.")
        if top_k <= 0:
            return []

        k = min(top_k, self.index.ntotal)
        query_vec: Optional[np.ndarray] = None
        if query_embedding is not None:
            query_vec = self._validate_query_embedding(query_embedding)

        if mode in ("semantic", "hybrid") and query_vec is None:
            raise ValueError(f"query_embedding is required for mode='{mode}'.")
        if mode in ("bm25", "hybrid") and not query_text:
            raise ValueError(f"query_text is required for mode='{mode}'.")

        bm25_scores_all = self.bm25.score_all(query_text) if query_text else None

        if mode == "semantic":
            assert query_vec is not None
            sem_hits = self._search_semantic(query_vec, k)
            return [
                {
                    "index": doc_idx,
                    "text": self.documents[doc_idx],
                    "score": sem_score,
                    "semantic_score": sem_score,
                    "bm25_score": float(bm25_scores_all[doc_idx]) if bm25_scores_all is not None else 0.0,
                    "retrieval_mode": "semantic",
                }
                for doc_idx, sem_score in sem_hits
            ]

        if mode == "bm25":
            assert query_text is not None
            bm25_hits = self.bm25.search(query_text, top_k=k)
            return [
                {
                    "index": doc_idx,
                    "text": self.documents[doc_idx],
                    "score": lex_score,
                    "semantic_score": self._cosine_score_doc(query_vec, doc_idx) if query_vec is not None else 0.0,
                    "bm25_score": lex_score,
                    "retrieval_mode": "bm25",
                }
                for doc_idx, lex_score in bm25_hits
            ]

        # Hybrid retrieval: Reciprocal Rank Fusion (RRF) of FAISS semantic + BM25 lexical ranks.
        assert query_vec is not None and query_text is not None
        candidate_k = min(max(k * 3, 20), self.index.ntotal)
        sem_hits = self._search_semantic(query_vec, candidate_k)
        bm25_hits = self.bm25.search(query_text, top_k=candidate_k)

        sem_rank_map = {doc_idx: (rank, sem_score) for rank, (doc_idx, sem_score) in enumerate(sem_hits, 1)}
        bm25_rank_map = {doc_idx: (rank, lex_score) for rank, (doc_idx, lex_score) in enumerate(bm25_hits, 1)}

        fused: List[Dict[str, Any]] = []
        candidate_ids = set(sem_rank_map.keys()) | set(bm25_rank_map.keys())
        for doc_idx in candidate_ids:
            rrf_score = 0.0
            if doc_idx in sem_rank_map:
                s_rank, sem_score = sem_rank_map[doc_idx]
                rrf_score += semantic_weight / (rrf_k + s_rank)
            else:
                sem_score = self._cosine_score_doc(query_vec, doc_idx)

            if doc_idx in bm25_rank_map:
                l_rank, lex_score = bm25_rank_map[doc_idx]
                rrf_score += lexical_weight / (rrf_k + l_rank)
            else:
                lex_score = 0.0

            fused.append(
                {
                    "index": doc_idx,
                    "text": self.documents[doc_idx],
                    "score": float(rrf_score),
                    "semantic_score": float(sem_score),
                    "bm25_score": float(lex_score),
                    "retrieval_mode": "hybrid",
                }
            )

        fused.sort(key=lambda item: (item["score"], item["semantic_score"]), reverse=True)
        return fused[:k]

    def save(self, index_dir: Union[str, Path]) -> Path:
        """Persist the binary FAISS index and document metadata to disk."""
        if not self.is_built or self.index is None:
            raise RuntimeError("Cannot save an empty FaissVectorStore.")

        target_dir = Path(index_dir)
        target_dir.mkdir(parents=True, exist_ok=True)

        index_path = target_dir / self.INDEX_FILENAME
        meta_path = target_dir / self.METADATA_FILENAME

        faiss.write_index(self.index, str(index_path))
        metadata = {
            "version": 1,
            "index_type": self.index_type,
            "metric": "cosine_inner_product",
            "dim": self.dim,
            "hnsw_m": self.hnsw_m if self.index_type == "hnsw" else None,
            "ef_construction": self.ef_construction if self.index_type == "hnsw" else None,
            "ef_search": self.ef_search if self.index_type == "hnsw" else None,
            "model_signature": self.model_signature,
            "corpus_hash": self.corpus_hash,
            "num_documents": len(self.documents),
            "documents": self.documents,
        }
        with meta_path.open("w", encoding="utf-8") as handle:
            json.dump(metadata, handle, ensure_ascii=False, indent=2)
        return target_dir

    @classmethod
    def load(cls, index_dir: Union[str, Path]) -> "FaissVectorStore":
        """Load a persisted FAISS index and rebuild its lightweight in-memory BM25 index."""
        source_dir = Path(index_dir)
        index_path = source_dir / cls.INDEX_FILENAME
        meta_path = source_dir / cls.METADATA_FILENAME

        if not index_path.exists() or not meta_path.exists():
            raise FileNotFoundError(f"FAISS index files not found in '{source_dir}'.")

        with meta_path.open("r", encoding="utf-8") as handle:
            metadata = json.load(handle)

        index_type: IndexType = metadata["index_type"]
        store = cls(
            index_type=index_type,
            hnsw_m=metadata.get("hnsw_m") or 32,
            ef_construction=metadata.get("ef_construction") or 200,
            ef_search=metadata.get("ef_search") or 64,
        )
        index = faiss.read_index(str(index_path))
        if index_type == "hnsw" and hasattr(index, "hnsw"):
            index.hnsw.efSearch = store.ef_search

        documents = metadata["documents"]
        if index.ntotal != len(documents):
            raise ValueError(
                f"Corrupted FAISS cache in '{source_dir}': index has {index.ntotal} vectors "
                f"but metadata lists {len(documents)} documents."
            )

        store.index = index
        store.bm25 = BM25Index().build(documents)
        store.documents = documents
        store.dim = int(metadata["dim"])
        store.model_signature = metadata.get("model_signature", "")
        store.corpus_hash = metadata.get("corpus_hash", "")
        return store

    @classmethod
    def load_or_build(
        cls,
        documents: Sequence[str],
        encode_fn: Callable[[List[str]], np.ndarray],
        index_dir: Optional[Union[str, Path]] = None,
        index_type: IndexType = "hnsw",
        model_signature: str = "",
        force_rebuild: bool = False,
        hnsw_m: int = 32,
        ef_construction: int = 200,
        ef_search: int = 64,
    ) -> Tuple["FaissVectorStore", bool]:
        """Load a matching persisted FAISS index or build and save a new one."""
        docs = list(documents)
        if index_dir is not None and not force_rebuild:
            target_dir = Path(index_dir)
            if (target_dir / cls.INDEX_FILENAME).exists() and (target_dir / cls.METADATA_FILENAME).exists():
                try:
                    cached = cls.load(target_dir)
                    if cached.matches(docs, model_signature=model_signature, index_type=index_type):
                        return cached, True
                except (OSError, KeyError, ValueError, RuntimeError):
                    pass

        store = cls(
            index_type=index_type,
            hnsw_m=hnsw_m,
            ef_construction=ef_construction,
            ef_search=ef_search,
        )
        embeddings = encode_fn(docs)
        store.build(docs, embeddings, model_signature=model_signature)
        if index_dir is not None:
            store.save(index_dir)
        return store, False
