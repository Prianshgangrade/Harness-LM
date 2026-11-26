"""HARNESS-LM core package for edge-optimized ONNX + FAISS/BM25 RAG."""

from harness_lm.vector_store import (
    BM25Index,
    FaissVectorStore,
    IndexType,
    RetrievalMode,
    assess_retrieval_confidence,
    build_model_signature,
    l2_normalize,
)

__all__ = [
    "BM25Index",
    "FaissVectorStore",
    "IndexType",
    "RetrievalMode",
    "assess_retrieval_confidence",
    "build_model_signature",
    "l2_normalize",
]

