"""Offline Hybrid Retriever package (INT8 ONNX MiniLM + FAISS + BM25 RRF + local Reranker)."""

from harness_lm.hybrid_retriever.corpus import (
    DEMO_DOCUMENTS,
    format_medqa_compact_passage,
    load_corpus_documents,
)
from harness_lm.hybrid_retriever.encoder import OnnxTextEncoder
from harness_lm.hybrid_retriever.reranker import LocalCrossEncoderReranker
from harness_lm.hybrid_retriever.retriever import HybridRetriever

__all__ = [
    "DEMO_DOCUMENTS",
    "HybridRetriever",
    "LocalCrossEncoderReranker",
    "OnnxTextEncoder",
    "format_medqa_compact_passage",
    "load_corpus_documents",
]
