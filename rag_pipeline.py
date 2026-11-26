"""Root CLI entrypoint for HARNESS-LM RAG pipeline."""

from harness_lm.pipeline import (
    DEMO_DOCUMENTS as DOCUMENTS,
    RAGPipeline,
    clean_medqa_prediction,
    evaluate_with_medqa,
    main,
)

__all__ = [
    "DOCUMENTS",
    "RAGPipeline",
    "clean_medqa_prediction",
    "evaluate_with_medqa",
    "main",
]

if __name__ == "__main__":
    main()
