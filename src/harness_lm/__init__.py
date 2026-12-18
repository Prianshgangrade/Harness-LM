"""HARNESS-LM: offline, CPU-first retrieval-augmented QA (INT8 ONNX encoder + FAISS/BM25 + Phi-2).

`import harness_lm` is light: it imports nothing beyond the standard library. The stable public API is
re-exported lazily (PEP 562 `__getattr__`) from the light modules, so e.g. `harness_lm.RAGPipeline` loads
`harness_lm.pipeline` (numpy, faiss) on first access only. Heavy optional dependencies (torch, transformers,
sentence-transformers, llama_cpp, streamlit) are never imported by this package's `__init__` (rule B1).
"""

from __future__ import annotations

import importlib
from typing import Any

__version__ = "0.3.0"

# public name -> defining (light) module
_EXPORTS: dict[str, str] = {
    # config
    "Paths": "harness_lm.config",
    "RetrievalSettings": "harness_lm.config",
    "RerankSettings": "harness_lm.config",
    "GenerationSettings": "harness_lm.config",
    "StudentVariant": "harness_lm.config",
    "default_student_variant": "harness_lm.config",
    "available_student_variants": "harness_lm.config",
    # data
    "DEMO_DOCUMENTS": "harness_lm.data",
    "MedQAExample": "harness_lm.data",
    "DataError": "harness_lm.data",
    "LeakageError": "harness_lm.data",
    "load_medqa_split": "harness_lm.data",
    "assert_disjoint": "harness_lm.data",
    "build_case_memory": "harness_lm.data",
    # retrieval
    "BM25Index": "harness_lm.vector_store",
    "FaissVectorStore": "harness_lm.vector_store",
    "assess_retrieval_confidence": "harness_lm.vector_store",
    "l2_normalize": "harness_lm.vector_store",
    "rrf_fuse": "harness_lm.vector_store",
    # encoder
    "OnnxEncoder": "harness_lm.onnx_utils",
    # generation / rerank
    "Generator": "harness_lm.generation",
    "GeneratorUnavailableError": "harness_lm.generation",
    "LlamaCppGenerator": "harness_lm.generation",
    "parse_option_letter": "harness_lm.generation",
    "Reranker": "harness_lm.rerank",
    "CrossEncoderReranker": "harness_lm.rerank",
    # pipeline
    "RAGPipeline": "harness_lm.pipeline",
    "RAGAnswer": "harness_lm.pipeline",
    "PreparedPrompt": "harness_lm.pipeline",
    "pack_prompt": "harness_lm.pipeline",
    "answer_mcq_with": "harness_lm.pipeline",
}

__all__ = ["__version__", *_EXPORTS]


def __getattr__(name: str) -> Any:
    """Resolve a re-exported public name on first access (keeps `import harness_lm` light)."""
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module 'harness_lm' has no attribute {name!r}")
    value = getattr(importlib.import_module(module_name), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_EXPORTS))
