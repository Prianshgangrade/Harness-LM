"""Single source of truth for HARNESS-LM paths, model names and tunable settings.

Every artifact path, model id and default hyper-parameter used by the library, the CLI, the Streamlit
dashboard and the scripts is defined here (harness rule B2). Paths are resolved against the repository
root, never against the current working directory, so commands work from any folder.

Environment overrides (all optional):
    HARNESS_LM_ROOT        repository root (default: auto-detected from this file, else the CWD)
    HARNESS_LM_N_THREADS   llama.cpp CPU threads for Phi-2 (default: physical-ish core count, max 8)
    HARNESS_LM_N_GPU_LAYERS llama.cpp layers to offload to a GPU build (default 0 = CPU only)
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

IndexType = Literal["hnsw", "flat"]
RetrievalMode = Literal["hybrid", "semantic", "bm25"]
Split = Literal["train", "val", "test"]

INDEX_TYPES = ("hnsw", "flat")
RETRIEVAL_MODES = ("hybrid", "semantic", "bm25")
SPLITS = ("train", "val", "test")


def _detect_root() -> Path:
    env = os.environ.get("HARNESS_LM_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    here = Path(__file__).resolve()
    # src layout: <root>/src/harness_lm/config.py
    candidate = here.parents[2]
    if (candidate / "pyproject.toml").is_file() and (candidate / "src" / "harness_lm").is_dir():
        return candidate
    return Path.cwd().resolve()


# ------------------------------------------------------------------------------------------------ model ids
TEACHER_MODEL = "BAAI/bge-large-en-v1.5"
# BGE v1.5 retrieval convention: CLS pooling, L2-normalised, and this instruction prepended to *queries* only.
BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
STUDENT_BASE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
PHI2_REPO_ID = "TheBloke/phi-2-GGUF"
PHI2_FILENAME = "phi-2.Q4_K_M.gguf"
MEDQA_HF_REPO = "bigbio/med_qa"
MEDQA_HF_CONFIG = "med_qa_en_source"  # US English, 5 options A-E; read from the parquet files on `main`
MEDQA_HF_SPLITS = {"train": "train", "val": "validation", "test": "test"}  # our name -> HF split name

# ONNX graph contract shared by export and inference (context/02 section 3).
ONNX_INPUT_NAMES = ("input_ids", "attention_mask")
ONNX_OUTPUT_NAME = "embeddings"
ONNX_OPSET = 17
EMBEDDING_DIM = 384


# ------------------------------------------------------------------------------------------------ paths
@dataclass(frozen=True)
class Paths:
    """All repository-relative locations. Construct with `Paths()` or `Paths(root=...)` in tests."""

    root: Path = field(default_factory=_detect_root)

    # top-level folders
    @property
    def outputs_dir(self) -> Path:
        return self.root / "outputs"

    @property
    def models_dir(self) -> Path:
        return self.root / "models"

    @property
    def data_dir(self) -> Path:
        return self.root / "data"

    @property
    def results_dir(self) -> Path:
        return self.root / "results"

    # data
    @property
    def medqa_raw_dir(self) -> Path:
        return self.data_dir / "medqa_raw"

    def medqa_split(self, split: Split) -> Path:
        if split not in SPLITS:
            raise ValueError(f"Unknown MedQA split {split!r}; expected one of {SPLITS}.")
        return self.medqa_raw_dir / f"{split}.jsonl"

    def retriever_split(self, split: Split) -> Path:
        """Formatted (query, positive, negatives) retriever data produced by scripts/preprocess_medqa.py."""
        if split not in SPLITS:
            raise ValueError(f"Unknown split {split!r}; expected one of {SPLITS}.")
        return self.data_dir / f"medqa_retriever_{split}.jsonl"

    @property
    def retriever_manifest(self) -> Path:
        """Manifest of the retriever split written by scripts/preprocess_medqa.py (context/03 section 2)."""
        return self.data_dir / "medqa_retriever_manifest.json"

    @property
    def teacher_margins_cache(self) -> Path:
        return self.data_dir / "medqa_teacher_margins.pt"

    # distilled (general-domain) student
    @property
    def distill_dir(self) -> Path:
        return self.outputs_dir / "harness_lm"

    @property
    def distilled_hf(self) -> Path:
        return self.distill_dir / "student_hf"

    @property
    def distilled_onnx_fp32(self) -> Path:
        return self.distill_dir / "student_onnx" / "student_encoder.onnx"

    @property
    def distilled_onnx_int8(self) -> Path:
        return self.distill_dir / "student_onnx" / "student_encoder_quantized.onnx"

    @property
    def distill_metrics(self) -> Path:
        return self.distill_dir / "training_metrics.json"

    @property
    def distill_best_metrics(self) -> Path:
        return self.distill_dir / "best_metrics.json"

    # MedQA fine-tuned student
    @property
    def medqa_hf(self) -> Path:
        return self.outputs_dir / "medqa_student_hf"

    @property
    def medqa_onnx_fp32(self) -> Path:
        return self.outputs_dir / "medqa_student.onnx"

    @property
    def medqa_onnx_int8(self) -> Path:
        return self.outputs_dir / "medqa_student_quantized.onnx"

    @property
    def medqa_training_metrics(self) -> Path:
        return self.outputs_dir / "medqa_training_metrics.json"

    @property
    def medqa_training_plot(self) -> Path:
        return self.outputs_dir / "medqa_training_plot.png"

    @property
    def finetune_checkpoint_dir(self) -> Path:
        return self.models_dir / "medqa_retriever_checkpoints" / "best"

    # generator and re-ranker
    @property
    def phi2_gguf(self) -> Path:
        return self.models_dir / PHI2_FILENAME

    @property
    def reranker_local_dir(self) -> Path:
        return self.models_dir / RERANKER_MODEL.replace("/", "-")

    # indexes and results
    def index_dir(self, name: str) -> Path:
        """Persisted FAISS index folder for a named corpus/encoder combination."""
        if not any(ch.isalnum() for ch in name):
            raise ValueError("Index name must contain at least one alphanumeric character.")
        safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in name)
        if not safe:
            raise ValueError("Index name must contain at least one alphanumeric character.")
        return self.distill_dir / f"faiss_index_{safe}"

    @property
    def medqa_eval_results(self) -> Path:
        return self.results_dir / "medqa_rag_eval.json"

    @property
    def retriever_eval_results(self) -> Path:
        return self.results_dir / "retriever_eval.json"

    @property
    def pubmedqa_eval_results(self) -> Path:
        return self.results_dir / "pubmedqa_rag_eval.json"

    @property
    def latency_results(self) -> Path:
        return self.results_dir / "latency.json"

    @property
    def artifact_sizes(self) -> Path:
        """Committed record of FP32/INT8 encoder sizes (FP32 ONNX files are not committed)."""
        return self.outputs_dir / "artifact_sizes.json"

    @property
    def historical_results_dir(self) -> Path:
        return self.results_dir / "historical"


# ------------------------------------------------------------------------------------------------ settings
def _default_threads() -> int:
    env = os.environ.get("HARNESS_LM_N_THREADS")
    if env:
        try:
            value = int(env)
        except ValueError as exc:
            raise ValueError(f"HARNESS_LM_N_THREADS must be an integer, got {env!r}.") from exc
        if value < 1:
            raise ValueError("HARNESS_LM_N_THREADS must be >= 1.")
        return value
    return max(1, min(8, (os.cpu_count() or 2) // 2 or 1))


def _default_gpu_layers() -> int:
    env = os.environ.get("HARNESS_LM_N_GPU_LAYERS", "0")
    try:
        return int(env)
    except ValueError as exc:
        raise ValueError(f"HARNESS_LM_N_GPU_LAYERS must be an integer, got {env!r}.") from exc


@dataclass(frozen=True)
class RetrievalSettings:
    index_type: IndexType = "hnsw"
    mode: RetrievalMode = "hybrid"
    top_k: int = 5
    max_length: int = 256
    encode_batch_size: int = 64
    # Reciprocal Rank Fusion: score = w_sem / (rrf_k + rank_sem) + w_lex / (rrf_k + rank_lex)
    rrf_k: int = 60
    semantic_weight: float = 1.0
    lexical_weight: float = 1.0
    min_candidate_pool: int = 50  # per-list candidates for hybrid fusion: max(3 * top_k, this), capped at N
    # Abstention: a result set is "confident" if max cosine >= min_semantic_confidence, or if the top BM25 score
    # reaches min_bm25_confidence (several distinct query terms matched), see context/04 section 4.
    min_semantic_confidence: float = 0.40
    min_bm25_confidence: float = 3.0
    hnsw_m: int = 32
    hnsw_ef_construction: int = 200
    hnsw_ef_search: int = 64

    def __post_init__(self) -> None:
        if self.index_type not in INDEX_TYPES:
            raise ValueError(f"index_type must be one of {INDEX_TYPES}, got {self.index_type!r}.")
        if self.mode not in RETRIEVAL_MODES:
            raise ValueError(f"mode must be one of {RETRIEVAL_MODES}, got {self.mode!r}.")
        if self.top_k < 1 or self.max_length < 8 or self.encode_batch_size < 1 or self.rrf_k < 1:
            raise ValueError("top_k, encode_batch_size and rrf_k must be >= 1 and max_length >= 8.")
        if self.min_candidate_pool < 1:
            raise ValueError("min_candidate_pool must be >= 1.")
        if self.semantic_weight < 0 or self.lexical_weight < 0:
            raise ValueError("RRF weights must be non-negative.")


@dataclass(frozen=True)
class RerankSettings:
    model: str = RERANKER_MODEL
    candidates: int = 10  # retrieve this many, re-rank, keep `keep`
    keep: int = 3

    def __post_init__(self) -> None:
        if self.candidates < 1 or self.keep < 1:
            raise ValueError("candidates and keep must be >= 1.")


@dataclass(frozen=True)
class GenerationSettings:
    model_path: Path | None = None  # None -> Paths().phi2_gguf
    n_ctx: int = 2048
    n_threads: int = field(default_factory=_default_threads)
    n_gpu_layers: int = field(default_factory=_default_gpu_layers)
    seed: int = 42
    # free-form answers
    temperature: float = 0.2
    max_tokens: int = 256
    # multiple-choice answers are greedy and short
    mcq_max_tokens: int = 16
    # tokens reserved for the prompt scaffold when trimming context to fit n_ctx
    context_safety_margin: int = 64

    def __post_init__(self) -> None:
        if self.n_ctx < 256 or self.n_threads < 1 or self.max_tokens < 1 or self.mcq_max_tokens < 1:
            raise ValueError("n_ctx >= 256, n_threads >= 1, max_tokens >= 1 and mcq_max_tokens >= 1 are required.")
        if not 0.0 <= self.temperature <= 2.0:
            raise ValueError("temperature must be in [0, 2].")

    def resolved_model_path(self, paths: Paths | None = None) -> Path:
        return Path(self.model_path) if self.model_path is not None else (paths or Paths()).phi2_gguf


# ------------------------------------------------------------------------------------------------ student variants
@dataclass(frozen=True)
class StudentVariant:
    key: str
    label: str
    onnx_path: Path
    hf_dir: Path

    @property
    def tokenizer_json(self) -> Path:
        return self.hf_dir / "tokenizer.json"

    def exists(self) -> bool:
        return self.onnx_path.is_file() and self.tokenizer_json.is_file()


def student_variants(paths: Paths | None = None) -> list[StudentVariant]:
    """All known INT8 student encoders in preference order (MedQA fine-tuned first)."""
    p = paths or Paths()
    return [
        StudentVariant("medqa_ft", "MedQA fine-tuned student (INT8 ONNX)", p.medqa_onnx_int8, p.medqa_hf),
        StudentVariant("distilled", "Distilled student (INT8 ONNX)", p.distilled_onnx_int8, p.distilled_hf),
    ]


def available_student_variants(paths: Paths | None = None) -> dict[str, StudentVariant]:
    return {v.key: v for v in student_variants(paths) if v.exists()}


def default_student_variant(paths: Paths | None = None) -> StudentVariant:
    """The preferred student that exists on disk; raises FileNotFoundError naming every path tried."""
    variants = student_variants(paths)
    for v in variants:
        if v.exists():
            return v
    tried = ", ".join(f"{v.onnx_path} + {v.tokenizer_json}" for v in variants)
    raise FileNotFoundError(f"No INT8 student encoder found. Tried: {tried}")
