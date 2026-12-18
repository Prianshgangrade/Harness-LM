"""Single source of truth for HARNESS-LM paths, model names, constants and tunable settings (context/02 section 2).

Every artifact path, model id, URL and default hyper-parameter used by the library, the CLI, the Streamlit
dashboard, the API and the scripts is defined here (harness rule B2, decision D1). Paths are resolved against the
repository root, never against the current working directory, so commands work from any folder.

Precedence (low -> high): defaults here -> `config/edge_config.yaml` -> environment -> CLI flags / request fields.
The precedence helpers `resolve_encode_workers`, `resolve_n_threads` and `resolve_n_gpu_layers` are the only places
the corresponding environment variables are read.

Environment overrides (all optional; nothing reads `.env`):
    HARNESS_LM_ROOT            repository root (default: auto-detected from this file, else the CWD)
    HARNESS_LM_CONFIG          edge config path (default <root>/config/edge_config.yaml; relative -> under root)
    HARNESS_LM_N_THREADS       llama.cpp CPU threads (int >= 1)
    HARNESS_LM_N_GPU_LAYERS    llama.cpp GPU layers (int >= 0; overrides the computed value; 0 = CPU)
    HARNESS_LM_ENCODE_WORKERS  ONNX encode thread-pool size (int >= 1)
    HARNESS_LM_ALLOW_NETWORK   "1" -> entry points do not set the HF offline variables (harness_lm.offline)
    HARNESS_LM_SOCKET_GUARD    "1" -> entry points activate the socket guard (test aid, harness_lm.offline)
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from harness_lm.errors import ConfigError

IndexType = Literal["hnsw", "flat"]
RetrievalMode = Literal["hybrid", "semantic", "bm25"]
Split = Literal["train", "val", "test"]
McqStyle = Literal["letter", "rationale"]

INDEX_TYPES = ("hnsw", "flat")
RETRIEVAL_MODES = ("hybrid", "semantic", "bm25")
SPLITS = ("train", "val", "test")
MEDMCQA_SPLITS = ("train", "validation")
SFT_SPLITS = ("train", "val", "test")
RATIONALE_PAIR_SPLITS = ("train", "val")
MCQ_STYLES = ("letter", "rationale")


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
TINYLLAMA_REPO_ID = "TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF"
TINYLLAMA_FILENAME = "tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf"
QWEN_BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
QWEN_MED_GGUF_FILENAME = "qwen2.5-1.5b-med-qlora.Q4_K_M.gguf"
MEDQA_HF_REPO = "bigbio/med_qa"
MEDQA_HF_CONFIG = "med_qa_en_source"  # US English, 5 options A-E; read from the parquet files on `main`
MEDQA_HF_SPLITS = {"train": "train", "val": "validation", "test": "test"}  # our name -> HF split name
MEDMCQA_HF_REPO = "openlifescienceai/medmcqa"
MEDMCQA_FILES = {
    "train": "data/train-00000-of-00001.parquet",
    "validation": "data/validation-00000-of-00001.parquet",
}
PUBMEDQA_HF_REPO = "qiaojin/PubMedQA"
PUBMEDQA_FILES = {
    "pqa_artificial": "pqa_artificial/train-00000-of-00001.parquet",
    "pqa_labeled": "pqa_labeled/train-00000-of-00001.parquet",
}

# llama.cpp: source checkout used by scripts/export_qwen_gguf.py (convert_hf_to_gguf.py supports Qwen2.5 at this
# tag) and the prebuilt CPU wheel index of llama-cpp-python (requirements.txt uses the same URL).
LLAMA_CPP_REPO_URL = "https://github.com/ggml-org/llama.cpp"
LLAMA_CPP_TAG = "b4600"
LLAMA_CPP_WHEEL_INDEX = "https://abetlen.github.io/llama-cpp-python/whl/cpu"
LLAMA_CPP_INSTALL_HINT = f'pip install "llama-cpp-python>=0.3" --extra-index-url {LLAMA_CPP_WHEEL_INDEX}'

# SHA-256 of third-party downloads, keyed by the repository-relative path they are stored at (decision D13).
# The Phi-2 hash was computed from the copy on the dev machine (2026-12-15); the cross-encoder hashes from the local
# Hugging Face cache snapshot 233902d25c440f23af6f7d6e94d2946bac0bee0a (model.safetensors equals its LFS oid).
# The TinyLlama GGUF has no pin yet: it must be added from Hugging Face LFS metadata (checked by CLI-012, network).
PINNED_SHA256: dict[str, str] = {
    "models/phi-2.Q4_K_M.gguf": "324356668fa5ba9f4135de348447bb2bbe2467eaa1b8fcfb53719de62fbd2499",
    "models/cross-encoder-ms-marco-MiniLM-L-6-v2/config.json": (
        "380e02c93f431831be65d99a4e7e5f67c133985bf2e77d9d4eba46847190bacc"
    ),
    "models/cross-encoder-ms-marco-MiniLM-L-6-v2/model.safetensors": (
        "821d1aa69520101d6e0737f78a042ae25b19e5cb9160701909d10434f4aeb0ae"
    ),
    "models/cross-encoder-ms-marco-MiniLM-L-6-v2/special_tokens_map.json": (
        "3c3507f36dff57bce437223db3b3081d1e2b52ec3e56ee55438193ecb2c94dd6"
    ),
    "models/cross-encoder-ms-marco-MiniLM-L-6-v2/tokenizer.json": (
        "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66"
    ),
    "models/cross-encoder-ms-marco-MiniLM-L-6-v2/tokenizer_config.json": (
        "a5c2e5a7b1a29a0702cd28c08a399b5ecc110c263009d17f7e3b415f25905fd8"
    ),
    "models/cross-encoder-ms-marco-MiniLM-L-6-v2/vocab.txt": (
        "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3"
    ),
}

# ONNX graph contract shared by export and inference (context/02 section 10).
ONNX_INPUT_NAMES = ("input_ids", "attention_mask")
ONNX_OUTPUT_NAME = "embeddings"
ONNX_OPSET = 17
EMBEDDING_DIM = 384

# ------------------------------------------------------------------------------------------------ corpora
CORPUS_MEDQA_MEMORY = "medqa-memory"
CORPUS_MEDQA_MEMORY_DEMO = "medqa-memory-demo"
CORPUS_MED_KNOWLEDGE = "med-knowledge"
CORPUS_DEMO = "demo"
CORPUS_KEYS = (CORPUS_MEDQA_MEMORY, CORPUS_MEDQA_MEMORY_DEMO, CORPUS_MED_KNOWLEDGE, CORPUS_DEMO)
DEFAULT_CORPUS = CORPUS_MEDQA_MEMORY
CUSTOM_CORPUS_KEY_RE = r"^custom-[0-9a-f]{12}$"
CUSTOM_CORPUS_CACHE_SIZE = 4

# ------------------------------------------------------------------------------------------------ generation / SFT
TEMPLATES = ("phi2", "chatml", "zephyr")
SFT_TARGET_MAX_WORDS = 150
SFT_TARGET_MAX_TOKENS = 240  # = qwen_med mcq_max_tokens (256) - 16

# ------------------------------------------------------------------------------------------------ leakage (04 §2.3)
NEAR_DUP_NGRAM = 8
NEAR_DUP_THRESHOLD = 0.5
NEAR_DUP_STEM_JACCARD = 0.5
NEAR_DUP_MIN_SHARED_OPTIONS = 2
SHORT_STEM_WORDS = 8

# ------------------------------------------------------------------------------------------------ offline (01 §8)
# Set with os.environ.setdefault semantics by harness_lm.offline.apply_offline_env (an explicit user value wins).
OFFLINE_ENV_DEFAULTS: dict[str, str] = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_DATASETS_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "STREAMLIT_BROWSER_GATHER_USAGE_STATS": "false",
}

# ------------------------------------------------------------------------------------------------ API
MAX_REQUEST_BYTES = 65536

# ------------------------------------------------------------------------------------------------ confidence probes
# Fixed offline-smoke probes (context/04 section 4; harness/verify_local.py offline-smoke).
IN_DOMAIN_PROBES: tuple[str, ...] = (
    "A 45-year-old man presents with crushing chest pain radiating to the left arm and ST elevation",
    "first-line treatment for community acquired pneumonia",
    "newborn with bilious vomiting and a double bubble sign on abdominal x-ray",
)
OFF_DOMAIN_PROBE = "how do I configure a kubernetes ingress controller"
# General-domain (non-medical) queries for scripts/calibrate_confidence.py (context/04 section 4.1).
OFF_DOMAIN_CALIBRATION_QUERIES: tuple[str, ...] = (
    OFF_DOMAIN_PROBE,
    "what model of car should I buy",
    "how do I bake sourdough bread at home",
    "best way to learn to play the guitar",
    "how to change a flat bicycle tire",
    "what is the capital city of australia",
    "how does a mortgage interest rate work",
    "tips for growing tomatoes on a balcony",
    "how do I set up a python virtual environment",
    "explain the offside rule in football",
    "how to write a cover letter for a job application",
    "what is the difference between stocks and bonds",
    "how do I replace a kitchen faucet",
    "history of the roman empire in brief",
    "how to train a puppy to sit",
    "what are the rules of chess castling",
    "how do solar panels generate electricity",
    "recommend a good science fiction novel",
    "how to make a budget spreadsheet",
    "how do I configure a home wifi router",
    "what causes the seasons on earth",
    "how to paint a bedroom wall evenly",
    "best hiking trails in the swiss alps",
    "how does a jet engine produce thrust",
    "how do I merge two branches in git",
    "what is the plot of hamlet",
    "how to brew pour over coffee",
    "how does compound interest grow savings",
    "how to fold a paper airplane that flies far",
    "what is the tallest mountain in south america",
    "how do I write a sql join query",
    "how to clean a cast iron skillet",
    "what is the speed of sound in air",
    "how do I file my income tax return",
    "how to knit a simple scarf",
    "what are the planets of the solar system",
    "how do electric car batteries charge",
    "how to choose a laptop for programming",
    "what is the best season to visit japan",
    "how do I install a ceiling fan",
    "how does a blockchain ledger work",
    "how to plan a wedding on a small budget",
    "what language is spoken in brazil",
    "how do I tune a piano",
)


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

    # edge runtime config + asset manifest
    @property
    def config_dir(self) -> Path:
        return self.root / "config"

    @property
    def edge_config(self) -> Path:
        """`config/edge_config.yaml`; env HARNESS_LM_CONFIG overrides (a relative value resolves under root)."""
        env = os.environ.get("HARNESS_LM_CONFIG")
        if env and env.strip():
            p = Path(env.strip()).expanduser()
            return p if p.is_absolute() else self.root / p
        return self.config_dir / "edge_config.yaml"

    @property
    def manifest(self) -> Path:
        return self.models_dir / "manifest.json"

    # optional LLMs
    @property
    def llms_dir(self) -> Path:
        return self.models_dir / "llms"

    @property
    def tinyllama_gguf(self) -> Path:
        return self.llms_dir / TINYLLAMA_FILENAME

    @property
    def qwen_med_gguf(self) -> Path:
        return self.llms_dir / QWEN_MED_GGUF_FILENAME

    @property
    def qwen_base_dir(self) -> Path:
        return self.models_dir / "hf" / QWEN_BASE_MODEL.split("/")[-1]

    # MedMCQA / med-knowledge / SFT / rationale pairs (scripts/build_medical_datasets.py)
    @property
    def medmcqa_dir(self) -> Path:
        return self.data_dir / "medmcqa"

    def medmcqa_split(self, split: str) -> Path:
        _check_split(split, MEDMCQA_SPLITS, "MedMCQA")
        return self.medmcqa_dir / f"{split}.jsonl"

    @property
    def med_knowledge_dir(self) -> Path:
        return self.data_dir / "med_knowledge"

    @property
    def med_knowledge_corpus(self) -> Path:
        return self.med_knowledge_dir / "corpus.jsonl"

    @property
    def med_knowledge_manifest(self) -> Path:
        return self.med_knowledge_dir / "build_manifest.json"

    @property
    def sft_dir(self) -> Path:
        return self.data_dir / "sft"

    def sft_split(self, split: str) -> Path:
        _check_split(split, SFT_SPLITS, "SFT")
        return self.sft_dir / f"medmcqa_rationale_{split}.jsonl"

    def rationale_retriever_split(self, split: str) -> Path:
        _check_split(split, RATIONALE_PAIR_SPLITS, "rationale retriever")
        return self.data_dir / f"rationale_retriever_{split}.jsonl"

    # optional rationale student (finetune_medqa.py --variant rationale)
    @property
    def rationale_hf(self) -> Path:
        return self.outputs_dir / "rationale_student_hf"

    @property
    def rationale_onnx_fp32(self) -> Path:
        return self.outputs_dir / "rationale_student.onnx"

    @property
    def rationale_onnx_int8(self) -> Path:
        return self.outputs_dir / "rationale_student_quantized.onnx"

    @property
    def rationale_training_metrics(self) -> Path:
        return self.outputs_dir / "rationale_training_metrics.json"

    @property
    def rationale_training_plot(self) -> Path:
        return self.outputs_dir / "rationale_training_plot.png"

    @property
    def rationale_checkpoint_dir(self) -> Path:
        return self.models_dir / "rationale_retriever_checkpoints" / "best"

    # QLoRA generator (finetune_qwen_qlora.py)
    @property
    def qlora_dir(self) -> Path:
        return self.outputs_dir / "qwen_med_qlora"

    @property
    def qlora_adapter_dir(self) -> Path:
        return self.qlora_dir / "adapter"

    @property
    def qlora_merged_dir(self) -> Path:
        return self.qlora_dir / "merged"

    @property
    def qlora_metrics(self) -> Path:
        return self.qlora_dir / "qlora_metrics.json"

    # further results
    @property
    def clinical_eval_results(self) -> Path:
        return self.results_dir / "clinical_rag_eval.json"

    @property
    def confidence_calibration(self) -> Path:
        return self.results_dir / "confidence_calibration.json"

    def relative(self, path: str | Path) -> str:
        """POSIX path of `path` relative to root (a relative `path` is taken as root-relative).

        Raises ValueError when the resolved path lies outside the root (e.g. `../x`, another drive).
        """
        p = Path(path).expanduser()
        if not p.is_absolute():
            p = self.root / p
        root = Path(self.root).resolve()
        try:
            return p.resolve().relative_to(root).as_posix()
        except ValueError:
            raise ValueError(f"Path {str(path)!r} is outside the repository root {str(root)!r}.") from None


def _check_split(split: object, allowed: tuple[str, ...], what: str) -> None:
    if split not in allowed:
        raise ValueError(f"Unknown {what} split {split!r}; expected one of {allowed}.")


# ------------------------------------------------------------------------------------------------ precedence helpers
def _env_int(name: str, minimum: int) -> int | None:
    """Integer value of env var `name` (None when unset or blank); ConfigError when not an integer >= minimum."""
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return None
    try:
        value = int(raw.strip())
    except ValueError:
        raise ConfigError(
            f"{name} must be an integer >= {minimum}, got {raw!r}.", component="config", details={"env": name}
        ) from None
    if value < minimum:
        raise ConfigError(f"{name} must be >= {minimum}, got {value}.", component="config", details={"env": name})
    return value


def resolve_encode_workers(cli: int | None = None, yaml_value: int = 0) -> int:
    """ONNX encode workers: CLI flag > env HARNESS_LM_ENCODE_WORKERS > YAML value if > 0 > min(8, cpu_count)."""
    if cli is not None:
        if isinstance(cli, bool) or not isinstance(cli, int) or cli < 1:
            raise ConfigError(f"--workers must be an integer >= 1, got {cli!r}.", component="config")
        return cli
    env = _env_int("HARNESS_LM_ENCODE_WORKERS", 1)
    if env is not None:
        return env
    if yaml_value and yaml_value > 0:
        return int(yaml_value)
    return max(1, min(8, os.cpu_count() or 1))


def _physical_cores() -> int | None:
    try:
        import psutil  # lazy: keeps `import harness_lm.config` stdlib-only

        n = psutil.cpu_count(logical=False)
    except Exception:  # psutil missing or unsupported platform
        return None
    return int(n) if n else None


def resolve_n_threads(cap: int | None = None) -> int:
    """llama.cpp threads: env HARNESS_LM_N_THREADS > min(cap or 8, physical cores or cpu_count or 1)."""
    env = _env_int("HARNESS_LM_N_THREADS", 1)
    if env is not None:
        return env
    cores = _physical_cores() or os.cpu_count() or 1
    return max(1, min(cap or 8, cores))


def resolve_n_gpu_layers() -> int | None:
    """Explicit llama.cpp GPU layers from env HARNESS_LM_N_GPU_LAYERS (int >= 0), else None (= computed value)."""
    return _env_int("HARNESS_LM_N_GPU_LAYERS", 0)


def _default_gpu_layers() -> int:
    value = resolve_n_gpu_layers()
    return 0 if value is None else value


# ------------------------------------------------------------------------------------------------ settings
@dataclass(frozen=True)
class RetrievalSettings:
    index_type: IndexType = "hnsw"
    mode: RetrievalMode = "hybrid"
    top_k: int = 5
    max_length: int = 256
    encode_batch_size: int = 64  # tokenisation chunk; the session still runs one row at a time
    encode_workers: int = field(default_factory=resolve_encode_workers)
    # Reciprocal Rank Fusion: score = w_sem / (rrf_k + rank_sem) + w_lex / (rrf_k + rank_lex)
    rrf_k: int = 60
    semantic_weight: float = 1.0
    lexical_weight: float = 1.0
    min_candidate_pool: int = 50  # per-list candidates for hybrid fusion: max(3 * top_k, this), capped at N
    # Abstention (context/04 section 4): confident if max cosine >= min_semantic_confidence, or if the top BM25 score
    # reaches min_bm25_confidence AND the top result covers >= min_term_coverage of the query terms.
    min_semantic_confidence: float = 0.40
    min_bm25_confidence: float = 3.0
    min_term_coverage: float = 0.5
    hnsw_m: int = 32
    hnsw_ef_construction: int = 200
    hnsw_ef_search: int = 64

    def __post_init__(self) -> None:
        if self.index_type not in INDEX_TYPES:
            raise ConfigError(f"index_type must be one of {INDEX_TYPES}, got {self.index_type!r}.")
        if self.mode not in RETRIEVAL_MODES:
            raise ConfigError(f"mode must be one of {RETRIEVAL_MODES}, got {self.mode!r}.")
        if self.top_k < 1 or self.max_length < 8 or self.encode_batch_size < 1 or self.rrf_k < 1:
            raise ConfigError("top_k, encode_batch_size and rrf_k must be >= 1 and max_length >= 8.")
        if self.encode_workers < 1:
            raise ConfigError(f"encode_workers must be >= 1, got {self.encode_workers}.")
        if self.min_candidate_pool < 1:
            raise ConfigError("min_candidate_pool must be >= 1.")
        if self.semantic_weight < 0 or self.lexical_weight < 0:
            raise ConfigError("RRF weights must be non-negative.")
        if not 0.0 <= self.min_term_coverage <= 1.0:
            raise ConfigError(f"min_term_coverage must be in [0, 1], got {self.min_term_coverage}.")
        if self.hnsw_m < 2 or self.hnsw_ef_construction < 1 or self.hnsw_ef_search < 1:
            raise ConfigError("hnsw_m must be >= 2 and hnsw_ef_construction/hnsw_ef_search >= 1.")


@dataclass(frozen=True)
class RerankSettings:
    model: str = RERANKER_MODEL
    candidates: int = 10  # retrieve this many, re-rank, keep `keep`
    keep: int = 3

    def __post_init__(self) -> None:
        if self.candidates < 1 or self.keep < 1:
            raise ConfigError("candidates and keep must be >= 1.")


@dataclass(frozen=True)
class GenerationSettings:
    model_path: Path | None = None  # None -> Paths().phi2_gguf
    n_ctx: int = 2048
    n_threads: int = field(default_factory=resolve_n_threads)
    n_gpu_layers: int = field(default_factory=_default_gpu_layers)
    seed: int = 42
    # free-form answers
    temperature: float = 0.2
    max_tokens: int = 256
    # multiple-choice answers are greedy and short (rationale-style models get a larger budget)
    mcq_max_tokens: int = 16
    # tokens reserved for the prompt scaffold when trimming context to fit n_ctx
    context_safety_margin: int = 64
    # free-form queries longer than this keep their END (context/04 section 6.4); MCQ is never truncated
    max_query_tokens: int = 256
    template: str = "phi2"
    n_batch: int = 512
    use_mmap: bool = True
    generation_timeout_s: float = 120.0  # no new piece for this long after generation started -> timeout
    lock_wait_timeout_s: float = 300.0  # waiting for the engine lock (another request generating) -> timeout
    mcq_style: McqStyle = "letter"

    def __post_init__(self) -> None:
        if self.n_ctx < 256 or self.n_threads < 1 or self.max_tokens < 1 or self.mcq_max_tokens < 1:
            raise ConfigError("n_ctx >= 256, n_threads >= 1, max_tokens >= 1 and mcq_max_tokens >= 1 are required.")
        if self.n_gpu_layers < 0:
            raise ConfigError(f"n_gpu_layers must be >= 0, got {self.n_gpu_layers}.")
        if not 0.0 <= self.temperature <= 2.0:
            raise ConfigError("temperature must be in [0, 2].")
        if self.context_safety_margin < 0:
            raise ConfigError("context_safety_margin must be >= 0.")
        if self.max_query_tokens < 16:
            raise ConfigError(f"max_query_tokens must be >= 16, got {self.max_query_tokens}.")
        if self.template not in TEMPLATES:
            raise ConfigError(f"template must be one of {TEMPLATES}, got {self.template!r}.")
        if self.n_batch < 1:
            raise ConfigError("n_batch must be >= 1.")
        if not self.generation_timeout_s > 0:
            raise ConfigError(f"generation_timeout_s must be > 0, got {self.generation_timeout_s}.")
        if not self.lock_wait_timeout_s > 0:
            raise ConfigError(f"lock_wait_timeout_s must be > 0, got {self.lock_wait_timeout_s}.")
        if self.mcq_style not in MCQ_STYLES:
            raise ConfigError(f"mcq_style must be one of {MCQ_STYLES}, got {self.mcq_style!r}.")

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
    """All known INT8 student encoders in preference order: medqa_ft, distilled, rationale_ft (optional)."""
    p = paths or Paths()
    return [
        StudentVariant("medqa_ft", "MedQA fine-tuned student (INT8 ONNX)", p.medqa_onnx_int8, p.medqa_hf),
        StudentVariant("distilled", "Distilled student (INT8 ONNX)", p.distilled_onnx_int8, p.distilled_hf),
        StudentVariant(
            "rationale_ft", "MedMCQA rationale fine-tuned student (INT8 ONNX)", p.rationale_onnx_int8, p.rationale_hf
        ),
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
