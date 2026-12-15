"""Shared Pydantic v2 contracts and structured error types across HARNESS-LM modules."""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

RetrievalMode = Literal["hybrid", "semantic", "bm25"]
IndexType = Literal["hnsw", "flat"]
HardwareProfileName = Literal["standard_4gb", "compact_edge", "cpu_only"]
AssetKind = Literal["onnx_int8", "tokenizer", "gguf_llm", "reranker", "faiss_index", "corpus"]


class ErrorCode(str, Enum):
    """Deterministic edge runtime error codes."""

    OFFLINE_POLICY_VIOLATION = "OFFLINE_POLICY_VIOLATION"
    ASSET_MISSING = "ASSET_MISSING"
    ASSET_CHECKSUM_MISMATCH = "ASSET_CHECKSUM_MISMATCH"
    INDEX_CORRUPTED = "INDEX_CORRUPTED"
    VRAM_BUDGET_EXCEEDED = "VRAM_BUDGET_EXCEEDED"
    RAM_BUDGET_EXCEEDED = "RAM_BUDGET_EXCEEDED"
    CONTEXT_OVERFLOW = "CONTEXT_OVERFLOW"
    ENGINE_NOT_READY = "ENGINE_NOT_READY"
    GENERATION_FAILED = "GENERATION_FAILED"
    VALIDATION_ERROR = "VALIDATION_ERROR"


class EdgeError(BaseModel):
    """Typed cross-component failure payload."""

    model_config = ConfigDict(extra="forbid")

    code: ErrorCode
    message: str
    component: str
    recoverable: bool = True
    details: dict[str, Any] = Field(default_factory=dict)


class EdgeRuntimeError(RuntimeError):
    """Exception wrapping a structured EdgeError payload."""

    def __init__(self, error: EdgeError) -> None:
        self.error = error
        super().__init__(f"[{error.code.value}] ({error.component}) {error.message}")


class HardwareProfile(BaseModel):
    """Probed host compute, RAM, and VRAM budget."""

    model_config = ConfigDict(extra="forbid")

    profile_name: HardwareProfileName
    cpu_count: int = Field(ge=1)
    total_ram_mb: float = Field(gt=0)
    available_ram_mb: float = Field(ge=0)
    cuda_available: bool
    gpu_name: str | None = None
    total_vram_mb: float = Field(ge=0)
    free_vram_mb: float = Field(ge=0)
    recommended_n_threads: int = Field(ge=1)
    recommended_n_gpu_layers: int = Field(ge=0)


class AssetEntry(BaseModel):
    """Single tracked local asset inside models/manifest.json."""

    model_config = ConfigDict(extra="forbid")

    asset_id: str
    kind: AssetKind
    relative_path: str
    sha256: str = Field(min_length=64, max_length=64)
    size_bytes: int = Field(gt=0)
    required: bool = True


class AssetManifest(BaseModel):
    """Cryptographic manifest file schema."""

    model_config = ConfigDict(extra="forbid")

    schema_version: int = Field(default=1, ge=1)
    generated_at_utc: str
    assets: list[AssetEntry]


class AssetStatus(BaseModel):
    """Verification status for a single local asset."""

    model_config = ConfigDict(extra="forbid")

    asset_id: str
    exists: bool
    verified_sha256: bool
    actual_size_bytes: int = Field(ge=0)
    resolved_path: str
    error: EdgeError | None = None


class AssetManifestReport(BaseModel):
    """Aggregate verification report emitted by offline-asset-manager."""

    model_config = ConfigDict(extra="forbid")

    offline_env_enforced: bool
    manifest_path: str
    all_required_valid: bool
    hardware: HardwareProfile
    assets: list[AssetStatus]
    cold_start_verify_ms: float = Field(ge=0)


class RetrieveRequest(BaseModel):
    """Hybrid retriever query request."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=4096)
    corpus_id: str = "medqa_val"
    retriever_variant: Literal["medqa_ft_int8", "distilled_int8", "med_rationale_int8"] = "medqa_ft_int8"
    mode: RetrievalMode = "hybrid"
    index_type: IndexType = "hnsw"
    top_k: int = Field(default=10, ge=1, le=50)
    use_reranker: bool = False
    reranker_top_n: int = Field(default=3, ge=1, le=10)
    rrf_k: int = Field(default=60, ge=1, le=200)
    semantic_weight: float = Field(default=1.0, ge=0.0, le=5.0)
    lexical_weight: float = Field(default=0.35, ge=0.0, le=5.0)
    min_semantic_confidence: float = Field(default=0.40, ge=0.0, le=1.0)


class RetrievedPassage(BaseModel):
    """Single scored candidate returned by hybrid-retriever."""

    model_config = ConfigDict(extra="forbid")

    doc_id: int = Field(ge=0)
    rank: int = Field(ge=1)
    text: str
    score: float
    semantic_score: float
    bm25_score: float = Field(ge=0.0)
    rerank_score: float | None = None
    retrieval_mode: RetrievalMode


class ConfidenceAssessment(BaseModel):
    """Retrieval confidence evaluation for abstention checks."""

    model_config = ConfigDict(extra="forbid")

    confident: bool
    max_semantic_score: float
    max_bm25_score: float = Field(ge=0.0)
    threshold_used: float
    reason: str


class RetrievalTimings(BaseModel):
    """Stage latency breakdown for retrieval."""

    model_config = ConfigDict(extra="forbid")

    encode_ms: float = Field(ge=0.0)
    search_ms: float = Field(ge=0.0)
    rerank_ms: float = Field(default=0.0, ge=0.0)
    total_ms: float = Field(ge=0.0)


class RetrieveResponse(BaseModel):
    """Typed output returned by hybrid-retriever."""

    model_config = ConfigDict(extra="forbid")

    query: str
    corpus_id: str
    retriever_variant: str
    index_type: IndexType
    index_loaded_from_cache: bool
    total_indexed_docs: int = Field(ge=0)
    results: list[RetrievedPassage]
    confidence: ConfidenceAssessment
    timings: RetrievalTimings


class LLMGenerateRequest(BaseModel):
    """Typed inference payload for edge-llm-engine."""

    model_config = ConfigDict(extra="forbid")

    prompt: str = Field(min_length=1)
    max_tokens: int = Field(default=180, ge=1, le=512)
    temperature: float = Field(default=0.0, ge=0.0, le=1.5)
    top_p: float = Field(default=0.95, ge=0.0, le=1.0)
    repeat_penalty: float = Field(default=1.1, ge=1.0, le=2.0)
    stop: list[str] = Field(default_factory=lambda: ["<|endoftext|>", "Instruct:", "Output:"])
    stream: bool = False


class LLMStreamDelta(BaseModel):
    """Single streaming generation token event."""

    model_config = ConfigDict(extra="forbid")

    token: str
    finished: bool = False
    finish_reason: Literal["stop", "length", "aborted"] | None = None


class LLMTimings(BaseModel):
    """Token timing stats reported by edge-llm-engine."""

    model_config = ConfigDict(extra="forbid")

    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)
    prompt_eval_ms: float = Field(ge=0.0)
    ttft_ms: float = Field(default=0.0, ge=0.0)
    generation_ms: float = Field(ge=0.0)
    tokens_per_sec: float = Field(default=0.0, ge=0.0)


class LLMGenerateResponse(BaseModel):
    """Typed output emitted by edge-llm-engine."""

    model_config = ConfigDict(extra="forbid")

    model_id: str
    text: str
    finish_reason: Literal["stop", "length"]
    timings: LLMTimings


class Citation(BaseModel):
    """Grounding source attribution linking an answer claim to a retrieved passage."""

    model_config = ConfigDict(extra="forbid")

    ref_index: int = Field(ge=1)
    doc_id: int = Field(ge=0)
    snippet: str
    semantic_score: float
    bm25_score: float


class LatencyBreakdown(BaseModel):
    """End-to-end RAG query stage latencies."""

    model_config = ConfigDict(extra="forbid")

    retrieval_ms: float = Field(ge=0.0)
    rerank_ms: float = Field(default=0.0, ge=0.0)
    prompt_pack_ms: float = Field(ge=0.0)
    ttft_ms: float = Field(default=0.0, ge=0.0)
    llm_generation_ms: float = Field(default=0.0, ge=0.0)
    tokens_per_sec: float = Field(default=0.0, ge=0.0)
    total_ms: float = Field(ge=0.0)


class RagQueryRequest(BaseModel):
    """End-to-end RAG orchestration input payload."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=4096)
    retrieval: RetrieveRequest = Field(default_factory=lambda: RetrieveRequest(query="placeholder"))
    max_output_tokens: int = Field(default=180, ge=16, le=512)
    temperature: float = Field(default=0.0, ge=0.0, le=1.5)
    abstain_on_low_confidence: bool = True
    stream: bool = False


class RagQueryResponse(BaseModel):
    """End-to-end grounded RAG output payload."""

    model_config = ConfigDict(extra="forbid")

    query: str
    answer: str
    abstained: bool
    confidence: ConfidenceAssessment
    citations: list[Citation]
    passages_used: int = Field(ge=0)
    prompt_tokens_used: int = Field(ge=0)
    n_ctx: int = Field(default=1024, ge=0)
    model_id: str
    latency: LatencyBreakdown


class HealthResponse(BaseModel):
    """Health report served by GET /health."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["ok", "degraded", "error"]
    offline_mode: bool
    active_profile: str
    loaded_retriever: str
    retriever_size_mb: float = Field(default=0.0, ge=0.0)
    loaded_llm: str
    llm_quantization: str = "Q4_K_M"
    device_mode: str = "CPU"
    n_ctx: int = Field(default=1024, ge=0)
    loaded_corpora: dict[str, int]
    process_rss_mb: float = Field(ge=0.0)
    free_vram_mb: float = Field(ge=0.0)
    total_vram_mb: float = Field(default=0.0, ge=0.0)
    cold_start_ms: dict[str, float]


class MetricsResponse(BaseModel):
    """Telemetry metrics served by GET /metrics."""

    model_config = ConfigDict(extra="forbid")

    requests_total: int = Field(ge=0)
    abstentions_total: int = Field(ge=0)
    errors_total: int = Field(ge=0)
    warm_latency_p50_ms: float = Field(ge=0.0)
    warm_latency_p95_ms: float = Field(ge=0.0)
    cold_start_total_ms: float = Field(ge=0.0)
    process_rss_mb: float = Field(ge=0.0)
    peak_vram_mb: float = Field(ge=0.0)
