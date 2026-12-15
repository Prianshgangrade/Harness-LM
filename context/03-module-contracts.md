# Context 03 — Pydantic v2 Module Contracts & Configuration Schema

All component interfaces use **Pydantic v2** (`pydantic>=2.0`, `ConfigDict(extra="forbid")` unless noted) and a single YAML configuration file (`config/edge_config.yaml`).

---

## 1. Shared Error & Hardware Schemas

```python
from __future__ import annotations
from enum import Enum
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, ConfigDict, Field


class ErrorCode(str, Enum):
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
    model_config = ConfigDict(extra="forbid")
    code: ErrorCode
    message: str
    component: str
    recoverable: bool = True
    details: Dict[str, Any] = Field(default_factory=dict)


class HardwareProfile(BaseModel):
    model_config = ConfigDict(extra="forbid")
    profile_name: Literal["standard_4gb", "compact_edge", "cpu_only"]
    cpu_count: int = Field(ge=1)
    total_ram_mb: float = Field(gt=0)
    available_ram_mb: float = Field(ge=0)
    cuda_available: bool
    gpu_name: Optional[str] = None
    total_vram_mb: float = Field(ge=0)
    free_vram_mb: float = Field(ge=0)
    recommended_n_threads: int = Field(ge=1)
    recommended_n_gpu_layers: int = Field(ge=0)
```

---

## 2. `offline-asset-manager` Contracts

```python
class AssetEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")
    asset_id: str
    kind: Literal["onnx_int8", "tokenizer", "gguf_llm", "reranker", "faiss_index", "corpus"]
    relative_path: str
    sha256: str = Field(min_length=64, max_length=64)
    size_bytes: int = Field(gt=0)
    required: bool = True


class AssetStatus(BaseModel):
    model_config = ConfigDict(extra="forbid")
    asset_id: str
    exists: bool
    verified_sha256: bool
    actual_size_bytes: int = Field(ge=0)
    resolved_path: str
    error: Optional[EdgeError] = None


class AssetManifestReport(BaseModel):
    model_config = ConfigDict(extra="forbid")
    offline_env_enforced: bool
    manifest_path: str
    all_required_valid: bool
    hardware: HardwareProfile
    assets: List[AssetStatus]
    cold_start_verify_ms: float = Field(ge=0)
```

---

## 3. `hybrid-retriever` Contracts

```python
RetrievalMode = Literal["hybrid", "semantic", "bm25"]
IndexType = Literal["hnsw", "flat"]


class RetrieveRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(min_length=1, max_length=4096)
    corpus_id: str = "medqa_val"
    retriever_variant: Literal["medqa_ft_int8", "distilled_int8"] = "medqa_ft_int8"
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
    model_config = ConfigDict(extra="forbid")
    doc_id: int = Field(ge=0)
    rank: int = Field(ge=1)
    text: str
    score: float
    semantic_score: float
    bm25_score: float = Field(ge=0.0)
    rerank_score: Optional[float] = None
    retrieval_mode: RetrievalMode


class ConfidenceAssessment(BaseModel):
    model_config = ConfigDict(extra="forbid")
    confident: bool
    max_semantic_score: float
    max_bm25_score: float = Field(ge=0.0)
    threshold_used: float
    reason: str


class RetrievalTimings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    encode_ms: float = Field(ge=0.0)
    search_ms: float = Field(ge=0.0)
    rerank_ms: float = Field(default=0.0, ge=0.0)
    total_ms: float = Field(ge=0.0)


class RetrieveResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str
    corpus_id: str
    retriever_variant: str
    index_type: IndexType
    index_loaded_from_cache: bool
    total_indexed_docs: int = Field(ge=0)
    results: List[RetrievedPassage]
    confidence: ConfidenceAssessment
    timings: RetrievalTimings
```

---

## 4. `edge-llm-engine` Contracts

```python
class LLMGenerateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    prompt: str = Field(min_length=1)
    max_tokens: int = Field(default=180, ge=1, le=512)
    temperature: float = Field(default=0.3, ge=0.0, le=1.5)
    top_p: float = Field(default=0.95, ge=0.0, le=1.0)
    repeat_penalty: float = Field(default=1.1, ge=1.0, le=2.0)
    stop: List[str] = Field(default_factory=lambda: ["<|endoftext|>", "Instruct:", "Output:"])
    stream: bool = False


class LLMStreamDelta(BaseModel):
    model_config = ConfigDict(extra="forbid")
    token: str
    finished: bool = False
    finish_reason: Optional[Literal["stop", "length", "aborted"]] = None


class LLMTimings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)
    prompt_eval_ms: float = Field(ge=0.0)
    generation_ms: float = Field(ge=0.0)
    tokens_per_sec: float = Field(ge=0.0)


class LLMGenerateResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model_id: str
    text: str
    finish_reason: Literal["stop", "length"]
    timings: LLMTimings
```

---

## 5. `rag-orchestrator` & `local-api` Contracts

```python
class Citation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ref_index: int = Field(ge=1)
    doc_id: int = Field(ge=0)
    snippet: str
    semantic_score: float
    bm25_score: float


class LatencyBreakdown(BaseModel):
    model_config = ConfigDict(extra="forbid")
    retrieval_ms: float = Field(ge=0.0)
    rerank_ms: float = Field(default=0.0, ge=0.0)
    prompt_pack_ms: float = Field(ge=0.0)
    llm_generation_ms: float = Field(default=0.0, ge=0.0)
    total_ms: float = Field(ge=0.0)


class RagQueryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(min_length=1, max_length=4096)
    retrieval: RetrieveRequest = Field(default_factory=lambda: RetrieveRequest(query="placeholder"))
    max_output_tokens: int = Field(default=180, ge=16, le=512)
    temperature: float = Field(default=0.3, ge=0.0, le=1.5)
    abstain_on_low_confidence: bool = True
    stream: bool = False


class RagQueryResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str
    answer: str
    abstained: bool
    confidence: ConfidenceAssessment
    citations: List[Citation]
    passages_used: int = Field(ge=0)
    prompt_tokens_used: int = Field(ge=0)
    model_id: str
    latency: LatencyBreakdown


class HealthResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: Literal["ok", "degraded", "error"]
    offline_mode: bool
    active_profile: str
    loaded_retriever: str
    loaded_llm: str
    loaded_corpora: Dict[str, int]
    process_rss_mb: float = Field(ge=0.0)
    free_vram_mb: float = Field(ge=0.0)
    cold_start_ms: Dict[str, float]


class MetricsResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    requests_total: int = Field(ge=0)
    abstentions_total: int = Field(ge=0)
    errors_total: int = Field(ge=0)
    warm_latency_p50_ms: float = Field(ge=0.0)
    warm_latency_p95_ms: float = Field(ge=0.0)
    cold_start_total_ms: float = Field(ge=0.0)
    process_rss_mb: float = Field(ge=0.0)
    peak_vram_mb: float = Field(ge=0.0)
```

---

## 6. `config/edge_config.yaml` Schema

```yaml
version: 1
offline:
  enforce_env: true
  hf_hub_offline: true
  transformers_offline: true
  hf_datasets_offline: true
  disable_telemetry: true
  verify_sha256_on_startup: true
  manifest_path: "models/manifest.json"

hardware:
  profile: "auto"                  # "auto" | "standard_4gb" | "compact_edge" | "cpu_only"
  max_ram_mb: 4096
  max_vram_mb: 4096
  vram_reserve_mb: 512
  cpu_threads_cap: 6

retriever:
  default_variant: "medqa_ft_int8"
  variants:
    medqa_ft_int8:
      onnx_path: "models/retrievers/medqa_minilm_int8/model_quantized.onnx"
      tokenizer_json: "models/retrievers/medqa_minilm_int8/tokenizer.json"
    distilled_int8:
      onnx_path: "models/retrievers/distilled_minilm_int8/model_quantized.onnx"
      tokenizer_json: "models/retrievers/distilled_minilm_int8/tokenizer.json"
  max_length: 256
  batch_size: 32
  onnx_providers: ["CPUExecutionProvider"]
  index_root: "indexes"
  default_index_type: "hnsw"
  default_mode: "hybrid"
  rrf_k: 60
  semantic_weight: 1.0
  lexical_weight: 0.35
  min_semantic_confidence: 0.40
  reranker:
    enabled_by_default: false
    local_dir: "models/cross_encoder/ms-marco-MiniLM-L-6-v2"
    device: "cpu"

llm:
  default_model: "phi2_q4"
  fallback_compact_model: "tinyllama_q4"
  models:
    phi2_q4:
      gguf_path: "models/llms/phi-2.Q4_K_M.gguf"
      n_ctx: 1024
      n_batch: 512
      max_gpu_layers: 0            # 0 on CPU-first profile; auto-capped by vram_reserve_mb if > 0
      use_mmap: true
      reserved_output_tokens: 192
    tinyllama_q4:
      gguf_path: "models/llms/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf"
      n_ctx: 1024
      n_batch: 256
      max_gpu_layers: 0
      use_mmap: true
      reserved_output_tokens: 192

api:
  host: "127.0.0.1"
  port: 8000
  request_timeout_sec: 120
```
