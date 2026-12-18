"""Pydantic v2 request/response/report models shared by the orchestrator, the API, the CLI and the app (02 §13).

Every model forbids unknown fields (`extra="forbid"`). Requests name corpora by registry key (`CorpusKey`), never by
path (decision D29). `EdgeError.from_exception` is the single mapping from exceptions to structured error bodies and
never leaks a traceback or the text of an unexpected exception.
"""

from __future__ import annotations

import re
from typing import Annotated, Any, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, ValidationError, field_validator

from harness_lm.config import CORPUS_KEYS, CUSTOM_CORPUS_KEY_RE
from harness_lm.errors import ErrorCode, HarnessError, json_safe

__all__ = [
    "DISCLAIMER",
    "MAX_QUERY_CHARS",
    "AssetReport",
    "AssetStatus",
    "Confidence",
    "CorpusKey",
    "EdgeError",
    "HealthResponse",
    "IndexTypeName",
    "MetricsResponse",
    "Passage",
    "QueryTelemetry",
    "RagQueryRequest",
    "RagQueryResponse",
    "RetrievalModeName",
    "RetrievalTimings",
    "RetrieveRequest",
    "RetrieveResponse",
    "Source",
    "validate_corpus_key",
]

DISCLAIMER = "Disclaimer: for research and demo use only. Answers are not medical advice."
# Default request query limit; the API additionally enforces edge_config.api.max_query_chars.
MAX_QUERY_CHARS = 4096

RetrievalModeName = Literal["hybrid", "semantic", "bm25"]
IndexTypeName = Literal["hnsw", "flat"]

_CUSTOM_KEY = re.compile(CUSTOM_CORPUS_KEY_RE)


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ------------------------------------------------------------------------------------------------ errors
class EdgeError(_Model):
    """Structured error body of every API error response and SSE `error` event."""

    code: ErrorCode
    message: str
    component: str = ""
    recoverable: bool = True
    details: dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def from_exception(cls, exc: BaseException) -> EdgeError:
        """HarnessError -> its fields; pydantic ValidationError -> VALIDATION_ERROR with details.errors;
        anything else -> INTERNAL_ERROR with the fixed message "internal error" (no repr or traceback)."""
        if isinstance(exc, HarnessError):
            return cls(**exc.to_dict())
        if isinstance(exc, ValidationError):
            errors = [
                {"loc": ".".join(str(part) for part in err.get("loc", ())), "msg": str(err.get("msg", ""))}
                for err in exc.errors(include_url=False, include_input=False)
            ]
            return cls(
                code=ErrorCode.VALIDATION_ERROR,
                message="request validation failed",
                component="validation",
                recoverable=True,
                details={"errors": json_safe(errors)},
            )
        return cls(code=ErrorCode.INTERNAL_ERROR, message="internal error", component="", recoverable=False)


# ------------------------------------------------------------------------------------------------ assets
class AssetStatus(_Model):
    """Verification status of one loaded/configured asset (context/04 section 8)."""

    asset_id: str
    path: str  # repository-relative POSIX path
    exists: bool
    size_bytes: int = Field(0, ge=0)
    in_manifest: bool = False
    verified: bool = False  # size + SHA-256 matched a manifest entry
    usable: bool = False  # may be loaded under the current verify/strict policy
    code: ErrorCode | None = None
    message: str = ""


class AssetReport(_Model):
    config_path: str
    manifest_path: str
    manifest_present: bool
    strict: bool
    assets: list[AssetStatus]
    hardware: dict[str, Any]
    llm: dict[str, Any]  # LLMChoice as a dict
    offline_env: bool
    socket_guard: bool
    cold_start_ms: dict[str, float] = Field(default_factory=dict)


# ------------------------------------------------------------------------------------------------ requests
def validate_corpus_key(value: str) -> str:
    """A registry key (`CORPUS_KEYS`) or a registered-custom key `custom-<12 hex>`; anything else (a path,
    `../x.txt`, `C:/x.txt`) is rejected."""
    if value in CORPUS_KEYS or _CUSTOM_KEY.fullmatch(value):
        return value
    raise ValueError(
        f"corpus must be one of {list(CORPUS_KEYS)} or 'custom-<12 hex digits>' (a registry key, not a path)"
    )


CorpusKey = Annotated[str, AfterValidator(validate_corpus_key)]


class _RetrievalFields(_Model):
    query: str = Field(min_length=1, max_length=MAX_QUERY_CHARS)
    corpus: CorpusKey | None = None  # None -> edge_config.retriever.default_corpus
    encoder: str | None = None
    mode: RetrievalModeName | None = None
    index_type: IndexTypeName | None = None
    top_k: int | None = Field(None, ge=1, le=50)
    use_reranker: bool = False

    @field_validator("query")
    @classmethod
    def _query_not_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("query must not be empty or whitespace")
        return stripped


class RetrieveRequest(_RetrievalFields):
    """POST /retrieve body."""


class RagQueryRequest(_RetrievalFields):
    """POST /query body (same retrieval constraints as RetrieveRequest)."""

    max_tokens: int | None = Field(None, ge=16, le=1024)
    temperature: float | None = Field(None, ge=0.0, le=1.5)
    abstain: bool = True
    stream: bool = False


# ------------------------------------------------------------------------------------------------ retrieval
class Passage(_Model):
    rank: int = Field(ge=1)
    doc_id: int = Field(ge=0)
    text: str
    score: float
    semantic_score: float
    bm25_score: float
    rerank_score: float | None = None
    retrieval_mode: str


class Confidence(_Model):
    confident: bool
    max_semantic_score: float
    max_bm25_score: float
    query_term_coverage: float
    reason: str


class RetrievalTimings(_Model):
    encode_ms: float = Field(0.0, ge=0.0)
    search_ms: float = Field(0.0, ge=0.0)
    rerank_ms: float = Field(0.0, ge=0.0)
    total_ms: float = Field(0.0, ge=0.0)


class RetrieveResponse(_Model):
    query: str
    corpus: str
    corpus_label: str
    corpus_fallback: bool
    encoder: str
    index_type: str
    mode: str
    num_documents: int = Field(ge=0)
    loaded_from_cache: bool
    cold: bool
    passages: list[Passage]
    confidence: Confidence
    timings: RetrievalTimings
    warnings: list[str] = Field(default_factory=list)


# ------------------------------------------------------------------------------------------------ RAG answers
class Source(_Model):
    index: int = Field(ge=1)  # the [n] of the passage in the prompt
    doc_id: int = Field(ge=0)
    text: str
    semantic_score: float
    bm25_score: float
    rerank_score: float | None = None
    cited: bool = False


class QueryTelemetry(_Model):
    """Per-request timings; engine fields come from edge_llm_engine.GenerationStats (ttft from request start)."""

    cold: bool = False
    encode_ms: float = Field(0.0, ge=0.0)
    search_ms: float = Field(0.0, ge=0.0)
    rerank_ms: float = Field(0.0, ge=0.0)
    prompt_build_ms: float = Field(0.0, ge=0.0)
    lock_wait_ms: float = Field(0.0, ge=0.0)
    prompt_eval_ms: float = Field(0.0, ge=0.0)
    ttft_ms: float = Field(0.0, ge=0.0)
    generation_ms: float = Field(0.0, ge=0.0)
    total_ms: float = Field(0.0, ge=0.0)
    prompt_tokens: int = Field(0, ge=0)
    completion_tokens: int = Field(0, ge=0)
    tokens_per_s: float = Field(0.0, ge=0.0)
    rss_mb: float = Field(0.0, ge=0.0)
    peak_rss_mb: float = Field(0.0, ge=0.0)


class RagQueryResponse(_Model):
    query: str
    corpus: str
    corpus_fallback: bool
    model_id: str | None
    answer: str  # the RAW model text (never rewritten), or the abstain message
    abstained: bool
    answer_empty: bool
    model_cited: bool
    cited_indices: list[int]
    sources: list[Source]
    confidence: Confidence
    query_truncated: bool
    passages_dropped: int = Field(ge=0)
    finish_reason: str | None
    telemetry: QueryTelemetry
    warnings: list[str] = Field(default_factory=list)
    disclaimer: str = DISCLAIMER


# ------------------------------------------------------------------------------------------------ service
class HealthResponse(_Model):
    status: Literal["ok", "degraded"]
    mode: Literal["full", "retrieval_only"]
    model_id: str | None
    llm_reason: str
    default_corpus: str
    corpus_fallback: bool
    loaded_indexes: dict[str, int]  # "<corpus>/<encoder>/<type>" -> documents
    indexes_building: list[str]
    confidence_calibrated: bool  # the default encoder/corpus pair has a calibrated entry
    manifest_present: bool
    strict: bool
    offline_env: bool
    socket_guard: bool
    rss_mb: float = Field(ge=0.0)
    peak_rss_mb: float = Field(ge=0.0)
    cold_start_ms: dict[str, float] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)


class MetricsResponse(_Model):
    requests_total: int = Field(ge=0)
    queries_total: int = Field(ge=0)
    retrievals_total: int = Field(ge=0)
    abstentions_total: int = Field(ge=0)
    errors_total: int = Field(ge=0)
    warm_query_ms: dict[str, Any]  # evaluation.latency_summary of warm totals
    ttft_ms: dict[str, Any]
    tokens_per_s: dict[str, Any]
    cold_start_ms: dict[str, float] = Field(default_factory=dict)
    rss_mb: float = Field(ge=0.0)
    peak_rss_mb: float = Field(ge=0.0)
