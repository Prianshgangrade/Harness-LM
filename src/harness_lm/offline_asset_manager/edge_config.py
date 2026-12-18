"""Edge runtime configuration: the pydantic schema of `config/edge_config.yaml` (context/02 section 8, 03 section 9).

Every model forbids unknown keys at every level and validates strictly (a string where an int is expected is an
error, not a coercion). Paths are `RelPath`s: relative POSIX paths confined to the repository root, resolved against
`Paths().root` (never against the current working directory). All defaults are derived from `harness_lm.config`, so
`default_edge_config_yaml()` and the committed `config/edge_config.yaml` cannot drift from the library defaults.

Validation problems are reported as `ConfigError` (code CONFIG_INVALID) whose `details["errors"]` lists one
`{"loc": "llm.models.phi2.n_ctx", "msg": ...}` item per problem.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import AfterValidator, BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from harness_lm.config import (
    CORPUS_KEYS,
    DEFAULT_CORPUS,
    GenerationSettings,
    Paths,
    RerankSettings,
    RetrievalSettings,
    resolve_encode_workers,
    resolve_n_gpu_layers,
    resolve_n_threads,
)
from harness_lm.errors import ConfigError

__all__ = [
    "ApiSection",
    "ConfidenceThresholds",
    "EdgeConfig",
    "EncoderEntry",
    "HardwareSection",
    "LLMEntry",
    "LLMSection",
    "ManifestSection",
    "OfflineSection",
    "RelPath",
    "RerankerSection",
    "RetrieverSection",
    "default_edge_config_yaml",
    "load_edge_config",
]

_KEY_RE = re.compile(r"^[a-z0-9_]+$")
_DRIVE_RE = re.compile(r"^[A-Za-z]:")

# Repository-relative defaults, computed from config.Paths against a placeholder root (no filesystem access).
_PLACEHOLDER_ROOT = Path("harness-lm-root")
_P = Paths(root=_PLACEHOLDER_ROOT)


def _rel(path: Path) -> str:
    return path.relative_to(_PLACEHOLDER_ROOT).as_posix()


class _LocatedError(ValueError):
    """A validation problem that knows its location below the validated object (expanded by `_flatten_errors`)."""

    def __init__(self, problems: list[tuple[tuple[str, ...], str]]) -> None:
        super().__init__("; ".join(msg for _, msg in problems))
        self.problems = problems


def _check_rel_path(value: str) -> str:
    """Non-empty, relative, POSIX, no '..' segment, no drive letter, no backslash."""
    if not value or not value.strip():
        raise ValueError("path must be a non-empty relative path")
    if "\\" in value:
        raise ValueError(f"path {value!r} must use '/' separators (POSIX)")
    if _DRIVE_RE.match(value):
        raise ValueError(f"path {value!r} must not contain a drive letter")
    if value.startswith("/"):
        raise ValueError(f"path {value!r} must be relative to the repository root")
    if any(part == ".." for part in value.split("/")):
        raise ValueError(f"path {value!r} must not contain '..'")
    return value


RelPath = Annotated[str, AfterValidator(_check_rel_path)]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, validate_default=True)


def _check_keys(value: dict[str, Any], what: str) -> dict[str, Any]:
    bad = [((key,), f"{what} key {key!r} must match {_KEY_RE.pattern}") for key in value if not _KEY_RE.match(key)]
    if bad:
        raise _LocatedError(bad)
    return value


# ------------------------------------------------------------------------------------------------ sections
class OfflineSection(_Model):
    enforce_env: bool = True
    socket_guard: bool = False


class ManifestSection(_Model):
    verify: bool = True
    strict: bool = False  # path = Paths.manifest (not configurable)


class HardwareSection(_Model):
    profile: Literal["auto", "default", "compact", "cpu_only"] = "auto"
    ram_headroom_mb: int = Field(512, ge=0)
    vram_reserve_mb: int = Field(512, ge=0)
    cpu_threads_cap: int = Field(8, ge=1)  # used by config.resolve_n_threads(cap)


class EncoderEntry(_Model):
    onnx: RelPath
    tokenizer_dir: RelPath
    optional: bool = False


class RerankerSection(_Model):
    enabled: bool = False
    local_dir: RelPath = _rel(_P.reranker_local_dir)
    candidates: int = Field(10, ge=1)
    keep: int = Field(3, ge=1)

    @model_validator(mode="after")
    def _keep_le_candidates(self) -> RerankerSection:
        if self.keep > self.candidates:
            raise _LocatedError([(("keep",), f"keep ({self.keep}) must be <= candidates ({self.candidates})")])
        return self


class ConfidenceThresholds(_Model):
    min_semantic: float = Field(ge=0.0, le=1.0)
    min_bm25: float = Field(ge=0.0)
    min_coverage: float = Field(ge=0.0, le=1.0)
    source: str  # "calibrated: results/confidence_calibration.json@<created_utc>" | "default"


def _default_encoders() -> dict[str, EncoderEntry]:
    return {
        "medqa_ft": EncoderEntry(onnx=_rel(_P.medqa_onnx_int8), tokenizer_dir=_rel(_P.medqa_hf)),
        "distilled": EncoderEntry(onnx=_rel(_P.distilled_onnx_int8), tokenizer_dir=_rel(_P.distilled_hf)),
        "rationale_ft": EncoderEntry(
            onnx=_rel(_P.rationale_onnx_int8), tokenizer_dir=_rel(_P.rationale_hf), optional=True
        ),
    }


_RS = RetrievalSettings(encode_workers=1)  # library defaults of the retrieval knobs (workers resolved separately)


class RetrieverSection(_Model):
    default_encoder: str = "medqa_ft"
    encoders: dict[str, EncoderEntry] = Field(default_factory=_default_encoders)
    default_corpus: Literal[CORPUS_KEYS] = DEFAULT_CORPUS  # type: ignore[valid-type]
    max_length: int = Field(_RS.max_length, ge=8, le=512)
    encode_workers: int = Field(0, ge=0)  # 0 = unset; effective = config.resolve_encode_workers(cli, yaml_value)
    index_type: Literal["hnsw", "flat"] = _RS.index_type
    mode: Literal["hybrid", "semantic", "bm25"] = _RS.mode
    top_k: int = Field(_RS.top_k, ge=1, le=50)
    rrf_k: int = Field(_RS.rrf_k, ge=1)
    semantic_weight: float = Field(_RS.semantic_weight, ge=0.0)
    lexical_weight: float = Field(_RS.lexical_weight, ge=0.0)
    min_semantic_confidence: float = Field(_RS.min_semantic_confidence, ge=0.0, le=1.0)
    min_bm25_confidence: float = Field(_RS.min_bm25_confidence, ge=0.0)
    min_term_coverage: float = Field(_RS.min_term_coverage, ge=0.0, le=1.0)
    confidence: dict[str, ConfidenceThresholds] = Field(default_factory=dict)  # "<encoder>/<corpus>" -> override
    reranker: RerankerSection = Field(default_factory=RerankerSection)

    @field_validator("encoders")
    @classmethod
    def _encoder_keys(cls, value: dict[str, EncoderEntry]) -> dict[str, EncoderEntry]:
        return _check_keys(value, "encoder")

    @model_validator(mode="after")
    def _cross_checks(self) -> RetrieverSection:
        problems: list[tuple[tuple[str, ...], str]] = []
        if self.default_encoder not in self.encoders:
            problems.append(
                (("default_encoder",), f"unknown encoder {self.default_encoder!r}; known: {sorted(self.encoders)}")
            )
        for key in self.confidence:
            encoder, sep, corpus = key.partition("/")
            if not sep or encoder not in self.encoders or corpus not in CORPUS_KEYS:
                problems.append(
                    (
                        ("confidence", key),
                        f"confidence key {key!r} must be '<encoder>/<corpus>' with encoder in {sorted(self.encoders)}"
                        f" and corpus in {list(CORPUS_KEYS)}",
                    )
                )
        if problems:
            raise _LocatedError(problems)
        return self

    def thresholds_for(self, encoder: str, corpus: str) -> ConfidenceThresholds:
        """The calibrated override for (encoder, corpus), else the global defaults (source "default")."""
        override = self.confidence.get(f"{encoder}/{corpus}")
        if override is not None:
            return override
        return ConfidenceThresholds(
            min_semantic=self.min_semantic_confidence,
            min_bm25=self.min_bm25_confidence,
            min_coverage=self.min_term_coverage,
            source="default",
        )


class LLMEntry(_Model):
    gguf: RelPath
    template: Literal["phi2", "chatml", "zephyr"]
    n_ctx: int = Field(2048, ge=256, le=32768)
    n_batch: int = Field(512, ge=1)
    n_layers: int = Field(ge=1)
    max_gpu_layers: int = Field(0, ge=0)
    use_mmap: bool = True
    min_free_ram_mb: int = Field(ge=0)
    mcq_style: Literal["letter", "rationale"] = "letter"
    mcq_max_tokens: int = Field(16, ge=1, le=1024)
    optional: bool = True


def _default_models() -> dict[str, LLMEntry]:
    return {
        "phi2": LLMEntry(gguf=_rel(_P.phi2_gguf), template="phi2", n_layers=32, min_free_ram_mb=2600, optional=False),
        "qwen_med": LLMEntry(
            gguf=_rel(_P.qwen_med_gguf),
            template="chatml",
            n_layers=28,
            min_free_ram_mb=1600,
            mcq_style="rationale",
            mcq_max_tokens=256,
        ),
        "tinyllama": LLMEntry(gguf=_rel(_P.tinyllama_gguf), template="zephyr", n_layers=22, min_free_ram_mb=1000),
    }


_GS = GenerationSettings(n_threads=1, n_gpu_layers=0)  # library defaults of the generation knobs


class LLMSection(_Model):
    default_model: str = "phi2"
    compact_model: str | None = "tinyllama"
    models: dict[str, LLMEntry] = Field(default_factory=_default_models)
    seed: int = _GS.seed
    freeform_temperature: float = Field(_GS.temperature, ge=0.0, le=2.0)
    freeform_max_tokens: int = Field(_GS.max_tokens, ge=1)
    context_safety_margin: int = Field(_GS.context_safety_margin, ge=0)
    max_query_tokens: int = Field(_GS.max_query_tokens, ge=16)
    generation_timeout_s: float = Field(_GS.generation_timeout_s, gt=0)
    lock_wait_timeout_s: float = Field(_GS.lock_wait_timeout_s, gt=0)

    @field_validator("models")
    @classmethod
    def _model_keys(cls, value: dict[str, LLMEntry]) -> dict[str, LLMEntry]:
        return _check_keys(value, "model")

    @model_validator(mode="after")
    def _known_models(self) -> LLMSection:
        problems: list[tuple[tuple[str, ...], str]] = []
        if self.default_model not in self.models:
            problems.append((("default_model",), f"unknown model {self.default_model!r}; known: {sorted(self.models)}"))
        if self.compact_model is not None and self.compact_model not in self.models:
            problems.append((("compact_model",), f"unknown model {self.compact_model!r}; known: {sorted(self.models)}"))
        if problems:
            raise _LocatedError(problems)
        return self


class ApiSection(_Model):
    host: str = "127.0.0.1"
    port: int = Field(8000, ge=1, le=65535)
    allowed_hosts: list[str] = Field(default_factory=lambda: ["127.0.0.1", "localhost"])
    max_query_chars: int = Field(4096, ge=1)


class EdgeConfig(_Model):
    version: Literal[2] = 2
    offline: OfflineSection = Field(default_factory=OfflineSection)
    manifest: ManifestSection = Field(default_factory=ManifestSection)
    hardware: HardwareSection = Field(default_factory=HardwareSection)
    retriever: RetrieverSection = Field(default_factory=RetrieverSection)
    llm: LLMSection = Field(default_factory=LLMSection)
    api: ApiSection = Field(default_factory=ApiSection)

    def resolve(self, rel: str, paths: Paths | None = None) -> Path:
        """Absolute path of a config-relative path: `Paths().root / rel` (independent of the CWD)."""
        return (paths or Paths()).root / _check_rel_path(str(rel))

    def retrieval_settings(self, *, workers: int | None = None) -> RetrievalSettings:
        r = self.retriever
        return RetrievalSettings(
            index_type=r.index_type,
            mode=r.mode,
            top_k=r.top_k,
            max_length=r.max_length,
            encode_workers=resolve_encode_workers(workers, r.encode_workers),
            rrf_k=r.rrf_k,
            semantic_weight=r.semantic_weight,
            lexical_weight=r.lexical_weight,
            min_semantic_confidence=r.min_semantic_confidence,
            min_bm25_confidence=r.min_bm25_confidence,
            min_term_coverage=r.min_term_coverage,
        )

    def rerank_settings(self) -> RerankSettings:
        rr = self.retriever.reranker
        return RerankSettings(candidates=rr.candidates, keep=rr.keep)

    def generation_settings(self, model_id: str, paths: Paths | None = None) -> GenerationSettings:
        """Settings of one configured model. `n_gpu_layers` here is the env override or 0; the hardware-aware value
        comes from `OfflineAssetManager.select_llm` (context/04 section 9)."""
        entry = self.llm.models.get(model_id)
        if entry is None:
            raise ConfigError(
                f"Unknown model {model_id!r}; configured: {sorted(self.llm.models)}.",
                component="edge_config",
                details={"errors": [{"loc": "llm.models", "msg": f"unknown model {model_id!r}"}]},
            )
        gpu_env = resolve_n_gpu_layers()
        return GenerationSettings(
            model_path=self.resolve(entry.gguf, paths),
            n_ctx=entry.n_ctx,
            n_threads=resolve_n_threads(self.hardware.cpu_threads_cap),
            n_gpu_layers=0 if gpu_env is None else gpu_env,
            seed=self.llm.seed,
            temperature=self.llm.freeform_temperature,
            max_tokens=self.llm.freeform_max_tokens,
            mcq_max_tokens=entry.mcq_max_tokens,
            context_safety_margin=self.llm.context_safety_margin,
            max_query_tokens=self.llm.max_query_tokens,
            template=entry.template,
            n_batch=entry.n_batch,
            use_mmap=entry.use_mmap,
            generation_timeout_s=self.llm.generation_timeout_s,
            lock_wait_timeout_s=self.llm.lock_wait_timeout_s,
            mcq_style=entry.mcq_style,
        )


# ------------------------------------------------------------------------------------------------ IO
_YAML_HEADER = """\
# HARNESS-LM edge runtime configuration (schema: context/02 section 8; generated by
# harness_lm.offline_asset_manager.default_edge_config_yaml()). Paths are relative to the repository root.
# retriever.confidence holds the calibrated abstention thresholds per "<encoder>/<corpus>" pair, copied from
# results/confidence_calibration.json (scripts/calibrate_confidence.py); pairs without an entry use the global
# defaults and surfaces warn "uncalibrated".
"""


def default_edge_config_yaml() -> str:
    """YAML text of `EdgeConfig()` (every value explicit); equals the committed `config/edge_config.yaml`."""
    data = EdgeConfig().model_dump(mode="json")
    return _YAML_HEADER + yaml.safe_dump(data, sort_keys=False, default_flow_style=False, allow_unicode=True)


def _loc_str(loc: tuple[Any, ...] | list[Any]) -> str:
    return ".".join(str(part) for part in loc)


def _flatten_errors(exc: ValidationError) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for err in exc.errors():
        loc = tuple(err.get("loc", ()))
        inner = (err.get("ctx") or {}).get("error")
        if isinstance(inner, _LocatedError):
            out.extend({"loc": _loc_str(loc + sub), "msg": msg} for sub, msg in inner.problems)
        else:
            out.append({"loc": _loc_str(loc), "msg": str(err.get("msg", ""))})
    return out


def load_edge_config(path: str | Path | None = None, paths: Paths | None = None) -> EdgeConfig:
    """Load and validate the edge config. `path` None -> `Paths.edge_config` (env HARNESS_LM_CONFIG); a relative
    `path` resolves under the root. A missing file yields `EdgeConfig()` (defaults); YAML or schema errors raise
    `ConfigError` (CONFIG_INVALID) with `details["errors"]` = [{"loc", "msg"}, ...]."""
    p = paths or Paths()
    cfg_path = p.edge_config if path is None else Path(path)
    if not cfg_path.is_absolute():
        cfg_path = p.root / cfg_path
    if not cfg_path.is_file():
        return EdgeConfig()
    where = str(cfg_path)
    try:
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    except (yaml.YAMLError, UnicodeDecodeError) as exc:
        raise ConfigError(
            f"Invalid YAML in {where}: {exc}",
            component="edge_config",
            details={"path": where, "errors": [{"loc": "", "msg": str(exc)}]},
        ) from None
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ConfigError(
            f"{where} must contain a YAML mapping, got {type(raw).__name__}.",
            component="edge_config",
            details={"path": where, "errors": [{"loc": "", "msg": "top level must be a mapping"}]},
        )
    try:
        return EdgeConfig.model_validate(raw)
    except ValidationError as exc:
        errors = _flatten_errors(exc)
        summary = "; ".join(f"{e['loc'] or '<root>'}: {e['msg']}" for e in errors[:5])
        raise ConfigError(
            f"Invalid edge config {where}: {summary}",
            component="edge_config",
            details={"path": where, "errors": errors},
        ) from None
