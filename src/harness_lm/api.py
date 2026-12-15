"""Local loopback FastAPI service exposing offline retrieval, generation, SSE streaming, and telemetry."""

from __future__ import annotations

import argparse
import logging
import os
import re
import sys
import threading
import time
from collections import deque
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import psutil
import uvicorn
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse

from harness_lm.contracts import (
    EdgeError,
    EdgeRuntimeError,
    ErrorCode,
    HealthResponse,
    MetricsResponse,
    RagQueryRequest,
    RagQueryResponse,
    RetrieveRequest,
    RetrieveResponse,
)
from harness_lm.offline_asset_manager.config import (
    enforce_offline_env,
    verify_offline_env_active,
)
from harness_lm.rag_orchestrator import RagOrchestrator

enforce_offline_env()

logger = logging.getLogger(__name__)

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_QUANT_RE = re.compile(r"(Q\d(?:_[A-Z0-9]+)*|F16|F32)", re.IGNORECASE)

_ERROR_HTTP_STATUS: dict[ErrorCode, int] = {
    ErrorCode.VALIDATION_ERROR: 422,
    ErrorCode.CONTEXT_OVERFLOW: 400,
    ErrorCode.OFFLINE_POLICY_VIOLATION: 403,
    ErrorCode.ASSET_MISSING: 503,
    ErrorCode.ASSET_CHECKSUM_MISMATCH: 503,
    ErrorCode.ENGINE_NOT_READY: 503,
    ErrorCode.VRAM_BUDGET_EXCEEDED: 503,
    ErrorCode.RAM_BUDGET_EXCEEDED: 503,
    ErrorCode.INDEX_CORRUPTED: 500,
    ErrorCode.GENERATION_FAILED: 500,
}


def map_error_status(code: ErrorCode) -> int:
    """Map structured EdgeError code deterministically to an HTTP status code."""
    return _ERROR_HTTP_STATUS.get(code, 500)


def _extract_quantization_label(gguf_filename: str) -> str:
    match = _QUANT_RE.search(gguf_filename)
    return match.group(1).upper() if match else "GGUF"


def _percentile(sorted_values: list[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return round(sorted_values[0], 3)
    idx = min(len(sorted_values) - 1, max(0, round((pct / 100.0) * (len(sorted_values) - 1))))
    return round(sorted_values[idx], 3)


def _probe_live_vram_mb(fallback_free_mb: float, fallback_total_mb: float) -> tuple[float, float, float]:
    """Return `(free_vram_mb, total_vram_mb, torch_allocated_peak_mb)` without heavy imports."""
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return fallback_free_mb, fallback_total_mb, 0.0
    try:
        if not torch_mod.cuda.is_available():
            return 0.0, 0.0, 0.0
        free_bytes, total_bytes = torch_mod.cuda.mem_get_info(0)
        peak_bytes = torch_mod.cuda.max_memory_allocated(0)
        return (
            round(float(free_bytes) / (1024.0 * 1024.0), 2),
            round(float(total_bytes) / (1024.0 * 1024.0), 2),
            round(float(peak_bytes) / (1024.0 * 1024.0), 2),
        )
    except (AttributeError, OSError, RuntimeError):
        return fallback_free_mb, fallback_total_mb, 0.0


class RuntimeTelemetryTracker:
    """Thread-safe accumulator for request counters, latency percentiles, and peak VRAM."""

    def __init__(self, cold_start_total_ms: float = 0.0, baseline_free_vram_mb: float = 0.0) -> None:
        self._lock = threading.Lock()
        self.cold_start_total_ms = cold_start_total_ms
        self.baseline_free_vram_mb = baseline_free_vram_mb
        self.requests_total = 0
        self.abstentions_total = 0
        self.errors_total = 0
        self._latencies_ms: deque[float] = deque(maxlen=500)
        self.peak_vram_mb = 0.0

    def record_success(self, wall_ms: float, abstained: bool = False) -> None:
        with self._lock:
            self.requests_total += 1
            if abstained:
                self.abstentions_total += 1
            self._latencies_ms.append(max(0.0, float(wall_ms)))

    def record_error(self) -> None:
        with self._lock:
            self.errors_total += 1

    def snapshot(self, fallback_free_mb: float, fallback_total_mb: float) -> MetricsResponse:
        rss_mb = round(float(psutil.Process().memory_info().rss) / (1024.0 * 1024.0), 2)
        free_vram_mb, total_vram_mb, torch_peak_mb = _probe_live_vram_mb(fallback_free_mb, fallback_total_mb)
        delta_vram_mb = max(0.0, self.baseline_free_vram_mb - free_vram_mb) if total_vram_mb > 0 else 0.0
        with self._lock:
            self.peak_vram_mb = round(max(self.peak_vram_mb, torch_peak_mb, delta_vram_mb), 2)
            sorted_lat = sorted(self._latencies_ms)
            return MetricsResponse(
                requests_total=self.requests_total,
                abstentions_total=self.abstentions_total,
                errors_total=self.errors_total,
                warm_latency_p50_ms=_percentile(sorted_lat, 50.0),
                warm_latency_p95_ms=_percentile(sorted_lat, 95.0),
                cold_start_total_ms=round(self.cold_start_total_ms, 2),
                process_rss_mb=rss_mb,
                peak_vram_mb=self.peak_vram_mb,
            )


def _format_sse_event(event: str, payload_json: str) -> bytes:
    return f"event: {event}\ndata: {payload_json}\n\n".encode()


def _compute_retriever_size_mb(orchestrator: RagOrchestrator) -> float:
    onnx_path, tokenizer_path = orchestrator.asset_manager.resolve_retriever_paths()
    total_bytes = sum(p.stat().st_size for p in (onnx_path, tokenizer_path) if p.exists())
    return round(float(total_bytes) / (1024.0 * 1024.0), 2)


def _require_orchestrator(request: Request) -> RagOrchestrator:
    startup_err: EdgeError | None = getattr(request.app.state, "startup_error", None)
    if startup_err is not None:
        raise EdgeRuntimeError(startup_err)
    orch: RagOrchestrator | None = getattr(request.app.state, "orchestrator", None)
    if orch is None:
        raise EdgeRuntimeError(
            EdgeError(
                code=ErrorCode.ENGINE_NOT_READY,
                component="local-api",
                message="RagOrchestrator has not completed startup initialization.",
                recoverable=True,
            )
        )
    return orch


def _get_tracker(request: Request) -> RuntimeTelemetryTracker:
    tracker: RuntimeTelemetryTracker | None = getattr(request.app.state, "telemetry", None)
    if tracker is None:
        tracker = RuntimeTelemetryTracker()
        request.app.state.telemetry = tracker
    return tracker


def create_app(
    orchestrator_factory: Callable[[], RagOrchestrator] | None = None,
    config_path: Path | str | None = None,
    force_cpu: bool | None = None,
    model_id: str | None = None,
    preload_corpora: tuple[str, ...] = ("demo", "medqa_val"),
) -> FastAPI:
    """Create the configured offline FastAPI application with clean lifespan management."""

    def _default_factory() -> RagOrchestrator:
        resolved_cfg = config_path or os.environ.get("HARNESS_LM_CONFIG_PATH")
        resolved_model = model_id or os.environ.get("HARNESS_LM_MODEL_ID") or None
        resolved_force_cpu = (
            force_cpu
            if force_cpu is not None
            else os.environ.get("HARNESS_LM_FORCE_CPU", "0").strip() in {"1", "true", "True"}
        )
        return RagOrchestrator.from_default_config(
            config_path=resolved_cfg,
            force_cpu=resolved_force_cpu,
            preload_corpora=preload_corpora,
            model_id=resolved_model,
        )

    factory = orchestrator_factory or _default_factory

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        enforce_offline_env()
        application.state.orchestrator = None
        application.state.startup_error = None
        application.state.telemetry = RuntimeTelemetryTracker()
        orch: RagOrchestrator | None = None

        try:
            orch = factory()
            application.state.orchestrator = orch
            hw = orch.asset_manager.hardware
            application.state.telemetry = RuntimeTelemetryTracker(
                cold_start_total_ms=float(orch.cold_start_ms.get("total_ms", 0.0)),
                baseline_free_vram_mb=float(hw.free_vram_mb),
            )
            logger.info(
                "local-api initialized (model=%s, device=%s, total_cold_ms=%.2f).",
                orch.llm_engine.model_id,
                orch.llm_engine.device_mode,
                orch.cold_start_ms.get("total_ms", 0.0),
            )
        except EdgeRuntimeError as exc:
            application.state.startup_error = exc.error
            application.state.telemetry.record_error()
            logger.error("local-api startup failed with EdgeError: %s", exc.error.model_dump())

        try:
            yield
        finally:
            if orch is not None:
                orch.close()
            application.state.orchestrator = None
            logger.info("local-api lifespan closed cleanly.")

    fastapi_app = FastAPI(
        title="HARNESS-LM Offline Edge API",
        version="2.0.0",
        docs_url="/docs",
        redoc_url=None,
        lifespan=lifespan,
    )

    @fastapi_app.exception_handler(EdgeRuntimeError)
    async def _edge_error_handler(request: Request, exc: EdgeRuntimeError) -> JSONResponse:
        _get_tracker(request).record_error()
        return JSONResponse(status_code=map_error_status(exc.error.code), content=exc.error.model_dump())

    @fastapi_app.exception_handler(RequestValidationError)
    async def _validation_error_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
        _get_tracker(request).record_error()
        payload = EdgeError(
            code=ErrorCode.VALIDATION_ERROR,
            component="local-api",
            message="Request payload failed schema validation.",
            recoverable=True,
            details={"errors": exc.errors()},
        )
        return JSONResponse(status_code=422, content=payload.model_dump())

    @fastapi_app.get("/health", response_model=HealthResponse)
    def get_health(request: Request) -> HealthResponse:
        orch = _require_orchestrator(request)
        hw = orch.asset_manager.hardware
        free_vram_mb, total_vram_mb, _ = _probe_live_vram_mb(hw.free_vram_mb, hw.total_vram_mb)
        rss_mb = round(float(psutil.Process().memory_info().rss) / (1024.0 * 1024.0), 2)
        status = "ok" if orch.asset_manager.manifest_report.all_required_valid else "degraded"
        return HealthResponse(
            status=status,
            offline_mode=verify_offline_env_active(orch.asset_manager.config.offline),
            active_profile=hw.profile_name,
            loaded_retriever=orch.asset_manager.config.retriever.default_variant,
            retriever_size_mb=_compute_retriever_size_mb(orch),
            loaded_llm=orch.llm_engine.model_id,
            llm_quantization=_extract_quantization_label(orch.llm_engine.gguf_path.name),
            device_mode=orch.llm_engine.device_mode,
            n_ctx=orch.llm_engine.n_ctx,
            loaded_corpora=orch.retriever.get_store_counts(),
            process_rss_mb=rss_mb,
            free_vram_mb=free_vram_mb,
            total_vram_mb=total_vram_mb,
            cold_start_ms=dict(orch.cold_start_ms),
        )

    @fastapi_app.get("/metrics", response_model=MetricsResponse)
    def get_metrics(request: Request) -> MetricsResponse:
        orch = getattr(request.app.state, "orchestrator", None)
        tracker = _get_tracker(request)
        if orch is None:
            return tracker.snapshot(0.0, 0.0)
        hw = orch.asset_manager.hardware
        return tracker.snapshot(hw.free_vram_mb, hw.total_vram_mb)

    @fastapi_app.post("/retrieve", response_model=RetrieveResponse)
    def post_retrieve(request: Request, payload: RetrieveRequest) -> RetrieveResponse:
        orch = _require_orchestrator(request)
        tracker = _get_tracker(request)
        t0 = time.perf_counter()
        response = orch.retriever.retrieve(payload)
        tracker.record_success((time.perf_counter() - t0) * 1000.0, abstained=False)
        return response

    @fastapi_app.post("/query", response_model=None)
    def post_query(request: Request, payload: RagQueryRequest) -> RagQueryResponse | StreamingResponse:
        orch = _require_orchestrator(request)
        tracker = _get_tracker(request)

        if not payload.stream:
            t0 = time.perf_counter()
            response = orch.query(payload)
            tracker.record_success((time.perf_counter() - t0) * 1000.0, abstained=response.abstained)
            return response

        def _event_stream() -> Iterator[bytes]:
            t0 = time.perf_counter()
            try:
                for item in orch.stream_query(payload):
                    event_name = str(item["event"])
                    data_model: Any = item["data"]
                    if event_name == "final":
                        tracker.record_success(
                            (time.perf_counter() - t0) * 1000.0,
                            abstained=bool(getattr(data_model, "abstained", False)),
                        )
                    yield _format_sse_event(event_name, data_model.model_dump_json())
            except EdgeRuntimeError as exc:
                tracker.record_error()
                yield _format_sse_event("error", exc.error.model_dump_json())

        return StreamingResponse(
            _event_stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return fastapi_app


def validate_bind_host(host: str, allow_non_loopback: bool = False) -> str:
    """Enforce loopback binding (127.0.0.1/localhost/::1) unless explicitly overridden."""
    normalized = host.strip().lower()
    if normalized not in _LOOPBACK_HOSTS and not allow_non_loopback:
        raise EdgeRuntimeError(
            EdgeError(
                code=ErrorCode.VALIDATION_ERROR,
                component="local-api",
                message=(
                    f"Refusing non-loopback bind host '{host}'. "
                    "Pass allow_non_loopback=True (--allow-non-loopback) to override."
                ),
                recoverable=True,
                details={"host": host, "allowed": sorted(_LOOPBACK_HOSTS)},
            )
        )
    return host.strip()


def run_server(
    host: str = "127.0.0.1",
    port: int = 8000,
    allow_non_loopback: bool = False,
) -> None:
    """Launch Uvicorn bound cleanly to verified loopback host."""
    enforce_offline_env()
    safe_host = validate_bind_host(host, allow_non_loopback=allow_non_loopback)
    uvicorn.run(
        create_app(),
        host=safe_host,
        port=port,
        log_level="info",
        access_log=False,
    )


app = create_app()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run HARNESS-LM air-gapped local FastAPI backend.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--allow-non-loopback", action="store_true")
    args = parser.parse_args(argv)
    run_server(host=args.host, port=args.port, allow_non_loopback=args.allow_non_loopback)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
