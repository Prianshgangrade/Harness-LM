"""Pure HTTP/SSE client for edge-dashboard communicating exclusively with local-api."""

from __future__ import annotations

import json
import os
from collections.abc import Iterable, Iterator
from typing import Any
from urllib.parse import urlparse

import httpx

from harness_lm.contracts import (
    EdgeError,
    EdgeRuntimeError,
    ErrorCode,
    HealthResponse,
    LLMStreamDelta,
    MetricsResponse,
    RagQueryRequest,
    RagQueryResponse,
    RetrieveRequest,
    RetrieveResponse,
)

for _k, _v in (
    ("HF_HUB_OFFLINE", "1"),
    ("TRANSFORMERS_OFFLINE", "1"),
    ("HF_DATASETS_OFFLINE", "1"),
    ("HF_HUB_DISABLE_TELEMETRY", "1"),
    ("STREAMLIT_BROWSER_GATHER_USAGE_STATS", "false"),
):
    os.environ[_k] = _v

DEFAULT_LOCAL_API_URL = "http://127.0.0.1:8000"
_ALLOWED_LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def validate_local_api_url(url: str) -> str:
    """Ensure dashboard points strictly to a loopback local-api URL."""
    parsed = urlparse(url.strip())
    host = (parsed.hostname or "").lower()
    if parsed.scheme not in {"http", "https"} or host not in _ALLOWED_LOCAL_HOSTS:
        raise EdgeRuntimeError(
            EdgeError(
                code=ErrorCode.OFFLINE_POLICY_VIOLATION,
                component="edge-dashboard",
                message=f"Dashboard refuses non-loopback backend URL '{url}'.",
                recoverable=False,
                details={"url": url, "allowed_hosts": sorted(_ALLOWED_LOCAL_HOSTS)},
            )
        )
    return url.rstrip("/")


def parse_sse_stream_lines(lines: Iterable[str]) -> Iterator[tuple[str, Any]]:
    """Parse SSE `event:` / `data:` lines from POST /query into typed contract objects."""
    current_event = "message"
    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        if line.startswith("event:"):
            current_event = line.split(":", 1)[1].strip()
            continue
        if not line.startswith("data:"):
            continue
        payload = json.loads(line.split(":", 1)[1].strip())
        if current_event == "retrieval":
            yield "retrieval", RetrieveResponse.model_validate(payload)
        elif current_event == "delta":
            yield "delta", LLMStreamDelta.model_validate(payload)
        elif current_event == "final":
            yield "final", RagQueryResponse.model_validate(payload)
        elif current_event == "error":
            err = EdgeError.model_validate(payload)
            raise EdgeRuntimeError(err)


class LocalApiClient:
    """Thin loopback HTTP client isolating Streamlit UI from inference runtimes."""

    def __init__(
        self,
        base_url: str | None = None,
        timeout_sec: float = 120.0,
        client_override: httpx.Client | None = None,
    ) -> None:
        raw_url = base_url or os.environ.get("HARNESS_LM_API_URL", DEFAULT_LOCAL_API_URL)
        self.base_url = validate_local_api_url(raw_url)
        self.timeout_sec = timeout_sec
        self._client_override = client_override

    def _build_client(self) -> tuple[httpx.Client, bool]:
        if self._client_override is not None:
            return self._client_override, False
        return (
            httpx.Client(
                base_url=self.base_url,
                timeout=httpx.Timeout(self.timeout_sec, connect=2.5),
                trust_env=False,
            ),
            True,
        )

    @staticmethod
    def _raise_for_api_error(response: httpx.Response) -> None:
        if response.status_code < 400:
            return
        try:
            body = response.json()
            if isinstance(body, dict) and {"code", "message", "component"} <= body.keys():
                raise EdgeRuntimeError(EdgeError.model_validate(body))
        except ValueError:
            pass
        raise EdgeRuntimeError(
            EdgeError(
                code=ErrorCode.ENGINE_NOT_READY if response.status_code >= 500 else ErrorCode.VALIDATION_ERROR,
                component="edge-dashboard",
                message=f"local-api returned HTTP {response.status_code}: {response.text[:240]}",
                recoverable=True,
                details={"status_code": response.status_code},
            )
        )

    def fetch_health(self) -> HealthResponse:
        client, should_close = self._build_client()
        try:
            res = client.get("/health")
            self._raise_for_api_error(res)
            return HealthResponse.model_validate(res.json())
        finally:
            if should_close:
                client.close()

    def fetch_metrics(self) -> MetricsResponse:
        client, should_close = self._build_client()
        try:
            res = client.get("/metrics")
            self._raise_for_api_error(res)
            return MetricsResponse.model_validate(res.json())
        finally:
            if should_close:
                client.close()

    def retrieve(self, request: RetrieveRequest) -> RetrieveResponse:
        client, should_close = self._build_client()
        try:
            res = client.post("/retrieve", json=request.model_dump())
            self._raise_for_api_error(res)
            return RetrieveResponse.model_validate(res.json())
        finally:
            if should_close:
                client.close()

    def query(self, request: RagQueryRequest) -> RagQueryResponse:
        client, should_close = self._build_client()
        try:
            payload = request.model_copy(update={"stream": False}).model_dump()
            res = client.post("/query", json=payload)
            self._raise_for_api_error(res)
            return RagQueryResponse.model_validate(res.json())
        finally:
            if should_close:
                client.close()

    def stream_query(self, request: RagQueryRequest) -> Iterator[tuple[str, Any]]:
        client, should_close = self._build_client()
        try:
            payload = request.model_copy(update={"stream": True}).model_dump()
            with client.stream("POST", "/query", json=payload) as stream_res:
                self._raise_for_api_error(stream_res)
                yield from parse_sse_stream_lines(stream_res.iter_lines())
        finally:
            if should_close:
                client.close()


def format_profiler_history_row(resp: RagQueryResponse, metrics: MetricsResponse | None = None) -> dict[str, Any]:
    """Flatten query telemetry into a compact chart/table row for Streamlit profiler."""
    lat = resp.latency
    return {
        "Query": resp.query[:44] + ("..." if len(resp.query) > 44 else ""),
        "Abstained": resp.abstained,
        "Retrieval (ms)": round(lat.retrieval_ms, 2),
        "TTFT (ms)": round(lat.ttft_ms, 2),
        "Gen (ms)": round(lat.llm_generation_ms, 2),
        "Total (ms)": round(lat.total_ms, 2),
        "Speed (tok/s)": round(lat.tokens_per_sec, 2),
        "Prompt / n_ctx": f"{resp.prompt_tokens_used} / {resp.n_ctx}",
        "RSS (MB)": round(metrics.process_rss_mb, 1) if metrics is not None else 0.0,
        "Peak VRAM (MB)": round(metrics.peak_vram_mb, 1) if metrics is not None else 0.0,
    }
