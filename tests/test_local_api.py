"""Tests of the api area: `harness_lm.local_api` (feature ids API-001 .. API-004; marker `api`).

The app is exercised with Starlette's TestClient (httpx) on base URL http://127.0.0.1:8000 (TrustedHost), around
either a real retrieval-only / fake-generator `RagOrchestrator` over the 8-doc `demo` corpus (fake encoder, temp
`HARNESS_LM_ROOT`) or a scripted fake orchestrator for error paths. API-003's disconnect test drives the ASGI app
directly with an `http.disconnect` message and a real `EdgeLLMEngine` over the fake `llama_cpp` module.
"""

from __future__ import annotations

import inspect
import json
import logging
import socket
import time
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("fastapi", reason="needs the api extra: pip install -e '.[api,dev]'")
pytest.importorskip("httpx", reason="needs httpx (dev extra)")

import anyio  # noqa: E402
from conftest import FakeGenerator, ProgressFakeEncoder, write_fake_gguf  # noqa: E402
from fastapi.routing import APIRoute  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from harness_lm import config  # noqa: E402
from harness_lm.config import MAX_REQUEST_BYTES, Paths, RetrievalSettings  # noqa: E402
from harness_lm.contracts import (  # noqa: E402
    EdgeError,
    HealthResponse,
    MetricsResponse,
    RagQueryResponse,
    RetrieveResponse,
)
from harness_lm.edge_llm_engine import EdgeLLMEngine  # noqa: E402
from harness_lm.errors import (  # noqa: E402
    ConfigError,
    ContextOverflowError,
    CorpusUnavailableError,
    EngineNotReadyError,
    ErrorCode,
    GenerationError,
    GenerationTimeoutError,
)
from harness_lm.hybrid_retriever import HybridRetriever, IndexBuildReport  # noqa: E402
from harness_lm.local_api import app as app_module  # noqa: E402
from harness_lm.local_api import create_app, port_available, serve, validate_bind_host  # noqa: E402
from harness_lm.offline_asset_manager import ConfidenceThresholds, EdgeConfig, OfflineAssetManager  # noqa: E402
from harness_lm.offline_asset_manager.edge_config import ApiSection, RetrieverSection  # noqa: E402
from harness_lm.rag_orchestrator import RagOrchestrator, StreamEvent  # noqa: E402

pytestmark = pytest.mark.api

DEMO = config.CORPUS_DEMO
IN_QUERY = "dynamic quantization converts weights to INT8"
BASE_URL = "http://127.0.0.1:8000"
LEXICAL = ConfidenceThresholds(min_semantic=1.0, min_bm25=0.5, min_coverage=0.5, source="test")


# ------------------------------------------------------------------------------------------------ helpers
def _config(**api: Any) -> EdgeConfig:
    retriever = RetrieverSection(confidence={f"medqa_ft/{DEMO}": LEXICAL})
    return EdgeConfig(retriever=retriever, api=ApiSection(**api)) if api else EdgeConfig(retriever=retriever)


def _orc(root: Path, engine: Any = None, cfg: EdgeConfig | None = None) -> RagOrchestrator:
    assets = OfflineAssetManager(cfg or _config(), paths=Paths(root=root))
    enc = ProgressFakeEncoder()
    retriever = HybridRetriever(
        assets,
        settings=RetrievalSettings(encode_workers=1, index_type="flat"),  # type: ignore[arg-type]
        encoder_factory=lambda key: enc,
    )
    return RagOrchestrator(assets, retriever, engine, llm_reason="" if engine else "no GGUF installed (test)")


def _client(app: Any, base_url: str = BASE_URL) -> TestClient:
    return TestClient(app, base_url=base_url)


def _err(resp: Any) -> EdgeError:
    return EdgeError.model_validate(resp.json())


def _sse(text: str) -> list[tuple[str, Any]]:
    """Parse SSE frames; asserts the framing (`event:` line + exactly one one-line `data:` JSON per frame)."""
    events: list[tuple[str, Any]] = []
    for frame in text.split("\n\n"):
        if not frame.strip():
            continue
        lines = frame.split("\n")
        assert len(lines) == 2, frame
        assert lines[0].startswith("event: ") and lines[1].startswith("data: "), frame
        events.append((lines[0][len("event: ") :], json.loads(lines[1][len("data: ") :])))
    return events


def _health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        mode="full",
        model_id="phi2",
        llm_reason="",
        default_corpus="medqa-memory",
        corpus_fallback=False,
        loaded_indexes={},
        indexes_building=[],
        confidence_calibrated=True,
        manifest_present=False,
        strict=False,
        offline_env=True,
        socket_guard=False,
        rss_mb=1.0,
        peak_rss_mb=1.0,
        cold_start_ms={},
        warnings=[],
    )


class FakeOrchestrator:
    """Scripted orchestrator: `error` is raised by retrieve/query/stream_query; `events` is what stream_query yields
    (an exception instance in the list is raised at that point)."""

    def __init__(self, *, error: BaseException | None = None, events: list[Any] | None = None) -> None:
        self.error = error
        self.events = events or []
        self.calls: list[str] = []
        self.closed = 0
        self.stream_closed = False

    def health(self) -> HealthResponse:
        self.calls.append("health")
        return _health()

    def metrics(self) -> MetricsResponse:
        self.calls.append("metrics")
        return MetricsResponse(
            requests_total=0,
            queries_total=0,
            retrievals_total=0,
            abstentions_total=0,
            errors_total=0,
            warm_query_ms={},
            ttft_ms={},
            tokens_per_s={},
            cold_start_ms={},
            rss_mb=1.0,
            peak_rss_mb=1.0,
        )

    def retrieve(self, request: Any) -> Any:
        self.calls.append("retrieve")
        if self.error:
            raise self.error
        raise AssertionError("not scripted")

    def query(self, request: Any) -> Any:
        self.calls.append("query")
        if self.error:
            raise self.error
        raise AssertionError("not scripted")

    def stream_query(self, request: Any) -> Iterator[StreamEvent]:
        self.calls.append("stream_query")
        if self.error:
            raise self.error

        def gen() -> Iterator[StreamEvent]:
            try:
                for item in self.events:
                    if isinstance(item, BaseException):
                        raise item
                    yield item
            finally:
                self.stream_closed = True

        return gen()

    def close(self) -> None:
        self.closed += 1


def _retrieval(orc_root: Path) -> RetrieveResponse:
    from harness_lm.contracts import RetrieveRequest

    orc = _orc(orc_root)
    try:
        return orc.retrieve(RetrieveRequest(query=IN_QUERY, corpus=DEMO, top_k=2))
    finally:
        orc.close()


# ================================================================================================ API-001
def test_API_001_health_metrics_retrieve_without_engine_and_query_503(tmp_root: Path) -> None:
    orc = _orc(tmp_root)  # retrieval-only: no engine
    with _client(create_app(orc)) as client:
        r = client.get("/health")
        assert r.status_code == 200
        health = HealthResponse.model_validate(r.json())
        assert "indexes_building" in r.json() and "confidence_calibrated" in r.json()
        assert health.status == "degraded" and health.mode == "retrieval_only"
        assert health.llm_reason == "no GGUF installed (test)"

        r = client.get("/metrics")
        assert r.status_code == 200
        MetricsResponse.model_validate(r.json())

        r = client.post("/retrieve", json={"query": IN_QUERY, "corpus": DEMO, "top_k": 3})
        assert r.status_code == 200, r.text
        retrieved = RetrieveResponse.model_validate(r.json())
        assert retrieved.corpus == DEMO and len(retrieved.passages) == 3

        for stream in (False, True):
            r = client.post("/query", json={"query": IN_QUERY, "corpus": DEMO, "stream": stream})
            assert r.status_code == 503, r.text
            assert r.headers["content-type"].startswith("application/json")
            assert _err(r).code == ErrorCode.ENGINE_NOT_READY

        r = client.get("/health")
        assert r.json()["loaded_indexes"]  # the demo index is now loaded
        assert client.get("/metrics").json()["retrievals_total"] >= 1
    assert orc.close  # injected orchestrator: the app does not own it


def test_API_001_every_route_handler_is_plain_def(tmp_root: Path) -> None:
    app = create_app(FakeOrchestrator(), config=_config())
    routes = [r for r in app.routes if isinstance(r, APIRoute)]
    assert {r.path for r in routes} >= {"/health", "/metrics", "/retrieve", "/query"}
    for route in routes:
        assert not inspect.iscoroutinefunction(route.endpoint), route.path
        assert inspect.isfunction(route.endpoint), route.path


def test_API_001_query_returns_rag_response_with_fake_generator(tmp_root: Path) -> None:
    raw = "INT8 weights [1] save memory."
    orc = _orc(tmp_root, FakeGenerator(replies=[raw], model_id="phi2"))
    with _client(create_app(orc)) as client:
        r = client.post("/query", json={"query": IN_QUERY, "corpus": DEMO, "top_k": 2})
        assert r.status_code == 200, r.text
        resp = RagQueryResponse.model_validate(r.json())
        assert resp.answer == raw and resp.cited_indices == [1] and len(resp.sources) == 2 and resp.disclaimer
    orc.close()


def test_API_001_factory_orchestrator_is_created_lazily_and_closed_at_shutdown() -> None:
    fake = FakeOrchestrator()
    made: list[FakeOrchestrator] = []

    def factory() -> FakeOrchestrator:
        made.append(fake)
        return fake

    app = create_app(config=_config(), orchestrator_factory=factory)  # type: ignore[arg-type]
    assert made == []
    with _client(app) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/metrics").status_code == 200
    assert made == [fake] and fake.closed == 1


# ================================================================================================ API-002
@pytest.mark.parametrize(
    "body",
    [{}, {"query": "   "}, {"query": IN_QUERY, "top_k": 0}, {"query": IN_QUERY, "unknown": 1}, {"query": 3}],
)
def test_API_002_invalid_body_is_422_validation_error(body: dict) -> None:
    fake = FakeOrchestrator()
    with _client(create_app(fake, config=_config())) as client:
        for path in ("/retrieve", "/query"):
            r = client.post(path, json=body)
            assert r.status_code == 422, (path, r.text)
            err = _err(r)
            assert err.code == ErrorCode.VALIDATION_ERROR
            assert isinstance(err.details.get("errors"), list) and err.details["errors"]
            assert all({"loc", "msg"} <= set(e) for e in err.details["errors"])
    assert fake.calls == []


def test_API_002_malformed_json_and_too_long_query_are_422() -> None:
    fake = FakeOrchestrator()
    app = create_app(fake, config=_config(max_query_chars=10))
    with _client(app) as client:
        r = client.post("/retrieve", content=b'{"query": ', headers={"content-type": "application/json"})
        assert r.status_code == 422 and _err(r).code == ErrorCode.VALIDATION_ERROR
        r = client.post("/retrieve", json={"query": "x" * 11})
        assert r.status_code == 422 and _err(r).details["errors"][0]["loc"] == "body.query"
    assert fake.calls == []


@pytest.mark.parametrize("corpus", ["../x.txt", "C:/x.txt", "C:\\x.txt", "/etc/passwd", "data/x.txt"])
def test_API_002_corpus_path_is_rejected_without_reading_a_file(
    corpus: str, tmp_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    opened: list[str] = []
    real_open = Path.open

    def spy_open(self: Path, *args: Any, **kwargs: Any) -> Any:
        if "x.txt" in str(self) or "passwd" in str(self):
            opened.append(str(self))
        return real_open(self, *args, **kwargs)

    (tmp_root / "x.txt").write_text("secret corpus\n", encoding="utf-8")
    monkeypatch.setattr(Path, "open", spy_open)
    fake = FakeOrchestrator()
    with _client(create_app(fake, config=_config())) as client:
        for path in ("/retrieve", "/query"):
            r = client.post(path, json={"query": IN_QUERY, "corpus": corpus})
            assert r.status_code == 422, r.text
            assert _err(r).code == ErrorCode.VALIDATION_ERROR
    assert fake.calls == [] and opened == []


def test_API_002_unregistered_custom_or_unavailable_corpus_is_404(tmp_root: Path) -> None:
    orc = _orc(tmp_root)
    with _client(create_app(orc)) as client:
        for corpus in ("custom-0123456789ab", "med-knowledge"):  # med-knowledge is not built in the temp root
            r = client.post("/retrieve", json={"query": IN_QUERY, "corpus": corpus})
            assert r.status_code == 404, r.text
            assert _err(r).code == ErrorCode.CORPUS_UNAVAILABLE
    orc.close()


@pytest.mark.parametrize(
    ("exc", "status", "code"),
    [
        (ContextOverflowError("prompt does not fit"), 413, ErrorCode.CONTEXT_OVERFLOW),
        (GenerationTimeoutError("took too long"), 504, ErrorCode.GENERATION_TIMEOUT),
        (EngineNotReadyError("no llm"), 503, ErrorCode.ENGINE_NOT_READY),
        (CorpusUnavailableError("missing"), 404, ErrorCode.CORPUS_UNAVAILABLE),
        (GenerationError("llama failed"), 500, ErrorCode.GENERATION_FAILED),
    ],
)
def test_API_002_harness_errors_map_to_status(exc: Exception, status: int, code: ErrorCode) -> None:
    with _client(create_app(FakeOrchestrator(error=exc), config=_config())) as client:
        r = client.post("/query", json={"query": IN_QUERY})
        assert r.status_code == status, r.text
        err = _err(r)
        assert err.code == code and err.message == exc.message  # type: ignore[attr-defined]


def test_API_002_asset_errors_are_503() -> None:
    from harness_lm.errors import AssetError

    for code in (ErrorCode.ASSET_MISSING, ErrorCode.ASSET_CHECKSUM_MISMATCH, ErrorCode.MANIFEST_INVALID):
        with _client(create_app(FakeOrchestrator(error=AssetError("bad", code=code)), config=_config())) as client:
            r = client.post("/retrieve", json={"query": IN_QUERY})
            assert r.status_code == 503 and _err(r).code == code


def test_API_002_unexpected_error_is_500_without_leaking(caplog: pytest.LogCaptureFixture) -> None:
    secret = "secret-detail C:/Users/someone/token.txt"
    app = create_app(FakeOrchestrator(error=RuntimeError(secret)), config=_config())
    with _client(app) as client, caplog.at_level(logging.ERROR, logger="harness_lm.local_api.app"):
        r = client.post("/query", json={"query": IN_QUERY})
    assert r.status_code == 500
    err = _err(r)
    assert err.code == ErrorCode.INTERNAL_ERROR and err.message == "internal error"
    assert secret not in r.text and "Traceback" not in r.text and "RuntimeError" not in r.text
    assert any(secret in rec.getMessage() or rec.exc_info for rec in caplog.records)  # logged server-side only


def test_API_002_body_over_64_kib_is_413_also_when_chunked() -> None:
    fake = FakeOrchestrator()
    big = json.dumps({"query": "x" * (MAX_REQUEST_BYTES + 10)}).encode()
    with _client(create_app(fake, config=_config())) as client:
        r = client.post("/query", content=big, headers={"content-type": "application/json"})
        assert r.status_code == 413
        assert _err(r).code == ErrorCode.VALIDATION_ERROR and _err(r).details == {"limit": MAX_REQUEST_BYTES}

        def chunks() -> Iterator[bytes]:
            for i in range(0, len(big), 4096):
                yield big[i : i + 4096]

        r = client.post("/query", content=chunks(), headers={"content-type": "application/json"})
        assert r.status_code == 413 and _err(r).details == {"limit": MAX_REQUEST_BYTES}
        # just under the limit passes the middleware (and then fails validation: query too long)
        r = client.post(
            "/query", content=big[: MAX_REQUEST_BYTES - 2] + b'"}', headers={"content-type": "application/json"}
        )
        assert r.status_code == 422
    assert fake.calls == []


def test_API_002_chunked_body_limit_at_asgi_level() -> None:
    """No Content-Length header at all: the middleware counts the http.request messages."""
    fake = FakeOrchestrator()
    app = create_app(fake, config=_config())
    piece = b"x" * 8192
    received = {"n": 0}

    async def drive() -> list[dict]:
        async def receive() -> dict:
            received["n"] += 1
            return {"type": "http.request", "body": piece, "more_body": True}

        sent: list[dict] = []

        async def send(message: dict) -> None:
            sent.append(message)

        await app(_scope("/query", content_length=None), receive, send)
        return sent

    sent = anyio.run(drive)
    assert sent[0]["status"] == 413
    assert received["n"] == MAX_REQUEST_BYTES // len(piece) + 1  # stopped at the first message over the limit
    assert fake.calls == []


def test_API_002_content_type_and_origin_checks() -> None:
    fake = FakeOrchestrator()
    with _client(create_app(fake, config=_config())) as client:
        r = client.post("/retrieve", content=json.dumps({"query": IN_QUERY}), headers={"content-type": "text/plain"})
        assert r.status_code == 415 and _err(r).code == ErrorCode.VALIDATION_ERROR
        r = client.post("/retrieve", content=json.dumps({"query": IN_QUERY}))  # no content type
        assert r.status_code == 415
        r = client.get("/health", headers={"origin": "http://evil.example"})
        assert r.status_code == 403 and _err(r).code == ErrorCode.VALIDATION_ERROR
        r = client.post("/query", json={"query": IN_QUERY}, headers={"origin": "http://127.0.0.1.evil.example"})
        assert r.status_code == 403
        assert fake.calls == []
        for origin in ("http://127.0.0.1:8501", "http://localhost:8501", "http://[::1]:8501"):
            r = client.get("/health", headers={"origin": origin})
            assert r.status_code == 200, origin
        r = client.post(
            "/query",
            json={"query": IN_QUERY},
            headers={"origin": "http://127.0.0.1:8501", "content-type": "application/json; charset=utf-8"},
        )
        assert r.status_code == 500  # passed every middleware; the fake orchestrator is not scripted


# ================================================================================================ API-003
def test_API_003_sse_stream_retrieval_tokens_done(tmp_root: Path) -> None:
    raw = "INT8 weights [1] save\nmemory."
    orc = _orc(tmp_root, FakeGenerator(replies=[raw], model_id="phi2"))
    with _client(create_app(orc)) as client:
        r = client.post("/query", json={"query": IN_QUERY, "corpus": DEMO, "top_k": 2, "stream": True})
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/event-stream")
        events = _sse(r.text)
    orc.close()
    kinds = [k for k, _ in events]
    assert kinds[0] == "retrieval" and kinds[-1] == "done" and set(kinds[1:-1]) == {"token"} and len(kinds) > 3
    RetrieveResponse.model_validate(events[0][1])
    done = RagQueryResponse.model_validate(events[-1][1])
    tokens = [d["text"] for k, d in events if k == "token"]
    assert done.answer == "".join(tokens) == raw and done.cited_indices == [1]


def _token_events() -> list[Any]:
    retrieval = RetrieveResponse.model_construct(query="q")
    return [StreamEvent("retrieval", retrieval), StreamEvent("token", "Hello")]


@pytest.mark.parametrize(
    ("exc", "code"),
    [
        (RuntimeError("secret boom /home/x"), ErrorCode.INTERNAL_ERROR),
        (GenerationError("llama failed"), ErrorCode.GENERATION_FAILED),
        (GenerationTimeoutError("too slow"), ErrorCode.GENERATION_TIMEOUT),
    ],
)
def test_API_003_exception_after_first_token_is_one_final_error_event(exc: Exception, code: ErrorCode) -> None:
    fake = FakeOrchestrator(events=[*_token_events(), exc, StreamEvent("token", "never")])
    with _client(create_app(fake, config=_config())) as client:
        r = client.post("/query", json={"query": IN_QUERY, "stream": True})
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    events = _sse(r.text)
    assert [k for k, _ in events] == ["retrieval", "token", "error"]
    err = EdgeError.model_validate(events[-1][1])
    assert err.code == code
    if code == ErrorCode.INTERNAL_ERROR:
        assert err.message == "internal error" and "secret" not in r.text and "Traceback" not in r.text
    assert fake.stream_closed


def test_API_003_error_before_streaming_is_a_json_error(tmp_root: Path) -> None:
    # raised by stream_query itself
    with _client(create_app(FakeOrchestrator(error=EngineNotReadyError("no llm")), config=_config())) as client:
        r = client.post("/query", json={"query": IN_QUERY, "stream": True})
        assert r.status_code == 503 and _err(r).code == ErrorCode.ENGINE_NOT_READY
    # raised when the first event is pulled (retrieval fails)
    fake = FakeOrchestrator(events=[CorpusUnavailableError("corpus missing")])
    with _client(create_app(fake, config=_config())) as client:
        r = client.post("/query", json={"query": IN_QUERY, "stream": True})
        assert r.status_code == 404 and r.headers["content-type"].startswith("application/json")
        assert _err(r).code == ErrorCode.CORPUS_UNAVAILABLE
    assert fake.stream_closed
    # a real orchestrator with an engine and an unregistered custom corpus
    orc = _orc(tmp_root, FakeGenerator(model_id="phi2"))
    with _client(create_app(orc)) as client:
        r = client.post("/query", json={"query": IN_QUERY, "corpus": "custom-0123456789ab", "stream": True})
        assert r.status_code == 404 and _err(r).code == ErrorCode.CORPUS_UNAVAILABLE
    orc.close()


def _scope(path: str, *, content_length: int | None) -> dict:
    headers = [(b"host", b"127.0.0.1:8000"), (b"content-type", b"application/json")]
    if content_length is not None:
        headers.append((b"content-length", str(content_length).encode()))
    return {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "query_string": b"",
        "root_path": "",
        "headers": headers,
        "client": ("127.0.0.1", 50000),
        "server": ("127.0.0.1", 8000),
    }


def test_API_003_client_disconnect_cancels_generation_and_frees_lock(tmp_root: Path, fake_llama_cpp, tmp_path) -> None:
    fake_llama_cpp.reply = " ".join(f"word{i}" for i in range(400))
    fake_llama_cpp.piece_delay_s = 0.01
    engine = EdgeLLMEngine(write_fake_gguf(tmp_path / "fake.gguf"), model_id="phi2", n_ctx=2048, timeout_s=30.0)
    orc = _orc(tmp_root, engine)
    app = create_app(orc)
    body = json.dumps({"query": IN_QUERY, "corpus": DEMO, "top_k": 2, "stream": True, "max_tokens": 1024}).encode()
    sent: list[dict] = []

    async def drive() -> None:
        first_token = anyio.Event()
        state = {"request_sent": False}

        async def receive() -> dict:
            if not state["request_sent"]:
                state["request_sent"] = True
                return {"type": "http.request", "body": body, "more_body": False}
            await first_token.wait()
            return {"type": "http.disconnect"}

        async def send(message: dict) -> None:
            sent.append(message)
            if message["type"] == "http.response.body" and b"event: token" in message.get("body", b""):
                first_token.set()

        with anyio.fail_after(20):
            await app(_scope("/query", content_length=len(body)), receive, send)

    try:
        anyio.run(drive)
        assert sent[0]["type"] == "http.response.start" and sent[0]["status"] == 200
        stream = b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body").decode()
        assert "event: retrieval" in stream and "event: token" in stream
        assert "event: done" not in stream and "event: error" not in stream

        assert engine._lock.acquire(timeout=2.0), "engine lock still held 2 s after the client disconnected"
        engine._lock.release()
        deadline = time.monotonic() + 2.0
        while (engine.last_stats is None or engine.last_stats.finish_reason != "cancelled") and (
            time.monotonic() < deadline
        ):
            time.sleep(0.01)
        assert engine.last_stats is not None and engine.last_stats.finish_reason == "cancelled"
        assert engine.last_stats.completion_tokens < 400
    finally:
        orc.close()


# ================================================================================================ API-004
def test_API_004_bind_host_defaults_to_loopback_and_refuses_others(caplog: pytest.LogCaptureFixture) -> None:
    assert EdgeConfig().api.host == "127.0.0.1"
    assert inspect.signature(serve).parameters  # lazy wrapper
    assert inspect.signature(app_module.serve).parameters["host"].default is None  # -> edge_config.api.host
    assert inspect.signature(app_module.serve).parameters["allow_non_loopback"].default is False
    for host in ("127.0.0.1", "localhost", "::1", "127.0.0.2"):
        assert validate_bind_host(host) == host
    assert validate_bind_host("[::1]") == "::1"
    for host in ("0.0.0.0", "::", "192.168.1.10", "example.org", ""):
        with pytest.raises(ConfigError):
            validate_bind_host(host)
    with caplog.at_level(logging.WARNING):
        assert validate_bind_host("0.0.0.0", allow_non_loopback=True) == "0.0.0.0"
    assert any("non-loopback" in rec.getMessage() for rec in caplog.records)


def test_API_004_port_available_detects_a_busy_port() -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen(1)
        busy = sock.getsockname()[1]
        assert port_available("127.0.0.1", busy) is False
    assert port_available("127.0.0.1", busy) is True


def test_API_004_trusted_host_and_no_cors() -> None:
    app = create_app(FakeOrchestrator(), config=_config())
    with _client(app, "http://evil.example") as client:
        assert client.get("/health").status_code == 400
    for base in ("http://127.0.0.1:8000", "http://localhost:8000"):
        with _client(app, base) as client:
            r = client.get("/health", headers={"origin": "http://127.0.0.1:8501"})
            assert r.status_code == 200
            assert not any(h.lower().startswith("access-control-") for h in r.headers)
            r = client.options(
                "/query",
                headers={"origin": "http://127.0.0.1:8501", "access-control-request-method": "POST"},
            )
            assert r.status_code != 200
            assert not any(h.lower().startswith("access-control-") for h in r.headers)


class _ServeOrchestrator:
    def __init__(self, order: list[str]) -> None:
        self.order = order
        self.closed = False

    def health(self) -> Any:
        return SimpleNamespace(mode="retrieval_only", llm_reason="no GGUF (test)")

    def build_index(self, corpus: Any = None, *, progress: Any = None, rebuild: bool = False) -> IndexBuildReport:
        self.order.append(f"build_index:{corpus}")
        for done in range(0, 101, 10):
            progress(done, 100)
        return IndexBuildReport(
            corpus="medqa-memory-demo",
            encoder="medqa_ft",
            index_type="hnsw",
            num_documents=100,
            loaded_from_cache=False,
            seconds=0.5,
            index_dir="idx",
            fallback=True,
            warning="MedQA train split not found; using the MedQA val-half demo memory.",
        )

    def close(self) -> None:
        self.closed = True
        self.order.append("close")


@pytest.fixture
def serve_spies(tmp_root: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    monkeypatch.setenv("HARNESS_LM_ALLOW_NETWORK", "1")  # serve must not leave the HF offline env in this process
    order: list[str] = []
    spies: dict[str, Any] = {"order": order, "orc": None, "run": None}

    def from_config(cls: Any, config_path: Any = None, **kwargs: Any) -> _ServeOrchestrator:
        order.append("from_config")
        spies["orc"] = _ServeOrchestrator(order)
        return spies["orc"]

    def fake_run(app: Any, *, host: str, port: int, **kwargs: Any) -> None:
        order.append("uvicorn.run")
        spies["run"] = {"app": app, "host": host, "port": port}

    monkeypatch.setattr(RagOrchestrator, "from_config", classmethod(from_config))
    monkeypatch.setattr(app_module.uvicorn, "run", fake_run)
    monkeypatch.setattr(app_module, "port_available", lambda host, port: True)
    return spies


def test_API_004_serve_prebuilds_default_index_before_uvicorn_run(serve_spies, capsys) -> None:
    assert serve() == 0
    order = serve_spies["order"]
    assert order == ["from_config", "build_index:None", "uvicorn.run", "close"]
    run = serve_spies["run"]
    assert run["host"] == "127.0.0.1" and run["port"] == 8000
    assert {r.path for r in run["app"].routes if isinstance(r, APIRoute)} >= {"/health", "/query"}
    err = capsys.readouterr().err
    assert "medqa-memory" in err and "100/100" in err and "retrieval-only" in err
    assert "val-half demo memory" in err  # the fallback warning reaches the operator


def test_API_004_serve_refuses_non_loopback_and_busy_port(serve_spies, monkeypatch, capsys) -> None:
    with pytest.raises(ConfigError):
        serve(host="0.0.0.0")
    assert serve_spies["order"] == []
    monkeypatch.setattr(app_module, "port_available", lambda host, port: False)
    assert serve(port=8765) == 1
    assert "8765" in capsys.readouterr().err
    assert serve_spies["order"] == []
    monkeypatch.setattr(app_module, "port_available", lambda host, port: True)
    assert serve(host="0.0.0.0", allow_non_loopback=True, prebuild=False) == 0
    assert serve_spies["order"] == ["from_config", "uvicorn.run", "close"]
    assert serve_spies["run"]["host"] == "0.0.0.0"


def test_API_004_package_imports_lazily() -> None:
    import harness_lm.local_api as pkg

    src = Path(pkg.__file__).read_text(encoding="utf-8") + Path(pkg.__file__).with_name("bind.py").read_text(
        encoding="utf-8"
    )
    for heavy in ("fastapi", "uvicorn", "starlette", "anyio"):
        assert f"import {heavy}" not in src and f"from {heavy}" not in src
