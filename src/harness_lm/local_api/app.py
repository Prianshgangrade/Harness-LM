"""FastAPI app factory and `serve()` for the loopback local API (context/02 section 18, decision D22).

The only module of the package that imports fastapi / starlette / uvicorn / anyio at top level.

* Middleware (pure ASGI, outermost first): body limit (`MAX_REQUEST_BYTES`, counted on the received stream, so a
  chunked body without Content-Length is limited too) -> `TrustedHostMiddleware(edge_config.api.allowed_hosts)` ->
  Origin check (loopback origins only) -> JSON content type for POST. No CORS middleware.
* Every route handler is a plain `def` (run in the threadpool). Errors are `EdgeError` bodies with the status map of
  `status_for`; an unexpected exception is logged server-side and answered with 500 "internal error" (no text or
  traceback leaked).
* `POST /query` with `stream=true` answers `text/event-stream`. The first orchestrator event is pulled inside the
  handler, so errors before streaming are ordinary JSON errors. Afterwards an async generator pulls the sync
  iterator with `anyio.to_thread.run_sync`; any exception becomes exactly one final `error` event; the iterator is
  closed (in a thread, shielded from cancellation) when the stream ends, fails or the client disconnects, which
  cancels generation and frees the engine lock.
"""

from __future__ import annotations

import json
import logging
import sys
import threading
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

import anyio
import uvicorn
from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.requests import Request
from starlette.responses import StreamingResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from harness_lm import offline
from harness_lm.config import MAX_REQUEST_BYTES
from harness_lm.contracts import (
    EdgeError,
    HealthResponse,
    MetricsResponse,
    RagQueryRequest,
    RagQueryResponse,
    RetrieveRequest,
    RetrieveResponse,
)
from harness_lm.errors import ErrorCode, HarnessError
from harness_lm.local_api.bind import port_available, validate_bind_host
from harness_lm.offline_asset_manager import EdgeConfig, load_edge_config

if TYPE_CHECKING:
    from harness_lm.rag_orchestrator import RagOrchestrator

__all__ = ["create_app", "serve", "status_for"]

logger = logging.getLogger(__name__)

COMPONENT = "local_api"
LOOPBACK_ORIGIN_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
SSE_MEDIA_TYPE = "text/event-stream"
_END = object()  # sentinel returned by _next_event when the iterator is exhausted


# ------------------------------------------------------------------------------------------------ errors
def status_for(code: ErrorCode | str) -> int:
    """HTTP status of an error code (02 section 18 status map)."""
    value = code.value if isinstance(code, ErrorCode) else str(code)
    if value in (ErrorCode.VALIDATION_ERROR.value, ErrorCode.CONFIG_INVALID.value):
        return 422
    if value == ErrorCode.CORPUS_UNAVAILABLE.value:
        return 404
    if value == ErrorCode.CONTEXT_OVERFLOW.value:
        return 413
    if value == ErrorCode.ENGINE_NOT_READY.value or value.startswith(("ASSET_", "MANIFEST_")):
        return 503
    if value == ErrorCode.GENERATION_TIMEOUT.value:
        return 504
    return 500


def _error_body(status: int, code: ErrorCode, message: str, details: dict[str, Any] | None = None) -> JSONResponse:
    err = EdgeError(code=code, message=message, component=COMPONENT, recoverable=True, details=details or {})
    return JSONResponse(err.model_dump(mode="json"), status_code=status)


def error_response(exc: BaseException) -> JSONResponse:
    """`EdgeError` JSON response for any exception (unexpected ones are logged, never echoed)."""
    if not isinstance(exc, HarnessError):
        logger.error("unexpected error in the local API", exc_info=(type(exc), exc, exc.__traceback__))
    err = EdgeError.from_exception(exc)
    return JSONResponse(err.model_dump(mode="json"), status_code=status_for(err.code))


def _validation_details(errors: Any) -> list[dict[str, str]]:
    return [
        {"loc": ".".join(str(part) for part in err.get("loc", ())), "msg": str(err.get("msg", ""))}
        for err in errors
        if isinstance(err, dict)
    ]


# ------------------------------------------------------------------------------------------------ middleware
async def _send_json(send: Send, status: int, body: BaseModel) -> None:
    payload = body.model_dump_json().encode("utf-8")
    await send(
        {
            "type": "http.response.start",
            "status": status,
            "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(payload)).encode())],
        }
    )
    await send({"type": "http.response.body", "body": payload})


def _header(scope: Scope, name: bytes) -> str | None:
    for key, value in scope.get("headers") or ():
        if key.lower() == name:
            return value.decode("latin-1")
    return None


class BodyLimitMiddleware:
    """Reject request bodies larger than `limit` bytes with 413, counting every `http.request` message (chunked
    bodies without Content-Length included) and stopping at the first byte over the limit. The (small) body is
    buffered and replayed to the app; later `receive` calls (e.g. `http.disconnect`) pass through."""

    def __init__(self, app: ASGIApp, limit: int = MAX_REQUEST_BYTES) -> None:
        self.app = app
        self.limit = limit

    async def _reject(self, send: Send) -> None:
        err = EdgeError(
            code=ErrorCode.VALIDATION_ERROR,
            message=f"request body exceeds {self.limit} bytes",
            component=COMPONENT,
            details={"limit": self.limit},
        )
        await _send_json(send, 413, err)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        declared = _header(scope, b"content-length")
        if declared is not None:
            try:
                if int(declared) > self.limit:
                    await self._reject(send)
                    return
            except ValueError:
                pass  # malformed header: the counted stream below decides
        chunks: list[bytes] = []
        total = 0
        pending: list[Message] = []
        while True:
            message = await receive()
            if message["type"] != "http.request":
                pending.append(message)  # e.g. an early http.disconnect: replay it to the app
                break
            body = message.get("body", b"")
            total += len(body)
            if total > self.limit:
                await self._reject(send)
                return
            chunks.append(body)
            if not message.get("more_body", False):
                break
        if not pending:
            pending.append({"type": "http.request", "body": b"".join(chunks), "more_body": False})

        async def replay() -> Message:
            if pending:
                return pending.pop(0)
            return await receive()

        await self.app(scope, replay, send)


class OriginCheckMiddleware:
    """403 for a request whose `Origin` header is not a loopback origin (127.0.0.1 / localhost / [::1])."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            origin = _header(scope, b"origin")
            if origin is not None and not _is_loopback_origin(origin):
                err = EdgeError(
                    code=ErrorCode.VALIDATION_ERROR,
                    message="cross-origin requests are not allowed (loopback origins only)",
                    component=COMPONENT,
                    details={"origin": origin[:200]},
                )
                await _send_json(send, 403, err)
                return
        await self.app(scope, receive, send)


def _is_loopback_origin(origin: str) -> bool:
    try:
        host = urlsplit(origin.strip()).hostname
    except ValueError:
        return False
    return host is not None and host.lower() in LOOPBACK_ORIGIN_HOSTS


class JsonContentTypeMiddleware:
    """415 for a POST whose Content-Type is not `application/json` (parameters such as charset allowed)."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and scope.get("method") == "POST":
            ctype = (_header(scope, b"content-type") or "").split(";", 1)[0].strip().lower()
            if ctype != "application/json":
                err = EdgeError(
                    code=ErrorCode.VALIDATION_ERROR,
                    message="Content-Type must be application/json",
                    component=COMPONENT,
                    details={"content_type": ctype[:100]},
                )
                await _send_json(send, 415, err)
                return
        await self.app(scope, receive, send)


# ------------------------------------------------------------------------------------------------ SSE
def sse_frame(event: str, data: str) -> str:
    """One SSE frame; `data` must be one line of JSON."""
    return f"event: {event}\ndata: {data}\n\n"


def _event_frame(event: Any) -> str:
    data = event.data
    if event.type == "token":
        return sse_frame("token", json.dumps({"text": str(data)}, ensure_ascii=False))
    if isinstance(data, BaseModel):
        return sse_frame(event.type, data.model_dump_json())
    return sse_frame(event.type, json.dumps(data, ensure_ascii=False, default=str))


def _error_frame(exc: BaseException) -> str:
    if not isinstance(exc, HarnessError):
        logger.error("unexpected error while streaming", exc_info=(type(exc), exc, exc.__traceback__))
    return sse_frame("error", EdgeError.from_exception(exc).model_dump_json())


def _next_event(it: Iterator[Any]) -> Any:
    return next(it, _END)


class _EventStreamResponse(StreamingResponse):
    """StreamingResponse that always closes the orchestrator iterator when the response ends, also when the body
    generator never started (client gone before the first chunk) or the server reported the disconnect via an
    OSError from `send` (ASGI spec >= 2.4)."""

    def __init__(self, content: AsyncIterator[str], closer: Callable[[], None]) -> None:
        super().__init__(
            content,
            media_type=SSE_MEDIA_TYPE,
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )
        self._closer = closer

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            with anyio.CancelScope(shield=True):
                aclose = getattr(self.body_iterator, "aclose", None)
                if aclose is not None:
                    await aclose()
                await anyio.to_thread.run_sync(self._closer)


def _stream_response(first: Any, it: Iterator[Any]) -> _EventStreamResponse:
    lock = threading.Lock()

    def close_iterator() -> None:
        with lock:  # idempotent; never runs while `next(it)` runs (the awaits below are not abandoned)
            close = getattr(it, "close", None)
            if callable(close):
                close()

    async def events() -> AsyncIterator[str]:
        try:
            yield _event_frame(first)
            while True:
                try:
                    event = await anyio.to_thread.run_sync(_next_event, it)
                except Exception as exc:  # exactly one final error event
                    yield _error_frame(exc)
                    return
                if event is _END:
                    return
                yield _event_frame(event)
        finally:
            with anyio.CancelScope(shield=True):  # client disconnect cancels us: still close the iterator
                await anyio.to_thread.run_sync(close_iterator)

    return _EventStreamResponse(events(), close_iterator)


# ------------------------------------------------------------------------------------------------ app
def create_app(
    orchestrator: RagOrchestrator | None = None,
    *,
    config: EdgeConfig | None = None,
    orchestrator_factory: Callable[[], RagOrchestrator] | None = None,
) -> FastAPI:
    """Build the loopback API around an orchestrator (injected, or created lazily by `orchestrator_factory`,
    default `RagOrchestrator.from_config()`; a created orchestrator is closed at shutdown)."""
    if config is None:
        assets = getattr(orchestrator, "assets", None)
        config = getattr(assets, "config", None) if assets is not None else None
        if not isinstance(config, EdgeConfig):
            config = load_edge_config()
    cfg: EdgeConfig = config
    state: dict[str, Any] = {"orc": orchestrator, "owned": False}
    state_lock = threading.Lock()

    def get_orchestrator() -> RagOrchestrator:
        with state_lock:
            if state["orc"] is None:
                if orchestrator_factory is not None:
                    state["orc"] = orchestrator_factory()
                else:
                    from harness_lm.rag_orchestrator import RagOrchestrator

                    state["orc"] = RagOrchestrator.from_config()
                state["owned"] = True
            return state["orc"]

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            with state_lock:
                orc, owned = state["orc"], state["owned"]
            if owned and orc is not None:
                await anyio.to_thread.run_sync(orc.close)

    app = FastAPI(
        title="HARNESS-LM local API",
        version="2",
        lifespan=lifespan,
        docs_url=None,  # the Swagger/ReDoc pages load assets from a CDN; this API is offline
        redoc_url=None,
    )

    # added innermost first: the last one added is the outermost
    app.add_middleware(JsonContentTypeMiddleware)
    app.add_middleware(OriginCheckMiddleware)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(cfg.api.allowed_hosts))
    app.add_middleware(BodyLimitMiddleware, limit=MAX_REQUEST_BYTES)

    @app.exception_handler(RequestValidationError)
    def _on_validation_error(_request: Request, exc: RequestValidationError) -> JSONResponse:
        return _error_body(
            422, ErrorCode.VALIDATION_ERROR, "request validation failed", {"errors": _validation_details(exc.errors())}
        )

    @app.exception_handler(StarletteHTTPException)
    def _on_http_error(_request: Request, exc: StarletteHTTPException) -> JSONResponse:
        code = ErrorCode.VALIDATION_ERROR if exc.status_code < 500 else ErrorCode.INTERNAL_ERROR
        return _error_body(exc.status_code, code, str(exc.detail))

    def check_query_length(query: str) -> None:
        limit = cfg.api.max_query_chars
        if len(query) > limit:
            raise HarnessError(
                f"query exceeds {limit} characters",
                code=ErrorCode.VALIDATION_ERROR,
                component=COMPONENT,
                details={"errors": [{"loc": "body.query", "msg": f"at most {limit} characters"}]},
            )

    @app.get("/health", response_model=HealthResponse)
    def health() -> Any:
        try:
            return get_orchestrator().health()
        except Exception as exc:
            return error_response(exc)

    @app.get("/metrics", response_model=MetricsResponse)
    def metrics() -> Any:
        try:
            return get_orchestrator().metrics()
        except Exception as exc:
            return error_response(exc)

    @app.post("/retrieve", response_model=RetrieveResponse)
    def retrieve(body: RetrieveRequest) -> Any:
        try:
            check_query_length(body.query)
            return get_orchestrator().retrieve(body)
        except Exception as exc:
            return error_response(exc)

    @app.post("/query", response_model=RagQueryResponse)
    def query(body: RagQueryRequest) -> Any:
        try:
            check_query_length(body.query)
            orc = get_orchestrator()
            if not body.stream:
                return orc.query(body)
            it = orc.stream_query(body)
        except Exception as exc:
            return error_response(exc)
        try:
            first = next(it)  # errors before the first event -> JSON error with its status
        except StopIteration:
            return error_response(RuntimeError("stream ended without events"))
        except Exception as exc:
            close = getattr(it, "close", None)
            if callable(close):
                close()
            return error_response(exc)
        return _stream_response(first, it)

    return app


# ------------------------------------------------------------------------------------------------ serve
def _stderr(line: str) -> None:
    sys.stderr.write(line + "\n")
    sys.stderr.flush()


def _progress_printer(label: str) -> Callable[[int, int], None]:
    """Progress callback writing at most ~20 lines (every 5 %) plus the final one to stderr."""
    last = {"pct": -1}

    def progress(done: int, total: int) -> None:
        pct = int(100 * done / total) if total else 100
        if pct >= last["pct"] + 5 or done >= total:
            if pct == last["pct"]:
                return
            last["pct"] = pct
            _stderr(f"[harness-lm] indexing {label}: {done}/{total} ({pct}%)")

    return progress


def serve(
    host: str | None = None,
    port: int | None = None,
    *,
    allow_non_loopback: bool = False,
    config_path: str | Path | None = None,
    prebuild: bool = True,
) -> int:
    """Run the API with uvicorn. Binds `edge_config.api.host` (127.0.0.1) by default; a non-loopback host raises
    `ConfigError` unless `allow_non_loopback`. Port busy -> message on stderr, return 1. With `prebuild` the default
    corpus index is built/loaded (progress on stderr) BEFORE binding."""
    cfg = load_edge_config(config_path)
    if cfg.offline.enforce_env:
        offline.apply_offline_env()
    offline.maybe_enable_socket_guard(cfg.offline.socket_guard)

    bind_host = validate_bind_host(host if host is not None else cfg.api.host, allow_non_loopback)
    bind_port = int(port if port is not None else cfg.api.port)
    if not port_available(bind_host, bind_port):
        _stderr(f"[harness-lm] port {bind_port} on {bind_host} is already in use; choose another with --port")
        return 1

    from harness_lm.rag_orchestrator import RagOrchestrator

    orc = RagOrchestrator.from_config(config_path)
    try:
        health = orc.health()
        if health.mode == "retrieval_only":
            _stderr(f"[harness-lm] retrieval-only mode: {health.llm_reason}")
        if prebuild:
            corpus = cfg.retriever.default_corpus
            _stderr(f"[harness-lm] preparing the default corpus index ({corpus}) ...")
            report = orc.build_index(None, progress=_progress_printer(corpus))
            if report.warning:
                _stderr(f"[harness-lm] warning: {report.warning}")
            source = "loaded from cache" if report.loaded_from_cache else f"built in {report.seconds:.1f} s"
            _stderr(
                f"[harness-lm] index {report.corpus}/{report.encoder}/{report.index_type}: "
                f"{report.num_documents} documents, {source}"
            )
        app = create_app(orc, config=cfg)
        _stderr(f"[harness-lm] serving on {bind_host}:{bind_port} (Ctrl+C to stop)")
        uvicorn.run(app, host=bind_host, port=bind_port, log_level="info")
    finally:
        orc.close()
    return 0
