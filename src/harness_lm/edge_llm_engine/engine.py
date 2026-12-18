"""THE llama.cpp generator of HARNESS-LM (context/02 section 11, decision D15).

`EdgeLLMEngine` wraps one `llama_cpp.Llama` (imported lazily) and implements the `generation.Generator` protocol
plus `stream()`. Concurrency model:

* one engine-wide lock serialises every use of the llama context (tokenize, reset, completion, close);
* the lock is held ONLY inside a daemon worker thread, never by the consumer while it is suspended between
  yields, so a slow consumer (SSE client, Streamlit) can never block other requests once its worker is done;
* the worker pushes messages into an unbounded queue; the consumer polls it and owns all timeouts;
* a cancel event (set by `close()` of the stream, a consumer timeout or the caller) is re-checked by the worker
  after it acquires the lock and BEFORE `reset()`, so a cancelled queued call never generates;
* lock wait (`lock_wait_timeout_s`) and generation (`timeout_s`: no new piece for this long) time out separately.

Token counting uses exactly the tokenisation of `create_completion` (`add_bos=True, special=True`), and the
context check `prompt_tokens + max_tokens <= n_ctx` runs under the lock before llama.cpp is asked to generate.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Any, Literal

from harness_lm.config import (
    LLAMA_CPP_INSTALL_HINT,
    MCQ_STYLES,
    TEMPLATES,
    GenerationSettings,
    Paths,
    resolve_n_threads,
)
from harness_lm.errors import (
    AssetError,
    ConfigError,
    ContextOverflowError,
    GenerationError,
    GenerationTimeoutError,
    GeneratorUnavailableError,
    HarnessError,
)

__all__ = ["EdgeLLMEngine", "GenerationStats", "LlamaCppGenerator", "missing_model_command"]

logger = logging.getLogger(__name__)

COMPONENT = "edge-llm-engine"
FinishReason = Literal["stop", "length", "cancelled", "timeout", "error"]

# How often a waiting consumer re-checks its cancel event (seconds). Small enough that closing a stream from
# another thread is noticed well within a second, large enough to cost nothing.
_POLL_S = 0.05
# Grace period added to the worker's own lock-wait timeout before the consumer gives up on it.
_LOCK_WAIT_GRACE_S = 1.0


def missing_model_command(model_id: str) -> str:
    """The command that produces the GGUF of `model_id` (named in the missing-model error)."""
    key = model_id.lower()
    if "qwen" in key:
        return (
            "python scripts/finetune_qwen_qlora.py, then python scripts/export_qwen_gguf.py --llama-cpp-dir DIR "
            "(GPU machine)"
        )
    if "tinyllama" in key:
        return "python scripts/download_model.py --tinyllama"
    return "python scripts/download_model.py"


@dataclass
class GenerationStats:
    """Telemetry of one completed (or aborted) `generate` / `stream` call; times in milliseconds."""

    prompt_tokens: int
    completion_tokens: int
    lock_wait_ms: float  # stream() call -> lock acquired
    prompt_eval_ms: float  # create_completion called -> first piece (prompt processing)
    ttft_ms: float  # stream() call -> first piece (= lock_wait_ms + prompt_eval_ms + overhead)
    generation_ms: float  # first piece -> last piece (decode)
    tokens_per_s: float  # completion_tokens / (generation_ms / 1000); 0.0 when < 2 tokens
    finish_reason: FinishReason


@dataclass
class _Run:
    """Timing/state shared between one worker and its consumer (published through the queue)."""

    t_start: float
    t_locked: float | None = None
    t_call: float | None = None
    t_first: float | None = None
    t_last: float | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    finish: FinishReason = "stop"

    def stats(self, finish: FinishReason | None = None) -> GenerationStats:
        def ms(a: float | None, b: float | None) -> float:
            return round((b - a) * 1000.0, 3) if a is not None and b is not None else 0.0

        generation_ms = ms(self.t_first, self.t_last)
        tps = (
            self.completion_tokens / (generation_ms / 1000.0)
            if self.completion_tokens >= 2 and generation_ms > 0.0
            else 0.0
        )
        return GenerationStats(
            prompt_tokens=self.prompt_tokens,
            completion_tokens=self.completion_tokens,
            lock_wait_ms=ms(self.t_start, self.t_locked),
            prompt_eval_ms=ms(self.t_call, self.t_first),
            ttft_ms=ms(self.t_start, self.t_first),
            generation_ms=generation_ms,
            tokens_per_s=round(tps, 3),
            finish_reason=finish or self.finish,
        )


class _StreamIterator(Iterator[str]):
    """Consumer side of one streaming call. Never holds the engine lock.

    `close()` (also via `with`, `__del__`) sets the cancel event at any time, including from another thread while
    `__next__` is waiting, so a queued call never reaches `create_completion`.
    """

    def __init__(
        self, engine: EdgeLLMEngine, run: _Run, q: queue.SimpleQueue[tuple[Any, ...]], cancel: threading.Event
    ) -> None:
        self._engine = engine
        self._run = run
        self._q = q
        self._cancel = cancel
        self._started = False
        self._done = False
        self._last_activity = time.perf_counter()

    def __iter__(self) -> _StreamIterator:
        return self

    def __next__(self) -> str:
        if self._done:
            raise StopIteration
        try:
            return self._next_piece()
        except StopIteration:
            raise
        except BaseException:  # timeouts/errors already finished; KeyboardInterrupt etc. must cancel the worker
            self._finish_abnormally()
            raise

    def _next_piece(self) -> str:
        engine = self._engine
        while True:
            if self._cancel.is_set():
                self._finish("cancelled")
                raise StopIteration
            waited = time.perf_counter() - self._last_activity
            limit = engine.lock_wait_timeout_s + _LOCK_WAIT_GRACE_S if not self._started else engine.timeout_s
            if waited >= limit:
                self._timeout("lock_wait" if not self._started else "generate")
            try:
                msg = self._q.get(timeout=min(_POLL_S, max(limit - waited, 0.001)))
            except queue.Empty:
                continue
            self._last_activity = time.perf_counter()
            kind = msg[0]
            if kind == "piece":
                return str(msg[1])
            if kind == "started":
                self._started = True
            elif kind == "done":
                self._finish(None)
                raise StopIteration
            elif kind == "cancelled":
                self._finish("cancelled")
                raise StopIteration
            elif kind == "timeout":  # the worker could not acquire the lock in time
                self._timeout("lock_wait")
            elif kind == "error":
                self._raise_worker_error(msg[1])

    def _timeout(self, phase: str) -> None:
        self._cancel.set()
        self._finish("timeout")
        engine = self._engine
        limit = engine.lock_wait_timeout_s if phase == "lock_wait" else engine.timeout_s
        what = "waiting for the engine lock" if phase == "lock_wait" else "without a new token"
        raise GenerationTimeoutError(
            f"Generation timed out after {limit:g} s {what} (model {engine.model_id!r}).",
            component=COMPONENT,
            details={"phase": phase, "timeout_s": limit, "model_id": engine.model_id},
        )

    def _raise_worker_error(self, exc: BaseException) -> None:
        self._finish("error")
        if isinstance(exc, HarnessError):  # ContextOverflowError, GeneratorUnavailableError: pass through
            raise exc
        raise GenerationError(
            f"llama.cpp generation failed: {type(exc).__name__}: {exc}",
            component=COMPONENT,
            details={"model_id": self._engine.model_id, "error_type": type(exc).__name__},
        ) from exc

    def _finish(self, finish: FinishReason | None) -> None:
        if not self._done:
            self._done = True
            self._engine.last_stats = self._run.stats(finish)
            self._engine._forget(self._cancel)

    def _finish_abnormally(self) -> None:
        if not self._done:
            self._cancel.set()
            self._finish("error")

    def close(self) -> None:
        """Stop consuming: cancels the worker (a queued call never generates); the lock is released by it."""
        if not self._done:
            self._cancel.set()
            self._finish("cancelled")

    def __enter__(self) -> _StreamIterator:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __del__(self) -> None:  # an abandoned iterator must not keep generating
        try:
            if not self._done:
                self._cancel.set()
        except Exception:  # interpreter shutdown
            pass


class EdgeLLMEngine:
    """Thread-safe llama.cpp GGUF engine (implements `generation.Generator` + `stream`)."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        model_id: str = "phi2",
        template: str = "phi2",
        n_ctx: int = 2048,
        n_threads: int | None = None,
        n_gpu_layers: int = 0,
        n_batch: int = 512,
        seed: int = 42,
        use_mmap: bool = True,
        timeout_s: float = 120.0,
        mcq_style: str = "letter",
        mcq_max_tokens: int = 16,
        lock_wait_timeout_s: float = 300.0,
    ) -> None:
        if template not in TEMPLATES:
            raise ConfigError(f"template must be one of {TEMPLATES}, got {template!r}.", component=COMPONENT)
        if mcq_style not in MCQ_STYLES:
            raise ConfigError(f"mcq_style must be one of {MCQ_STYLES}, got {mcq_style!r}.", component=COMPONENT)
        if n_ctx < 1 or n_batch < 1 or mcq_max_tokens < 1 or n_gpu_layers < 0:
            raise ConfigError("n_ctx, n_batch, mcq_max_tokens must be >= 1 and n_gpu_layers >= 0.", component=COMPONENT)
        if not (timeout_s > 0 and lock_wait_timeout_s > 0):
            raise ConfigError("timeout_s and lock_wait_timeout_s must be > 0.", component=COMPONENT)

        self.model_path = Path(model_path)
        self.model_id = model_id
        self.template = template
        self.n_ctx = int(n_ctx)
        self.n_threads = int(n_threads) if n_threads is not None else resolve_n_threads()
        self.n_gpu_layers = int(n_gpu_layers)
        self.n_batch = int(n_batch)
        self.seed = int(seed)
        self.use_mmap = bool(use_mmap)
        self.timeout_s = float(timeout_s)
        self.lock_wait_timeout_s = float(lock_wait_timeout_s)
        self.mcq_style = mcq_style
        self.mcq_max_tokens = int(mcq_max_tokens)
        self.last_stats: GenerationStats | None = None
        self.load_ms = 0.0
        self._lock = threading.Lock()
        self._state_lock = threading.Lock()  # guards _active / _closed (never held while waiting)
        self._active: set[threading.Event] = set()
        self._closed = False
        self._llm: Any = None

        if not self.model_path.is_file():
            command = missing_model_command(model_id)
            raise AssetError(
                f"GGUF model {model_id!r} not found at {self.model_path}. Create it with: {command}",
                component=COMPONENT,
                details={"path": str(self.model_path), "model_id": model_id, "command": command},
            )

        t0 = time.perf_counter()
        try:
            import llama_cpp  # lazy optional dependency (rule B1)
        except (ImportError, OSError, RuntimeError) as exc:  # not installed, or its shared library fails to load
            raise GeneratorUnavailableError(
                f"llama-cpp-python is not usable ({type(exc).__name__}: {exc}). Install it: {LLAMA_CPP_INSTALL_HINT}",
                component=COMPONENT,
                details={"model_id": model_id},
            ) from exc
        try:
            self._llm = llama_cpp.Llama(
                model_path=str(self.model_path),
                n_ctx=self.n_ctx,
                n_threads=self.n_threads,
                n_gpu_layers=self.n_gpu_layers,
                n_batch=self.n_batch,
                seed=self.seed,
                use_mmap=self.use_mmap,
                verbose=False,
            )
        except OSError as exc:  # shared library (DLL / .so) or backend failure
            raise GeneratorUnavailableError(
                f"llama.cpp could not load ({type(exc).__name__}: {exc}). Reinstall it: {LLAMA_CPP_INSTALL_HINT}",
                component=COMPONENT,
                details={"model_id": model_id, "path": str(self.model_path)},
            ) from exc
        except Exception as exc:  # corrupt / incompatible GGUF: the generator is unavailable, retrieval still works
            raise GeneratorUnavailableError(
                f"llama.cpp failed to load GGUF {self.model_path} ({type(exc).__name__}: {exc}).",
                component=COMPONENT,
                details={"model_id": model_id, "path": str(self.model_path)},
            ) from exc
        self.load_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        logger.info(
            "Loaded %s (%s) n_ctx=%d n_threads=%d n_gpu_layers=%d in %.0f ms",
            model_id,
            self.model_path.name,
            self.n_ctx,
            self.n_threads,
            self.n_gpu_layers,
            self.load_ms,
        )

    # ------------------------------------------------------------------------------------------ helpers
    def _unavailable(self) -> GeneratorUnavailableError:
        return GeneratorUnavailableError(
            f"EdgeLLMEngine {self.model_id!r} is closed.",
            component=COMPONENT,
            details={"model_id": self.model_id},
            recoverable=False,
        )

    def _tokenize(self, llm: Any, text: str) -> list[int]:
        # exactly the tokenisation create_completion applies to the prompt
        return list(llm.tokenize(text.encode("utf-8"), add_bos=True, special=True))

    def _forget(self, cancel: threading.Event) -> None:
        with self._state_lock:
            self._active.discard(cancel)

    # ------------------------------------------------------------------------------------------ Generator API
    def count_tokens(self, text: str) -> int:
        """Token count of `text` as `create_completion` sees it (BOS + special tokens), under the engine lock."""
        if self._closed:
            raise self._unavailable()
        if not self._lock.acquire(timeout=self.lock_wait_timeout_s):
            raise GenerationTimeoutError(
                f"count_tokens timed out after {self.lock_wait_timeout_s:g} s waiting for the engine lock.",
                component=COMPONENT,
                details={"phase": "lock_wait", "timeout_s": self.lock_wait_timeout_s},
            )
        try:
            if self._llm is None:
                raise self._unavailable()
            return len(self._tokenize(self._llm, text))
        finally:
            self._lock.release()

    def generate(self, prompt: str, *, max_tokens: int, temperature: float, stop: Sequence[str]) -> str:
        """Complete `prompt`; the raw text (never rewritten). Same semantics as `"".join(self.stream(...))`."""
        with self.stream(prompt, max_tokens=max_tokens, temperature=temperature, stop=stop) as pieces:
            return "".join(pieces)

    def stream(
        self,
        prompt: str,
        *,
        max_tokens: int,
        temperature: float,
        stop: Sequence[str],
        cancel: threading.Event | None = None,
    ) -> _StreamIterator:
        """Stream completion pieces. The worker starts now and queues on the lock; see the module docstring.

        Raises (while iterating): ContextOverflowError, GenerationTimeoutError (details["phase"] "lock_wait" or
        "generate"), GenerationError (worker failure), GeneratorUnavailableError (closed engine; also raised here).
        """
        if max_tokens < 1:
            raise ValueError(f"max_tokens must be >= 1, got {max_tokens}.")
        if isinstance(stop, str):  # a bare string would be split into single-character stops
            stop = [stop]
        cancel = cancel if cancel is not None else threading.Event()
        with self._state_lock:
            if self._closed:
                raise self._unavailable()
            self._active.add(cancel)
        run = _Run(t_start=time.perf_counter())
        q: queue.SimpleQueue[tuple[Any, ...]] = queue.SimpleQueue()
        worker = threading.Thread(
            target=self._worker,
            args=(prompt, int(max_tokens), float(temperature), list(stop), cancel, q, run),
            name=f"edge-llm-{self.model_id}",
            daemon=True,
        )
        iterator = _StreamIterator(self, run, q, cancel)
        worker.start()
        return iterator

    def _worker(
        self,
        prompt: str,
        max_tokens: int,
        temperature: float,
        stop: list[str],
        cancel: threading.Event,
        q: queue.SimpleQueue[tuple[Any, ...]],
        run: _Run,
    ) -> None:
        if not self._lock.acquire(timeout=self.lock_wait_timeout_s):
            q.put(("timeout", "lock_wait"))
            return
        try:
            run.t_locked = time.perf_counter()
            if cancel.is_set():  # cancelled while queued: never reset / generate
                q.put(("cancelled",))
                return
            llm = self._llm
            if llm is None:
                q.put(("error", self._unavailable()))
                return
            run.prompt_tokens = len(self._tokenize(llm, prompt))
            if run.prompt_tokens + max_tokens > self.n_ctx:
                q.put(
                    (
                        "error",
                        ContextOverflowError(
                            f"Prompt ({run.prompt_tokens} tokens) + max_tokens ({max_tokens}) exceeds "
                            f"n_ctx={self.n_ctx}.",
                            component=COMPONENT,
                            details={"prompt_tokens": run.prompt_tokens, "max_tokens": max_tokens, "n_ctx": self.n_ctx},
                        ),
                    )
                )
                return
            q.put(("started",))
            llm.reset()  # fresh KV cache: identical calls give identical outputs
            run.t_call = time.perf_counter()
            chunks = llm.create_completion(
                prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=1.0,
                stop=stop,
                seed=self.seed,
                stream=True,
            )
            finish: FinishReason = "stop"
            try:
                for chunk in chunks:
                    if cancel.is_set():
                        finish = "cancelled"
                        break
                    choice = chunk["choices"][0]
                    text = choice.get("text") or ""
                    if text:
                        now = time.perf_counter()
                        if run.t_first is None:
                            run.t_first = now
                        run.t_last = now
                        run.completion_tokens += 1
                        q.put(("piece", text))
                    reason = choice.get("finish_reason")
                    if reason is not None:
                        finish = "length" if reason == "length" else "stop"
            finally:
                close = getattr(chunks, "close", None)
                if callable(close):
                    close()
            run.finish = finish
            q.put(("cancelled",) if finish == "cancelled" else ("done",))
        except BaseException as exc:  # surfaced in the consumer as GenerationError
            q.put(("error", exc))
        finally:
            self._lock.release()

    # ------------------------------------------------------------------------------------------ lifecycle
    def close(self) -> None:
        """Cancel running/queued calls, then `llm.close()` (if available) under the lock; idempotent."""
        with self._state_lock:
            if self._closed:
                return
            self._closed = True
            active = list(self._active)
        for event in active:
            event.set()
        with self._lock:  # workers notice the cancel between pieces, so this is short
            llm, self._llm = self._llm, None
            if llm is not None:
                closer = getattr(llm, "close", None)
                if callable(closer):
                    try:
                        closer()
                    except Exception as exc:  # pragma: no cover - backend specific
                        logger.warning("llama.cpp close() failed for %s: %s", self.model_id, exc)

    @property
    def closed(self) -> bool:
        return self._closed

    def __enter__(self) -> EdgeLLMEngine:
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        self.close()

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(model_id={self.model_id!r}, template={self.template!r}, n_ctx={self.n_ctx}, "
            f"n_gpu_layers={self.n_gpu_layers}, closed={self._closed})"
        )


class LlamaCppGenerator(EdgeLLMEngine):
    """Phi-2-default engine with the legacy `LlamaCppGenerator(settings, paths)` signature (GEN-004)."""

    def __init__(self, settings: GenerationSettings | None = None, paths: Paths | None = None) -> None:
        s = settings if settings is not None else GenerationSettings()
        model_path = s.resolved_model_path(paths)
        super().__init__(
            model_path,
            model_id="phi2" if s.model_path is None else Path(model_path).stem,
            template=s.template,
            n_ctx=s.n_ctx,
            n_threads=s.n_threads,
            n_gpu_layers=s.n_gpu_layers,
            n_batch=s.n_batch,
            seed=s.seed,
            use_mmap=s.use_mmap,
            timeout_s=s.generation_timeout_s,
            mcq_style=s.mcq_style,
            mcq_max_tokens=s.mcq_max_tokens,
            lock_wait_timeout_s=s.lock_wait_timeout_s,
        )


def supports_gpu_offload() -> bool | None:
    """Whether the installed llama-cpp-python build can offload to a GPU; None if unavailable (single llama_cpp import home)."""
    try:
        import llama_cpp  # lazy optional dependency (rule B1)

        return bool(llama_cpp.llama_supports_gpu_offload())
    except Exception:
        return None
