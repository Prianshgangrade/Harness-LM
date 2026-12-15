"""Thread-safe llama.cpp GGUF inference engine with bounded budgets and streaming."""

from __future__ import annotations

import gc
import logging
import threading
import time
from collections.abc import Iterator
from typing import Any, Literal

import psutil
from llama_cpp import Llama
from typing_extensions import Self

from harness_lm.contracts import (
    EdgeError,
    EdgeRuntimeError,
    ErrorCode,
    LLMGenerateRequest,
    LLMGenerateResponse,
    LLMStreamDelta,
    LLMTimings,
)
from harness_lm.offline_asset_manager import OfflineAssetManager

logger = logging.getLogger(__name__)


class EdgeLLMEngine:
    """Managed local GGUF engine enforcing mutex serialization, n_ctx budgets, and clean teardown."""

    def __init__(
        self,
        asset_manager: OfflineAssetManager,
        model_id: str | None = None,
        force_cpu: bool = False,
    ) -> None:
        self.asset_manager = asset_manager
        selected_id, spec, gguf_path, gpu_layers = asset_manager.resolve_llm_spec(model_id)
        if force_cpu:
            gpu_layers = 0

        self.model_id = selected_id
        self.spec = spec
        self.gguf_path = gguf_path
        self.n_ctx = spec.n_ctx
        self.n_threads = asset_manager.hardware.recommended_n_threads
        self.active_gpu_layers = gpu_layers
        self._lock = threading.Lock()
        self._llm: Llama | None = None
        self.last_timings: LLMTimings | None = None

        proc = psutil.Process()
        rss_before = float(proc.memory_info().rss) / (1024.0 * 1024.0)
        t0 = time.perf_counter()

        try:
            self._llm = Llama(
                model_path=str(gguf_path),
                n_ctx=spec.n_ctx,
                n_batch=spec.n_batch,
                n_threads=self.n_threads,
                n_gpu_layers=gpu_layers,
                use_mmap=spec.use_mmap,
                verbose=False,
            )
        except (RuntimeError, ValueError, OSError) as exc:
            if gpu_layers > 0:
                logger.warning(
                    "GPU offload failed for '%s' (n_gpu_layers=%d: %s); falling back cleanly to CPU threads.",
                    selected_id,
                    gpu_layers,
                    exc,
                )
                self.active_gpu_layers = 0
                try:
                    self._llm = Llama(
                        model_path=str(gguf_path),
                        n_ctx=spec.n_ctx,
                        n_batch=spec.n_batch,
                        n_threads=self.n_threads,
                        n_gpu_layers=0,
                        use_mmap=spec.use_mmap,
                        verbose=False,
                    )
                except (RuntimeError, ValueError, OSError) as cpu_exc:
                    raise EdgeRuntimeError(
                        EdgeError(
                            code=ErrorCode.ENGINE_NOT_READY,
                            component="edge-llm-engine",
                            message=f"Failed initializing GGUF '{selected_id}' on CPU fallback: {cpu_exc}",
                            recoverable=False,
                        )
                    ) from cpu_exc
            else:
                raise EdgeRuntimeError(
                    EdgeError(
                        code=ErrorCode.ENGINE_NOT_READY,
                        component="edge-llm-engine",
                        message=f"Failed initializing GGUF '{selected_id}': {exc}",
                        recoverable=False,
                    )
                ) from exc

        self.load_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        rss_after = float(proc.memory_info().rss) / (1024.0 * 1024.0)
        self.memory_delta_mb = round(max(0.0, rss_after - rss_before), 2)
        self.device_mode = f"GPU offload ({self.active_gpu_layers} layers)" if self.active_gpu_layers > 0 else "CPU"

    def _require_llm(self) -> Llama:
        if self._llm is None:
            raise EdgeRuntimeError(
                EdgeError(
                    code=ErrorCode.ENGINE_NOT_READY,
                    component="edge-llm-engine",
                    message=f"EdgeLLMEngine '{self.model_id}' is closed or not initialized.",
                    recoverable=False,
                )
            )
        return self._llm

    def count_tokens(self, text: str) -> int:
        """Return exact GGUF tokenizer token count matching llama.tokenize()."""
        if not text:
            return 0
        with self._lock:
            llm = self._require_llm()
            return len(llm.tokenize(text.encode("utf-8"), add_bos=True))

    def _validate_token_budget(self, prompt_tokens: int, max_tokens: int) -> None:
        if prompt_tokens + max_tokens > self.n_ctx:
            raise EdgeRuntimeError(
                EdgeError(
                    code=ErrorCode.CONTEXT_OVERFLOW,
                    component="edge-llm-engine",
                    message=(
                        f"Prompt ({prompt_tokens} tokens) + max_tokens ({max_tokens}) "
                        f"exceeds configured n_ctx={self.n_ctx}."
                    ),
                    recoverable=True,
                    details={
                        "prompt_tokens": prompt_tokens,
                        "max_tokens": max_tokens,
                        "n_ctx": self.n_ctx,
                    },
                )
            )

    def stream_generate(self, request: LLMGenerateRequest) -> Iterator[LLMStreamDelta]:
        """Yield incremental streaming tokens under process mutex with TTFT & TPS timing."""
        prompt_tokens = self.count_tokens(request.prompt)
        self._validate_token_budget(prompt_tokens, request.max_tokens)

        with self._lock:
            llm = self._require_llm()
            llm.reset()
            t_start = time.perf_counter()
            ttft_ms = 0.0
            first_token_seen = False
            completion_tokens = 0
            finish_reason: Literal["stop", "length"] = "stop"

            try:
                stream_iter = llm(
                    request.prompt,
                    max_tokens=request.max_tokens,
                    temperature=request.temperature,
                    top_p=request.top_p,
                    repeat_penalty=request.repeat_penalty,
                    stop=request.stop,
                    echo=False,
                    stream=True,
                )
                for chunk in stream_iter:
                    choice: dict[str, Any] = chunk["choices"][0]
                    token_text = str(choice.get("text", ""))
                    raw_reason = choice.get("finish_reason")
                    if token_text:
                        if not first_token_seen:
                            ttft_ms = (time.perf_counter() - t_start) * 1000.0
                            first_token_seen = True
                        completion_tokens += 1
                        yield LLMStreamDelta(token=token_text, finished=False, finish_reason=None)

                    if raw_reason is not None:
                        finish_reason = "length" if raw_reason == "length" else "stop"
            except (RuntimeError, ValueError, OSError) as exc:
                raise EdgeRuntimeError(
                    EdgeError(
                        code=ErrorCode.GENERATION_FAILED,
                        component="edge-llm-engine",
                        message=f"GGUF generation error: {exc}",
                        recoverable=True,
                    )
                ) from exc

            total_ms = (time.perf_counter() - t_start) * 1000.0
            if not first_token_seen:
                ttft_ms = total_ms
            gen_only_ms = max(0.0, total_ms - ttft_ms)
            tps = (completion_tokens / (gen_only_ms / 1000.0)) if gen_only_ms > 1.0 and completion_tokens > 0 else (
                (completion_tokens / (total_ms / 1000.0)) if total_ms > 0.0 else 0.0
            )
            self.last_timings = LLMTimings(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                prompt_eval_ms=round(ttft_ms, 2),
                ttft_ms=round(ttft_ms, 2),
                generation_ms=round(total_ms, 2),
                tokens_per_sec=round(tps, 2),
            )
            yield LLMStreamDelta(token="", finished=True, finish_reason=finish_reason)

    def generate(self, request: LLMGenerateRequest) -> LLMGenerateResponse:
        """Run serialized local generation returning typed text and token timings."""
        parts: list[str] = []
        finish_reason: Literal["stop", "length"] = "stop"
        for delta in self.stream_generate(request):
            if delta.token:
                parts.append(delta.token)
            if delta.finished and delta.finish_reason in ("stop", "length"):
                finish_reason = delta.finish_reason

        timings = self.last_timings or LLMTimings(
            prompt_tokens=0,
            completion_tokens=0,
            prompt_eval_ms=0.0,
            ttft_ms=0.0,
            generation_ms=0.0,
            tokens_per_sec=0.0,
        )
        return LLMGenerateResponse(
            model_id=self.model_id,
            text="".join(parts).strip(),
            finish_reason=finish_reason,
            timings=timings,
        )

    def close(self) -> None:
        """Close Llama C++ context safely without shutdown TypeError."""
        with self._lock:
            if self._llm is not None:
                try:
                    if hasattr(self._llm, "close"):
                        self._llm.close()
                finally:
                    self._llm = None
                    gc.collect()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()
