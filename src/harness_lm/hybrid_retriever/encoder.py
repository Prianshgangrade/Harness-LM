"""Pure-offline ONNX Runtime MiniLM encoder using fast Rust tokenizers (zero torch/transformers)."""

from __future__ import annotations

import gc
import logging
import os
import threading
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer
from typing_extensions import Self

from harness_lm.contracts import EdgeError, EdgeRuntimeError, ErrorCode

logger = logging.getLogger(__name__)

_TOKENIZER_LOCK = threading.Lock()


class OnnxTextEncoder:
    """Managed INT8 ONNX bi-encoder with thread-safe tokenization and bounded batching."""

    def __init__(
        self,
        onnx_path: Path | str,
        tokenizer_json: Path | str,
        max_length: int = 256,
        batch_size: int = 32,
        providers: Sequence[str] = ("CPUExecutionProvider",),
        intra_op_threads: int | None = None,
    ) -> None:
        self.onnx_path = Path(onnx_path)
        self.tokenizer_json = Path(tokenizer_json)
        self.max_length = min(max_length, 256)
        self.batch_size = min(max(1, batch_size), 32)

        for label, file_path in (("ONNX model", self.onnx_path), ("tokenizer.json", self.tokenizer_json)):
            if not file_path.exists():
                raise EdgeRuntimeError(
                    EdgeError(
                        code=ErrorCode.ASSET_MISSING,
                        component="hybrid-retriever",
                        message=f"Missing {label} at '{file_path}'. Remote download is disabled.",
                        recoverable=False,
                        details={"path": str(file_path)},
                    )
                )

        try:
            self._tokenizer: Tokenizer | None = Tokenizer.from_file(str(self.tokenizer_json))
        except (OSError, RuntimeError, ValueError) as exc:
            raise EdgeRuntimeError(
                EdgeError(
                    code=ErrorCode.ASSET_CHECKSUM_MISMATCH,
                    component="hybrid-retriever",
                    message=f"Failed loading local tokenizer '{self.tokenizer_json}': {exc}",
                    recoverable=False,
                )
            ) from exc

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_opts.inter_op_num_threads = 1
        cpu_cap = max(1, min(int(os.cpu_count() or 4), 6))
        sess_opts.intra_op_num_threads = intra_op_threads if intra_op_threads is not None else cpu_cap

        available = set(ort.get_available_providers())
        requested = list(providers)
        selected = [ep for ep in requested if ep in available]
        if not selected:
            logger.warning(
                "Requested ONNX ExecutionProviders %s unavailable (%s); falling back to CPUExecutionProvider.",
                requested,
                sorted(available),
            )
            selected = ["CPUExecutionProvider"]

        try:
            self._session: ort.InferenceSession | None = ort.InferenceSession(
                str(self.onnx_path),
                sess_options=sess_opts,
                providers=selected,
            )
        except (OSError, RuntimeError, ValueError) as exc:
            raise EdgeRuntimeError(
                EdgeError(
                    code=ErrorCode.ENGINE_NOT_READY,
                    component="hybrid-retriever",
                    message=f"Failed initializing ONNX InferenceSession '{self.onnx_path}': {exc}",
                    recoverable=False,
                )
            ) from exc

        self.providers_used = self._session.get_providers()

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Encode texts into L2-compatible float32 embeddings with bounded batch size."""
        if self._session is None or self._tokenizer is None:
            raise EdgeRuntimeError(
                EdgeError(
                    code=ErrorCode.ENGINE_NOT_READY,
                    component="hybrid-retriever",
                    message="OnnxTextEncoder session has been closed.",
                )
            )

        text_list = list(texts)
        if not text_list:
            return np.empty((0, 0), dtype=np.float32)

        outputs_list: list[np.ndarray] = []
        for start in range(0, len(text_list), self.batch_size):
            batch = text_list[start : start + self.batch_size]
            with _TOKENIZER_LOCK:
                self._tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
                self._tokenizer.enable_truncation(max_length=self.max_length)
                encoded = self._tokenizer.encode_batch(batch)
                inputs = {
                    "input_ids": np.array([item.ids for item in encoded], dtype=np.int64),
                    "attention_mask": np.array([item.attention_mask for item in encoded], dtype=np.int64),
                }
            res = self._session.run(["embeddings"], inputs)
            outputs_list.append(res[0])

        return np.concatenate(outputs_list, axis=0).astype(np.float32, copy=False)

    def close(self) -> None:
        """Release native ONNX session and Rust tokenizer handles explicitly."""
        self._session = None
        self._tokenizer = None
        gc.collect()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()
