"""Lazy, strictly offline local Cross-Encoder Stage-2 reranker wrapper."""

from __future__ import annotations

import gc
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from typing_extensions import Self

from harness_lm.contracts import EdgeError, EdgeRuntimeError, ErrorCode

_RERANKER_LOCK = threading.Lock()


class LocalCrossEncoderReranker:
    """Lazy wrapper loading CrossEncoder strictly from local disk (`local_files_only=True`)."""

    def __init__(self, local_dir: Path | str, device: str = "cpu") -> None:
        self.local_dir = Path(local_dir)
        self.device = device
        self._model: Any = None

    @property
    def is_loaded(self) -> bool:
        """Return True only after the PyTorch Cross-Encoder weights are actually loaded."""
        return self._model is not None

    def _ensure_loaded(self) -> Any:
        if self._model is not None:
            return self._model

        if not self.local_dir.exists() or not (self.local_dir / "config.json").exists():
            raise EdgeRuntimeError(
                EdgeError(
                    code=ErrorCode.ASSET_MISSING,
                    component="hybrid-retriever",
                    message=(
                        f"Local Cross-Encoder weights missing at '{self.local_dir}'. "
                        "Remote download from Hugging Face Hub is forbidden."
                    ),
                    recoverable=True,
                    details={"local_dir": str(self.local_dir)},
                )
            )

        import torch

        if not hasattr(torch, "float8_e8m0fnu"):
            torch.float8_e8m0fnu = getattr(torch, "float8_e4m3fn", torch.float16)
        from sentence_transformers import CrossEncoder

        self._model = CrossEncoder(
            str(self.local_dir),
            device=self.device,
            local_files_only=True,
        )
        return self._model

    def score_pairs(self, query: str, candidate_texts: Sequence[str]) -> list[float]:
        """Score `(query, text)` pairs lazily inside a process lock."""
        if not candidate_texts:
            return []
        with _RERANKER_LOCK:
            model = self._ensure_loaded()
            pairs = [[query, text] for text in candidate_texts]
            raw_scores = model.predict(pairs)
            return [float(val) for val in raw_scores]

    def close(self) -> None:
        """Release PyTorch Cross-Encoder memory cleanly."""
        if self._model is not None:
            self._model = None
            gc.collect()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()
