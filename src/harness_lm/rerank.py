"""Optional cross-encoder re-ranking (context/02 section 7).

``sentence_transformers`` is imported lazily inside :class:`CrossEncoderReranker` (rule B1). The model is loaded from
the local copy made by ``scripts/download_model.py --reranker`` when present, otherwise from the Hugging Face cache.
Loading always passes ``local_files_only=True`` (offline rule B8): nothing is downloaded at runtime. Verified loading
is ``OfflineAssetManager.reranker_dir()`` passing the checked folder as ``model`` (``RAGPipeline.from_defaults``).
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol, runtime_checkable

from harness_lm.config import RERANKER_MODEL, Paths

logger = logging.getLogger(__name__)


@runtime_checkable
class Reranker(Protocol):
    """Scores (query, passage) pairs; higher means more relevant."""

    def score(self, query: str, passages: Sequence[str]) -> list[float]: ...


RERANKER_WEIGHT_FILES = ("model.safetensors", "pytorch_model.bin")


def reranker_copy_complete(local_dir: Path) -> bool:
    """True if ``local_dir`` holds a config, a tokenizer and weights of the cross-encoder."""
    local_dir = Path(local_dir)
    return (
        (local_dir / "config.json").is_file()
        and ((local_dir / "tokenizer.json").is_file() or (local_dir / "vocab.txt").is_file())
        and any((local_dir / w).is_file() for w in RERANKER_WEIGHT_FILES)
    )


def resolve_reranker_model(model: str | Path | None = None, paths: Paths | None = None) -> str:
    """``model`` if given, else ``Paths.reranker_local_dir`` when it holds a COMPLETE copy, else
    :data:`RERANKER_MODEL` (Hugging Face cache / hub). An empty or partial folder is ignored."""
    if model is not None:
        return str(model)
    local = (paths or Paths()).reranker_local_dir
    return str(local) if reranker_copy_complete(local) else RERANKER_MODEL


class CrossEncoderReranker:
    """sentence-transformers ``CrossEncoder`` wrapper implementing :class:`Reranker`."""

    def __init__(self, model: str | Path | None = None, paths: Paths | None = None, device: str = "cpu") -> None:
        """Load the cross-encoder from local files only. Raises ``ImportError`` (with the install command) if
        sentence-transformers is missing; loading errors from the library (e.g. no cached copy) propagate."""
        self.model_name = resolve_reranker_model(model, paths)
        self.device = device
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise ImportError(
                'sentence-transformers is required for re-ranking. Install it with: pip install -e ".[rerank]"'
            ) from exc
        self._model = CrossEncoder(self.model_name, device=device, local_files_only=True)
        logger.info("Loaded cross-encoder %s on %s.", self.model_name, device)

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        """Relevance score per passage, as plain Python floats, in input order."""
        passages = list(passages)
        if not passages:
            return []
        raw = self._model.predict(
            [(query, passage) for passage in passages], show_progress_bar=False, convert_to_numpy=True
        )
        return [float(x) for x in list(raw)]


def rerank(results: list[dict], scores: Sequence[float], keep: int) -> list[dict]:
    """Copy each result dict, add ``"rerank_score"``, stable-sort by it descending and keep the first ``keep``."""
    if len(results) != len(scores):
        raise ValueError(f"Got {len(scores)} scores for {len(results)} results.")
    if keep < 0:
        raise ValueError("keep must be >= 0.")
    scored = []
    for item, score in zip(results, scores, strict=True):
        copy = dict(item)
        copy["rerank_score"] = float(score)
        scored.append(copy)
    scored.sort(key=lambda r: r["rerank_score"], reverse=True)  # list.sort is stable
    return scored[:keep]
