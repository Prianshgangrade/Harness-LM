"""Shared training utilities: pooling, HF encoding, losses, step arithmetic, checkpoint tracking, cache keys.

This is the only ``harness_lm`` module allowed to import torch / transformers at top level (rule B1).
Everything here is pure logic that ``scripts/distill.py`` and ``scripts/finetune_medqa.py`` call, so it is
unit-tested on CPU with a tiny random BERT.

Conventions:
    * Student (MiniLM): mean pooling over non-padding tokens, L2-normalised.
    * Teacher (BGE v1.5): CLS pooling, L2-normalised, ``BGE_QUERY_INSTRUCTION`` prepended to queries only.
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import math
import random
import re
from collections.abc import Iterable, Sequence
from typing import Any, Literal

import numpy as np
import torch
import torch.nn.functional as F
import transformers  # noqa: F401  (heavy dependency allowed at top level in this module only)
from torch import Tensor

from harness_lm.config import BGE_QUERY_INSTRUCTION

logger = logging.getLogger(__name__)

PoolingMode = Literal["mean", "cls"]

# Large negative used to remove false-negative columns from the MNRL softmax (safe in fp16 too).
_MASK_VALUE = -1e4


# ------------------------------------------------------------------------------------------------ seeding
def set_seed(seed: int) -> None:
    """Seed ``random``, ``numpy`` and ``torch`` (CPU and, if available, all CUDA devices)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ------------------------------------------------------------------------------------------------ pooling
def pool(last_hidden_state: Tensor, attention_mask: Tensor, mode: PoolingMode) -> Tensor:
    """Pool token embeddings ``(B, T, H)`` into sentence embeddings ``(B, H)``.

    ``mean``: average over positions where ``attention_mask`` is 1 (token count clamped to >= 1).
    ``cls``: the first token, ``last_hidden_state[:, 0]``.
    """
    if mode == "cls":
        return last_hidden_state[:, 0]
    if mode == "mean":
        mask = attention_mask.unsqueeze(-1).to(last_hidden_state.dtype)
        summed = (last_hidden_state * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1.0)
        return summed / counts
    raise ValueError(f"unknown pooling mode {mode!r} (expected 'mean' or 'cls')")


def _device_type(device: Any) -> str:
    return torch.device(device).type


def encode_hf(
    model: Any,
    tokenizer: Any,
    texts: Sequence[str],
    *,
    device: Any,
    max_length: int,
    batch_size: int = 32,
    pooling: PoolingMode = "mean",
    normalize: bool = True,
    query_instruction: str | None = None,
    grad: bool = False,
    amp: bool = False,
) -> Tensor:
    """Encode ``texts`` with a Hugging Face encoder and return float32 embeddings ``(N, H)`` on ``device``.

    Texts are tokenized per batch (``padding=True, truncation=True, max_length``), passed through the model
    with their attention mask (and ``token_type_ids`` when the tokenizer produces them), pooled with
    :func:`pool` and optionally L2-normalised. ``query_instruction`` (if given) is prepended to every text.
    Gradients are disabled unless ``grad=True``; fp16 autocast is used only when ``amp`` and on CUDA.
    The model's train/eval mode is left untouched (callers put frozen encoders in eval mode).
    """
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    items = [str(t) for t in texts]
    if query_instruction:
        items = [query_instruction + t for t in items]
    if not items:
        hidden = getattr(getattr(model, "config", None), "hidden_size", 0)
        return torch.empty((0, int(hidden)), dtype=torch.float32, device=device)

    use_amp = bool(amp) and _device_type(device) == "cuda"
    chunks: list[Tensor] = []
    grad_ctx = torch.enable_grad if grad else torch.no_grad
    with grad_ctx():
        for start in range(0, len(items), batch_size):
            batch = items[start : start + batch_size]
            enc = tokenizer(batch, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
            input_ids = enc["input_ids"].to(device)
            attention_mask = enc["attention_mask"].to(device)
            kwargs: dict[str, Tensor] = {"input_ids": input_ids, "attention_mask": attention_mask}
            if "token_type_ids" in enc and enc["token_type_ids"] is not None:
                kwargs["token_type_ids"] = enc["token_type_ids"].to(device)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                out = model(**kwargs)
            hidden = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
            emb = pool(hidden.float(), attention_mask, pooling)
            if normalize:
                emb = F.normalize(emb, p=2, dim=-1)
            chunks.append(emb)
    return torch.cat(chunks, dim=0)


def teacher_encode(
    model: Any,
    tokenizer: Any,
    texts: Sequence[str],
    *,
    is_query: bool,
    device: Any,
    max_length: int,
    batch_size: int = 32,
) -> Tensor:
    """Encode with the BGE convention: CLS pooling, L2 norm, ``BGE_QUERY_INSTRUCTION`` iff ``is_query``."""
    return encode_hf(
        model,
        tokenizer,
        texts,
        device=device,
        max_length=max_length,
        batch_size=batch_size,
        pooling="cls",
        normalize=True,
        query_instruction=BGE_QUERY_INSTRUCTION if is_query else None,
        grad=False,
        amp=False,
    )


# ------------------------------------------------------------------------------------------------ losses
def relational_kd_loss(s_q: Tensor, s_p: Tensor, t_q: Tensor, t_p: Tensor, temperature: float = 0.05) -> Tensor:
    """Relational distillation: ``KL(teacher || student)`` over in-batch query->passage score distributions.

    Student scores ``s_q @ s_p.T / T`` and teacher scores ``t_q @ t_p.T / T`` are compared row-wise after a
    softmax (``batchmean`` reduction). Student and teacher dimensions may differ (no projection is needed);
    the teacher side is detached.
    """
    if temperature <= 0:
        raise ValueError("temperature must be > 0")
    if s_q.shape[0] != t_q.shape[0] or s_p.shape[0] != t_p.shape[0]:
        raise ValueError("student and teacher batches must have the same number of queries and passages")
    student = (s_q.float() @ s_p.float().T) / temperature
    teacher = (t_q.detach().float() @ t_p.detach().float().T) / temperature
    return F.kl_div(
        F.log_softmax(student, dim=-1),
        F.log_softmax(teacher, dim=-1),
        reduction="batchmean",
        log_target=True,
    )


_WS = re.compile(r"\s+")


def _norm_text(text: str) -> str:
    return _WS.sub(" ", str(text)).strip().casefold()


def mnrl_loss(
    q: Tensor,
    p: Tensor,
    negs: list[Tensor],
    positives_text: Sequence[str],
    negatives_text: list[list[str]],
    temperature: float = 0.05,
    extra_mask: Tensor | None = None,
) -> Tensor:
    """Multiple-negatives ranking loss with in-batch positives and hard negatives, false negatives masked.

    Candidates are ``torch.cat([p] + negs)``: column ``i`` is row ``i``'s positive and column ``B*(k+1) + j``
    is ``negs[k][j]``, whose text is ``negatives_text[j][k]`` (``negatives_text`` is per row, like the
    retriever JSONL ``negatives`` field). Logits are ``q @ C.T / temperature``. For every row ``i`` each
    column whose (casefolded, whitespace-collapsed) text equals row ``i``'s positive text is masked with a
    large negative value, except column ``i`` itself. Targets are ``arange(B)``.

    ``extra_mask`` (optional, bool, shape ``(B, B * (1 + len(negs)))``) masks further known false negatives,
    e.g. columns whose document is judged relevant to row ``i`` in the qrels; column ``i`` is never masked.
    """
    if temperature <= 0:
        raise ValueError("temperature must be > 0")
    batch = q.shape[0]
    if p.shape[0] != batch or len(positives_text) != batch:
        raise ValueError("q, p and positives_text must have the same batch size")
    if negs:
        if len(negatives_text) != batch:
            raise ValueError("negatives_text must have one list per row")
        for k, n in enumerate(negs):
            if n.shape[0] != batch:
                raise ValueError(f"negs[{k}] has {n.shape[0]} rows, expected {batch}")
        for j, row in enumerate(negatives_text):
            if len(row) < len(negs):
                raise ValueError(f"negatives_text[{j}] has {len(row)} texts, expected {len(negs)}")

    cand_text = [_norm_text(t) for t in positives_text]
    for k in range(len(negs)):
        cand_text.extend(_norm_text(negatives_text[j][k]) for j in range(batch))

    candidates = torch.cat([p] + list(negs), dim=0)
    logits = (q @ candidates.T) / temperature

    pos_norm = cand_text[:batch]
    mask = torch.tensor([[pt == ct for ct in cand_text] for pt in pos_norm], dtype=torch.bool, device=logits.device)
    if extra_mask is not None:
        if tuple(extra_mask.shape) != tuple(mask.shape):
            raise ValueError(f"extra_mask has shape {tuple(extra_mask.shape)}, expected {tuple(mask.shape)}")
        mask = mask | extra_mask.to(device=logits.device, dtype=torch.bool)
    idx = torch.arange(batch, device=logits.device)
    mask[idx, idx] = False
    logits = logits.masked_fill(mask, _MASK_VALUE)
    return F.cross_entropy(logits, idx)


def _pos_neg_scores(q: Tensor, p: Tensor, negs: list[Tensor]) -> tuple[Tensor, Tensor]:
    if not negs:
        raise ValueError("at least one negative is required")
    s_pos = (q * p).sum(dim=-1)
    s_negs = torch.stack([(q * n).sum(dim=-1) for n in negs], dim=1)
    return s_pos, s_negs


def margin_mse_loss(q: Tensor, p: Tensor, negs: list[Tensor], t_pos: Tensor, t_negs: Tensor) -> Tensor:
    """Margin-MSE: MSE between student margins ``s(q,p) - s(q,n_k)`` and teacher margins ``t_pos - t_negs``.

    ``t_pos`` is ``(B,)`` and ``t_negs`` is ``(B, K)`` (teacher scores, e.g. cached cosine similarities).
    """
    s_pos, s_negs = _pos_neg_scores(q, p, negs)
    t_pos = t_pos.to(device=s_pos.device, dtype=s_pos.dtype).detach()
    t_negs = t_negs.to(device=s_pos.device, dtype=s_pos.dtype).detach()
    if t_negs.dim() == 1:
        t_negs = t_negs.unsqueeze(1)
    if t_negs.shape != s_negs.shape:
        raise ValueError(f"t_negs shape {tuple(t_negs.shape)} does not match student {tuple(s_negs.shape)}")
    return F.mse_loss(s_pos.unsqueeze(1) - s_negs, t_pos.unsqueeze(1) - t_negs)


def soft_margin_loss(q: Tensor, p: Tensor, negs: list[Tensor], margin: float = 0.15) -> Tensor:
    """Hinge on the score margin: ``mean(clamp(margin - (s_pos - s_neg), min=0))`` over all (row, negative)."""
    s_pos, s_negs = _pos_neg_scores(q, p, negs)
    return torch.clamp(margin - (s_pos.unsqueeze(1) - s_negs), min=0.0).mean()


# ------------------------------------------------------------------------------------------------ step math
def optimizer_steps_per_epoch(num_batches: int, grad_accum: int) -> int:
    """Optimizer steps per epoch when the last (possibly partial) window also steps: ``ceil(n / grad_accum)``."""
    if grad_accum < 1:
        raise ValueError("grad_accum must be >= 1")
    if num_batches < 0:
        raise ValueError("num_batches must be >= 0")
    return math.ceil(num_batches / grad_accum)


def accumulation_divisor(step_index: int, num_batches: int, grad_accum: int) -> int:
    """Number of micro-batches in the accumulation window containing ``step_index`` (0-based batch index).

    Every window holds ``grad_accum`` batches except the last one, which holds the remainder.
    """
    if grad_accum < 1:
        raise ValueError("grad_accum must be >= 1")
    if not 0 <= step_index < num_batches:
        raise ValueError(f"step_index {step_index} outside [0, {num_batches})")
    window_start = (step_index // grad_accum) * grad_accum
    return min(grad_accum, num_batches - window_start)


# ------------------------------------------------------------------------------------------------ checkpoints
class BestCheckpoint:
    """Track the best validation value and keep a CPU deep copy of the corresponding ``state_dict``."""

    def __init__(self, mode: str = "max") -> None:
        if mode not in ("max", "min"):
            raise ValueError("mode must be 'max' or 'min'")
        self.mode = mode
        self.best: float | None = None
        self.best_step: Any = None
        self._state: dict[str, Tensor] | None = None

    def _improves(self, value: float) -> bool:
        if self.best is None:
            return True
        return value > self.best if self.mode == "max" else value < self.best

    def update(self, value: float, model: Any, step: Any) -> bool:
        """Record ``model``'s weights if ``value`` strictly improves on the best so far; return whether it did."""
        value = float(value)
        if math.isnan(value) or not self._improves(value):
            return False
        self.best = value
        self.best_step = step
        self._state = {k: v.detach().to("cpu", copy=True).clone() for k, v in model.state_dict().items()}
        logger.info("new best %.6f at step %s", value, step)
        return True

    def restore(self, model: Any) -> None:
        """Load the best recorded weights into ``model``; ``RuntimeError`` if nothing was recorded."""
        if self._state is None:
            raise RuntimeError("BestCheckpoint.restore called before any checkpoint was recorded")
        model.load_state_dict(copy.deepcopy(self._state))


# ------------------------------------------------------------------------------------------------ cache keys
def digest_texts(texts: Iterable[str]) -> str:
    """sha256 hex digest over the texts, each encoded as an 8-byte big-endian length prefix + utf-8 bytes."""
    h = hashlib.sha256()
    for text in texts:
        data = str(text).encode("utf-8")
        h.update(len(data).to_bytes(8, "big"))
        h.update(data)
    return h.hexdigest()


def teacher_cache_key(texts_digest: str, model: str, max_length: int, pooling: str, instruction: str | None) -> str:
    """sha256 hex key over every argument that changes cached teacher outputs."""
    payload = json.dumps(
        {
            "format": 1,
            "texts_digest": texts_digest,
            "model": model,
            "max_length": int(max_length),
            "pooling": pooling,
            "instruction": instruction,
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
