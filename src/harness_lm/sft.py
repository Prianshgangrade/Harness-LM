"""Supervised fine-tuning (SFT) features for the QLoRA Qwen-med generator (context/02 section 6).

Pure: the tokenizer is passed in as ``tokenize(text) -> list[int]`` (it must tokenise special tokens as specials
and add no BOS/EOS; for Qwen2 that is ``tokenizer(text, add_special_tokens=False)["input_ids"]``). No torch here.

A training sequence is ``ids(prefix) + ids(context) + ids(suffix) + ids(target + end_token)``: the prompt is the
exact inference prompt of ``prompts.build_mcq_prompt(..., template="chatml", style="rationale")`` for the kept
passages, and only the target positions (explanation, ``Final Answer: X`` line and the end token) are labelled.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field

from harness_lm.config import SFT_TARGET_MAX_TOKENS
from harness_lm.data import question_key
from harness_lm.prompts import build_mcq_prompt_parts, fit_passages_to_budget, render_context_block

__all__ = ["SFTFeatures", "SFTStats", "build_sft_features", "build_sft_dataset", "shorten_target"]

logger = logging.getLogger(__name__)

Tokenize = Callable[[str], list[int]]

_FINAL_ANSWER_PREFIX = "Final Answer:"


@dataclass(frozen=True)
class SFTFeatures:
    """One tokenised SFT row: ``labels[i] == ignore_index`` for every prompt position."""

    input_ids: list[int]
    labels: list[int]
    passages_kept: int
    context_truncated: bool
    target_truncated: bool


@dataclass
class SFTStats:
    """Per-split counts reported in ``qlora_metrics.json`` (``data.stats.<split>``)."""

    rows_in: int = 0
    duplicates_removed: int = 0
    context_truncated: int = 0
    target_truncated: int = 0
    dropped_too_long: int = 0
    rows_out: int = 0


@dataclass
class _Target:
    text: str
    ids: list[int]
    truncated: bool = field(default=False)


def _split_target(target: str) -> tuple[str, str]:
    """Split ``target`` into ``(explanation, final_line)``; the final line is the LAST ``Final Answer:`` line."""
    idx = target.rfind(_FINAL_ANSWER_PREFIX)
    if idx < 0:
        return target.rstrip(), ""
    return target[:idx].rstrip(), target[idx:].strip()


def shorten_target(target: str, *, tokenize: Tokenize, end_token: str, max_tokens: int) -> tuple[str, bool]:
    """Drop trailing explanation words until ``len(tokenize(target + end_token)) <= max_tokens``.

    The ``Final Answer: X`` line is always kept (even when it alone exceeds ``max_tokens``). Returns
    ``(target, truncated)``.
    """
    if len(tokenize(target + end_token)) <= max_tokens:
        return target, False
    explanation, final = _split_target(target)
    words = explanation.split()

    def render(n: int) -> str:
        body = " ".join(words[:n])
        if not final:
            return body
        return f"{body}\n{final}" if body else final

    lo, hi, best = 0, len(words), 0  # binary search on the number of explanation words kept
    while lo <= hi:
        mid = (lo + hi) // 2
        if len(tokenize(render(mid) + end_token)) <= max_tokens:
            best, lo = mid, mid + 1
        else:
            hi = mid - 1
    # defensive: a non-monotonic tokenizer must still never exceed the cap when words can be dropped
    while best > 0 and len(tokenize(render(best) + end_token)) > max_tokens:
        best -= 1
    return render(best), True


def _closed_book_prefix(record: Mapping) -> tuple[str, str]:
    """Prefix/suffix of the closed-book prompt (used when no passage fits: the instruction then omits "context")."""
    parts = build_mcq_prompt_parts(record["question"], record["options"], (), template="chatml", style="rationale")
    return parts.prefix, parts.suffix


def build_sft_features(
    record: Mapping,
    *,
    tokenize: Tokenize,
    max_length: int,
    end_token: str = "<|im_end|>",
    target_max_tokens: int = SFT_TARGET_MAX_TOKENS,
    ignore_index: int = -100,
) -> SFTFeatures | None:
    """Tokenise one SFT JSONL row (context/03 section 4) for training; ``None`` when it cannot fit ``max_length``.

    1. The target (+ ``end_token``) is shortened word-wise to ``target_max_tokens`` keeping ``Final Answer: X``.
    2. Passages are fitted passage-wise (rank order) to what remains of ``max_length`` after prefix, suffix and
       target; the context block is re-rendered from the kept passages (it still ends with ``[END OF DOCUMENTS]``).
    3. ``None`` when prefix + suffix + target alone exceed ``max_length`` (the row is dropped).
    4. Labels: ``ignore_index`` on prompt positions, the target ids (the last one is the end-token id) after.
    """
    if max_length < 1:
        raise ValueError(f"max_length must be >= 1, got {max_length}.")
    target, target_truncated = shorten_target(
        str(record["target"]), tokenize=tokenize, end_token=end_token, max_tokens=target_max_tokens
    )
    target_ids = tokenize(target + end_token)
    prefix, suffix = str(record["prompt_prefix"]), str(record["prompt_suffix"])
    stored = [str(p) for p in record.get("context_passages") or ()]

    prefix_ids, suffix_ids = tokenize(prefix), tokenize(suffix)
    fixed = len(prefix_ids) + len(suffix_ids) + len(target_ids)
    if fixed > max_length:
        return None

    def count(text: str) -> int:
        return len(tokenize(text))

    kept: list[str] = []
    context_ids: list[int] = []
    if stored:
        budget = max_length - fixed - count(render_context_block([]))
        # The block adds headers/separators around each passage; shrink the budget until the rendered block fits.
        while budget > 0:
            kept = fit_passages_to_budget(stored, count, budget)
            context_ids = tokenize(render_context_block(kept)) if kept else []
            overflow = fixed + len(context_ids) - max_length
            if overflow <= 0:
                break
            budget -= overflow
        else:
            kept, context_ids = [], []
        if not kept:
            # No passage fits: train on the closed-book prompt inference would send (no "context" instruction).
            prefix, suffix = _closed_book_prefix(record)
            prefix_ids, suffix_ids = tokenize(prefix), tokenize(suffix)
            if len(prefix_ids) + len(suffix_ids) + len(target_ids) > max_length:
                return None
    context_truncated = len(kept) < len([p for p in stored if p.strip()]) or any(
        k != s.strip() for k, s in zip(kept, (p for p in stored if p.strip()), strict=False)
    )

    prompt_ids = prefix_ids + context_ids + suffix_ids
    return SFTFeatures(
        input_ids=prompt_ids + target_ids,
        labels=[ignore_index] * len(prompt_ids) + list(target_ids),
        passages_kept=len(kept),
        context_truncated=context_truncated,
        target_truncated=target_truncated,
    )


def _dedup_key(record: Mapping) -> str:
    qkey = record.get("qkey")
    return str(qkey) if qkey else question_key(str(record["question"]))


def build_sft_dataset(
    records: Iterable[Mapping],
    *,
    tokenize: Tokenize,
    max_length: int,
    end_token: str = "<|im_end|>",
    target_max_tokens: int = SFT_TARGET_MAX_TOKENS,
    ignore_index: int = -100,
) -> tuple[list[tuple[Mapping, SFTFeatures]], SFTStats]:
    """Featurise a split: exact question duplicates (same ``qkey``; first wins) are removed, then
    :func:`build_sft_features` per row; returns ``([(record, features), ...], stats)`` for the kept rows."""
    stats = SFTStats()
    seen: set[str] = set()
    out: list[tuple[Mapping, SFTFeatures]] = []
    for record in records:
        stats.rows_in += 1
        key = _dedup_key(record)
        if key in seen:
            stats.duplicates_removed += 1
            continue
        seen.add(key)
        feats = build_sft_features(
            record,
            tokenize=tokenize,
            max_length=max_length,
            end_token=end_token,
            target_max_tokens=target_max_tokens,
            ignore_index=ignore_index,
        )
        if feats is None:
            stats.dropped_too_long += 1
            continue
        stats.context_truncated += int(feats.context_truncated)
        stats.target_truncated += int(feats.target_truncated)
        out.append((record, feats))
    stats.rows_out = len(out)
    if stats.dropped_too_long:
        logger.warning(
            "%d SFT row(s) dropped: prompt + target exceed max_length=%d.", stats.dropped_too_long, max_length
        )
    return out, stats


def summarize_lengths(features: Sequence[SFTFeatures]) -> dict[str, float]:
    """Mean / max sequence length of featurised rows (for logs)."""
    if not features:
        return {"mean": 0.0, "max": 0.0}
    lengths = [len(f.input_ids) for f in features]
    return {"mean": sum(lengths) / len(lengths), "max": float(max(lengths))}
