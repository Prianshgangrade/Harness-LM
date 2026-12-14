"""Prompt templates, stop sequences and context budgeting for Phi-2 (context/02 section 5, context/04 section 6).

Pure module (stdlib only). Phi-2 uses the ``Instruct: ...\\nOutput:`` format; retrieved passages are rendered as
``[Document n]`` blocks terminated by ``[END OF DOCUMENTS]``. Every prompt the pipeline sends is built here so the
CLI, the evaluation code and the dashboard can never drift apart.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Mapping, Sequence

logger = logging.getLogger(__name__)

# Free-form answers may contain blank lines (lists, paragraphs): no "\n\n" stop, rely on max_tokens instead.
STOP_FREEFORM: tuple[str, ...] = ("<|endoftext|>", "\nInstruct:", "\nQuestion:", "[Document", "[END OF DOCUMENTS]")
# MCQ answers are a letter (plus maybe the option text): stop at the first blank line.
STOP_MCQ: tuple[str, ...] = ("<|endoftext|>", "\nInstruct:", "\nQuestion:", "\n\n")

ABSTAIN_MESSAGE: str = (
    "Insufficient evidence in the indexed corpus to answer this reliably "
    "(retrieval confidence is low). Try rephrasing the question or index a corpus that covers this topic."
)
NO_ANSWER_MESSAGE: str = "No answer was generated. The model returned an empty response."

END_OF_DOCUMENTS = "[END OF DOCUMENTS]"

_FREEFORM_INSTRUCTION = (
    "Answer the user's question accurately using only the context provided below. "
    "If the context does not contain the answer, say so."
)
_FREEFORM_LOW_CONFIDENCE_INSTRUCTION = (
    "The retrieved context may not be relevant to the question. Answer only if the context below supports the "
    "answer; otherwise explicitly say that the indexed documents do not cover it."
)
_FREEFORM_NO_CONTEXT_INSTRUCTION = "Answer the user's question accurately and concisely."

_WORD_END_RE = re.compile(r"\S+")


def format_context(passages: Sequence[str]) -> str:
    """Render passages as ``[Document 1]\\n<text>\\n\\n[Document 2]\\n<text>\\n\\n[END OF DOCUMENTS]``.

    Passages are stripped; numbering starts at 1 and follows the given (rank) order.
    """
    parts = [f"[Document {rank}]\n{str(passage).strip()}" for rank, passage in enumerate(passages, start=1)]
    parts.append(END_OF_DOCUMENTS)
    return "\n\n".join(parts)


def _normalise_options(options: Sequence[tuple[str, str]] | Sequence[Mapping[str, str]]) -> list[tuple[str, str]]:
    """Accept ``(key, value)`` tuples or ``{"key": ..., "value": ...}`` dicts; return ``[(KEY, value), ...]``."""
    out: list[tuple[str, str]] = []
    for opt in options:
        if isinstance(opt, Mapping):
            key, value = opt["key"], opt["value"]
        else:
            key, value = opt[0], opt[1]
        out.append((str(key).strip().upper(), str(value).strip()))
    return out


def build_freeform_prompt(question: str, passages: Sequence[str], confident: bool = True) -> str:
    """Phi-2 free-form RAG prompt.

    ``confident=False`` switches to an instruction that asks the model to say when the documents do not cover
    the question. With no passages the Context block is omitted.
    """
    question = str(question).strip()
    if passages:
        instruction = _FREEFORM_INSTRUCTION if confident else _FREEFORM_LOW_CONFIDENCE_INSTRUCTION
        return f"Instruct: {instruction}\nContext:\n{format_context(passages)}\n\nQuestion: {question}\nOutput:"
    return f"Instruct: {_FREEFORM_NO_CONTEXT_INSTRUCTION}\nQuestion: {question}\nOutput:"


def build_mcq_prompt(
    question: str,
    options: Sequence[tuple[str, str]] | Sequence[Mapping[str, str]],
    passages: Sequence[str] = (),
) -> str:
    """Phi-2 multiple-choice prompt; ``passages=()`` gives the closed-book variant (no Context block)."""
    opts = _normalise_options(options)
    if not opts:
        raise ValueError("build_mcq_prompt needs at least one option.")
    letters = ", ".join(key for key, _ in opts)
    options_str = "\n".join(f"{key}. {value}" for key, value in opts)
    question = str(question).strip()
    if passages:
        instruction = (
            "Answer the multiple-choice question using the context provided below. "
            f"Reply with the letter ({letters}) of the correct option."
        )
        context = f"Context:\n{format_context(passages)}\n\n"
    else:
        instruction = f"Answer the multiple-choice question. Reply with the letter ({letters}) of the correct option."
        context = ""
    return f"Instruct: {instruction}\n{context}Question: {question}\nOptions:\n{options_str}\nOutput:"


def _truncate_to_budget(passage: str, count_tokens: Callable[[str], int], budget: int) -> str:
    """Longest word-boundary prefix of ``passage`` with ``count_tokens(prefix) <= budget`` ("" if none)."""
    ends = [m.end() for m in _WORD_END_RE.finditer(passage)]
    lo, hi, best = 1, len(ends), 0
    while lo <= hi:  # binary search on the number of whole words kept (token counts grow with the prefix)
        mid = (lo + hi) // 2
        if count_tokens(passage[: ends[mid - 1]]) <= budget:
            best, lo = mid, mid + 1
        else:
            hi = mid - 1
    # defensive: a non-monotonic tokenizer must still never push us over budget
    while best > 0 and count_tokens(passage[: ends[best - 1]]) > budget:
        best -= 1
    return passage[: ends[best - 1]] if best else ""


def fit_passages_to_budget(
    passages: Sequence[str],
    count_tokens: Callable[[str], int],
    budget_tokens: int,
    min_passage_tokens: int = 32,
) -> list[str]:
    """Keep the highest-ranked passages whose summed token count fits ``budget_tokens``.

    Passages are taken in rank order. The first passage that does not fit is truncated on a word boundary when at
    least ``min_passage_tokens`` tokens of budget remain (otherwise it is dropped); it and every lower-ranked
    passage after it are dropped, so a lower-ranked passage never displaces a higher-ranked one. Blank passages
    are skipped. ``sum(count_tokens(p) for p in result) <= budget_tokens`` always holds.
    """
    kept: list[str] = []
    if budget_tokens <= 0:
        return kept
    used = 0
    for rank, passage in enumerate(passages, start=1):
        text = str(passage).strip()
        if not text:
            continue
        n = count_tokens(text)
        if used + n <= budget_tokens:
            kept.append(text)
            used += n
            continue
        remaining = budget_tokens - used
        if remaining >= min_passage_tokens:
            truncated = _truncate_to_budget(text, count_tokens, remaining)
            if truncated:
                kept.append(truncated)
                used += count_tokens(truncated)
        logger.debug(
            "Context budget of %d tokens reached at passage %d of %d: kept %d passage(s).",
            budget_tokens,
            rank,
            len(passages),
            len(kept),
        )
        break
    return kept
