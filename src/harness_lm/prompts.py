"""Chat templates, prompt builders, stop sequences, untrusted-text neutralisation and token budgeting.

Pure module (stdlib + ``harness_lm.config``), context/02 section 7 and context/04 section 6. Every prompt the
pipeline, the evaluation code, the API and the dashboard send to a model is built here, so they can never drift
apart.

* Templates: ``phi2`` (``Instruct: {system}\\n{user}\\nOutput:``, byte-identical to the pre-merge prompts),
  ``chatml`` (Qwen) and ``zephyr`` (TinyLlama). Each model config names its template; a prompt rendered for one
  template is never sent to an engine of another.
* Retrieved passages are rendered as ``[Document n]`` blocks terminated by ``[END OF DOCUMENTS]`` in every
  template.
* Untrusted text (query, options, passages) is neutralised (:func:`neutralize_untrusted`) before templating, so
  data can never inject template special tokens or prompt markers.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from harness_lm import config

logger = logging.getLogger(__name__)

TEMPLATES = config.TEMPLATES

# Free-form answers may contain blank lines (lists, paragraphs): no "\n\n" stop, rely on max_tokens instead.
STOP_FREEFORM: tuple[str, ...] = ("<|endoftext|>", "\nInstruct:", "\nQuestion:", "[Document", "[END OF DOCUMENTS]")
# MCQ answers are a letter (plus maybe the option text): stop at the first blank line.
STOP_MCQ: tuple[str, ...] = ("<|endoftext|>", "\nInstruct:", "\nQuestion:", "\n\n")
_STOP_CHATML: tuple[str, ...] = ("<|im_end|>", "<|endoftext|>", "<|im_start|>")
_STOP_ZEPHYR: tuple[str, ...] = ("</s>", "<|user|>", "<|system|>")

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

_WORD_RE = re.compile(r"\S+")


# ------------------------------------------------------------------------------------------------ templates
@dataclass(frozen=True)
class ChatTemplate:
    """A model's prompt format: its special tokens, its stop sequences and how a (system, user) turn renders."""

    name: str
    special_tokens: tuple[str, ...]
    stop_freeform: tuple[str, ...]
    stop_mcq: tuple[str, ...]

    def render(self, system: str, user: str) -> str:
        """Render one system + user turn followed by the assistant opening (context/02 section 7)."""
        if self.name == "phi2":
            return f"Instruct: {system}\n{user}\nOutput:"
        if self.name == "chatml":
            return (
                f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"
            )
        if self.name == "zephyr":
            return f"<|system|>\n{system}</s>\n<|user|>\n{user}</s>\n<|assistant|>\n"
        raise ValueError(f"Unknown chat template {self.name!r}; expected one of {TEMPLATES}.")


_TEMPLATES: dict[str, ChatTemplate] = {
    "phi2": ChatTemplate("phi2", ("<|endoftext|>",), STOP_FREEFORM, STOP_MCQ),
    "chatml": ChatTemplate("chatml", ("<|im_start|>", "<|im_end|>", "<|endoftext|>"), _STOP_CHATML, _STOP_CHATML),
    "zephyr": ChatTemplate(
        "zephyr", ("<|system|>", "<|user|>", "<|assistant|>", "</s>", "<s>"), _STOP_ZEPHYR, _STOP_ZEPHYR
    ),
}
assert tuple(_TEMPLATES) == TEMPLATES, "prompts templates must match config.TEMPLATES"


def get_template(name: str) -> ChatTemplate:
    """The :class:`ChatTemplate` called ``name``; ``ValueError`` for unknown names."""
    try:
        return _TEMPLATES[name]
    except (KeyError, TypeError):
        raise ValueError(f"Unknown chat template {name!r}; expected one of {TEMPLATES}.") from None


def _check_style(style: str) -> None:
    if style not in config.MCQ_STYLES:
        raise ValueError(f"Unknown MCQ style {style!r}; expected one of {config.MCQ_STYLES}.")


def stops_for(template: str, kind: Literal["freeform", "mcq"], style: str = "letter") -> tuple[str, ...]:
    """Stop sequences for ``template`` and prompt ``kind``.

    phi2 free-form = :data:`STOP_FREEFORM`, phi2 MCQ = :data:`STOP_MCQ`; chatml and zephyr use their turn-end tokens
    for both kinds. Style ``"rationale"`` never contains ``"\\n\\n"`` (the explanation may have paragraphs).
    """
    tpl = get_template(template)
    _check_style(style)
    if kind == "freeform":
        stops = tpl.stop_freeform
    elif kind == "mcq":
        stops = tpl.stop_mcq
    else:
        raise ValueError(f"Unknown prompt kind {kind!r}; expected 'freeform' or 'mcq'.")
    if style == "rationale":
        stops = tuple(s for s in stops if s != "\n\n")
    return stops


# ------------------------------------------------------------------------------------------------ neutralisation
_LINE_LABEL_RE = re.compile(
    r"(?im)(^|(?<=\r))([^\S\r\n]*)(instruct|output|question|context|options|system|user|assistant):"
)
_END_OF_DOCS_RE = re.compile(r"\[(end of documents)\]", re.IGNORECASE)
_DOCUMENT_RE = re.compile(r"\[(document)(?=[\s\d])", re.IGNORECASE)


def neutralize_untrusted(text: str) -> str:
    """Defuse template special tokens and prompt markers in untrusted text (context/04 section 6.3); idempotent.

    1. ``<|`` -> ``< |`` and ``|>`` -> ``| >`` (kills ``<|im_start|>``, ``<|endoftext|>``, ``<|user|>``, ...).
    2. ``</s>`` -> ``< /s>`` and ``<s>`` -> ``< s>``.
    3. A line-start label ``Instruct:``, ``Output:``, ``Question:``, ``Context:``, ``Options:``, ``System:``,
       ``User:``, ``Assistant:`` (any case, after optional spaces) becomes ``<Label> -``.
    4. ``[END OF DOCUMENTS]`` -> ``(END OF DOCUMENTS)`` and ``[Document `` -> ``(Document `` (any case).
    """
    text = str(text)
    text = text.replace("<|", "< |").replace("|>", "| >")
    text = text.replace("</s>", "< /s>").replace("<s>", "< s>")
    text = _LINE_LABEL_RE.sub(lambda m: f"{m.group(1)}{m.group(2)}{m.group(3)} -", text)
    text = _END_OF_DOCS_RE.sub(lambda m: f"({m.group(1)})", text)
    return _DOCUMENT_RE.sub(lambda m: f"({m.group(1)}", text)


# ------------------------------------------------------------------------------------------------ context
def format_context(passages: Sequence[str]) -> str:
    """Render passages as ``[Document 1]\\n<text>\\n\\n[Document 2]\\n<text>\\n\\n[END OF DOCUMENTS]``.

    Passages are stripped (not neutralised: callers use :func:`render_context_block`); numbering starts at 1 and
    follows the given (rank) order.
    """
    parts = [f"[Document {rank}]\n{str(passage).strip()}" for rank, passage in enumerate(passages, start=1)]
    parts.append(END_OF_DOCUMENTS)
    return "\n\n".join(parts)


def render_context_block(passages: Sequence[str]) -> str:
    """``""`` when there are no passages, else ``"Context:\\n" + format_context(neutralised passages) + "\\n\\n"``."""
    if not passages:
        return ""
    return "Context:\n" + format_context([neutralize_untrusted(p) for p in passages]) + "\n\n"


# ------------------------------------------------------------------------------------------------ prompts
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


def build_freeform_prompt(
    question: str, passages: Sequence[str], confident: bool = True, *, template: str = "phi2"
) -> str:
    """Free-form RAG prompt in ``template``'s format.

    ``confident=False`` switches to an instruction that asks the model to say when the documents do not cover
    the question. With no passages the Context block is omitted. Question and passages are neutralised.
    """
    tpl = get_template(template)
    question = neutralize_untrusted(str(question)).strip()
    if passages:
        instruction = _FREEFORM_INSTRUCTION if confident else _FREEFORM_LOW_CONFIDENCE_INSTRUCTION
    else:
        instruction = _FREEFORM_NO_CONTEXT_INSTRUCTION
    return tpl.render(instruction, f"{render_context_block(passages)}Question: {question}")


@dataclass(frozen=True)
class PromptParts:
    """An MCQ prompt split around its context block; ``"".join(parts)`` is the full prompt.

    ``prefix`` = template header up to and including the user-turn opening, ``context`` =
    :func:`render_context_block` output, ``suffix`` = question + options + the template's assistant opening.
    """

    prefix: str
    context: str
    suffix: str

    def __iter__(self) -> Iterator[str]:
        return iter((self.prefix, self.context, self.suffix))


# Placeholder for the user turn when splitting a rendered template; it cannot occur in the system text.
_USER_SLOT = "\x00user\x00"


def _mcq_instruction(letters: str, has_context: bool, style: str) -> str:
    lead = (
        "Answer the multiple-choice question using the context provided below."
        if has_context
        else "Answer the multiple-choice question."
    )
    if style == "rationale":
        return (
            f"{lead} Explain your reasoning briefly, then finish with a final line "
            f'"Final Answer: <letter>" where <letter> is one of ({letters}).'
        )
    return f"{lead} Reply with the letter ({letters}) of the correct option."


def build_mcq_prompt_parts(
    question: str,
    options: Sequence[tuple[str, str]] | Sequence[Mapping[str, str]],
    passages: Sequence[str] = (),
    *,
    template: str = "phi2",
    style: Literal["letter", "rationale"] = "letter",
) -> PromptParts:
    """Multiple-choice prompt split into :class:`PromptParts` (see :func:`build_mcq_prompt`)."""
    tpl = get_template(template)
    _check_style(style)
    opts = _normalise_options(options)
    if not opts:
        raise ValueError("build_mcq_prompt needs at least one option.")
    letters = ", ".join(key for key, _ in opts)
    options_str = "\n".join(f"{key}. {neutralize_untrusted(value)}" for key, value in opts)
    question = neutralize_untrusted(str(question)).strip()
    system = _mcq_instruction(letters, bool(passages), style)
    head, tail = tpl.render(system, _USER_SLOT).split(_USER_SLOT)
    return PromptParts(
        prefix=head,
        context=render_context_block(passages),
        suffix=f"Question: {question}\nOptions:\n{options_str}{tail}",
    )


def build_mcq_prompt(
    question: str,
    options: Sequence[tuple[str, str]] | Sequence[Mapping[str, str]],
    passages: Sequence[str] = (),
    *,
    template: str = "phi2",
    style: Literal["letter", "rationale"] = "letter",
) -> str:
    """Multiple-choice prompt; ``passages=()`` gives the closed-book variant (no Context block).

    Question, options and passages are neutralised. phi2 + ``letter`` output is byte-identical to the pre-merge
    prompts for inputs without untrusted markers; ``rationale`` asks for a short explanation ending with a line
    ``Final Answer: <letter>``.
    """
    return "".join(build_mcq_prompt_parts(question, options, passages, template=template, style=style))


# ------------------------------------------------------------------------------------------------ budgeting
def _truncate_to_budget(passage: str, count_tokens: Callable[[str], int], budget: int) -> str:
    """Longest word-boundary prefix of ``passage`` with ``count_tokens(prefix) <= budget`` ("" if none)."""
    ends = [m.end() for m in _WORD_RE.finditer(passage)]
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


def _truncate_keep_end(text: str, count_tokens: Callable[[str], int], budget: int) -> str:
    """Longest word-boundary suffix of ``text`` with ``count_tokens(suffix) <= budget`` ("" if none)."""
    starts = [m.start() for m in _WORD_RE.finditer(text)]
    n = len(starts)
    lo, hi, best = 1, n, 0  # best = number of trailing words kept
    while lo <= hi:
        mid = (lo + hi) // 2
        if count_tokens(text[starts[n - mid] :]) <= budget:
            best, lo = mid, mid + 1
        else:
            hi = mid - 1
    while best > 0 and count_tokens(text[starts[n - best] :]) > budget:
        best -= 1
    return text[starts[n - best] :] if best else ""


def truncate_to_tokens(
    text: str,
    count_tokens: Callable[[str], int],
    max_tokens: int,
    keep: Literal["start", "end"] = "start",
) -> tuple[str, bool]:
    """Truncate ``text`` on word boundaries so that ``count_tokens(result) <= max_tokens``.

    ``keep="start"`` drops trailing words, ``keep="end"`` drops leading words (used for over-long free-form
    queries, whose question is usually at the end). Returns ``(text, truncated)``; the text is returned unchanged
    with ``False`` when it already fits.
    """
    if keep not in ("start", "end"):
        raise ValueError(f"keep must be 'start' or 'end', got {keep!r}.")
    text = str(text)
    if count_tokens(text) <= max_tokens:
        return text, False
    stripped = text.strip()
    if keep == "start":
        return _truncate_to_budget(stripped, count_tokens, max_tokens), True
    return _truncate_keep_end(stripped, count_tokens, max_tokens), True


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


# ------------------------------------------------------------------------------------------------ citations
_CITATION_RE = re.compile(r"\[\s*(?:document\s+)?(\d+(?:\s*,\s*\d+)*)\s*\]", re.IGNORECASE)


def parse_citations(text: str, num_passages: int) -> list[int]:
    """Indices cited by ``[n]``, ``[n, m]`` or ``[Document n]`` markers (case-insensitive) in ``text``.

    Returns unique indices in ``1..num_passages`` in order of first appearance; invalid indices (``0``, beyond the
    number of passages) are ignored. The text itself is never modified (context/04 section 7).
    """
    cited: list[int] = []
    for m in _CITATION_RE.finditer(text or ""):
        for raw in m.group(1).split(","):
            idx = int(raw)
            if 1 <= idx <= num_passages and idx not in cited:
                cited.append(idx)
    return cited
