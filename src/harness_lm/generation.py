"""The ``Generator`` protocol and robust answer parsing (context/02 section 12, context/04 sections 5-6).

Pure module (stdlib + ``harness_lm.errors``). The llama.cpp implementation lives in
:mod:`harness_lm.edge_llm_engine` (``EdgeLLMEngine`` and its Phi-2-default subclass ``LlamaCppGenerator``, design
D15). Both names are re-exported here LAZILY through a module-level ``__getattr__`` (PEP 562): importing
``harness_lm.generation`` never imports the engine (build order: generation before engine; no import cycle) and
never needs the optional ``llm`` extra.
"""

from __future__ import annotations

import importlib
import re
from collections.abc import Mapping, Sequence
from typing import Any, Literal, Protocol, runtime_checkable

from harness_lm.errors import GeneratorUnavailableError

# EdgeLLMEngine / LlamaCppGenerator are lazy (see __getattr__), so they are not listed for star-imports.
__all__ = [
    "Generator",
    "GeneratorUnavailableError",
    "parse_option_letter",
    "parse_yes_no_maybe",
]

# Names re-exported lazily from the engine package (resolved on first attribute access).
_LAZY_EXPORTS: dict[str, str] = {
    "EdgeLLMEngine": "harness_lm.edge_llm_engine",
    "LlamaCppGenerator": "harness_lm.edge_llm_engine",
}


def __getattr__(name: str) -> Any:
    """PEP 562 hook: resolve ``LlamaCppGenerator`` / ``EdgeLLMEngine`` from the engine package on first use."""
    module_name = _LAZY_EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(module_name), name)
    globals()[name] = value  # cache: later lookups skip this hook
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_LAZY_EXPORTS))


@runtime_checkable
class Generator(Protocol):
    """Anything that can count prompt tokens with its own tokenizer and complete a prompt.

    Optional attributes are read with ``getattr`` by callers: ``template`` (default ``"phi2"``), ``mcq_style``
    (``"letter"``), ``mcq_max_tokens`` (``GenerationSettings.mcq_max_tokens``), ``model_id`` (``"unknown"``) and
    ``stream(...)``.
    """

    n_ctx: int

    def count_tokens(self, text: str) -> int: ...

    def generate(self, prompt: str, *, max_tokens: int, temperature: float, stop: Sequence[str]) -> str: ...


# ------------------------------------------------------------------------------------------------ option letters
_ALL_LETTERS = "ABCDE"
_STYLES = ("letter", "rationale")

# Only the cue words are case-insensitive (inline (?i:...) groups); answer letters are always capitals.
_FINAL_CUE_RE = re.compile(r"(?i:final\s+answer)")
_FINAL_ANSWER_RE = re.compile(r"(?i:final\s+answer)(?i:\s*(?:is)?)\s*[:\-]?\s*\**\s*[\(\[]?([A-E])(?![A-Za-z])")
_LEADING_LETTER_RE = re.compile(r"^\s*[\(\[]?([A-E])(?:[\)\]:]|\.(?![A-Za-z]))")
_ANSWER_CUE_RE = re.compile(r"\b(?i:answer)(?i:\s+is|\s*[:=])\s*[\(\[]?([A-E])(?![A-Za-z])")


def _options_pairs(options: Sequence[tuple[str, str]] | Sequence[Mapping[str, str]] | None) -> list[tuple[str, str]]:
    """``(KEY, value)`` pairs from tuples or ``{"key", "value"}`` dicts."""
    pairs: list[tuple[str, str]] = []
    for opt in options or ():
        if isinstance(opt, Mapping):
            key, value = opt["key"], opt["value"]
        else:
            key, value = opt[0], opt[1]
        pairs.append((str(key).strip().upper(), str(value).strip()))
    return pairs


def _option_text_pattern(value: str) -> re.Pattern[str] | None:
    """Whole-word, case-insensitive pattern for an option value; internal whitespace matches any whitespace run."""
    words = value.split()
    if not words:
        return None
    body = r"\s+".join(re.escape(w) for w in words)
    return re.compile(rf"(?<!\w){body}(?!\w)", re.IGNORECASE)


def parse_option_letter(
    text: str,
    options: Sequence[tuple[str, str]] | Sequence[Mapping[str, str]] | None = None,
    letters: str = "ABCDE",
    style: Literal["letter", "rationale"] = "letter",
) -> str | None:
    """Extract the chosen option letter from raw model output (context/04 section 5); ``None`` = parse failure.

    A rule fires only when it yields a letter in ``letters``; otherwise the next rule is tried (except rule 0).

    0. Final-answer cue: if ``final answer`` (any case) occurs, its FIRST occurrence decides - the letter right
       after it when allowed, else ``None``; rules 1-3 are not tried. With ``style="rationale"`` only this rule
       applies.
    1. Leading letter (``"D. ..."``, ``"(B)"``, ``"C:"``) or the whole stripped text is one letter. An article
       (``"A 45-year-old"``) and ``"E.g."`` do not match.
    2. The LAST ``answer is X`` / ``answer: X`` / ``answer = X``. ``option X`` / ``choice X`` alone never fire.
    3. Option text: exactly one option value occurs (whole word, case-insensitive) -> its key; several -> ``None``.

    Answer letters are case-sensitive capitals; substring presence of the gold option text is never credited.
    """
    if style not in _STYLES:
        raise ValueError(f"Unknown MCQ style {style!r}; expected one of {_STYLES}.")
    if not text or not text.strip():
        return None
    allowed = "".join(ch for ch in dict.fromkeys(str(letters)) if ch in _ALL_LETTERS)
    if not allowed:
        return None

    # rule 0: the first final-answer cue commits (text after it is runaway continuation)
    cue = _FINAL_CUE_RE.search(text)
    if cue is not None:
        m = _FINAL_ANSWER_RE.match(text, cue.start())
        return m.group(1) if m is not None and m.group(1) in allowed else None
    if style == "rationale":
        return None

    # rule 1: leading letter
    stripped = text.strip()
    if len(stripped) == 1 and stripped in allowed:
        return stripped
    m = _LEADING_LETTER_RE.match(text)
    if m is not None and m.group(1) in allowed:
        return m.group(1)

    # rule 2: the last explicit answer cue
    last = None
    for last in _ANSWER_CUE_RE.finditer(text):  # noqa: B007 - only the last match is used
        pass
    if last is not None and last.group(1) in allowed:
        return last.group(1)

    # rule 3: exactly one option text is mentioned
    matched: set[str] = set()
    for key, value in _options_pairs(options):
        if key not in allowed:
            continue
        pattern = _option_text_pattern(value)
        if pattern is not None and pattern.search(text):
            matched.add(key)
    return matched.pop() if len(matched) == 1 else None


# ------------------------------------------------------------------------------------------------ yes/no/maybe
_YES_NO_MAYBE_RE = re.compile(
    r"""^[\W_]*                                   # leading quotes, asterisks, brackets, whitespace
        (?:(?:the\s+)?(?:final\s+)?(?:short\s+)?
           (?:answer|output|decision|response|label|conclusion|verdict)
           \s*(?:is\b|:|=|-)?[\W_]*)?              # optional leading label
        (yes|no|maybe)\b""",
    re.IGNORECASE | re.VERBOSE,
)


def parse_yes_no_maybe(text: str) -> str | None:
    """Return ``"yes"``, ``"no"`` or ``"maybe"`` when the output starts with one (after an optional label such as
    ``Answer:`` / ``The answer is``, punctuation and any casing); ``None`` for anything else."""
    if not text:
        return None
    m = _YES_NO_MAYBE_RE.match(text)
    return m.group(1).lower() if m else None
