"""Phi-2 generation through llama-cpp-python, plus robust answer parsing (context/02 section 6, context/04 §5-6).

``llama_cpp`` is imported lazily inside :class:`LlamaCppGenerator` (rule B1), so importing this module never needs
the optional ``llm`` extra. Parsing helpers are pure functions.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping, Sequence
from typing import Any, Protocol, runtime_checkable

from harness_lm.config import GenerationSettings, Paths

logger = logging.getLogger(__name__)

LLAMA_CPP_INSTALL_HINT = (
    'pip install "llama-cpp-python>=0.3" --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu'
)
_ALL_LETTERS = "ABCDE"


class GeneratorUnavailableError(RuntimeError):
    """Raised when no text generator can be used (llama_cpp missing, model failed to load, none configured)."""


@runtime_checkable
class Generator(Protocol):
    """Anything that can count prompt tokens with its own tokenizer and complete a prompt."""

    n_ctx: int

    def count_tokens(self, text: str) -> int: ...

    def generate(self, prompt: str, *, max_tokens: int, temperature: float, stop: Sequence[str]) -> str: ...


class LlamaCppGenerator:
    """Phi-2 (GGUF) via llama-cpp-python. Implements :class:`Generator`.

    Sampling parameters (``temperature``) are per-call arguments of :meth:`generate`; the ``Llama`` constructor only
    receives model/runtime settings (``n_ctx``, ``n_threads``, ``n_gpu_layers``, ``seed``).
    """

    def __init__(self, settings: GenerationSettings | None = None, paths: Paths | None = None) -> None:
        """Load the GGUF model.

        Raises:
            FileNotFoundError: the GGUF file does not exist (message names ``python scripts/download_model.py``).
            GeneratorUnavailableError: ``llama_cpp`` is not importable, or llama.cpp failed to load the model.
        """
        self.settings = settings or GenerationSettings()
        self.model_path = self.settings.resolved_model_path(paths)
        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"Phi-2 GGUF model not found at {self.model_path}. "
                "Download it first by running: python scripts/download_model.py"
            )
        try:
            import llama_cpp
        except ImportError as exc:
            raise GeneratorUnavailableError(
                f"llama-cpp-python is not installed, so generation is unavailable. Install it with: "
                f"{LLAMA_CPP_INSTALL_HINT}"
            ) from exc
        except (OSError, RuntimeError) as exc:  # wheel installed but its native library cannot be loaded
            raise GeneratorUnavailableError(
                f"llama-cpp-python is installed but its native library failed to load ({exc}). Reinstall it with: "
                f"{LLAMA_CPP_INSTALL_HINT}"
            ) from exc

        self.n_ctx: int = int(self.settings.n_ctx)
        try:
            self._llm = llama_cpp.Llama(
                model_path=str(self.model_path),
                n_ctx=self.n_ctx,
                n_threads=int(self.settings.n_threads),
                n_gpu_layers=int(self.settings.n_gpu_layers),
                seed=int(self.settings.seed),
                verbose=False,
            )
        except (ValueError, RuntimeError, OSError) as exc:
            raise GeneratorUnavailableError(f"llama.cpp failed to load {self.model_path}: {exc}") from exc
        logger.info(
            "Loaded %s (n_ctx=%d, n_threads=%d, n_gpu_layers=%d, seed=%d).",
            self.model_path.name,
            self.n_ctx,
            self.settings.n_threads,
            self.settings.n_gpu_layers,
            self.settings.seed,
        )

    def count_tokens(self, text: str) -> int:
        """Number of model tokens in ``text`` (Phi-2 tokenizer, no BOS)."""
        if not text:
            return 0
        return len(self._llm.tokenize(text.encode("utf-8"), add_bos=False))

    def generate(self, prompt: str, *, max_tokens: int, temperature: float, stop: Sequence[str]) -> str:
        """Complete ``prompt`` and return the raw generated text (not stripped).

        ``temperature=0.0`` is greedy decoding in llama-cpp-python 0.3.x. Raises ``ValueError`` with a clear message
        when ``prompt`` tokens + ``max_tokens`` exceed ``n_ctx`` (prompts must be budgeted by the caller).
        """
        if max_tokens < 1:
            raise ValueError("max_tokens must be >= 1.")
        if temperature < 0:
            raise ValueError("temperature must be >= 0.")
        prompt_tokens = self.count_tokens(prompt)
        if prompt_tokens + max_tokens > self.n_ctx:
            raise ValueError(
                f"Prompt of {prompt_tokens} tokens plus max_tokens={max_tokens} exceeds the context window "
                f"(n_ctx={self.n_ctx}); fit the passages with prompts.fit_passages_to_budget first."
            )
        # llama-cpp-python reuses the KV cache of the previous prompt's common prefix, which makes greedy output
        # depend on call order. Resetting first keeps every completion independent and deterministic (rule D6).
        reset = getattr(self._llm, "reset", None)
        if callable(reset):
            reset()
        try:
            output: Any = self._llm.create_completion(
                prompt=prompt,
                max_tokens=int(max_tokens),
                temperature=float(temperature),
                stop=list(stop),
                echo=False,
            )
        except ValueError as exc:
            if "context window" in str(exc):
                raise ValueError(
                    f"Prompt does not fit the context window (n_ctx={self.n_ctx}): {exc}. "
                    "Reduce top_k or the passage length."
                ) from exc
            raise
        return str(output["choices"][0]["text"])


# ------------------------------------------------------------------------------------------------ parsing
def _options_pairs(options: Sequence[tuple[str, str]] | Sequence[Mapping[str, str]] | None) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    for opt in options or ():
        if isinstance(opt, Mapping):
            key, value = opt["key"], opt["value"]
        else:
            key, value = opt[0], opt[1]
        pairs.append((str(key).strip().upper(), str(value).strip()))
    return pairs


def parse_option_letter(
    text: str,
    options: Sequence[tuple[str, str]] | Sequence[Mapping[str, str]] | None = None,
    letters: str = "ABCDE",
) -> str | None:
    """Extract the chosen option letter from raw model output (context/04 section 5); ``None`` if nothing fires.

    Rules, first match wins:

    1. Leading letter: ``^\\s*[\\(\\[]?([A-E])[\\)\\].:]`` or the whole stripped text is a single letter. Capital
       letters only: ``"A 45-year-old ..."`` is an article, and a lowercase ``"d)"`` is not treated as a letter.
    2. Explicit cue: ``(answer|option|choice)\\s*(is|:|=)?\\s*[\\(\\[]?([A-E])\\b``. The cue words are
       case-insensitive, the letter must be a capital (so ``"the answer is a beta blocker"`` does not yield ``A``).
       The first cue whose letter is allowed wins.
    3. Option text: whole-word, case-insensitive match of option values; the earliest match wins; two options
       starting at the same earliest position give ``None``.

    Letters not in ``letters`` (and options whose key is not in ``letters``) are ignored.
    """
    if not text or not text.strip():
        return None
    allowed = "".join(ch for ch in dict.fromkeys(letters.upper()) if ch in _ALL_LETTERS)
    if not allowed:
        return None
    cls = f"[{allowed}]"

    # rule 1: leading letter
    stripped = text.strip()
    if len(stripped) == 1 and stripped in allowed:
        return stripped
    m = re.match(rf"^\s*[\(\[]?({cls})[\)\].:]", text)
    if m:
        return m.group(1)

    # rule 2: explicit cue
    m = re.search(rf"\b(?i:answer|option|choice)\s*(?:(?i:is)|:|=)?\s*[\(\[]?({cls})\b", text)
    if m:
        return m.group(1)

    # rule 3: option text
    earliest: dict[int, list[str]] = {}
    for key, value in _options_pairs(options):
        if key not in allowed or not value:
            continue
        hit = re.search(rf"(?<!\w){re.escape(value)}(?!\w)", text, flags=re.IGNORECASE)
        if hit:
            earliest.setdefault(hit.start(), []).append(key)
    if not earliest:
        return None
    keys = earliest[min(earliest)]
    return keys[0] if len(set(keys)) == 1 else None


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
