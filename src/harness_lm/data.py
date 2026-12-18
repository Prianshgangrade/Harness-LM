"""MedQA data handling, corpora and the leakage guard (pure, stdlib only).

Everything that touches dataset rows lives here: JSONL IO with schema validation, the `MedQAExample` record,
loading of the official splits, question keys, the train-only hash split used for retriever selection, the
leakage guard (`assert_disjoint`), the answer-bearing case-memory passage format, retriever training
examples, parsing of user-supplied corpora and the near-duplicate guard (rules Q and P of context/04 section
2.3: `NearDupIndex` and its filters). See context/02 section 4 (+ Appendix A.2) and context/03 sections 1-2.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import random
import re
import tempfile
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, TypeAlias

from harness_lm.config import (
    NEAR_DUP_MIN_SHARED_OPTIONS,
    NEAR_DUP_NGRAM,
    NEAR_DUP_STEM_JACCARD,
    NEAR_DUP_THRESHOLD,
    SHORT_STEM_WORDS,
    SPLITS,
    Paths,
)

logger = logging.getLogger(__name__)

OPTION_LETTERS = "ABCDE"
MEDQA_REQUIRED_KEYS = ("question", "answer", "answer_idx", "options")
DOWNLOAD_COMMAND = "python scripts/download_medqa.py"


class DataError(ValueError):
    """A bad data file or row; the message names the path and the 1-based line when known."""


class LeakageError(RuntimeError):
    """A knowledge/training corpus shares questions with the evaluation set."""


def _normalise(text: str) -> str:
    """Casefold and collapse all whitespace runs to single spaces."""
    return " ".join(str(text).casefold().split())


def question_key(text: str) -> str:
    """Stable 16-hex-char key of a question: sha1 of the casefolded, whitespace-collapsed text."""
    return hashlib.sha1(_normalise(text).encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class MedQAExample:
    """One validated MedQA multiple-choice question."""

    question: str
    answer: str
    answer_idx: str
    options: tuple[tuple[str, str], ...]
    meta_info: str = ""

    def options_dicts(self) -> list[dict[str, str]]:
        """Options in the raw-file shape: `[{"key": "A", "value": "..."}, ...]`."""
        return [{"key": k, "value": v} for k, v in self.options]

    @property
    def key(self) -> str:
        """`question_key(self.question)`."""
        return question_key(self.question)


DEMO_DOCUMENTS: tuple[str, ...] = (
    "Vector search and dense retrieval use neural representations to locate relevant materials.",
    "Contrastive learning matches positive examples together while pushing negative examples away.",
    "ONNX models are optimized for edge devices and mobile phones, maximizing inference speed.",
    "Dynamic quantization converts weights to INT8 to save model size and memory usage.",
    "MS MARCO is a passage retrieval dataset based on real queries from Microsoft Bing search.",
    "Cooking recipes usually involve fresh ingredients, cooking times, and step-by-step instructions.",
    "Organic farming avoids synthetic fertilizers and pesticides to grow crops naturally.",
    "Artificial intelligence is transforming industries through automated reasoning and deep neural nets.",
)


# ------------------------------------------------------------------------------------------------ JSONL IO
def _iter_jsonl(path: str | os.PathLike[str], required_keys: Iterable[str] = ()) -> Iterator[tuple[int, dict]]:
    """Yield `(1-based line number, row)` for every non-blank line, validating JSON objects and keys."""
    path = Path(path)
    required = tuple(required_keys)
    with path.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise DataError(f"{path}:{lineno}: invalid JSON ({exc.msg})") from exc
            if not isinstance(row, dict):
                raise DataError(f"{path}:{lineno}: expected a JSON object, got {type(row).__name__}")
            missing = [k for k in required if k not in row]
            if missing:
                raise DataError(f"{path}:{lineno}: missing required key(s) {missing}")
            yield lineno, row


def read_jsonl(path: str | os.PathLike[str], required_keys: Iterable[str] = ()) -> list[dict]:
    """Read a JSONL file (blank lines ignored). Raises `DataError` naming `path:line` on bad JSON/missing keys."""
    return [row for _, row in _iter_jsonl(path, required_keys)]


def write_jsonl(path: str | os.PathLike[str], rows: Iterable[Mapping]) -> int:
    """Atomically write rows as UTF-8 JSONL (`\\n` line endings); returns the number of rows written.

    The data goes to a temporary file in the target folder that replaces `path` only after every row was
    serialised, so a failure (bad row, full disk, interrupted iterator) never leaves a partial file and never
    clobbers an existing one.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    count = 0
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            for row in rows:
                fh.write(json.dumps(dict(row), ensure_ascii=False) + "\n")
                count += 1
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp_name)
        raise
    logger.debug("Wrote %d rows to %s", count, path)
    return count


# ------------------------------------------------------------------------------------------------ MedQA rows
def _options_pairs(options: object, fail) -> list[tuple[str, str]]:
    if isinstance(options, Mapping):
        items = list(options.items())
    elif isinstance(options, (list, tuple)):
        items = []
        for opt in options:
            if not isinstance(opt, Mapping) or "key" not in opt or "value" not in opt:
                fail(f"option {opt!r} is not a {{'key', 'value'}} object")
            items.append((opt["key"], opt["value"]))
    else:
        fail(f"options must be a list of {{'key', 'value'}} objects, got {type(options).__name__}")
    pairs: list[tuple[str, str]] = []
    for k, v in items:
        if not isinstance(k, str) or k.strip() not in OPTION_LETTERS or len(k.strip()) != 1:
            fail(f"option key {k!r} is not one of {list(OPTION_LETTERS)}")
        if not isinstance(v, str) or not v.strip():
            fail(f"option {k!r} has an empty or non-string value")
        pairs.append((k.strip(), v.strip()))
    return pairs


def parse_medqa_row(row: Mapping, where: str = "") -> MedQAExample:
    """Validate one raw MedQA row (context/03 section 1) and return a `MedQAExample`.

    Checks: non-empty question/answer, unique option keys A-E, `answer_idx` is an option key and that option's
    value equals `answer` (after strip). Violations raise `DataError("<where>: <problem>")`.
    """
    prefix = f"{where}: " if where else ""

    def fail(problem: str):
        raise DataError(prefix + problem)

    if not isinstance(row, Mapping):
        fail(f"expected an object, got {type(row).__name__}")
    for k in MEDQA_REQUIRED_KEYS:
        if k not in row:
            fail(f"missing required key {k!r}")
    question, answer, answer_idx = row["question"], row["answer"], row["answer_idx"]
    if not isinstance(question, str) or not question.strip():
        fail("empty question")
    if not isinstance(answer, str) or not answer.strip():
        fail("empty answer")
    pairs = _options_pairs(row["options"], fail)
    if not pairs:
        fail("no options")
    keys = [k for k, _ in pairs]
    if len(set(keys)) != len(keys):
        fail(f"duplicate option keys {keys}")
    answer_idx = answer_idx.strip() if isinstance(answer_idx, str) else answer_idx
    option_map = dict(pairs)
    if answer_idx not in option_map:
        fail(f"answer_idx {answer_idx!r} is not one of the option keys {keys}")
    if option_map[answer_idx] != answer.strip():
        fail(f"answer {answer.strip()!r} does not match option {answer_idx} {option_map[answer_idx]!r}")
    meta = row.get("meta_info", "")
    return MedQAExample(
        question=question.strip(),
        answer=answer.strip(),
        answer_idx=answer_idx,
        options=tuple(sorted(pairs)),
        meta_info="" if meta is None else str(meta),
    )


def load_medqa_split(split: str, paths: Paths | None = None, limit: int | None = None) -> list[MedQAExample]:
    """Load and validate `data/medqa_raw/{split}.jsonl` (first `limit` rows if given).

    Raises `FileNotFoundError` naming the download command when the file does not exist and `DataError`
    naming `path:line` for any invalid row.
    """
    if split not in SPLITS:
        raise ValueError(f"Unknown MedQA split {split!r}; expected one of {SPLITS}.")
    if limit is not None and limit < 0:
        raise ValueError("limit must be >= 0 or None.")
    path = (paths or Paths()).medqa_split(split)  # type: ignore[arg-type]
    if not path.is_file():
        raise FileNotFoundError(
            f"MedQA split {split!r} not found at {path}. Download it with `{DOWNLOAD_COMMAND}` "
            f"(only val.jsonl is committed)."
        )
    examples: list[MedQAExample] = []
    for lineno, row in _iter_jsonl(path, MEDQA_REQUIRED_KEYS):
        if limit is not None and len(examples) >= limit:
            break
        examples.append(parse_medqa_row(row, where=f"{path}:{lineno}"))
    return examples


# ------------------------------------------------------------------------------------------------ leakage guard
def assert_disjoint(
    corpus: Iterable[MedQAExample],
    evaluation: Iterable[MedQAExample],
    corpus_name: str = "corpus",
    eval_name: str = "eval",
) -> None:
    """Raise `LeakageError` (with the overlap count) if any evaluation question also appears in the corpus."""
    corpus_keys = {ex.key for ex in corpus}
    eval_keys = {ex.key for ex in evaluation}
    overlap = len(corpus_keys & eval_keys)
    if overlap:
        raise LeakageError(
            f"Leakage: {overlap} of {len(eval_keys)} {eval_name} question(s) also appear in {corpus_name} "
            f"({len(corpus_keys)} questions). Evaluation refused."
        )


def case_memory_passage(ex: MedQAExample) -> str:
    """The ONLY answer-bearing passage format (a solved case in the RAG knowledge corpus)."""
    return f"Clinical case: {ex.question}\nCorrect answer: {ex.answer}"


def build_case_memory(examples: Sequence[MedQAExample]) -> list[str]:
    """Case-memory passages for `examples`, one per distinct question (first occurrence kept, order preserved)."""
    seen: set[str] = set()
    passages: list[str] = []
    for ex in examples:
        if ex.key in seen:
            continue
        seen.add(ex.key)
        passages.append(case_memory_passage(ex))
    return passages


def hash_split(
    examples: Sequence[MedQAExample], holdout_fraction: float, salt: str = "harness-lm"
) -> tuple[list[MedQAExample], list[MedQAExample]]:
    """Deterministically split examples into `(kept, holdout)` by a salted hash of their question key.

    The assignment depends only on the question (never on order or RNG state), so duplicates of a question
    always land on the same side and re-running gives identical splits.
    """
    if not 0.0 <= holdout_fraction <= 1.0:
        raise ValueError(f"holdout_fraction must be in [0, 1], got {holdout_fraction}.")
    kept: list[MedQAExample] = []
    holdout: list[MedQAExample] = []
    for ex in examples:
        digest = hashlib.sha256(f"{salt}:{ex.key}".encode()).hexdigest()
        bucket = int(digest[:16], 16) / float(1 << 64)
        (holdout if bucket < holdout_fraction else kept).append(ex)
    return kept, holdout


def make_retriever_examples(examples: Sequence[MedQAExample], num_negatives: int = 3, seed: int = 42) -> list[dict]:
    """Question -> answer training records `{"query", "positive", "negatives", "qkey"}`.

    `negatives` are up to `num_negatives` distinct other options of the same question whose normalised text
    differs from the positive (so a duplicate of the gold answer is never a negative), sampled with an RNG
    seeded by `(seed, question key)` - independent of example order.
    """
    if num_negatives < 0:
        raise ValueError("num_negatives must be >= 0.")
    records: list[dict] = []
    for ex in examples:
        positive_norm = _normalise(ex.answer)
        seen: set[str] = {positive_norm}
        candidates: list[str] = []
        for k, value in ex.options:
            norm = _normalise(value)
            if k == ex.answer_idx or norm in seen:
                continue
            seen.add(norm)
            candidates.append(value)
        rng = random.Random(f"{seed}:{ex.key}")
        negatives = rng.sample(candidates, min(num_negatives, len(candidates)))
        records.append({"query": ex.question, "positive": ex.answer, "negatives": negatives, "qkey": ex.key})
    return records


# ------------------------------------------------------------------------------------------------ custom corpus
def parse_custom_corpus(text: str, max_docs: int = 500, max_chars: int = 2000) -> tuple[list[str], list[str]]:
    """Parse user-pasted text into passages: one per non-empty line, stripped, truncated, deduped, capped.

    Returns `(docs, warnings)`. Empty input yields `([], [warning])` - it never falls back to demo documents.
    """
    if max_docs < 1 or max_chars < 1:
        raise ValueError("max_docs and max_chars must be >= 1.")
    warnings: list[str] = []
    docs: list[str] = []
    seen: set[str] = set()
    truncated = duplicates = dropped = 0
    for line in (text or "").splitlines():
        doc = line.strip()
        if not doc:
            continue
        if len(doc) > max_chars:
            doc = doc[:max_chars].rstrip()
            truncated += 1
        if doc in seen:
            duplicates += 1
            continue
        if len(docs) >= max_docs:
            dropped += 1
            continue
        seen.add(doc)
        docs.append(doc)
    if truncated:
        warnings.append(f"{truncated} passage(s) longer than {max_chars} characters were truncated.")
    if duplicates:
        warnings.append(f"{duplicates} duplicate passage(s) were removed.")
    if dropped:
        warnings.append(f"Only the first {max_docs} passages are used; {dropped} more were ignored.")
    if not docs:
        warnings.append("No passages found: paste at least one non-empty line of text.")
    return docs, warnings


# ------------------------------------------------------------------------------------------------ near-duplicates
# Rules Q (question vs question) and P (eval question vs passage text), context/04 section 2.3. Candidate eval
# items are found through inverted indexes (8-gram, option text, short-stem bigram/word, question key); every
# candidate is then decided by exact set arithmetic, so results never depend on iteration order.

_NON_ALNUM = re.compile(r"[\W_]+")

NearDupRule = Literal["q1", "q2", "q3", "p1", "p2"]
EvalItem: TypeAlias = MedQAExample | str  # str = a question without options (e.g. PubMedQA)


def normalize_for_overlap(text: str) -> list[str]:
    """Words for overlap tests: casefold, every run of non-alphanumeric characters (incl. `_`) -> one space, split."""
    return _NON_ALNUM.sub(" ", str(text).casefold()).split()


def word_shingles(words: Sequence[str], n: int = NEAR_DUP_NGRAM) -> frozenset[str]:
    """Contiguous `n`-word shingles joined by a space; `frozenset()` when there are fewer than `n` words."""
    if n < 1:
        raise ValueError("n must be >= 1.")
    words = list(words)
    if len(words) < n:
        return frozenset()
    return frozenset(" ".join(words[i : i + n]) for i in range(len(words) - n + 1))


def contains_phrase(needle: Sequence[str], haystack: Sequence[str]) -> bool:
    """True iff the non-empty word sequence `needle` occurs contiguously in `haystack`."""
    needle, haystack = list(needle), list(haystack)
    m = len(needle)
    if m == 0 or m > len(haystack):
        return False
    first = needle[0]
    return any(haystack[i] == first and haystack[i : i + m] == needle for i in range(len(haystack) - m + 1))


def _option_texts(options: object) -> list[str]:
    if options is None:
        return []
    if isinstance(options, str):
        return [options]
    if isinstance(options, Mapping):
        if "value" in options and "key" in options:  # a single {"key", "value"} option
            return [str(options["value"])]
        return [str(v) for v in options.values()]  # {"A": "...", ...}
    texts: list[str] = []
    for opt in options:  # type: ignore[union-attr]
        if isinstance(opt, str):
            texts.append(opt)
        elif isinstance(opt, Mapping):
            texts.append(str(opt.get("value", "")))
        elif isinstance(opt, (tuple, list)) and len(opt) == 2:
            texts.append(str(opt[1]))
        else:
            raise TypeError(f"Unsupported option {opt!r}; expected (key, value), a {{'key','value'}} dict or str.")
    return texts


def option_set(options: object) -> frozenset[str]:
    """Normalised option texts (`" ".join(normalize_for_overlap(text))`), empty ones dropped.

    Accepts `MedQAExample.options` pairs, `{"key", "value"}` dicts (or a `{"A": text}` mapping) and plain strings.
    """
    normalised = (" ".join(normalize_for_overlap(t)) for t in _option_texts(options))
    return frozenset(t for t in normalised if t)


@dataclass(frozen=True)
class NearDupHit:
    """One near-duplicate match: item `index` (-1 for a single query) matches eval item `eval_index` by `rule`."""

    index: int
    eval_index: int
    rule: NearDupRule
    score: float

    def as_dict(self) -> dict:
        return {"index": self.index, "eval_index": self.eval_index, "rule": self.rule, "score": self.score}


@dataclass(frozen=True)
class _EvalEntry:
    key: str
    words: tuple[str, ...]
    word_set: frozenset[str]
    shingles: frozenset[str]
    options: frozenset[str]
    option_words: tuple[tuple[str, ...], ...]

    @property
    def is_long(self) -> bool:
        return len(self.words) >= SHORT_STEM_WORDS

    @property
    def is_short(self) -> bool:
        return 1 <= len(self.words) < SHORT_STEM_WORDS


def _eval_parts(item: EvalItem) -> tuple[str, object]:
    if isinstance(item, MedQAExample):
        return item.question, item.options
    if isinstance(item, str):
        return item, ()
    raise TypeError(f"Eval items must be MedQAExample or str, got {type(item).__name__}.")


class NearDupIndex:
    """Inverted indexes over evaluation questions answering rule Q (`question_hit`) and rule P (`passage_hit`).

    A hit always reports the lowest matching eval index; for that eval item the first matching clause in the
    order q1, q2, q3 (resp. p1, p2) is the reported rule. Score = 8-gram containment for q2/p1, else 1.0.
    """

    def __init__(self, eval_items: Sequence[EvalItem]) -> None:
        self._entries: list[_EvalEntry] = []
        self._by_key: dict[str, list[int]] = {}
        self._by_shingle: dict[str, list[int]] = {}
        self._by_option: dict[str, list[int]] = {}
        self._short_by_bigram: dict[tuple[str, str], list[int]] = {}
        self._short_by_word: dict[str, list[int]] = {}  # one-word short stems
        for i, item in enumerate(eval_items):
            question, options = _eval_parts(item)
            words = tuple(normalize_for_overlap(question))
            opts = option_set(options)
            entry = _EvalEntry(
                key=question_key(question),
                words=words,
                word_set=frozenset(words),
                shingles=word_shingles(words) if len(words) >= SHORT_STEM_WORDS else frozenset(),
                options=opts,
                option_words=tuple(tuple(o.split()) for o in sorted(opts)),
            )
            self._entries.append(entry)
            self._by_key.setdefault(entry.key, []).append(i)
            for sh in entry.shingles:
                self._by_shingle.setdefault(sh, []).append(i)
            for opt in opts:
                self._by_option.setdefault(opt, []).append(i)
            if entry.is_short:
                if len(words) == 1:
                    self._short_by_word.setdefault(words[0], []).append(i)
                else:
                    self._short_by_bigram.setdefault((words[0], words[1]), []).append(i)

    def __len__(self) -> int:
        return len(self._entries)

    # -------------------------------------------------------------------- shared clause helpers
    def _containments(self, shingles: Iterable[str]) -> dict[int, float]:
        """Eval id -> containment(e, c) >= threshold, for long eval stems sharing 8-grams with `c`."""
        counts: Counter[int] = Counter()
        for sh in shingles:
            ids = self._by_shingle.get(sh)
            if ids:
                counts.update(ids)
        out: dict[int, float] = {}
        for i, n in counts.items():
            score = n / len(self._entries[i].shingles)
            if score >= NEAR_DUP_THRESHOLD:
                out[i] = score
        return out

    def _short_phrase_matches(self, words: Sequence[str]) -> set[int]:
        """Short eval stems whose words occur contiguously in `words`."""
        found: set[int] = set()
        for w in set(words):
            found.update(self._short_by_word.get(w, ()))
        for j in range(len(words) - 1):
            ids = self._short_by_bigram.get((words[j], words[j + 1]))
            if not ids:
                continue
            for i in ids:
                stem = self._entries[i].words
                if tuple(words[j : j + len(stem)]) == stem:
                    found.add(i)
        return found

    # -------------------------------------------------------------------- rule Q
    def question_hit(self, question: str, options: object = ()) -> NearDupHit | None:
        """Rule Q for one source question (stem + options when known); `index` is -1."""
        words = normalize_for_overlap(question)
        matches: dict[int, tuple[NearDupRule, float]] = {}

        def add(i: int, rule: NearDupRule, score: float) -> None:
            if i not in matches:  # clauses are evaluated in q1, q2, q3 order
                matches[i] = (rule, score)

        for i in self._by_key.get(question_key(question), ()):
            add(i, "q1", 1.0)
        if len(words) >= NEAR_DUP_NGRAM:
            for i, score in self._containments(word_shingles(words)).items():
                add(i, "q2", score)
        opts = option_set(options)
        if len(opts) >= NEAR_DUP_MIN_SHARED_OPTIONS:
            shared: Counter[int] = Counter()
            for opt in opts:
                shared.update(self._by_option.get(opt, ()))
            word_set = frozenset(words)
            for i, n in shared.items():
                if n < NEAR_DUP_MIN_SHARED_OPTIONS or i in matches:
                    continue
                entry = self._entries[i]
                union = entry.word_set | word_set
                jaccard = len(entry.word_set & word_set) / len(union) if union else 0.0
                if jaccard >= NEAR_DUP_STEM_JACCARD or contains_phrase(entry.words, words):
                    add(i, "q3", 1.0)
        if not matches:
            return None
        best = min(matches)
        rule, score = matches[best]
        return NearDupHit(index=-1, eval_index=best, rule=rule, score=score)

    def question_hits(self, items: Sequence[EvalItem]) -> list[NearDupHit]:
        """Rule Q for every item (`MedQAExample` with options, or a bare question string), ordered by index."""
        hits: list[NearDupHit] = []
        for idx, item in enumerate(items):
            question, options = _eval_parts(item)
            hit = self.question_hit(question, options)
            if hit is not None:
                hits.append(NearDupHit(index=idx, eval_index=hit.eval_index, rule=hit.rule, score=hit.score))
        return hits

    # -------------------------------------------------------------------- rule P
    def passage_hit(self, text: str) -> NearDupHit | None:
        """Rule P for one passage text (no options on the passage side); `index` is -1."""
        words = normalize_for_overlap(text)
        matches: dict[int, tuple[NearDupRule, float]] = {}
        if len(words) >= NEAR_DUP_NGRAM:
            for i, score in self._containments(word_shingles(words)).items():
                matches[i] = ("p1", score)
        for i in self._short_phrase_matches(words):
            if i in matches:
                continue
            option_words = self._entries[i].option_words
            present = sum(1 for ow in option_words if contains_phrase(ow, words))
            if not option_words or present >= NEAR_DUP_MIN_SHARED_OPTIONS:
                matches[i] = ("p2", 1.0)
        if not matches:
            return None
        best = min(matches)
        rule, score = matches[best]
        return NearDupHit(index=-1, eval_index=best, rule=rule, score=score)

    def passage_hits(self, texts: Sequence[str]) -> list[NearDupHit]:
        """Rule P for every text, ordered by index."""
        hits: list[NearDupHit] = []
        for idx, text in enumerate(texts):
            hit = self.passage_hit(text)
            if hit is not None:
                hits.append(NearDupHit(index=idx, eval_index=hit.eval_index, rule=hit.rule, score=hit.score))
        return hits


def filter_near_duplicates(texts: Sequence[str], eval_items: Sequence[EvalItem]) -> tuple[list[str], list[dict]]:
    """Rule P: `(kept texts in order, removed [{"index", "eval_index", "rule", "score"}])`."""
    texts = list(texts)
    hits = NearDupIndex(eval_items).passage_hits(texts)
    removed = {h.index for h in hits}
    return [t for i, t in enumerate(texts) if i not in removed], [h.as_dict() for h in hits]


def filter_question_near_duplicates(
    examples: Sequence[MedQAExample], eval_items: Sequence[EvalItem]
) -> tuple[list[MedQAExample], list[dict]]:
    """Rule Q: `(kept examples in order, removed rows)`; same removed-row shape as `filter_near_duplicates`."""
    examples = list(examples)
    hits = NearDupIndex(eval_items).question_hits(examples)
    removed = {h.index for h in hits}
    return [ex for i, ex in enumerate(examples) if i not in removed], [h.as_dict() for h in hits]


def assert_no_near_duplicates(
    texts: Sequence[str], eval_items: Sequence[EvalItem], *, name: str = "corpus", eval_name: str = "eval"
) -> None:
    """Rule P: raise `LeakageError` with the hit count and the first 3 hits if any text is a near-duplicate."""
    texts = list(texts)
    hits = NearDupIndex(eval_items).passage_hits(texts)
    if hits:
        first = "; ".join(
            f"{name}[{h.index}] ~ {eval_name}[{h.eval_index}] ({h.rule}, {h.score:.2f})" for h in hits[:3]
        )
        raise LeakageError(
            f"Near-duplicate leakage: {len(hits)} of {len(texts)} {name} text(s) match {eval_name} questions "
            f"(first: {first})."
        )


def eval_question_texts(examples: Iterable[MedQAExample]) -> list[str]:
    """Question stems of `examples` (options excluded)."""
    return [ex.question for ex in examples]
