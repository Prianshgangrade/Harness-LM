"""The corpus registry: the ONE place that turns a corpus key into indexable documents (context/02 section 14).

Registry keys (`config.CORPUS_KEYS`, context/03 section 3):

* `medqa-memory` (default everywhere): the case memory of the official MedQA **train** split. When
  the MedQA train split file is missing the registry falls back to `medqa-memory-demo` with a warning that names
  `python scripts/download_medqa.py` (`CorpusInfo.fallback=True`).
* `medqa-memory-demo`: the case memory of the first half of `hash_split(val, 0.5)` (evaluation questions are drawn
  only from the other half).
* `med-knowledge`: the knowledge-build corpus.jsonl rendered by `KnowledgePassage.passage()`.
* `demo`: the 8 `data.DEMO_DOCUMENTS` (explicit selection and unit tests only).

`load_corpus` accepts registry keys ONLY: a filesystem path (`notes.txt`, `../x.txt`, `C:/x.txt`) is refused before
anything is read (decision D29). Custom text enters through `load_custom_corpus(text)`, whose callers (the CLI's
`--corpus FILE.txt` and the app upload) read the file themselves; it is never reachable from the API.

A manifest entry `corpus:<key>` (or an entry for the corpus file's path) in the asset manifest must match the
file (size, then SHA-256); a mismatch raises `CorpusUnavailableError` with `details["code"] ==
"ASSET_CHECKSUM_MISMATCH"`. Corpus files without an entry are usable (context/04 section 8). The check is done here
with stdlib hashing because the asset manager lives in a higher layer (L2).
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from harness_lm import data
from harness_lm.config import (
    CORPUS_DEMO,
    CORPUS_KEYS,
    CORPUS_MED_KNOWLEDGE,
    CORPUS_MEDQA_MEMORY,
    CORPUS_MEDQA_MEMORY_DEMO,
    CUSTOM_CORPUS_KEY_RE,
    DEFAULT_CORPUS,
    Paths,
)
from harness_lm.errors import CorpusUnavailableError, ErrorCode
from harness_lm.knowledge import KnowledgePassage
from harness_lm.ui import corpus_cache_key

__all__ = [
    "CORPUS_LABELS",
    "CorpusInfo",
    "available_corpora",
    "corpus_label",
    "is_custom_key",
    "load_corpus",
    "load_custom_corpus",
]

logger = logging.getLogger(__name__)

CORPUS_LABELS: dict[str, str] = {
    CORPUS_MEDQA_MEMORY: "MedQA case memory (train split)",
    CORPUS_MEDQA_MEMORY_DEMO: "MedQA case memory demo (val half)",
    CORPUS_MED_KNOWLEDGE: "Medical knowledge (MedMCQA train explanations + PubMedQA contexts + reference cards)",
    CORPUS_DEMO: "Demo corpus (8 ML/edge sentences)",
}
_CUSTOM_KEY = re.compile(CUSTOM_CORPUS_KEY_RE)
_BUILD_KNOWLEDGE_COMMAND = "python scripts/build_medical_datasets.py"
_MMQ_PREFIX = "mmq-"


@dataclass(frozen=True)
class CorpusInfo:
    """A loaded corpus.

    `key` is the effective key (`medqa-memory-demo` after a fallback, `custom-<hash12>` for custom text);
    `requested` the key that was asked for. `examples` are the source MCQ examples (for the leakage guard) and
    `example_documents[d]` is the index into `examples` of document `d`'s source question (None: no source).
    """

    key: str
    requested: str
    label: str
    documents: tuple[str, ...]
    fallback: bool
    warning: str | None
    source_split: str | None  # "train" | "val-half" | None
    examples: tuple[data.MedQAExample, ...] = ()
    example_documents: tuple[int | None, ...] = ()


def is_custom_key(key: str) -> bool:
    """True for a `custom-<12 hex>` key (a registered custom corpus, never a registry key)."""
    return bool(_CUSTOM_KEY.fullmatch(str(key)))


def corpus_label(key: str) -> str:
    """Human-readable label of a registry key (`"Custom corpus"` for custom keys, else the key itself)."""
    if key in CORPUS_LABELS:
        return CORPUS_LABELS[key]
    if is_custom_key(key):
        return "Custom corpus"
    return str(key)


# ------------------------------------------------------------------------------------------------ manifest check
_HASH_CACHE: dict[tuple[str, int, int], str] = {}
_HASH_LOCK = threading.Lock()


def _sha256(path: Path) -> str:
    """Streaming SHA-256, cached per (resolved path, size, mtime_ns) for the process."""
    st = path.stat()
    cache_key = (str(path.resolve()), st.st_size, st.st_mtime_ns)
    with _HASH_LOCK:
        cached = _HASH_CACHE.get(cache_key)
    if cached is not None:
        return cached
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(4 << 20), b""):
            digest.update(chunk)
    value = digest.hexdigest()
    with _HASH_LOCK:
        _HASH_CACHE[cache_key] = value
    return value


def _check_manifest(key: str, path: Path, paths: Paths) -> None:
    """Refuse a corpus file whose manifest entry (`corpus:<key>` or its path) does not match it."""
    manifest_path = paths.manifest
    if not manifest_path.is_file():
        return
    rel = paths.relative(path)
    try:
        doc = json.loads(manifest_path.read_text(encoding="utf-8"))
        entries = [e for e in doc["entries"] if e.get("asset_id") == f"corpus:{key}" or e.get("path") == rel]
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise CorpusUnavailableError(
            f"Corpus {key!r} refused: the asset manifest {paths.relative(manifest_path)} is invalid ({exc}).",
            component="corpora",
            details={"corpus": key, "code": ErrorCode.MANIFEST_INVALID.value},
        ) from None
    for entry in entries:
        if entry.get("path") not in (None, rel):
            problem = f"manifest entry corpus:{key} names {entry.get('path')!r}, not {rel!r}"
        elif int(entry.get("size_bytes", -1)) != path.stat().st_size:
            problem = f"size {path.stat().st_size} != manifest size {entry.get('size_bytes')}"
        elif str(entry.get("sha256", "")).lower() != _sha256(path):
            problem = "SHA-256 differs from the manifest entry"
        else:
            continue
        raise CorpusUnavailableError(
            f"Corpus {key!r} refused: {rel} does not match {paths.relative(manifest_path)} ({problem}).",
            component="corpora",
            details={"corpus": key, "path": rel, "code": ErrorCode.ASSET_CHECKSUM_MISMATCH.value},
        )


# ------------------------------------------------------------------------------------------------ loaders
def _case_memory_info(
    key: str, requested: str, examples: Sequence[data.MedQAExample], source_split: str, warning: str | None
) -> CorpusInfo:
    """Case-memory documents (`data.build_case_memory`) with every source example mapped to its document."""
    documents = data.build_case_memory(examples)
    first_example: dict[str, int] = {}
    for i, ex in enumerate(examples):
        first_example.setdefault(ex.key, i)
    # build_case_memory keeps the first occurrence of each question, in order -> same order as first_example
    example_documents = tuple(first_example.values())
    if len(example_documents) != len(documents):  # pragma: no cover - guarded by build_case_memory's contract
        raise RuntimeError("case memory / example mapping mismatch")
    return CorpusInfo(
        key=key,
        requested=requested,
        label=corpus_label(key),
        documents=tuple(documents),
        fallback=key != requested,
        warning=warning,
        source_split=source_split,
        examples=tuple(examples),
        example_documents=example_documents,
    )


def _load_demo_memory(paths: Paths, requested: str, warning: str | None) -> CorpusInfo:
    val_path = paths.medqa_split("val")
    if not val_path.is_file():
        raise CorpusUnavailableError(
            f"Corpus {CORPUS_MEDQA_MEMORY_DEMO!r} unavailable: {paths.relative(val_path)} is missing "
            f"(it is committed; restore it with git or run `{data.DOWNLOAD_COMMAND}`).",
            component="corpora",
            details={"corpus": CORPUS_MEDQA_MEMORY_DEMO, "path": paths.relative(val_path)},
        )
    _check_manifest(CORPUS_MEDQA_MEMORY_DEMO, val_path, paths)
    half = data.hash_split(data.load_medqa_split("val", paths=paths), 0.5)[0]
    return _case_memory_info(CORPUS_MEDQA_MEMORY_DEMO, requested, half, "val-half", warning)


def _load_medqa_memory(paths: Paths) -> CorpusInfo:
    train_path = paths.medqa_split("train")
    if not train_path.is_file():
        warning = (
            f"MedQA train split not found ({paths.relative(train_path)}); using the MedQA val-half demo memory. "
            f"Run: {data.DOWNLOAD_COMMAND}"
        )
        logger.warning(warning)
        return _load_demo_memory(paths, CORPUS_MEDQA_MEMORY, warning)
    _check_manifest(CORPUS_MEDQA_MEMORY, train_path, paths)
    examples = data.load_medqa_split("train", paths=paths)
    return _case_memory_info(CORPUS_MEDQA_MEMORY, CORPUS_MEDQA_MEMORY, examples, "train", None)


def _load_med_knowledge(paths: Paths, with_examples: bool) -> CorpusInfo:
    corpus_path = paths.med_knowledge_corpus
    if not corpus_path.is_file():
        raise CorpusUnavailableError(
            f"Corpus {CORPUS_MED_KNOWLEDGE!r} unavailable: {paths.relative(corpus_path)} not found. "
            f"Build it with `{_BUILD_KNOWLEDGE_COMMAND}`.",
            component="corpora",
            details={"corpus": CORPUS_MED_KNOWLEDGE, "path": paths.relative(corpus_path)},
        )
    _check_manifest(CORPUS_MED_KNOWLEDGE, corpus_path, paths)
    rows = data.read_jsonl(corpus_path, required_keys=("id", "source", "subject", "text"))
    passages = [
        KnowledgePassage(id=str(r["id"]), source=r["source"], subject=str(r["subject"]), text=str(r["text"]))
        for r in rows
    ]
    documents = tuple(p.passage() for p in passages)
    examples: list[data.MedQAExample] = []
    example_documents: list[int | None] = [None] * len(passages)
    if with_examples:
        train_path = paths.medmcqa_split("train")
        if not train_path.is_file():
            raise CorpusUnavailableError(
                f"Corpus {CORPUS_MED_KNOWLEDGE!r} examples unavailable: {paths.relative(train_path)} not found. "
                f"Build it with `{_BUILD_KNOWLEDGE_COMMAND}`.",
                component="corpora",
                details={"corpus": CORPUS_MED_KNOWLEDGE, "path": paths.relative(train_path)},
            )
        wanted = {p.id[len(_MMQ_PREFIX) :]: d for d, p in enumerate(passages) if p.id.startswith(_MMQ_PREFIX)}
        for row in data.read_jsonl(train_path, required_keys=("id",)):
            doc = wanted.get(str(row["id"]))
            if doc is None or example_documents[doc] is not None:
                continue
            example_documents[doc] = len(examples)
            examples.append(data.parse_medqa_row(row, where=f"{paths.relative(train_path)}:id={row['id']}"))
    return CorpusInfo(
        key=CORPUS_MED_KNOWLEDGE,
        requested=CORPUS_MED_KNOWLEDGE,
        label=corpus_label(CORPUS_MED_KNOWLEDGE),
        documents=documents,
        fallback=False,
        warning=None,
        source_split=None,
        examples=tuple(examples),
        example_documents=tuple(example_documents),
    )


def load_corpus(
    key: str | None = None,
    paths: Paths | None = None,
    *,
    with_examples: bool = False,
    default: str | None = None,
) -> CorpusInfo:
    """Load a registry corpus by key (never by path).

    `key` None -> `default` (callers pass `edge_config.retriever.default_corpus`) -> `config.DEFAULT_CORPUS`.
    Anything that is not a registry key raises `CorpusUnavailableError` listing `CORPUS_KEYS` before any file is
    read. `with_examples` only matters for `med-knowledge` (the MedMCQA train rows joined by id); case-memory
    corpora always carry their source examples.
    """
    paths = paths or Paths()
    requested = key if key is not None else (default if default is not None else DEFAULT_CORPUS)
    if requested not in CORPUS_KEYS:
        hint = (
            " Custom corpora are registered in-process (corpora.load_custom_corpus) and are not loaded by key."
            if is_custom_key(str(requested))
            else ""
        )
        raise CorpusUnavailableError(
            f"Unknown corpus {requested!r}: expected a registry key, one of {list(CORPUS_KEYS)} "
            f"(corpora are named by key, never by path).{hint}",
            component="corpora",
            details={"corpus": str(requested), "known": list(CORPUS_KEYS)},
        )
    if requested == CORPUS_MEDQA_MEMORY:
        return _load_medqa_memory(paths)
    if requested == CORPUS_MEDQA_MEMORY_DEMO:
        return _load_demo_memory(paths, CORPUS_MEDQA_MEMORY_DEMO, None)
    if requested == CORPUS_MED_KNOWLEDGE:
        return _load_med_knowledge(paths, with_examples)
    return CorpusInfo(
        key=CORPUS_DEMO,
        requested=CORPUS_DEMO,
        label=corpus_label(CORPUS_DEMO),
        documents=tuple(data.DEMO_DOCUMENTS),
        fallback=False,
        warning=None,
        source_split=None,
        examples=(),
        example_documents=(None,) * len(data.DEMO_DOCUMENTS),
    )


def load_custom_corpus(text: str, *, label: str = "custom") -> CorpusInfo:
    """Parse user text (one passage per non-empty line, `data.parse_custom_corpus`) into a custom corpus.

    Key `custom-<first 12 hex of ui.corpus_cache_key(documents)>`; parse warnings are joined into `warning`.
    No passages -> `CorpusUnavailableError`.
    """
    documents, warnings = data.parse_custom_corpus(text)
    if not documents:
        raise CorpusUnavailableError(
            "Custom corpus is empty: provide at least one non-empty line of text.",
            component="corpora",
            details={"corpus": "custom", "warnings": warnings},
        )
    key = f"custom-{corpus_cache_key(documents)[:12]}"
    return CorpusInfo(
        key=key,
        requested=key,
        label=str(label) if label else corpus_label(key),
        documents=tuple(documents),
        fallback=False,
        warning=" ".join(warnings) or None,
        source_split=None,
        examples=(),
        example_documents=(None,) * len(documents),
    )


def available_corpora(paths: Paths | None = None) -> dict[str, bool]:
    """Registry key -> loadable without a fallback (its source file exists; no hashing is done)."""
    paths = paths or Paths()
    return {
        CORPUS_MEDQA_MEMORY: paths.medqa_split("train").is_file(),
        CORPUS_MEDQA_MEMORY_DEMO: paths.medqa_split("val").is_file(),
        CORPUS_MED_KNOWLEDGE: paths.med_knowledge_corpus.is_file(),
        CORPUS_DEMO: True,
    }
