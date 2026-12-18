"""Build the med-knowledge corpus, MedMCQA SFT splits and rationale retriever pairs (leakage-guarded, deterministic).

Inputs (Hugging Face parquet files, downloaded by filename with `hf_hub_download`, cached):
MedMCQA train/validation (`openlifescienceai/medmcqa`), PubMedQA pqa_artificial/pqa_labeled (`qiaojin/PubMedQA`),
plus the local MedQA official val/test splits (data/medqa_raw/{val,test}.jsonl).

Outputs (all paths from `harness_lm.config.Paths`): data/medmcqa/{train,validation}.jsonl,
data/med_knowledge/corpus.jsonl, data/sft/medmcqa_rationale_{train,val,test}.jsonl,
data/rationale_retriever_{train,val}.jsonl and data/med_knowledge/build_manifest.json (context/03 sections 2-4).

Leakage guard (context/04 section 2.2): every MedMCQA train row whose QUESTION is an exact or rule-Q
near-duplicate of any evaluation question (MedMCQA validation, MedQA val, MedQA test, PubMedQA pqa_labeled) is
dropped from every output, and so is every row whose explanation is a rule-P near-duplicate; PubMedQA
artificial rows whose pubid is in pqa_labeled are dropped and their passages and questions pass rules P and Q.
SFT / pair splits are by near-duplicate group with per-split context pools (04 section 2.7). After writing,
the outputs are re-verified FROM DISK; any remaining hit -> exit 1. `--check` runs only that verification
(plus the manifest hash comparison) and writes nothing.

Usage:
    python scripts/build_medical_datasets.py [--max-medmcqa-train N] [--max-pubmedqa 20000]
        [--sft-context none|bm25] [--sft-context-k 2] [--seed 42] [--skip-download] [--check]
        [--only corpus|sft|pairs|all]
"""

from __future__ import annotations

import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

import argparse
import contextlib
import hashlib
import json
import os
import random
import subprocess
import tempfile
import time
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np

from harness_lm.config import (
    MEDMCQA_FILES,
    MEDMCQA_HF_REPO,
    NEAR_DUP_MIN_SHARED_OPTIONS,
    NEAR_DUP_NGRAM,
    NEAR_DUP_STEM_JACCARD,
    NEAR_DUP_THRESHOLD,
    PUBMEDQA_FILES,
    PUBMEDQA_HF_REPO,
    SFT_SPLITS,
    SHORT_STEM_WORDS,
    Paths,
)
from harness_lm.data import (
    DataError,
    MedQAExample,
    NearDupHit,
    NearDupIndex,
    load_medqa_split,
    parse_medqa_row,
    question_key,
    read_jsonl,
    write_jsonl,
)
from harness_lm.knowledge import (
    MIN_EXPLANATION_WORDS,
    PASSAGE_MAX_CHARS,
    RATIONALE_FRACTIONS,
    RATIONALE_SALT,
    SFT_FRACTIONS,
    SFT_SALT,
    KnowledgePassage,
    cap_explanation,
    clean_explanation,
    dedup_passages,
    group_near_duplicates,
    make_rationale_pairs,
    make_sft_record,
    medmcqa_passages,
    parse_medmcqa_row,
    parse_pubmedqa_row,
    passage_containment,
    pubmedqa_passages,
    reference_card_passages,
    sft_context_pools,
    split_groups,
)
from harness_lm.vector_store import BM25Index

SCHEMA = "harness-lm.knowledge-build.v1"
DOWNLOAD_MEDQA = "python scripts/download_medqa.py"
EVAL_SETS = ("medmcqa_validation", "medqa_val", "medqa_test", "pubmedqa_labeled")
SOURCES: dict[str, tuple[str, str]] = {
    "medmcqa_train": (MEDMCQA_HF_REPO, MEDMCQA_FILES["train"]),
    "medmcqa_validation": (MEDMCQA_HF_REPO, MEDMCQA_FILES["validation"]),
    "pubmedqa_artificial": (PUBMEDQA_HF_REPO, PUBMEDQA_FILES["pqa_artificial"]),
    # pqa_labeled is an EVALUATION set: read only for its pubids (exclusion) and questions (rules Q/P targets)
    "pubmedqa_labeled": (PUBMEDQA_HF_REPO, PUBMEDQA_FILES["pqa_labeled"]),
}
MAX_REMOVED_EXAMPLES = 20
ONLY_CHOICES = ("corpus", "sft", "pairs", "all")


# ------------------------------------------------------------------------------------------------ fetching
@dataclass(frozen=True)
class FetchedFile:
    """One parquet file's rows plus provenance (resolved revision, file sha256)."""

    rows: list[dict]
    revision: str
    sha256: str


Fetcher = Callable[[str, str, bool], FetchedFile]  # (repo_id, filename, local_only) -> FetchedFile


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def snapshot_revision(local_path: str | os.PathLike[str], filename: str) -> str:
    """Commit sha of a file returned by `hf_hub_download` (cache layout `.../snapshots/<sha>/<filename>`)."""
    snapshot = Path(local_path)
    for _ in Path(filename).parts:
        snapshot = snapshot.parent
    return snapshot.name if snapshot.parent.name == "snapshots" else "unknown"


def fetch_from_hub(repo_id: str, filename: str, local_only: bool) -> FetchedFile:
    """Download (or, with `local_only`, look up in the HF cache) one dataset parquet file by filename."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    local = hf_hub_download(
        repo_id=repo_id, filename=filename, repo_type="dataset", revision="main", local_files_only=local_only
    )
    rows = pq.read_table(local).to_pylist()
    return FetchedFile(rows=rows, revision=snapshot_revision(local, filename), sha256=_sha256_file(Path(local)))


# ------------------------------------------------------------------------------------------------ helpers
def _log(msg: str, start: float) -> None:
    print(f"[{time.perf_counter() - start:7.1f}s] {msg}", flush=True)


def _write_json_atomic(path: Path, payload: Mapping) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(payload, fh, indent=2, ensure_ascii=False)
            fh.write("\n")
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


def _code_version(root: Path) -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, timeout=10, check=True
        )
    except (OSError, subprocess.SubprocessError):
        return None
    sha = out.stdout.strip()
    return sha or None


def medmcqa_row_dict(ex: MedQAExample, row_id: str, explanation: str | None) -> dict:
    """data/medmcqa/*.jsonl row (03 section 3.3): MedQA schema + id + subject (+ raw explanation for train)."""
    row = {
        "id": row_id,
        "subject": ex.meta_info,
        "meta_info": ex.meta_info,
        "question": ex.question,
        "answer_idx": ex.answer_idx,
        "answer": ex.answer,
        "options": ex.options_dicts(),
    }
    if explanation is not None:
        row["explanation"] = explanation
    return row


def output_paths(paths: Paths) -> dict[str, Path]:
    """Every output file of the build, keyed by a short name."""
    out = {
        "medmcqa_train": paths.medmcqa_split("train"),
        "medmcqa_validation": paths.medmcqa_split("validation"),
        "corpus": paths.med_knowledge_corpus,
    }
    for split in SFT_SPLITS:
        out[f"sft_{split}"] = paths.sft_split(split)
    for split in ("train", "val"):
        out[f"pairs_{split}"] = paths.rationale_retriever_split(split)
    return out


def _selected(only: str) -> set[str]:
    names = {"medmcqa_train", "medmcqa_validation"}
    if only in ("corpus", "all"):
        names.add("corpus")
    if only in ("sft", "all"):
        names.update(f"sft_{s}" for s in SFT_SPLITS)
    if only in ("pairs", "all"):
        names.update(("pairs_train", "pairs_val"))
    return names


# ------------------------------------------------------------------------------------------------ eval guard
class EvalGuard:
    """Rules Q and P against every evaluation set at once; hits are attributed to (eval set, local index)."""

    def __init__(self, eval_sets: Sequence[tuple[str, Sequence[MedQAExample | str]]]) -> None:
        self.names: list[str] = []
        self._offsets: list[int] = []
        items: list[MedQAExample | str] = []
        for name, its in eval_sets:
            self.names.append(name)
            self._offsets.append(len(items))
            items.extend(its)
        self._index = NearDupIndex(items)

    def _locate(self, hit: NearDupHit | None) -> tuple[str, int, str, float] | None:
        if hit is None:
            return None
        k = max(i for i, off in enumerate(self._offsets) if off <= hit.eval_index)
        return self.names[k], hit.eval_index - self._offsets[k], hit.rule, hit.score

    def question(self, question: str, options: object = ()) -> tuple[str, int, str, float] | None:
        return self._locate(self._index.question_hit(question, options))

    def passage(self, *texts: str) -> tuple[str, int, str, float] | None:
        for text in texts:
            found = self._locate(self._index.passage_hit(text))
            if found is not None:
                return found
        return None


@dataclass
class Removals:
    """The manifest's `removed` section."""

    invalid_rows: int = 0
    short_explanation: int = 0
    exact_duplicates: int = 0
    exact_eval_overlap: Counter = field(default_factory=Counter)
    question_near_dup_eval_overlap: Counter = field(default_factory=Counter)
    passage_near_dup_eval_overlap: Counter = field(default_factory=Counter)
    pubmedqa_labeled_pubids: int = 0
    examples: list[dict] = field(default_factory=list)

    def record(self, item_id: str, found: tuple[str, int, str, float], kind: str) -> None:
        eval_set, eval_index, rule, score = found
        if kind == "question":
            bucket = self.exact_eval_overlap if rule == "q1" else self.question_near_dup_eval_overlap
        else:
            bucket = self.passage_near_dup_eval_overlap
        bucket[eval_set] += 1
        if len(self.examples) < MAX_REMOVED_EXAMPLES:
            self.examples.append(
                {"id": item_id, "eval_set": eval_set, "eval_index": eval_index, "rule": rule, "score": round(score, 4)}
            )

    def as_dict(self) -> dict:
        def per_set(c: Counter) -> dict[str, int]:
            return {name: int(c.get(name, 0)) for name in EVAL_SETS}

        return {
            "invalid_rows": self.invalid_rows,
            "short_explanation": self.short_explanation,
            "exact_duplicates": self.exact_duplicates,
            "exact_eval_overlap": per_set(self.exact_eval_overlap),
            "question_near_dup_eval_overlap": per_set(self.question_near_dup_eval_overlap),
            "passage_near_dup_eval_overlap": per_set(self.passage_near_dup_eval_overlap),
            "pubmedqa_labeled_pubids": self.pubmedqa_labeled_pubids,
            "examples": self.examples,
        }


def labeled_eval_items(rows: Iterable[Mapping]) -> tuple[set[str], list[str]]:
    """pubids + questions of pqa_labeled (an evaluation set; never parsed into passages)."""
    pubids: set[str] = set()
    questions: list[str] = []
    for row in rows:
        pubid = str(row.get("pubid", "")).strip()
        if pubid:
            pubids.add(pubid)
        q = " ".join(str(row.get("question") or "").split())
        if q:
            questions.append(q)
    return pubids, questions


def build_eval_guard(
    paths: Paths, medmcqa_validation: Sequence[MedQAExample], labeled_questions: Sequence[str]
) -> EvalGuard:
    return EvalGuard(
        [
            ("medmcqa_validation", medmcqa_validation),
            ("medqa_val", load_medqa_split("val", paths)),
            ("medqa_test", load_medqa_split("test", paths)),
            ("pubmedqa_labeled", list(labeled_questions)),
        ]
    )


# ------------------------------------------------------------------------------------------------ BM25 contexts
class _FastBM25:
    """Vectorised scoring over `vector_store.BM25Index` statistics (same Okapi formula, precomputed per posting)."""

    def __init__(self, documents: Sequence[str]) -> None:
        self.index = BM25Index().build(documents)
        idx = self.index
        self._postings: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for term, plist in idx.inverted_index.items():
            ids = np.fromiter((d for d, _ in plist), dtype=np.int64, count=len(plist))
            tf = np.fromiter((t for _, t in plist), dtype=np.float64, count=len(plist))
            norm = 1.0 - idx.b + idx.b * (idx.doc_lengths[ids].astype(np.float64) / idx.avgdl)
            self._postings[term] = (ids, idx.idf[term] * (tf * (idx.k1 + 1.0)) / (tf + idx.k1 * norm))

    def top(self, query: str, allowed: np.ndarray, limit: int) -> np.ndarray:
        """Up to `limit` allowed doc ids with a positive score, best first (ties: lower id first).

        Dense `bincount` scoring (O(docs + postings) per query) instead of sorting every matching document.
        """
        terms = self.index._query_terms(query)
        if not terms or limit <= 0:
            return np.empty(0, dtype=np.int64)
        ids = np.concatenate([self._postings[t][0] for t in terms])
        weights = np.concatenate([self._postings[t][1] for t in terms])
        scores = np.bincount(ids, weights=weights, minlength=self.index.num_docs)
        scores[~allowed] = 0.0
        cand = np.flatnonzero(scores > 0.0)
        if cand.size > limit:
            threshold = np.partition(scores[cand], cand.size - limit)[cand.size - limit]
            cand = cand[scores[cand] >= threshold]
        order = np.lexsort((cand, -scores[cand]))
        return cand[order][:limit]


def choose_contexts(
    bm25: _FastBM25,
    allowed: np.ndarray,
    query: str,
    own_id: str,
    own_target: str,
    passage_ids: Sequence[str],
    passage_texts: Sequence[str],
    k: int,
) -> list[int]:
    """Top-k allowed passages for one SFT row, never its own passage nor one containing >= 0.5 of its target."""
    limit = 4 * k + 16
    while True:
        ranked = bm25.top(query, allowed, limit)
        chosen: list[int] = []
        for i in ranked.tolist():
            if passage_ids[i] == own_id or passage_containment(own_target, passage_texts[i]) >= NEAR_DUP_THRESHOLD:
                continue
            chosen.append(i)
            if len(chosen) >= k:
                return chosen
        if ranked.size < limit:  # every positive-scoring allowed passage was examined
            return chosen
        limit *= 4


# ------------------------------------------------------------------------------------------------ verification
def _check_corpus_schema(rows: list[dict], problems: list[str]) -> None:
    ids = [str(r.get("id", "")) for r in rows]
    if ids != sorted(ids):
        problems.append("corpus.jsonl: ids are not sorted")
    if len(set(ids)) != len(ids):
        problems.append("corpus.jsonl: duplicate ids")
    for r in rows:
        if set(r) != {"id", "source", "subject", "text"}:
            problems.append(f"corpus.jsonl {r.get('id')}: keys {sorted(r)} are not the exact schema")
        text = str(r.get("text", ""))
        if not text or len(text) > PASSAGE_MAX_CHARS or "\n" in text or "\r" in text:
            problems.append(f"corpus.jsonl {r.get('id')}: text empty, longer than {PASSAGE_MAX_CHARS} or multi-line")


def verify_outputs(paths: Paths, guard: EvalGuard, labeled_pubids: set[str]) -> tuple[list[str], list[str]]:
    """Re-check every existing output FROM DISK; returns `(leakage hits, schema problems)`.

    Rule Q on source questions (MedMCQA train rows, corpus rows joined to them by id, SFT rows, pair queries),
    rule P on every text (corpus text + rendered passage, explanations, SFT targets + contexts, pair texts),
    pqa_labeled pubids absent from the corpus, and split disjointness of SFT rows / pairs by qkey and group.
    """
    hits: list[str] = []
    problems: list[str] = []
    files = output_paths(paths)

    def q(where: str, question: str, options: object = ()) -> None:
        found = guard.question(question, options)
        if found:
            hits.append(f"{where}: question ~ {found[0]}[{found[1]}] ({found[2]}, {found[3]:.2f})")

    def p(where: str, *texts: str) -> None:
        found = guard.passage(*texts)
        if found:
            hits.append(f"{where}: text ~ {found[0]}[{found[1]}] ({found[2]}, {found[3]:.2f})")

    train_rows: dict[str, dict] = {}
    if files["medmcqa_train"].is_file():
        for row in read_jsonl(files["medmcqa_train"]):
            ex = parse_medqa_row(row, where=f"{files['medmcqa_train'].name}:{row.get('id')}")
            train_rows[str(row["id"])] = row
            q(f"medmcqa/train {row['id']}", ex.question, ex.options)
            p(f"medmcqa/train {row['id']}", clean_explanation(str(row.get("explanation", ""))))
    if files["corpus"].is_file():
        rows = read_jsonl(files["corpus"])
        _check_corpus_schema(rows, problems)
        for r in rows:
            rid, text = str(r.get("id", "")), str(r.get("text", ""))
            passage = KnowledgePassage(rid, r.get("source", ""), str(r.get("subject", "")), text).passage()
            p(f"corpus {rid}", text, passage)
            if rid.startswith("mmq-"):
                src = train_rows.get(rid[4:])
                if src is None:
                    problems.append(f"corpus {rid}: no source row in {files['medmcqa_train'].name}")
                else:
                    q(f"corpus {rid}", src["question"], src["options"])
            elif rid.startswith("pqa-") and rid[4:] in labeled_pubids:
                hits.append(f"corpus {rid}: pubid is in pqa_labeled")
    split_of_qkey: dict[str, str] = {}
    split_of_group: dict[str, str] = {}
    for split in SFT_SPLITS:
        path = files[f"sft_{split}"]
        if not path.is_file():
            continue
        for r in read_jsonl(path):
            where = f"sft/{split} {r.get('id')}"
            q(where, str(r.get("question", "")), r.get("options") or ())
            p(where, str(r.get("target", "")), *[str(c) for c in r.get("context_passages", [])])
            for key, seen in ((str(r.get("qkey")), split_of_qkey), (str(r.get("group")), split_of_group)):
                if seen.setdefault(key, split) != split:
                    hits.append(f"{where}: qkey/group {key} is shared by SFT splits {seen[key]} and {split}")
    pair_split_of: dict[str, str] = {}
    for split in ("train", "val"):
        path = files[f"pairs_{split}"]
        if not path.is_file():
            continue
        for r in read_jsonl(path):
            where = f"rationale_pairs/{split} {r.get('qkey')}"
            q(where, str(r.get("query", "")))
            p(where, str(r.get("positive", "")), *[str(n) for n in r.get("negatives", [])])
            key = str(r.get("qkey"))
            if pair_split_of.setdefault(key, split) != split:
                hits.append(f"{where}: qkey shared by rationale pair splits")
    return hits, problems


def output_hashes(paths: Paths) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for path in output_paths(paths).values():
        if path.is_file():
            with path.open("r", encoding="utf-8") as fh:
                rows = sum(1 for line in fh if line.strip())
            out[paths.relative(path)] = {"sha256": _sha256_file(path), "rows": rows}
    return out


# ------------------------------------------------------------------------------------------------ build
def _parse_medmcqa(rows: Iterable[Mapping], split: str, removed: Removals) -> list[tuple[MedQAExample, str, str]]:
    parsed: list[tuple[MedQAExample, str, str]] = []
    for i, row in enumerate(rows, start=1):
        try:
            parsed.append(parse_medmcqa_row(row, where=f"medmcqa/{split}:{i}"))
        except DataError:
            removed.invalid_rows += 1
    parsed.sort(key=lambda t: t[2])
    return parsed


def _sample_sorted(items: list, n: int | None, seed: int, key: Callable) -> list:
    if n is None or n >= len(items):
        return items
    return sorted(random.Random(seed).sample(items, n), key=key)


def build(args: argparse.Namespace, paths: Paths, fetched: Mapping[str, FetchedFile], start: float) -> dict:
    """Run the whole build; writes the selected outputs and returns the manifest (without outputs/final hits)."""
    removed = Removals()
    labeled_pubids, labeled_questions = labeled_eval_items(fetched["pubmedqa_labeled"].rows)
    validation = _parse_medmcqa(fetched["medmcqa_validation"].rows, "validation", removed)
    train = _parse_medmcqa(fetched["medmcqa_train"].rows, "train", removed)
    train = _sample_sorted(train, args.max_medmcqa_train, args.seed, key=lambda t: t[2])
    _log(f"MedMCQA parsed: train {len(train)}, validation {len(validation)}; invalid {removed.invalid_rows}", start)

    guard = build_eval_guard(paths, [ex for ex, _, _ in validation], labeled_questions)

    # --- MedMCQA train rows: rule Q on the question, rule P on the explanation; drop from every output
    survivors: list[tuple[MedQAExample, str, str]] = []
    for ex, explanation, rid in train:
        found = guard.question(ex.question, ex.options)
        if found:
            removed.record(f"mmq-{rid}", found, "question")
            continue
        cleaned = clean_explanation(explanation)
        rendered = KnowledgePassage(f"mmq-{rid}", "medmcqa_train", ex.meta_info, cleaned).passage()
        found = guard.passage(cleaned, rendered) if cleaned else None
        if found:
            removed.record(f"mmq-{rid}", found, "passage")
            continue
        survivors.append((ex, explanation, rid))
    _log(f"MedMCQA train after the leakage guard: {len(survivors)}", start)
    rows_ok = [(ex, e, rid) for ex, e, rid in survivors if len(clean_explanation(e).split()) >= MIN_EXPLANATION_WORDS]
    removed.short_explanation = len(survivors) - len(rows_ok)

    # --- PubMedQA artificial: drop pqa_labeled pubids, rule Q on the question, rule P on the passage
    pqa_rows: list[tuple[str, str, str]] = []
    for i, row in enumerate(fetched["pubmedqa_artificial"].rows, start=1):
        try:
            pqa_rows.append(parse_pubmedqa_row(row, where=f"pqa_artificial:{i}"))
        except DataError:
            removed.invalid_rows += 1
    before = len(pqa_rows)
    pqa_rows = [r for r in pqa_rows if r[0] not in labeled_pubids]
    removed.pubmedqa_labeled_pubids = before - len(pqa_rows)
    pqa_rows.sort(key=lambda r: r[0])
    pqa_rows = _sample_sorted(pqa_rows, args.max_pubmedqa, args.seed, key=lambda r: r[0])
    pqa_kept: list[tuple[str, str, str]] = []
    for pubid, question, passage in pqa_rows:
        found = guard.question(question)
        if found:
            removed.record(f"pqa-{pubid}", found, "question")
            continue
        pqa_kept.append((pubid, question, passage))

    # --- corpus: passages + rule P on text and rendered passage, sorted by id, exact dedup
    candidates = medmcqa_passages(rows_ok) + pubmedqa_passages(pqa_kept, labeled_pubids) + reference_card_passages()
    corpus_all: list[KnowledgePassage] = []
    for kp in candidates:
        found = guard.passage(kp.text, kp.passage())
        if found:
            removed.record(kp.id, found, "passage")
            continue
        corpus_all.append(kp)
    corpus_all.sort(key=lambda kp: kp.id)
    corpus, removed.exact_duplicates = dedup_passages(corpus_all)
    _log(f"corpus: {len(corpus)} passages ({removed.exact_duplicates} exact duplicates removed)", start)

    # --- SFT rows: near-duplicate groups, group split, per-split context pools
    examples = [ex for ex, _, _ in rows_ok]
    keys = [question_key(ex.question) for ex in examples]
    groups = group_near_duplicates(examples)
    group_sizes = Counter(groups)
    group_key: dict[int, str] = {}
    for key, g in zip(keys, groups, strict=True):
        if g not in group_key or key < group_key[g]:
            group_key[g] = key
    sft_split = [SFT_SPLITS[s] for s in split_groups(keys, groups, SFT_FRACTIONS, SFT_SALT)]
    _log(f"near-duplicate groups: {len(group_sizes)} for {len(examples)} rows", start)
    targets = [cap_explanation(clean_explanation(e)) for _, e, _ in rows_ok]
    passage_ids = [kp.id for kp in corpus]
    passage_texts = [kp.passage() for kp in corpus]
    pools = sft_context_pools(
        passage_ids,
        passage_texts,
        {f"mmq-{rid}": s for (_, _, rid), s in zip(rows_ok, sft_split, strict=True)},
        {s: [t for (t, _), ss in zip(targets, sft_split, strict=True) if ss == s] for s in SFT_SPLITS},
    )
    sft_rows: dict[str, list[dict]] = {s: [] for s in SFT_SPLITS}
    bm25 = _FastBM25(passage_texts) if args.sft_context == "bm25" and corpus and args.sft_context_k > 0 else None
    allowed: dict[str, np.ndarray] = {}
    for s in SFT_SPLITS:
        mask = np.zeros(len(corpus), dtype=bool)
        mask[pools[s]] = True
        allowed[s] = mask
    for n, ((ex, explanation, rid), split, (target, _)) in enumerate(zip(rows_ok, sft_split, targets, strict=True)):
        ctx_idx: list[int] = []
        if bm25 is not None:
            ctx_idx = choose_contexts(
                bm25, allowed[split], ex.question, f"mmq-{rid}", target, passage_ids, passage_texts, args.sft_context_k
            )
        record = make_sft_record(
            ex,
            explanation,
            [passage_texts[i] for i in ctx_idx],
            row_id=rid,
            split=split,
            group=group_key[groups[n]],
            context_ids=[passage_ids[i] for i in ctx_idx],
        )
        sft_rows[split].append(record)
        if (n + 1) % 20000 == 0:
            _log(f"SFT contexts: {n + 1}/{len(rows_ok)}", start)

    # --- rationale pairs (same groups, own 90/10 split and salt)
    pair_split = split_groups(keys, groups, RATIONALE_FRACTIONS, RATIONALE_SALT)
    pairs = make_rationale_pairs(rows_ok, pair_split, num_negatives=3, seed=args.seed)

    # --- write
    files = output_paths(paths)
    selected = _selected(args.only)
    survivor_ids = {rid for _, _, rid in survivors}
    payloads: dict[str, list[dict]] = {
        "medmcqa_train": [medmcqa_row_dict(ex, rid, e) for ex, e, rid in train if rid in survivor_ids],
        "medmcqa_validation": [medmcqa_row_dict(ex, rid, None) for ex, _, rid in validation],
        "corpus": [kp.as_row() for kp in corpus],
        **{f"sft_{s}": sft_rows[s] for s in SFT_SPLITS},
        "pairs_train": pairs["train"],
        "pairs_val": pairs["val"],
    }
    for name, rows in payloads.items():
        if name in selected:
            write_jsonl(files[name], rows)
            _log(f"wrote {len(rows):>7} rows -> {paths.relative(files[name])}", start)

    def source_entry(name: str) -> dict:
        repo, filename = SOURCES[name]
        f = fetched[name]
        return {"repo": repo, "file": filename, "revision": f.revision, "sha256": f.sha256, "rows": len(f.rows)}

    def medqa_entry(split: str) -> dict:
        path = paths.medqa_split(split)
        with path.open("r", encoding="utf-8") as fh:
            rows = sum(1 for line in fh if line.strip())
        return {"path": paths.relative(path), "sha256": _sha256_file(path), "rows": rows}

    by_source = Counter(kp.source for kp in corpus)
    return {
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seed": args.seed,
        "code_version": _code_version(paths.root),
        "sources": {
            **{name: source_entry(name) for name in SOURCES},
            "medqa_val": medqa_entry("val"),
            "medqa_test": medqa_entry("test"),
        },
        "eval_sets": list(EVAL_SETS),
        "near_dup_rule": {
            "ngram": NEAR_DUP_NGRAM,
            "threshold": NEAR_DUP_THRESHOLD,
            "stem_jaccard": NEAR_DUP_STEM_JACCARD,
            "min_shared_options": NEAR_DUP_MIN_SHARED_OPTIONS,
            "short_stem_words": SHORT_STEM_WORDS,
            "rules": ["q1", "q2", "q3", "p1", "p2"],
        },
        "build_args": {
            "max_medmcqa_train": args.max_medmcqa_train,
            "max_pubmedqa": args.max_pubmedqa,
            "sft_context": args.sft_context,
            "sft_context_k": args.sft_context_k,
            "only": args.only,
        },
        "counts": {
            "corpus": {
                "medmcqa_train": by_source["medmcqa_train"],
                "pubmedqa_artificial": by_source["pubmedqa_artificial"],
                "reference_card": by_source["reference_card"],
                "total": len(corpus),
            },
            "sft": {s: len(sft_rows[s]) for s in SFT_SPLITS},
            "rationale_pairs": {s: len(pairs[s]) for s in ("train", "val")},
            "medmcqa": {"train": len(payloads["medmcqa_train"]), "validation": len(validation)},
            # number of near-duplicate groups that have two or more member rows
            "near_dup_groups_merged": sum(1 for n in group_sizes.values() if n > 1),
            "explanations_capped": sum(1 for _, capped in targets if capped),
            "sft_context_pool": {s: len(pools[s]) for s in SFT_SPLITS},
        },
        "removed": removed.as_dict(),
    }


# ------------------------------------------------------------------------------------------------ main
def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--max-medmcqa-train", type=int, default=None, help="seeded sample of N train rows (default all)")
    p.add_argument("--max-pubmedqa", type=int, default=20000, help="seeded sample of N pqa_artificial rows")
    p.add_argument("--sft-context", choices=("none", "bm25"), default="bm25")
    p.add_argument("--sft-context-k", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--skip-download", action="store_true", help="use the cached parquet files only")
    p.add_argument("--check", action="store_true", help="re-verify existing outputs; write nothing")
    p.add_argument("--only", choices=ONLY_CHOICES, default="all")
    return p


def _fetch_all(fetcher: Fetcher, names: Iterable[str], local_only: bool, start: float) -> dict[str, FetchedFile]:
    out: dict[str, FetchedFile] = {}
    for name in names:
        repo, filename = SOURCES[name]
        out[name] = fetcher(repo, filename, local_only)
        _log(f"{name}: {len(out[name].rows)} rows ({repo}/{filename} @ {out[name].revision})", start)
    return out


def run_check(paths: Paths, fetcher: Fetcher, start: float) -> int:
    """`--check`: verify the outputs on disk against every eval set and the manifest hashes (exit 1 on any issue)."""
    manifest_path = paths.med_knowledge_manifest
    if not manifest_path.is_file():
        print(f"ERROR: {paths.relative(manifest_path)} not found; run the build first.", file=sys.stderr)
        return 1
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    val_path = paths.medmcqa_split("validation")
    if not val_path.is_file():
        print(f"ERROR: {paths.relative(val_path)} not found; run the build first.", file=sys.stderr)
        return 1
    validation = [parse_medqa_row(r, where=f"{val_path.name}:{r.get('id')}") for r in read_jsonl(val_path)]
    try:
        labeled = _fetch_all(fetcher, ["pubmedqa_labeled"], True, start)["pubmedqa_labeled"]
    except Exception as exc:  # the eval set must be checked; a missing cache is an error, not a pass
        print(
            f"ERROR: --check needs the cached pqa_labeled parquet ({type(exc).__name__}: {exc}); run the build "
            "once without --skip-download.",
            file=sys.stderr,
        )
        return 1
    pubids, questions = labeled_eval_items(labeled.rows)
    guard = build_eval_guard(paths, validation, questions)
    hits, problems = verify_outputs(paths, guard, pubids)
    current = output_hashes(paths)
    recorded = manifest.get("outputs", {})
    for rel in sorted(set(current) | set(recorded)):
        if current.get(rel, {}).get("sha256") != recorded.get(rel, {}).get("sha256"):
            problems.append(f"{rel}: sha256 differs from build_manifest.json")
    for line in hits[:20] + problems[:20]:
        print(f"  {line}")
    print(f"--check: {len(hits)} leakage hit(s), {len(problems)} other problem(s).")
    return 1 if hits or problems else 0


def main(argv: list[str] | None = None, fetcher: Fetcher | None = None) -> int:
    """Build (or with --check, verify) the knowledge datasets; returns the exit code."""
    args = _parser().parse_args(argv)
    if args.sft_context_k < 0 or (args.max_pubmedqa is not None and args.max_pubmedqa < 0):
        print("ERROR: --sft-context-k and --max-pubmedqa must be >= 0.", file=sys.stderr)
        return 2
    start = time.perf_counter()
    paths = Paths()
    fetch = fetcher or fetch_from_hub
    missing = [s for s in ("val", "test") if not paths.medqa_split(s).is_file()]
    if missing:
        print(
            f"ERROR: MedQA split(s) {missing} not found under {paths.medqa_raw_dir}; they are evaluation sets the "
            f"build must guard against. Download them with `{DOWNLOAD_MEDQA}`.",
            file=sys.stderr,
        )
        return 1
    if args.check:
        return run_check(paths, fetch, start)
    try:
        fetched = _fetch_all(fetch, SOURCES, args.skip_download, start)
    except Exception as exc:
        print(f"ERROR: could not fetch the source parquet files: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    manifest = build(args, paths, fetched, start)

    _log("verifying the written outputs from disk", start)
    pubids, questions = labeled_eval_items(fetched["pubmedqa_labeled"].rows)
    validation = [ex for ex, _, _ in _parse_medmcqa(fetched["medmcqa_validation"].rows, "validation", Removals())]
    hits, problems = verify_outputs(paths, build_eval_guard(paths, validation, questions), pubids)
    manifest["final_leakage_hits"] = len(hits)
    manifest["outputs"] = output_hashes(paths)
    _write_json_atomic(paths.med_knowledge_manifest, manifest)
    for line in hits[:20] + problems[:20]:
        print(f"  {line}")
    c = manifest["counts"]
    print(
        f"corpus {c['corpus']['total']} | sft {c['sft']} | pairs {c['rationale_pairs']} | "
        f"final_leakage_hits {len(hits)} | manifest -> {paths.relative(paths.med_knowledge_manifest)}"
    )
    if hits or problems:
        print(f"ERROR: {len(hits)} leakage hit(s), {len(problems)} schema problem(s) in the outputs.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
