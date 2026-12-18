"""Evaluation metrics, MedQA RAG / answer-ranking evaluation and the results writer (context/02 §19, A.9).

Everything here is numpy + stdlib (no sklearn). The rules it implements:

* accuracy is always reported with n, a Wilson 95% interval and the parse-failure rate (context/04 §11);
  strict letter parsing: `None`, "UNKNOWN" and letters outside the allowed set are parse failures (wrong);
* config comparisons use the paired exact McNemar test, with Holm-Bonferroni adjusted p-values over all
  comparisons of one results file; no macro precision/recall over option letters;
* every scored MCQ evaluation runs `leakage_guard` first (04 §2.2): exact `data.assert_disjoint` (raises), then
  rule Q on the documents' source questions and rule P on the document texts (removed, counted);
* MedQA retriever numbers are "answer-string ranking" over a fixed candidate pool, never "passage retrieval";
* results files carry the `harness-lm.results.v1` envelope with provenance (context/03 §5); per-question
  predictions go to a sibling `<stem>.predictions.jsonl`, not into the summary JSON.
"""

from __future__ import annotations

import json
import logging
import math
import os
import platform
import random
import re
import subprocess
import tempfile
import time
from collections import Counter
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from harness_lm.config import (
    NEAR_DUP_MIN_SHARED_OPTIONS,
    NEAR_DUP_NGRAM,
    NEAR_DUP_STEM_JACCARD,
    NEAR_DUP_THRESHOLD,
    PHI2_FILENAME,
    QWEN_MED_GGUF_FILENAME,
    RETRIEVAL_MODES,
    TINYLLAMA_FILENAME,
    GenerationSettings,
    Paths,
    student_variants,
)
from harness_lm.data import (
    MedQAExample,
    NearDupIndex,
    assert_disjoint,
    case_memory_passage,
    write_jsonl,
)
from harness_lm.errors import ContextOverflowError

logger = logging.getLogger(__name__)

RESULTS_SCHEMA = "harness-lm.results.v1"
MEDQA_FT_SCHEMA_V2 = "harness-lm.medqa-ft.v2"


def encoder_trained_on_split(variant_key: str | None, split: str, paths: Paths | None = None) -> bool:
    """True when the committed encoder saw `split` during training (context/04 §2).

    Only the pre-fix MedQA student is affected: it was fine-tuned on ~90% of official val. It counts as
    retrained (clean) once `outputs/medqa_training_metrics.json` has schema `harness-lm.medqa-ft.v2`, written by
    the fixed scripts/finetune_medqa.py, which trains on official train only. The distilled student never saw
    MedQA.
    """
    if split != "val" or variant_key != "medqa_ft":
        return False
    metrics = (paths or Paths()).medqa_training_metrics
    try:
        schema = json.loads(metrics.read_text(encoding="utf-8")).get("schema")
    except (OSError, ValueError, AttributeError):
        schema = None
    return schema != MEDQA_FT_SCHEMA_V2


UNKNOWN_PREDICTION = "UNKNOWN"
NEAR_DUP_RULE: dict[str, float | int] = {
    "ngram": NEAR_DUP_NGRAM,
    "threshold": NEAR_DUP_THRESHOLD,
    "stem_jaccard": NEAR_DUP_STEM_JACCARD,
    "min_shared_options": NEAR_DUP_MIN_SHARED_OPTIONS,
}
# GGUF file name -> model id recorded in provenance.generator
_GGUF_MODEL_IDS: dict[str, str] = {
    PHI2_FILENAME: "phi2",
    TINYLLAMA_FILENAME: "tinyllama",
    QWEN_MED_GGUF_FILENAME: "qwen_med",
}
_ENVELOPE_KEYS = ("schema", "created_utc", "provenance")
# provenance "packages" key -> candidate distribution names (first installed wins)
_PACKAGE_DISTS: dict[str, tuple[str, ...]] = {
    "numpy": ("numpy",),
    "onnxruntime": ("onnxruntime", "onnxruntime-gpu"),
    "faiss": ("faiss-cpu", "faiss-gpu", "faiss"),
    "tokenizers": ("tokenizers",),
    "llama_cpp": ("llama_cpp_python", "llama-cpp-python"),
}


# ------------------------------------------------------------------------------------------------ ranking metrics
def reciprocal_rank(ranked_ids: Sequence, relevant: Collection, k: int = 10) -> float:
    """1 / (1-based rank of the first relevant id within the top `k`), or 0.0 if none is there."""
    if k < 1:
        raise ValueError("k must be >= 1.")
    for rank, doc_id in enumerate(list(ranked_ids)[:k], start=1):
        if doc_id in relevant:
            return 1.0 / rank
    return 0.0


def _check_same_length(a: Sequence, b: Sequence, what: str) -> None:
    if len(a) != len(b):
        raise ValueError(f"{what}: length mismatch ({len(a)} vs {len(b)}).")


def mrr_at_k(rankings: Sequence[Sequence], relevants: Sequence[Collection], k: int = 10) -> float:
    """Mean reciprocal rank at `k` over queries; 0.0 for no queries."""
    _check_same_length(rankings, relevants, "mrr_at_k")
    if not rankings:
        return 0.0
    return float(sum(reciprocal_rank(r, rel, k) for r, rel in zip(rankings, relevants, strict=True)) / len(rankings))


def recall_at_k(rankings: Sequence[Sequence], relevants: Sequence[Collection], k: int = 10) -> float:
    """Mean over queries of |relevant ∩ top-k| / |relevant| (a query with no relevant ids contributes 0.0)."""
    if k < 1:
        raise ValueError("k must be >= 1.")
    _check_same_length(rankings, relevants, "recall_at_k")
    if not rankings:
        return 0.0
    total = 0.0
    for ranked, rel in zip(rankings, relevants, strict=True):
        rel_set = set(rel)
        if rel_set:
            total += len(rel_set & set(list(ranked)[:k])) / len(rel_set)
    return float(total / len(rankings))


# ------------------------------------------------------------------------------------------------ accuracy & stats
def _is_failure(pred: Any) -> bool:
    return pred is None or (isinstance(pred, str) and pred.strip().upper() == UNKNOWN_PREDICTION)


def accuracy(y_true: Sequence, y_pred: Sequence) -> float:
    """Share of exact matches; `None` / "UNKNOWN" predictions count as wrong. 0.0 for empty input."""
    _check_same_length(y_true, y_pred, "accuracy")
    if not y_true:
        return 0.0
    correct = sum(1 for t, p in zip(y_true, y_pred, strict=True) if not _is_failure(p) and p == t)
    return float(correct / len(y_true))


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion; `(0.0, 0.0)` when `n == 0`."""
    if n < 0 or successes < 0 or successes > n:
        raise ValueError(f"Need 0 <= successes <= n, got successes={successes}, n={n}.")
    if n == 0:
        return (0.0, 0.0)
    p = successes / n
    z2 = z * z
    denom = 1.0 + z2 / n
    centre = (p + z2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def mcnemar_exact(a_correct: Sequence[bool], b_correct: Sequence[bool]) -> dict:
    """Paired exact McNemar test (two-sided exact binomial on the discordant pairs).

    `a_only` = A correct & B wrong, `b_only` = B correct & A wrong;
    `p = min(1, 2 * P[X <= min(a_only, b_only)])` with `X ~ Bin(a_only + b_only, 0.5)`; no discordant pairs -> 1.0.
    """
    _check_same_length(a_correct, b_correct, "mcnemar_exact")
    a_only = sum(1 for a, b in zip(a_correct, b_correct, strict=True) if bool(a) and not bool(b))
    b_only = sum(1 for a, b in zip(a_correct, b_correct, strict=True) if bool(b) and not bool(a))
    n = a_only + b_only
    if n == 0:
        p_value = 1.0
    else:
        tail = sum(math.comb(n, i) for i in range(min(a_only, b_only) + 1))
        p_value = min(1.0, 2 * tail / 2**n)  # exact big-int arithmetic, one rounding
    return {"b_only": int(b_only), "a_only": int(a_only), "p_value": float(p_value)}


def latency_summary(ms: Sequence[float]) -> dict:
    """`{"n","mean","p50","p95","max"}` in milliseconds (numpy linear percentiles); zeros for no samples."""
    values = np.asarray(list(ms), dtype=np.float64)
    if values.size == 0:
        return {"n": 0, "mean": 0.0, "p50": 0.0, "p95": 0.0, "max": 0.0}
    return {
        "n": int(values.size),
        "mean": float(values.mean()),
        "p50": float(np.percentile(values, 50)),
        "p95": float(np.percentile(values, 95)),
        "max": float(values.max()),
    }


def sample_examples(examples: Sequence, limit: int | None, seed: int) -> list:
    """Seeded subset of `limit` examples in their original order; all examples if `limit` is None or >= n."""
    items = list(examples)
    if limit is None or limit >= len(items):
        return items
    if limit < 0:
        raise ValueError("limit must be >= 0 or None.")
    chosen = sorted(random.Random(seed).sample(range(len(items)), limit))
    return [items[i] for i in chosen]


# ------------------------------------------------------------------------------------------------ MCQ evaluation
def _gold_label(ex: Any) -> str:
    return str(ex.answer_idx)


def _option_letters(ex: Any) -> str | None:
    """Option keys of `ex` in order, upper-cased (`(key, value)` pairs or `{"key", "value"}` dicts).

    `None` for an item without options (e.g. a PubMedQA yes/no/maybe item scored on its parsed label).
    """
    options = getattr(ex, "options", None)
    if options is None:
        return None
    keys = []
    for opt in options:
        key = opt["key"] if isinstance(opt, Mapping) else opt[0]
        keys.append(str(key).strip().upper())
    return "".join(keys)


def _normalise_pred(pred: Any, allowed: str | None) -> str | None:
    """The predicted letter if it is in `allowed`, else `None` (a parse failure).

    `allowed=None` (item without options): the prediction is kept as given (the caller's parser is strict).
    """
    if _is_failure(pred):
        return None
    if allowed is None:
        return str(pred).strip()
    letter = str(pred).strip().upper()
    return letter if len(letter) == 1 and letter in allowed else None


def evaluate_mcq(
    predict: Callable[[MedQAExample], tuple[Any, ...]],
    examples: Iterable[MedQAExample],
    *,
    letters: str | None = None,
) -> dict:
    """THE MCQ scorer: run `predict(ex)` over `examples` and score it strictly.

    `predict(ex)` returns `(letter or None, raw)` or `(letter or None, raw, PreparedPrompt)`. A prediction is a
    parse failure (wrong, stored as `pred: null`) when it is `None`, "UNKNOWN" or a letter outside the allowed
    set: `letters`, or per example the example's own option keys when `letters` is None (an item without
    `options`, e.g. PubMedQA, keeps its parsed label; `"letters"` is then null). The raw output is never
    searched for the gold text (no substring credit). `predict` raising `ContextOverflowError` counts as a
    `context_overflow` (wrong, `pred: null`, not a parse failure).

    Returns `{"n","accuracy","ci95":[lo,hi],"parse_failures","parse_failure_rate","letters","context_overflows",
    "latency_ms":{...},"predictions":[{"key","gold","pred","raw"}...]}` plus, when `predict` returned a
    `PreparedPrompt`, `"query_truncated"` (count), `"mean_passages_in_prompt"` and `"passages_dropped_total"`.
    """
    if letters is not None:
        letters = "".join(str(letters).split()).upper()
        if not letters:
            raise ValueError("letters must name at least one option letter.")
    predictions: list[dict] = []
    times: list[float] = []
    used: set[str] = set()
    failures = overflows = 0
    prepared_seen = False
    truncated = dropped = 0
    passages_in_prompt: list[int] = []
    for ex in examples:
        allowed = letters if letters is not None else _option_letters(ex)
        used.update(allowed or "")
        start = time.perf_counter()
        try:
            out = predict(ex)
        except ContextOverflowError as exc:
            times.append((time.perf_counter() - start) * 1000.0)
            overflows += 1
            logger.debug("Context overflow for %s: %s", ex.key, exc)
            predictions.append({"key": ex.key, "gold": _gold_label(ex), "pred": None, "raw": ""})
            continue
        times.append((time.perf_counter() - start) * 1000.0)
        if len(out) not in (2, 3):
            raise ValueError(f"predict() must return 2 or 3 values, got {len(out)}.")
        pred, raw = out[0], out[1]
        if len(out) == 3 and out[2] is not None:
            prepared = out[2]
            prepared_seen = True
            truncated += int(bool(prepared.query_truncated))
            dropped += int(prepared.passages_dropped)
            passages_in_prompt.append(len(prepared.passages))
        letter = _normalise_pred(pred, allowed)
        failures += int(letter is None)
        predictions.append({"key": ex.key, "gold": _gold_label(ex), "pred": letter, "raw": str(raw)})
    n = len(predictions)
    correct = sum(1 for p in predictions if p["pred"] is not None and p["pred"] == p["gold"])
    lo, hi = wilson_interval(correct, n)
    result: dict[str, Any] = {
        "n": n,
        "accuracy": float(correct / n) if n else 0.0,
        "ci95": [lo, hi],
        "parse_failures": failures,
        "parse_failure_rate": float(failures / n) if n else 0.0,
        "letters": letters if letters is not None else ("".join(sorted(used)) or None),
        "context_overflows": overflows,
        "latency_ms": latency_summary(times),
    }
    if prepared_seen:
        result["query_truncated"] = truncated
        result["mean_passages_in_prompt"] = float(np.mean(passages_in_prompt)) if passages_in_prompt else 0.0
        result["passages_dropped_total"] = dropped
    result["predictions"] = predictions
    return result


def holm_adjust(p_values: Sequence[float]) -> list[float]:
    """Holm-Bonferroni step-down adjusted p-values, in the input order (monotone, capped at 1.0).

    Sorted ascending `p_(1) <= ... <= p_(m)`: `adj_(i) = max_{j <= i} min(1, (m - j + 1) * p_(j))`.
    """
    ps = [float(p) for p in p_values]
    if any(not 0.0 <= p <= 1.0 or math.isnan(p) for p in ps):
        raise ValueError(f"p-values must be in [0, 1], got {ps}.")
    m = len(ps)
    order = sorted(range(m), key=lambda i: (ps[i], i))
    adjusted = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * ps[i]))
        adjusted[i] = running
    return adjusted


def _correct_vector(result: Mapping) -> list[bool]:
    return [p["pred"] is not None and p["pred"] == p["gold"] for p in result["predictions"]]


def gold_in_passages(answer: str, passages: Sequence[str]) -> bool:
    """True if `answer` occurs case-insensitively as a whole word/phrase in any of `passages`."""
    answer = answer.strip()
    if not answer:
        return False
    rx = re.compile(r"(?<!\w)" + re.escape(answer) + r"(?!\w)", re.IGNORECASE)
    return any(rx.search(p) for p in passages)


def _validate_configs(configs: Sequence[Mapping], pipeline: Any) -> list[dict]:
    out: list[dict] = []
    seen: set[str] = set()
    for cfg in configs:
        missing = [k for k in ("name", "top_k", "mode") if k not in cfg]
        if missing:
            raise ValueError(f"Evaluation config {dict(cfg)!r} is missing {missing}.")
        name = str(cfg["name"])
        if name in seen:
            raise ValueError(f"Duplicate evaluation config name {name!r}.")
        seen.add(name)
        top_k = int(cfg["top_k"])
        if top_k < 1:
            raise ValueError(f"Config {name!r}: top_k must be >= 1.")
        mode = str(cfg["mode"])
        if mode not in RETRIEVAL_MODES:
            raise ValueError(f"Config {name!r}: mode must be one of {RETRIEVAL_MODES}, got {mode!r}.")
        use_reranker = bool(cfg.get("use_reranker", False))
        if use_reranker and getattr(pipeline, "reranker", None) is None:
            raise ValueError(f"Config {name!r} asks for re-ranking but the pipeline has no reranker.")
        out.append({"name": name, "top_k": top_k, "mode": mode, "use_reranker": use_reranker})
    return out


def leakage_guard(
    corpus_examples: Sequence[MedQAExample],
    corpus_documents: Sequence[str],
    eval_examples: Sequence[MedQAExample],
    *,
    example_documents: Sequence[int | None] | None = None,
    corpus_name: str = "corpus",
    eval_name: str = "eval",
) -> tuple[list[str], dict]:
    """The leakage guard run before every scored MCQ evaluation (context/04 §2.2).

    1. exact: `data.assert_disjoint(corpus_examples, eval_examples)` raises `LeakageError` (no bypass);
    2. rule Q: documents whose source example is a question near-duplicate of an eval question are removed.
       `example_documents[d]` is the index into `corpus_examples` of document `d`'s source question (`None` =
       no source). Default: document `i` <-> example `i` when the lengths match; otherwise no question-level
       step runs and `"question_level"` is false;
    3. rule P on the remaining documents (removed).

    The eval set is never altered. Returns `(kept documents in order, leakage_check)` with leakage_check =
    `{"corpus_questions","corpus_documents","eval_questions","overlap": 0,"question_level",
    "near_dup_questions_removed","near_duplicates_removed","near_dup_rule"}`.
    """
    corpus_examples = list(corpus_examples)
    documents = [str(d) for d in corpus_documents]
    eval_examples = list(eval_examples)
    assert_disjoint(corpus_examples, eval_examples, corpus_name=corpus_name, eval_name=eval_name)

    if example_documents is None:
        sources: list[int | None] | None = (
            list(range(len(documents))) if len(documents) == len(corpus_examples) else None
        )
    else:
        sources = list(example_documents)
        if len(sources) != len(documents):
            raise ValueError(
                f"example_documents has {len(sources)} entries for {len(documents)} {corpus_name} documents."
            )
        bad = [s for s in sources if s is not None and not 0 <= int(s) < len(corpus_examples)]
        if bad:
            raise ValueError(f"example_documents points outside {corpus_name} examples: {bad[:3]}.")

    index = NearDupIndex(eval_examples)
    removed_q = 0
    if sources is not None:
        leaked = {h.index for h in index.question_hits(corpus_examples)}
        kept_q = [d for d, src in zip(documents, sources, strict=True) if src is None or int(src) not in leaked]
        removed_q = len(documents) - len(kept_q)
    else:
        kept_q = documents
    passage_leaks = {h.index for h in index.passage_hits(kept_q)}
    kept = [d for i, d in enumerate(kept_q) if i not in passage_leaks]
    if removed_q or passage_leaks:
        logger.warning(
            "Leakage guard: removed %d %s document(s) by source question (rule Q) and %d by text (rule P) "
            "that near-duplicate %s questions.",
            removed_q,
            corpus_name,
            len(passage_leaks),
            eval_name,
        )
    check = {
        "corpus_questions": len({ex.key for ex in corpus_examples}),
        "corpus_documents": len(documents),
        "eval_questions": len({ex.key for ex in eval_examples}),
        "overlap": 0,
        "question_level": sources is not None,
        "near_dup_questions_removed": removed_q,
        "near_duplicates_removed": len(passage_leaks),
        "near_dup_rule": dict(NEAR_DUP_RULE),
    }
    return kept, check


def _case_memory_with_sources(examples: Sequence[MedQAExample]) -> tuple[list[str], list[int]]:
    """`data.build_case_memory(examples)` plus, per passage, the index of its source example (first occurrence)."""
    seen: set[str] = set()
    documents: list[str] = []
    sources: list[int] = []
    for i, ex in enumerate(examples):
        if ex.key in seen:
            continue
        seen.add(ex.key)
        documents.append(case_memory_passage(ex))
        sources.append(i)
    return documents, sources


def _majority_letter(examples: Sequence[MedQAExample]) -> dict:
    counts = Counter(ex.answer_idx for ex in examples)
    if not counts:
        return {"letter": None, "accuracy": 0.0}
    letter, count = min(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    return {"letter": letter, "accuracy": float(count / len(examples))}


def evaluate_medqa_rag(
    pipeline: Any,
    eval_examples: Sequence[MedQAExample],
    corpus_examples: Sequence[MedQAExample],
    configs: Sequence[dict],
    *,
    index_dir: str | Path | None = None,
    include_closed_book: bool = True,
    progress: Callable[[int, int], None] | None = None,
) -> dict:
    """End-to-end MedQA RAG evaluation over a case-memory corpus, with a closed-book baseline.

    Order: `leakage_guard` on the case memory of `corpus_examples` (exact check raises `LeakageError`; rule Q /
    rule P documents removed and counted), then the FILTERED case memory is indexed (`progress` is passed to
    `index_corpus`). For each config `{"name","top_k","mode","use_reranker"}` every question is retrieved with
    its stem (`ex.question`) as the query and answered by `pipeline.answer_mcq_with(pipeline.generator, ...)`
    (greedy, strict parsing; the packing statistics come from the identical `pipeline.prepare_prompt(kind="mcq")`).
    `gold_in_context_rate` is the share of questions whose gold answer string occurs (case-insensitive, whole
    word) in the retrieved passages (before budget fitting); descriptive only. The closed-book run answers with
    no passages; each config is compared with it by `mcnemar_exact` (A = config, B = closed book), with
    Holm-adjusted p-values over all comparisons (`p_value_holm`).

    Returns the context/03 §6 payload minus the caller's run fields (`eval_split`, `corpus_split`, `seed`,
    `limit`): `{"n","leakage_check","chance_accuracy","majority_letter","closed_book","configs",
    "paired_vs_closed_book"}`. Per-question `predictions` stay in each result; `write_results` moves them to the
    sibling `.predictions.jsonl`. Raises `ValueError` for an invalid config (e.g. a reranker config without a
    reranker) and `GeneratorUnavailableError` when the pipeline has no generator.
    """
    from harness_lm.errors import GeneratorUnavailableError
    from harness_lm.pipeline import answer_mcq_with

    eval_examples = list(eval_examples)
    corpus_examples = list(corpus_examples)
    documents, sources = _case_memory_with_sources(corpus_examples)
    kept, leakage_check = leakage_guard(
        corpus_examples, documents, eval_examples, example_documents=sources, corpus_name="corpus", eval_name="eval"
    )
    checked = _validate_configs(configs, pipeline)
    generator = getattr(pipeline, "generator", None)
    if generator is None:
        raise GeneratorUnavailableError("evaluate_medqa_rag needs a generator; none is loaded.", component="evaluation")
    if not kept:
        raise ValueError("The case-memory corpus is empty after the leakage guard; nothing to index.")
    settings = pipeline.generation_settings

    pipeline.index_corpus(kept, index_dir=index_dir, progress=progress)

    n = len(eval_examples)
    payload: dict[str, Any] = {
        "n": n,
        "leakage_check": leakage_check,
        "chance_accuracy": float(np.mean([1.0 / len(ex.options) for ex in eval_examples])) if n else 0.0,
        "majority_letter": _majority_letter(eval_examples),
    }

    if include_closed_book:
        logger.info("Closed-book run over %d questions.", n)
        payload["closed_book"] = evaluate_mcq(
            lambda ex: answer_mcq_with(generator, ex.question, ex.options, (), settings=settings), eval_examples
        )

    results: dict[str, dict] = {}
    for cfg in checked:
        hits: list[bool] = []

        def predict(ex: MedQAExample, cfg: dict = cfg, hits: list[bool] = hits) -> tuple[Any, ...]:
            retrieved = pipeline.retrieve(
                ex.question, top_k=cfg["top_k"], mode=cfg["mode"], use_reranker=cfg["use_reranker"]
            )
            passages = [str(r["text"]) for r in retrieved]
            hits.append(gold_in_passages(ex.answer, passages))
            prepared = pipeline.prepare_prompt(
                ex.question, passages, kind="mcq", options=ex.options, generator=generator, settings=settings
            )
            pred, raw = answer_mcq_with(generator, ex.question, ex.options, passages, settings=settings)
            return pred, raw, prepared

        logger.info("Config %s over %d questions.", cfg["name"], n)
        res = evaluate_mcq(predict, eval_examples)
        predictions = res.pop("predictions")
        results[cfg["name"]] = {
            "top_k": cfg["top_k"],
            "mode": cfg["mode"],
            "use_reranker": cfg["use_reranker"],
            **res,
            "gold_in_context_rate": float(sum(hits) / len(hits)) if hits else 0.0,
            "predictions": predictions,
        }
    payload["configs"] = results

    if include_closed_book:
        closed = _correct_vector(payload["closed_book"])
        paired = {name: mcnemar_exact(_correct_vector(res), closed) for name, res in results.items()}
        names = list(paired)
        for name, p_holm in zip(names, holm_adjust([paired[k]["p_value"] for k in names]), strict=True):
            paired[name]["p_value_holm"] = p_holm
        payload["paired_vs_closed_book"] = paired
    return payload


# ------------------------------------------------------------------------------------------------ answer ranking
def _unit_rows(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2:
        raise ValueError(f"encode() must return a 2-D array, got shape {x.shape}.")
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return np.ascontiguousarray(x / norms)


def evaluate_answer_ranking(
    encode: Callable[[Sequence[str]], np.ndarray],
    examples: Sequence[MedQAExample],
    candidate_pool: Sequence[str],
    k: int = 10,
) -> dict:
    """MedQA answer-string ranking (not passage retrieval).

    Each question is scored (cosine) against every string of the fixed `candidate_pool` (deduplicated, encoded
    once); the relevant candidate is the question's own gold answer string, which must be in the pool
    (`ValueError` otherwise). `option_accuracy` is the share of questions whose gold option scores highest among
    that question's own options (first maximum wins). Returns `{"n", f"mrr_at_{k}", f"recall_at_{k}",
    "option_accuracy"}` (the contract keys `mrr_at_10` / `recall_at_10` for the default `k=10`).
    """
    if k < 1:
        raise ValueError("k must be >= 1.")
    examples = list(examples)
    pool = list(dict.fromkeys(str(c) for c in candidate_pool))
    if not pool:
        raise ValueError("candidate_pool is empty.")
    pool_index = {text: i for i, text in enumerate(pool)}
    missing = [ex.answer for ex in examples if ex.answer not in pool_index]
    if missing:
        raise ValueError(f"{len(missing)} gold answer(s) are not in the candidate pool, e.g. {missing[0]!r}.")
    mrr_key, recall_key = f"mrr_at_{k}", f"recall_at_{k}"
    if not examples:
        return {"n": 0, mrr_key: 0.0, recall_key: 0.0, "option_accuracy": 0.0}

    pool_vecs = _unit_rows(encode(pool))
    if pool_vecs.shape[0] != len(pool):
        raise ValueError("encode() returned a different number of rows than texts.")
    query_vecs = _unit_rows(encode([ex.question for ex in examples]))

    # option texts not already in the pool are encoded once, separately
    extra = list(dict.fromkeys(v for ex in examples for _, v in ex.options if v not in pool_index))
    option_index = dict(pool_index)
    option_vecs = pool_vecs
    if extra:
        option_vecs = np.vstack([pool_vecs, _unit_rows(encode(extra))])
        option_index.update({text: len(pool) + i for i, text in enumerate(extra)})

    rankings: list[list[int]] = []
    relevants: list[set[int]] = []
    option_correct = 0
    chunk = 256
    for start in range(0, len(examples), chunk):
        q = query_vecs[start : start + chunk]
        scores = q @ pool_vecs.T
        top = np.argsort(-scores, axis=1, kind="stable")[:, :k]
        for row, ex in enumerate(examples[start : start + chunk]):
            rankings.append(top[row].tolist())
            relevants.append({pool_index[ex.answer]})
            opt_rows = [option_index[v] for _, v in ex.options]
            opt_scores = option_vecs[opt_rows] @ q[row]
            best_key = ex.options[int(np.argmax(opt_scores))][0]
            option_correct += int(best_key == ex.answer_idx)

    return {
        "n": len(examples),
        mrr_key: mrr_at_k(rankings, relevants, k),
        recall_key: recall_at_k(rankings, relevants, k),
        "option_accuracy": float(option_correct / len(examples)),
    }


# ------------------------------------------------------------------------------------------------ provenance
def _package_version(dists: Sequence[str]) -> str | None:
    from importlib import metadata

    for dist in dists:
        try:
            return metadata.version(dist)
        except metadata.PackageNotFoundError:
            continue
    return None


def _git_commit(root: Path) -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=str(root), capture_output=True, text=True, timeout=10, check=True
        )
    except (OSError, subprocess.SubprocessError):
        return None
    sha = out.stdout.strip()
    return sha or None


def _encoder_info(encoder: Any) -> dict:
    if isinstance(encoder, Mapping):
        return dict(encoder)
    from harness_lm.onnx_utils import file_sha256

    onnx_path = getattr(encoder, "onnx_path", None)
    key = getattr(encoder, "key", None)
    if key is None and onnx_path is not None:
        resolved = Path(onnx_path).resolve()
        key = next((v.key for v in student_variants() if v.onnx_path.resolve() == resolved), None)
    sha = None
    if onnx_path is not None and Path(onnx_path).is_file():
        sha = file_sha256(onnx_path, prefix=16)
    return {"key": key, "onnx_sha256": sha, "max_length": getattr(encoder, "max_length", None)}


def _generator_info(settings: GenerationSettings) -> dict:
    """`{"model","model_id","gguf_sha256","template","n_ctx","n_threads","seed"}` (context/03 §6)."""
    from harness_lm.onnx_utils import file_sha256

    path = settings.resolved_model_path()
    return {
        "model": path.name,
        "model_id": _GGUF_MODEL_IDS.get(path.name),
        "gguf_sha256": file_sha256(path, prefix=16) if path.is_file() else None,
        "template": settings.template,
        "n_ctx": int(settings.n_ctx),
        "n_threads": int(settings.n_threads),
        "seed": int(settings.seed),
    }


def build_provenance(
    command: str | Sequence[str],
    encoder: Any = None,
    generator_settings: GenerationSettings | Mapping[str, GenerationSettings] | None = None,
) -> dict:
    """Provenance block of the results envelope (context/03 §5).

    `command`: the command line (string or argv list). `encoder`: an `OnnxEncoder`, a `StudentVariant`, a
    ready dict, or a list of those (one per evaluated encoder) -> `{"key","onnx_sha256","max_length"}` (list).
    `generator_settings` -> `{"model","model_id","gguf_sha256","template","n_ctx","n_threads","seed"}`; a mapping
    `{model_id: settings}` (several evaluated models) -> a dict of those keyed by model id. Package versions come from
    `importlib.metadata` (missing -> null); `git_commit` from `git rev-parse HEAD` (failure -> null).
    """
    if not isinstance(command, str):
        command = " ".join(str(c) for c in command)
    if encoder is None:
        encoder_info: Any = None
    elif isinstance(encoder, (list, tuple)):
        encoder_info = [_encoder_info(e) for e in encoder]
    else:
        encoder_info = _encoder_info(encoder)
    generator_info: Any = None
    if isinstance(generator_settings, Mapping):  # several models (clinical eval): keyed by model id
        generator_info = {str(k): _generator_info(v) for k, v in generator_settings.items()}
    elif generator_settings is not None:
        generator_info = _generator_info(generator_settings)
    return {
        "command": command,
        "git_commit": _git_commit(Paths().root),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "encoder": encoder_info,
        "generator": generator_info,
        "packages": {name: _package_version(dists) for name, dists in _PACKAGE_DISTS.items()},
    }


# ------------------------------------------------------------------------------------------------ results writer
def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (set, frozenset)):
        return sorted(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serialisable.")


def _split_predictions(obj: Any, name: str | None, rows: list[dict]) -> Any:
    """Copy of `obj` without any `"predictions"` list; the removed rows are appended to `rows` with a config name."""
    if isinstance(obj, Mapping):
        out: dict = {}
        for key, value in obj.items():
            if key == "predictions" and isinstance(value, list):
                for pred in value:
                    rows.append({"config": name, **dict(pred)})
                continue
            out[key] = _split_predictions(value, str(key), rows)
        return out
    if isinstance(obj, list):
        return [_split_predictions(v, name, rows) for v in obj]
    return obj


def predictions_path(path: str | Path) -> Path:
    """Sibling predictions file of a results JSON: `<dir>/<stem>.predictions.jsonl`."""
    p = Path(path)
    return p.with_name(f"{p.stem}.predictions.jsonl")


def write_results(path: str | Path, payload: dict, provenance: dict) -> Path:
    """Atomically write `{"schema","created_utc","provenance", **payload}` as JSON to `path`.

    Every `"predictions"` list inside `payload` is removed from the summary and written (atomically) to
    `<stem>.predictions.jsonl` next to it, one row per prediction with a `"config"` field naming the result it
    came from (the key of the dict that held it, e.g. `"hybrid_top3"` / `"closed_book"`; `null` at top level).
    Raises `ValueError` if `payload` uses an envelope key.
    """
    clash = [k for k in _ENVELOPE_KEYS if k in payload]
    if clash:
        raise ValueError(f"payload must not contain envelope keys {clash}.")
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    summary = _split_predictions(payload, None, rows)
    document = {
        "schema": RESULTS_SCHEMA,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "provenance": dict(provenance),
        **summary,
    }
    text = json.dumps(document, indent=2, ensure_ascii=False, default=_json_default, allow_nan=False) + "\n"
    pred_path = predictions_path(out_path)
    if rows:
        write_jsonl(pred_path, json.loads(json.dumps(rows, default=_json_default)))
    else:  # never leave predictions of an older run next to a new summary
        pred_path.unlink(missing_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{out_path.name}.", suffix=".tmp", dir=str(out_path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
        os.replace(tmp, out_path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    logger.info("Wrote %s%s.", out_path, f" (+ {len(rows)} predictions)" if rows else "")
    return out_path


__all__ = [
    "RESULTS_SCHEMA",
    "accuracy",
    "build_provenance",
    "encoder_trained_on_split",
    "evaluate_answer_ranking",
    "evaluate_mcq",
    "evaluate_medqa_rag",
    "gold_in_passages",
    "holm_adjust",
    "latency_summary",
    "leakage_guard",
    "mcnemar_exact",
    "mrr_at_k",
    "predictions_path",
    "recall_at_k",
    "reciprocal_rank",
    "sample_examples",
    "wilson_interval",
    "write_results",
]
