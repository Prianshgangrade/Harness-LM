"""Evaluation metrics, MedQA RAG / answer-ranking evaluation and the results writer (context/02 §9).

Everything here is numpy + stdlib (no sklearn). The rules it implements:

* accuracy is always reported with n, a Wilson 95% interval and the parse-failure rate (context/04 §8);
* config comparisons use the paired exact McNemar test;
* every scored RAG evaluation calls `data.assert_disjoint(corpus, eval)` before anything else (04 §2);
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

from harness_lm.config import RETRIEVAL_MODES, GenerationSettings, Paths, student_variants
from harness_lm.data import MedQAExample, assert_disjoint, build_case_memory, write_jsonl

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


def evaluate_mcq(predict: Callable[[MedQAExample], tuple[str | None, str]], examples: Iterable[MedQAExample]) -> dict:
    """Run `predict(ex) -> (letter or None, raw)` over `examples` and score it.

    Returns `{"n","accuracy","ci95":[lo,hi],"parse_failures","parse_failure_rate","latency_ms":{...},
    "predictions":[{"key","gold","pred","raw"}...]}`. A `None` / "UNKNOWN" prediction is a parse failure and
    counts as wrong (it is stored as `pred: null`).
    """
    predictions: list[dict] = []
    times: list[float] = []
    for ex in examples:
        start = time.perf_counter()
        pred, raw = predict(ex)
        times.append((time.perf_counter() - start) * 1000.0)
        predictions.append(
            {"key": ex.key, "gold": _gold_label(ex), "pred": None if _is_failure(pred) else pred, "raw": str(raw)}
        )
    n = len(predictions)
    golds = [p["gold"] for p in predictions]
    preds = [p["pred"] for p in predictions]
    acc = accuracy(golds, preds)
    correct = sum(1 for g, p in zip(golds, preds, strict=True) if p is not None and p == g)
    failures = sum(1 for p in preds if p is None)
    lo, hi = wilson_interval(correct, n)
    return {
        "n": n,
        "accuracy": acc,
        "ci95": [lo, hi],
        "parse_failures": failures,
        "parse_failure_rate": float(failures / n) if n else 0.0,
        "latency_ms": latency_summary(times),
        "predictions": predictions,
    }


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


def evaluate_medqa_rag(
    pipeline: Any,
    eval_examples: Sequence[MedQAExample],
    corpus_examples: Sequence[MedQAExample],
    configs: Sequence[dict],
    *,
    index_dir: str | Path | None = None,
    include_closed_book: bool = True,
) -> dict:
    """End-to-end MedQA RAG evaluation over a case-memory corpus, with a closed-book baseline.

    Order: `data.assert_disjoint(corpus, eval)` first (raises `LeakageError`, no bypass); then the corpus
    `build_case_memory(corpus_examples)` is indexed; then for each config `{"name","top_k","mode","use_reranker"}`
    every question is retrieved and answered with `pipeline.answer_mcq(question, options, passages)`.
    `gold_in_context_rate` is the share of questions whose gold answer string occurs (case-insensitive, whole
    word) in the retrieved passages handed to `answer_mcq` (before its token-budget fitting). The closed-book run
    calls `answer_mcq(..., passages=())`; each config is compared with it by `mcnemar_exact` (A = config,
    B = closed book).

    Returns the context/03 §5 payload minus the caller's run fields (`eval_split`, `corpus_split`, `seed`,
    `limit`): `{"n","leakage_check","chance_accuracy","majority_letter","closed_book","configs",
    "paired_vs_closed_book"}`. Per-question `predictions` stay in each result; `write_results` moves them to the
    sibling `.predictions.jsonl`.
    """
    eval_examples = list(eval_examples)
    corpus_examples = list(corpus_examples)
    assert_disjoint(corpus_examples, eval_examples, corpus_name="corpus", eval_name="eval")
    leakage_check = {
        "corpus_questions": len({ex.key for ex in corpus_examples}),
        "eval_questions": len({ex.key for ex in eval_examples}),
        "overlap": 0,
    }
    checked = _validate_configs(configs, pipeline)
    if getattr(pipeline, "generator", None) is None:
        from harness_lm.generation import GeneratorUnavailableError

        raise GeneratorUnavailableError("evaluate_medqa_rag needs a generator (Phi-2); none is loaded.")

    pipeline.index_corpus(build_case_memory(corpus_examples), index_dir=index_dir)

    n = len(eval_examples)
    chance = float(np.mean([1.0 / len(ex.options) for ex in eval_examples])) if n else 0.0
    gold_counts = Counter(ex.answer_idx for ex in eval_examples)
    if gold_counts:
        letter, count = min(gold_counts.items(), key=lambda kv: (-kv[1], kv[0]))
        majority = {"letter": letter, "accuracy": float(count / n)}
    else:
        majority = {"letter": None, "accuracy": 0.0}

    payload: dict[str, Any] = {
        "n": n,
        "leakage_check": leakage_check,
        "chance_accuracy": chance,
        "majority_letter": majority,
    }

    if include_closed_book:
        logger.info("Closed-book run over %d questions.", n)
        payload["closed_book"] = evaluate_mcq(
            lambda ex: pipeline.answer_mcq(ex.question, ex.options, ()), eval_examples
        )

    results: dict[str, dict] = {}
    for cfg in checked:
        hits: list[bool] = []

        def predict(ex: MedQAExample, cfg: dict = cfg, hits: list[bool] = hits) -> tuple[str | None, str]:
            retrieved = pipeline.retrieve(
                ex.question, top_k=cfg["top_k"], mode=cfg["mode"], use_reranker=cfg["use_reranker"]
            )
            passages = [str(r["text"]) for r in retrieved]
            hits.append(gold_in_passages(ex.answer, passages))
            return pipeline.answer_mcq(ex.question, ex.options, passages)

        logger.info("Config %s over %d questions.", cfg["name"], n)
        res = evaluate_mcq(predict, eval_examples)
        results[cfg["name"]] = {
            "top_k": cfg["top_k"],
            "mode": cfg["mode"],
            "use_reranker": cfg["use_reranker"],
            **res,
            "gold_in_context_rate": float(sum(hits) / len(hits)) if hits else 0.0,
        }
    payload["configs"] = results

    if include_closed_book:
        closed = _correct_vector(payload["closed_book"])
        payload["paired_vs_closed_book"] = {
            name: mcnemar_exact(_correct_vector(res), closed) for name, res in results.items()
        }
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


def build_provenance(
    command: str | Sequence[str],
    encoder: Any = None,
    generator_settings: GenerationSettings | None = None,
) -> dict:
    """Provenance block of the results envelope (context/03 §5).

    `command`: the command line (string or argv list). `encoder`: an `OnnxEncoder`, a `StudentVariant`, a
    ready dict, or a list of those (one per evaluated encoder) -> `{"key","onnx_sha256","max_length"}` (list).
    `generator_settings` -> `{"model","n_ctx","n_threads","seed"}`. Package versions come from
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
    generator_info = None
    if generator_settings is not None:
        generator_info = {
            "model": generator_settings.resolved_model_path().name,
            "n_ctx": int(generator_settings.n_ctx),
            "n_threads": int(generator_settings.n_threads),
            "seed": int(generator_settings.seed),
        }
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
    "latency_summary",
    "mcnemar_exact",
    "mrr_at_k",
    "predictions_path",
    "recall_at_k",
    "reciprocal_rank",
    "sample_examples",
    "wilson_interval",
    "write_results",
]
