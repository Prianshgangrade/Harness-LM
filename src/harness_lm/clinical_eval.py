"""Clinical RAG evaluation on MedMCQA validation (context/02 §19b, decision D25).

Pre-registered, one-factor configurations (`CLINICAL_CONFIGS`) are scored on a seeded sample of MedMCQA
`validation` (single-answer, 4 options A-D) through the shared evaluation machinery:

* every MCQ is answered by `pipeline.answer_mcq_with` (greedy, strict letter parsing) and scored by
  `evaluation.evaluate_mcq` (parse failure = wrong; `ContextOverflowError` counted as `context_overflows`);
* every retrieval config runs `evaluation.leakage_guard` on its corpus (loaded with its source examples) BEFORE
  scoring: an exact overlap raises `LeakageError`; rule-Q / rule-P near-duplicates are removed and counted; the
  pipeline indexes only the kept documents and the retrieval query is the question stem;
* each config is compared with its declared baseline by the paired exact McNemar test, reported with raw and
  Holm-adjusted p-values over all comparisons of the run (context/04 §11);
* a config whose model, corpus, encoder or reranker is unavailable is recorded as `{"skipped": reason}`, never
  silently dropped; engines and the pipelines handed in by `pipeline_for` are never mutated (indexing happens on a
  shallow copy).

The per-config packing statistics come from `pipeline.pack_prompt(kind="mcq")`, the same call `answer_mcq_with`
makes internally.
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from harness_lm import data
from harness_lm.config import RETRIEVAL_MODES, GenerationSettings, Paths
from harness_lm.data import DataError
from harness_lm.errors import AssetError, CorpusUnavailableError, GeneratorUnavailableError
from harness_lm.evaluation import (
    _majority_letter,
    evaluate_mcq,
    gold_in_passages,
    holm_adjust,
    leakage_guard,
    mcnemar_exact,
)
from harness_lm.pipeline import answer_mcq_with, pack_prompt

__all__ = [
    "CLINICAL_CONFIGS",
    "CLINICAL_LETTERS",
    "DEFAULT_CLINICAL_LIMIT",
    "FACTOR_FIELDS",
    "FACTORS",
    "evaluate_clinical_rag",
    "factor_detail",
    "knowledge_build_info",
    "load_medmcqa_validation",
    "select_configs",
]

logger = logging.getLogger(__name__)

CLINICAL_LETTERS = "ABCD"
DEFAULT_CLINICAL_LIMIT = 500
_ENCODER = "medqa_ft"  # pre-registered (04 §1): fixed here, never chosen on validation results
_TOP_K = 3
_MODE = "hybrid"

FACTORS = ("retrieval", "corpus", "rerank", "model")
# The config fields a factor may change relative to its baseline (everything else must be equal).
FACTOR_FIELDS: dict[str, frozenset[str]] = {
    "retrieval": frozenset({"corpus", "encoder", "top_k", "mode"}),
    "corpus": frozenset({"corpus"}),
    "rerank": frozenset({"use_reranker"}),
    "model": frozenset({"model"}),
}
COMPARED_FIELDS = ("model", "corpus", "encoder", "use_reranker", "top_k", "mode")


def _closed(name: str, model: str, baseline: str | None, factor: str | None) -> dict:
    return {
        "name": name,
        "model": model,
        "corpus": None,
        "encoder": None,
        "use_reranker": False,
        "top_k": 0,
        "mode": None,
        "baseline": baseline,
        "factor": factor,
    }


def _retrieval(name: str, model: str, corpus: str, baseline: str, factor: str, *, rerank: bool = False) -> dict:
    return {
        "name": name,
        "model": model,
        "corpus": corpus,
        "encoder": _ENCODER,
        "use_reranker": rerank,
        "top_k": _TOP_K,
        "mode": _MODE,
        "baseline": baseline,
        "factor": factor,
    }


CLINICAL_CONFIGS: tuple[dict, ...] = (
    _closed("phi2_closed", "phi2", None, None),
    _retrieval("phi2_med_knowledge", "phi2", "med-knowledge", "phi2_closed", "retrieval"),
    _retrieval("phi2_medqa_memory", "phi2", "medqa-memory", "phi2_med_knowledge", "corpus"),
    _retrieval("phi2_med_knowledge_rerank", "phi2", "med-knowledge", "phi2_med_knowledge", "rerank", rerank=True),
    _closed("qwen_med_closed", "qwen_med", "phi2_closed", "model"),
    _retrieval("qwen_med_med_knowledge", "qwen_med", "med-knowledge", "qwen_med_closed", "retrieval"),
)

# What makes a model/corpus/encoder "unavailable" (recorded as skipped). LeakageError and DataError propagate.
_UNAVAILABLE = (AssetError, CorpusUnavailableError, GeneratorUnavailableError, FileNotFoundError)


# ------------------------------------------------------------------------------------------------ eval set
def load_medmcqa_validation(paths: Paths | None = None) -> tuple[list[data.MedQAExample], dict]:
    """MedMCQA validation rows eligible for the clinical eval, plus the population counts.

    Reads `Paths.medmcqa_split("validation")` (written by `build_medical_datasets.py`; never downloads). Eligible =
    `choice_type` absent or "single", a valid MedQA-schema row (`data.parse_medqa_row`) with exactly the 4 option
    keys A-D and 4 distinct non-empty option texts. Returns `(examples in file order, {"validation_rows",
    "eligible_single_4opt"})`. A missing file raises `CorpusUnavailableError` naming the build command.
    """
    paths = paths or Paths()
    path = paths.medmcqa_split("validation")
    if not path.is_file():
        raise CorpusUnavailableError(
            f"MedMCQA validation split not found ({paths.relative(path)}). "
            "Build it with `python scripts/build_medical_datasets.py`.",
            component="clinical_eval",
            details={"path": paths.relative(path)},
        )
    rows = data.read_jsonl(path)
    examples: list[data.MedQAExample] = []
    for line, row in enumerate(rows, start=1):
        choice_type = str(row.get("choice_type", "single") or "single").strip().lower()
        if choice_type != "single":
            continue
        try:
            ex = data.parse_medqa_row(row, where=f"{paths.relative(path)}:{line}")
        except DataError as exc:
            logger.warning("Skipping invalid MedMCQA validation row: %s", exc)
            continue
        keys = "".join(k for k, _ in ex.options)
        texts = {" ".join(v.casefold().split()) for _, v in ex.options}
        if keys != CLINICAL_LETTERS or len(texts) != 4 or "" in texts:
            continue
        examples.append(ex)
    return examples, {"validation_rows": len(rows), "eligible_single_4opt": len(examples)}


def select_configs(spec: str = "all", configs: Sequence[Mapping] = CLINICAL_CONFIGS) -> list[dict]:
    """Configs named by `spec`: `all`, `phi2` (every config of model phi2) or a comma-separated list of names.

    Returned in `configs` order, as copies. Unknown names raise `ValueError` listing the known ones.
    """
    spec = str(spec).strip()
    if spec == "all":
        return [dict(c) for c in configs]
    if spec == "phi2":
        return [dict(c) for c in configs if c["model"] == "phi2"]
    wanted = [s.strip() for s in spec.split(",") if s.strip()]
    known = [str(c["name"]) for c in configs]
    unknown = [w for w in wanted if w not in known]
    if unknown or not wanted:
        raise ValueError(f"Unknown config(s) {unknown or [spec]}; expected all, phi2 or names from {known}.")
    return [dict(c) for c in configs if c["name"] in wanted]


def knowledge_build_info(paths: Paths | None = None) -> dict:
    """`{"manifest_sha256", "corpus_rows"}` of the med-knowledge build (nulls when the manifest is missing)."""
    paths = paths or Paths()
    manifest = paths.med_knowledge_manifest
    if not manifest.is_file():
        return {"manifest_sha256": None, "corpus_rows": None}
    raw = manifest.read_bytes()
    rows: int | None = None
    try:
        doc = json.loads(raw.decode("utf-8"))
        entry = doc.get("outputs", {}).get(paths.relative(paths.med_knowledge_corpus))
        if isinstance(entry, Mapping) and entry.get("rows") is not None:
            rows = int(entry["rows"])
        else:
            total = doc.get("counts", {}).get("corpus", {}).get("total")
            rows = int(total) if total is not None else None
    except (ValueError, AttributeError, TypeError):
        logger.warning("Knowledge build manifest %s is not valid JSON.", manifest)
    return {"manifest_sha256": hashlib.sha256(raw).hexdigest(), "corpus_rows": rows}


# ------------------------------------------------------------------------------------------------ helpers
def _validate(configs: Sequence[Mapping]) -> list[dict]:
    out: list[dict] = []
    seen: set[str] = set()
    for cfg in configs:
        missing = [k for k in (*COMPARED_FIELDS, "name", "baseline", "factor") if k not in cfg]
        if missing:
            raise ValueError(f"Clinical config {dict(cfg)!r} is missing {missing}.")
        c = dict(cfg)
        name = str(c["name"])
        if name in seen:
            raise ValueError(f"Duplicate clinical config name {name!r}.")
        seen.add(name)
        if c["corpus"] is None:
            if c["use_reranker"]:
                raise ValueError(f"Config {name!r}: a closed-book config cannot re-rank.")
        else:
            if int(c["top_k"]) < 1 or c["mode"] not in RETRIEVAL_MODES or not c["encoder"]:
                raise ValueError(f"Config {name!r}: retrieval needs an encoder, top_k >= 1 and a mode.")
        if (c["baseline"] is None) != (c["factor"] is None):
            raise ValueError(f"Config {name!r}: baseline and factor must be given together.")
        if c["factor"] is not None and c["factor"] not in FACTORS:
            raise ValueError(f"Config {name!r}: factor must be one of {FACTORS}.")
        out.append(c)
    return out


def _model_info(model: str, engine: Any, settings: GenerationSettings) -> dict:
    """The model "factor" in full: model id + the template / MCQ style / MCQ budget its prompts use (04 §11)."""
    return {
        "model": model,
        "template": str(getattr(engine, "template", None) or settings.template),
        "mcq_style": str(getattr(engine, "mcq_style", None) or settings.mcq_style),
        "mcq_max_tokens": int(getattr(engine, "mcq_max_tokens", None) or settings.mcq_max_tokens),
    }


def _model_str(info: Mapping) -> str:
    return f"{info['model']}, template {info['template']}, {info['mcq_style']}, {info['mcq_max_tokens']}"


def _context_str(cfg: Mapping) -> str:
    if cfg["corpus"] is None:
        return "closed-book"
    rerank = " + cross-encoder rerank" if cfg["use_reranker"] else ""
    return f"{cfg['corpus']} top-{cfg['top_k']}{rerank}"


def factor_detail(cfg: Mapping, base: Mapping, cfg_model: Mapping, base_model: Mapping) -> str:
    """Human-readable description of the one factor `cfg` changes relative to `base` (baseline -> config)."""
    factor = cfg["factor"]
    if factor == "model":
        return f"{_model_str(base_model)} -> {_model_str(cfg_model)} ({_context_str(cfg)})"
    if factor == "rerank":
        return (
            f"{cfg['corpus']} top-{cfg['top_k']} without -> with cross-encoder rerank "
            f"({_model_str(cfg_model)}, encoder {cfg['encoder']}, {cfg['mode']})"
        )
    return f"{_context_str(base)} -> {_context_str(cfg)} ({_model_str(cfg_model)})"


def _differing_fields(cfg: Mapping, base: Mapping) -> set[str]:
    return {f for f in COMPARED_FIELDS if cfg[f] != base[f]}


def _filtered_key(corpus_key: str, documents: Sequence[str], kept: Sequence[str]) -> str:
    """Index cache key of a leakage-filtered corpus: `<key>-nd<sha8 of removed indices>` (03 §5), else `<key>`."""
    if len(kept) == len(documents):
        return corpus_key
    removed: list[int] = []
    j = 0
    for i, doc in enumerate(documents):  # kept is an ordered subsequence of documents
        if j < len(kept) and kept[j] == doc:
            j += 1
        else:
            removed.append(i)
    digest = hashlib.sha256(",".join(map(str, removed)).encode("ascii")).hexdigest()[:8]
    return f"{corpus_key}-nd{digest}"


def _correct(result: Mapping) -> list[bool]:
    return [p["pred"] is not None and p["pred"] == p["gold"] for p in result["predictions"]]


# ------------------------------------------------------------------------------------------------ evaluation
def evaluate_clinical_rag(
    eval_examples: Sequence[data.MedQAExample],
    configs: Sequence[Mapping],
    *,
    engine_for: Callable[[str], Any],
    pipeline_for: Callable[[dict], Any],
    corpus_for: Callable[[str], Any],
    settings_for: Callable[[str], GenerationSettings],
    letters: str = CLINICAL_LETTERS,
    index_dir_for: Callable[[str, str], str | Path | None] | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> dict:
    """Score `configs` on `eval_examples` and compare each with its baseline (context/02 §19b).

    Collaborators (dependency injection; the script does the real loading):
    `engine_for(model_id)` -> generator or None (None / an `AssetError`-like exception = model unavailable);
    `pipeline_for(config)` -> `RAGPipeline` (encoder + optional reranker) or None; `corpus_for(key)` -> `CorpusInfo`
    loaded `with_examples=True` (`CorpusUnavailableError` = corpus unavailable); `settings_for(model_id)` -> that
    model's `GenerationSettings`. Additive extras: `index_dir_for(corpus_index_key, encoder_key)` -> FAISS cache
    folder (None = in memory) and `progress(done, total)` for indexing.

    Returns `{"n","letters","chance_accuracy","majority_letter","configs","comparisons","comparisons_not_run"}`;
    each ran config carries its per-question `predictions` (moved to the sibling JSONL by `write_results`).
    `LeakageError` from the exact check propagates (no bypass).
    """
    eval_examples = list(eval_examples)
    letters = "".join(str(letters).split()).upper()
    checked = _validate(configs)
    n = len(eval_examples)

    guarded: dict[str, tuple[Any, list[str], dict]] = {}  # corpus key -> (info, kept documents, leakage_check)
    indexed: dict[tuple[int, str], Any] = {}  # (id of the pipeline_for result, corpus key) -> indexed copy
    results: dict[str, dict] = {}
    model_infos: dict[str, dict] = {}

    for cfg in checked:
        name = cfg["name"]
        meta = {f: cfg[f] for f in ("model", "corpus", "encoder", "use_reranker", "top_k", "mode")}

        def skip(reason: str, cfg_name: str = name) -> None:
            logger.warning("Config %s skipped: %s", cfg_name, reason)
            results[cfg_name] = {"skipped": reason}

        # model
        model = str(cfg["model"])
        try:
            engine = engine_for(model)
        except _UNAVAILABLE as exc:
            skip(f"model {model} unavailable: {exc}")
            continue
        if engine is None:
            skip(f"model {model} not installed or not usable")
            continue
        settings = settings_for(model)
        info = _model_info(model, engine, settings)
        model_infos[name] = info

        # retrieval: corpus + leakage guard + index
        pipeline = None
        corpus_meta: dict[str, Any] = {}
        if cfg["corpus"] is not None:
            corpus_key = str(cfg["corpus"])
            try:
                base = pipeline_for(dict(cfg))
            except _UNAVAILABLE as exc:
                skip(f"encoder {cfg['encoder']} unavailable: {exc}")
                continue
            if base is None:
                skip(f"encoder {cfg['encoder']} unavailable")
                continue
            if cfg["use_reranker"] and getattr(base, "reranker", None) is None:
                skip("cross-encoder reranker unavailable")
                continue
            if corpus_key not in guarded:
                try:
                    corpus = corpus_for(corpus_key)
                except _UNAVAILABLE as exc:
                    skip(f"corpus {corpus_key} unavailable: {exc}")
                    continue
                kept, check = leakage_guard(
                    corpus.examples,
                    corpus.documents,
                    eval_examples,
                    example_documents=corpus.example_documents,
                    corpus_name=corpus_key,
                    eval_name="medmcqa-validation",
                )
                if not kept:
                    skip(f"corpus {corpus_key} is empty after the leakage guard")
                    continue
                guarded[corpus_key] = (corpus, kept, check)
            corpus, kept, check = guarded[corpus_key]
            cache = (id(base), corpus_key)
            if cache not in indexed:
                pipeline = copy.copy(base)  # never mutate the caller's (possibly shared) pipeline
                index_key = _filtered_key(corpus.key, corpus.documents, kept)
                index_dir = index_dir_for(index_key, str(cfg["encoder"])) if index_dir_for is not None else None
                pipeline.index_corpus(kept, index_dir=index_dir, progress=progress)
                indexed[cache] = pipeline
            pipeline = indexed[cache]
            corpus_meta = {"leakage_check": dict(check)}
            if getattr(corpus, "fallback", False):
                corpus_meta["corpus_effective"] = corpus.key
                corpus_meta["corpus_warning"] = corpus.warning

        hits: list[bool] = []

        def predict(
            ex: data.MedQAExample,
            cfg: dict = cfg,
            engine: Any = engine,
            settings: GenerationSettings = settings,
            pipeline: Any = pipeline,
            hits: list[bool] = hits,
        ) -> tuple[Any, ...]:
            passages: list[str] = []
            if pipeline is not None:
                retrieved = pipeline.retrieve(
                    ex.question, top_k=cfg["top_k"], mode=cfg["mode"], use_reranker=cfg["use_reranker"]
                )
                passages = [str(r["text"]) for r in retrieved]
                hits.append(gold_in_passages(ex.answer, passages))
            prepared = pack_prompt(engine, ex.question, passages, settings=settings, kind="mcq", options=ex.options)
            pred, raw = answer_mcq_with(engine, ex.question, ex.options, passages, settings=settings, letters=letters)
            return pred, raw, prepared

        logger.info("Clinical config %s over %d questions.", name, n)
        res = evaluate_mcq(predict, eval_examples, letters=letters)
        predictions = res.pop("predictions")
        entry: dict[str, Any] = {**info, **meta, **res, **corpus_meta}
        if pipeline is not None:
            entry["gold_in_context_rate"] = float(sum(hits) / len(hits)) if hits else 0.0
        entry["predictions"] = predictions
        results[name] = entry

    # comparisons vs declared baselines (A = config, B = baseline), Holm over all comparisons of the run
    by_name = {c["name"]: c for c in checked}
    comparisons: list[dict] = []
    not_run: list[dict] = []
    for cfg in checked:
        base_name = cfg["baseline"]
        if base_name is None:
            continue
        pair = {"a": cfg["name"], "b": base_name, "factor": cfg["factor"]}
        a_res, b_res = results.get(cfg["name"]), results.get(base_name)
        if a_res is None or b_res is None or "skipped" in a_res or "skipped" in b_res:
            missing = cfg["name"] if a_res is None or "skipped" in a_res else base_name
            why = "not selected" if results.get(missing) is None else "skipped"
            not_run.append({**pair, "reason": f"{missing} {why}"})
            continue
        base = by_name[base_name]
        comparisons.append(
            {
                **pair,
                "factor_detail": factor_detail(cfg, base, model_infos[cfg["name"]], model_infos[base_name]),
                "mcnemar": mcnemar_exact(_correct(a_res), _correct(b_res)),
            }
        )
    for comp, p_holm in zip(comparisons, holm_adjust([c["mcnemar"]["p_value"] for c in comparisons]), strict=True):
        comp["p_value_holm"] = p_holm

    return {
        "n": n,
        "letters": letters,
        "chance_accuracy": 1.0 / len(letters),
        "majority_letter": _majority_letter(eval_examples),
        "configs": results,
        "comparisons": comparisons,
        "comparisons_not_run": not_run,
    }
