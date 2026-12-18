"""Calibrate the retrieval-confidence (abstention) thresholds of one (encoder, corpus) pair (context/04 section 4.1).

    python scripts/calibrate_confidence.py --encoder medqa_ft --corpus medqa-memory
        [--n-in-domain 200] [--seed 42] [--output PATH (default results/confidence_calibration.json)] [--smoke]

* Off-domain queries: `config.OFF_DOMAIN_CALIBRATION_QUERIES` (general-domain, none medical).
* In-domain queries (no evaluation split is ever read):
  - case-memory corpora: `--n-in-domain` seeded question stems of the 10% hash holdout of MedQA **train**
    (`hash_split(train, 0.10)[1]`), queried against a calibration index WITHOUT their own passages
    (`medqa-memory`: case memory of the other 90%; `medqa-memory-demo`: the val-half memory, already disjoint);
  - `med-knowledge`: seeded MedMCQA rationale-pair `val` questions, their own corpus passages excluded.
* Every query is retrieved like the runtime does (hybrid, top 5); its max cosine, full-corpus max BM25 and
  query-term coverage are recorded. Grid: min_semantic 0.30..0.95 step 0.01, min_bm25 3..40 step 1, min_coverage
  in {0.5, 0.6, 0.75, 1.0}. Chosen = zero confident off-domain queries and the highest in-domain confident rate;
  ties -> larger min_semantic, then larger min_coverage, then larger min_bm25.
* Output: the pair's entry is merged into `--output` (other pairs kept; results envelope, context/03 section 6) and
  the YAML snippet for `config/edge_config.yaml` (every pair of the file) is printed.

`--smoke`: a hashing fake encoder and tiny synthetic corpora in a temporary root (nothing of the repository is read
or written except `--output` when given). Exit 0 on success, 1 on a runtime failure.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

try:
    import harness_lm  # noqa: F401
except ImportError:  # running from a checkout without `pip install -e .`
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from harness_lm import data
from harness_lm.config import (
    CORPUS_MED_KNOWLEDGE,
    CORPUS_MEDQA_MEMORY,
    CORPUS_MEDQA_MEMORY_DEMO,
    OFF_DOMAIN_CALIBRATION_QUERIES,
    Paths,
)
from harness_lm.corpora import load_corpus
from harness_lm.errors import HarnessError
from harness_lm.evaluation import build_provenance, sample_examples, wilson_interval, write_results
from harness_lm.offline_asset_manager import EdgeConfig, load_edge_config
from harness_lm.pipeline import RAGPipeline
from harness_lm.ui import index_name
from harness_lm.vector_store import assess_retrieval_confidence

CALIBRATION_CORPORA = (CORPUS_MEDQA_MEMORY, CORPUS_MEDQA_MEMORY_DEMO, CORPUS_MED_KNOWLEDGE)
HOLDOUT_FRACTION = 0.10
TOP_K = 5
MODE = "hybrid"
SEMANTIC_GRID: tuple[float, ...] = tuple(round(0.30 + 0.01 * i, 2) for i in range(66))  # 0.30 .. 0.95
BM25_GRID: tuple[float, ...] = tuple(float(v) for v in range(3, 41))  # 3 .. 40
COVERAGE_GRID: tuple[float, ...] = (0.5, 0.6, 0.75, 1.0)
_ENVELOPE_KEYS = ("schema", "created_utc", "provenance")


# ------------------------------------------------------------------------------------------------ pure helpers
def confident_mask(stats: np.ndarray, min_semantic: float, min_bm25: float, min_coverage: float) -> np.ndarray:
    """The runtime rule (04 section 4) over rows `(max_cosine, max_bm25, coverage)`."""
    if stats.size == 0:
        return np.zeros(0, dtype=bool)
    return (stats[:, 0] >= min_semantic) | ((stats[:, 1] >= min_bm25) & (stats[:, 2] >= min_coverage))


def choose_thresholds(off_stats: np.ndarray, in_stats: np.ndarray) -> dict[str, float] | None:
    """Grid point with zero confident off-domain queries maximising in-domain confident queries.

    Ties: larger min_semantic, then larger min_coverage, then larger min_bm25. None if no grid point qualifies.
    """
    best: tuple[int, float, float, float] | None = None
    for ms in SEMANTIC_GRID:
        for mc in COVERAGE_GRID:
            for mb in BM25_GRID:
                if confident_mask(off_stats, ms, mb, mc).any():
                    continue
                cand = (int(confident_mask(in_stats, ms, mb, mc).sum()), ms, mc, mb)
                if best is None or cand > best:
                    best = cand
    if best is None:
        return None
    return {"min_semantic": best[1], "min_bm25": best[3], "min_coverage": best[2]}


def query_stats(pipeline: RAGPipeline, queries: Sequence[str]) -> np.ndarray:
    """`(n, 3)` rows `(max cosine, full-corpus max BM25, query-term coverage)` of runtime-style retrieval."""
    rows = []
    bm25 = pipeline.store.bm25 if pipeline.store is not None else None
    for q in queries:
        results = pipeline.retrieve(q, top_k=TOP_K, mode=MODE, use_reranker=False)
        conf = assess_retrieval_confidence(results, q, bm25=bm25)
        rows.append((conf["max_semantic_score"], conf["max_bm25_score"], conf["query_term_coverage"]))
    return np.asarray(rows, dtype=np.float64).reshape(-1, 3)


def calibration_set(corpus: str, paths: Paths, n_in_domain: int, seed: int) -> tuple[list[str], list[str], str]:
    """`(calibration index documents, in-domain queries, in-domain source)`; never reads an evaluation split."""
    if corpus in (CORPUS_MEDQA_MEMORY, CORPUS_MEDQA_MEMORY_DEMO):
        kept, holdout = data.hash_split(data.load_medqa_split("train", paths=paths), HOLDOUT_FRACTION)
        queries = [ex.question for ex in sample_examples(holdout, n_in_domain, seed)]
        if corpus == CORPUS_MEDQA_MEMORY:
            documents = data.build_case_memory(kept)
        else:
            info = load_corpus(CORPUS_MEDQA_MEMORY_DEMO, paths)  # val-half memory: disjoint from train questions
            documents = list(info.documents)
        return documents, queries, "medqa_train_holdout"
    if corpus == CORPUS_MED_KNOWLEDGE:
        pairs = data.read_jsonl(paths.rationale_retriever_split("val"), required_keys=("query", "qkey"))
        chosen = sample_examples(pairs, n_in_domain, seed)
        qkeys = {str(p["qkey"]) for p in chosen}
        info = load_corpus(CORPUS_MED_KNOWLEDGE, paths, with_examples=True)
        documents = [
            doc
            for doc, src in zip(info.documents, info.example_documents, strict=True)
            if src is None or info.examples[src].key not in qkeys
        ]
        return documents, [str(p["query"]) for p in chosen], "medmcqa_rationale_val"
    raise ValueError(f"corpus must be one of {CALIBRATION_CORPORA}, got {corpus!r}")


def calibrate(
    encoder: Any,
    encoder_key: str,
    corpus: str,
    *,
    paths: Paths,
    config: EdgeConfig,
    n_in_domain: int = 200,
    seed: int = 42,
    progress: Any = None,
) -> dict[str, Any]:
    """Run 04 section 4.1 for one pair and return its results entry (03 section 6)."""
    documents, in_queries, source = calibration_set(corpus, paths, n_in_domain, seed)
    settings = replace(config.retrieval_settings(), mode=MODE, top_k=TOP_K)
    pipeline = RAGPipeline(encoder, settings)
    cache = paths.index_dir(index_name(f"{corpus}-calib", encoder_key, settings.index_type))
    pipeline.index_corpus(documents, cache, progress=progress)
    off_stats = query_stats(pipeline, OFF_DOMAIN_CALIBRATION_QUERIES)
    in_stats = query_stats(pipeline, in_queries)
    chosen = choose_thresholds(off_stats, in_stats)
    if chosen is None:
        raise RuntimeError("no grid point keeps every off-domain query non-confident")
    r = config.retriever
    in_confident = int(confident_mask(in_stats, **chosen).sum())
    n_in = len(in_queries)
    return {
        "encoder": encoder_key,
        "corpus": corpus,
        "calibration_index_documents": len(pipeline.corpus),
        "off_domain": {
            "n": len(OFF_DOMAIN_CALIBRATION_QUERIES),
            "confident": int(confident_mask(off_stats, **chosen).sum()),
        },
        "in_domain": {
            "source": source,
            "n": n_in,
            "confident": in_confident,
            "rate": in_confident / n_in if n_in else 0.0,
            "ci95": list(wilson_interval(in_confident, n_in)),
        },
        "chosen": chosen,
        "defaults_result": {
            "off_domain_confident": int(
                confident_mask(off_stats, r.min_semantic_confidence, r.min_bm25_confidence, r.min_term_coverage).sum()
            ),
            "in_domain_rate": (
                float(
                    confident_mask(
                        in_stats, r.min_semantic_confidence, r.min_bm25_confidence, r.min_term_coverage
                    ).mean()
                )
                if n_in
                else 0.0
            ),
        },
    }


def source_string(output: Path, paths: Paths, created_utc: str) -> str:
    try:
        rel = paths.relative(output)
    except ValueError:
        rel = output.as_posix()
    return f"calibrated: {rel}@{created_utc}"


def yaml_snippet(document: dict[str, Any], source: str) -> str:
    """The `retriever.confidence` mapping for every pair of a calibration file."""
    import yaml

    pairs = {
        key: {**value["chosen"], "source": source}
        for key, value in sorted(document.items())
        if key not in _ENVELOPE_KEYS and isinstance(value, dict) and "chosen" in value
    }
    return yaml.safe_dump({"retriever": {"confidence": pairs}}, sort_keys=False, default_flow_style=False)


def merge_and_write(output: Path, key: str, entry: dict[str, Any], provenance: dict[str, Any]) -> dict[str, Any]:
    """Merge `entry` into the existing file (other pairs kept) and write it atomically; returns the document."""
    payload: dict[str, Any] = {}
    if output.is_file():
        try:
            existing = json.loads(output.read_text(encoding="utf-8"))
        except ValueError as exc:
            raise RuntimeError(f"{output} is not valid JSON ({exc}); refusing to overwrite it") from None
        payload = {k: v for k, v in existing.items() if k not in _ENVELOPE_KEYS}
    payload[key] = entry
    write_results(output, payload, provenance)
    return json.loads(output.read_text(encoding="utf-8"))


# ------------------------------------------------------------------------------------------------ smoke
_WORD_RE = re.compile(r"[a-z0-9]+")


class HashingEncoder:
    """Deterministic bag-of-words hashing encoder for --smoke (no model files)."""

    def __init__(self, dim: int = 64) -> None:
        self.dim = dim
        self.signature = f"smoke-hashing-{dim}"
        self.max_length = 256

    def encode(self, texts: Sequence[str], *, progress: Any = None) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            for word in _WORD_RE.findall(str(text).lower()):
                h = int(hashlib.md5(word.encode("utf-8")).hexdigest(), 16)
                out[i, h % self.dim] += 1.0 if (h >> 8) % 2 == 0 else -1.0
            n = float(np.linalg.norm(out[i]))
            if n == 0.0:
                out[i, 0], n = 1.0, 1.0
            out[i] /= n
        if progress is not None:
            progress(len(texts), len(texts))
        return out


_SMOKE_FINDINGS = (
    (
        "crushing chest pain radiating to the left arm",
        "ST elevation in leads II III aVF",
        "Inferior myocardial infarction",
    ),
    ("fever and productive cough", "consolidation of the right lower lobe", "Community acquired pneumonia"),
    ("bilious vomiting", "double bubble sign on abdominal radiograph", "Duodenal atresia"),
    ("polyuria and polydipsia", "fasting glucose of 250 mg/dL", "Type 1 diabetes mellitus"),
    ("painless jaundice and weight loss", "palpable gallbladder", "Pancreatic adenocarcinoma"),
    ("sudden severe headache", "xanthochromia on lumbar puncture", "Subarachnoid hemorrhage"),
    ("wheezing after exercise", "reversible airflow obstruction on spirometry", "Asthma"),
    ("joint pain in the big toe", "negatively birefringent crystals", "Gout"),
    ("heat intolerance and tremor", "low TSH with diffuse goiter", "Graves disease"),
    ("hematuria and flank pain", "renal mass on ultrasound", "Renal cell carcinoma"),
)
_SMOKE_AGES = (23, 31, 45, 52, 67, 74)


def _smoke_rows() -> list[dict[str, Any]]:
    answers = [f[2] for f in _SMOKE_FINDINGS]
    rows = []
    for i, (symptom, sign, answer) in enumerate(_SMOKE_FINDINGS):
        for j, age in enumerate(_SMOKE_AGES):
            sex = "man" if (i + j) % 2 == 0 else "woman"
            others = [a for a in answers if a != answer][j : j + 3] or answers[:3]
            opts = [answer, *others][:4]
            gold = (i + j) % len(opts)
            opts[0], opts[gold] = opts[gold], opts[0]
            letters = "ABCD"[: len(opts)]
            rows.append(
                {
                    "question": f"A {age}-year-old {sex} presents with {symptom}. Examination shows {sign}. "
                    f"What is the most likely diagnosis?",
                    "answer": answer,
                    "answer_idx": letters[gold],
                    "options": dict(zip(letters, opts, strict=True)),
                    "meta_info": "step1",
                }
            )
    return rows


def make_smoke_root(root: Path) -> Paths:
    """Tiny synthetic MedQA train/val, MedMCQA train, knowledge corpus and rationale val pairs under `root`."""
    paths = Paths(root=root)
    for sub in ("outputs", "models", "results", "config"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    rows = _smoke_rows()
    data.write_jsonl(paths.medqa_split("train"), rows[: int(len(rows) * 0.75)])
    data.write_jsonl(paths.medqa_split("val"), rows[int(len(rows) * 0.75) :])
    medmcqa, corpus, pairs = [], [], []
    for i, row in enumerate(rows[:40]):
        rid = f"smoke{i:03d}"
        medmcqa.append({**row, "id": rid, "subject": "Medicine", "meta_info": "Medicine"})
        corpus.append(
            {
                "id": f"mmq-{rid}",
                "source": "medmcqa_train",
                "subject": "Medicine",
                "text": f"Teaching note {i}: {row['answer']} classically presents with "
                f"{row['question'].split('presents with ')[1]}",
            }
        )
        if i % 4 == 0:
            pairs.append({"query": row["question"], "positive": corpus[-1]["text"], "negatives": [], "qkey": ""})
    for p in pairs:
        p["qkey"] = data.question_key(p["query"])
    data.write_jsonl(paths.medmcqa_split("train"), medmcqa)
    data.write_jsonl(paths.med_knowledge_corpus, sorted(corpus, key=lambda r: r["id"]))
    data.write_jsonl(paths.rationale_retriever_split("val"), pairs)
    return paths


# ------------------------------------------------------------------------------------------------ CLI
def _progress(done: int, total: int) -> None:
    pct = 100.0 * done / total if total else 100.0
    print(f"indexing calibration corpus: {done}/{total} ({pct:.0f}%)", file=sys.stderr, flush=True)


def _run(args: argparse.Namespace, argv: Sequence[str], paths: Paths, smoke: bool) -> int:
    config = load_edge_config(paths=paths)
    if args.encoder not in config.retriever.encoders:
        print(
            f"error: unknown encoder {args.encoder!r}; configured: {sorted(config.retriever.encoders)}", file=sys.stderr
        )
        return 2
    output = Path(args.output) if args.output else paths.confidence_calibration
    if smoke:
        encoder: Any = HashingEncoder()
        enc_info: dict[str, Any] = {
            "key": f"{args.encoder} (smoke hashing encoder)",
            "onnx_sha256": None,
            "max_length": 256,
        }
    else:
        from harness_lm.offline_asset_manager import OfflineAssetManager
        from harness_lm.onnx_utils import file_sha256

        assets = OfflineAssetManager(config, paths=paths)
        encoder = assets.load_encoder(args.encoder)
        enc_info = {
            "key": args.encoder,
            "onnx_sha256": file_sha256(encoder.onnx_path, 16),
            "max_length": encoder.max_length,
        }
    entry = calibrate(
        encoder,
        args.encoder,
        args.corpus,
        paths=paths,
        config=config,
        n_in_domain=args.n_in_domain,
        seed=args.seed,
        progress=_progress,
    )
    key = f"{args.encoder}/{args.corpus}"
    command = " ".join(["python", "scripts/calibrate_confidence.py", *argv])
    document = merge_and_write(output, key, entry, build_provenance(command, encoder=enc_info))
    off, ind, ch = entry["off_domain"], entry["in_domain"], entry["chosen"]
    print(
        f"{key}: chosen min_semantic={ch['min_semantic']} min_bm25={ch['min_bm25']} min_coverage={ch['min_coverage']}; "
        f"off-domain confident {off['confident']}/{off['n']}; in-domain confident {ind['confident']}/{ind['n']} "
        f"(rate {ind['rate']:.3f}, 95% CI {ind['ci95'][0]:.3f}-{ind['ci95'][1]:.3f}; descriptive, not QA accuracy); "
        f"global defaults: off-domain confident {entry['defaults_result']['off_domain_confident']}, "
        f"in-domain rate {entry['defaults_result']['in_domain_rate']:.3f}"
    )
    print(f"wrote {output}")
    print("# config/edge_config.yaml snippet:")
    print(yaml_snippet(document, source_string(output, paths, document["created_utc"])), end="")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--encoder", required=True, help="encoder key of the edge config (e.g. medqa_ft)")
    parser.add_argument("--corpus", required=True, choices=CALIBRATION_CORPORA)
    parser.add_argument("--n-in-domain", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default=None, help="results file (default results/confidence_calibration.json)")
    parser.add_argument("--smoke", action="store_true", help="fake encoder + tiny synthetic corpora in a temp root")
    args = parser.parse_args(argv)
    if args.n_in_domain < 1:
        parser.error("--n-in-domain must be >= 1")
    try:
        if args.smoke:
            with tempfile.TemporaryDirectory(prefix="calibrate_smoke_") as tmp:
                return _run(args, argv, make_smoke_root(Path(tmp)), smoke=True)
        return _run(args, argv, Paths(), smoke=False)
    except (HarnessError, FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
