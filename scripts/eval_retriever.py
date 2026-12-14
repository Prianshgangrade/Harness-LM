"""Evaluate the committed INT8 student encoders on MedQA answer-string ranking.

For each question of the chosen official split, every distinct gold answer string of all MedQA splits present
on disk forms one fixed candidate pool; the encoder ranks the pool by cosine similarity to the question.
Reported per encoder: MRR@10 and Recall@10 of the question's own gold answer, plus option accuracy (gold option
scores highest among the question's own five options). This is *answer-string ranking*, semantic only; it is
not passage retrieval. Results are written with `harness_lm.evaluation.write_results` (default
`Paths().retriever_eval_results`).

Usage:
    python scripts/eval_retriever.py [--split test|val] [--limit N] [--seed 42] [--encoders medqa_ft distilled]
                                     [--output PATH]
"""

from __future__ import annotations

import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

import argparse

VAL_WARNING = (
    "WARNING: the committed MedQA student (medqa_ft) was fine-tuned by the pre-fix pipeline, which mixed ~90% "
    "of the official val questions into training. Its val numbers are optimistic; report --split test."
)


def build_parser() -> argparse.ArgumentParser:
    """Command-line interface of the script."""
    p = argparse.ArgumentParser(
        description=(
            "MedQA answer-string ranking (semantic only, not passage retrieval) for the committed INT8 students: "
            "MRR@10 / Recall@10 over a fixed pool of all distinct answers of MedQA train+val+test, plus "
            "option accuracy."
        )
    )
    p.add_argument("--split", choices=("test", "val"), default="test", help="official split to score (default test)")
    p.add_argument("--limit", type=int, default=None, help="seeded random subset of N questions (default: all)")
    p.add_argument("--seed", type=int, default=42, help="sampling seed (default 42)")
    p.add_argument("--encoders", nargs="+", default=None, help="student keys to evaluate (default: all available)")
    p.add_argument("--output", type=Path, default=None, help="results JSON (default Paths().retriever_eval_results)")
    p.add_argument(
        "--allow-partial-pool",
        action="store_true",
        help="smoke runs only: build the candidate pool from the MedQA splits present instead of requiring "
        "train+val+test (the splits used are recorded in the JSON)",
    )
    return p


def candidate_pool(paths) -> tuple[list[str], list[str]]:
    """All distinct gold answers across every MedQA split file on disk; returns `(pool, splits_used)`."""
    from harness_lm.config import SPLITS
    from harness_lm.data import load_medqa_split

    pool: dict[str, None] = {}
    used: list[str] = []
    for split in SPLITS:
        if paths.medqa_split(split).is_file():
            used.append(split)
            for ex in load_medqa_split(split, paths=paths):
                pool.setdefault(ex.answer, None)
    return list(pool), used


def main(argv: list[str] | None = None) -> int:
    """Run the evaluation; returns the process exit code."""
    args = build_parser().parse_args(argv)
    if args.limit is not None and args.limit < 1:
        print("error: --limit must be >= 1", file=sys.stderr)
        return 2

    from harness_lm.config import Paths, available_student_variants
    from harness_lm.data import load_medqa_split
    from harness_lm.evaluation import (
        build_provenance,
        encoder_trained_on_split,
        evaluate_answer_ranking,
        sample_examples,
        write_results,
    )
    from harness_lm.onnx_utils import OnnxEncoder

    paths = Paths()
    if args.split == "val":
        print(VAL_WARNING)
    try:
        examples = sample_examples(load_medqa_split(args.split, paths=paths), args.limit, args.seed)
        pool, used = candidate_pool(paths)
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    missing = [s for s in ("train", "val", "test") if s not in used]
    if missing and not args.allow_partial_pool:
        print(
            f"error: the fixed candidate pool needs every MedQA split; missing {missing}. "
            f"Run: python scripts/download_medqa.py --splits {' '.join(missing)}",
            file=sys.stderr,
        )
        return 1

    variants = available_student_variants(paths)
    if args.encoders:
        unknown = [k for k in args.encoders if k not in variants]
        if unknown:
            print(f"error: encoder(s) {unknown} not available; found {sorted(variants)}", file=sys.stderr)
            return 1
        variants = {k: variants[k] for k in args.encoders}
    if not variants:
        print("error: no INT8 student encoder found on disk (see context/01 section 5)", file=sys.stderr)
        return 1

    print(f"Split {args.split}: {len(examples)} questions; candidate pool {len(pool)} answers from {used}.")
    results: dict[str, dict] = {}
    encoders = []
    for key, variant in variants.items():
        encoder = OnnxEncoder.from_variant(variant)
        encoders.append(encoder)
        metrics = evaluate_answer_ranking(encoder.encode, examples, pool, k=10)
        results[key] = {
            "mrr_at_10": metrics["mrr_at_10"],
            "recall_at_10": metrics["recall_at_10"],
            "option_accuracy": metrics["option_accuracy"],
            "n": metrics["n"],
            "trained_on_eval_split": encoder_trained_on_split(key, args.split, paths),
        }
        print(
            f"  {key:10s} MRR@10 {metrics['mrr_at_10']:.4f}  Recall@10 {metrics['recall_at_10']:.4f}  "
            f"option acc {metrics['option_accuracy']:.4f}  (n={metrics['n']})"
        )

    payload = {"split": args.split, "candidate_pool": len(pool), "candidate_pool_sources": used, "encoders": results}
    command = " ".join(["python", "scripts/eval_retriever.py", *(argv if argv is not None else sys.argv[1:])])
    out = write_results(args.output or paths.retriever_eval_results, payload, build_provenance(command, encoders))
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
