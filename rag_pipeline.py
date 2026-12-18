"""Backwards-compatible entry point: ``python rag_pipeline.py`` -> ``harness_lm.cli.main``.

Legacy flags are translated to the new CLI (context/02 §12):

    --query Q                 -> harness-lm ask Q   (no --query and no --eval-medqa: the old default question)
    --eval-medqa              -> harness-lm eval-medqa
    --num-eval-samples N      -> eval-medqa --limit N
    --retrieval-mode M        -> ask --mode M
    --index-type T            -> ask --index-type T
    --rebuild-index           -> ask --rebuild-index
    --abstain-low-confidence  -> accepted and ignored (abstention is on by default; --no-abstain turns it off)
    --onnx-path / --student-hf / --index-dir -> error: use --encoder medqa_ft|distilled (index caches are managed)

New-style arguments (``ask ...``, ``eval-medqa ...``, ``info``, or a bare question) are passed straight through.
"""

from __future__ import annotations

import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parent
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

import argparse
from collections.abc import Sequence

from harness_lm.cli import DEFAULT_QUERY, SUBCOMMANDS, first_positional_index
from harness_lm.cli import main as cli_main

PROG = "rag_pipeline.py"


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog=PROG,
        description=(
            "Legacy HARNESS-LM entry point (kept for compatibility). New style: "
            f"python {PROG} ask|index|eval-medqa|info|serve ...  (see harness-lm --help)."
        ),
    )
    p.add_argument("--query", default=None, help="Question to answer (maps to: ask QUESTION).")
    p.add_argument("--eval-medqa", action="store_true", help="Run the MedQA evaluation (maps to: eval-medqa).")
    p.add_argument("--num-eval-samples", type=int, default=None, help="Evaluation subset size (maps to --limit).")
    p.add_argument("--retrieval-mode", choices=("hybrid", "semantic", "bm25"), default=None, help="ask --mode.")
    p.add_argument("--index-type", choices=("hnsw", "flat"), default=None, help="ask --index-type.")
    p.add_argument("--rebuild-index", action="store_true", help="ask --rebuild-index.")
    p.add_argument(
        "--abstain-low-confidence",
        action="store_true",
        help="Accepted and ignored: abstention is now on by default (use --no-abstain to disable).",
    )
    p.add_argument("--onnx-path", default=None, help="Removed: use --encoder medqa_ft|distilled.")
    p.add_argument("--student-hf", default=None, help="Removed: use --encoder medqa_ft|distilled.")
    p.add_argument("--index-dir", default=None, help="Removed: FAISS caches are managed automatically.")
    # new-style options that also make sense with the legacy flags
    p.add_argument("--encoder", default=None, help="Student encoder key (medqa_ft | distilled).")
    p.add_argument("--top-k", default=None, help="ask --top-k.")
    p.add_argument("--rerank", action="store_true", help="ask --rerank.")
    p.add_argument("--no-generate", action="store_true", help="ask --no-generate.")
    p.add_argument("--no-abstain", action="store_true", help="ask --no-abstain.")
    p.add_argument("--json", action="store_true", help="ask --json.")
    p.add_argument("--corpus", default=None, help="ask --corpus.")
    p.add_argument("--seed", default=None, help="eval-medqa --seed.")
    p.add_argument("--debug", action="store_true", help="Show tracebacks.")
    return p


def translate_legacy(argv: Sequence[str]) -> list[str]:
    """Translate legacy ``rag_pipeline.py`` flags to new ``harness-lm`` argv.

    Raises ``SystemExit(2)`` (argparse) on unknown flags and ``ValueError`` for removed path flags.
    """
    args = _parser().parse_args(list(argv))
    removed = [f for f, v in (("--onnx-path", args.onnx_path), ("--student-hf", args.student_hf)) if v]
    if removed:
        raise ValueError(
            f"{', '.join(removed)} is no longer supported: select a committed student with "
            "--encoder medqa_ft|distilled (paths come from harness_lm.config)."
        )
    if args.index_dir:
        raise ValueError(
            "--index-dir is no longer supported: FAISS caches are stored per corpus/encoder/index type "
            "automatically; use --rebuild-index to refresh."
        )

    common: list[str] = []
    if args.encoder:
        common += ["--encoder", args.encoder]
    if args.debug:
        common.append("--debug")

    if args.eval_medqa:
        ignored = [
            flag
            for flag, given in (
                ("--query", args.query is not None),
                ("--retrieval-mode", args.retrieval_mode is not None),
                ("--index-type", args.index_type is not None),
                ("--rebuild-index", args.rebuild_index),
                ("--top-k", args.top_k is not None),
                ("--rerank", args.rerank),
                ("--no-generate", args.no_generate),
                ("--no-abstain", args.no_abstain),
                ("--json", args.json),
                ("--corpus", args.corpus is not None),
            )
            if given
        ]
        if ignored:
            print(
                f"Note: {', '.join(ignored)} ignored with --eval-medqa (the evaluation configs fix the retrieval "
                "settings; corpus = case memory of MedQA train).",
                file=sys.stderr,
            )
        out = ["eval-medqa", *common]
        if args.num_eval_samples is not None:
            out += ["--limit", str(args.num_eval_samples)]
        if args.seed is not None:
            out += ["--seed", str(args.seed)]
        return out

    if args.num_eval_samples is not None:
        print("Note: --num-eval-samples is only used with --eval-medqa; ignored.", file=sys.stderr)
    out = ["ask", args.query if args.query is not None else DEFAULT_QUERY, *common]
    if args.retrieval_mode:
        out += ["--mode", args.retrieval_mode]
    if args.index_type:
        out += ["--index-type", args.index_type]
    if args.top_k is not None:
        out += ["--top-k", str(args.top_k)]
    if args.corpus is not None:
        out += ["--corpus", args.corpus]
    for flag, given in (
        ("--rebuild-index", args.rebuild_index),
        ("--rerank", args.rerank),
        ("--no-generate", args.no_generate),
        ("--no-abstain", args.no_abstain),
        ("--json", args.json),
    ):
        if given:
            out.append(flag)
    return out


def main(argv: list[str] | None = None) -> int:
    """Run the legacy entry point; returns the exit code of ``harness_lm.cli.main``."""
    raw = list(sys.argv[1:] if argv is None else argv)
    i = first_positional_index(raw)
    if i < len(raw) and (raw[i] in SUBCOMMANDS or not raw[i].startswith("-")):
        return cli_main(raw)  # new-style argv (subcommand or bare question, optionally after --debug)
    try:
        new_argv = translate_legacy(raw)
    except SystemExit as exc:  # argparse: --help -> 0, usage error -> 2
        return exc.code if isinstance(exc.code, int) else 0 if exc.code is None else 2
    except ValueError as exc:
        print(f"{PROG}: error: {exc}", file=sys.stderr)
        return 2
    return cli_main(new_argv)


if __name__ == "__main__":
    raise SystemExit(main())
