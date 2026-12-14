"""Command-line interface for HARNESS-LM (context/02 §12).

    harness-lm ask "question" [--mode hybrid|semantic|bm25] [--index-type hnsw|flat] [--top-k N] [--rerank]
                   [--encoder medqa_ft|distilled] [--corpus demo|medqa-memory|FILE.txt] [--no-generate]
                   [--no-abstain] [--rebuild-index] [--json]
    harness-lm eval-medqa [--eval-split test|val] [--corpus-split train|val-half] [--limit N] [--seed 42]
                   [--configs default|quick] [--encoder ...] [--no-closed-book] [--output PATH]
    harness-lm info

`harness-lm "question"` (no subcommand) means `ask`. Exit codes: 0 success, 1 runtime failure (message on stderr,
traceback only with `--debug`), 2 usage error. Missing Phi-2 / llama_cpp degrades `ask` to retrieval-only.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib
import importlib.util
import json
import logging
import os
import platform
import sys
import time
import traceback
from collections.abc import Sequence
from importlib import metadata
from pathlib import Path
from typing import Any

from harness_lm import data
from harness_lm.config import (
    INDEX_TYPES,
    RERANKER_MODEL,
    RETRIEVAL_MODES,
    GenerationSettings,
    Paths,
    RetrievalSettings,
    available_student_variants,
    default_student_variant,
    student_variants,
)

logger = logging.getLogger(__name__)

PROG = "harness-lm"
SUBCOMMANDS = ("ask", "eval-medqa", "info")
DISCLAIMER = "Disclaimer: for research and demo use only. Answers are not medical advice."
DOWNLOAD_MODEL_HINT = "run python scripts/download_model.py"
DEFAULT_QUERY = "How do we speed up and compress models for edge devices?"

CORPUS_DEMO = "demo"
CORPUS_MEDQA_MEMORY = "medqa-memory"
CORPUS_MEDQA_MEMORY_DEMO = "medqa-memory-demo"

EVAL_CONFIGS: dict[str, tuple[dict, ...]] = {
    "default": (
        {"name": "hybrid_top3", "top_k": 3, "mode": "hybrid", "use_reranker": False},
        {"name": "semantic_top3", "top_k": 3, "mode": "semantic", "use_reranker": False},
        # retrieve RerankSettings.candidates (10) hybrid candidates, re-rank, keep 3
        {"name": "hybrid_top10_rerank3", "top_k": 3, "mode": "hybrid", "use_reranker": True},
    ),
    "quick": ({"name": "hybrid_top3", "top_k": 3, "mode": "hybrid", "use_reranker": False},),
}

_VERSION_DISTS: dict[str, tuple[str, ...]] = {
    "harness-lm": ("harness-lm", "harness_lm"),
    "numpy": ("numpy",),
    "faiss": ("faiss-cpu", "faiss-gpu", "faiss"),
    "onnxruntime": ("onnxruntime", "onnxruntime-gpu"),
    "tokenizers": ("tokenizers",),
    "llama-cpp-python": ("llama-cpp-python", "llama_cpp_python"),
    "sentence-transformers": ("sentence-transformers",),
    "torch": ("torch",),
}


class CLIError(RuntimeError):
    """A runtime failure with a user-facing message (exit code 1)."""


class _UsageError(Exception):
    """Raised by the argument parser instead of exiting, so `main` can return 2."""


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> None:  # type: ignore[override]
        self.print_usage(sys.stderr)
        print(f"{self.prog}: error: {message}", file=sys.stderr)
        raise _UsageError(message)


# ------------------------------------------------------------------------------------------------ parser
def _positive_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected an integer, got {text!r}") from exc
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {value}")
    return value


def build_parser() -> argparse.ArgumentParser:
    """The `harness-lm` argument parser (usage errors raise instead of calling `sys.exit`)."""
    encoder_keys = [v.key for v in student_variants()]
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--debug", action="store_true", help="Show debug logging and full tracebacks.")

    parser = _Parser(
        prog=PROG,
        description="HARNESS-LM: offline retrieval-augmented QA (INT8 student encoder + FAISS/BM25 + Phi-2).",
        epilog='A bare question is shorthand for ask: harness-lm "How does INT8 quantization shrink models?"',
        parents=[common],
    )
    sub = parser.add_subparsers(dest="command", metavar="{ask,eval-medqa,info}", parser_class=_Parser)
    sub.required = True

    ask = sub.add_parser("ask", parents=[common], help="Retrieve passages and (optionally) answer a question.")
    ask.add_argument("question", help="The question to answer.")
    ask.add_argument("--mode", choices=RETRIEVAL_MODES, default=RetrievalSettings.mode, help="Retrieval mode.")
    ask.add_argument("--index-type", choices=INDEX_TYPES, default=RetrievalSettings.index_type, help="FAISS index.")
    ask.add_argument("--top-k", type=_positive_int, default=RetrievalSettings.top_k, help="Passages to return.")
    ask.add_argument("--rerank", action="store_true", help="Re-rank candidates with the cross-encoder.")
    ask.add_argument("--encoder", choices=encoder_keys, default=None, help="Student encoder (default: preferred).")
    ask.add_argument(
        "--corpus",
        default=CORPUS_DEMO,
        help="demo | medqa-memory | path to a .txt file with one passage per line (default: demo).",
    )
    ask.add_argument("--no-generate", action="store_true", help="Retrieval only; do not load Phi-2.")
    ask.add_argument("--no-abstain", action="store_true", help="Answer even when retrieval confidence is low.")
    ask.add_argument("--rebuild-index", action="store_true", help="Ignore the cached FAISS index.")
    ask.add_argument("--json", action="store_true", help="Print one JSON object instead of text.")

    ev = sub.add_parser("eval-medqa", parents=[common], help="MedQA RAG evaluation with a closed-book baseline.")
    ev.add_argument("--eval-split", choices=("test", "val"), default="test", help="Split to score (default test).")
    ev.add_argument(
        "--corpus-split",
        choices=("train", "val-half"),
        default="train",
        help="Case-memory corpus: train, or val-half (half of val; only with --eval-split val).",
    )
    ev.add_argument("--limit", type=_positive_int, default=None, help="Seeded random subset of N eval questions.")
    ev.add_argument("--seed", type=int, default=42, help="Sampling seed (default 42).")
    ev.add_argument("--configs", choices=tuple(EVAL_CONFIGS), default="default", help="Retrieval configurations.")
    ev.add_argument("--encoder", choices=encoder_keys, default=None, help="Student encoder (default: preferred).")
    ev.add_argument("--no-closed-book", action="store_true", help="Skip the closed-book baseline.")
    ev.add_argument("--output", type=Path, default=None, help="Results JSON path (default: results/medqa_rag_eval).")

    sub.add_parser("info", parents=[common], help="Show resolved paths, artifacts, versions and threads.")
    return parser


GLOBAL_FLAGS = ("--debug",)


def first_positional_index(argv: Sequence[str]) -> int:
    """Index of the first argument after the leading global flags (`len(argv)` if there is none)."""
    i = 0
    while i < len(argv) and argv[i] in GLOBAL_FLAGS:
        i += 1
    return i


def _normalise_argv(argv: Sequence[str]) -> list[str]:
    """Insert `ask` when the first non-global argument is a bare question (not a subcommand, not an option)."""
    args = list(argv)
    i = first_positional_index(args)
    if i < len(args) and args[i] not in SUBCOMMANDS and not args[i].startswith("-"):
        return [*args[:i], "ask", *args[i:]]
    return args


def _ensure_utf8_streams() -> None:
    """Passages and model output may contain characters outside the console code page (e.g. '≤' on cp1252
    Windows consoles, pipes and redirects); never let printing them crash the CLI."""
    for stream in (sys.stdout, sys.stderr):
        with contextlib.suppress(AttributeError, ValueError, OSError):
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]


# ------------------------------------------------------------------------------------------------ helpers
def _out(text: str = "", *, err: bool = False) -> None:
    print(text, file=sys.stderr if err else sys.stdout, flush=True)


def _resolve_variant_key(key: str | None, paths: Paths) -> str:
    if key is not None:
        return key
    return default_student_variant(paths).key


def _variant_label(key: str, paths: Paths) -> str:
    v = {x.key: x for x in student_variants(paths)}[key]
    return f"{v.key} - {v.label} ({v.onnx_path})"


def _json_default(obj: Any) -> Any:
    if hasattr(obj, "item"):
        return obj.item()
    if hasattr(obj, "tolist"):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serialisable.")


class _Capture(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.WARNING)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


def _load_pipeline(
    variant_key: str,
    *,
    settings: RetrievalSettings,
    load_reranker: bool,
    load_generator: bool,
    paths: Paths,
) -> tuple[Any, list[str]]:
    """`RAGPipeline.from_defaults(...)` plus the warning messages it logged (reasons for missing parts)."""
    from harness_lm.pipeline import RAGPipeline

    capture = _Capture()
    pipeline_logger = logging.getLogger("harness_lm.pipeline")
    pipeline_logger.addHandler(capture)
    try:
        pipeline = RAGPipeline.from_defaults(
            variant_key,
            settings=settings,
            load_reranker=load_reranker,
            load_generator=load_generator,
            generation_settings=GenerationSettings(),
            paths=paths,
        )
    finally:
        pipeline_logger.removeHandler(capture)
    return pipeline, capture.messages


def _generator_unavailable_reason(paths: Paths, logged: Sequence[str]) -> str:
    """Why `from_defaults` left the generator empty (missing GGUF, missing llama_cpp, or the logged error)."""
    gguf = GenerationSettings().resolved_model_path(paths)
    if not gguf.is_file():
        return f"Phi-2 GGUF not found at {gguf}"
    if importlib.util.find_spec("llama_cpp") is None:
        return "llama-cpp-python is not installed (install the llm extra)"
    for msg in logged:
        if "enerator" in msg:
            return msg
    return "the generator failed to load"


def _reranker_unavailable_reason(logged: Sequence[str]) -> str:
    for msg in logged:
        if "re-rank" in msg.lower() or "cross-encoder" in msg.lower():
            return msg
    return "the cross-encoder failed to load"


# ------------------------------------------------------------------------------------------------ corpora
def _load_corpus(spec: str, paths: Paths, *, quiet: bool) -> tuple[str, list[str], bool]:
    """Resolve `--corpus` to `(corpus_key, documents, persist_index)`."""
    if spec == CORPUS_DEMO:
        return CORPUS_DEMO, list(data.DEMO_DOCUMENTS), True
    if spec == CORPUS_MEDQA_MEMORY:
        if paths.medqa_split("train").is_file():
            return CORPUS_MEDQA_MEMORY, data.build_case_memory(data.load_medqa_split("train", paths)), True
        val = data.load_medqa_split("val", paths)
        memory_half, _ = data.hash_split(val, 0.5)
        _out(
            f"Note: {paths.medqa_split('train')} not found; using '{CORPUS_MEDQA_MEMORY_DEMO}' (case memory of half of "
            "val, demo only). Download train with: python scripts/download_medqa.py",
            err=quiet,
        )
        return CORPUS_MEDQA_MEMORY_DEMO, data.build_case_memory(memory_half), True
    path = Path(spec).expanduser()
    if not path.is_file():
        raise _UsageError(f"--corpus must be 'demo', 'medqa-memory' or an existing .txt file; {spec!r} not found.")
    docs, warnings = data.parse_custom_corpus(path.read_text(encoding="utf-8", errors="replace"))
    for w in warnings:
        _out(f"Corpus warning: {w}", err=True)
    if not docs:
        raise CLIError(f"Custom corpus {path} contains no passages (one passage per non-empty line).")
    return "custom", docs, False


# ------------------------------------------------------------------------------------------------ ask
def _format_result(rank: int, item: dict) -> str:
    line = (
        f"[{rank}] Score {float(item.get('score', 0.0)):.4f} | Cos {float(item.get('semantic_score', 0.0)):.3f} | "
        f"BM25 {float(item.get('bm25_score', 0.0)):.2f}"
    )
    if "rerank_score" in item:
        line += f" | Rerank {float(item['rerank_score']):.3f}"
    text = " ".join(str(item.get("text", "")).split())
    return f"{line}\n    {text}"


def _cmd_ask(args: argparse.Namespace) -> int:
    paths = Paths()
    as_json = bool(args.json)
    _out(DISCLAIMER, err=as_json)
    corpus_key, documents, persist = _load_corpus(args.corpus, paths, quiet=as_json)
    variant_key = _resolve_variant_key(args.encoder, paths)
    _out(f"Encoder: {_variant_label(variant_key, paths)}", err=as_json)

    settings = RetrievalSettings(index_type=args.index_type, mode=args.mode, top_k=args.top_k)
    pipeline, logged = _load_pipeline(
        variant_key,
        settings=settings,
        load_reranker=bool(args.rerank),
        load_generator=not args.no_generate,
        paths=paths,
    )
    if args.rerank and pipeline.reranker is None:
        _out(f"Re-ranking unavailable: {_reranker_unavailable_reason(logged)}; showing un-reranked results.", err=True)

    index_dir = paths.index_dir(_index_name(corpus_key, variant_key, args.index_type)) if persist else None
    start = time.perf_counter()
    from_cache = pipeline.index_corpus(documents, index_dir=index_dir, force_rebuild=bool(args.rebuild_index))
    _out(
        f"Corpus: {corpus_key} ({len(pipeline.corpus)} passages, index {'loaded from cache' if from_cache else 'built'}"
        f" in {(time.perf_counter() - start) * 1000.0:.0f} ms)",
        err=as_json,
    )

    use_reranker = pipeline.reranker is not None
    unavailable: str | None = None
    if pipeline.generator is not None:
        ans = pipeline.answer(
            args.question,
            top_k=args.top_k,
            mode=args.mode,
            use_reranker=use_reranker,
            abstain_on_low_confidence=not args.no_abstain,
        )
        results, confidence, answer_text = ans.passages, ans.confidence, ans.text
        abstained, timings = ans.abstained, dict(ans.timings_ms)
    else:
        total_start = time.perf_counter()
        results, retrieve_ms, rerank_ms = pipeline._retrieve_timed(args.question, args.top_k, args.mode, use_reranker)
        confidence = pipeline.check_confidence(results, args.question)
        answer_text, abstained = None, False
        timings = {"retrieve": retrieve_ms, "rerank": rerank_ms, "generate": 0.0}
        timings["total"] = (time.perf_counter() - total_start) * 1000.0
        if not args.no_generate:
            unavailable = _generator_unavailable_reason(paths, logged)

    if as_json:
        if unavailable:
            _out(f"Generation unavailable: {unavailable}; {DOWNLOAD_MODEL_HINT}", err=True)
        payload = {
            "query": args.question,
            "results": results,
            "confidence": confidence,
            "answer": answer_text,
            "abstained": abstained,
            "timings_ms": timings,
        }
        _out(json.dumps(payload, ensure_ascii=False, default=_json_default))
        return 0

    _out()
    _out(f"Question: {args.question}")
    _out(f"Top {len(results)} passages ({args.mode}{', re-ranked' if use_reranker else ''}):")
    if not results:
        _out("  (no matching passages)")
    for i, item in enumerate(results, start=1):
        _out(_format_result(i, item))
    if not confidence.get("confident", False):
        _out(f"Warning: {confidence.get('reason') or 'low retrieval confidence.'}")
    _out()
    if args.no_generate:
        _out("Generation skipped (--no-generate); retrieval-only results shown above.")
    elif unavailable:
        _out(f"Generation unavailable: {unavailable}; {DOWNLOAD_MODEL_HINT}")
        _out("Retrieval-only mode: the passages above are the result.")
    else:
        _out(f"Answer{' (abstained)' if abstained else ''}:")
        _out(str(answer_text))
    _out("Timings (ms): " + ", ".join(f"{k} {v:.1f}" for k, v in timings.items()))
    return 0


def _index_name(corpus_key: str, encoder_key: str, index_type: str) -> str:
    from harness_lm.ui import index_name

    return index_name(corpus_key, encoder_key, index_type)


# ------------------------------------------------------------------------------------------------ eval-medqa
def _fmt_ci(ci: Sequence[float]) -> str:
    return f"[{float(ci[0]):.3f}, {float(ci[1]):.3f}]"


def _print_eval_summary(payload: dict) -> None:
    _out()
    _out(
        f"MedQA RAG evaluation: eval={payload['eval_split']} corpus={payload['corpus_split']} n={payload['n']} "
        f"seed={payload['seed']} limit={payload['limit']}"
    )
    lc = payload["leakage_check"]
    _out(
        f"Leakage check: corpus {lc['corpus_questions']} questions, eval {lc['eval_questions']}, "
        f"overlap {lc['overlap']}"
    )
    _out(f"Chance accuracy: {payload['chance_accuracy']:.3f}")
    header = f"{'config':<24} {'n':>5} {'accuracy':>9} {'95% CI':>16} {'parse fail':>10} {'McNemar p':>10}"
    _out(header)
    _out("-" * len(header))
    rows: list[tuple[str, dict, str]] = []
    if "closed_book" in payload:
        rows.append(("closed_book", payload["closed_book"], "-"))
    paired = payload.get("paired_vs_closed_book", {})
    for name, res in payload["configs"].items():
        p = paired.get(name)
        rows.append((name, res, f"{p['p_value']:.4f}" if p else "-"))
    for name, res, p_text in rows:
        _out(
            f"{name:<24} {res['n']:>5} {res['accuracy']:>9.3f} {_fmt_ci(res['ci95']):>16} "
            f"{res['parse_failures']:>10} {p_text:>10}"
        )
    _out("Differences are improvements only when McNemar p < 0.05 (context/04 section 8).")


def _cmd_eval_medqa(args: argparse.Namespace, argv: Sequence[str]) -> int:
    from harness_lm.evaluation import (
        build_provenance,
        encoder_trained_on_split,
        evaluate_medqa_rag,
        sample_examples,
        write_results,
    )

    if args.corpus_split == "val-half" and args.eval_split != "val":
        raise _UsageError("--corpus-split val-half is only allowed with --eval-split val.")
    paths = Paths()
    if args.eval_split == "val":
        _out(
            "Note: the committed MedQA student was fine-tuned on most of official val (context/04 §2); "
            "prefer --eval-split test for held-out numbers.",
            err=True,
        )

    if args.corpus_split == "val-half":
        val = data.load_medqa_split("val", paths)
        corpus_examples, eval_pool = data.hash_split(val, 0.5)
        corpus_key = CORPUS_MEDQA_MEMORY_DEMO
    else:
        corpus_examples = data.load_medqa_split("train", paths)
        eval_pool = data.load_medqa_split(args.eval_split, paths)
        corpus_key = CORPUS_MEDQA_MEMORY
    # Fail fast, before any model is loaded; evaluate_medqa_rag checks again (no bypass).
    data.assert_disjoint(corpus_examples, eval_pool, corpus_name=f"{args.corpus_split} corpus", eval_name="eval")
    eval_examples = sample_examples(eval_pool, args.limit, args.seed)
    if not eval_examples:
        raise CLIError("No evaluation questions selected.")

    configs = [dict(c) for c in EVAL_CONFIGS[args.configs]]
    needs_reranker = any(c["use_reranker"] for c in configs)
    variant_key = _resolve_variant_key(args.encoder, paths)
    _out(f"Encoder: {_variant_label(variant_key, paths)}")
    pipeline, logged = _load_pipeline(
        variant_key,
        settings=RetrievalSettings(),
        load_reranker=needs_reranker,
        load_generator=True,
        paths=paths,
    )
    if pipeline.generator is None:
        raise CLIError(
            f"eval-medqa needs the Phi-2 generator. Generation unavailable: "
            f"{_generator_unavailable_reason(paths, logged)}; {DOWNLOAD_MODEL_HINT}"
        )
    if needs_reranker and pipeline.reranker is None:
        skipped = [c["name"] for c in configs if c["use_reranker"]]
        _out(
            f"Warning: re-ranker unavailable ({_reranker_unavailable_reason(logged)}); skipping {', '.join(skipped)}. "
            "Run python scripts/download_model.py --reranker for a local copy.",
            err=True,
        )
        configs = [c for c in configs if not c["use_reranker"]]

    index_dir = paths.index_dir(_index_name(corpus_key, variant_key, pipeline.settings.index_type))
    _out(f"Evaluating {len(eval_examples)} {args.eval_split} questions against {len(corpus_examples)} corpus cases...")
    result = evaluate_medqa_rag(
        pipeline,
        eval_examples,
        corpus_examples,
        configs,
        index_dir=index_dir,
        include_closed_book=not args.no_closed_book,
    )
    payload = {
        "eval_split": args.eval_split,
        "corpus_split": args.corpus_split,
        "seed": args.seed,
        "limit": args.limit,
        **result,
    }
    if args.eval_split == "val":  # flag contaminated numbers in the JSON itself, not only on stderr
        payload["encoder_trained_on_eval_split"] = encoder_trained_on_split(variant_key, args.eval_split, paths)
    provenance = build_provenance(
        [PROG, *argv], encoder=pipeline.encoder, generator_settings=pipeline.generation_settings
    )
    enc = provenance.get("encoder")
    if isinstance(enc, dict) and enc.get("key") is None:
        enc["key"] = variant_key
    out_path = write_results(args.output or paths.medqa_eval_results, payload, provenance)
    _print_eval_summary(payload)
    _out(f"Results written to {out_path}")
    return 0


# ------------------------------------------------------------------------------------------------ info
def _mb(path: Path) -> str:
    return f"{path.stat().st_size / 1e6:.1f} MB"


def _version(dists: Sequence[str]) -> str:
    for dist in dists:
        try:
            return metadata.version(dist)
        except metadata.PackageNotFoundError:
            continue
    return "not installed"


def _importable(module: str) -> str:
    try:
        importlib.import_module(module)
    except Exception as exc:  # any import failure (missing, broken DLL) means "not usable"
        return f"no ({type(exc).__name__}: {exc})"
    return "yes"


def _cmd_info(args: argparse.Namespace) -> int:
    paths = Paths()
    env_root = os.environ.get("HARNESS_LM_ROOT")
    _out("HARNESS-LM info")
    _out(f"Root: {paths.root}" + (" (from HARNESS_LM_ROOT)" if env_root else ""))
    _out("Encoders:")
    available = available_student_variants(paths)
    for v in student_variants(paths):
        if v.key in available:
            _out(f"  {v.key:<10} found    {_mb(v.onnx_path):>9}  {v.onnx_path}")
        else:
            _out(f"  {v.key:<10} missing             {v.onnx_path} + {v.tokenizer_json}")
    _out(f"Default encoder: {next(iter(available)) if available else 'none (no INT8 student found)'}")

    gguf = paths.phi2_gguf  # GenerationSettings.model_path defaults to None -> Paths.phi2_gguf
    if gguf.is_file():
        _out(f"Phi-2 GGUF: present ({_mb(gguf)}) {gguf}")
    else:
        _out(f"Phi-2 GGUF: absent ({gguf}); {DOWNLOAD_MODEL_HINT}")
    _out(f"llama_cpp importable: {_importable('llama_cpp')}")
    rr = paths.reranker_local_dir
    from harness_lm.rerank import reranker_copy_complete

    if reranker_copy_complete(rr):
        _out(f"Reranker local copy: present {rr}")
    elif rr.is_dir():
        _out(f"Reranker local copy: INCOMPLETE {rr} (ignored; re-run python scripts/download_model.py --reranker)")
    else:
        _out(
            f"Reranker local copy: absent ({rr}); --rerank falls back to the Hugging Face cache for {RERANKER_MODEL} "
            "(python scripts/download_model.py --reranker makes a local copy)"
        )
    split_status = ", ".join(
        f"{s} {'present' if paths.medqa_split(s).is_file() else 'missing'}" for s in ("train", "val", "test")
    )
    _out(f"MedQA splits ({paths.medqa_raw_dir}): {split_status}")

    try:
        gs = GenerationSettings()
        threads = f"llama.cpp n_threads={gs.n_threads}, n_gpu_layers={gs.n_gpu_layers}"
    except ValueError as exc:
        threads = f"invalid environment setting: {exc}"
    _out(
        f"Threads: {threads}; cpu_count={os.cpu_count()}; "
        f"HARNESS_LM_N_THREADS={os.environ.get('HARNESS_LM_N_THREADS', '(unset)')}, "
        f"HARNESS_LM_N_GPU_LAYERS={os.environ.get('HARNESS_LM_N_GPU_LAYERS', '(unset)')}, "
        f"HF_HUB_OFFLINE={os.environ.get('HF_HUB_OFFLINE', '(unset)')}"
    )
    versions = ", ".join(f"{name} {_version(dists)}" for name, dists in _VERSION_DISTS.items())
    _out(f"Versions: python {platform.python_version()} ({platform.platform()}); {versions}")
    return 0


# ------------------------------------------------------------------------------------------------ main
def _configure_logging(debug: bool) -> None:
    root = logging.getLogger()
    if not root.handlers:
        logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("harness_lm").setLevel(logging.DEBUG if debug else logging.WARNING)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI; returns the process exit code (0 ok, 1 runtime failure, 2 usage error)."""
    raw = list(sys.argv[1:] if argv is None else argv)
    _ensure_utf8_streams()
    parser = build_parser()
    if not raw:
        parser.print_usage(sys.stderr)
        _out(f"{PROG}: error: a subcommand or a question is required", err=True)
        return 2
    try:
        args = parser.parse_args(_normalise_argv(raw))
    except _UsageError:
        return 2
    except SystemExit as exc:  # --help / --version
        return int(exc.code or 0) if isinstance(exc.code, int) or exc.code is None else 2

    _configure_logging(bool(args.debug))
    try:
        if args.command == "ask":
            return _cmd_ask(args)
        if args.command == "eval-medqa":
            return _cmd_eval_medqa(args, raw)
        return _cmd_info(args)
    except _UsageError as exc:
        _out(f"{PROG}: error: {exc}", err=True)
        return 2
    except KeyboardInterrupt:
        _out("Interrupted.", err=True)
        return 1
    except Exception as exc:  # runtime failure: message on stderr, traceback only with --debug
        if args.debug:
            traceback.print_exc()
        _out(f"Error: {type(exc).__name__}: {exc}", err=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
