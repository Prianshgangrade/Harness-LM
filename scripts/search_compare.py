"""Side-by-side search and latency: BGE teacher (PyTorch FP32) vs INT8 ONNX student on a small corpus.

The teacher follows the BGE convention through `harness_lm.training.teacher_encode` (CLS pooling, L2, query
instruction on the query only); the student is the INT8 ONNX encoder (`harness_lm.onnx_utils.OnnxEncoder`).
Both use the same `--max-length`. The corpus is `harness_lm.data.DEMO_DOCUMENTS` (default) or a seeded sample of
N official MedQA val questions (`--corpus medqa-val-sample --sample-size N`; question text only, no answers).

Latency (context/04 section 8): per model, query encoding + scoring against the pre-encoded corpus, `--warmup`
untimed runs (>= 5) then `--repeats` timed runs (>= 50); p50/p95/mean in ms plus the thread settings.
`--output [PATH]` writes the results JSON (default `Paths().latency_results`) via `evaluation.write_results`.

    python scripts/search_compare.py --query "How does INT8 quantization shrink models?"
"""

from __future__ import annotations

import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

import argparse
import os
import time
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

CORPORA = ("demo", "medqa-val-sample")
_DEFAULT_OUTPUT = object()


def benchmark(fn: Callable[[], Any], warmup: int = 5, repeats: int = 50) -> dict:
    """Call `fn` `warmup` times untimed, then `repeats` times timed; `{"p50_ms", "p95_ms", "mean_ms"}`."""
    from harness_lm.evaluation import latency_summary

    if warmup < 0 or repeats < 1:
        raise ValueError("warmup must be >= 0 and repeats >= 1")
    for _ in range(warmup):
        fn()
    samples: list[float] = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - start) * 1000.0)
    summary = latency_summary(samples)
    return {"p50_ms": summary["p50"], "p95_ms": summary["p95"], "mean_ms": summary["mean"]}


def load_corpus(name: str, sample_size: int = 200, seed: int = 42, paths: Any = None) -> list[str]:
    """`demo` -> data.DEMO_DOCUMENTS; `medqa-val-sample` -> seeded sample of val question texts (no answers)."""
    from harness_lm import data
    from harness_lm.evaluation import sample_examples

    if name == "demo":
        return list(data.DEMO_DOCUMENTS)
    if name == "medqa-val-sample":
        examples = sample_examples(data.load_medqa_split("val", paths=paths), sample_size, seed)
        return [ex.question for ex in examples]
    raise ValueError(f"unknown corpus {name!r}; expected one of {CORPORA}")


def teacher_encoder(model: Any, tokenizer: Any, *, max_length: int, device: str = "cpu") -> Callable[..., np.ndarray]:
    """`encode(texts, is_query)` for the BGE teacher via `training.teacher_encode` (CLS + query instruction)."""
    from harness_lm import training

    def encode(texts: Sequence[str], is_query: bool) -> np.ndarray:
        emb = training.teacher_encode(
            model, tokenizer, list(texts), is_query=is_query, device=device, max_length=max_length
        )
        return emb.float().cpu().numpy()

    return encode


def student_encoder(onnx_encoder: Any) -> Callable[..., np.ndarray]:
    """`encode(texts, is_query)` for the ONNX student (no instruction; queries and passages alike)."""

    def encode(texts: Sequence[str], is_query: bool) -> np.ndarray:
        return onnx_encoder.encode(list(texts))

    return encode


def rank(query_emb: np.ndarray, doc_emb: np.ndarray, top_k: int) -> list[tuple[int, float]]:
    """Top-k `(doc index, cosine)` for one query embedding (rows assumed unit-norm); ties by corpus order."""
    scores = np.asarray(doc_emb, dtype=np.float32) @ np.asarray(query_emb, dtype=np.float32).reshape(-1)
    order = np.argsort(-scores, kind="stable")[:top_k]
    return [(int(i), float(scores[i])) for i in order]


def compare(
    query: str,
    documents: Sequence[str],
    encoders: dict[str, Callable[..., np.ndarray]],
    *,
    top_k: int = 3,
    warmup: int = 5,
    repeats: int = 50,
) -> dict:
    """Rank `documents` for `query` with every encoder and benchmark query latency (encode + score).

    Returns `{name: {"ranking": [(idx, score)...], "latency": {...}, "corpus_encode_ms": float}}`.
    """
    out: dict[str, dict] = {}
    for name, encode in encoders.items():
        start = time.perf_counter()
        doc_emb = encode(list(documents), False)
        corpus_ms = (time.perf_counter() - start) * 1000.0

        def run(encode: Callable[..., np.ndarray] = encode, doc_emb: np.ndarray = doc_emb) -> list:
            return rank(encode([query], True)[0], doc_emb, top_k)

        out[name] = {"ranking": run(), "latency": benchmark(run, warmup, repeats), "corpus_encode_ms": corpus_ms}
    return out


def thread_settings(onnx_encoder: Any = None) -> dict:
    """torch / ONNX Runtime / environment thread settings for the latency report."""
    info: dict[str, Any] = {"cpu_count": os.cpu_count(), "HARNESS_LM_N_THREADS": os.environ.get("HARNESS_LM_N_THREADS")}
    try:
        import torch

        info["torch_num_threads"] = torch.get_num_threads()
    except ImportError:
        info["torch_num_threads"] = None
    if onnx_encoder is not None:
        opts = onnx_encoder.session.get_session_options()
        info["ort_intra_op_num_threads"] = int(opts.intra_op_num_threads)  # 0 = ORT default (physical cores)
        info["ort_providers"] = list(onnx_encoder.session.get_providers())
    return info


def build_parser() -> argparse.ArgumentParser:
    """Command-line interface."""
    from harness_lm.config import TEACHER_MODEL

    p = argparse.ArgumentParser(description="Teacher (BGE, PyTorch) vs INT8 ONNX student: rankings and latency.")
    p.add_argument("--query", default="How does INT8 quantization shrink models?", help="search query")
    p.add_argument("--corpus", choices=CORPORA, default="demo", help="demo documents or a MedQA val sample")
    p.add_argument("--sample-size", type=int, default=200, help="questions for --corpus medqa-val-sample")
    p.add_argument("--teacher-model", default=TEACHER_MODEL, help="teacher HF model id or folder")
    p.add_argument("--student-onnx", type=Path, default=None, help="INT8 ONNX student (default: preferred variant)")
    p.add_argument("--student-tokenizer", type=Path, default=None, help="student tokenizer folder or tokenizer.json")
    p.add_argument("--max-length", type=int, default=256, help="max tokens for BOTH models (default 256)")
    p.add_argument("--top-k", type=int, default=3, help="results shown per model (default 3)")
    p.add_argument("--warmup", type=int, default=5, help="untimed warm-up runs (default 5)")
    p.add_argument("--repeats", type=int, default=50, help="timed runs (default 50)")
    p.add_argument("--seed", type=int, default=42, help="sampling seed (default 42)")
    p.add_argument(
        "--output",
        nargs="?",
        type=Path,
        const=_DEFAULT_OUTPUT,
        default=None,
        help="write results JSON (no value: Paths().latency_results)",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    """Run the comparison; returns the process exit code."""
    args = build_parser().parse_args(argv)
    if args.max_length < 8 or args.top_k < 1 or args.repeats < 1 or args.warmup < 0 or args.sample_size < 1:
        print("error: need --max-length >= 8, --top-k/--repeats/--sample-size >= 1, --warmup >= 0", file=sys.stderr)
        return 2
    if args.warmup < 5 or args.repeats < 50:
        print("NOTE: fewer than 5 warm-up / 50 timed runs; numbers are not reportable (context/04 section 8).")

    from harness_lm.config import Paths, default_student_variant
    from harness_lm.evaluation import build_provenance, write_results
    from harness_lm.onnx_utils import OnnxEncoder

    paths = Paths()
    try:
        documents = load_corpus(args.corpus, args.sample_size, args.seed, paths)
        if args.student_onnx is None:
            variant = default_student_variant(paths)
            onnx_path, tok_path = variant.onnx_path, args.student_tokenizer or variant.hf_dir
        else:
            if args.student_tokenizer is None:
                print("error: --student-tokenizer is required with --student-onnx", file=sys.stderr)
                return 2
            onnx_path, tok_path = args.student_onnx, args.student_tokenizer
        student = OnnxEncoder(onnx_path, tok_path, max_length=args.max_length)
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    from transformers import AutoModel, AutoTokenizer

    try:
        t_tok = AutoTokenizer.from_pretrained(str(args.teacher_model))
        t_model = AutoModel.from_pretrained(str(args.teacher_model)).eval()
    except Exception as exc:
        print(f"error: could not load teacher {args.teacher_model!r}: {exc}", file=sys.stderr)
        return 1

    threads = thread_settings(student)
    print(f"Corpus: {args.corpus} ({len(documents)} docs); max_length {args.max_length} for both models")
    print("Threads: " + ", ".join(f"{k}={v}" for k, v in threads.items()))
    encoders = {
        "teacher_fp32": teacher_encoder(t_model, t_tok, max_length=args.max_length),
        "student_int8_onnx": student_encoder(student),
    }
    results = compare(args.query, documents, encoders, top_k=args.top_k, warmup=args.warmup, repeats=args.repeats)

    print(f"\nQuery: {args.query!r}")
    names = list(results)
    print(f"{'rank':<5}" + "".join(f"{n:<58}" for n in names))
    for r in range(min(args.top_k, len(documents))):
        cells = []
        for n in names:
            idx, score = results[n]["ranking"][r]
            cells.append(f"[{score:+.3f}] {documents[idx][:48]:<48}")
        print(f"{r + 1:<5}" + "".join(f"{c:<58}" for c in cells))
    top_sets = [{i for i, _ in results[n]["ranking"]} for n in names]
    print(f"Top-{args.top_k} overlap: {len(top_sets[0] & top_sets[1])}/{args.top_k}")
    for n in names:
        lat = results[n]["latency"]
        print(
            f"{n:<20} p50 {lat['p50_ms']:.2f} ms  p95 {lat['p95_ms']:.2f} ms  mean {lat['mean_ms']:.2f} ms  "
            f"(corpus encode {results[n]['corpus_encode_ms']:.1f} ms)"
        )

    if args.output is not None:
        out_path = paths.latency_results if args.output is _DEFAULT_OUTPUT else args.output
        payload = {
            "corpus": args.corpus,
            "num_docs": len(documents),
            "warmup": args.warmup,
            "repeats": args.repeats,
            "threads": threads,
            "max_length": args.max_length,
            "query": args.query,
            "models": {n: results[n]["latency"] for n in names},
        }
        command = " ".join(["python", "scripts/search_compare.py", *(argv if argv is not None else sys.argv[1:])])
        written = write_results(out_path, payload, build_provenance(command, student))
        print(f"Wrote {written}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
