"""Clinical RAG evaluation on MedMCQA validation (context/02 §19b + §22, decision D25).

Loads the MedMCQA `validation` split written by `scripts/build_medical_datasets.py`
(`data/medmcqa/validation.jsonl`; never downloads), keeps the single-answer 4-option rows, draws a seeded sample
(`--limit`, default 500, `--seed`, default 42) and scores the pre-registered one-factor configurations of
`harness_lm.clinical_eval.CLINICAL_CONFIGS` with `evaluate_clinical_rag`: strict letter parsing, Wilson CIs,
leakage guard per corpus, paired exact McNemar tests against each declared baseline with Holm-adjusted p-values.
A config whose model / corpus / encoder / reranker is unavailable is recorded as skipped with the reason.

Results go to `Paths.clinical_eval_results` (per-question predictions in the sibling `.predictions.jsonl`).
`--encoder` / `--top-k` override the pre-registered settings; the payload then records them under `overrides` and
`preregistered: false` (such a run is a selection run, context/04 §1).

`--smoke`: a deterministic fake engine (per model template / style), a hashing encoder, a word-overlap reranker
and tiny generated corpora in a temporary root (nothing of the repository is read); writes
`clinical_rag_eval_synthetic.json` under the current root's results folder unless `--output` is given, never the
default output path. Two smoke runs differ only in `created_utc` (latencies are recorded as 0 ms in smoke mode).

Usage:
    python scripts/eval_clinical_rag.py [--limit 500] [--seed 42] [--configs all|phi2|<name,...>] [--top-k 3]
                                        [--encoder KEY] [--output PATH] [--smoke]
"""

from __future__ import annotations

import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

import argparse
import hashlib
import json
import random
import re
import tempfile
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from harness_lm import data
from harness_lm.clinical_eval import (
    CLINICAL_LETTERS,
    DEFAULT_CLINICAL_LIMIT,
    evaluate_clinical_rag,
    knowledge_build_info,
    load_medmcqa_validation,
    select_configs,
)
from harness_lm.config import GenerationSettings, Paths
from harness_lm.data import LeakageError
from harness_lm.errors import HarnessError
from harness_lm.evaluation import build_provenance, latency_summary, sample_examples, write_results
from harness_lm.offline import apply_offline_env

PROG = "scripts/eval_clinical_rag.py"
SMOKE_OUTPUT_NAME = "clinical_rag_eval_synthetic.json"


# ------------------------------------------------------------------------------------------------ common
def _progress(done: int, total: int) -> None:
    if total and (done == total or done % max(1, total // 10) == 0):
        print(f"  indexing {done:,} / {total:,} ({100 * done // total}%)", file=sys.stderr, flush=True)


def apply_overrides(configs: list[dict], *, encoder: str | None, top_k: int | None) -> tuple[list[dict], dict]:
    """Apply `--encoder` / `--top-k` to the retrieval configs; returns `(configs, overrides actually given)`."""
    overrides: dict[str, Any] = {}
    if encoder is not None:
        overrides["encoder"] = encoder
    if top_k is not None:
        overrides["top_k"] = int(top_k)
    out = []
    for cfg in configs:
        c = dict(cfg)
        if c["corpus"] is not None:
            c.update(overrides)
        out.append(c)
    return out, overrides


def build_payload(
    result: dict,
    *,
    population: dict,
    seed: int,
    limit: int | None,
    overrides: dict,
    paths: Paths,
) -> dict:
    """The context/03 §6 clinical payload around an `evaluate_clinical_rag` result."""
    return {
        "dataset": "medmcqa",
        "eval_split": "validation",
        "n": result["n"],
        "seed": seed,
        "limit": limit,
        "letters": result["letters"],
        "population": population,
        "chance_accuracy": result["chance_accuracy"],
        "majority_letter": result["majority_letter"],
        "preregistered": not overrides,
        "overrides": overrides,
        "configs": result["configs"],
        "comparisons": result["comparisons"],
        "comparisons_not_run": result["comparisons_not_run"],
        "knowledge_build": knowledge_build_info(paths),
    }


def run(
    args: argparse.Namespace,
    argv: Sequence[str],
    *,
    data_paths: Paths,
    engine_for: Callable[[str], Any],
    pipeline_for: Callable[[dict], Any],
    settings_for: Callable[[str], GenerationSettings],
    index_dir_for: Callable[[str, str], Path | None] | None,
    encoder_info: Callable[[], Any],
    output: Path,
    smoke: bool,
) -> int:
    from harness_lm.corpora import load_corpus

    eligible, population = load_medmcqa_validation(data_paths)
    eval_examples = sample_examples(eligible, args.limit, args.seed)
    if not eval_examples:
        print("No eligible MedMCQA validation questions.", file=sys.stderr)
        return 1
    configs, overrides = apply_overrides(select_configs(args.configs), encoder=args.encoder, top_k=args.top_k)
    print(
        f"Evaluating {len(eval_examples)} of {population['eligible_single_4opt']} eligible MedMCQA validation "
        f"questions with {len(configs)} config(s)...",
        file=sys.stderr,
    )
    result = evaluate_clinical_rag(
        eval_examples,
        configs,
        engine_for=engine_for,
        pipeline_for=pipeline_for,
        corpus_for=lambda key: load_corpus(key, data_paths, with_examples=True),
        settings_for=settings_for,
        letters=CLINICAL_LETTERS,
        index_dir_for=index_dir_for,
        progress=_progress,
    )
    if smoke:  # wall-clock latency is the only non-deterministic number; smoke runs must be reproducible
        for entry in result["configs"].values():
            if "latency_ms" in entry:
                entry["latency_ms"] = latency_summary([0.0] * int(entry["n"]))
    payload = build_payload(
        result, population=population, seed=args.seed, limit=args.limit, overrides=overrides, paths=data_paths
    )
    if smoke:
        payload["synthetic"] = True
    ran = {c["model"] for c in configs if "skipped" not in result["configs"].get(c["name"], {"skipped": ""})}
    provenance = build_provenance(
        [PROG, *argv], encoder=encoder_info(), generator_settings={m: settings_for(m) for m in sorted(ran)}
    )
    out = write_results(output, payload, provenance)
    for name, entry in result["configs"].items():
        if "skipped" in entry:
            print(f"{name}: skipped ({entry['skipped']})")
        else:
            lo, hi = entry["ci95"]
            print(f"{name}: accuracy {entry['accuracy']:.3f} [{lo:.3f}, {hi:.3f}] n={entry['n']}")
    for comp in result["comparisons"]:
        print(
            f"{comp['a']} vs {comp['b']} ({comp['factor']}): McNemar p={comp['mcnemar']['p_value']:.4g}, "
            f"Holm p={comp['p_value_holm']:.4g}"
        )
    print("A difference is only called an improvement when the Holm-adjusted p < 0.05.")
    print(f"Wrote {out}")
    return 0


# ------------------------------------------------------------------------------------------------ real run
def run_real(args: argparse.Namespace, argv: Sequence[str]) -> int:
    from harness_lm.offline_asset_manager import OfflineAssetManager
    from harness_lm.pipeline import RAGPipeline
    from harness_lm.ui import index_name

    paths = Paths()
    output = Path(args.output) if args.output else paths.clinical_eval_results
    assets = OfflineAssetManager(paths=paths)
    edge = assets.config
    retrieval = edge.retrieval_settings()

    slot: dict[str, Any] = {}  # one loaded engine at a time (configs are ordered by model)

    def engine_for(model: str) -> Any:
        if slot.get("model") != model:
            old = slot.pop("engine", None)
            if old is not None and hasattr(old, "close"):
                old.close()
            slot["model"] = model
            slot["engine"] = assets.load_llm(model)  # explicit request: AssetError when missing / refused
        return slot["engine"]

    encoders: dict[str, Any] = {}
    pipelines: dict[tuple[str, bool], Any] = {}
    reranker: list[Any] = []

    def pipeline_for(cfg: dict) -> Any:
        key = (str(cfg["encoder"]), bool(cfg["use_reranker"]))
        if key not in pipelines:
            if key[0] not in encoders:
                encoders[key[0]] = assets.load_encoder(key[0], workers=retrieval.encode_workers)
            rr = None
            if key[1]:
                if not reranker:
                    reranker.append(RAGPipeline._load_reranker(assets, paths))
                rr = reranker[0]
            pipelines[key] = RAGPipeline(
                encoders[key[0]], retrieval, reranker=rr, rerank_settings=edge.rerank_settings()
            )
        return pipelines[key]

    try:
        return run(
            args,
            argv,
            data_paths=paths,
            engine_for=engine_for,
            pipeline_for=pipeline_for,
            settings_for=lambda model: edge.generation_settings(model, paths),
            index_dir_for=lambda corpus_key, enc: paths.index_dir(index_name(corpus_key, enc, retrieval.index_type)),
            encoder_info=lambda: list(encoders.values()),  # the encoders actually loaded
            output=output,
            smoke=False,
        )
    finally:
        engine = slot.get("engine")
        if engine is not None and hasattr(engine, "close"):
            engine.close()


# ------------------------------------------------------------------------------------------------ smoke
_SYLLABLES = ("ka", "lo", "mi", "ra", "tu", "ve", "zo", "pi", "da", "ne", "su", "fo")


def _vocab(rng: random.Random, n: int) -> list[str]:
    """`n` distinct generated pseudo-words (no real clinical text anywhere in smoke data)."""
    words: set[str] = set()
    while len(words) < n:
        words.add("".join(rng.choice(_SYLLABLES) for _ in range(3)))
    return sorted(words)


def _smoke_item(rng: random.Random, vocab: list[str], rid: str, n_options: int) -> dict:
    stem = " ".join(rng.sample(vocab, 10))
    values = rng.sample(vocab, n_options)
    letters = "ABCDE"[:n_options]
    gold = rng.randrange(n_options)
    return {
        "id": rid,
        "subject": "Synthetic",
        "meta_info": "Synthetic",
        "question": f"{stem}?",
        "answer_idx": letters[gold],
        "answer": values[gold],
        "options": [{"key": k, "value": v} for k, v in zip(letters, values, strict=True)],
    }


def make_smoke_root(root: Path, seed: int = 0) -> Paths:
    """Tiny generated MedMCQA splits, med-knowledge corpus + build manifest and MedQA train under `root`."""
    paths = Paths(root=root)
    rng = random.Random(f"clinical-smoke-{seed}")
    vocab = _vocab(rng, 400)
    validation = [_smoke_item(rng, vocab, f"v{i:03d}", 4) for i in range(24)]
    validation.append({**_smoke_item(rng, vocab, "vmulti", 4), "choice_type": "multi"})  # ineligible
    train = [_smoke_item(rng, vocab, f"t{i:03d}", 4) for i in range(40)]
    data.write_jsonl(paths.medmcqa_split("validation"), validation)
    data.write_jsonl(paths.medmcqa_split("train"), [{**r, "explanation": "x"} for r in train])
    corpus = []
    for r in train:  # explanation-like passages mentioning a few stem words and the gold option
        words = r["question"].rstrip("?").split()
        corpus.append(
            {
                "id": f"mmq-{r['id']}",
                "source": "medmcqa_train",
                "subject": "Synthetic",
                "text": f"{' '.join(words[:4])} relates to {r['answer']}.",
            }  # fmt: skip
        )
    for r in validation[:6]:  # passages about evaluation items' topics (allowed: rule P needs 8-gram overlap)
        words = r["question"].rstrip("?").split()
        corpus.append(
            {
                "id": f"pqa-{r['id']}",
                "source": "pubmedqa_artificial",
                "subject": "",
                "text": f"{' '.join(words[:3])} is associated with {r['answer']}.",
            }  # fmt: skip
        )
    corpus.sort(key=lambda row: row["id"])
    data.write_jsonl(paths.med_knowledge_corpus, corpus)
    manifest = {
        "schema": "harness-lm.knowledge-build.v1",
        "synthetic": True,
        "counts": {"corpus": {"total": len(corpus)}},
        "outputs": {paths.relative(paths.med_knowledge_corpus): {"rows": len(corpus)}},
    }
    paths.med_knowledge_manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    medqa = [_smoke_item(rng, vocab, f"m{i:03d}", 5) for i in range(30)]
    data.write_jsonl(paths.medqa_split("train"), [{k: v for k, v in r.items() if k != "id"} for r in medqa])
    return paths


class SmokeEncoder:
    """Deterministic bag-of-words hashing encoder (unit rows) for --smoke."""

    def __init__(self, dim: int = 64) -> None:
        self.dim = dim
        self.signature = f"smoke-hashing-{dim}"
        self.key = "smoke-hashing"
        self.max_length = 256

    def encode(self, texts: Sequence[str], *, progress: Any = None) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            for word in re.findall(r"\w+", str(text).casefold()):
                out[i, int(hashlib.sha1(word.encode("utf-8")).hexdigest()[:8], 16) % self.dim] += 1.0
            norm = float(np.linalg.norm(out[i]))
            out[i] = out[i] / norm if norm else out[i]
            if progress is not None:
                progress(i + 1, len(texts))
        return out


class SmokeReranker:
    """Scores passages by the number of query words they contain."""

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        q = set(re.findall(r"\w+", query.casefold()))
        return [float(len(q & set(re.findall(r"\w+", p.casefold())))) for p in passages]


class SmokeEngine:
    """Deterministic fake generator: answers the option named in the context, else a hash-chosen option."""

    def __init__(self, model_id: str, settings: GenerationSettings) -> None:
        self.model_id = model_id
        self.template = settings.template
        self.mcq_style = settings.mcq_style
        self.mcq_max_tokens = settings.mcq_max_tokens
        self.n_ctx = settings.n_ctx
        self.seed = settings.seed

    def count_tokens(self, text: str) -> int:
        return len(str(text).split()) + 1

    def generate(self, prompt: str, *, max_tokens: int, temperature: float, stop: Sequence[str]) -> str:
        options = re.findall(r"^([A-D])\. (.+)$", prompt, flags=re.MULTILINE)
        context = prompt.split("Question:")[0]
        letter = next((k for k, v in options if v.strip() and v.strip() in context), None)
        if letter is None:
            digest = hashlib.sha256(f"{self.model_id}\n{prompt}".encode()).digest()
            letter = "ABCDX"[digest[0] % 5]  # X: an unparseable answer now and then
        if self.mcq_style == "rationale":
            return f"Reasoning over the options.\nFinal Answer: {letter}"
        return letter


def run_smoke(args: argparse.Namespace, argv: Sequence[str]) -> int:
    from harness_lm.offline_asset_manager import EdgeConfig
    from harness_lm.pipeline import RAGPipeline

    output = Path(args.output) if args.output else Paths().clinical_eval_results.with_name(SMOKE_OUTPUT_NAME)
    edge = EdgeConfig()
    with tempfile.TemporaryDirectory(prefix="clinical_smoke_") as tmp:
        data_paths = make_smoke_root(Path(tmp), seed=args.seed)

        def settings_for(model: str) -> GenerationSettings:
            # relative GGUF path: provenance hashes nothing and never names the temp root
            s = edge.generation_settings(model, data_paths)
            return GenerationSettings(
                **{**s.__dict__, "model_path": Path(s.resolved_model_path().name), "n_threads": 1, "n_gpu_layers": 0}
            )

        engines = {m: SmokeEngine(m, settings_for(m)) for m in ("phi2", "qwen_med")}
        encoder = SmokeEncoder()
        pipelines = {
            False: RAGPipeline(encoder),
            True: RAGPipeline(encoder, reranker=SmokeReranker()),
        }
        return run(
            args,
            argv,
            data_paths=data_paths,
            engine_for=lambda model: engines.get(model),
            pipeline_for=lambda cfg: pipelines[bool(cfg["use_reranker"])],
            settings_for=settings_for,
            index_dir_for=None,
            encoder_info=lambda: {"key": encoder.key, "onnx_sha256": None, "max_length": encoder.max_length},
            output=output,
            smoke=True,
        )


# ------------------------------------------------------------------------------------------------ CLI
def _positive_int(value: str) -> int:
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return n


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog=PROG, description="MedMCQA validation clinical RAG evaluation (one-factor).")
    p.add_argument("--limit", type=_positive_int, default=DEFAULT_CLINICAL_LIMIT, help="seeded sample size (500)")
    p.add_argument("--seed", type=int, default=42, help="sampling seed (42)")
    p.add_argument("--configs", default="all", help="all | phi2 | comma-separated config names")
    p.add_argument("--top-k", type=_positive_int, default=None, help="override the pre-registered top_k (3)")
    p.add_argument("--encoder", default=None, help="override the pre-registered encoder (medqa_ft)")
    p.add_argument("--output", type=Path, default=None, help="results JSON (default Paths.clinical_eval_results)")
    p.add_argument("--smoke", action="store_true", help="fake engine + tiny generated corpora in a temp root")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    apply_offline_env()
    argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(argv)
    try:
        select_configs(args.configs)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    try:
        return run_smoke(args, argv) if args.smoke else run_real(args, argv)
    except LeakageError as exc:
        print(f"Leakage check failed: {exc}", file=sys.stderr)
        return 1
    except HarnessError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
