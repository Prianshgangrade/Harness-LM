"""PubMedQA (pqa_labeled) yes/no/maybe evaluation: reading comprehension (oracle-context pool).

This is NOT open-domain QA (context/04 §1): the retrieval corpus is the `contexts` paragraphs of ALL 1,000
pqa_labeled rows (joined per PMID; never the explanatory answer text or `final_decision`, which state the answer), so every
question's own abstract competes with 999 distractors. The passage text is built here from `contexts` only (never
with the context-plus-answer row helper). A seeded subset of questions (--limit,
default 200) is evaluated:

* retrieval: hit@k = the question's own PMID is among the top-k retrieved abstracts (Wilson 95% CI);
* generation: the shared `LlamaCppGenerator` (Phi-2) answers greedily (temperature 0.0, fixed seed) from a
  yes/no/maybe prompt whose passages are fitted to n_ctx with the generator's tokenizer; parsed with
  `generation.parse_yes_no_maybe` (unparseable = wrong + parse failure); accuracy with Wilson 95% CI;
* majority-class baseline on the evaluated subset.

Results go to `Paths().pubmedqa_eval_results` via `evaluation.write_results` (per-question predictions in the
sibling `.predictions.jsonl`). `--no-generate` reports retrieval only.

Usage:
    python scripts/eval_pubmedqa.py [--limit 200] [--seed 42] [--top-k 3] [--mode hybrid|semantic|bm25]
                                    [--encoder medqa_ft|distilled] [--no-generate] [--output PATH]
"""

from __future__ import annotations

import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

import argparse
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

PUBMEDQA_REPO = "qiaojin/PubMedQA"
PUBMEDQA_CONFIG = "pqa_labeled"
PUBMEDQA_PARQUET = "pqa_labeled/train-00000-of-00001.parquet"
LABELS = ("yes", "no", "maybe")
EVALUATION_TYPE = "reading-comprehension (oracle-context pool)"
CORPUS_FIELDS = ("contexts",)
_INSTRUCTION = (
    "Answer the biomedical research question using the context provided below. "
    "Reply with exactly one word: yes, no or maybe."
)


@dataclass(frozen=True)
class PubMedQAItem:
    """One pqa_labeled question. `key`/`answer_idx` give it the surface `evaluation.evaluate_mcq` scores."""

    pmid: str
    question: str
    contexts: tuple[str, ...]
    label: str

    @property
    def key(self) -> str:
        return self.pmid

    @property
    def answer_idx(self) -> str:
        return self.label


# ------------------------------------------------------------------------------------------------ dataset
def _as_list(value: Any) -> list:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    return list(value)  # list, tuple or numpy array (parquet)


def normalise_row(row: Mapping) -> PubMedQAItem:
    """Convert one raw pqa_labeled row (`pubid`, `question`, `context.contexts`, `final_decision`).

    Only `context.contexts` becomes passage text; `final_decision` is the gold label and no explanatory answer text is indexed.
    """
    context = row.get("context") or {}
    contexts = _as_list(context.get("contexts") if isinstance(context, Mapping) else context)
    label = str(row["final_decision"]).strip().lower()
    if label not in LABELS:
        raise ValueError(f"PubMedQA row {row.get('pubid')!r}: unexpected final_decision {label!r}.")
    return PubMedQAItem(
        pmid=str(row["pubid"]).strip(),
        question=str(row["question"]).strip(),
        contexts=tuple(str(c).strip() for c in contexts if str(c).strip()),
        label=label,
    )


def load_pubmedqa() -> list[PubMedQAItem]:
    """All 1,000 pqa_labeled rows (HF `datasets`; falls back to the Hub parquet file if that fails)."""
    try:
        from datasets import load_dataset

        rows: Iterable[Mapping] = load_dataset(PUBMEDQA_REPO, PUBMEDQA_CONFIG, split="train")
        return [normalise_row(r) for r in rows]
    except Exception as exc:  # datasets 5.x dropped script datasets; read the parquet directly
        print(f"datasets.load_dataset failed ({exc}); reading the parquet file from the Hub instead.")
        import pandas as pd
        from huggingface_hub import hf_hub_download

        local = hf_hub_download(PUBMEDQA_REPO, PUBMEDQA_PARQUET, repo_type="dataset")
        return [normalise_row(r) for r in pd.read_parquet(local).to_dict(orient="records")]


# ------------------------------------------------------------------------------------------------ pure helpers
def build_corpus(items: Sequence[PubMedQAItem]) -> dict[str, str]:
    """PMID -> joined context paragraphs, for every item (first occurrence of a PMID wins, order preserved)."""
    corpus: dict[str, str] = {}
    for item in items:
        if item.pmid not in corpus and item.contexts:
            corpus[item.pmid] = " ".join(item.contexts)
    return corpus


def hit_at_k(ranked_pmids: Sequence[str], gold_pmid: str, k: int) -> bool:
    """True if `gold_pmid` is among the first `k` retrieved PMIDs."""
    if k < 1:
        raise ValueError("k must be >= 1.")
    return gold_pmid in list(ranked_pmids)[:k]


def majority_baseline(labels: Sequence[str]) -> dict:
    """Most frequent label (ties: alphabetical) and the accuracy of always predicting it."""
    counts = Counter(labels)
    if not counts:
        return {"label": None, "accuracy": 0.0}
    label, count = min(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    return {"label": label, "accuracy": count / len(labels)}


def build_yes_no_maybe_prompt(question: str, passages: Sequence[str]) -> str:
    """Phi-2 instruct prompt asking for a one-word yes/no/maybe answer from the `[Document n]` context.

    Question and passages are untrusted text and are neutralised (`prompts.neutralize_untrusted`) first.
    """
    from harness_lm.prompts import neutralize_untrusted, render_context_block

    q = neutralize_untrusted(question).strip()
    return f"Instruct: {_INSTRUCTION}\n{render_context_block(passages)}Question: {q}\nOutput:"


def fit_prompt(question: str, passages: Sequence[str], generator: Any, max_tokens: int, margin: int) -> str:
    """Prompt whose passages fit `n_ctx - max_tokens - scaffold - margin` tokens of the generator's tokenizer."""
    from harness_lm.prompts import fit_passages_to_budget

    count = generator.count_tokens
    n_ctx = int(generator.n_ctx)
    budget = n_ctx - max_tokens - count(build_yes_no_maybe_prompt(question, ())) - margin
    fitted = fit_passages_to_budget(list(passages), count, budget)
    prompt = build_yes_no_maybe_prompt(question, fitted)
    while fitted and count(prompt) + max_tokens > n_ctx:
        fitted = fitted[:-1]
        prompt = build_yes_no_maybe_prompt(question, fitted)
    return prompt


def run_pubmedqa_eval(
    items: Sequence[PubMedQAItem],
    encoder: Any,
    generator: Any = None,
    *,
    limit: int | None = 200,
    seed: int = 42,
    top_k: int = 3,
    mode: str = "hybrid",
    index_type: str = "hnsw",
    generation_settings: Any = None,
) -> dict:
    """Index all contexts, evaluate a seeded subset; returns the results payload (predictions included)."""
    from harness_lm.config import GenerationSettings, RetrievalSettings
    from harness_lm.evaluation import evaluate_mcq, sample_examples, wilson_interval
    from harness_lm.generation import parse_yes_no_maybe
    from harness_lm.pipeline import RAGPipeline
    from harness_lm.prompts import STOP_MCQ

    gs = generation_settings or GenerationSettings()
    corpus = build_corpus(items)
    pmids, docs = list(corpus), list(corpus.values())
    pipeline = RAGPipeline(encoder, RetrievalSettings(index_type=index_type, mode=mode, top_k=top_k))
    pipeline.index_corpus(docs)

    subset = [it for it in sample_examples(list(items), limit, seed) if it.pmid in corpus]
    hits: list[bool] = []

    def retrieve(item: PubMedQAItem) -> list[str]:
        results = pipeline.retrieve(item.question, top_k=top_k, mode=mode, use_reranker=False)
        ranked = [pmids[int(r["index"])] for r in results]
        hits.append(hit_at_k(ranked, item.pmid, top_k))
        return [str(r["text"]) for r in results]

    generation = None
    if generator is not None:

        def predict(item: PubMedQAItem) -> tuple[str | None, str]:
            prompt = fit_prompt(
                item.question, retrieve(item), generator, int(gs.mcq_max_tokens), int(gs.context_safety_margin)
            )
            raw = str(generator.generate(prompt, max_tokens=int(gs.mcq_max_tokens), temperature=0.0, stop=STOP_MCQ))
            return parse_yes_no_maybe(raw), raw

        generation = evaluate_mcq(predict, subset)
        for pred, hit in zip(generation["predictions"], hits, strict=True):
            pred["retrieval_hit"] = hit
    else:
        for item in subset:
            retrieve(item)

    n_hits = sum(hits)
    return {
        "dataset": f"{PUBMEDQA_REPO} {PUBMEDQA_CONFIG}",
        "evaluation_type": EVALUATION_TYPE,
        "corpus_documents": len(docs),
        "corpus_fields": list(CORPUS_FIELDS),
        "n": len(subset),
        "seed": seed,
        "limit": limit,
        "retrieval": {
            "mode": mode,
            "top_k": top_k,
            "index_type": index_type,
            "hit_at_k": n_hits / len(hits) if hits else 0.0,
            "hit_ci95": list(wilson_interval(n_hits, len(hits))),
        },
        "majority_baseline": majority_baseline([it.label for it in subset]),
        "generation": generation,
    }


# ------------------------------------------------------------------------------------------------ entry point
def make_generator(settings: Any) -> Any:
    """The shared Phi-2 generator (tests replace this with a fake)."""
    from harness_lm.generation import LlamaCppGenerator

    return LlamaCppGenerator(settings)


def build_parser() -> argparse.ArgumentParser:
    """Command-line interface of the script."""
    p = argparse.ArgumentParser(description="PubMedQA pqa_labeled RAG evaluation (corpus = all 1,000 abstracts).")
    p.add_argument("--limit", type=int, default=200, help="seeded subset of questions to evaluate (default 200)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--top-k", type=int, default=3)
    p.add_argument("--mode", choices=("hybrid", "semantic", "bm25"), default="hybrid")
    p.add_argument("--index-type", choices=("hnsw", "flat"), default="hnsw")
    p.add_argument("--encoder", default=None, help="student key (default: preferred available INT8 student)")
    p.add_argument("--no-generate", action="store_true", help="retrieval hit@k only (no Phi-2)")
    p.add_argument("--output", type=Path, default=None, help="results JSON (default Paths().pubmedqa_eval_results)")
    return p


def main(argv: list[str] | None = None) -> int:
    """Run the evaluation; returns the process exit code."""
    args = build_parser().parse_args(argv)
    if args.limit < 1 or args.top_k < 1:
        print("error: --limit and --top-k must be >= 1", file=sys.stderr)
        return 2

    from harness_lm.config import GenerationSettings, Paths, available_student_variants, default_student_variant
    from harness_lm.evaluation import build_provenance, write_results
    from harness_lm.generation import GeneratorUnavailableError
    from harness_lm.onnx_utils import OnnxEncoder

    paths = Paths()
    try:
        if args.encoder:
            variants = available_student_variants(paths)
            if args.encoder not in variants:
                print(f"error: encoder {args.encoder!r} not available; found {sorted(variants)}", file=sys.stderr)
                return 1
            variant = variants[args.encoder]
        else:
            variant = default_student_variant(paths)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    encoder = OnnxEncoder.from_variant(variant)

    gs = GenerationSettings()
    generator = None
    if not args.no_generate:
        try:
            generator = make_generator(gs)
        except (FileNotFoundError, GeneratorUnavailableError) as exc:
            print(f"error: generator unavailable ({exc}); rerun with --no-generate for retrieval only", file=sys.stderr)
            return 1

    try:
        items = load_pubmedqa()
    except Exception as exc:
        print(f"error: could not load PubMedQA: {exc}", file=sys.stderr)
        return 1
    print(f"Loaded {len(items)} pqa_labeled rows; evaluating {min(args.limit, len(items))} (seed {args.seed}).")

    payload = run_pubmedqa_eval(
        items,
        encoder,
        generator,
        limit=args.limit,
        seed=args.seed,
        top_k=args.top_k,
        mode=args.mode,
        index_type=args.index_type,
        generation_settings=gs,
    )
    r = payload["retrieval"]
    print(f"PubMedQA {EVALUATION_TYPE}: corpus {payload['corpus_documents']} abstracts; n={payload['n']}")
    print(f"Retrieval hit@{r['top_k']} ({r['mode']}): {r['hit_at_k']:.3f}  95% CI {r['hit_ci95']}")
    mb = payload["majority_baseline"]
    print(f"Majority-class baseline ({mb['label']}): {mb['accuracy']:.3f}")
    if payload["generation"] is not None:
        g = payload["generation"]
        print(f"Accuracy {g['accuracy']:.3f}  95% CI {g['ci95']}  parse failures {g['parse_failures']}")

    command = " ".join(["python", "scripts/eval_pubmedqa.py", *(argv if argv is not None else sys.argv[1:])])
    provenance = build_provenance(command, variant_info(encoder, variant), None if generator is None else gs)
    out = write_results(args.output or paths.pubmedqa_eval_results, payload, provenance)
    print(f"Wrote {out}")
    return 0


def variant_info(encoder: Any, variant: Any) -> dict:
    """Provenance encoder block for the evaluated student."""
    from harness_lm.onnx_utils import file_sha256

    return {"key": variant.key, "onnx_sha256": file_sha256(variant.onnx_path), "max_length": encoder.max_length}


if __name__ == "__main__":
    raise SystemExit(main())
