"""Distil the BGE-Large teacher into the MiniLM student on BEIR NFCorpus, select on dev, report on test once.

Data (context/04 section 1): train on `beir/nfcorpus/train`, select checkpoints on `beir/nfcorpus/dev`, report
on `beir/nfcorpus/test` exactly once, after selection. Datasets are read with `ir_datasets`; any loading error
stops the script with exit code 1 (there is no silent synthetic fallback). `--synthetic` builds a tiny
deterministic train/dev/test set for smoke tests and writes under `Paths().outputs_dir / "harness_lm_synthetic"`
only - never over the shipped artifacts in `Paths().distill_dir`.

Teacher (`config.TEACHER_MODEL`, BGE convention via `harness_lm.training.teacher_encode`: CLS pooling, L2, query
instruction on queries only) encodes every train query and every corpus passage ONCE; the embeddings stay in
memory (and, with `--teacher-cache-dir`, on disk keyed by `training.teacher_cache_key`). Teacher-mined hard
negatives are sampled from the teacher's top-ranked non-relevant passages.

Student (`config.STUDENT_BASE_MODEL`, mean pooling):
    phase 1 (`--phase1-epochs`)  relational KD: KL(teacher || student) over in-batch query -> (pos + neg) scores
    phase 2 (`--phase2-epochs`)  MNRL (in-batch + hard negative, false negatives masked) + `--kd-weight` * KD
AdamW + linear warm-up schedule per phase (total steps = optimizer_steps_per_epoch * epochs), gradient clipping,
gradient accumulation (`--grad-accum`, last window scaled by its real size), AMP + GradScaler on CUDA only.

Selection: dev MRR@10 of the untouched student (baseline) and after every epoch of both phases; the best of all
of them (baseline included) is restored before export. If training never beats the baseline, the base weights
are exported and the script says so. Then: save `student_hf`, export FP32 ONNX + INT8 (via
`onnx_utils.export_and_quantize_encoder`), and evaluate once on test: teacher, base student, best FP32 student,
INT8 ONNX student - all with the same query/passage max lengths. Writes `training_metrics.json`
(schema harness-lm.distill.v2, context/03 section 6), `best_metrics.json`, and merges sizes into
`artifact_sizes.json`.

    python scripts/distill.py                                  # real run (GPU recommended)
    python scripts/distill.py --synthetic --device cpu         # smoke run, writes outputs/<synthetic dir>
"""

from __future__ import annotations

import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

import argparse
import json
import math
import os
import random
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

SCHEMA = "harness-lm.distill.v2"
SYNTHETIC_DIRNAME = "harness_lm_synthetic"
DEFAULT_TRAIN_DATASET = "beir/nfcorpus/train"
DEFAULT_DEV_DATASET = "beir/nfcorpus/dev"
DEFAULT_TEST_DATASET = "beir/nfcorpus/test"
PHASE1 = "phase1-kd"
PHASE2 = "phase2-contrastive"
BASELINE = "baseline"
QUANTIZATION_LABEL = "dynamic QInt8 per-channel"
EVAL_K = 10


class DatasetLoadError(RuntimeError):
    """A train/dev/test dataset could not be loaded (missing package, network, empty split, ...)."""


# ------------------------------------------------------------------------------------------------ data model
@dataclass
class RetrievalSplit:
    """One retrieval split: queries, the passage corpus and graded relevance judgements."""

    name: str
    queries: dict[str, str]
    corpus: dict[str, str]
    qrels: dict[str, dict[str, int]] = field(default_factory=dict)

    def positives(self, qid: str) -> list[str]:
        """Doc ids judged relevant (grade > 0) for `qid` that exist in the corpus, sorted by grade desc."""
        judged = self.qrels.get(qid, {})
        docs = [d for d, g in judged.items() if g > 0 and d in self.corpus]
        return sorted(docs, key=lambda d: (-judged[d], d))

    def judged_queries(self) -> list[str]:
        """Query ids with at least one relevant passage in the corpus (others cannot be scored)."""
        return [q for q in self.queries if self.positives(q)]

    def subset(self, qids: Sequence[str]) -> RetrievalSplit:
        """Same corpus, only the given queries."""
        keep = list(qids)
        return RetrievalSplit(
            self.name,
            {q: self.queries[q] for q in keep},
            self.corpus,
            {q: self.qrels.get(q, {}) for q in keep},
        )


def _clean(text: Any) -> str:
    return " ".join(str(text or "").split())


def _doc_text(doc: Any) -> str:
    title = _clean(getattr(doc, "title", ""))
    body = _clean(getattr(doc, "text", None) if hasattr(doc, "text") else doc[1])
    return f"{title}. {body}" if title and body else (title or body)


def _query_text(query: Any) -> str:
    return _clean(getattr(query, "text", None) if hasattr(query, "text") else query[1])


def load_ir_dataset(name: str) -> RetrievalSplit:
    """Load one `ir_datasets` split (docs, queries, qrels); `DatasetLoadError` with a clear reason on failure.

    Only queries with at least one relevant passage in the corpus are kept.
    """
    try:
        import ir_datasets
    except ImportError as exc:
        raise DatasetLoadError(
            "the 'ir_datasets' package is not installed (pip install -e \".[train]\" or pip install ir_datasets)"
        ) from exc
    try:
        dataset = ir_datasets.load(name)
        corpus = {str(d.doc_id): _doc_text(d) for d in dataset.docs_iter()}
        queries = {str(q.query_id): _query_text(q) for q in dataset.queries_iter()}
        qrels: dict[str, dict[str, int]] = {}
        for r in dataset.qrels_iter():
            qrels.setdefault(str(r.query_id), {})[str(r.doc_id)] = int(r.relevance)
    except Exception as exc:  # network, cache, parse errors: all fatal, reported by main()
        raise DatasetLoadError(f"{type(exc).__name__}: {exc}") from exc
    split = RetrievalSplit(name, queries, {k: v for k, v in corpus.items() if v}, qrels)
    judged = split.judged_queries()
    if not judged:
        raise DatasetLoadError(f"dataset {name!r} has no query with a relevant passage in its corpus")
    return split.subset(judged)


# Synthetic smoke-test data: (topic, [(phrase, passage), ...]); queries are built from the phrase with a
# split-specific template, so train/dev/test never share a query text while sharing one corpus (like NFCorpus).
_SYNTHETIC_TOPICS: tuple[tuple[str, tuple[tuple[str, str], ...]], ...] = (
    (
        "heart",
        (
            (
                "beta blockers after a heart attack",
                "Beta blockers lower the heart rate and reduce deaths after a heart attack.",
            ),
            ("statins and cholesterol", "Statins reduce blood cholesterol and the risk of coronary heart disease."),
            (
                "atrial fibrillation and stroke",
                "Atrial fibrillation raises stroke risk and is treated with blood thinners.",
            ),
        ),
    ),
    (
        "kidney",
        (
            ("kidney stones and water", "Drinking more water helps prevent painful kidney stones from forming."),
            ("dialysis for kidney failure", "Dialysis filters the blood when the kidneys have failed."),
            ("salt and chronic kidney disease", "Lower salt intake slows the progression of chronic kidney disease."),
        ),
    ),
    (
        "diabetes",
        (
            ("insulin for type one diabetes", "People with type one diabetes need insulin injections every day."),
            ("metformin and blood sugar", "Metformin lowers blood sugar in type two diabetes."),
            ("exercise and insulin sensitivity", "Regular exercise improves insulin sensitivity and glucose control."),
        ),
    ),
    (
        "nutrition",
        (
            ("vitamin d and bone health", "Vitamin D helps the body absorb calcium and keeps bones strong."),
            ("fiber and digestion", "Dietary fiber from vegetables and grains supports healthy digestion."),
            ("iron deficiency anemia", "Iron deficiency causes anemia with fatigue and pale skin."),
        ),
    ),
    (
        "infection",
        (
            (
                "antibiotics for bacterial pneumonia",
                "Bacterial pneumonia is treated with antibiotics such as amoxicillin.",
            ),
            ("vaccines and influenza", "The yearly influenza vaccine lowers the chance of catching the flu."),
            ("hand washing and infection", "Washing hands with soap prevents the spread of many infections."),
        ),
    ),
    (
        "sleep",
        (
            ("melatonin and sleep onset", "Melatonin can shorten the time it takes to fall asleep."),
            ("sleep apnea and snoring", "Obstructive sleep apnea causes loud snoring and daytime sleepiness."),
            ("caffeine and insomnia", "Drinking coffee late in the day can cause insomnia."),
        ),
    ),
    (
        "cancer",
        (
            ("smoking and lung cancer", "Smoking tobacco is the main cause of lung cancer."),
            ("sunscreen and skin cancer", "Sunscreen protects the skin from ultraviolet light and skin cancer."),
            ("screening for colon cancer", "Colonoscopy screening finds colon cancer early when it is treatable."),
        ),
    ),
    (
        "mental",
        (
            ("exercise and depression", "Physical activity can reduce symptoms of mild depression."),
            ("therapy for anxiety", "Cognitive behavioral therapy is an effective treatment for anxiety."),
            ("stress and blood pressure", "Chronic stress can raise blood pressure over time."),
        ),
    ),
)
_SYNTHETIC_TEMPLATES: dict[str, tuple[str, ...]] = {
    "train": ("how do {p} relate", "evidence about {p}", "{p} explained"),
    "dev": ("what is known about {p}",),
    "test": ("clinical facts on {p}",),
}


def build_synthetic_splits() -> tuple[RetrievalSplit, RetrievalSplit, RetrievalSplit]:
    """Deterministic tiny train/dev/test splits sharing one corpus, with different query texts per split.

    Each query's own passage has grade 2, the other passages of its topic grade 1.
    """
    corpus: dict[str, str] = {}
    topic_docs: dict[str, list[str]] = {}
    phrases: list[tuple[str, str, str]] = []  # (doc_id, topic, phrase)
    for topic, docs in _SYNTHETIC_TOPICS:
        for i, (phrase, passage) in enumerate(docs):
            doc_id = f"{topic}-{i}"
            corpus[doc_id] = passage
            topic_docs.setdefault(topic, []).append(doc_id)
            phrases.append((doc_id, topic, phrase))
    splits = []
    for split, templates in _SYNTHETIC_TEMPLATES.items():
        queries: dict[str, str] = {}
        qrels: dict[str, dict[str, int]] = {}
        for doc_id, topic, phrase in phrases:
            for t_idx, template in enumerate(templates):
                qid = f"{split}-{doc_id}-{t_idx}"
                queries[qid] = template.format(p=phrase)
                qrels[qid] = {d: (2 if d == doc_id else 1) for d in topic_docs[topic]}
        splits.append(RetrievalSplit(f"synthetic/{split}", queries, dict(corpus), qrels))
    return splits[0], splits[1], splits[2]


def load_datasets(args: argparse.Namespace) -> tuple[RetrievalSplit, RetrievalSplit, RetrievalSplit]:
    """Train/dev/test splits: synthetic, or the three `ir_datasets` names (errors propagate)."""
    if args.synthetic:
        return build_synthetic_splits()
    return load_ir_dataset(args.train_dataset), load_ir_dataset(args.dev_dataset), load_ir_dataset(args.test_dataset)


def _limit_queries(split: RetrievalSplit, limit: int | None, seed: int) -> RetrievalSplit:
    """Seeded subset of at most `limit` judged queries (order preserved)."""
    qids = split.judged_queries()
    if limit is not None and limit < len(qids):
        chosen = sorted(random.Random(seed).sample(range(len(qids)), limit))
        qids = [qids[i] for i in chosen]
    return split.subset(qids)


# ------------------------------------------------------------------------------------------------ metrics
def ndcg_at_k(ranked: Sequence[str], grades: Mapping[str, int], k: int = EVAL_K) -> float:
    """nDCG@k with linear gains (trec_eval / BEIR convention): sum(g / log2(rank + 1)) / ideal."""
    dcg = sum(
        float(grades.get(d, 0)) / math.log2(i + 2) for i, d in enumerate(list(ranked)[:k]) if grades.get(d, 0) > 0
    )
    ideal_gains = sorted((float(g) for g in grades.values() if g > 0), reverse=True)[:k]
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal_gains))
    return dcg / idcg if idcg > 0 else 0.0


def rank_corpus(query_emb: np.ndarray, doc_emb: np.ndarray, doc_ids: Sequence[str], k: int = EVAL_K) -> list[list[str]]:
    """Top-k doc ids per query by inner product of (unit-norm) embeddings; ties broken by corpus order."""
    q = np.asarray(query_emb, dtype=np.float32)
    d = np.asarray(doc_emb, dtype=np.float32)
    out: list[list[str]] = []
    for start in range(0, q.shape[0], 256):
        scores = q[start : start + 256] @ d.T
        top = np.argsort(-scores, axis=1, kind="stable")[:, :k]
        out.extend([[doc_ids[j] for j in row] for row in top])
    return out


def retrieval_metrics(rankings: Sequence[Sequence[str]], split: RetrievalSplit, qids: Sequence[str]) -> dict:
    """`{"mrr_at_10", "ndcg_at_10"}` (relevant = grade > 0) for rankings aligned with `qids`."""
    from harness_lm.evaluation import mrr_at_k

    relevants = [set(split.positives(q)) for q in qids]
    ndcg = [ndcg_at_k(r, split.qrels.get(q, {}), EVAL_K) for r, q in zip(rankings, qids, strict=True)]
    return {
        "mrr_at_10": float(mrr_at_k(rankings, relevants, EVAL_K)),
        "ndcg_at_10": float(np.mean(ndcg)) if ndcg else 0.0,
    }


EncodeFn = Callable[[Sequence[str], bool], np.ndarray]  # (texts, is_query) -> unit-norm rows


def evaluate_split(encode: EncodeFn, split: RetrievalSplit) -> dict:
    """Rank the split's full corpus for each of its judged queries; MRR@10 / nDCG@10 plus counts."""
    qids = split.judged_queries()
    doc_ids = list(split.corpus)
    doc_emb = encode([split.corpus[d] for d in doc_ids], False)
    query_emb = encode([split.queries[q] for q in qids], True)
    metrics = retrieval_metrics(rank_corpus(query_emb, doc_emb, doc_ids), split, qids)
    metrics.update({"n_queries": len(qids), "n_docs": len(doc_ids)})
    return metrics


def hf_encode_fn(model: Any, tokenizer: Any, *, device: Any, args: argparse.Namespace, teacher: bool) -> EncodeFn:
    """Encoder callback for a HF model: teacher = BGE convention (CLS + instruction), student = mean pooling."""
    from harness_lm import training

    def encode(texts: Sequence[str], is_query: bool) -> np.ndarray:
        max_length = args.query_max_length if is_query else args.passage_max_length
        if teacher:
            emb = training.teacher_encode(
                model,
                tokenizer,
                list(texts),
                is_query=is_query,
                device=device,
                max_length=max_length,
                batch_size=args.eval_batch_size,
            )
        else:
            emb = training.encode_hf(
                model,
                tokenizer,
                list(texts),
                device=device,
                max_length=max_length,
                batch_size=args.eval_batch_size,
                pooling="mean",
                normalize=True,
            )
        return emb.float().cpu().numpy()

    return encode


def onnx_encode_fn(onnx_path: Path, tokenizer_dir: Path, args: argparse.Namespace) -> EncodeFn:
    """Encoder callback for an exported ONNX student, with the same query/passage max lengths as PyTorch."""
    from harness_lm.onnx_utils import OnnxEncoder

    by_kind = {
        True: OnnxEncoder(onnx_path, tokenizer_dir, max_length=args.query_max_length, batch_size=args.eval_batch_size),
        False: OnnxEncoder(
            onnx_path, tokenizer_dir, max_length=args.passage_max_length, batch_size=args.eval_batch_size
        ),
    }

    def encode(texts: Sequence[str], is_query: bool) -> np.ndarray:
        return by_kind[bool(is_query)].encode(list(texts))

    return encode


def evaluate_dev(model: Any, tokenizer: Any, split: RetrievalSplit, *, device: Any, args: argparse.Namespace) -> dict:
    """Selection metric of the current student on the dev split (`mrr_at_10` decides). Leaves the model in eval mode."""
    model.eval()
    return evaluate_split(hf_encode_fn(model, tokenizer, device=device, args=args, teacher=False), split)


# ------------------------------------------------------------------------------------------------ teacher cache
@dataclass
class TeacherCache:
    """Teacher embeddings (CPU float32) for every train query and corpus passage, encoded once."""

    query_index: dict[str, int]
    query_emb: Any
    doc_index: dict[str, int]
    doc_emb: Any


def _teacher_block(
    model: Any,
    tokenizer: Any,
    texts: list[str],
    *,
    is_query: bool,
    device: Any,
    max_length: int,
    batch_size: int,
    model_name: str,
    cache_dir: Path | None,
) -> Any:
    """Teacher embeddings for `texts`, read from / written to `cache_dir` when given (keyed by teacher_cache_key)."""
    import torch

    from harness_lm import training
    from harness_lm.config import BGE_QUERY_INSTRUCTION

    key = training.teacher_cache_key(
        training.digest_texts(texts), model_name, max_length, "cls", BGE_QUERY_INSTRUCTION if is_query else None
    )
    path = cache_dir / f"teacher_{'q' if is_query else 'p'}_{key[:32]}.pt" if cache_dir is not None else None
    if path is not None and path.is_file():
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if payload.get("key") == key and payload["emb"].shape[0] == len(texts):
            print(f"  teacher cache hit: {path.name}")
            return payload["emb"].float()
    emb = training.teacher_encode(
        model, tokenizer, texts, is_query=is_query, device=device, max_length=max_length, batch_size=batch_size
    )
    emb = emb.float().cpu()
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        torch.save({"key": key, "emb": emb}, tmp)
        os.replace(tmp, path)
    return emb


def build_teacher_cache(
    model: Any, tokenizer: Any, split: RetrievalSplit, *, device: Any, args: argparse.Namespace
) -> TeacherCache:
    """Encode all train queries (CLS + instruction) and all corpus passages (CLS) with the teacher, once."""
    qids = list(split.queries)
    dids = list(split.corpus)
    common = {
        "device": device,
        "batch_size": args.teacher_batch_size,
        "model_name": str(args.teacher_model),
        "cache_dir": args.teacher_cache_dir,
    }
    q_emb = _teacher_block(
        model, tokenizer, [split.queries[q] for q in qids], is_query=True, max_length=args.query_max_length, **common
    )
    d_emb = _teacher_block(
        model, tokenizer, [split.corpus[d] for d in dids], is_query=False, max_length=args.passage_max_length, **common
    )
    return TeacherCache({q: i for i, q in enumerate(qids)}, q_emb, {d: i for i, d in enumerate(dids)}, d_emb)


def mine_negative_pools(split: RetrievalSplit, cache: TeacherCache, depth: int) -> dict[str, list[str]]:
    """Per train query: the teacher's top-`depth` passages that are not judged relevant (hard-negative pool)."""
    doc_ids = list(cache.doc_index)
    pools: dict[str, list[str]] = {}
    qids = split.judged_queries()
    for start in range(0, len(qids), 256):
        chunk = qids[start : start + 256]
        q = cache.query_emb[[cache.query_index[x] for x in chunk]]
        scores = (q @ cache.doc_emb.T).numpy()
        order = np.argsort(-scores, axis=1, kind="stable")
        for row, qid in enumerate(chunk):
            judged = set(split.qrels.get(qid, {}))  # any judged doc (even grade 0) is excluded: may be relevant
            pool: list[str] = []
            for j in order[row]:
                d = doc_ids[j]
                if d not in judged:
                    pool.append(d)
                    if len(pool) >= depth:
                        break
            pools[qid] = pool
    return pools


def make_triplets(
    split: RetrievalSplit, pools: Mapping[str, list[str]], rng: random.Random, negatives: str
) -> list[tuple[str, str, str]]:
    """One (query, positive, negative) triplet per train query for one epoch, shuffled with `rng`."""
    doc_ids = list(split.corpus)
    triplets: list[tuple[str, str, str]] = []
    for qid in split.judged_queries():
        positives = split.positives(qid)
        judged = set(split.qrels.get(qid, {}))
        pos = rng.choice(positives)
        pool = pools.get(qid) or []
        if negatives == "teacher-hard" and pool:
            neg = rng.choice(pool)
        else:
            candidates = [d for d in doc_ids if d not in judged]
            if not candidates:
                continue
            neg = rng.choice(candidates)
        triplets.append((qid, pos, neg))
    rng.shuffle(triplets)
    return triplets


# ------------------------------------------------------------------------------------------------ training
def train_epoch(
    phase: str,
    model: Any,
    tokenizer: Any,
    split: RetrievalSplit,
    triplets: Sequence[tuple[str, str, str]],
    cache: TeacherCache,
    optimizer: Any,
    scheduler: Any,
    scaler: Any,
    *,
    device: Any,
    use_amp: bool,
    args: argparse.Namespace,
) -> float:
    """One epoch of `phase` over `triplets`; returns the mean (unscaled) micro-batch loss."""
    import torch

    from harness_lm import training

    model.train()
    batches = [triplets[i : i + args.batch_size] for i in range(0, len(triplets), args.batch_size)]
    num_batches = len(batches)
    losses: list[float] = []
    optimizer.zero_grad(set_to_none=True)
    for i, batch in enumerate(batches):
        qids = [t[0] for t in batch]
        pos_ids = [t[1] for t in batch]
        neg_ids = [t[2] for t in batch]
        q_texts = [split.queries[q] for q in qids]
        pos_texts = [split.corpus[d] for d in pos_ids]
        neg_texts = [split.corpus[d] for d in neg_ids]
        s_q = training.encode_hf(
            model,
            tokenizer,
            q_texts,
            device=device,
            max_length=args.query_max_length,
            batch_size=len(q_texts),
            pooling="mean",
            grad=True,
            amp=use_amp,
        )
        s_p = training.encode_hf(
            model,
            tokenizer,
            pos_texts + neg_texts,
            device=device,
            max_length=args.passage_max_length,
            batch_size=2 * len(batch),
            pooling="mean",
            grad=True,
            amp=use_amp,
        )
        t_q = cache.query_emb[[cache.query_index[q] for q in qids]].to(device)
        t_p = cache.doc_emb[[cache.doc_index[d] for d in pos_ids + neg_ids]].to(device)
        kd = training.relational_kd_loss(s_q, s_p, t_q, t_p, temperature=args.temperature)
        if phase == PHASE1:
            loss = kd
        else:
            n = len(batch)
            # NFCorpus has dense judgments: another row's positive / hard negative may be judged relevant to
            # this row's query. Mask those columns too (besides the text-equality masking in mnrl_loss).
            cand_ids = pos_ids + neg_ids
            judged_relevant = torch.tensor(
                [[split.qrels.get(q, {}).get(d, 0) > 0 for d in cand_ids] for q in qids],
                dtype=torch.bool,
                device=s_q.device,
            )
            contrastive = training.mnrl_loss(
                s_q,
                s_p[:n],
                [s_p[n:]],
                pos_texts,
                [[t] for t in neg_texts],
                temperature=args.temperature,
                extra_mask=judged_relevant,
            )
            loss = contrastive + args.kd_weight * kd
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss in {phase} at batch {i}: {loss.item()}")
        losses.append(float(loss.detach().item()))
        scaler.scale(loss / training.accumulation_divisor(i, num_batches, args.grad_accum)).backward()
        if (i + 1) % args.grad_accum == 0 or i == num_batches - 1:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            scale_before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            if not use_amp or scaler.get_scale() >= scale_before:  # skip the LR step when AMP skipped the update
                scheduler.step()
    return float(np.mean(losses)) if losses else 0.0


def _resolve_device(choice: str) -> Any:
    import torch

    if choice == "cuda" and not torch.cuda.is_available():
        raise ValueError("--device cuda requested but CUDA is not available")
    if choice == "auto":
        choice = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(choice)


# ------------------------------------------------------------------------------------------------ outputs
def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _merge_sizes(sizes_path: Path, key: str, record: dict) -> None:
    data: dict = {}
    if sizes_path.is_file():
        data = json.loads(sizes_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"{sizes_path} does not hold a JSON object")
    data[key] = record
    _write_json(sizes_path, dict(sorted(data.items())))


def output_layout(output_dir: Path) -> dict[str, Path]:
    """Artifact paths inside `output_dir`, mirroring the `Paths().distill_dir` layout."""
    from harness_lm.config import Paths

    p = Paths()
    rel = {
        "student_hf": p.distilled_hf,
        "onnx_fp32": p.distilled_onnx_fp32,
        "onnx_int8": p.distilled_onnx_int8,
        "metrics": p.distill_metrics,
        "best_metrics": p.distill_best_metrics,
    }
    return {k: output_dir / v.relative_to(p.distill_dir) for k, v in rel.items()}


# ------------------------------------------------------------------------------------------------ cli
def build_parser() -> argparse.ArgumentParser:
    """Command-line interface (no unused flags)."""
    from harness_lm.config import STUDENT_BASE_MODEL, TEACHER_MODEL

    p = argparse.ArgumentParser(
        description=(
            "Distil the BGE teacher into the MiniLM student: train on NFCorpus train, select on dev (baseline "
            "included), restore the best, export FP32+INT8 ONNX, report once on test."
        )
    )
    data = p.add_argument_group("data")
    data.add_argument("--train-dataset", default=DEFAULT_TRAIN_DATASET, help="ir_datasets id used for training")
    data.add_argument("--dev-dataset", default=DEFAULT_DEV_DATASET, help="ir_datasets id used for selection")
    data.add_argument("--test-dataset", default=DEFAULT_TEST_DATASET, help="ir_datasets id reported once")
    data.add_argument(
        "--synthetic",
        action="store_true",
        help="smoke test on a tiny built-in dataset; writes to <outputs>/harness_lm_synthetic, never the shipped dir",
    )
    data.add_argument("--max-train-queries", type=int, default=None, help="seeded subset of train queries (smoke)")
    data.add_argument("--max-eval-queries", type=int, default=None, help="seeded subset of dev/test queries (smoke)")
    models = p.add_argument_group("models")
    models.add_argument("--teacher-model", default=TEACHER_MODEL, help="teacher (BGE convention: CLS + instruction)")
    models.add_argument("--student-model", default=STUDENT_BASE_MODEL, help="student base model (mean pooling)")
    models.add_argument(
        "--teacher-cache-dir",
        type=Path,
        default=None,
        help="also cache teacher embeddings on disk here (keyed by texts, model, max length, pooling, instruction)",
    )
    train = p.add_argument_group("training")
    train.add_argument("--phase1-epochs", type=int, default=1, help="relational-KD epochs (default 1)")
    train.add_argument("--phase2-epochs", type=int, default=2, help="contrastive + KD epochs (default 2)")
    train.add_argument("--kd-weight", type=float, default=0.5, help="weight of the KD term in phase 2 (default 0.5)")
    train.add_argument("--temperature", type=float, default=0.05, help="softmax temperature for KD and MNRL")
    train.add_argument("--batch-size", type=int, default=32, help="queries per micro-batch (default 32)")
    train.add_argument("--grad-accum", type=int, default=1, help="micro-batches per optimizer step (default 1)")
    train.add_argument("--lr", type=float, default=2e-5, help="AdamW peak learning rate (default 2e-5)")
    train.add_argument("--weight-decay", type=float, default=0.01, help="AdamW weight decay (default 0.01)")
    train.add_argument("--warmup-ratio", type=float, default=0.1, help="linear warm-up share of each phase")
    train.add_argument("--max-grad-norm", type=float, default=1.0, help="gradient clipping norm (default 1.0)")
    train.add_argument(
        "--negatives",
        choices=("teacher-hard", "random"),
        default="teacher-hard",
        help="hard negatives from the teacher's top-ranked unjudged passages, or random unjudged passages",
    )
    train.add_argument("--hard-negative-depth", type=int, default=30, help="teacher top-N pool for hard negatives")
    train.add_argument("--query-max-length", type=int, default=64, help="query tokens (default 64)")
    train.add_argument("--passage-max-length", type=int, default=256, help="passage tokens (default 256)")
    train.add_argument("--eval-batch-size", type=int, default=64, help="batch size for evaluation encoding")
    train.add_argument("--teacher-batch-size", type=int, default=32, help="batch size for teacher encoding")
    train.add_argument("--seed", type=int, default=42, help="random seed (default 42)")
    train.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto", help="training device")
    train.add_argument("--no-amp", action="store_true", help="disable fp16 autocast on CUDA")
    p.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="artifact folder (default Paths().distill_dir; --synthetic: <outputs>/harness_lm_synthetic)",
    )
    return p


def _validate(args: argparse.Namespace) -> str | None:
    positive = (
        "batch_size",
        "grad_accum",
        "query_max_length",
        "passage_max_length",
        "eval_batch_size",
        "teacher_batch_size",
        "hard_negative_depth",
    )
    for name in positive:
        if getattr(args, name) < 1:
            return f"--{name.replace('_', '-')} must be >= 1"
    for name in ("phase1_epochs", "phase2_epochs"):
        if getattr(args, name) < 0:
            return f"--{name.replace('_', '-')} must be >= 0"
    for name in ("max_train_queries", "max_eval_queries"):
        if getattr(args, name) is not None and getattr(args, name) < 1:
            return f"--{name.replace('_', '-')} must be >= 1"
    if args.lr <= 0 or args.temperature <= 0 or args.kd_weight < 0 or args.max_grad_norm <= 0:
        return "--lr, --temperature and --max-grad-norm must be > 0 and --kd-weight >= 0"
    if not 0.0 <= args.warmup_ratio < 1.0:
        return "--warmup-ratio must be in [0, 1)"
    return None


def _make_optimizer(model: Any, args: argparse.Namespace, num_batches: int, epochs: int) -> tuple[Any, Any]:
    import torch
    from transformers import get_linear_schedule_with_warmup

    from harness_lm import training

    total = max(1, training.optimizer_steps_per_epoch(num_batches, args.grad_accum) * epochs)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(round(args.warmup_ratio * total)), total)
    return optimizer, scheduler


def main(argv: list[str] | None = None) -> int:
    """Run distillation end to end; returns the process exit code (0 ok, 1 runtime failure, 2 usage error)."""
    args = build_parser().parse_args(argv)
    problem = _validate(args)
    if problem:
        print(f"error: {problem}", file=sys.stderr)
        return 2

    from harness_lm.config import Paths

    paths = Paths()
    synthetic_dir = paths.outputs_dir / SYNTHETIC_DIRNAME
    output_dir: Path = args.output_dir or (synthetic_dir if args.synthetic else paths.distill_dir)
    if args.synthetic and output_dir.resolve() == paths.distill_dir.resolve():
        print(f"error: --synthetic must not write to the shipped artifact folder {paths.distill_dir}", file=sys.stderr)
        return 2
    layout = output_layout(output_dir)

    # ---- data (no silent fallback: a loading failure is fatal)
    try:
        train_full, dev_full, test_full = load_datasets(args)
    except Exception as exc:
        which = (
            "synthetic data"
            if args.synthetic
            else (f"datasets {args.train_dataset!r} / {args.dev_dataset!r} / {args.test_dataset!r}")
        )
        print(
            f"error: could not load {which} via ir_datasets: {exc}\n"
            "Nothing was trained or written. Fix the dataset access (install ir_datasets, check the network or "
            f"the ir_datasets cache) or run a smoke test with --synthetic (writes only to {synthetic_dir}).",
            file=sys.stderr,
        )
        return 1
    train = _limit_queries(train_full, args.max_train_queries, args.seed)
    dev = _limit_queries(dev_full, args.max_eval_queries, args.seed)
    test = _limit_queries(test_full, args.max_eval_queries, args.seed)
    overlap = set(train.queries.values()) & (set(dev.queries.values()) | set(test.queries.values()))
    if overlap:
        print(f"error: {len(overlap)} train query text(s) also appear in dev/test", file=sys.stderr)
        return 1
    print(
        f"Data: train {len(train.queries)} queries / {len(train.corpus)} passages ({train.name}); "
        f"dev {len(dev.queries)} ({dev.name}); test {len(test.queries)} ({test.name})"
    )

    import torch
    from transformers import AutoModel, AutoTokenizer

    from harness_lm import training
    from harness_lm.onnx_utils import export_and_quantize_encoder

    training.set_seed(args.seed)
    try:
        device = _resolve_device(args.device)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    use_amp = device.type == "cuda" and not args.no_amp
    print(f"Device: {device} (AMP {'on' if use_amp else 'off'})")
    started = time.perf_counter()

    # ---- teacher: encode every train query and passage once
    try:
        teacher_tok = AutoTokenizer.from_pretrained(str(args.teacher_model))
        teacher = AutoModel.from_pretrained(str(args.teacher_model)).to(device).eval()
        student_tok = AutoTokenizer.from_pretrained(str(args.student_model))
        student = AutoModel.from_pretrained(str(args.student_model)).to(device)
    except Exception as exc:
        print(
            f"error: could not load teacher {args.teacher_model!r} or student {args.student_model!r}: {exc}",
            file=sys.stderr,
        )
        return 1
    print(f"Encoding {len(train.queries)} train queries + {len(train.corpus)} passages with the teacher (once) ...")
    cache = build_teacher_cache(teacher, teacher_tok, train, device=device, args=args)
    teacher.to("cpu")
    if device.type == "cuda":
        torch.cuda.empty_cache()
    pools = mine_negative_pools(train, cache, args.hard_negative_depth) if args.negatives == "teacher-hard" else {}

    # ---- baseline + training with selection on dev
    best = training.BestCheckpoint(mode="max")
    baseline = evaluate_dev(student, student_tok, dev, device=device, args=args)
    best.update(baseline["mrr_at_10"], student, {"phase": BASELINE, "epoch": 0})
    print(f"Baseline (untouched student) dev MRR@10 {baseline['mrr_at_10']:.4f}  nDCG@10 {baseline['ndcg_at_10']:.4f}")
    history: list[dict] = []
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    num_batches = math.ceil(len(train.judged_queries()) / args.batch_size)
    epoch_counter = 0
    for phase, epochs in ((PHASE1, args.phase1_epochs), (PHASE2, args.phase2_epochs)):
        if epochs == 0:
            continue
        optimizer, scheduler = _make_optimizer(student, args, num_batches, epochs)
        for epoch in range(1, epochs + 1):
            epoch_counter += 1
            triplets = make_triplets(train, pools, random.Random(args.seed * 1000 + epoch_counter), args.negatives)
            loss = train_epoch(
                phase,
                student,
                student_tok,
                train,
                triplets,
                cache,
                optimizer,
                scheduler,
                scaler,
                device=device,
                use_amp=use_amp,
                args=args,
            )
            dev_metrics = evaluate_dev(student, student_tok, dev, device=device, args=args)
            improved = best.update(dev_metrics["mrr_at_10"], student, {"phase": phase, "epoch": epoch})
            history.append(
                {
                    "phase": phase,
                    "epoch": epoch,
                    "train_loss": loss,
                    "dev_mrr_at_10": dev_metrics["mrr_at_10"],
                    "dev_ndcg_at_10": dev_metrics["ndcg_at_10"],
                }
            )
            print(
                f"[{phase} epoch {epoch}/{epochs}] loss {loss:.4f}  dev MRR@10 {dev_metrics['mrr_at_10']:.4f}  "
                f"nDCG@10 {dev_metrics['ndcg_at_10']:.4f}{'  (best)' if improved else ''}"
            )

    # ---- restore the best (possibly the base weights), save, export, quantize
    best.restore(student)
    student.eval()
    best_step = dict(best.best_step)
    if best_step["phase"] == BASELINE:
        print("NOTE: no epoch beat the untouched student on dev; exporting the BASE weights.")
    print(f"Best: {best_step['phase']} epoch {best_step['epoch']} dev MRR@10 {best.best:.4f}")
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        export = export_and_quantize_encoder(
            student, student_tok, layout["onnx_fp32"], layout["onnx_int8"], hf_save_dir=layout["student_hf"]
        )
    except Exception as exc:
        print(f"error: ONNX export/quantization failed: {exc}", file=sys.stderr)
        return 1
    student.to(device)

    # ---- report on test once, after selection, all models at the same max lengths
    print(f"Evaluating on test ({len(test.queries)} queries, {len(test.corpus)} passages) ...")
    teacher.to(device)
    test_results = {
        "teacher": evaluate_split(hf_encode_fn(teacher, teacher_tok, device=device, args=args, teacher=True), test)
    }
    teacher.to("cpu")
    del teacher
    base = AutoModel.from_pretrained(str(args.student_model)).to(device).eval()
    test_results["student_base"] = evaluate_split(
        hf_encode_fn(base, student_tok, device=device, args=args, teacher=False), test
    )
    del base
    test_results["student_best_fp32"] = evaluate_split(
        hf_encode_fn(student, student_tok, device=device, args=args, teacher=False), test
    )
    test_results["student_int8_onnx"] = evaluate_split(
        onnx_encode_fn(layout["onnx_int8"], layout["student_hf"], args), test
    )
    test_section: dict[str, Any] = {
        name: {"mrr_at_10": r["mrr_at_10"], "ndcg_at_10": r["ndcg_at_10"]} for name, r in test_results.items()
    }
    test_section["n_queries"] = test_results["teacher"]["n_queries"]
    test_section["n_docs"] = test_results["teacher"]["n_docs"]
    for name, r in test_results.items():
        print(f"  test {name:18s} MRR@10 {r['mrr_at_10']:.4f}  nDCG@10 {r['ndcg_at_10']:.4f}")

    metrics = {
        "schema": SCHEMA,
        "dataset": {
            "train": train.name if not args.synthetic else "synthetic/train",
            "select": dev.name if not args.synthetic else "synthetic/dev",
            "report": test.name if not args.synthetic else "synthetic/test",
            "synthetic": bool(args.synthetic),
            "n_train_queries": len(train.queries),
            "n_dev_queries": len(dev.queries),
            "n_test_queries": len(test.queries),
        },
        "teacher": str(args.teacher_model),
        "student": str(args.student_model),
        "max_length": {"query": args.query_max_length, "passage": args.passage_max_length},
        "baseline_dev_mrr_at_10": baseline["mrr_at_10"],
        "baseline_dev_ndcg_at_10": baseline["ndcg_at_10"],
        "history": history,
        "best": {"phase": best_step["phase"], "epoch": best_step["epoch"], "dev_mrr_at_10": float(best.best)},
        "test": test_section,
        "artifacts": {
            "fp32_mb": export["fp32_mb"],
            "int8_mb": export["int8_mb"],
            "parity_max_abs_diff": export["parity_max_abs_diff"],
        },
        "config": {
            "phase1_epochs": args.phase1_epochs,
            "phase2_epochs": args.phase2_epochs,
            "kd_weight": args.kd_weight,
            "temperature": args.temperature,
            "batch_size": args.batch_size,
            "grad_accum": args.grad_accum,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "warmup_ratio": args.warmup_ratio,
            "max_grad_norm": args.max_grad_norm,
            "negatives": args.negatives,
            "hard_negative_depth": args.hard_negative_depth,
            "seed": args.seed,
            "device": str(device),
            "amp": use_amp,
            "teacher_pooling": "cls+query_instruction",
            "student_pooling": "mean",
        },
        "train_seconds": round(time.perf_counter() - started, 1),
    }
    _write_json(layout["metrics"], metrics)
    _write_json(
        layout["best_metrics"],
        {"best_phase": best_step["phase"], "best_epoch": best_step["epoch"], "best_dev_mrr_at_10": float(best.best)},
    )
    fp32_mb, int8_mb = float(export["fp32_mb"]), float(export["int8_mb"])
    record = {
        "fp32_mb": fp32_mb,
        "int8_mb": int8_mb,
        "reduction_pct": round((1.0 - int8_mb / fp32_mb) * 100.0, 2) if fp32_mb > 0 else 0.0,
        "quantization": QUANTIZATION_LABEL,
    }
    shipped = output_dir.resolve() == paths.distill_dir.resolve()
    sizes_path = paths.artifact_sizes if shipped else output_dir / paths.artifact_sizes.name
    try:
        _merge_sizes(sizes_path, "distilled", record)
    except (OSError, ValueError) as exc:
        print(f"error: could not update {sizes_path}: {exc}", file=sys.stderr)
        return 1
    print(f"Wrote {layout['metrics']}, {layout['best_metrics']}, {layout['onnx_int8']} and sizes to {sizes_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
