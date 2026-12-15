#!/usr/bin/env python
"""HARNESS-LM on-device RAG distillation.

Phase 1: L2 distillation from a frozen teacher into a trainable student.
Phase 2: Contrastive learning with explicit negatives and in-batch negatives.

Default setup is tuned for a small GPU such as a GTX 1650 4GB VRAM:
- teacher runs on CPU to conserve VRAM
- student runs on GPU if available
- small batch sizes and short sequence lengths
- MS MARCO nano with nfcorpus fallback

The script trains a MiniLM student, evaluates MRR@10, and exports the final
student encoder for ONNX conversion.
"""

from __future__ import annotations

import argparse
import gc
import json
import random
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

try:
    import pyarrow  # noqa: F401
except ImportError:
    pass

import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

if not hasattr(torch, "float8_e8m0fnu"):
    torch.float8_e8m0fnu = getattr(torch, "float8_e4m3fn", torch.float16)

from transformers import AutoModel, AutoTokenizer

try:
    import ir_datasets
except ImportError:  # pragma: no cover - optional dependency for offline fallback
    ir_datasets = None

DEFAULT_TEACHER_MODEL = "BAAI/bge-large-en-v1.5"
DEFAULT_STUDENT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_PRIMARY_DATASET = "msmarco-passage/nano"
DEFAULT_FALLBACK_DATASETS = [
    "beir/nfcorpus/test",
    "beir/nfcorpus/dev",
    "beir/nfcorpus",
]


@dataclass
class TripletExample:
    query_id: str
    query: str
    positive_doc_id: str
    positive_passage: str
    negative_doc_id: str
    negative_passage: str


class TripletDataset(torch.utils.data.Dataset):
    def __init__(self, examples: Sequence[TripletExample]) -> None:
        self.examples = list(examples)

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> Tuple[str, str, str]:
        example = self.examples[index]
        return example.query, example.positive_passage, example.negative_passage


class TextEncoderWrapper(nn.Module):
    def __init__(self, encoder: nn.Module) -> None:
        super().__init__()
        self.encoder = encoder

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        pooled = mean_pooling(outputs.last_hidden_state, attention_mask).float()
        return F.normalize(pooled, p=2, dim=1)


class TeacherProjection(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, seed: int = 42) -> None:
        super().__init__()
        generator = torch.Generator(device="cpu")
        generator.manual_seed(seed)

        if input_dim >= output_dim:
            basis = torch.randn(input_dim, output_dim, generator=generator)
            orthogonal, _ = torch.linalg.qr(basis, mode="reduced")
            weight = orthogonal.T.contiguous()
        else:
            basis = torch.randn(output_dim, input_dim, generator=generator)
            orthogonal, _ = torch.linalg.qr(basis, mode="reduced")
            weight = orthogonal.contiguous()

        self.register_buffer("weight", weight)

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        projected = F.linear(embeddings, self.weight)
        return F.normalize(projected, p=2, dim=1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="HARNESS-LM distillation and edge export")
    parser.add_argument("--dataset", default=DEFAULT_PRIMARY_DATASET, help="Primary ir_datasets name")
    parser.add_argument(
        "--fallback-datasets",
        nargs="*",
        default=DEFAULT_FALLBACK_DATASETS,
        help="Fallback ir_datasets names tried in order",
    )
    parser.add_argument("--teacher-model", default=DEFAULT_TEACHER_MODEL)
    parser.add_argument("--student-model", default=DEFAULT_STUDENT_MODEL)
    parser.add_argument("--output-dir", default="outputs/harness_lm_distill")
    parser.add_argument("--max-queries", type=int, default=5000)
    parser.add_argument("--train-fraction", type=float, default=0.8)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--temperature", type=float, default=0.05)
    parser.add_argument("--query-max-length", type=int, default=32)
    parser.add_argument("--passage-max-length", type=int, default=128)
    parser.add_argument("--phase1-epochs", type=int, default=1)
    parser.add_argument("--phase2-epochs", type=int, default=1)
    parser.add_argument("--use-amp", action="store_true", help="Enable automatic mixed precision on CUDA")
    parser.add_argument("--no-use-amp", action="store_false", dest="use_amp")
    parser.set_defaults(use_amp=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--export-onnx", action="store_true", default=True)
    parser.add_argument("--no-export-onnx", action="store_false", dest="export_onnx")
    parser.add_argument("--onnx-sequence-length", type=int, default=128)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def clean_text(text: Optional[str]) -> str:
    if text is None:
        return ""
    return " ".join(str(text).split())


def get_document_text(document: object) -> str:
    parts: List[str] = []
    for field_name in ("title", "text", "body"):
        value = getattr(document, field_name, None)
        if value:
            cleaned = clean_text(value)
            if cleaned:
                parts.append(cleaned)
    if not parts:
        fallback = clean_text(getattr(document, "text", ""))
        if fallback:
            parts.append(fallback)
    return clean_text(" ".join(parts))


def load_dataset_with_fallback(primary: str, fallbacks: Sequence[str]) -> Tuple[str, object]:
    attempted: List[str] = []
    errors: List[str] = []
    if ir_datasets is None:
        raise RuntimeError("ir_datasets is not installed")
    for dataset_name in [primary, *fallbacks]:
        attempted.append(dataset_name)
        try:
            return dataset_name, ir_datasets.load(dataset_name)
        except Exception as exc:  # pragma: no cover - network and registry issues vary
            errors.append(f"{dataset_name}: {exc}")
    message = ["Failed to load all configured datasets."]
    message.append("Tried:")
    message.extend(errors)
    raise RuntimeError("\n".join(message))


def load_corpus(dataset: object) -> Dict[str, str]:
    corpus: Dict[str, str] = {}
    for document in tqdm(dataset.docs_iter(), desc="Loading corpus", leave=False):
        doc_id = str(getattr(document, "doc_id"))
        text = get_document_text(document)
        if text:
            corpus[doc_id] = text
    if not corpus:
        raise RuntimeError("No corpus documents were loaded from the dataset.")
    return corpus


def load_queries(dataset: object) -> Dict[str, str]:
    queries: Dict[str, str] = {}
    for query in tqdm(dataset.queries_iter(), desc="Loading queries", leave=False):
        query_id = str(getattr(query, "query_id"))
        text = clean_text(getattr(query, "text", ""))
        if text:
            queries[query_id] = text
    if not queries:
        raise RuntimeError("No queries were loaded from the dataset.")
    return queries


def load_qrels(dataset: object, corpus_doc_ids: set[str]) -> Dict[str, List[str]]:
    qrels: Dict[str, List[str]] = {}
    for qrel in tqdm(dataset.qrels_iter(), desc="Loading qrels", leave=False):
        relevance = getattr(qrel, "relevance", getattr(qrel, "rel", 0))
        if int(relevance) <= 0:
            continue
        query_id = str(getattr(qrel, "query_id"))
        doc_id = str(getattr(qrel, "doc_id"))
        if doc_id not in corpus_doc_ids:
            continue
        qrels.setdefault(query_id, []).append(doc_id)
    if not qrels:
        raise RuntimeError("No positive qrels were loaded from the dataset.")
    return qrels


def sample_negative_doc_id(doc_ids: Sequence[str], positive_doc_ids: set[str], rng: random.Random) -> Optional[str]:
    if not doc_ids:
        return None
    for _ in range(32):
        candidate = rng.choice(doc_ids)
        if candidate not in positive_doc_ids:
            return candidate
    filtered = [doc_id for doc_id in doc_ids if doc_id not in positive_doc_ids]
    if not filtered:
        return None
    return rng.choice(filtered)


def build_examples(
    queries: Mapping[str, str],
    qrels: Mapping[str, Sequence[str]],
    corpus: Mapping[str, str],
    max_queries: int,
    train_fraction: float,
    seed: int,
) -> Tuple[List[TripletExample], List[TripletExample], Dict[str, str], Dict[str, List[str]]]:
    rng = random.Random(seed)
    corpus_doc_ids = list(corpus.keys())
    eligible_query_ids = [query_id for query_id in queries.keys() if query_id in qrels and qrels[query_id]]
    examples: List[TripletExample] = []

    for query_id in eligible_query_ids:
        positive_doc_ids = [doc_id for doc_id in qrels[query_id] if doc_id in corpus]
        if not positive_doc_ids:
            continue
        positive_doc_id = rng.choice(positive_doc_ids)
        negative_doc_id = sample_negative_doc_id(corpus_doc_ids, set(positive_doc_ids), rng)
        if negative_doc_id is None:
            continue
        examples.append(
            TripletExample(
                query_id=str(query_id),
                query=queries[query_id],
                positive_doc_id=positive_doc_id,
                positive_passage=corpus[positive_doc_id],
                negative_doc_id=negative_doc_id,
                negative_passage=corpus[negative_doc_id],
            )
        )
        if len(examples) >= max_queries:
            break

    if len(examples) < 2:
        raise RuntimeError("Not enough triplets were built to create train and evaluation splits.")

    rng.shuffle(examples)
    split_index = int(len(examples) * train_fraction)
    split_index = min(max(split_index, 1), len(examples) - 1)

    train_examples = examples[:split_index]
    eval_examples = examples[split_index:]
    eval_queries = {example.query_id: example.query for example in eval_examples}
    eval_qrels = {
        example.query_id: [doc_id for doc_id in qrels[example.query_id] if doc_id in corpus]
        for example in eval_examples
    }
    return train_examples, eval_examples, eval_queries, eval_qrels


def build_synthetic_dataset(seed: int, target_examples: int) -> Tuple[Dict[str, str], Dict[str, str], Dict[str, List[str]]]:
    rng = random.Random(seed)
    topics = [
        "vector search",
        "retrieval augmentation",
        "embedding distillation",
        "contrastive learning",
        "ONNX export",
        "edge deployment",
        "semantic retrieval",
        "dense indexing",
    ]

    num_examples = max(128, min(target_examples, 512))
    corpus: Dict[str, str] = {}
    queries: Dict[str, str] = {}
    qrels: Dict[str, List[str]] = {}

    for index in range(num_examples):
        topic = topics[index % len(topics)]
        query_id = f"synthetic-q{index}"
        positive_doc_id = f"synthetic-p{index}"
        negative_doc_id = f"synthetic-n{index}"

        queries[query_id] = f"How does {topic} work for retrieval?"
        corpus[positive_doc_id] = (
            f"{topic.title()} uses dense vector representations to keep semantically related passages close together."
        )
        corpus[negative_doc_id] = (
            "This passage is about cooking, gardening, and travel logistics rather than machine learning."
        )
        qrels[query_id] = [positive_doc_id]

    rng.shuffle(list(corpus.keys()))
    return corpus, queries, qrels


def create_dataloader(examples: Sequence[TripletExample], batch_size: int, num_workers: int) -> torch.utils.data.DataLoader:
    dataset = TripletDataset(examples)
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=collate_triplets,
        drop_last=False,
    )


def collate_triplets(batch: Sequence[Tuple[str, str, str]]) -> Tuple[List[str], List[str], List[str]]:
    queries, positives, negatives = zip(*batch)
    return list(queries), list(positives), list(negatives)


def mean_pooling(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).type_as(last_hidden_state)
    summed = (last_hidden_state * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1.0)
    return summed / counts


def load_text_encoder(model_name: str, device: torch.device) -> Tuple[AutoTokenizer, AutoModel]:
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    model = AutoModel.from_pretrained(model_name)
    model.to(device)
    return tokenizer, model


def freeze_model(model: nn.Module) -> nn.Module:
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def encode_text_batch(
    model: nn.Module,
    tokenizer: AutoTokenizer,
    texts: Sequence[str],
    device: torch.device,
    max_length: int,
    normalize: bool = True,
    use_autocast: bool = False,
) -> torch.Tensor:
    encoded = tokenizer(
        list(texts),
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    encoded = {name: value.to(device) for name, value in encoded.items()}
    autocast_context = (
        torch.autocast(device_type="cuda", dtype=torch.float16)
        if use_autocast and device.type == "cuda"
        else nullcontext()
    )
    with autocast_context:
        outputs = model(**encoded)
        pooled = mean_pooling(outputs.last_hidden_state, encoded["attention_mask"]).float()
        if normalize:
            pooled = F.normalize(pooled, p=2, dim=1)
    return pooled


@torch.no_grad()
def encode_texts(
    model: nn.Module,
    tokenizer: AutoTokenizer,
    texts: Sequence[str],
    device: torch.device,
    max_length: int,
    batch_size: int,
    normalize: bool = True,
    use_amp: bool = False,
) -> torch.Tensor:
    batches: List[torch.Tensor] = []
    use_autocast = use_amp and device.type == "cuda"
    for start in tqdm(range(0, len(texts), batch_size), desc="Encoding texts", leave=False):
        batch_texts = texts[start : start + batch_size]
        embeddings = encode_text_batch(
            model=model,
            tokenizer=tokenizer,
            texts=batch_texts,
            device=device,
            max_length=max_length,
            normalize=normalize,
            use_autocast=use_autocast,
        )
        batches.append(embeddings.detach().cpu())
    return torch.cat(batches, dim=0)


def compute_similarity_matrix(query_embeddings: torch.Tensor, passage_embeddings: torch.Tensor) -> torch.Tensor:
    return query_embeddings @ passage_embeddings.T


@torch.no_grad()
def evaluate_mrr_at_10(
    student_model: nn.Module,
    student_tokenizer: AutoTokenizer,
    corpus: Mapping[str, str],
    query_ids: Sequence[str],
    queries: Mapping[str, str],
    qrels: Mapping[str, Sequence[str]],
    device: torch.device,
    query_max_length: int,
    passage_max_length: int,
    batch_size: int,
    use_amp: bool,
) -> float:
    student_model.eval()
    corpus_doc_ids = list(corpus.keys())
    corpus_texts = [corpus[doc_id] for doc_id in corpus_doc_ids]
    corpus_embeddings = encode_texts(
        model=student_model,
        tokenizer=student_tokenizer,
        texts=corpus_texts,
        device=device,
        max_length=passage_max_length,
        batch_size=batch_size,
        normalize=True,
        use_amp=use_amp,
    )

    reciprocal_ranks: List[float] = []
    for start in tqdm(range(0, len(query_ids), batch_size), desc="Evaluating MRR@10", leave=False):
        batch_query_ids = list(query_ids[start : start + batch_size])
        batch_queries = [queries[query_id] for query_id in batch_query_ids]
        query_embeddings = encode_texts(
            model=student_model,
            tokenizer=student_tokenizer,
            texts=batch_queries,
            device=device,
            max_length=query_max_length,
            batch_size=batch_size,
            normalize=True,
            use_amp=use_amp,
        )
        scores = compute_similarity_matrix(query_embeddings, corpus_embeddings)
        top_k = min(10, scores.size(1))
        top_indices = torch.topk(scores, k=top_k, dim=1).indices

        for row_index, query_id in enumerate(batch_query_ids):
            relevant_doc_ids = set(qrels.get(query_id, []))
            if not relevant_doc_ids:
                continue
            ranked_doc_ids = [corpus_doc_ids[idx] for idx in top_indices[row_index].tolist()]
            reciprocal_rank = 0.0
            for rank, doc_id in enumerate(ranked_doc_ids, start=1):
                if doc_id in relevant_doc_ids:
                    reciprocal_rank = 1.0 / rank
                    break
            reciprocal_ranks.append(reciprocal_rank)

    return float(sum(reciprocal_ranks) / max(len(reciprocal_ranks), 1))


def train_one_epoch(
    student_model: nn.Module,
    student_tokenizer: AutoTokenizer,
    teacher_model: nn.Module,
    teacher_tokenizer: AutoTokenizer,
    teacher_projection: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.cuda.amp.GradScaler,
    student_device: torch.device,
    teacher_device: torch.device,
    query_max_length: int,
    passage_max_length: int,
    temperature: float,
    contrastive_weight: float,
    phase_name: str,
    epoch_index: int,
    total_epochs: int,
    use_amp: bool,
) -> Dict[str, float]:
    student_model.train()
    teacher_projection.train()
    teacher_model.eval()

    running_loss = 0.0
    running_l2 = 0.0
    running_contrastive = 0.0
    steps = 0
    use_amp_enabled = use_amp and student_device.type == "cuda"

    progress = tqdm(dataloader, desc=f"{phase_name} {epoch_index + 1}/{total_epochs}", leave=False)
    for queries, positives, negatives in progress:
        optimizer.zero_grad(set_to_none=True)

        with torch.no_grad():
            teacher_query_embeddings = encode_text_batch(
                model=teacher_model,
                tokenizer=teacher_tokenizer,
                texts=queries,
                device=teacher_device,
                max_length=query_max_length,
                normalize=True,
                use_autocast=False,
            )

        student_query_embeddings = encode_text_batch(
            model=student_model,
            tokenizer=student_tokenizer,
            texts=queries,
            device=student_device,
            max_length=query_max_length,
            normalize=True,
                use_autocast=use_amp_enabled,
        )
        teacher_query_embeddings = teacher_projection(teacher_query_embeddings.to(student_device))
        l2_loss = F.mse_loss(student_query_embeddings, teacher_query_embeddings)

        if contrastive_weight > 0.0:
            student_positive_embeddings = encode_text_batch(
                model=student_model,
                tokenizer=student_tokenizer,
                texts=positives,
                device=student_device,
                max_length=passage_max_length,
                normalize=True,
                use_autocast=use_amp_enabled,
            )
            student_negative_embeddings = encode_text_batch(
                model=student_model,
                tokenizer=student_tokenizer,
                texts=negatives,
                device=student_device,
                max_length=passage_max_length,
                normalize=True,
                use_autocast=use_amp_enabled,
            )

            positive_similarity = F.cosine_similarity(student_query_embeddings, student_positive_embeddings, dim=1)
            negative_similarity = F.cosine_similarity(student_query_embeddings, student_negative_embeddings, dim=1)
            triplet_logits = torch.stack([positive_similarity, negative_similarity], dim=1) / temperature
            triplet_targets = torch.zeros(triplet_logits.size(0), dtype=torch.long, device=student_device)
            triplet_loss = F.cross_entropy(triplet_logits, triplet_targets)

            inbatch_logits = compute_similarity_matrix(student_query_embeddings, student_positive_embeddings) / temperature
            inbatch_targets = torch.arange(inbatch_logits.size(0), device=student_device)
            inbatch_loss = F.cross_entropy(inbatch_logits, inbatch_targets)

            contrastive_loss = 0.5 * (triplet_loss + inbatch_loss)
        else:
            contrastive_loss = torch.zeros((), device=student_device)

        loss = l2_loss + contrastive_weight * contrastive_loss

        if scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(list(student_model.parameters()) + list(teacher_projection.parameters()), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(student_model.parameters()) + list(teacher_projection.parameters()), max_norm=1.0)
            optimizer.step()

        batch_size = len(queries)
        running_loss += float(loss.detach().item()) * batch_size
        running_l2 += float(l2_loss.detach().item()) * batch_size
        running_contrastive += float(contrastive_loss.detach().item()) * batch_size
        steps += batch_size
        progress.set_postfix(
            {
                "loss": f"{running_loss / steps:.4f}",
                "l2": f"{running_l2 / steps:.4f}",
                "contrastive": f"{running_contrastive / steps:.4f}",
            }
        )

    return {
        "loss": running_loss / max(steps, 1),
        "l2_loss": running_l2 / max(steps, 1),
        "contrastive_loss": running_contrastive / max(steps, 1),
    }


def save_student_artifacts(student_model: nn.Module, student_tokenizer: AutoTokenizer, output_dir: Path) -> None:
    hf_dir = output_dir / "student_hf"
    hf_dir.mkdir(parents=True, exist_ok=True)
    student_model.save_pretrained(hf_dir)
    student_tokenizer.save_pretrained(hf_dir)


def export_student_onnx(
    student_model: nn.Module,
    output_dir: Path,
    onnx_sequence_length: int,
) -> None:
    onnx_dir = output_dir / "student_onnx"
    onnx_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = onnx_dir / "student_encoder.onnx"

    cpu_model = student_model.to("cpu").eval()
    wrapper = TextEncoderWrapper(cpu_model)
    dummy_input_ids = torch.ones(1, onnx_sequence_length, dtype=torch.long)
    dummy_attention_mask = torch.ones_like(dummy_input_ids)

    try:
        torch.onnx.export(
            wrapper,
            (dummy_input_ids, dummy_attention_mask),
            str(onnx_path),
            input_names=["input_ids", "attention_mask"],
            output_names=["embeddings"],
            dynamic_axes={
                "input_ids": {0: "batch", 1: "sequence"},
                "attention_mask": {0: "batch", 1: "sequence"},
                "embeddings": {0: "batch"},
            },
            opset_version=17,
            do_constant_folding=True,
        )
    except Exception as exc:  # pragma: no cover - export behavior depends on local packages
        print(f"[warn] ONNX export failed: {exc}")


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        dataset_name, dataset = load_dataset_with_fallback(args.dataset, args.fallback_datasets)
        print(f"Loaded dataset: {dataset_name}")

        corpus = load_corpus(dataset)
        queries = load_queries(dataset)
        qrels = load_qrels(dataset, set(corpus.keys()))

        train_examples, eval_examples, eval_queries, eval_qrels = build_examples(
            queries=queries,
            qrels=qrels,
            corpus=corpus,
            max_queries=args.max_queries,
            train_fraction=args.train_fraction,
            seed=args.seed,
        )
    except Exception as exc:
        print(f"[warning] Falling back to synthetic data because dataset loading failed: {exc}")
        dataset_name = "synthetic"
        corpus, queries, qrels = build_synthetic_dataset(args.seed, args.max_queries)
        train_examples, eval_examples, eval_queries, eval_qrels = build_examples(
            queries=queries,
            qrels=qrels,
            corpus=corpus,
            max_queries=min(args.max_queries, len(queries)),
            train_fraction=args.train_fraction,
            seed=args.seed,
        )

    train_loader = create_dataloader(train_examples, batch_size=args.batch_size, num_workers=args.num_workers)

    student_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    teacher_device = torch.device("cpu")
    if student_device.type == "cpu":
        teacher_device = torch.device("cpu")

    print(f"Student device: {student_device}")
    print(f"Teacher device: {teacher_device}")
    print(f"Train triplets: {len(train_examples)}")
    print(f"Eval queries: {len(eval_examples)}")

    teacher_tokenizer, teacher_model = load_text_encoder(args.teacher_model, teacher_device)
    student_tokenizer, student_model = load_text_encoder(args.student_model, student_device)
    teacher_model = freeze_model(teacher_model)

    if args.gradient_checkpointing and hasattr(student_model, "gradient_checkpointing_enable"):
        student_model.gradient_checkpointing_enable()

    teacher_dim = int(getattr(teacher_model.config, "hidden_size"))
    student_dim = int(getattr(student_model.config, "hidden_size"))
    teacher_projection = TeacherProjection(teacher_dim, student_dim, seed=args.seed).to(student_device)

    optimizer = torch.optim.AdamW(
        list(student_model.parameters()) + list(teacher_projection.parameters()),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    amp_enabled = bool(args.use_amp if args.use_amp is not None else (student_device.type == "cuda"))
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)

    history: List[Dict[str, float]] = []
    best_mrr = -1.0
    best_epoch = -1
    best_path = output_dir / "best_metrics.json"

    try:
        phases = [
            ("phase1-l2", args.phase1_epochs, 0.0),
            ("phase2-contrastive", args.phase2_epochs, 1.0),
        ]
        epoch_counter = 0
        for phase_name, phase_epochs, phase_contrastive_weight in phases:
            for epoch_index in range(phase_epochs):
                epoch_counter += 1
                train_metrics = train_one_epoch(
                    student_model=student_model,
                    student_tokenizer=student_tokenizer,
                    teacher_model=teacher_model,
                    teacher_tokenizer=teacher_tokenizer,
                    teacher_projection=teacher_projection,
                    dataloader=train_loader,
                    optimizer=optimizer,
                    scaler=scaler,
                    student_device=student_device,
                    teacher_device=teacher_device,
                    query_max_length=args.query_max_length,
                    passage_max_length=args.passage_max_length,
                    temperature=args.temperature,
                    contrastive_weight=phase_contrastive_weight,
                    phase_name=phase_name,
                    epoch_index=epoch_index,
                    total_epochs=phase_epochs,
                    use_amp=amp_enabled,
                )

                eval_mrr = evaluate_mrr_at_10(
                    student_model=student_model,
                    student_tokenizer=student_tokenizer,
                    corpus=corpus,
                    query_ids=list(eval_queries.keys()),
                    queries=eval_queries,
                    qrels=eval_qrels,
                    device=student_device,
                    query_max_length=args.query_max_length,
                    passage_max_length=args.passage_max_length,
                    batch_size=args.eval_batch_size,
                    use_amp=amp_enabled,
                )

                epoch_metrics = {
                    "phase": phase_name,
                    "epoch_in_phase": float(epoch_index + 1),
                    "global_epoch": float(epoch_counter),
                    "train_loss": float(train_metrics["loss"]),
                    "train_l2_loss": float(train_metrics["l2_loss"]),
                    "train_contrastive_loss": float(train_metrics["contrastive_loss"]),
                    "mrr_at_10": float(eval_mrr),
                }
                history.append(epoch_metrics)
                print(json.dumps(epoch_metrics, indent=2))

                if eval_mrr > best_mrr:
                    best_mrr = eval_mrr
                    best_epoch = epoch_counter
                    save_student_artifacts(student_model, student_tokenizer, output_dir)
                    with best_path.open("w", encoding="utf-8") as handle:
                        json.dump({"best_epoch": best_epoch, "best_mrr_at_10": best_mrr}, handle, indent=2)

    finally:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    final_metrics = {
        "dataset": dataset_name,
        "teacher_model": args.teacher_model,
        "student_model": args.student_model,
        "train_examples": len(train_examples),
        "eval_examples": len(eval_examples),
        "best_epoch": best_epoch,
        "best_mrr_at_10": best_mrr,
        "history": history,
    }
    with (output_dir / "training_metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(final_metrics, handle, indent=2)

    if args.export_onnx:
        export_student_onnx(student_model, output_dir, args.onnx_sequence_length)

    save_student_artifacts(student_model, student_tokenizer, output_dir)
    print(f"Saved student model and tokenizer to {output_dir / 'student_hf'}")
    if args.export_onnx:
        print(f"Attempted ONNX export to {output_dir / 'student_onnx' / 'student_encoder.onnx'}")
    print(f"Final best MRR@10: {best_mrr:.4f}")


if __name__ == "__main__":
    main()
