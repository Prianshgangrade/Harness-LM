"""Fine-tune MiniLM retriever on MedQA-USMLE using MNRL (in-batch + hard negatives) and optional BGE-Large Margin-MSE distillation."""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Dict, List, Optional, Tuple

try:
    import psutil
except ImportError:
    psutil = None

import matplotlib.pyplot as plt
import numpy as np
import torch

# PyTorch Compatibility Layer (MUST be run before importing transformers)
if not hasattr(torch, "float8_e8m0fnu"):
    torch.float8_e8m0fnu = getattr(torch, "float8_e4m3fn", torch.float16)

import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

from harness_lm.onnx_utils import export_and_quantize_encoder


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class MedQARetrieverDataset(Dataset):
    """Dataset of (query, positive, hard_negatives, optional teacher similarity margins)."""

    def __init__(
        self,
        file_path: str,
        teacher_pos_sims: Optional[torch.Tensor] = None,
        teacher_neg_sims: Optional[torch.Tensor] = None,
    ) -> None:
        self.examples: List[Dict] = []
        with open(file_path, "r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    self.examples.append(json.loads(line))

        self.teacher_pos_sims = teacher_pos_sims
        self.teacher_neg_sims = teacher_neg_sims

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int):
        item = self.examples[idx]
        t_pos = float(self.teacher_pos_sims[idx]) if self.teacher_pos_sims is not None else None
        t_negs = self.teacher_neg_sims[idx].tolist() if self.teacher_neg_sims is not None else None
        return item["query"], item["positive"], item["negatives"], t_pos, t_negs


def collate_fn(batch):
    queries = [item[0] for item in batch]
    positives = [item[1] for item in batch]
    num_negatives = len(batch[0][2])
    negatives_lists = [[item[2][i] for item in batch] for i in range(num_negatives)]

    has_teacher = batch[0][3] is not None
    if has_teacher:
        t_pos = torch.tensor([item[3] for item in batch], dtype=torch.float32)
        t_negs = torch.tensor([item[4] for item in batch], dtype=torch.float32)
    else:
        t_pos = None
        t_negs = None
    return queries, positives, negatives_lists, t_pos, t_negs


def mean_pooling(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).type_as(last_hidden_state)
    summed = (last_hidden_state * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1.0)
    return summed / counts


def encode_texts(
    model: nn.Module,
    tokenizer: AutoTokenizer,
    texts: Sequence[str],
    device: torch.device,
    max_length: int = 256,
) -> torch.Tensor:
    encoded = tokenizer(
        list(texts),
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)
    outputs = model(input_ids=input_ids, attention_mask=attention_mask)
    pooled = mean_pooling(outputs.last_hidden_state, attention_mask).float()
    return F.normalize(pooled, p=2, dim=1)


@torch.no_grad()
def precompute_teacher_margins(
    examples: Sequence[Dict],
    teacher_model_name: str,
    cache_path: Path,
    max_length: int = 256,
    batch_size: int = 16,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute and cache BGE-Large cosine similarities for (query, pos) and (query, hard_negs)."""
    if cache_path.exists():
        payload = torch.load(cache_path, map_location="cpu", weights_only=True)
        if payload.get("num_examples") == len(examples) and payload.get("teacher_model") == teacher_model_name:
            print(f"Loaded cached teacher similarity scores from {cache_path}")
            return payload["pos_sims"].float(), payload["neg_sims"].float()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Precomputing teacher similarity margins with {teacher_model_name} on {device}...")
    tokenizer = AutoTokenizer.from_pretrained(teacher_model_name)
    load_kwargs = {"dtype": torch.float16} if device.type == "cuda" else {}
    model = AutoModel.from_pretrained(teacher_model_name, **load_kwargs).to(device).eval()

    queries = [ex["query"] for ex in examples]
    positives = [ex["positive"] for ex in examples]
    num_negs = len(examples[0]["negatives"])

    def _batched_encode(texts: Sequence[str]) -> torch.Tensor:
        chunks = []
        for start in tqdm(range(0, len(texts), batch_size), desc="Teacher encode", leave=False):
            batch = texts[start : start + batch_size]
            enc = tokenizer(list(batch), padding=True, truncation=True, max_length=max_length, return_tensors="pt").to(device)
            out = model(**enc)
            pooled = mean_pooling(out.last_hidden_state, enc["attention_mask"]).float()
            chunks.append(F.normalize(pooled, p=2, dim=1).cpu())
        return torch.cat(chunks, dim=0)

    q_embs = _batched_encode(queries)
    p_embs = _batched_encode(positives)
    pos_sims = (q_embs * p_embs).sum(dim=-1)

    neg_sim_cols = []
    for neg_idx in range(num_negs):
        neg_texts = [ex["negatives"][neg_idx] for ex in examples]
        n_embs = _batched_encode(neg_texts)
        neg_sim_cols.append((q_embs * n_embs).sum(dim=-1))
    neg_sims = torch.stack(neg_sim_cols, dim=1)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "num_examples": len(examples),
            "teacher_model": teacher_model_name,
            "pos_sims": pos_sims.half(),
            "neg_sims": neg_sims.half(),
        },
        cache_path,
    )
    print(f"Cached teacher margins to {cache_path}")

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return pos_sims, neg_sims


def compute_mnrl_margin_loss(
    q_emb: torch.Tensor,
    p_emb: torch.Tensor,
    n_embs: List[torch.Tensor],
    positives_text: Sequence[str],
    t_pos: Optional[torch.Tensor] = None,
    t_negs: Optional[torch.Tensor] = None,
    temperature: float = 0.05,
    margin_mse_weight: float = 2.0,
) -> Tuple[torch.Tensor, float, float]:
    """Compute Multiple-Negatives Ranking Loss (in-batch + hard negatives) + optional Margin-MSE."""
    batch_size = q_emb.size(0)
    # Candidate pool: [B positives, num_negs * B hard negatives]
    all_candidates = torch.cat([p_emb] + n_embs, dim=0)
    logits = torch.matmul(q_emb, all_candidates.T) / temperature

    # Mask false negatives when two items in the same random batch share identical answer text.
    for row in range(batch_size):
        for col in range(batch_size):
            if row != col and positives_text[row] == positives_text[col]:
                logits[row, col] = -1e4

    targets = torch.arange(batch_size, dtype=torch.long, device=q_emb.device)
    loss_mnrl = F.cross_entropy(logits, targets)

    if t_pos is not None and t_negs is not None and margin_mse_weight > 0.0:
        s_pos = torch.sum(q_emb * p_emb, dim=-1)
        s_negs = torch.stack([torch.sum(q_emb * n_emb, dim=-1) for n_emb in n_embs], dim=1)
        student_margins = s_pos.unsqueeze(1) - s_negs
        teacher_margins = t_pos.to(q_emb.device).unsqueeze(1) - t_negs.to(q_emb.device)
        loss_margin = F.mse_loss(student_margins, teacher_margins)
        total = loss_mnrl + margin_mse_weight * loss_margin
    else:
        s_pos = torch.sum(q_emb * p_emb, dim=-1)
        s_negs = torch.stack([torch.sum(q_emb * n_emb, dim=-1) for n_emb in n_embs], dim=1)
        loss_margin = torch.mean(torch.clamp(0.15 - (s_pos.unsqueeze(1) - s_negs), min=0.0))
        total = loss_mnrl + 0.5 * loss_margin

    return total, float(loss_mnrl.detach().item()), float(loss_margin.detach().item())


@torch.no_grad()
def evaluate_mrr(
    model: nn.Module,
    tokenizer: AutoTokenizer,
    val_examples: Sequence[Dict],
    device: torch.device,
    max_length: int = 256,
    batch_size: int = 64,
) -> Tuple[float, float]:
    model.eval()
    queries = [ex["query"] for ex in val_examples]
    corpus = sorted(set(ex["positive"] for ex in val_examples))
    ans_to_idx = {ans: idx for idx, ans in enumerate(corpus)}
    val_targets = [ans_to_idx[ex["positive"]] for ex in val_examples]

    corpus_embs_list = []
    for start in range(0, len(corpus), batch_size):
        corpus_embs_list.append(encode_texts(model, tokenizer, corpus[start : start + batch_size], device, max_length=max_length))
    corpus_embs = torch.cat(corpus_embs_list, dim=0)

    query_embs_list = []
    for start in range(0, len(queries), batch_size):
        query_embs_list.append(encode_texts(model, tokenizer, queries[start : start + batch_size], device, max_length=max_length))
    query_embs = torch.cat(query_embs_list, dim=0)

    similarities = torch.matmul(query_embs, corpus_embs.T)
    _, top_indices = torch.topk(similarities, k=min(10, len(corpus)), dim=-1)
    top_indices_np = top_indices.cpu().numpy()

    rr_sum = 0.0
    recall_sum = 0.0
    for idx, target in enumerate(val_targets):
        ranks = np.where(top_indices_np[idx] == target)[0]
        if len(ranks) > 0:
            rr_sum += 1.0 / (ranks[0] + 1)
            recall_sum += 1.0

    return rr_sum / len(val_targets), recall_sum / len(val_targets)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune HARNESS-LM MiniLM Retriever on MedQA")
    parser.add_argument("--base-model", default="outputs/harness_lm/student_hf", help="Base student HF checkpoint")
    parser.add_argument("--train-file", default="data/medqa_retriever_train.jsonl", help="Contrastive train JSONL path")
    parser.add_argument("--val-file", default="data/medqa_retriever_val.jsonl", help="Contrastive val JSONL path")
    parser.add_argument("--checkpoint-dir", default="models/medqa_retriever_checkpoints/best", help="Output HF checkpoint dir")
    parser.add_argument("--onnx-out", default="outputs/medqa_student.onnx", help="Output FP32 ONNX path")
    parser.add_argument("--quant-out", default="outputs/medqa_student_quantized.onnx", help="Output INT8 ONNX path")
    parser.add_argument("--hf-out", default="outputs/medqa_student_hf", help="Output HF save dir")
    parser.add_argument("--metrics-out", default="outputs/medqa_training_metrics.json", help="Output metrics JSON path")
    parser.add_argument("--teacher-model", default="BAAI/bge-large-en-v1.5", help="Teacher model for Margin-MSE distillation")
    parser.add_argument("--use-teacher-margins", action="store_true", help="Enable offline BGE-Large Margin-MSE distillation")
    parser.add_argument("--gradient-checkpointing", action="store_true", help="Enable gradient checkpointing for <2GB GPUs")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=None, help="Optional optimizer step cap")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.05)
    parser.add_argument("--margin-mse-weight", type=float, default=2.0)
    parser.add_argument("--val-check-steps", type=int, default=160)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    raw_train_examples = [json.loads(line) for line in open(args.train_file, "r", encoding="utf-8") if line.strip()]
    val_dataset = MedQARetrieverDataset(args.val_file)

    t_pos_sims, t_neg_sims = (None, None)
    if args.use_teacher_margins:
        t_pos_sims, t_neg_sims = precompute_teacher_margins(
            raw_train_examples,
            teacher_model_name=args.teacher_model,
            cache_path=Path("data/medqa_teacher_margins.pt"),
            max_length=args.max_length,
        )

    train_dataset = MedQARetrieverDataset(args.train_file, t_pos_sims, t_neg_sims)
    print(f"Loaded {len(train_dataset)} training examples and {len(val_dataset)} validation examples.")

    print(f"Loading base student model and tokenizer from {args.base_model}...")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    model = AutoModel.from_pretrained(args.base_model).to(device)

    if args.gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        print("Enabling gradient checkpointing...")
        model.gradient_checkpointing_enable()

    # Evaluate baseline before fine-tuning
    base_mrr, base_recall = evaluate_mrr(model, tokenizer, val_dataset.examples, device, max_length=args.max_length)
    print(f"Pre-finetuning Val MRR@10: {base_mrr:.4f} | Recall@10: {base_recall:.4f}")

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        pin_memory=torch.cuda.is_available(),
    )

    total_optimizer_steps = max(1, (len(train_loader) // args.grad_accum) * args.epochs)
    if args.max_steps is not None:
        total_optimizer_steps = min(total_optimizer_steps, args.max_steps)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, int(0.1 * total_optimizer_steps)),
        num_training_steps=total_optimizer_steps,
    )

    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    plot_steps: List[int] = []
    plot_loss: List[float] = []
    plot_val_steps: List[int] = []
    plot_val_mrr: List[float] = []
    plot_val_recall: List[float] = []
    plot_ram_usage: List[float] = []
    plot_vram_usage: List[float] = []

    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_mrr = base_mrr
    # Save initial baseline so checkpoint always exists even if step 0 was best
    model.save_pretrained(checkpoint_dir)
    tokenizer.save_pretrained(checkpoint_dir)

    global_step = 0
    print("\n" + "=" * 60)
    print("Starting Improved MedQA Fine-Tuning (MNRL + Margin-MSE)...")
    print("=" * 60)

    for epoch in range(args.epochs):
        model.train()
        epoch_loss = 0.0
        optimizer.zero_grad(set_to_none=True)

        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{args.epochs}")
        for step, (queries, positives, negatives_lists, t_pos, t_negs) in enumerate(progress_bar):
            autocast_ctx = (
                torch.autocast(device_type="cuda", dtype=torch.float16)
                if use_amp
                else torch.autocast(device_type="cpu", enabled=False)
            )
            with autocast_ctx:
                q_emb = encode_texts(model, tokenizer, queries, device, max_length=args.max_length)
                # Batch positives + all hard negatives in a single forward pass for GPU efficiency.
                bsz = len(positives)
                candidate_texts = list(positives)
                for negs in negatives_lists:
                    candidate_texts.extend(negs)
                cand_embs = encode_texts(model, tokenizer, candidate_texts, device, max_length=args.max_length)
                p_emb = cand_embs[:bsz]
                n_embs = [cand_embs[(i + 1) * bsz : (i + 2) * bsz] for i in range(len(negatives_lists))]
                loss, mnrl_val, margin_val = compute_mnrl_margin_loss(
                    q_emb=q_emb,
                    p_emb=p_emb,
                    n_embs=n_embs,
                    positives_text=positives,
                    t_pos=t_pos,
                    t_negs=t_negs,
                    temperature=args.temperature,
                    margin_mse_weight=args.margin_mse_weight,
                )
                scaled_loss = loss / args.grad_accum

            if scaler.is_enabled():
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            epoch_loss += float(loss.detach().item())

            if (step + 1) % args.grad_accum == 0 or (step + 1) == len(train_loader):
                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

                if scaler.is_enabled():
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                ram = psutil.Process().memory_info().rss / 1e6 if psutil is not None else 0.0
                vram = torch.cuda.max_memory_allocated() / 1e6 if torch.cuda.is_available() else 0.0
                plot_steps.append(global_step)
                plot_loss.append(float(loss.detach().item()))
                plot_ram_usage.append(ram)
                plot_vram_usage.append(vram)

                progress_bar.set_postfix(
                    {"loss": f"{float(loss.detach().item()):.3f}", "mnrl": f"{mnrl_val:.3f}", "vram": f"{vram:.0f}MB"}
                )

                if global_step % args.val_check_steps == 0:
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    val_mrr, val_recall = evaluate_mrr(
                        model, tokenizer, val_dataset.examples, device, max_length=args.max_length
                    )
                    plot_val_steps.append(global_step)
                    plot_val_mrr.append(val_mrr)
                    plot_val_recall.append(val_recall)
                    print(f"\n[Step {global_step}] Val MRR@10: {val_mrr:.4f} | Recall@10: {val_recall:.4f}")

                    if val_mrr > best_mrr:
                        best_mrr = val_mrr
                        model.save_pretrained(checkpoint_dir)
                        tokenizer.save_pretrained(checkpoint_dir)
                        print(f"--> Saved new best checkpoint to {checkpoint_dir}")
                    model.train()

                if args.max_steps is not None and global_step >= args.max_steps:
                    break

        if args.max_steps is not None and global_step >= args.max_steps:
            break

        # End-of-epoch validation
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        val_mrr, val_recall = evaluate_mrr(
            model, tokenizer, val_dataset.examples, device, max_length=args.max_length
        )
        plot_val_steps.append(global_step)
        plot_val_mrr.append(val_mrr)
        plot_val_recall.append(val_recall)
        print(
            f"Epoch {epoch + 1} complete. Avg Loss: {epoch_loss / len(train_loader):.4f} | "
            f"Val MRR@10: {val_mrr:.4f} | Recall@10: {val_recall:.4f}"
        )
        if val_mrr > best_mrr:
            best_mrr = val_mrr
            model.save_pretrained(checkpoint_dir)
            tokenizer.save_pretrained(checkpoint_dir)
            print(f"--> Saved new best checkpoint to {checkpoint_dir}")

    print(f"\nLoading best fine-tuned checkpoint from {checkpoint_dir}...")
    model = AutoModel.from_pretrained(checkpoint_dir).to(device)
    final_val_mrr, final_val_recall = evaluate_mrr(
        model, tokenizer, val_dataset.examples, device, max_length=args.max_length
    )

    outputs_dir = Path("outputs")
    outputs_dir.mkdir(exist_ok=True)
    onnx_path = Path(args.onnx_out)
    quant_path = Path(args.quant_out)
    save_dir = Path(args.hf_out)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    quant_path.parent.mkdir(parents=True, exist_ok=True)
    save_dir.parent.mkdir(parents=True, exist_ok=True)

    print("\nExporting best MedQA student to ONNX + INT8...")
    export_and_quantize_encoder(
        encoder_model=model,
        tokenizer=tokenizer,
        onnx_path=onnx_path,
        quantized_onnx_path=quant_path,
        hf_save_dir=save_dir,
        sequence_length=args.max_length,
    )
    print(f"Exported ONNX ({onnx_path}) & INT8 ({quant_path})")

    # Plot training summary
    fig, axs = plt.subplots(3, 1, figsize=(10, 12), sharex=False)
    axs[0].plot(plot_steps, plot_loss, label="Train Loss (MNRL + MarginMSE)", color="tab:blue", alpha=0.7)
    axs[0].set_title("MedQA Retriever Fine-Tuning Loss Curve")
    axs[0].set_ylabel("Loss")
    axs[0].grid(True)
    axs[0].legend()

    if plot_val_steps:
        axs[1].plot(plot_val_steps, plot_val_mrr, marker="o", label="Val MRR@10", color="tab:orange")
        axs[1].plot(plot_val_steps, plot_val_recall, marker="s", label="Val Recall@10", color="tab:purple")
    axs[1].set_title("Validation Retrieval Metrics Over Steps")
    axs[1].set_ylabel("Score")
    axs[1].grid(True)
    axs[1].legend()

    axs[2].plot(plot_steps, plot_ram_usage, label="System RAM (MB)", color="tab:green")
    if torch.cuda.is_available():
        axs[2].plot(plot_steps, plot_vram_usage, label="GPU VRAM (MB)", color="tab:red")
    axs[2].set_title("Hardware Memory Utilization")
    axs[2].set_xlabel("Optimizer Steps")
    axs[2].set_ylabel("Memory (MB)")
    axs[2].grid(True)
    axs[2].legend()

    plt.tight_layout()
    plot_output_path = outputs_dir / "medqa_training_plot.png"
    plt.savefig(plot_output_path)
    print(f"Training plot saved to {plot_output_path}")

    test_mrr = 0.0
    test_recall = 0.0
    test_path = "data/medqa_raw/test.jsonl"
    if os.path.exists(test_path):
        test_examples = [
            {"query": item["question"], "positive": item["answer"]}
            for item in (json.loads(line) for line in open(test_path, "r", encoding="utf-8") if line.strip())
        ]
        model.to(device)
        test_mrr, test_recall = evaluate_mrr(
            model, tokenizer, test_examples, device, max_length=args.max_length
        )
        print("\n" + "=" * 60)
        print("FINE-TUNED RETRIEVER TEST SET METRICS (top_k=10)")
        print("=" * 60)
        print(f"MRR@10:    {test_mrr * 100:.2f}%")
        print(f"Recall@10: {test_recall * 100:.2f}%")
        print("=" * 60)

    metrics_report = {
        "base_model": args.base_model,
        "teacher_model": args.teacher_model if args.use_teacher_margins else None,
        "loss": "MNRL (in-batch + hard negatives) + MarginMSE" if args.use_teacher_margins else "MNRL (in-batch + hard negatives) + Soft Margin (0.15)",
        "max_length": args.max_length,
        "epochs": args.epochs,
        "effective_batch_size": args.batch_size * args.grad_accum,
        "pre_finetune_val_mrr_at_10": float(base_mrr),
        "pre_finetune_val_recall_at_10": float(base_recall),
        "best_val_mrr_at_10": float(final_val_mrr),
        "best_val_recall_at_10": float(final_val_recall),
        "test_mrr_at_10": float(test_mrr),
        "test_recall_at_10": float(test_recall),
    }
    metrics_path = Path(args.metrics_out)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(metrics_report, handle, indent=2)
    print(f"Saved metrics report to {metrics_path}")


if __name__ == "__main__":
    main()
