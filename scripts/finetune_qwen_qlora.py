"""QLoRA 4-bit fine-tuning of Qwen2.5-1.5B-Instruct on medical rationale datasets for 4 GB VRAM."""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import time
from pathlib import Path
from typing import Any

# Import pyarrow/pandas/datasets before torch on Windows to avoid arrow.dll 0xc0000005 conflicts.
import datasets  # noqa: F401
import pandas  # noqa: F401
import psutil
import pyarrow  # noqa: F401
import torch

if not hasattr(torch, "float8_e8m0fnu"):
    torch.float8_e8m0fnu = getattr(torch, "float8_e4m3fn", torch.float16)

import bitsandbytes as bnb
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    get_cosine_schedule_with_warmup,
)


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class RationaleSFTDataset(Dataset):
    """Tokenized ChatML rationale dataset masking loss strictly on assistant completions."""

    def __init__(self, jsonl_path: Path, tokenizer: Any, max_length: int = 512, max_samples: int | None = None) -> None:
        self.samples: list[tuple[list[int], list[int]]] = []
        raw_rows = [json.loads(line) for line in jsonl_path.open("r", encoding="utf-8") if line.strip()]
        for row in raw_rows:
            messages = row["messages"]
            prompt_only = tokenizer.apply_chat_template(
                messages[:-1],
                tokenize=False,
                add_generation_prompt=True,
            )
            full_text = prompt_only + messages[-1]["content"] + (tokenizer.eos_token or "<|im_end|>")
            prompt_ids = tokenizer(prompt_only, add_special_tokens=False)["input_ids"]
            full_ids = tokenizer(full_text, add_special_tokens=False, truncation=True, max_length=max_length)["input_ids"]

            prompt_len = min(len(prompt_ids), len(full_ids))
            if len(full_ids) - prompt_len < 8:
                continue
            labels = ([-100] * prompt_len) + full_ids[prompt_len:]
            self.samples.append((full_ids, labels))
            if max_samples is not None and len(self.samples) >= max_samples:
                break

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[list[int], list[int]]:
        return self.samples[idx]


def make_collate_fn(pad_token_id: int) -> Any:
    def _collate(batch: list[tuple[list[int], list[int]]]) -> dict[str, torch.Tensor]:
        max_len = max(len(x[0]) for x in batch)
        input_ids: list[list[int]] = []
        attention_mask: list[list[int]] = []
        labels: list[list[int]] = []
        for ids, lbl in batch:
            pad_len = max_len - len(ids)
            input_ids.append(ids + [pad_token_id] * pad_len)
            attention_mask.append([1] * len(ids) + [0] * pad_len)
            labels.append(lbl + [-100] * pad_len)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    return _collate


@torch.no_grad()
def evaluate_loss(model: Any, val_loader: DataLoader, device: torch.device) -> float:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    model.eval()
    total_loss = 0.0
    steps = 0
    for batch in val_loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.amp.autocast("cuda", dtype=torch.float16):
            outputs = model(**batch)
        total_loss += float(outputs.loss.detach().item())
        steps += 1
    model.train()
    return total_loss / max(1, steps)


def merge_qlora_to_fp16(base_model_dir: Path, lora_dir: Path, merged_out_dir: Path) -> None:
    """Merge trained LoRA adapters onto clean CPU FP16 base checkpoint for GGUF export."""
    merged_out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(str(base_model_dir), local_files_only=True)
    base_model = AutoModelForCausalLM.from_pretrained(
        str(base_model_dir),
        local_files_only=True,
        dtype=torch.float16,
        device_map="cpu",
    )
    peft_model = PeftModel.from_pretrained(base_model, str(lora_dir), is_trainable=False)
    merged = peft_model.merge_and_unload()
    merged.save_pretrained(str(merged_out_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(merged_out_dir))
    del merged, peft_model, base_model
    gc.collect()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="QLoRA fine-tune Qwen2.5-1.5B-Instruct on clinical rationales.")
    parser.add_argument("--base-model", default="models/hf_qwen25_15b_instruct")
    parser.add_argument("--train-file", default="data/med_rationale_sft_train.jsonl")
    parser.add_argument("--val-file", default="data/med_rationale_sft_val.jsonl")
    parser.add_argument("--lora-out", default="outputs/qwen15b_med_qlora")
    parser.add_argument("--merged-out", default="outputs/qwen15b_med_merged")
    parser.add_argument("--metrics-out", default="outputs/qwen15b_qlora_metrics.json")
    parser.add_argument("--max-length", type=int, default=352)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--max-steps", type=int, default=16)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--eval-every", type=int, default=8)
    parser.add_argument("--max-val-samples", type=int, default=32)
    parser.add_argument("--no-grad-ckpt", action="store_true", help="Disable gradient checkpointing (requires >5 GB VRAM)")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    set_seed(args.seed)
    t0 = time.perf_counter()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for 4-bit bitsandbytes QLoRA training.")

    base_dir = Path(args.base_model)
    lora_out = Path(args.lora_out)
    merged_out = Path(args.merged_out)
    lora_out.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(str(base_dir), local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_ds = RationaleSFTDataset(Path(args.train_file), tokenizer, max_length=args.max_length)
    val_ds = RationaleSFTDataset(
        Path(args.val_file), tokenizer, max_length=args.max_length, max_samples=args.max_val_samples
    )
    print(f"Loaded SFT datasets: train={len(train_ds)}, val={len(val_ds)} (max_length={args.max_length})", flush=True)

    collate_fn = make_collate_fn(int(tokenizer.pad_token_id))
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        str(base_dir),
        local_files_only=True,
        quantization_config=bnb_config,
        dtype=torch.float16,
        device_map={"": 0},
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=not args.no_grad_ckpt)
    # Keep large vocab embeddings / lm_head in FP16 to prevent 151k-vocab FP32 VRAM spillover on 4 GB GPUs.
    for attr in ("lm_head",):
        mod = getattr(model, attr, None)
        if mod is not None and hasattr(mod, "weight"):
            mod.to(torch.float16)
    base_inner = getattr(model, "model", None)
    if base_inner is not None and hasattr(base_inner, "embed_tokens"):
        base_inner.embed_tokens.to(torch.float16)

    lora_cfg = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    device = torch.device("cuda:0")
    optimizer = bnb.optim.PagedAdamW8bit(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=0.01,
    )
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(3, args.max_steps // 10),
        num_training_steps=args.max_steps,
    )

    torch.cuda.reset_peak_memory_stats()
    base_val_loss = evaluate_loss(model, val_loader, device)
    print(
        f"Baseline Val Loss: {base_val_loss:.4f} (ppl={math.exp(min(10.0, base_val_loss)):.2f}) "
        f"| peak_alloc={torch.cuda.max_memory_allocated() / 1e6:.1f} MB",
        flush=True,
    )

    best_val_loss = base_val_loss
    # Save initial weights in case validation improves or stays near baseline
    model.save_pretrained(str(lora_out))

    opt_step = 0
    accum_loss = 0.0
    micro_step = 0
    train_losses: list[float] = []
    val_history: list[dict[str, float]] = [{"step": 0, "val_loss": round(base_val_loss, 4)}]

    model.train()
    optimizer.zero_grad(set_to_none=True)

    t_train = time.perf_counter()
    while opt_step < args.max_steps:
        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.amp.autocast("cuda", dtype=torch.float16):
                outputs = model(**batch)
                loss = outputs.loss / args.grad_accum
            loss.backward()
            accum_loss += float(outputs.loss.detach().item())
            micro_step += 1

            if micro_step % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1
                avg_step_loss = accum_loss / args.grad_accum
                train_losses.append(avg_step_loss)
                accum_loss = 0.0

                if opt_step % 5 == 0 or opt_step == 1:
                    vram_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
                    sec_per_opt = (time.perf_counter() - t_train) / max(1, opt_step)
                    print(
                        f"[Step {opt_step}/{args.max_steps}] train_loss={avg_step_loss:.4f} | "
                        f"peak_vram={vram_mb:.1f} MB | {sec_per_opt:.2f}s/step",
                        flush=True,
                    )

                if opt_step % args.eval_every == 0 or opt_step == args.max_steps:
                    val_loss = evaluate_loss(model, val_loader, device)
                    val_history.append({"step": float(opt_step), "val_loss": round(val_loss, 4)})
                    print(f"--> Eval [Step {opt_step}] val_loss={val_loss:.4f} (best={best_val_loss:.4f})", flush=True)
                    if val_loss <= best_val_loss:
                        best_val_loss = val_loss
                        model.save_pretrained(str(lora_out))
                        tokenizer.save_pretrained(str(lora_out))
                        print(f"    Saved best LoRA adapter -> {lora_out}", flush=True)

                if opt_step >= args.max_steps:
                    break

    peak_vram_mb = round(float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0), 2)
    peak_rss_mb = round(float(psutil.Process().memory_info().rss) / (1024.0 * 1024.0), 2)

    del model, optimizer, scheduler
    gc.collect()
    torch.cuda.empty_cache()

    print(f"Merging best LoRA adapters from {lora_out} into FP16 checkpoint at {merged_out}...")
    merge_qlora_to_fp16(base_dir, lora_out, merged_out)

    elapsed_sec = round(time.perf_counter() - t0, 2)
    report = {
        "base_model": str(base_dir),
        "optimizer_steps": opt_step,
        "effective_batch_size": args.batch_size * args.grad_accum,
        "max_length": args.max_length,
        "baseline_val_loss": round(base_val_loss, 4),
        "best_val_loss": round(best_val_loss, 4),
        "final_train_loss": round(train_losses[-1], 4) if train_losses else 0.0,
        "peak_vram_mb": peak_vram_mb,
        "peak_rss_mb": peak_rss_mb,
        "elapsed_sec": elapsed_sec,
        "val_history": val_history,
    }
    Path(args.metrics_out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"QLoRA training & merge complete in {elapsed_sec}s -> {args.metrics_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
