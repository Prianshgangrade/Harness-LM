import os
import json
import random
import time
try:
    import psutil
except ImportError:
    psutil = None
import torch

# PyTorch Compatibility Layer (MUST be run before importing transformers)
if not hasattr(torch, "float8_e8m0fnu"):
    torch.float8_e8m0fnu = getattr(torch, "float8_e4m3fn", torch.float16)

import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel
from tqdm import tqdm
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from onnxruntime.quantization import quantize_dynamic, QuantType

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

class MedQARetrieverDataset(Dataset):
    def __init__(self, file_path: str):
        self.examples = []
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    self.examples.append(json.loads(line))
                    
    def __len__(self):
        return len(self.examples)
        
    def __getitem__(self, idx):
        item = self.examples[idx]
        query = item["query"]
        positive = item["positive"]
        negatives = item["negatives"]
        return query, positive, negatives

def collate_fn(batch):
    queries = [item[0] for item in batch]
    positives = [item[1] for item in batch]
    
    # Batch negatives: transpose list of lists
    num_negatives = len(batch[0][2])
    negatives_lists = [[] for _ in range(num_negatives)]
    for item in batch:
        for i, neg in enumerate(item[2]):
            negatives_lists[i].append(neg)
            
    return queries, positives, negatives_lists

def mean_pooling(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).type_as(last_hidden_state)
    summed = (last_hidden_state * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1.0)
    return summed / counts

class TextEncoderWrapper(nn.Module):
    def __init__(self, encoder: nn.Module) -> None:
        super().__init__()
        self.encoder = encoder

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        pooled = mean_pooling(outputs.last_hidden_state, attention_mask).float()
        return F.normalize(pooled, p=2, dim=1)

def encode_texts(model, tokenizer, texts, device, max_length=128):
    encoded = tokenizer(
        list(texts),
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt"
    )
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)
    outputs = model(input_ids=input_ids, attention_mask=attention_mask)
    pooled = mean_pooling(outputs.last_hidden_state, attention_mask).float()
    return F.normalize(pooled, p=2, dim=1)

def compute_loss(q_emb, p_emb, n_embs, margin=0.5, temperature=0.05):
    # Cosine similarities
    sim_pos = torch.sum(q_emb * p_emb, dim=-1) # (batch_size,)
    
    sim_negs = []
    for n_emb in n_embs:
        sim_negs.append(torch.sum(q_emb * n_emb, dim=-1)) # (batch_size,)
        
    # InfoNCE loss with positive margin subtraction and temperature scaling
    sim_pos_margin = sim_pos - margin
    logits = torch.stack([sim_pos_margin] + sim_negs, dim=1) / temperature
    targets = torch.zeros(logits.size(0), dtype=torch.long, device=logits.device)
    loss_infonce = F.cross_entropy(logits, targets)
    
    # Triplet margin loss
    loss_triplet = 0.0
    for sim_neg in sim_negs:
        loss_triplet += torch.mean(torch.clamp(margin - sim_pos + sim_neg, min=0.0))
    loss_triplet /= len(sim_negs)
    
    # Combine both losses for optimization robustness
    return loss_infonce + loss_triplet

def evaluate_mrr(model, tokenizer, val_examples, device, batch_size=64):
    model.eval()
    
    # Extract unique correct answers to serve as the local validation search corpus
    queries = [ex["query"] for ex in val_examples]
    corpus = list(set(ex["positive"] for ex in val_examples))
    
    # Map each correct answer to its index in the corpus
    ans_to_idx = {ans: idx for idx, ans in enumerate(corpus)}
    val_targets = [ans_to_idx[ex["positive"]] for ex in val_examples]
    
    corpus_embs_list = []
    with torch.no_grad():
        # Batch encode corpus
        for i in range(0, len(corpus), batch_size):
            batch = corpus[i : i + batch_size]
            embs = encode_texts(model, tokenizer, batch, device)
            corpus_embs_list.append(embs)
        corpus_embs = torch.cat(corpus_embs_list, dim=0) # (num_corpus, emb_dim)
        
        # Batch encode queries
        query_embs_list = []
        for i in range(0, len(queries), batch_size):
            batch = queries[i : i + batch_size]
            embs = encode_texts(model, tokenizer, batch, device)
            query_embs_list.append(embs)
        query_embs = torch.cat(query_embs_list, dim=0) # (num_queries, emb_dim)
        
        # Compute dot product similarity matrix (embeddings are normalized, so this is cosine similarity)
        similarities = torch.matmul(query_embs, corpus_embs.T)
        
        # Retrieve top 10 indices
        _, top_indices = torch.topk(similarities, k=10, dim=-1)
        top_indices = top_indices.cpu().numpy()
        
    # Calculate MRR@10 and Recall@10
    rr_sum = 0.0
    recall_sum = 0.0
    for i, target in enumerate(val_targets):
        ranks = np.where(top_indices[i] == target)[0]
        if len(ranks) > 0:
            rank = ranks[0] + 1
            rr_sum += 1.0 / rank
            recall_sum += 1.0
            
    mrr = rr_sum / len(val_targets)
    recall = recall_sum / len(val_targets)
    return mrr, recall

def main():
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 1. Load Preprocessed Data
    train_dataset = MedQARetrieverDataset("data/medqa_retriever_train.jsonl")
    val_dataset = MedQARetrieverDataset("data/medqa_retriever_val.jsonl")
    print(f"Loaded {len(train_dataset)} training examples and {len(val_dataset)} validation examples.")

    # 2. Load PyTorch Student Model
    student_hf_dir = "outputs/harness_lm/student_hf"
    print(f"Loading base student model and tokenizer from {student_hf_dir}...")
    tokenizer = AutoTokenizer.from_pretrained(student_hf_dir)
    model = AutoModel.from_pretrained(student_hf_dir)
    model.to(device)

    # Enable gradient checkpointing for GTX 1650 VRAM efficiency
    if hasattr(model, "gradient_checkpointing_enable"):
        print("Enabling gradient checkpointing...")
        model.gradient_checkpointing_enable()

    # 4. Training configuration
    epochs = 3
    batch_size = 8
    gradient_accumulation_steps = 2
    learning_rate = 2e-5
    val_check_steps = 500

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        pin_memory=torch.cuda.is_available()
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    
    # Mixed precision mixed-precision scaler
    use_amp = (device.type == "cuda")
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    # Track metrics for plotting
    plot_steps = []
    plot_loss = []
    plot_val_steps = []
    plot_val_mrr = []
    plot_ram_usage = []
    plot_vram_usage = []

    os.makedirs("models/medqa_retriever_checkpoints", exist_ok=True)
    best_mrr = -1.0
    global_step = 0

    print("\n" + "=" * 60)
    print("Starting Fine-tuning loop on GTX 1650...")
    print("=" * 60)

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs}")
        for step, (queries, positives, negatives_lists) in enumerate(progress_bar):
            autocast_ctx = torch.cuda.amp.autocast(enabled=use_amp, dtype=torch.float16) if use_amp else torch.autocast(device_type="cpu", enabled=False)
            
            with autocast_ctx:
                # Encode anchors
                q_emb = encode_texts(model, tokenizer, queries, device)
                # Encode positives
                p_emb = encode_texts(model, tokenizer, positives, device)
                # Encode negatives
                n_embs = []
                for negs in negatives_lists:
                    n_embs.append(encode_texts(model, tokenizer, negs, device))
                    
                # Compute loss
                loss = compute_loss(q_emb, p_emb, n_embs, margin=0.5, temperature=0.05)
                # Scale for gradient accumulation
                loss = loss / gradient_accumulation_steps

            # Backward pass
            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()

            epoch_loss += loss.item() * gradient_accumulation_steps

            if (step + 1) % gradient_accumulation_steps == 0:
                # Unscale and clip gradients
                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                
                # Optimizer step
                if scaler.is_enabled():
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                    
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                # Track metrics
                plot_steps.append(global_step)
                plot_loss.append(loss.item() * gradient_accumulation_steps)
                
                # Track memory usage
                ram = psutil.Process().memory_info().rss / 1e6 if psutil is not None else 0.0
                vram = torch.cuda.max_memory_allocated() / 1e6 if torch.cuda.is_available() else 0.0
                plot_ram_usage.append(ram)
                plot_vram_usage.append(vram)

                progress_bar.set_postfix({"loss": f"{loss.item() * gradient_accumulation_steps:.4f}", "vram": f"{vram:.1f}MB"})

                # 5. Validation check
                if global_step % val_check_steps == 0:
                    print(f"\n[Step {global_step}] Running validation...")
                    # Empty cache before validation to save memory
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                        
                    val_mrr, val_recall = evaluate_mrr(model, tokenizer, val_dataset.examples, device)
                    plot_val_steps.append(global_step)
                    plot_val_mrr.append(val_mrr)
                    
                    print(f"Validation MRR@10: {val_mrr:.4f} | Recall@10: {val_recall:.4f}")
                    
                    # Save checkpoint if MRR improved
                    if val_mrr > best_mrr:
                        best_mrr = val_mrr
                        checkpoint_dir = Path("models/medqa_retriever_checkpoints/best")
                        checkpoint_dir.mkdir(parents=True, exist_ok=True)
                        model.save_pretrained(checkpoint_dir)
                        tokenizer.save_pretrained(checkpoint_dir)
                        print(f"--> Saved new best model checkpoint to {checkpoint_dir}")
                        
                    model.train()

        print(f"Epoch {epoch + 1} complete. Avg Loss: {epoch_loss / len(train_loader):.4f}")

    # Load best checkpoint for final evaluation and export
    best_checkpoint = "models/medqa_retriever_checkpoints/best"
    if os.path.exists(best_checkpoint):
        print(f"\nLoading best fine-tuned model checkpoint from {best_checkpoint}...")
        model = AutoModel.from_pretrained(best_checkpoint)
        model.to(device)

    # 7. Export the fine-tuned model to ONNX
    print("\n" + "=" * 60)
    print("Step 7: Exporting Fine-tuned model to ONNX...")
    print("=" * 60)
    
    outputs_dir = Path("outputs")
    outputs_dir.mkdir(exist_ok=True)
    onnx_path = outputs_dir / "medqa_student.onnx"
    
    # Save standard artifacts as well
    save_dir = outputs_dir / "medqa_student_hf"
    model.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)
    print(f"Saved PyTorch weights to {save_dir}")
    
    model.eval()
    cpu_model = model.to("cpu")
    wrapper = TextEncoderWrapper(cpu_model)
    
    dummy_input_ids = torch.ones(1, 128, dtype=torch.long)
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
        print(f"Successfully exported fine-tuned model to ONNX at {onnx_path}")
        
        # Apply dynamic INT8 quantization
        quant_path = outputs_dir / "medqa_student_quantized.onnx"
        print(f"Applying INT8 quantization -> {quant_path}...")
        quantize_dynamic(
            model_input=onnx_path,
            model_output=quant_path,
            weight_type=QuantType.QUInt8
        )
        print("Quantization complete!")
    except Exception as e:
        print(f"ONNX Export/Quantization error: {e}")

    # Return model to target device if needed
    model.to(device)

    # 8. Generate training plot
    print("\n" + "=" * 60)
    print("Step 8: Generating Training Plot...")
    print("=" * 60)
    
    fig, axs = plt.subplots(3, 1, figsize=(10, 12), sharex=False)
    
    # Loss plot
    axs[0].plot(plot_steps, plot_loss, label="Train Loss", color="tab:blue", alpha=0.6)
    axs[0].set_title("MedQA Retriever Fine-tuning Loss Curve")
    axs[0].set_ylabel("Loss")
    axs[0].grid(True)
    axs[0].legend()
    
    # MRR Plot
    if plot_val_steps:
        axs[1].plot(plot_val_steps, plot_val_mrr, marker='o', linestyle='-', label="Val MRR@10", color="tab:orange")
    axs[1].set_title("Validation MRR@10 Over Steps")
    axs[1].set_ylabel("MRR@10")
    axs[1].grid(True)
    axs[1].legend()
    
    # Memory plot
    axs[2].plot(plot_steps, plot_ram_usage, label="System RAM (MB)", color="tab:green")
    if torch.cuda.is_available():
        axs[2].plot(plot_steps, plot_vram_usage, label="GPU VRAM (MB)", color="tab:red")
    axs[2].set_title("Hardware Memory Utilization")
    axs[2].set_xlabel("Steps")
    axs[2].set_ylabel("Memory (MB)")
    axs[2].grid(True)
    axs[2].legend()
    
    plt.tight_layout()
    plot_output_path = outputs_dir / "medqa_training_plot.png"
    plt.savefig(plot_output_path)
    print(f"Training plots saved successfully to {plot_output_path}")

    # 9. Evaluate on MedQA test set with top_k=10
    print("\n" + "=" * 60)
    print("Step 9: Evaluating Fine-tuned Retriever on MedQA Test Set...")
    print("=" * 60)
    
    test_path = "data/medqa_raw/test.jsonl"
    if os.path.exists(test_path):
        test_examples = []
        with open(test_path, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    item = json.loads(line)
                    test_examples.append({
                        "query": item["question"],
                        "positive": item["answer"]
                    })
        print(f"Loaded {len(test_examples)} test examples from {test_path}")
        
        test_mrr, test_recall = evaluate_mrr(model, tokenizer, test_examples, device)
        print("\n" + "=" * 60)
        print("FINE-TUNED RETRIEVER TEST SET METRICS (top_k=10)")
        print("=" * 60)
        print(f"MRR@10:    {test_mrr * 100:.2f}%")
        print(f"Recall@10: {test_recall * 100:.2f}%")
        print("=" * 60)
    else:
        print(f"Test set file {test_path} not found. Skipping final evaluation.")

if __name__ == "__main__":
    main()
