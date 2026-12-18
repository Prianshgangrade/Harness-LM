# HARNESS-LM: What Am I Building and Why?

> [!IMPORTANT]
> **Status: metrics are pending regeneration with the fixed pipeline.** Current measured numbers are in the
> top-level `README.md` (Results) and `results/*.json`; pre-fix numbers and why they are invalid are in
> `results/historical/README.md`. Sizes below are file sizes (MB = 10^6 bytes); memory figures marked
> "estimate" are back-of-the-envelope arithmetic, not measurements.

**Purpose:** understand the architecture in plain English — what the system does, why there are two separate
models, what it costs in disk and memory, and where it could run.

---

# Part 1: What is this project?

**HARNESS-LM is an offline "search engine + answer writer" for medical questions that runs on a CPU, with no
network after setup.** It is a research/demo system: answers are not medical advice.

```
YOU: "What causes mitral stenosis?"

STEP 1 — RETRIEVAL (the "search engine")
   The INT8 MiniLM student encodes the question; FAISS (semantic) and BM25 (lexical) each rank the corpus;
   Reciprocal Rank Fusion merges the two rankings with equal weights; optionally a cross-encoder re-ranks.

STEP 2 — CONFIDENCE GATE
   If the evidence is weak (best cosine < 0.40 and no strong lexical match covering the question's terms),
   the system says "Insufficient evidence in the indexed corpus …" and stops.

STEP 3 — GENERATION (the "answer writer")
   Phi-2 (2.7B, 4-bit GGUF via llama-cpp-python) reads the passages that fit its context window and answers.
```

This pattern is **RAG — Retrieval-Augmented Generation**.

| Approach | Problem |
|---|---|
| LLM alone | No sources; it can make up facts. |
| Retrieval alone | You get passages, not an answer — but this is still useful, so HARNESS-LM falls back to it when Phi-2 is not installed. |
| RAG + abstention | Answers are grounded in retrieved passages, and the system declines when retrieval finds nothing relevant. |

Whether retrieval actually *helps* Phi-2 on MedQA is measured, not assumed: `harness-lm eval-medqa` compares
each retrieval configuration with a closed-book baseline using a paired McNemar test
(`results/medqa_rag_eval.json`).

---

# Part 2: Why two separate models?

| | Retriever (MiniLM student) | Generator (Phi-2) |
|---|---|---|
| Job | Map text to a 384-d unit vector so similar texts are close | Read passages and write text |
| Input → output | Text → vector (cosine similarity = relevance) | Prompt → tokens |
| Runs | Once per query (corpus is pre-encoded and indexed) | Token by token |
| Compression | Distillation (335M → 22.7M parameters) + INT8 ONNX | 4-bit GGUF quantization |
| File | ~23 MB INT8 ONNX | ~1.79 GB `phi-2.Q4_K_M.gguf` |

## Where distillation fits

Distillation applies **only to the retriever**.

```
TRAINING (one-off, GPU machine)
  Teacher: BAAI/bge-large-en-v1.5 (335M, 1024-d; CLS pooling + query instruction)
     │  phase 1: relational KD (match the teacher's in-batch query→passage score distributions)
     │  phase 2: contrastive MNRL with teacher-mined hard negatives + KD
     │  select on NFCorpus dev → restore best → report once on NFCorpus test
     ▼
  Student: all-MiniLM-L6-v2 (22.7M, 384-d, mean pooling)
     │  fine-tune on MedQA train (question → correct answer), select on a 10% train holdout
     ▼
  ONNX export (opset 17) → parity check → dynamic INT8 (QInt8, per-channel, pre-processed) → ~23 MB
  The teacher is not used at inference time.

INFERENCE (any CPU)
  query → [INT8 student] → [FAISS + BM25, RRF] → [cross-encoder, optional] → [confidence gate]
        → [Phi-2 Q4_K_M, optional] → answer + passages + timings
```

"Isn't Phi-2 (2.7B) bigger than the teacher (335M)?" Yes, and that is fine: they do different jobs. The
teacher was too heavy *for retrieval*, which encodes every corpus passage and every query; distillation made
that cheap. The generator is compressed differently (4-bit weights) because its cost is per generated token.

---

# Part 3: Disk and memory

## Files

| Component | Path | Size |
|---|---|---|
| MedQA student, INT8 ONNX | `outputs/medqa_student_quantized.onnx` | 22,877,618 bytes (~22.9 MB) |
| Distilled student, INT8 ONNX | `outputs/harness_lm/student_onnx/student_encoder_quantized.onnx` | ~22.9 MB |
| Phi-2 generator | `models/phi-2.Q4_K_M.gguf` (downloaded) | ~1.79 GB |
| Cross-encoder (optional) | `models/cross-encoder-ms-marco-MiniLM-L-6-v2/` (downloaded) | tens of MB |

FP32 ONNX sizes are recorded in `outputs/artifact_sizes.json` when the training scripts are re-run (FP32 files
are not committed).

## Memory (estimates)

- **Phi-2 KV cache** at `n_ctx = 2048` (32 layers, hidden size 2560, FP16 K and V):
  `2 × 32 × 2048 × 2560 × 2 bytes ≈ 671 MB` — usually the largest single allocation.
- **Phi-2 weights** are memory-mapped; the resident set grows as pages are touched.
- **INT8 encoder + FAISS/BM25** for a corpus of ~10k passages: small (tens of MB).
- **Cross-encoder** pulls in PyTorch; skipping re-ranking avoids that dependency entirely.

Inference uses no GPU by default. `HARNESS_LM_N_GPU_LAYERS` can offload Phi-2 layers when a CUDA build of
llama.cpp is installed; training is the only step that needs a GPU.

---

# Part 4: Where could it run?

| Device | Feasible? | What would change |
|---|---|---|
| Laptop / desktop CPU | Yes — the supported target | Nothing |
| Small x86/ARM box with a few GB RAM | Likely | Lower `n_ctx`, skip re-ranking |
| Phone-class device | Retriever yes; Phi-2 tight | Smaller generator, native app; untested here |
| Microcontroller | No | — |

The retriever is the easy part; the generator dominates disk, memory and latency. Nothing in this repository
has been deployed or measured on a phone or an NPU; treat those rows as design reasoning, not results.

---

# Part 5: How to explain it in an interview

**30 seconds:** "I built an offline medical Q&A system that runs on a CPU. A small retriever finds relevant
passages with hybrid semantic + keyword search; a confidence gate refuses to answer when nothing relevant is
found; a 4-bit Phi-2 writes the answer. The retriever is a 22.7M-parameter student distilled from a 335M BGE
teacher and quantized to INT8, about 23 MB. I spent as much effort on honest evaluation — no train/test
leakage, closed-book baselines, confidence intervals — as on the models."

**Soundbites**
1. Two models, two jobs: the retriever ranks, the generator writes.
2. Two compression strategies: distillation + INT8 for the retriever, 4-bit weights for the generator.
3. The teacher is training-only.
4. Retrieval-only fallback: no Phi-2, still useful.
5. Every quoted number has a JSON file, a split and an n behind it.

**"Why not distil the generator too?"** "Distilling a generative LLM needs a much larger teacher and far more
compute; off-the-shelf 4-bit quantization gets the size down without training, which was the right trade-off
for this project."
