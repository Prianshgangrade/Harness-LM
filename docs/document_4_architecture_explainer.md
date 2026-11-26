# HARNESS-LM: What Am I Building and Why?

> **Purpose of this document:** Understand the project architecture in plain English — what you're building, why you need two separate models, how much memory it actually uses, and whether it can run on real edge devices.

---

# Part 1: What Is This Project?

## The One-Liner

**HARNESS-LM is an "Offline Google + ChatGPT" for medical questions, running entirely on a laptop with no internet.**

## The Two-Step Process

Think about what happens when you Google a medical question:

```
YOU: "What causes mitral stenosis?"

STEP 1 — GOOGLE SEARCH (Retrieval):
   Google searches billions of documents and finds the top 3 relevant pages.

STEP 2 — YOU READ & ANSWER (Generation):
   You read those 3 pages and formulate an answer in your own words.
```

Your project does **exactly the same thing** — but entirely offline, on your laptop:

```
YOU: "What causes mitral stenosis?"

STEP 1 — MiniLM Retriever + FAISS & BM25 Hybrid Vector Store (your "Google Search"):
   Encodes your question and runs Hybrid search (FAISS HNSW/Flat semantic similarity
   + Okapi BM25 lexical matching fused via Reciprocal Rank Fusion).
   Finds top relevant passages (with low-confidence guarding).

STEP 2 — Phi-2 Generator (your "ChatGPT"):
   Reads those 3 passages.
   Writes a human-readable answer in English.
```

This two-step pattern is called **RAG — Retrieval-Augmented Generation**.

---

## Why RAG? Why Not Just Use the LLM Directly?

| Approach | Problem |
|---|---|
| **LLM alone (no retrieval)** | The LLM hallucinates — it makes up facts because it has no source documents to reference. Dangerous for medical questions. |
| **Retrieval alone (no LLM)** | You get raw passages but no synthesized answer. The user has to read and interpret 10 documents themselves. |
| **RAG (Retrieval + Generation)** ✅ | The retriever grounds the LLM in real documents. The LLM generates a readable answer. Accuracy + usability. |

---

# Part 2: Why Two Separate Models?

## They Do Fundamentally Different Jobs

| | Retriever (MiniLM) | Generator (Phi-2) |
|---|---|---|
| **Job** | "Find me the right documents" | "Read the documents and write me an answer" |
| **Analogy** | A librarian who finds the right book | A doctor who reads the book and explains it to you |
| **Input → Output** | Text → a number (similarity score) | Text → more text (English sentences) |
| **Needs to be** | Fast (documents pre-indexed in FAISS; only query runs at search time) | Smart (needs reasoning, grammar, medical knowledge) |
| **Size** | Small is enough (22M params → 22 MB) | Must be large to write coherently (2.7B params → 1.7 GB) |

**You cannot use one model for both jobs:**
- A retriever can find documents but **cannot write** an answer
- An LLM can write answers but **hallucinates** without source documents
- RAG combines both: accurate retrieval + natural language generation

---

## Where Does Distillation Fit?

**Distillation only applies to the retriever. It has nothing to do with Phi-2.**

```
╔══════════════════════════════════════════════════════════════════╗
║  TRAINING PHASE (happens on your laptop, one time)              ║
║                                                                  ║
║  Teacher: BGE-Large (335M params, 1024-d embeddings)             ║
║       │                                                          ║
║       │  Knowledge Distillation                                  ║
║       │  (L2 alignment → Contrastive learning)                   ║
║       ▼                                                          ║
║  Student: MiniLM (22M params, 384-d embeddings)                  ║
║       │                                                          ║
║       │  ONNX Export + INT8 Quantization                         ║
║       ▼                                                          ║
║  Final Retriever: 22 MB ONNX file                                ║
║                                                                  ║
║  ⚠️  The teacher is THROWN AWAY after training.                   ║
║      It is NEVER used in the deployed pipeline.                  ║
╚══════════════════════════════════════════════════════════════════╝

╔══════════════════════════════════════════════════════════════════╗
║  INFERENCE PIPELINE (what actually runs when you ask a question) ║
║                                                                  ║
║  Query: "What causes mitral stenosis?"                           ║
║       │                                                          ║
║       ▼                                                          ║
║  [1] MiniLM Student (21.8 MB, INT8 ONNX) ← distilled + MedQA FT ║
║       │  encodes query → Hybrid FAISS HNSW + BM25 RRF (~3.1 ms)   ║
║       ▼                                                          ║
║  [2] Cross-Encoder Re-ranker (80 MB)                             ║
║       │  re-ranks top 10 → picks best 3 (50ms)                   ║
║       ▼                                                          ║
║  [3] Phi-2 LLM (1.7 GB, 4-bit GGUF) ← completely separate      ║
║       │  reads 3 passages → writes answer (2-3 seconds)          ║
║       ▼                                                          ║
║  Answer: "Mitral stenosis is most commonly caused by..."         ║
║                                                                  ║
║  ⚠️  NO teacher model anywhere. NO internet needed.              ║
╚══════════════════════════════════════════════════════════════════╝
```

### "But the generator (2.7B) is bigger than the teacher (335M) — doesn't that defeat the purpose?"

**No.** This is the key insight:

- The **teacher (335M)** was a large *retriever* — it was too big/slow for *retrieval*, where you need to process every document quickly. We distilled it into a tiny 22M student to make retrieval fast.
- **Phi-2 (2.7B)** is a *generator* — it's a completely different model for a completely different task. Generation requires much more knowledge (grammar, reasoning, world knowledge) than retrieval.
- They serve **different purposes** and are compressed using **different strategies**:
  - Retriever: Knowledge Distillation (335M → 22M) + INT8 quantization
  - Generator: INT4 quantization (2.7B → 1.7 GB) + memory-mapped loading

**The distillation was about making the retriever edge-viable. The generator was already edge-viable via 4-bit quantization.**

---

# Part 3: Actual Memory & VRAM Requirements

## Your Actual Model File Sizes (from your project)

| Component | File | Disk Size |
|---|---|---|
| Student Retriever (FP32 ONNX) | `student_encoder.onnx` | 86.2 MB |
| Student Retriever (INT8 ONNX) ✅ | `medqa_student_quantized.onnx` / `student_encoder_quantized.onnx` | 21.8 MB |
| Phi-2 Generator (4-bit GGUF) | `phi-2.Q4_K_M.gguf` | 1.66 GB |
| Cross-Encoder Re-ranker | downloaded from HuggingFace | ~80 MB |
| **TOTAL on disk** | | **~1.86 GB** |

> Note: The teacher model (BGE-Large, ~1.3 GB) is NOT included — it's only used during training.

## Runtime Memory Breakdown

### What's in RAM (System Memory)?

| Component | RAM Usage | Notes |
|---|---|---|
| Python + libraries | ~300 MB | PyTorch, transformers, ONNX Runtime, etc. |
| ONNX Runtime (INT8 student) | ~50 MB | INT8 model + arena allocator for activations |
| Cross-Encoder (PyTorch, FP32) | ~350 MB | Full model loaded for re-ranking |
| Phi-2 (mmap'd GGUF) | ~200-400 MB working set | Only actively-used pages loaded; full file is 1.66 GB |
| KV-Cache (Phi-2, n_ctx=2048) | ~655 MB | Pre-allocated FP16 buffer for generation |
| FAISS + BM25 Hybrid Store | <1–2 MB | Dense unit vectors + in-memory Okapi BM25 inverted index (persisted to disk) |
| **TOTAL RAM (peak)** | **~1.6–1.8 GB** | |

### What's in VRAM (GPU Memory)?

In your current pipeline, **the inference runs almost entirely on CPU**:

| Component | VRAM Usage | Notes |
|---|---|---|
| ONNX Runtime student | 0 MB | Runs on CPU EP |
| Cross-Encoder | 0 MB | Explicitly set to `device="cpu"` |
| Phi-2 via llama.cpp | 0 MB | Runs on CPU with mmap |
| **TOTAL VRAM at inference** | **~0 MB** | |

> **Important:** Your inference pipeline currently uses **zero VRAM**. It runs entirely on CPU. VRAM is only needed during the training/distillation phase (~2.8 GB for the student + activations + optimizer).

### Training vs. Inference Memory

| Phase | VRAM Needed | RAM Needed |
|---|---|---|
| **Training (distillation)** | ~2.8 GB (student + activations) | ~4 GB (teacher on CPU + data) |
| **Inference (RAG pipeline)** | ~0 GB (all on CPU) | ~1.6-1.8 GB |

---

# Part 4: Can This Run on Real Edge Devices?

## Honest Assessment

### ✅ What Works Right Now (Your Laptop)

Your pipeline runs entirely locally on your laptop with:
- **0 GB VRAM** needed (everything on CPU)
- **~1.6-1.8 GB RAM** working set
- **~1.86 GB disk** for all models
- No internet required

### ⚠️ Edge Device Feasibility — It Depends on the Device

| Device Category | RAM | CPU | Can It Run? | What Needs to Change |
|---|---|---|---|---|
| **Laptop / Desktop** | 8-32 GB | x86 multi-core | ✅ Yes — runs now | Nothing |
| **Medical Kiosk / Industrial PC** | 4-16 GB | x86/ARM | ✅ Yes | Reduce n_ctx from 2048 → 512 |
| **Raspberry Pi 5** | 4-8 GB | ARM Cortex-A76 | ⚠️ Barely | Very slow (~30-60s per query), swap Phi-2 for TinyLlama 1.1B |
| **Smartphone (8 GB RAM)** | 8 GB (shared) | ARM + NPU | ⚠️ Possible | Need native app, QNN EP for NPU, smaller LLM |
| **Smartphone (4 GB RAM)** | 4 GB (shared) | ARM | ❌ Too tight | Phi-2 KV-cache alone needs 655 MB; need much smaller LLM |
| **Microcontroller / IoT** | 256 MB-1 GB | ARM Cortex-M | ❌ No | Cannot run transformer models |

### The Bottleneck is Phi-2, Not the Retriever

The retriever is already edge-ready:
- **22 MB model** — fits on any device
- **3ms latency** — fast on any CPU
- **<50 MB RAM** — trivial

The blocker for smaller edge devices is Phi-2:
- **1.66 GB on disk** — tight for phones
- **655 MB KV-cache** — at n_ctx=2048
- **2-3 second generation** — on a modern laptop CPU

### What You'd Change for True Edge (Phone / Kiosk)

| Change | Impact |
|---|---|
| **Swap Phi-2 (2.7B) for TinyLlama (1.1B)** | You already have `tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf` (638 MB) in your `models/` folder! |
| **Reduce n_ctx from 2048 → 512** | KV-cache drops from 655 MB → ~160 MB |
| **Use QNN Execution Provider** | Offload INT8 retriever to Snapdragon NPU for 5-10× speedup |
| **Skip the cross-encoder re-ranker** | Saves ~350 MB RAM, removes PyTorch dependency entirely |
| **Use ONNX Runtime Mobile** | Stripped-down ORT without PyTorch — ~10 MB library |

### Edge-Optimized Pipeline (Hypothetical)

```
Component                    Disk        RAM (working set)
─────────────────────────────────────────────────────────
MiniLM INT8 (ONNX)           22 MB       ~50 MB
TinyLlama 1.1B (4-bit GGUF)  638 MB      ~150 MB (mmap)
KV-Cache (n_ctx=512)          -           ~60 MB
ONNX Runtime Mobile           10 MB       ~20 MB
─────────────────────────────────────────────────────────
TOTAL                         ~670 MB     ~280 MB
```

**This would comfortably run on any device with 1+ GB RAM.**

---

# Part 5: How to Explain This in an Interview

## The 30-Second Version

> "I built an offline medical Q&A system that runs entirely on a laptop — no cloud, no internet. It works in two steps: a tiny retriever model finds relevant medical documents, then a small language model reads them and writes an answer.
>
> The challenge was making both models small enough for edge devices. I used two different compression strategies: for the retriever, I used knowledge distillation — training a small 22-million-parameter model to mimic a large 335-million-parameter teacher, then quantizing it to INT8 at just 22 megabytes. For the generator, I used 4-bit quantization and memory-mapped loading to run a 2.7-billion-parameter model from just 1.7 gigabytes on disk."

## The Key Soundbites to Memorize

1. **"Two models, two jobs"** — Retriever finds documents, Generator writes answers. Completely separate.
2. **"Two compression strategies"** — Distillation for the retriever (335M → 22M), 4-bit quantization for the generator.
3. **"The teacher is discarded after training"** — It only exists to teach the student. It never runs in production.
4. **"The whole pipeline runs on CPU"** — Zero VRAM needed at inference time.
5. **"Under 2 GB total"** — All models combined fit in under 2 GB of disk and 1.8 GB of RAM.

## If Asked: "Why Not Distill the Generator Too?"

> "Because there's no viable distillation target. You'd need to distill from a 70B+ parameter teacher into a smaller student LLM, which requires thousands of GPU-hours and massive datasets. 4-bit quantization achieves a similar goal — shrinking Phi-2 from 10.8 GB to 1.7 GB — without any training at all. It's the right compression tool for autoregressive models where the output is discrete tokens rather than continuous embeddings."

## If Asked: "Can This Actually Run on a Phone?"

> "The retriever — absolutely, it's 22 MB and runs in 3ms. The generator is the bottleneck — Phi-2 at 1.7 GB is too large for phones with 4 GB RAM. But I already have TinyLlama 1.1B in the project at 638 MB, and with n_ctx reduced to 512, the whole pipeline would fit in ~280 MB working set. On a Snapdragon 8 Gen 3, the retriever could run on the Hexagon NPU via ONNX Runtime's QNN execution provider for even faster inference."

---

> [!TIP]
> ## Quick Reference: The Numbers
>
> | What | Size | Purpose |
> |---|---|---|
> | Teacher (BGE-Large) | 335M params / ~1.3 GB | Train only — discarded after |
> | Student (MiniLM-L6) | 22M params / 22 MB (INT8) | Retriever — deployed |
> | Cross-Encoder | ~80 MB | Re-ranker — optional |
> | Phi-2 | 2.7B params / 1.66 GB (4-bit) | Generator — deployed |
> | TinyLlama (backup) | 1.1B params / 638 MB (4-bit) | Lighter generator option |
> | Total inference RAM | ~1.6-1.8 GB | On CPU, no GPU needed |
> | Total inference VRAM | 0 GB | Everything runs on CPU |
