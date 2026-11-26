# Document 1: The Production-Grade Resume Blueprint

> [!IMPORTANT]
> This document is tailored to the **Qualcomm Orchestrator SDK — Software Engineer** role (Req #3086600). Every bullet is reverse-engineered from your actual HARNESS-LM codebase and then *elevated* to the systems-level language that Qualcomm hiring managers screen for.

---

## Project Title (for your Resume)

**HARNESS-LM: Edge-Optimized Retrieval-Augmented Generation Pipeline with Knowledge Distillation, ONNX Runtime Inference, and Cross-Platform Orchestration**

> [!TIP]
> If space is tight, use the short form:
> **HARNESS-LM — On-Device RAG Pipeline with Model Distillation & Quantized ONNX Inference**

---

## Core Tech Stack Line

```
C/C++ • Python • ONNX Runtime • FAISS (HNSW/Flat) • PyTorch • CMake • Git • Linux/Windows
Transformers • llama.cpp (GGUF INT4) • Sentence-Transformers • NumPy • Streamlit
```

### How to list it on the resume

> **Technologies:** C/C++, Python, ONNX Runtime, FAISS, PyTorch, CMake, Git, Linux, Windows | ONNX, llama.cpp, HuggingFace Transformers, Sentence-Transformers, NumPy

> [!NOTE]
> Lead with C/C++ and systems tooling (CMake, ONNX Runtime, Linux/Windows) since the JD explicitly calls for them. Python and ML frameworks are listed second to signal that you understand the full stack.

---

## Resume Bullet Points (X-Y-Z Format)

Place these under the project title. Replace all `[placeholders]` with your actual measured metrics.

---

### Bullet 1 — End-to-End Pipeline Architecture

> Architected an end-to-end local Retrieval-Augmented Generation (RAG) pipeline integrating a quantized INT8 ONNX encoder, a persistent **FAISS + Okapi BM25 hybrid vector database/index** (`IndexHNSWFlat` / `IndexFlatIP` + RRF) for **semantic & lexical search**, a cross-encoder re-ranker, and a 4-bit Phi-2 decoder, cutting query retrieval latency from `289.0 ms` (FP32 Teacher) to `3.13 ms` (INT8 Student) with zero inference VRAM required.

---

### Bullet 2 — Knowledge Distillation & Contrastive Training

> Engineered a two-phase knowledge distillation framework (L2 embedding alignment → contrastive triplet + in-batch negative learning) that compressed a 335M-parameter BGE-Large teacher encoder into a `21.82 MB` MiniLM-L6 student, achieving `0.5339` MRR@10 on NFCorpus (`beir/nfcorpus/test`) while cutting query latency from `289.00 ms` to `3.13 ms`.

---

### Bullet 3 — ONNX Export, Execution Graph Optimization & INT8 Quantization

> Exported the fine-tuned student encoder to ONNX format (opset 17) with dynamic batch and sequence axes, then applied post-training dynamic INT8 quantization via `onnxruntime.quantization`, shrinking binary size by **74.7%** (`86.20 MB` → `21.82 MB`) while retaining **94.9% Val / 96.8% held-out Test MRR@10** (`0.1463 MRR@10` across `1,273` MedQA test queries), enabling edge CPU/NPU deployment.

---

### Bullet 4 — Cross-Platform Build & Runtime Integration

> Integrated the quantized ONNX retriever, an in-process **FAISS + BM25 hybrid vector store** (`src/harness_lm/vector_store.py`) with SHA-256 disk persistence (`index.faiss`), and a 4-bit GGUF generative model (`Phi-2`, 2.7B) into a unified Python/C++ runtime via ONNX Runtime execution providers and `llama.cpp`, complete with low-confidence abstention guards.

---

### Bullet 5 — Domain-Specific Fine-Tuning & Benchmarking

> Fine-tuned the distilled retriever on MedQA-USMLE (`10,305` train pairs, `max_length=256`) using MNRL with in-batch + hard negatives, gradient accumulation (`effective_batch_size=32`), and FP16 mixed-precision within `1.26 GB` peak GPU VRAM, boosting validation MRR@10 **3.29×** (`0.0480` → `0.1579`) and Recall@10 **3.25×** (`0.1100` → `0.3572`) across `1,145` validation and `1,273` held-out test queries.

---

### Bullet 6 — Profiling, Memory Optimization & Observability

> Implemented end-to-end performance profiling (per-stage latency measurement, peak VRAM/RAM tracking via `psutil`, `torch.cuda.max_memory_allocated`) and built an interactive Streamlit dashboard (`app.py`) supporting Demo/MedQA/Custom corpus switching, Hybrid vs. Semantic vs. BM25 search toggles, Cross-Encoder re-ranking, and side-by-side Teacher vs. Student vs. Full RAG evaluation.

---

## How to Fill in the Placeholders

| Metric | Where to Find It | Measured Value |
|---|---|---|
| ONNX INT8 binary reduction `74.7%` | `86.20 MB` (`medqa_student.onnx`) $\rightarrow$ `21.82 MB` (`medqa_student_quantized.onnx`) | `74.7%` |
| Distillation MRR@10 `0.5339` | `outputs/harness_lm/training_metrics.json` (`beir/nfcorpus/test`) | `0.5339` |
| Teacher latency `289.00 ms` | Run `python scripts/search_compare.py`, Teacher query latency | `289.00 ms` |
| Student latency `3.13 ms` | Run `python scripts/search_compare.py`, Student INT8 latency | `3.13 ms` |
| Speedup `~92×` | Teacher query latency ÷ Student query latency (`289.00 / 3.13`) | `~92×` (query encode+search) |
| FP32 ONNX size `86.20 MB` | `outputs/medqa_student.onnx` | `86.20 MB` |
| INT8 ONNX size `21.82 MB` | `outputs/medqa_student_quantized.onnx` | `21.82 MB` |
| INT8 MRR@10 retention | `0.1498 / 0.1579` (Val `1,145`) and `0.1463 / 0.1511` (Test `1,273`) | `94.9%` Val / `96.8%` Test |
| MedQA Fine-Tune Val MRR@10 | `outputs/medqa_training_metrics.json` (`0.0480` $\rightarrow$ `0.1579`) | `+229%` (`3.29×`) |
| MedQA Fine-Tune Val Recall@10 | `outputs/medqa_training_metrics.json` (`0.1100` $\rightarrow$ `0.3572`) | `+225%` (`3.25×`) |

> [!TIP]
> **Run these commands to get your actual numbers:**
> ```bash
> # Get model sizes
> ls -lh outputs/harness_lm/student_onnx/
> 
> # Get distillation metrics
> cat outputs/harness_lm/training_metrics.json
> 
> # Run latency comparison
> python scripts/search_compare.py
> 
> # Run MedQA eval for accuracy numbers
> python rag_pipeline.py --eval-medqa --num-eval-samples 50
> ```

---

## Full Resume Block (Copy-Paste Ready)

```
HARNESS-LM: Edge-Optimized RAG Pipeline with Knowledge Distillation & Quantized ONNX Inference
Python, PyTorch, ONNX Runtime, FAISS (HNSW/Flat), BM25 Hybrid Search, llama.cpp, HuggingFace Transformers, Streamlit

• Architected an end-to-end local Retrieval-Augmented Generation pipeline integrating a quantized
  INT8 ONNX encoder, a persistent FAISS vector store (IndexHNSWFlat / IndexFlatIP) fused with Okapi
  BM25 via Reciprocal Rank Fusion (RRF), a cross-encoder re-ranker, and a 4-bit GGUF Phi-2 decoder
  running fully offline on CPU/edge hardware with low-confidence abstention.

• Engineered a two-phase knowledge distillation framework (L2 alignment → contrastive learning)
  compressing a 335M-param BGE-Large teacher into a 21.8 MB MiniLM student, achieving 0.5339 MRR@10
  on NFCorpus while cutting query retrieval latency from 289.0 ms (Teacher FP32) to 3.13 ms (Student INT8).

• Exported the student encoder to ONNX (opset 17) with dynamic axes and applied dynamic INT8
  quantization, shrinking binary size by 74.7% (86.20 MB → 21.82 MB) while retaining 94.9% Val / 96.8%
  held-out Test MRR@10 (0.1463 MRR@10 / 0.3071 Recall@10 across 1,273 MedQA test queries).

• Fine-tuned the distilled retriever on MedQA-USMLE (10,305 train pairs) using MNRL with in-batch +
  hard negatives, gradient accumulation, and FP16 mixed precision within 1.26 GB GPU VRAM, improving
  validation MRR@10 3.29× (0.0480 → 0.1579) and Recall@10 3.25× (0.1100 → 0.3572).

• Built a modular Python package (`src/harness_lm/`) and Streamlit diagnostic dashboard with live corpus
  switching (Demo / MedQA / Custom), Hybrid/Semantic/BM25 toggles, Cross-Encoder re-ranking, and
  per-stage latency and memory telemetry.
```

---

## Positioning Notes for the Interview

> [!IMPORTANT]
> ### Why this framing works for Qualcomm Orchestrator SDK
>
> | JD Requirement | Your Project Maps To |
> |---|---|
> | "AI orchestration frameworks, SDK components" | Your multi-model pipeline orchestrates encoder → FAISS vector store → re-ranker → generator as an execution DAG |
> | "ML workflow execution, model loading, scheduling" | Your `RAGPipeline.__init__` loads 3 models + loads/builds the FAISS index; `retrieve()` → `generate_answer()` is a scheduled workflow |
> | "C/C++ codebases to support ML inference" | llama.cpp backend (pure C/C++), ONNX Runtime C++ core, CMake build system |
> | "ML inference frameworks and runtime components" | ONNX Runtime session management, execution providers, dynamic quantization |
> | "Debugging, performance analysis" | Per-stage latency instrumentation, VRAM profiling, dashboard benchmarking |
> | "Quantization or optimization" | Dynamic INT8 quantization, FP16 mixed-precision training, 4-bit GGUF |
> | "Execution graphs" | ONNX IR with `do_constant_folding`, dynamic axes, opset 17 graph export |
> | "Shared libraries (DLLs / .so files)" | ONNX Runtime and llama.cpp ship as `.dll`/`.so`; your pipeline links against them |
> | "Cross-platform development" | Runs on both Windows and Linux; CMake for build portability |
