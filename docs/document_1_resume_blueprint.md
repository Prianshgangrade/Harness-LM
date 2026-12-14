# Document 1: Resume Blueprint for HARNESS-LM

> [!IMPORTANT]
> **Status: metrics are pending regeneration with the fixed pipeline.** The current measured numbers are in
> the top-level `README.md` (Results section) and in `results/*.json`. Pre-fix numbers, and why they are
> invalid, are listed only in `results/historical/README.md`. Do not put any number on a resume that you cannot
> point to in a committed JSON file produced by the current code (with split and n).

This document turns the HARNESS-LM codebase into resume material for ML-systems / on-device inference / ML
runtime roles. Every bullet describes something the code actually does today.

---

## Project title

**HARNESS-LM: Offline, CPU-First Medical RAG with a Distilled INT8 ONNX Retriever**

Short form: **HARNESS-LM — Offline RAG with Knowledge Distillation and INT8 ONNX Inference**

## Tech stack line

```
Python • PyTorch • ONNX / ONNX Runtime • FAISS (HNSW/Flat) • Okapi BM25 • llama-cpp-python (GGUF Q4_K_M)
Hugging Face Transformers • Sentence-Transformers • NumPy • Streamlit • pytest • ruff
```

Be precise in interviews: the project is Python; it *uses* native runtimes (ONNX Runtime, FAISS, llama.cpp
through the `llama-cpp-python` bindings) but contains no C/C++ code of its own and no CMake build.

---

## Resume bullets (X-Y-Z format, numbers as placeholders)

Fill each `[placeholder]` only from the file named next to it, after the fixed pipeline has regenerated it.

**1 — End-to-end offline RAG pipeline**

> Built an offline, CPU-first RAG pipeline (`harness_lm.pipeline.RAGPipeline`) combining an INT8 ONNX bi-encoder,
> a FAISS (HNSW/Flat) + Okapi BM25 hybrid index fused with Reciprocal Rank Fusion, optional cross-encoder
> re-ranking, a retrieval-confidence abstention gate and a 4-bit Phi-2 generator via llama-cpp-python, with
> dependency injection so every stage is unit-tested with fakes and the system degrades to retrieval-only
> when the generator or re-ranker is missing.

**2 — Knowledge distillation with leakage-free selection**

> Distilled a 335M-parameter BGE-Large teacher (CLS pooling + query instruction) into a 22.7M-parameter MiniLM
> student with relational KD followed by contrastive MNRL + KD with teacher-mined hard negatives and
> false-negative masking; trained on NFCorpus train, selected on dev (untouched baseline included as a
> candidate), restored the best checkpoint and reported once on test: student INT8 MRR@10
> `[outputs/harness_lm/training_metrics.json → test.student_int8_onnx.mrr_at_10]` vs teacher
> `[test.teacher.mrr_at_10]`, n = `[test.n_queries]`.

**3 — ONNX export and INT8 quantization**

> Exported the student to ONNX (opset 17, dynamic batch/sequence axes, TorchScript exporter with
> `dynamo=False`), verified ORT/PyTorch parity (max abs diff ≤ 1e-4) and applied dynamic INT8 quantization
> (`QInt8`, per-channel, after `quant_pre_process`), shrinking the encoder to ~23 MB
> (`[outputs/artifact_sizes.json → fp32_mb / int8_mb]`).

**4 — Domain fine-tuning without leakage**

> Fine-tuned the distilled retriever on MedQA-USMLE question→answer pairs built from the official train split
> only (deterministic 90/10 hash split with an overlap assertion against official val/test), using MNRL with
> in-batch + hard negatives and full false-negative masking plus a soft margin term (or Margin-MSE against BGE
> teacher margins), AdamW with warm-up, gradient accumulation and fp16 autocast; official test answer-string
> ranking MRR@10 `[results/retriever_eval.json → encoders.medqa_ft.mrr_at_10]`, n = 1273.

**5 — Honest evaluation harness**

> Built an evaluation layer with a non-bypassable leakage guard, greedy deterministic MCQ generation, a strict
> option-letter parser, closed-book baselines, Wilson 95 % intervals and paired exact McNemar tests, writing
> provenance-stamped JSON (git commit, encoder hashes, package versions); MedQA RAG accuracy
> `[results/medqa_rag_eval.json → configs.<name>.accuracy and ci95]` on the official test split.

**6 — Tooling and dashboard**

> Shipped a CLI (`harness-lm ask | eval-medqa | info`), a Streamlit dashboard with corpus switching, retrieval
> modes, re-ranking, a teacher-vs-student comparison and per-stage latency badges, and an atomic,
> checksum-validated FAISS index cache keyed by corpus hash, model signature and index type.

---

## Where each number comes from

| Metric | File | Field |
|---|---|---|
| MedQA answer-string ranking (committed encoders) | `results/retriever_eval.json` | `encoders.<key>.mrr_at_10`, `recall_at_10`, `option_accuracy`, `n`, `candidate_pool` |
| MedQA RAG accuracy vs closed-book | `results/medqa_rag_eval.json` | `configs.<name>.accuracy`, `ci95`, `parse_failure_rate`; `closed_book`; `paired_vs_closed_book` |
| Distillation (after retraining) | `outputs/harness_lm/training_metrics.json` | `test.teacher`, `test.student_base`, `test.student_best_fp32`, `test.student_int8_onnx` |
| MedQA fine-tune (after retraining) | `outputs/medqa_training_metrics.json` | `best.val`, `test_fp32`, `test_int8_onnx` |
| Encoder sizes | `outputs/artifact_sizes.json` | `<variant>.fp32_mb`, `int8_mb`, `reduction_pct` (MB = 10^6 bytes) |
| Latency | `results/latency.json` (`scripts/search_compare.py --output`) | `models.<name>.p50_ms`, `p95_ms` (≥ 5 warm-up, ≥ 50 timed runs) |

Commands that produce them (see `docs/COMMANDS.md`):

```bash
python scripts/eval_retriever.py --split test
harness-lm eval-medqa --eval-split test
python scripts/search_compare.py --corpus medqa-val-sample --sample-size 500 --output
python scripts/distill.py --device cuda
python scripts/finetune_medqa.py --device cuda
```

---

## Positioning table (ML runtime / orchestration roles)

| Job requirement | What HARNESS-LM actually shows |
|---|---|
| Multi-model inference orchestration | `RAGPipeline` sequences encoder → FAISS/BM25 → optional re-ranker → confidence gate → generator, with per-stage `timings_ms` |
| Model loading and lifecycle | Lazy loading of optional heavy dependencies (torch, llama_cpp, sentence-transformers); `from_defaults` loads only what is asked for |
| Quantization | Dynamic INT8 (`QInt8`, per-channel) for the encoder; 4-bit GGUF `Q4_K_M` for the generator |
| Execution graphs | ONNX export with dynamic axes and constant folding; parity check between ORT and PyTorch |
| Runtime correctness | Per-row ONNX execution so INT8 embeddings do not depend on batch-mates; atomic index cache with checksums |
| Performance analysis | Warm-up + repeated timing, p50/p95, thread settings recorded (`scripts/search_compare.py`) |
| Evaluation rigour | Leakage guard, Wilson CIs, McNemar tests, provenance in every results file |
| Cross-platform | Windows and Linux setup paths; Python 3.10–3.12; prebuilt CPU wheels for llama-cpp-python; FAISS indexes serialized through `faiss.serialize_index` so non-ASCII Windows paths work |

What *not* to claim: a custom native inference engine, a CMake build, NPU deployment, or any speed-up or
accuracy number that is not in a committed JSON file.
