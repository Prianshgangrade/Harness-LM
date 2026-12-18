# HARNESS-LM: Complete Interview Preparation Guide

> [!IMPORTANT]
> **Status: metrics are pending regeneration with the fixed pipeline.** Current measured numbers are in the
> top-level `README.md` (Results) and `results/*.json`; pre-fix numbers and why they are invalid are in
> `results/historical/README.md`. The original version of this guide is kept unchanged in
> `docs/archive/harness_lm_interview_prep_og.md`; it describes the pre-fix code and its numbers must not be
> quoted.

**How to use this guide:** read Section 1 aloud until it feels natural, study Section 2 for the reasoning, then
drill Section 3 by covering the answers. Quote a number only if you can name the JSON file, split and n.

---

# Section 1: The project story

## 1.1 The 2-minute pitch

> "I built **HARNESS-LM**, an offline, CPU-first retrieval-augmented QA system for medical questions — no cloud
> calls after setup.
>
> **Compression.** I distilled a 335M-parameter BGE-Large retriever into a 22.7M-parameter MiniLM student with
> relational knowledge distillation and then contrastive training with teacher-mined hard negatives, fine-tuned
> it on MedQA question→answer pairs, exported it to ONNX and quantized it to INT8 — about 23 MB.
>
> **Retrieval and generation.** At query time the INT8 encoder and BM25 rank the corpus, Reciprocal Rank Fusion
> merges them, an optional cross-encoder re-ranks, and a confidence gate decides whether there is enough
> evidence; if so, a 4-bit Phi-2 running through llama-cpp-python writes the answer from passages fitted to its
> context window. Without Phi-2 it still works as a search tool.
>
> **Honest evaluation.** The part I'm proudest of: I audited my first version, found train/test leakage, a
> broken answer parser and a mis-configured teacher, and rebuilt the evaluation — official splits, a leakage
> guard that cannot be bypassed, closed-book baselines, Wilson intervals and McNemar tests. The current numbers
> are in the README with their JSON files."

## 1.2 The 5-minute walkthrough

### Problem (30 s)
> "RAG usually means a big embedding model and a big LLM on a server. I wanted the whole thing on one CPU,
> offline, and I wanted every number I report to survive scrutiny."

### Distillation (90 s)
> "Teacher: `BAAI/bge-large-en-v1.5`, 1024-d, used the way it was trained — CLS pooling and the query instruction
> on queries. Student: `all-MiniLM-L6-v2`, 384-d, mean pooling. Instead of projecting embeddings across the
> dimension gap, phase 1 matches the *score distributions*: for a batch of queries and passages, the student's
> softmax over query→passage similarities is pulled toward the teacher's with a KL loss. Phase 2 adds a
> contrastive MNRL loss with in-batch and teacher-mined hard negatives, masking false negatives. I train on
> NFCorpus train, pick the best epoch on dev — the untouched student is a candidate too — restore it, and only
> then evaluate once on test, for the teacher, the base student, the FP32 student and the INT8 ONNX student."

### Export and quantization (60 s)
> "ONNX export at opset 17 with dynamic batch and sequence axes, checked with `onnx.checker` and an ORT-vs-PyTorch
> parity test. Then dynamic INT8: `quant_pre_process`, then `quantize_dynamic` with signed per-channel weights.
> One subtle issue: dynamic quantization picks the activation scale from the whole input tensor, so in a padded
> batch a text's embedding depends on its neighbours. I run the session one row at a time so embeddings are
> batch-invariant."

### RAG pipeline (60 s)
> "FAISS HNSW or Flat on unit vectors plus Okapi BM25, fused with RRF at equal weights so a keyword-only match can
> still surface — important for drug names and acronyms. Optional cross-encoder re-ranking over 10 candidates.
> Then the confidence gate: answer only if the best cosine is at least 0.40, or the best BM25 is at least 3.0
> and the top passage covers half of the query's terms. Prompts are fitted to Phi-2's context with its own
> tokenizer, so they can never overflow."

### Domain fine-tuning and evaluation (60 s)
> "MedQA training pairs come only from the official train split, with a deterministic 10 % hash holdout for
> selection. Fine-tuning uses MNRL plus a soft margin term, or Margin-MSE against teacher margins. For the RAG
> evaluation, the knowledge base is 'case memory' built from train questions, every test question is checked
> against it for overlap before scoring, answers are generated greedily and parsed with strict rules, and each
> retrieval configuration is compared with a closed-book baseline."

---

# Section 2: Why we did what we did

### Why BGE-Large as the teacher?
Strong open retriever with a documented usage convention (CLS pooling, query instruction). Using it any other way
— mean pooling, no instruction — distils a degraded teacher; that was one of the bugs fixed in the rebuild.

### Why MiniLM-L6 as the student?
22.7M parameters, 384-d, 6 layers: fast on a CPU, small after INT8, and a well-known sentence-embedding baseline
whose untouched version we can always compare against.

### Why relational KD instead of an embedding-regression loss?
Retrieval quality is about rankings. Matching score distributions transfers exactly that, needs no projection
across 1024 → 384 dimensions, and treats queries and passages consistently.

### Why a contrastive phase?
KD teaches the teacher's preferences; MNRL with hard negatives sharpens the decision between the positive and
plausible distractors. False-negative masking prevents penalising the model for scoring a duplicate positive high.

### Why select on dev and report on test once?
Anything used to pick a checkpoint is no longer a held-out estimate. Selection on dev + a single test evaluation
after restoring the best checkpoint is the only way the test number means something.

### Why ONNX + ONNX Runtime?
Portable, fast CPU inference without torch at run time (torch is optional and imported lazily), and a standard
quantization toolkit.

### Why dynamic INT8 (not static, not QAT)?
No calibration set, no retraining, good kernel support on CPUs; signed per-channel weights preserve accuracy.

### Why Phi-2 Q4_K_M through llama-cpp-python?
A 2.7B model that answers reasonably in a ~1.79 GB file, CPU-friendly 4-bit kernels, memory-mapped loading, and
prebuilt CPU wheels — no compiler required.

### Why hybrid search with equal RRF weights?
Dense retrieval handles paraphrase; BM25 handles rare exact terms. Down-weighting BM25 can make it impossible for
a lexical-only hit to reach the top-k, so the weights are equal by default.

### Why an abstention gate?
For a medical demo, "insufficient evidence" is better than a fluent guess grounded in irrelevant passages.

### Why MedQA case memory as the corpus, and why only from train?
MedQA has no reference knowledge base; past solved cases from the training split are a realistic "memory".
Building it from the evaluation split would put answer keys in the corpus — that was the original leak.

### Why a Streamlit dashboard?
To show retrieval results, scores, abstention decisions and latency side by side, and to read the committed
metrics files — with all untrusted text escaped through `harness_lm.ui`.

---

# Section 3: Interview questions and answers

## A. Knowledge distillation

**A1: Why distil instead of training a small model from scratch?**
The teacher's soft similarity structure carries more information per example than binary relevance labels,
which matters with a small training set like NFCorpus.

**A2: What happens in one phase-1 training step?**
Take a batch of queries with a positive (and hard negatives); look up cached teacher embeddings; encode with the
student; compute both score matrices; KL(teacher ‖ student) over row-wise softmaxes at temperature 0.05;
backward; optimizer step every `grad_accum` micro-batches.

**A3: What does temperature 0.05 do?**
It sharpens the softmax so the loss focuses on the top of the ranking; a temperature of 1.0 over cosine scores
in [−1, 1] gives nearly uniform distributions and weak gradients.

**A4: How are hard negatives chosen?**
`--negatives teacher-hard` samples from the teacher's top-ranked passages that are not judged relevant
(`--hard-negative-depth` controls the pool); `random` samples unjudged passages.

**A5: How do you know distillation helped?**
The untouched student's dev score is the first selection candidate, and the test report includes the base
student next to the distilled one. If training never beats the baseline, the script exports the base weights and
says so.

**A6: How would you improve it?**
More training queries (larger in-domain data), multiple teachers, longer phase 2 with more hard negatives,
and evaluating on more than one BEIR dataset.

## B. ONNX and quantization

**B1: What happens inside `torch.onnx.export()`?**
The TorchScript exporter traces the module with dummy inputs, converts ops to ONNX opset 17, marks dynamic axes,
folds constants and writes a protobuf with the graph and weights. We then run `onnx.checker` and a parity test.

**B2: Dynamic vs static INT8?**
Static fixes activation ranges from a calibration set; dynamic computes them per input at run time. Dynamic needs
no calibration and suits transformer encoders on CPU; its per-tensor activation scale is why we encode row by row.

**B3: The math for one weight tensor?**
Per output channel c: `scale_c = max|W_c| / 127`, `q = round(W / scale_c)` clipped to [−127, 127] (symmetric
signed). At run time activations are quantized with a scale from their observed range, integer MatMul
accumulates in int32, and the result is rescaled to float.

**B4: Why is the size reduction a bit less than 4×?**
Scales, zero-points, non-quantized tensors (embeddings, LayerNorm parameters, biases) and graph metadata stay in
higher precision. `outputs/artifact_sizes.json` records FP32 and INT8 sizes once the training scripts run.

**B5: Could the retriever use 4-bit?**
Possibly with careful per-group quantization, but the encoder is already ~23 MB; the accuracy risk is not worth
the few MB saved.

**B6: What are ORT execution providers?**
Backends ORT assigns graph partitions to (CPU, CUDA, DirectML, vendor NPU providers); unsupported nodes fall back to
CPU with copies. HARNESS-LM uses the CPU provider; no accelerator provider is implemented or measured.

**B7: What is constant folding?**
Pre-computing subgraphs whose inputs are constants at export/optimisation time, so they are not executed per
inference.

## C. RAG pipeline

**C1: How does the FAISS store work, and why not a vector DB server?**
In-process `faiss-cpu`, HNSW (M = 32) or Flat, inner product on unit vectors; cached per corpus/encoder/index
type with checksums and atomic saves. No server process is needed for an offline single-user tool.

**C2: Cross-encoder vs bi-encoder?**
The bi-encoder embeds query and passage separately (fast, indexable); the cross-encoder reads them together
(slower, usually more precise), so it only re-scores a short candidate list. Its effect on MedQA answers is
measured by the `hybrid_top10_rerank3` configuration in `results/medqa_rag_eval.json`, not assumed.

**C3: Data flow from query to answer?**
Encode → FAISS + BM25 → RRF → optional re-rank → confidence gate → prompt with `[Document n]` blocks ending in
`[END OF DOCUMENTS]`, fitted to the budget → Phi-2 → `RAGAnswer` with text, passages, confidence, abstained flag,
per-stage timings and prompt token count.

**C4: KV cache?**
Per-layer keys/values of all previous tokens so each new token needs one forward step; for Phi-2 at
`n_ctx = 2048` in FP16 that is roughly 671 MB (estimate).

**C5: Why temperature 0.0 for multiple choice and 0.2 for free text?**
Multiple-choice evaluation must be deterministic and reproducible (greedy, fixed seed, 16 tokens, stops at a
blank line); free text allows a little variation (0.2, 256 tokens). Temperature is passed per call, never to the
`Llama(...)` constructor.

**C6: How does memory-mapped loading work?**
llama.cpp maps the GGUF file; pages are read on first touch and can be evicted, so start-up is fast and memory
grows as layers are used.

**C7: How do you parse the model's answer letter?**
`generation.parse_option_letter`: (1) a leading capital A–E like `D`, `(D)`, `D.` — "A 45-year-old" is an
article, not a letter; (2) a cue like "answer is D" with a capital letter; (3) the unique option text found as a
whole word, earliest match wins, ties → `None`. `None` is wrong and counted as a parse failure. The old parser
scanned the first few characters for any letter, which mis-read most outputs.

## D. MedQA fine-tuning

**D1: How was the training data built?**
From the official train split only: query = question, positive = gold answer text, negatives = up to 3 other
options with different text; a deterministic hash split by question key gives 90 % train / 10 % selection; a
manifest asserts zero overlap with official val and test.

**D2: Which loss?**
MNRL with in-batch + hard negatives and false-negative masking, plus 0.5 × a soft margin term (margin 0.15); or
Margin-MSE against cached BGE teacher margins (`--use-teacher-margins`).

**D3: How do you fit training on a small GPU?**
Micro-batches with gradient accumulation (`--grad-accum`), fp16 autocast with GradScaler on CUDA, a cached
teacher so it never runs during student steps, and shorter max lengths if needed.

**D4: What is tracked during training?**
Train loss and selection MRR@10 per epoch (or every `--val-check-steps`), the best step, pre-fine-tune baselines,
and once after selection the official test metrics for FP32 and INT8 — all in
`outputs/medqa_training_metrics.json`, plus a training-curve plot.

## E. Systems

**E1: How would you move this to production C++?**
Keep the ONNX model and GGUF; use the ORT C++ API and the llama.cpp C API, a C++ BM25/FAISS index, and replicate
the Python behaviour exactly (tokenizer, per-row encoding, RRF, confidence rule) with golden-output tests
generated from the Python version.

**E2: Arena allocation vs malloc/free?**
An arena pre-allocates a pool and hands out sub-buffers, avoiding per-op allocator calls and fragmentation; ORT
uses one for activations.

**E3: What happens in `InferenceSession.run()`?**
Inputs are bound, the pre-planned execution order runs kernels on the assigned provider, intermediate buffers are
reused per the memory plan, and outputs are copied to NumPy.

**E4: How would you debug a performance regression?**
Reproduce with `scripts/search_compare.py` (warm-up + repeats, p50/p95), compare thread settings
(`HARNESS_LM_N_THREADS`), package versions in the results provenance, and the ONNX model hash; then profile the
slow stage using `RAGAnswer.timings_ms`.

## F. Scalability

**F1: Serving many queries per second?**
Separate retrieval (cheap, horizontally scalable, batched encoding with a static-quantized or FP16 model) from
generation (GPU-backed LLM server with continuous batching); cache frequent queries.

**F2: Biggest bottleneck?**
Phi-2 generation. Fewer/shorter passages, lower `max_tokens`, more threads or GPU offload
(`HARNESS_LM_N_GPU_LAYERS`), or a smaller generator.

## G. Behavioural

**G1: Why did you build it?**
To learn the full lifecycle — training, compression, deployment, evaluation — on a constrained, offline target.

**G2: Hardest challenge?**
Admitting my first results were wrong. An audit found leakage (official val in fine-tuning, an evaluation corpus
of gold answers), a parser that mis-read answers, and a distillation script that exported its last epoch instead
of its best. I rebuilt the pipeline with a leakage guard, strict parsing, best-checkpoint restore and
statistical tests, and moved the old numbers to a clearly labelled folder with the reasons they are invalid.

**G3: What would you do differently?**
Write the evaluation protocol and its tests before the first training run.

**G4: How does it relate to the role?**
Map the role's needs to concrete pieces: model export and quantization, runtime integration, orchestration of
several models with graceful degradation, profiling with proper methodology, and reproducible evaluation.

---

> [!TIP]
> ## Quick reference
>
> | What | Value | Source |
> |---|---|---|
> | Teacher | BGE-Large en v1.5, 335M, 1024-d, CLS + instruction | `config.TEACHER_MODEL` |
> | Student | all-MiniLM-L6-v2, 22.7M, 384-d, mean pooling | `config.STUDENT_BASE_MODEL` |
> | Encoder file | INT8 ONNX, ~23 MB (QInt8, per-channel) | `outputs/medqa_student_quantized.onnx` |
> | Search | FAISS HNSW/Flat + BM25, RRF k = 60, weights 1.0/1.0 | `config.RetrievalSettings` |
> | Abstention | cosine ≥ 0.40, or BM25 ≥ 3.0 with ≥ 50 % term coverage | `vector_store.assess_retrieval_confidence` |
> | Generator | Phi-2 Q4_K_M, n_ctx 2048, MCQ greedy | `config.GenerationSettings` |
> | Results | retriever and RAG metrics | `README.md` Results, `results/*.json` |
