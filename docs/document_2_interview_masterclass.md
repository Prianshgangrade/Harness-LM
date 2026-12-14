# Document 2: Project Deep-Dive & Interview Preparation Masterclass

> [!IMPORTANT]
> **Status: metrics are pending regeneration with the fixed pipeline.** Current measured numbers are in the
> top-level `README.md` (Results) and `results/*.json`; pre-fix numbers and why they are invalid are in
> `results/historical/README.md`. This document explains the current code; code snippets use the public API in
> `context/02-api-contracts.md`.

**Purpose:** be able to whiteboard HARNESS-LM, justify each engineering decision, and answer systems-level ML
questions. Sections marked *background* explain how the libraries we use work internally; they are not claims
about code we wrote.

---

# Module 1: Architecture

## 1.1 End-to-end system

```
┌──────────────────────────────────────────────────────────────────────────────┐
│                         HARNESS-LM (one Python process)                       │
│                                                                              │
│  OnnxEncoder (INT8, ORT CPU)  →  FaissVectorStore (HNSW|Flat) + BM25Index     │
│                                       │  hybrid = RRF, equal weights          │
│                                       ▼                                       │
│                        CrossEncoderReranker (optional, lazy torch)            │
│                                       ▼                                       │
│                        assess_retrieval_confidence → abstain?                 │
│                                       ▼                                       │
│          prompts.build_* + fit_passages_to_budget (generator tokenizer)       │
│                                       ▼                                       │
│                 LlamaCppGenerator (Phi-2 Q4_K_M, llama-cpp-python, optional)  │
│                                       ▼                                       │
│        RAGAnswer(text, passages, confidence, abstained, timings_ms, prompt_tokens)
└──────────────────────────────────────────────────────────────────────────────┘
```

Module map (`src/harness_lm/`): `config` (every path and default), `data` (JSONL, MedQA rows, leakage guard,
case memory), `vector_store` (BM25, FAISS, RRF, confidence), `onnx_utils` (encoder, export, quantization),
`prompts`, `generation` (generator protocol, Phi-2, answer parsers), `rerank`, `pipeline`, `evaluation`,
`training` (the only module that imports torch at top level), `ui` (HTML escaping for the app), `cli`.

## 1.2 Data flow in code

```python
from harness_lm.data import DEMO_DOCUMENTS
from harness_lm.pipeline import RAGPipeline

pipe = RAGPipeline.from_defaults(load_reranker=False, load_generator=True)  # missing Phi-2 -> generator None
pipe.index_corpus(list(DEMO_DOCUMENTS))                 # encodes + builds/loads the cached FAISS index
results = pipe.retrieve("How does INT8 quantization shrink models?", top_k=3, mode="hybrid")
answer = pipe.answer("How does INT8 quantization shrink models?")   # GeneratorUnavailableError if no Phi-2
print(answer.text, answer.abstained, answer.timings_ms)  # timings: retrieve, rerank, generate, total
```

Each result dict has `index`, `text`, `score` (cosine, BM25 or RRF depending on mode), `semantic_score` (exact
cosine), `bm25_score` (full-corpus BM25) and `retrieval_mode`; re-ranked results also carry `rerank_score`.

## 1.3 Dependency injection

`RAGPipeline(encoder, settings, *, reranker=None, rerank_settings=None, generator=None,
generation_settings=None)` takes any encoder with `encode(texts) -> ndarray` and a `signature` string, any
`Reranker` and any `Generator` (`n_ctx`, `count_tokens`, `generate`). Unit tests inject `FakeEncoder`,
`FakeReranker` and `FakeGenerator` from `tests/conftest.py`, so no test downloads a model or needs Phi-2 unless
it is marked `network` or `model`. `from_defaults` does the real loading and logs (rather than raises) when the
re-ranker or generator is unavailable.

---

# Module 2: First-principles systems concepts

## 2.1 Execution graphs (background + what we do)

`torch.onnx.export` traces the student wrapped in mean pooling + L2 normalisation into an ONNX graph
(Gather → transformer blocks of MatMul/Softmax/LayerNorm → ReduceMean/Div → normalisation). Our exporter
(`export_encoder_onnx`) uses opset 17, inputs `input_ids` and `attention_mask`, output `embeddings`, dynamic
batch and sequence axes, constant folding, and the TorchScript exporter (`dynamo=False`). It runs
`onnx.checker`, and `verify_onnx_parity` compares ORT and PyTorch at several batch sizes (max abs diff ≤ 1e-4).

When ORT creates a session it applies graph optimisations (constant folding, operator fusion such as
attention/LayerNorm fusions), plans memory with an arena allocator, and dispatches kernels to the chosen
execution provider — `CPUExecutionProvider` in this project.

## 2.2 Weight formats and loading (background)

| Format | Used for | How it is loaded |
|---|---|---|
| safetensors | training checkpoints (`outputs/*/student_hf`, not committed) | `transformers` |
| ONNX protobuf | committed INT8 students | `onnxruntime.InferenceSession` |
| GGUF | Phi-2 `Q4_K_M` | llama.cpp, memory-mapped by default |

Memory mapping lets the OS page weights in on demand and evict clean pages under pressure, so the resident set
of a 1.79 GB GGUF is smaller than the file until all layers have been touched.

## 2.3 Quantization

```python
from harness_lm.onnx_utils import quantize_onnx_int8

quantize_onnx_int8("student_encoder.onnx", "student_encoder_quantized.onnx", per_channel=True)
# = onnxruntime.quantization quant_pre_process(...) then
#   quantize_dynamic(model_input, model_output, weight_type=QuantType.QInt8, per_channel=True)
```

- **Dynamic PTQ:** weights are quantized offline; activation scale/zero-point are computed at run time per
  input tensor. No calibration set is needed (static quantization would need one).
- **Signed weights, per channel:** `QInt8` matches ORT's recommended U8S8 MatMul kernels on x86; one scale per
  output channel keeps accuracy better than a single per-tensor scale.
- **Pre-processing:** `quant_pre_process` runs shape inference and graph clean-up first; if it fails, the
  FP32 model is quantized directly with a logged warning.
- **Affine mapping (background):** `r ≈ S · (q − Z)`; for symmetric signed weights `Z = 0`.
- **Consequence for batching:** because the activation scale depends on the whole input tensor, a padded
  multi-row batch makes each embedding depend on its batch-mates. `encode_onnx_texts` therefore runs the
  session one unpadded row at a time; embeddings are batch-invariant.
- **Measured, not assumed:** the INT8-vs-FP32 ranking difference is computed by the training scripts
  (`test.student_int8_onnx` vs `test.student_best_fp32` in `outputs/harness_lm/training_metrics.json`; for
  MedQA `test_int8_onnx` vs `test_fp32` in `outputs/medqa_training_metrics.json`).

PTQ vs QAT (background): QAT inserts fake-quant nodes during training to recover accuracy at the cost of
retraining; we did not need or implement it.

## 2.4 Shared libraries (background)

The Python process loads native libraries through Python extension modules: `onnxruntime` (ORT core), `faiss`
(SWIG bindings), `llama_cpp` (ctypes bindings to `llama.dll` / `libllama.so`), and torch when training or
re-ranking. Vocabulary worth knowing: symbol resolution, ABI compatibility, `RPATH`/`LD_LIBRARY_PATH`, Windows
DLL search order. Our practical exposure: picking wheels that match the Python version and CPU/CUDA build.

## 2.5 Hybrid retrieval

```python
from harness_lm.vector_store import FaissVectorStore, rrf_fuse

store = FaissVectorStore(index_type="hnsw", hnsw_m=32, ef_construction=200, ef_search=64)
store.build(documents, embeddings, model_signature=encoder.signature)
hits = store.search(query_embedding=q, top_k=5, query_text=query, mode="hybrid",
                    rrf_k=60, semantic_weight=1.0, lexical_weight=1.0)
```

- Embeddings are L2-normalised, so FAISS inner product is cosine.
- BM25: Okapi, k1 = 1.5, b = 0.75, tokens `[a-z0-9]+` after lowercasing, stopwords removed.
- RRF: `Σ w / (rrf_k + rank)` with equal default weights, candidate pool per list `max(3·top_k, 50)` capped at
  the corpus size, so a document only BM25 finds can still enter the top-k.
- Index cache: folder name = corpus key + encoder key + index type; reuse requires matching corpus hash, model
  signature, index type and HNSW M; atomic save, checksum verified on load, `faiss.serialize_index` bytes.

## 2.6 Abstention

```python
from harness_lm.vector_store import assess_retrieval_confidence

conf = assess_retrieval_confidence(results, query, min_semantic_score=0.40, min_bm25_score=3.0, bm25=store_bm25)
# {"confident", "max_semantic_score", "max_bm25_score", "query_term_coverage", "reason"}
```

Confident if `max_cosine ≥ 0.40`, or `max_bm25 ≥ 3.0` **and** the top result contains at least half of the
query's distinct lexical terms. In `bm25` mode only the lexical clause applies. "What model of car should I buy"
against the demo corpus must abstain; "how does INT8 quantization shrink models" must not.

---

# Module 3: What we did (technical narrative)

## Phase 1 — Distillation (`scripts/distill.py`)

```
Teacher: BAAI/bge-large-en-v1.5   335M params, 1024-d, CLS pooling + query instruction (queries only)
Student: all-MiniLM-L6-v2         22.7M params, 384-d, mean pooling
Data:    beir/nfcorpus/train (train) · beir/nfcorpus/dev (select) · beir/nfcorpus/test (report once)
```

1. The teacher encodes every train query and corpus passage once (`training.teacher_encode`), optionally cached
   on disk under a key covering texts, model, max length, pooling and instruction.
2. **Phase 1 — relational KD** (`training.relational_kd_loss`): KL(teacher ‖ student) over row-wise softmaxes of
   in-batch query→passage scores. Only score *distributions* are matched, so the 1024-d vs 384-d mismatch needs
   no projection layer.
3. **Phase 2 — contrastive + KD** (`training.mnrl_loss` + `kd_weight` · KD): candidates are the positive,
   in-batch positives and teacher-mined hard negatives; every column whose text equals the row's positive is
   masked (false negatives).
4. AdamW, linear warm-up per phase, gradient clipping, gradient accumulation (last window divided by its real
   size), fp16 autocast + GradScaler on CUDA.
5. **Selection:** dev MRR@10 of the untouched student and after every epoch; `training.BestCheckpoint` restores
   the best (possibly the baseline) before export.
6. Save `student_hf`, export FP32 ONNX + INT8, then evaluate **once** on test: teacher, base student, best FP32
   and INT8 ONNX, all with the same query/passage max lengths (64/256 by default).

## Phase 2 — MedQA data (`scripts/download_medqa.py`, `scripts/preprocess_medqa.py`)

- Official splits from `bigbio/med_qa` (`med_qa_en_source`): train / val / test, which share zero questions.
- Retriever rows `{"query", "positive", "negatives", "qkey"}` are built from **train only** with
  `data.hash_split(train, 0.10)` (deterministic by question key); negatives are other options of the same
  question whose text differs from the positive. A manifest records overlap with official val/test; any overlap
  makes the script exit 1.

## Phase 3 — Fine-tuning (`scripts/finetune_medqa.py`)

- Base model: the distilled `student_hf` weights written by `distill.py`.
- Loss: MNRL (in-batch + hard negatives, false-negative masking) + 0.5 · soft margin (margin 0.15), or
  Margin-MSE against cached BGE teacher margins with `--use-teacher-margins`.
- Selection on the retriever val split (the 10 % train holdout) by answer-string ranking MRR@10 against a fixed
  candidate pool; the untouched base model is the first candidate; best restored; FP32 + INT8 exported; official
  test scored once.

## Phase 4 — Evaluation (`harness_lm.evaluation`, `harness-lm eval-medqa`, `scripts/eval_retriever.py`)

```python
from harness_lm.evaluation import evaluate_medqa_rag, wilson_interval, mcnemar_exact

payload = evaluate_medqa_rag(pipe, eval_examples=test, corpus_examples=train,
                             configs=[{"name": "hybrid_top3", "top_k": 3, "mode": "hybrid", "use_reranker": False}])
# runs data.assert_disjoint(train, test) first; corpus = build_case_memory(train)
```

- MCQ prompts are greedy (`temperature=0.0`, fixed seed, 16 tokens, `STOP_MCQ`); closed-book uses the same
  prompt without context.
- `generation.parse_option_letter`: leading capital letter → explicit cue ("answer is D") → unique whole-word
  option text; otherwise `None` (wrong + parse failure).
- Accuracy with Wilson 95 % CI and parse-failure rate; each config vs closed-book with the exact McNemar test;
  results JSON with provenance; predictions in a sibling `.predictions.jsonl`.
- `eval_retriever.py` measures answer-string ranking (MRR@10, Recall@10, option accuracy) over a fixed pool of
  every distinct answer string — explicitly *not* passage retrieval.

## Phase 5 — Surfaces and profiling

- CLI `harness-lm ask | eval-medqa | info` (see `docs/COMMANDS.md`); `rag_pipeline.py` is a compatibility shim.
- `app.py` (Streamlit): live retrieval and RAG with corpus switching, retrieval mode, re-ranking, abstention,
  an optional teacher comparison, and latency badges; a benchmarks tab reading `outputs/` and `results/`.
  All untrusted text reaches HTML only through `harness_lm.ui` escaping helpers.
- `scripts/search_compare.py`: ≥ 5 warm-up and ≥ 50 timed runs, p50/p95/mean, thread settings, same max length
  for teacher and student.

---

# Module 4: Interview Q&A bank

## Systems (background knowledge, applied to this project)

**Q: How is memory managed when ONNX Runtime runs a model?**
A: ORT plans tensor lifetimes ahead of time and serves allocations from an arena (a pre-allocated pool), reusing
buffers whose lifetimes do not overlap. Inputs from NumPy are passed as OrtValues; outputs come back as NumPy
arrays. In HARNESS-LM the session is created once per encoder and reused for every query.

**Q: Static vs dynamic linking — why does it matter for ML runtimes?**
A: Dynamic linking lets one runtime library (ORT, llama.cpp) be shared and swapped (e.g. CPU vs CUDA builds)
without rebuilding the application, at the cost of ABI and search-path issues; static linking gives a single
self-contained binary but fixes the backend at build time. For us this shows up as choosing the right wheel.

**Q: How would you debug a crash inside a native inference library called from Python?**
A: Reproduce with a minimal input; enable `faulthandler` for a Python-level traceback; check input dtypes/shapes
(e.g. int64 `input_ids`, the session's declared inputs); run under a native debugger (gdb/lldb/WinDbg) for a
native stack; check version compatibility between the model file and the runtime (opset, GGUF version).

**Q: `mmap` and large models?**
A: Mapping a file reserves virtual address space; pages are read on first touch and can be evicted when clean.
Loading is fast and the OS shares pages between processes; the first generation is slower while pages fault in.

**Q: `std::unique_ptr` vs `std::shared_ptr` in an inference pipeline?**
A: `unique_ptr` for single-owner resources (a session, a context); `shared_ptr` when several components share a
resource whose lifetime has no single owner (a model shared by several contexts) — at the cost of atomic
reference counting. (General C++ knowledge; HARNESS-LM itself is Python.)

## ML runtime and optimization

**Q: How does INT8 affect latency vs accuracy here?**
A: Size drops roughly 4× for the weights; integer MatMul kernels can be faster on CPUs with VNNI/dot-product
instructions. Accuracy is checked, not assumed: the training scripts report FP32 and INT8 ranking metrics on the
same test split. Dynamic quantization's per-tensor activation scale is why we encode one row at a time.

**Q: What are ORT execution providers?**
A: Pluggable backends (CPU, CUDA, TensorRT, DirectML, vendor NPUs) to which ORT assigns graph partitions; unsupported
nodes fall back to CPU with copy overhead. HARNESS-LM uses the CPU provider; `create_session` accepts a provider
list but no accelerator path is implemented or measured.

**Q: FP32 vs FP16 vs INT8 vs 4-bit?**
A: FP16 halves memory with small accuracy loss and is used for training autocast on CUDA; INT8 dynamic
quantization is used for the encoder; 4-bit K-quant (`Q4_K_M`) for Phi-2, where bandwidth per token dominates.

## Project-specific

**Q: How did you handle the teacher/student dimension mismatch?**
A: By not matching embeddings at all: relational KD matches the teacher's and student's in-batch score
distributions (a B×B or B×(B·(1+K)) matrix for both), which is dimension-free.

**Q: Why a cross-encoder re-ranker, and does it help?**
A: A cross-encoder reads query and passage together and is usually more precise than a bi-encoder, at higher
cost per pair, so it only scores 10 candidates. Whether it helps Phi-2 on MedQA is an empirical question answered
by the `hybrid_top10_rerank3` configuration in `results/medqa_rag_eval.json` against the others, with McNemar
p-values — we don't claim an effect the data doesn't show.

**Q: How does the pipeline handle failures?**
A: Missing Phi-2 or `llama_cpp` → retrieval-only with a clear message; missing cross-encoder → re-ranking
skipped with a warning; corrupt or mismatched index cache → logged and rebuilt; prompts are fitted to `n_ctx`
with the generator's tokenizer so they can never overflow; whitespace-only output → `NO_ANSWER_MESSAGE`;
a leakage overlap → `LeakageError`, with no bypass flag.

**Q: How would you cut end-to-end latency without changing models?**
A: Generation dominates: shorten prompts (fewer, tighter passages within the token budget), cap `max_tokens`,
raise `n_threads` to physical cores, offload Phi-2 layers with a CUDA llama.cpp build
(`HARNESS_LM_N_GPU_LAYERS`), skip re-ranking when retrieval is already confident, and keep sessions and indexes
warm (both are cached already). Measure each change with warm-up and repeated timings.

**Q: Why opset 17?**
A: It is well supported by current ORT and the TorchScript exporter and has a native LayerNormalization op; the
exported graph is validated with `onnx.checker` and a numerical parity test.

**Q: Gradient accumulation — and the subtle bug to avoid?**
A: Accumulate gradients over several micro-batches before one optimizer step to emulate a larger batch. Divide
each micro-batch loss by the number of micro-batches *in the current window* — the last window can be shorter
(`training.accumulation_divisor`) — and compute scheduler steps as `ceil(num_batches / grad_accum)` per epoch
(`training.optimizer_steps_per_epoch`). We do not use gradient checkpointing.

**Q: How does the KV cache work and what does it cost?**
A: (Background.) Each generated token's keys and values are stored per layer so later tokens attend to them
without recomputation. For Phi-2 (32 layers, hidden 2560) at `n_ctx = 2048` in FP16 that is
`2 × 32 × 2048 × 2560 × 2 bytes ≈ 671 MB` — an estimate, and the main reason to lower `n_ctx` on small devices.
