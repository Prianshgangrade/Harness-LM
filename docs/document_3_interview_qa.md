# Module 3: High-Yield Interview Q&A (Categorized)

> [!IMPORTANT]
> **Status: metrics are pending regeneration with the fixed pipeline.** Current measured numbers are in the
> top-level `README.md` (Results) and `results/*.json`; pre-fix numbers and why they are invalid are in
> `results/historical/README.md`. The answers below describe the current code; quote numbers only from those
> files, with split and n.

Engineering-focused interview questions about **HARNESS-LM**, with answers that match what the code does.
General background (how llama.cpp or ONNX Runtime work internally) is labelled as such: it is knowledge about
the libraries the project uses, not something the project implemented.

---

## 1. Systems questions

### Q: How is a multi-gigabyte model loaded on a memory-constrained machine?
**A:** "Phi-2 is a 4-bit `Q4_K_M` GGUF file loaded through `llama-cpp-python`. llama.cpp memory-maps the GGUF
file by default (general background: `mmap` on POSIX, `CreateFileMapping` on Windows), so the OS pages weights
in on demand and can drop clean pages under pressure instead of the process copying the file into the heap.
The INT8 retriever is small (~23 MB) and is loaded once into an ONNX Runtime `InferenceSession` that lives for
the lifetime of the pipeline (`harness_lm.onnx_utils.OnnxEncoder`), so there is no per-query session cost."

### Q: How does the Python code talk to llama.cpp?
**A:** "Through the `llama-cpp-python` bindings — I don't maintain any native code. `LlamaCppGenerator`
constructs `Llama(model_path, n_ctx, n_threads, n_gpu_layers, seed, verbose=False)` and calls it per request
with `max_tokens`, `temperature` and `stop`. Two details matter: `temperature` is a *call* argument (passing it
to the constructor silently does nothing), and `llama_cpp` is imported lazily inside the class so that the rest
of the package imports without it; if it is missing, the CLI and the app fall back to retrieval-only."

### Q: What cross-platform problems did you actually hit?
**A:** "Practical ones: Python version support (the stack needs 3.10–3.12; 3.13+/3.14 lack wheels for parts of
it), llama-cpp-python having no PyPI wheels (we use the prebuilt CPU wheel index), CUDA vs CPU torch wheels on
Windows (a two-step install in `requirements-gpu.txt`), and FAISS failing to open index files under non-ASCII
Windows paths — fixed by writing `faiss.serialize_index` bytes through Python file IO. All paths come from one
config module (`harness_lm.config.Paths`) resolved against the repo root, not the working directory."

---

## 2. ML runtime and optimization questions

### Q: Which ONNX Runtime execution provider do you use?
**A:** "`CPUExecutionProvider` by default — `create_session(onnx_path, providers=None, intra_op_threads=None)`
accepts others, but the project targets CPU-only inference. General background: ORT partitions the graph by
asking each registered provider which nodes it can run, and falls back to CPU for the rest; every fallback
boundary costs a memory copy, which is why accelerator deployments try to keep whole subgraphs on one device."

### Q: How does your INT8 quantization work, and why doesn't it need calibration?
**A:** "It is *dynamic* post-training quantization: `quantize_onnx_int8` first runs ORT's `quant_pre_process`
(shape inference and graph clean-up), then `quantize_dynamic(weight_type=QuantType.QInt8, per_channel=True)`.
Weights are quantized offline to signed 8-bit with one scale per output channel; activation scales are computed
at run time from each input tensor, so there is no calibration dataset. Signed weights are what ORT recommends
for transformer MatMuls on x86 (U8S8 kernels), and per-channel scales preserve accuracy better than one scale
per tensor."

### Q: Why does the encoder run one row at a time?
**A:** "Because dynamic quantization computes one activation scale per input tensor. If you run a padded batch
of several texts, each text's embedding depends on its batch-mates — the same sentence gets a slightly different
vector depending on what it was batched with. `encode_onnx_texts` tokenizes in chunks but runs the session on
one unpadded row at a time, which makes embeddings batch-invariant; we accept the throughput cost because index
and query embeddings must agree exactly."

### Q: Why 4-bit GGUF for Phi-2 but INT8 for the retriever?
**A:** "General background: autoregressive decoding is memory-bandwidth bound — each token reads all weights — so
4-bit weights directly reduce bytes moved per token. The encoder runs one forward pass per text, is small, and
its output is a similarity-ranked vector, so INT8 dynamic quantization is the standard, low-risk choice. The
INT8 vs FP32 ranking difference is measured by the training scripts (`test.student_int8_onnx` vs
`test.student_best_fp32` in the metrics JSON) rather than assumed."

---

## 3. Project deep dives

### Q: Walk me through a query end to end.
**A:** "`RAGPipeline.retrieve` encodes the query with the INT8 student and calls `FaissVectorStore.search` in
`semantic`, `bm25` or `hybrid` mode. Hybrid is Reciprocal Rank Fusion with equal weights (1.0/1.0, `rrf_k=60`)
over candidate lists of `max(3·top_k, 50)` from each side, so a BM25-only hit can still reach the top-k; every
result carries its exact cosine and full-corpus BM25 score. If a re-ranker is loaded, 10 candidates are
re-scored by the cross-encoder and the top ones kept. `assess_retrieval_confidence` then decides whether to
answer: confident if max cosine ≥ 0.40, or if max BM25 ≥ 3.0 and the top result covers at least half of the
query's terms. If not confident, the answer is `prompts.ABSTAIN_MESSAGE` and Phi-2 is never called. Otherwise
the passages are fitted to `n_ctx − max_tokens − prompt − margin` with the generator's own tokenizer
(`fit_passages_to_budget`) and Phi-2 generates."

### Q: Explain your distillation design.
**A:** "Teacher `BAAI/bge-large-en-v1.5` is used the way BGE was trained — CLS pooling, L2 normalisation, and
the query instruction prepended to queries only (`training.teacher_encode`). Phase 1 is relational KD: KL
divergence between the teacher's and the student's in-batch query→passage score distributions, so the 1024-d vs
384-d mismatch never matters — we match *rankings*, not coordinates. Phase 2 is MNRL with in-batch and
teacher-mined hard negatives, masking any column whose text equals the row's positive, plus a KD term. We train
on NFCorpus train, evaluate the untouched student and every epoch on dev, restore the best with
`training.BestCheckpoint`, and only then evaluate once on test."

### Q: How do you know your MedQA numbers aren't leaked?
**A:** "By construction and by a runtime check. Retriever training data comes only from the official train split
(10 % hash holdout for selection); official val and test never enter training or selection. The RAG corpus is
the case memory of the train split, built only by `data.case_memory_passage`. Before any scoring,
`data.assert_disjoint(corpus, eval)` compares normalised question keys and raises `LeakageError` on any overlap,
and the results JSON records the overlap count. One caveat I always mention: the committed MedQA encoder was
trained by the earlier, leaky script, so until it is retrained we evaluate on official test only."

### Q: How do you parse the model's multiple-choice answer?
**A:** "`parse_option_letter` applies three ordered rules: a leading capital letter in forms like `D`, `(D)`,
`D.`; an explicit cue like 'answer is D' (cue words case-insensitive, the letter must be a capital); otherwise a
whole-word match of exactly one option's text, earliest match wins, ties return `None`. An article like 'A
45-year-old…' is not a letter. `None` counts as wrong and is reported as a parse failure rate next to accuracy."

### Q: Why FAISS in-process instead of a vector database server?
**A:** "Offline, single-user, small corpora: `faiss-cpu` runs in-process with no server. Vectors are unit-norm,
so inner product is cosine. HNSW (`M=32`, `efConstruction=200`, `efSearch=64`) or exact Flat. The cache folder
name includes the corpus key, encoder key and index type; reuse requires matching corpus hash, model signature
(ONNX SHA-256 prefix, tokenizer hash, max length), index type and HNSW M; saves are atomic and the index
checksum is verified on load."

### Q: How did you measure latency?
**A:** "`scripts/search_compare.py` times query encoding plus scoring for the BGE teacher and the INT8 student
with the same max length, after at least 5 untimed warm-up runs, over at least 50 timed runs, and reports
p50/p95/mean with the thread settings. A single cold timing is not a benchmark."
