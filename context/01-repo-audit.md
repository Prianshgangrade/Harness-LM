# Context 01 — Full Repository Audit (Offline Edge Readiness)

Audit performed directly on disk across `f:/harness_llm` (source modules, scripts, UI, configs, tests, dependencies, and artifacts) **without modifying application code**.

---

## 1. Executive Summary

The repository already contains strong core building blocks — a fast `21.82 MB` INT8 ONNX MiniLM retriever (`outputs/medqa_student_quantized.onnx`), an offline C++ FAISS + Okapi BM25 RRF store (`src/harness_lm/vector_store.py`), a thread-locked `Phi-2` `Q4_K_M` GGUF (`1.71 GB`) + `TinyLlama 1.1B` `Q4_K_M` (`637.81 MB`) on disk, and pre-built MedQA FAISS HNSW indexes.

However, it **cannot run reliably as a true air-gapped edge system** due to: (1) unguarded runtime Hugging Face Hub + Google Fonts CDN + Streamlit telemetry network calls, (2) scattered CWD-relative artifact paths and duplicated `.safetensors`/FP32 `.onnx` files without a SHA-256 manifest, (3) hardcoded `Phi-2` `n_ctx=2048` / `n_threads=6` memory allocation (`~2.51 GB` native C++ buffers + `~3.29 GB` RSS in Streamlit) without VRAM budgeter or TinyLlama auto-fallback, (4) domain/token mismatch between retrieval training (`question -> answer`) and UI RAG corpus formatting (`Clinical Case | Correct Answer`, pushing prompts to `~628` tokens) plus an out-of-domain MS MARCO cross-encoder that degraded MedQA accuracy, and (5) no local FastAPI control plane (`fastapi` not installed), `/health`, or structured Pydantic contracts.

---

## 2. File-by-File Inventory & Verdict

### Core Package & Root Entrypoints

| File | Current Role | What Works | Broken / Edge Gaps | Verdict |
|---|---|---|---|---|
| `src/harness_lm/__init__.py` | Exports `vector_store` symbols | Fast import (<0.5s), clean public API | No asset manager / contracts / offline env init | **Keep + Expand** |
| `src/harness_lm/onnx_utils.py` | ONNX encoding (`encode_onnx_texts`), opset-17 FP32->QUInt8 export, `resolve_default_student_paths()` | Supports fast `tokenizers.Tokenizer` & HF tokenizers; `_TOKENIZER_LOCK` protects Rust `RefCell` | Hardcoded model fallback paths; `batch_size=64` default; `SessionOptions`/providers not configured explicitly; no session close helper | **Refactor** into `hybrid-retriever` |
| `src/harness_lm/vector_store.py` | `BM25Index`, `FaissVectorStore` (`hnsw`/`flat`, `semantic`/`bm25`/`hybrid` RRF, `lexical_weight=0.35`), `assess_retrieval_confidence` | 100% offline, deterministic SHA-256 `corpus_hash`, exact cosine via `index.reconstruct()`, persists `index.faiss` + `metadata.json` | Builds BM25 from scratch in RAM on `load()` instead of structured corpus/BM25 artifact; `build_model_signature` checks `(size, mtime_ns)` rather than cryptographic SHA-256 manifest; index default dir lives in `outputs/harness_lm/` | **Keep Core + Wrap** cleanly in `hybrid-retriever` & `offline-asset-manager` |
| `src/harness_lm/pipeline.py` | End-to-end `RAGPipeline` CLI + MedQA eval | `self._llm_lock` + `llm.reset()` protects `ggml`; `--abstain-low-confidence`; MedQA eval runner | Imports `torch` + `transformers` (`float8_e8m0fnu` shim needed for `transformers 5.10.2` + `torch 2.6.0`); `AutoTokenizer.from_pretrained(student_hf)` & `CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")` without `local_files_only=True` or `HF_HUB_OFFLINE=1`; CrossEncoder loaded unconditionally; hardcoded `n_ctx=2048, n_threads=6, n_gpu_layers=0`; no `.close()` on `Llama` (`free_model` exit `TypeError`); `stop=["<|endoftext|>", "Instruct:", "\n\n"]` vs `app.py`; count-based context packing without token budget or citations | **Refactor** into `rag-orchestrator` + `edge-llm-engine` |
| `rag_pipeline.py` | 20-line root CLI wrapper delegating to `harness_lm.pipeline` | Preserves CLI backward compatibility | Missing top-level offline env initialization before `pipeline` import | **Keep Thin + Guard Offline** |
| `app.py` | 580+ line Streamlit monolith (UI + model loading + FAISS + Teacher + CrossEncoder + Phi-2 + Tabs) | Multi-corpus switcher, ONNX variant selector, Hybrid/Semantic/BM25 toggles, HNSW/Flat, `psutil` RSS + index telemetry, thread locks, `pyarrow`-before-`torch` workaround | Coupled UI + heavyweight C++ runtimes in one process (`~3.29 GB` RSS on MedQA); Google Fonts CDN `@import` in CSS; `AutoTokenizer` + `CrossEncoder("cross-encoder/...")` + `"BAAI/bge-large-en-v1.5"` lack offline guards; no streaming tokens; hardcoded `n_ctx=2048`, `batch_size=64`; no `/health` HTTP API decoupling | **Refactor** into `edge-dashboard` calling `local-api` (or clean service layer) |

### Training, Data Prep & Evaluation Scripts (`scripts/`)

| File | Current Role | Observed Status & Findings | Verdict |
|---|---|---|---|
| `scripts/distill.py` | 2-phase L2 + Contrastive distillation (335M BGE-Large -> MiniLM) + ONNX export (`beir/nfcorpus/test` best MRR@10 `0.5339`) | Includes `pyarrow` & `float8_e8m0fnu` shims; uses `ir_datasets` & `BAAI/bge-large-en-v1.5` | **Keep** (training-only offline-prep/research script) |
| `scripts/finetune_medqa.py` | MNRL (in-batch + hard negatives) + Soft Margin `0.15` MedQA training (`Val 0.0480 -> 0.1579 MRR@10`, `Test 0.1463 INT8 ONNX`) | Clean 1.26 GB VRAM FP16 training; exports `medqa_student.onnx` + `medqa_student_quantized.onnx` | **Keep** (add optional `--local-files-only` support; align corpus target format) |
| `scripts/quantize_onnx.py` | Standalone FP32 -> QUInt8 ONNX quantization CLI | Clean 42-line tool using `onnxruntime.quantization` | **Keep** |
| `scripts/download_model.py` | Downloads `TheBloke/phi-2-GGUF/phi-2.Q4_K_M.gguf` to `models/` | Clean check if exists; does not download `TinyLlama` or `cross-encoder` local copy or write SHA-256 manifest | **Refactor** into bundle preparation tool |
| `scripts/download_medqa.py` | Downloads `bigbio/med_qa` (`trust_remote_code=True`) to `data/medqa_raw/` | Online data acquisition script cleanly separated from inference | **Keep** (online setup only) |
| `scripts/preprocess_medqa.py` | Splits `train.jsonl` + `val.jsonl` 90/10 into `medqa_retriever_train/val.jsonl` | Uses relative `data/medqa_raw` paths cleanly; note `val.jsonl` leaks into train/val retriever split mix if `app.py` also evaluates on `val.jsonl` | **Keep + Note Split Hygiene** |
| `scripts/eval_pubmedqa.py` | Evaluates ONNX + FAISS/BM25 + Phi-2 on `qiaojin/PubMedQA` | Fetches dataset online (`load_dataset`), lacks `local_files_only` / offline error boundary, no `llm.close()` | **Refactor** to support cached local JSONL + `edge-llm-engine` |
| `scripts/search_compare.py` | CLI Teacher vs Student benchmark (`289.00 ms` vs `3.13 ms`) | `encode_teacher` runs `BGE-Large` on **CPU in FP32** with `max_length=128` while Student uses `max_length=256`; no `local_files_only` | **Refactor** to use `offline-asset-manager` & matched `max_length` |
| `scripts/test_gpu.py` | CUDA GPU hardware probe | Clean 36-line diagnostic | **Keep** (feed into `offline-asset-manager` probe) |

### Config, Tests, Dependencies & Disk Artifacts

| File / Folder | Current Status & Findings | Verdict |
|---|---|---|
| `.streamlit/config.toml` | Only sets `fileWatcherType = "none"`. Missing `[browser] gatherUsageStats = false` (telemetry ping leak). | **Extend** |
| `pyproject.toml` | Editable package config for `harness-lm` (`src/`). Clean. | **Keep** (add optional `api` extras when adding `fastapi`) |
| `requirements.txt` / `requirements-windows-cuda.txt` | Lists `torch`, `transformers`, `sentence-transformers`, `faiss-cpu`, `onnxruntime`, `llama-cpp-python`, `streamlit`, `psutil`. Missing `fastapi`, `pydantic>=2.0`, `pyyaml`. | **Extend** cleanly (keep training vs slim edge runtime dependencies separable) |
| `tests/test_vector_store.py` | 6 offline unit + ONNX integration tests passing in `<1s` without `torch`. | **Keep + Add** tests for asset manifest, orchestrator, LLM mocks, FastAPI routes |
| `models/` | `phi-2.Q4_K_M.gguf` (`1706.35 MB`), `tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf` (`637.81 MB`), `medqa_retriever_checkpoints/best/` (`87.34 MB`), `.cache/huggingface/` metadata. **No `manifest.json`**, **no bundled Cross-Encoder**. | **Standardize** via `models/manifest.json` |
| `outputs/` | Contains both INT8 ONNX encoders (`21.82 MB` each), **duplicated** `86.20 MB` FP32 ONNX models (`medqa_student.onnx`, `student_encoder.onnx`), **duplicated** `86.66 MB` `model.safetensors` checkpoints, and persisted indexes (`faiss_index*`, including stale `5.30 MB` teacher index). | **Prune bloat** in deployment bundles; move active indexes under `indexes/` |
| `data/` & `results/` | Raw MedQA JSONLs (`13.51 MB`), retriever JSONLs (`9.75 MB`), `results/medqa_top10_eval.json` (`1 KB`). | **Keep** (`val.jsonl` / `test.jsonl` for offline benchmarks) |
| `package-lock.json` | Empty `93 B` npm lockfile artifact at repo root. | **Retire** when cleanup phase runs |

---

## 3. Deep Diagnosis Against the 5 Failure Vectors

### A. Hidden Runtime Network Calls & Telemetry
1. **Unset Hugging Face offline env vars:** Neither `app.py` nor `src/harness_lm/pipeline.py` sets `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `HF_DATASETS_OFFLINE=1`, or `HF_HUB_DISABLE_TELEMETRY=1`.
2. **Unbundled Cross-Encoder (`"cross-encoder/ms-marco-MiniLM-L-6-v2"`):** Instantiated unconditionally in `RAGPipeline.__init__` (`pipeline.py:144`) and `load_reranker_and_llm()` (`app.py:175`). Currently resolves ONLY because `%USERPROFILE%\.cache\huggingface\hub\models--cross-encoder--ms-marco-MiniLM-L-6-v2` exists on this dev PC — fails completely on a clean air-gapped target device and still attempts Hub ETag checks online.
3. **Teacher fallback uses remote Hub ID (`"BAAI/bge-large-en-v1.5"`):** `app.py:154-155` and `scripts/search_compare.py:56` call `AutoTokenizer.from_pretrained` / `AutoModel.from_pretrained` without `local_files_only=True`.
4. **Google Fonts CDN & Streamlit telemetry:** `app.py:58` loads `@import url('https://fonts.googleapis.com/css2?...')` on every browser render, and `.streamlit/config.toml` omits `gatherUsageStats = false`.
5. **Heavy HF `AutoTokenizer` instead of `tokenizers.Tokenizer`:** `app.py:161`, `pipeline.py:133`, `eval_pubmedqa.py:30` call `AutoTokenizer.from_pretrained(hf_dir)` pulling in `transformers` + `torch` (`~35s` cold import + fragile `torch.float8_e8m0fnu` patch needed for `transformers 5.10.2`) even though `onnx_utils.py` already supports `tokenizers.Tokenizer.from_file()` natively.

### B. Hardcoded Paths & Portability Gaps
- No Kaggle (`/kaggle/`) or Colab (`/content/`) paths remain, **but** all runtime paths are hardcoded relative to repo root (`models/phi-2.Q4_K_M.gguf`, `outputs/medqa_student_quantized.onnx`, `outputs/harness_lm/faiss_index*`, `data/medqa_raw/val.jsonl`). Running from another CWD breaks asset discovery.
- `TinyLlama 1.1B` (`637.81 MB`) exists in `models/` yet zero code can select it automatically when RAM < 4 GB.
- FAISS caches live under `outputs/harness_lm/` with no unified `indexes/` layout and no `models/manifest.json` SHA-256 verification.

### C. Memory, VRAM & Native Runtime Bottlenecks
- **Hardcoded Phi-2 allocation (`n_ctx=2048, n_threads=6, n_gpu_layers=0`):** Allocates `1704.63 MiB` weights + `640.00 MiB` KV buffer + `167.01 MiB` compute buffer = **`~2.51 GiB`** native C++ footprint before Python/Torch/Streamlit, pushing Dashboard RSS to **`3.29 GB`** on MedQA (observed in `AppTest`) — zero headroom on 4 GB edge devices, and zero dynamic GPU offload even when a 4 GB GPU has free VRAM.
- **No explicit teardown:** `Llama` lacks `.close()` cleanup, producing `TypeError: 'NoneType' object is not callable` in `llama_cpp._internals.free_model` during Python exit; `ort.InferenceSession` uses default threads/providers with no cleanup contract.
- **Unbounded/heavyweight dependencies in UI process:** Running `torch`, `transformers`, `CrossEncoder` (~350 MB FP32 weights), `faiss`, `pyarrow 24.0.0`, and `llama.cpp` inside Streamlit requires an imperative `pyarrow`-before-`torch` import hack (`app.py:14-18`) to prevent `arrow.dll` `0xc0000005` crashes and mutex locks around `Llama` / `CrossEncoder` / `Tokenizer` to prevent `ggml.dll` assertion aborts across tabs.
- **Teacher & batching:** `encode_onnx_texts` defaults to `batch_size=64` (2× target edge ceiling of `32`), while `scripts/search_compare.py` runs `BGE-Large` on CPU FP32 (`289 ms/query`).

### D. Broken Glue Between Dense, Sparse, and LLM Layers
1. **Corpus Representation Mismatch on MedQA:** `finetune_medqa.py` trained/validated on `(query=question) -> (positive=short answer)` (`Test MRR@10 = 0.1463` INT8 ONNX), and `pipeline.py:evaluate_with_medqa` indexes answer-only strings, **whereas `app.py` (`load_medqa_passages`) indexes `"Clinical Case: {question} | Correct Answer: {answer}"`** (~200 tokens per passage). Full-case passages push 3 retrieved contexts to `~627` tokens (~13–15s CPU prompt eval!) and weaken semantic/BM25 precision vs answer-indexed or chunked knowledge passages.
2. **Counterproductive Re-Ranker on MedQA:** `results/medqa_top10_eval.json` directly shows `ms-marco-MiniLM-L-6-v2` (non-medical) **dropped** Phi-2 MedQA MCQ accuracy from **`40.0%` (`top_k=3`, no rerank) to `30.0%` (`top_k=10 -> rerank top_3`, `-25%` relative)** while adding ~350 MB PyTorch footprint.
3. **No Token-Budgeted Context Packing & Citations:** Neither `app.py` nor `pipeline.py` measures prompt token counts via `llm.tokenize()` before stuffing passages into `n_ctx` or reserves `max_tokens` for output, and responses return raw un-cited text strings rather than grounded `[doc_id]` citations.
4. **Prompt & Stop Sequence Drift:** `app.py` updated to `"Output:"` + `stop=["<|endoftext|>", "Instruct:", "Output:"]`, whereas `pipeline.py` still uses `"Output:\n"` + `stop=["<|endoftext|>", "Instruct:", "\n\n"]`.

### E. Missing Operational Infrastructure (Health, API, Latency Metrics)
- `fastapi` is **not installed** (`uvicorn 0.49.0`, `pydantic 2.13.4`, `pyyaml 6.0.3` are installed). There is no local HTTP control plane (`127.0.0.1:8000` `/health`, `/retrieve`, `/query`, `/metrics`), no cold-start vs warm-latency breakdown, and raw `Exception` strings bubble straight to UI/stdout instead of deterministic typed error contracts.
