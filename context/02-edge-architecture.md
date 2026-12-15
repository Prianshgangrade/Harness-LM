# Context 02 — Offline Edge AI Architecture

Target modular architecture decoupling asset verification, INT8 ONNX + FAISS/BM25 hybrid retrieval, `llama.cpp` GGUF generation, token-budgeted RAG orchestration, local REST/SSE serving, and profiling UI.

---

## 1. System Topology & Data Flow

```mermaid
flowchart TD
    UI["edge-dashboard (Streamlit UI, 127.0.0.1:8501 / Zero CDN)"] -->|HTTP JSON / SSE| API["local-api (FastAPI + Uvicorn on 127.0.0.1:8000)"]
    CLI["rag_pipeline.py (Local CLI)"] --> ORCH["rag-orchestrator (Token Budget + Citations + Abstention)"]
    API -->|/health /retrieve /query /metrics| ORCH
    API -->|/retrieve| RET["hybrid-retriever (ONNX INT8 + FAISS HNSW/Flat + BM25 RRF)"]
    API -->|/health /metrics| AM["offline-asset-manager (YAML Config + SHA-256 Manifest + HW Probe)"]
    ORCH -->|RetrieveRequest| RET
    ORCH -->|LLMGenerateRequest| LLM["edge-llm-engine (llama.cpp GGUF + Mutex + n_ctx/VRAM Budget)"]
    AM -->|Verified Local Paths & Locks| RET
    AM -->|Verified GGUF & HW Budget| LLM
    RET -->|Read-Only MMap/Disk| IDX["indexes/ (index.faiss + metadata.json + corpus.jsonl)"]
    AM -->|SHA-256 Checksum Verify| MOD["models/ (INT8 ONNX + Tokenizer + GGUF + Optional Local Reranker)"]
```

---

## 2. Component Responsibilities & Boundaries

### 1) `offline-asset-manager`
- **Role:** Single source of truth for offline runtime readiness, path resolution, cryptographic integrity, and hardware-aware configuration.
- **Responsibilities:**
  - Enforces process offline flags (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `HF_DATASETS_OFFLINE=1`, `HF_HUB_DISABLE_TELEMETRY=1`) prior to any ML library import.
  - Loads `config/edge_config.yaml`, resolves all paths relative to `PROJECT_ROOT` (never caller CWD), and verifies required files against `models/manifest.json` (`sha256` + `size_bytes`) before any session loads.
  - Runs hardware auto-detection at startup: CPU core count (`psutil` / `os.cpu_count`), free system RAM (`psutil.virtual_memory().available`), CUDA presence, and live free VRAM (`torch.cuda.mem_get_info` only if CUDA runtime is enabled; zero GPU requirement for CPU inference).
  - Selects profile automatically when `profile: auto`:
    - **`standard_4gb`:** `Phi-2 Q4_K_M` (`1.71 GB`), `n_ctx=1024–2048`, `n_gpu_layers` budgeted strictly inside free VRAM reserve (default `0` if free VRAM < `1.5 GB`).
    - **`compact_edge`:** `TinyLlama 1.1B Q4_K_M` (`637.81 MB`), `n_ctx=512–1024`, reranker disabled, `batch_size <= 16` for devices with `< 4 GB` available RAM.
  - Tracks cold-start timings (`cold_start_ms`) per component for `/health` and `/metrics`.

### 2) `hybrid-retriever`
- **Role:** Pure-offline dense + lexical candidate generation and optional local re-ranking with zero network dependency and zero mandatory `torch` import.
- **Responsibilities:**
  - Loads INT8 quantized ONNX encoder via `onnxruntime.InferenceSession` with explicit `SessionOptions` (`intra_op_num_threads`, `ORT_ENABLE_ALL`) and explicit `["CPUExecutionProvider"]` (or verified EP), plus `tokenizers.Tokenizer.from_file(tokenizer.json)` guarded by `_TOKENIZER_LOCK`.
  - Runs L2-normalized semantic search via persisted **FAISS** (`IndexHNSWFlat` or `IndexFlatIP`) paired with **Okapi BM25** lexical scoring fused via weighted Reciprocal Rank Fusion (`rrf_k=60`, default `lexical_weight=0.35`, `semantic_weight=1.0`).
  - Persists/reloads indexes from `indexes/<corpus>_<variant>_<index_type>/` validated by `corpus_hash` and ONNX `sha256` signature (replaces `size:mtime_ns`).
  - Runs `assess_retrieval_confidence(results, min_semantic_score)` before returning `RetrieveResponse`.
  - Optional Stage-2 Re-ranker: disabled by default for MedQA (`results/medqa_top10_eval.json` showed MS MARCO Cross-Encoder dropped MedQA accuracy `-10%` abs); when enabled, loads strictly from local `models/cross_encoder/` (`local_files_only=True` or exported ONNX INT8) with `RERANKER_LOCK`.
  - Implements `.close()` / context manager freeing `InferenceSession` cleanly.

### 3) `edge-llm-engine`
- **Role:** Thread-safe, bounded-memory local GGUF inference engine wrapping `llama_cpp.Llama`.
- **Responsibilities:**
  - Initializes `Llama` using budgeted `n_ctx`, `n_batch`, `n_threads`, `n_gpu_layers`, and `use_mmap=True` resolved by `offline-asset-manager`.
  - Serializes `llm.reset()` + generation (`_llm_lock`) so concurrent requests never hit the `ggml.dll` assertion/access-violation crash (`0xc0000005` / `GGML_ASSERT`) observed under multi-thread Streamlit reruns.
  - Supports **both blocking and token-streaming generation** (`Iterator[LLMStreamDelta]`) to avoid UI stalls during 10–25s CPU generation on 500+ token clinical prompts.
  - Enforces prompt token counting (`tokenize_count()`) BEFORE inference so inputs never exceed `n_ctx - reserved_output_tokens`.
  - Guarantees clean teardown (`llm.close()` + `del`) preventing `llama_cpp._internals.free_model` exit `TypeError`.

### 4) `rag-orchestrator`
- **Role:** Pure orchestration glue connecting retrieval, context token-budgeting, grounded prompting, citations, and abstention.
- **Responsibilities:**
  - Calls `hybrid-retriever` to obtain scored passages + `ConfidenceAssessment`.
  - Applies deterministic **Abstention Gate**: if `not confident and abstain_on_low_confidence`, skips LLM generation entirely (`generation_ms = 0.0`) and returns a structured abstention answer + confidence reason.
  - Performs **Token-Budgeted Context Packing**: formats passages as `[1] ...`, `[2] ...`, counts exact tokens using `edge-llm-engine.count_tokens()`, truncates/drops trailing passages rather than exceeding `max_context_tokens` (solving the `~627` prompt-token bloat on long MedQA cases), and forces Phi-2/TinyLlama template alignment (`"Instruct: ... Output:"` with clean stop tokens `["<|endoftext|>", "Instruct:", "Output:"]`).
  - Emits typed `Citation` objects mapping generated response claims back to `doc_id`, snippet, cosine score, and BM25 score, alongside full `LatencyBreakdown`.

### 5) `local-api`
- **Role:** Lightweight local control plane built with **FastAPI + Uvicorn** bound exclusively to **`127.0.0.1:8000`** (`--host 127.0.0.1`).
- **Endpoints:**
  - `GET /health` — verifies local manifest status, loaded model IDs, index `ntotal`, free RAM/VRAM, and offline env guard status (`200` healthy / `503` degraded).
  - `POST /retrieve` — runs `hybrid-retriever` directly (`hybrid`/`semantic`/`bm25`), returning ranked chunks, confidence, and stage timings.
  - `POST /query` — runs `rag-orchestrator` end-to-end (`stream: bool` supporting JSON or Server-Sent Events streaming).
  - `GET /metrics` — exposes `cold_start_ms`, rolling warm p50/p95 query latencies, active RSS MB, VRAM MB, index cache hit ratio, and request counters.
- Translates all internal failures into structured JSON `EdgeError` responses (HTTP `400`/`422`/`500`/`503`).

### 6) `edge-dashboard`
- **Role:** Thin, strictly offline Streamlit profiling UI (`app.py`, `.streamlit/config.toml` with `gatherUsageStats = false` & `fileWatcherType = "none"`).
- **Responsibilities:**
  - Zero external CDN dependencies (removes Google Fonts `@import`; uses local system fonts).
  - Zero direct loading of `Llama`, `torch`, `BGE-Large`, or `CrossEncoder` when connected to `local-api` (isolates `arrow.dll` UI rendering from PyTorch/CUDA/GGUF native memory spaces, eliminating the Windows `torch`-before-`pyarrow` `0xc0000005` fault cleanly).
  - Displays side-by-side retrieval modes, live streaming answer + citations, abstention alerts, cold vs warm stage latency breakdown, RSS/VRAM gauge from `/metrics`, and offline benchmark artifacts from `outputs/` + `results/`.
