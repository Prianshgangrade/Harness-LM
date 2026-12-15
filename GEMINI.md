# HARNESS-LM — Edge AI Systems Architecture & Invariants

HARNESS-LM is a **100% offline, air-gapped Retrieval-Augmented Generation (RAG)** system targeting resource-constrained edge laptops (CPU-only and 4 GB VRAM GPUs) using an INT8 quantized ONNX MiniLM bi-encoder, FAISS + Okapi BM25 hybrid retrieval, and quantized GGUF local generation via `llama.cpp`.

## 1. Non-Negotiable Core Invariants

1. **100% Air-Gapped Inference & Testing**
   - Runtime entrypoints MUST enforce `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `HF_DATASETS_OFFLINE=1`, and `HF_HUB_DISABLE_TELEMETRY=1` before importing Hugging Face or Transformers modules.
   - Zero outbound network calls are allowed during startup, retrieval, generation, or UI rendering (no Hub IDs without `local_files_only=True`, no remote dataset calls, no Streamlit `gatherUsageStats`, no Google Fonts CDN `@import`).
   - Prefer `tokenizers.Tokenizer.from_file()` + `onnxruntime.InferenceSession()` directly on local files for retrieval; never pull `torch` or `transformers` into pure ONNX inference paths.

2. **Strict Local Model & Index Registry**
   - No scattered hardcoded relative paths across scripts or UI. All runtime paths resolve from `config/edge_config.yaml` anchored to project root and verified against `models/manifest.json` (SHA-256 + byte-size checksums) before model initialization.
   - Missing artifacts, checksum mismatches, or corrupted FAISS caches must fail fast with a structured `EdgeError` instead of falling back to remote downloads.

3. **Explicit RAM & 4 GB VRAM Safety Budgets**
   - Target total edge runtime footprint: **<= 4.0 GB system RAM** (`<= 2.5 GB` for TinyLlama profile) and **0 MB–4.0 GB VRAM** ceiling.
   - GPU offloading (`n_gpu_layers` for `llama.cpp`, CUDA EP for training/teacher) requires explicit free-VRAM probing; if CUDA is unavailable or free VRAM sits below the configured reserve margin, execution MUST deterministically stay on CPU without failing or spilling into PCIe/WDDM paging.
   - Retrieval encoding batch size defaults to `<= 32` (`max_length <= 256`); LLM context window (`n_ctx`), `n_threads`, and `max_context_tokens` come strictly from `config/edge_config.yaml` (never unbounded prompts or unbudgeted `n_ctx=2048` KV allocation on constrained profiles).

4. **Deterministic Module Contracts & Resource Safety**
   - Every cross-module payload across the 6 components (`offline-asset-manager`, `hybrid-retriever`, `edge-llm-engine`, `rag-orchestrator`, `local-api`, `edge-dashboard`) uses typed **Pydantic v2** schemas defined in `context/03-module-contracts.md`.
   - Non-thread-safe native C/Rust resources (`llama_cpp.Llama`, Hugging Face fast `Tokenizer`, CUDA model swaps) MUST be guarded by process-level locks and explicitly released on shutdown via context managers or `.close()` + `del`.
   - Windows inference code must avoid triggering the `torch`-before-`pyarrow` `arrow.dll` (`0xc0000005`) initialization fault by keeping `pyarrow`/`pandas` out of core engine services or pre-importing cleanly in dashboard processes.

5. **Measurable Grounding & Cold/Warm Telemetry**
   - Answers must pack retrieved chunks within token budgets, emit explicit source citations (`doc_id`, `rank`, scores), and honor low-confidence abstention (`assess_retrieval_confidence`) when semantic and lexical signals fall below threshold.
   - Report both cold-start (asset load + index warmup) and warm per-query latency breakdown (encode, FAISS/BM25, rerank, prompt eval, token gen) plus RSS RAM / VRAM alongside health checks (`/health`, `/metrics`).

## 2. Mandatory Working Protocol

Before writing or editing **any** application code in future implementation sessions:

1. **Read Harness State First:** Inspect `harness/features.json` and `harness/progress.md` before designing or editing a task. Pick one highest-priority pending feature or bug at a time.
2. **Read Context Specs:** Follow `.agents/rules/offline-edge-python.md` and verify schema/path compatibility against:
   - `context/01-repo-audit.md` — current baseline, broken glue, and keep/refactor map.
   - `context/02-edge-architecture.md` — 6-component modular target design.
   - `context/03-module-contracts.md` — Pydantic v2 schemas, `config/edge_config.yaml`, and error shapes.
   - `context/04-model-manifest.md` — portable `models/`, `indexes/`, `data/` layout and bundle prep.
3. **Verify Air-Gapped Before Passing:** NEVER mark a feature in `harness/features.json` as passing until you run its verification suite with offline env flags (`HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1`) and confirm clean exit with zero unhandled native faults or network calls.
4. **Record Progress:** After each verified unit of work, update `harness/progress.md` and `harness/features.json` with observed command results and remaining gaps.
