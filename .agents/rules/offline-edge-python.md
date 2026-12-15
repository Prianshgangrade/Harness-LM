---
trigger: glob
globs: "*.py"
---

# Offline Edge Python Coding Constraints

Apply these rules to all Python modules, scripts, services, UI apps, and tests in this repository:

## 1. Air-Gapped Environment & Zero Implicit Downloads
- Entrypoint modules (`app.py`, `rag_pipeline.py`, FastAPI `local-api`, CLI runners) MUST set before importing `transformers`, `sentence_transformers`, `datasets`, or `huggingface_hub`:
  - `os.environ.setdefault("HF_HUB_OFFLINE", "1")`
  - `os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")`
  - `os.environ.setdefault("HF_DATASETS_OFFLINE", "1")`
  - `os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")`
- Runtime inference code MUST NOT pass bare remote Hugging Face repo IDs (e.g., `"cross-encoder/..."`, `"BAAI/..."`) to `from_pretrained()` or `CrossEncoder()`. Always resolve verified local directories via `offline-asset-manager` (`config/edge_config.yaml` + `models/manifest.json`) and pass `local_files_only=True`.
- Only dedicated offline-preparation scripts (`scripts/download_*.py`, `scripts/distill.py`, `scripts/finetune_medqa.py`) may touch network APIs when explicitly invoked online (`--allow-download`).
- Use `tokenizers.Tokenizer.from_file(str(tokenizer_json_path))` directly for ONNX runtime tokenization instead of importing `transformers.AutoTokenizer` + `torch` in inference-only modules.

## 2. Type Safety & Pydantic Contracts
- Begin modules with `from __future__ import annotations` and include complete parameter and return type annotations on all functions, methods, and classes.
- Use **Pydantic v2** (`BaseModel`, `ConfigDict(extra="forbid")`, `Field`) for all configuration loading and cross-component requests, responses, health reports, metrics, and structured errors (`context/03-module-contracts.md`).
- Do not pass untyped ad-hoc dicts across module boundaries or raise bare `Exception` / exit silently on missing models; translate failures into typed `EdgeError` payloads with deterministic error codes.

## 3. Resource Lifecycle, Concurrency & Memory Discipline
- Wrap `onnxruntime.InferenceSession` and `llama_cpp.Llama` inside managed lifecycle wrappers implementing `.close()` and `__enter__` / `__exit__`; during explicit teardown run `close()`, drop references (`del`), `gc.collect()`, and `torch.cuda.empty_cache()` (when CUDA was used).
- Always create ONNX sessions with explicit `ort.SessionOptions()` (configured thread counts + `ORT_ENABLE_ALL`) and explicit execution provider list (`["CPUExecutionProvider"]` by default unless configured otherwise).
- Protect non-thread-safe native bindings (`llama_cpp.Llama`, fast Rust `tokenizers.Tokenizer`, device-swapping PyTorch models) with `threading.Lock` and call `llm.reset()` inside the lock before each generation.
- Enforce bounded edge limits from config (`batch_size <= 32`, `max_length <= 256`, `n_ctx` budget, `n_gpu_layers` gated by live free VRAM check with deterministic CPU fallback).
- On Windows, keep `pyarrow` / `pandas` out of core LLM/torch retrieval modules, or import `pyarrow` before `torch` in UI processes that require tabular rendering (`arrow.dll` `0xc0000005` protection).

## 4. Telemetry, Observability & Testing
- Instrument cold-start initialization time (`cold_start_ms`), per-stage warm latencies (`encode_ms`, `faiss_ms`, `bm25_ms`, `rerank_ms`, `prompt_eval_ms`, `generation_ms`), RSS memory (`psutil.Process().memory_info().rss`), and GPU VRAM cleanly in structured records.
- Prefer structured `logging` over bare `print()` inside library modules (`src/harness_lm/`).
- Every new behavior or bug fix must include offline unit/integration tests runnable cleanly via `unittest` with `HF_HUB_OFFLINE=1` and zero outbound sockets.
