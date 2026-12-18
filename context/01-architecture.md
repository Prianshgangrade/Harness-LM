# 01 — Architecture

Ground truth for components, module boundaries, data flow, artifacts, configuration and resolved design
decisions. If code and this file disagree, this file wins; propose a diff to the human instead of drifting.

## 1. What the system is

HARNESS-LM is an **offline, CPU-first retrieval-augmented medical QA system** plus the **training pipelines
that produce its retrievers and its optional medical generator**:

- **Training (the human's GPU machine, one-off):** distil `BAAI/bge-large-en-v1.5` (teacher, 335M) into
  `sentence-transformers/all-MiniLM-L6-v2` (student, 22.7M) on BEIR NFCorpus → fine-tune the student on MedQA
  question→answer pairs (`medqa_ft`) and, optionally, on MedMCQA-train question→explanation pairs
  (`rationale_ft`) → ONNX (opset 17) → dynamic INT8. Optional: QLoRA SFT of `Qwen/Qwen2.5-1.5B-Instruct` on
  leakage-guarded MedMCQA-train rationales → merged FP16 → GGUF Q4_K_M (`qwen_med`).
- **Inference (any CPU, no network after setup):** offline asset manager (edge config + SHA-256 manifest +
  hardware probe) → INT8 ONNX student (parallel per-row encoding) → FAISS (HNSW/Flat) + Okapi BM25 fused
  with RRF → optional cross-encoder re-rank → retrieval-confidence gate → token-budgeted prompt (chat
  template per model, untrusted text neutralised) → llama.cpp GGUF engine (Phi-2 default; Qwen-med and
  TinyLlama optional) → raw answer + separately listed sources + parsed citation indices + telemetry.
- **Default knowledge corpus everywhere:** `medqa-memory` (case memory of the official MedQA **train** split).
  If `train.jsonl` is missing, every surface falls back to `medqa-memory-demo` with a visible warning naming
  `python scripts/download_medqa.py`. The 8-document `demo` corpus is used only when explicitly selected
  (and in unit tests).
- **Surfaces:** CLI (`harness-lm` / `python rag_pipeline.py`, subcommands `ask`, `index`, `eval-medqa`,
  `info`, `serve`), Streamlit dashboard (`app.py`, in-process on the orchestrator), local FastAPI service
  (`harness_lm.local_api`, loopback only), evaluation scripts writing `results/*.json`.

## 2. Module map (src layout, package `harness_lm`)

Layers (a module may import only from its own or lower layers; "lazy" = inside a function):

| Layer | Module | Kind | Owns | May import at top level |
|---|---|---|---|---|
| L0 | `errors.py` | pure | `ErrorCode` (str Enum), `HarnessError` + subclasses (02 §1) | stdlib |
| L0 | `config.py` | pure | every path, model id, URL, default setting; `Paths`, `RetrievalSettings`, `RerankSettings`, `GenerationSettings`, `StudentVariant`, corpus keys, `DEFAULT_CORPUS` | stdlib |
| L0 | `offline.py` | pure | offline env policy (`apply_offline_env`), socket guard (`enable_socket_guard` …) | stdlib, `config`, `errors` |
| L0 | `data.py` | pure | JSONL IO, `MedQAExample`, MedQA split loading, `DEMO_DOCUMENTS`, case-memory passages (only answer-bearing format), question keys, exact + near-duplicate leakage guards, retriever examples, custom corpus | stdlib, `config` |
| L0 | `prompts.py` | pure | chat templates (`phi2`, `chatml`, `zephyr`), stop sequences per template, prompt builders (+ `PromptParts` for SFT), untrusted-text neutralisation, `fit_passages_to_budget`, query truncation, citation-marker parsing | stdlib, `config` |
| L0 | `ui.py` | pure | HTML-escaping render helpers (the only `unsafe_allow_html` site), CSS, cache-key / index-name helpers | stdlib |
| L0 | `contracts.py` | pure | pydantic v2 request/response/report models shared by orchestrator, API, app (02 §13) | pydantic, stdlib, `errors`, `config` |
| L0 | `knowledge.py` | pure | MedMCQA / PubMedQA row parsing, explanation cleanup, generic reference cards, med-knowledge corpus + SFT + rationale-pair construction | stdlib, `config`, `data`, `prompts` |
| L0 | `sft.py` | pure | SFT feature construction from an SFT row + a tokenize callable (prompt masking, passage-wise context fitting, end-token label, target cap, drop accounting) | stdlib, `config`, `prompts` |
| L1 | `corpora.py` | core | corpus registry: `CorpusInfo`, `load_corpus(key)` (registry keys only) with the medqa-memory → medqa-memory-demo fallback, `load_custom_corpus(text)` | stdlib, `config`, `data`, `errors`, `knowledge`, `ui` (cache key) |
| L1 | `vector_store.py` | core | `BM25Index`, `FaissVectorStore` (build/search/save/load/load_or_build), RRF, confidence, corpus hash | numpy, faiss, stdlib |
| L1 | `onnx_utils.py` | core | `OnnxEncoder` (session + tokenizer + parallel per-row `encode` with progress), `encode_onnx_texts`, `model_signature`; lazy-torch export/quantize/parity | numpy, onnxruntime, tokenizers, stdlib, `config` |
| L1 | `rerank.py` | core | `Reranker` protocol, `CrossEncoderReranker` (lazy sentence_transformers, `local_files_only=True`) | stdlib, `config` |
| L1 | `edge_llm_engine/` | core | `EdgeLLMEngine` — THE llama.cpp generator (lazy `llama_cpp`): templates, token counting, reset+seed, lock, streaming worker, cancellation, close; `LlamaCppGenerator` (Phi-2 compatible subclass) | stdlib, `config`, `prompts`, `errors` |
| L1 | `generation.py` | core | `Generator` protocol, `GeneratorUnavailableError` (re-export), `LlamaCppGenerator`/`EdgeLLMEngine` (LAZY re-export via module `__getattr__`), `parse_option_letter`, `parse_yes_no_maybe` | stdlib, `config`, `prompts`, `errors` (`edge_llm_engine` only lazily) |
| L2 | `offline_asset_manager/` | core | `EdgeConfig` (pydantic, `config/edge_config.yaml`), manifest IO + verification, hardware probe (no torch), model selection, verified loaders (`load_encoder`, `load_llm`, `reranker_dir`) | pydantic, yaml, stdlib, L0/L1 modules (`onnx_utils`, `edge_llm_engine`, `rerank` lazily) |
| L3 | `pipeline.py` | core | `RAGPipeline` — the ONLY retrieval path (`retrieve`); the ONLY prompt-packing path (`pack_prompt`, wrapped by `RAGPipeline.prepare_prompt`) and MCQ answer path (`answer_mcq_with`); `RAGAnswer`; `from_defaults` (through the asset manager) | numpy, L0–L2 |
| L4 | `hybrid_retriever/` | service | `HybridRetriever`: per-(corpus, encoder, index type) `RAGPipeline` instances, index cache via `load_or_build`, per-key build lock, progress, `RetrieveRequest` → `RetrieveResponse` | L0–L3 |
| L4 | `evaluation.py` | core | metrics, Wilson, McNemar, Holm, `evaluate_mcq`, `leakage_guard`, MedQA RAG eval, answer ranking, results writer, provenance | numpy, L0–L3 |
| L4 | `clinical_eval.py` | core | `CLINICAL_CONFIGS`, `evaluate_clinical_rag` (MedMCQA validation) on top of `evaluation` | numpy, L0–L3, `evaluation` |
| L5 | `rag_orchestrator/` | service | `RagOrchestrator`: asset manager → retriever → gate → `prepare_prompt` → engine (optional) → citations; streaming events; telemetry | L0–L4, psutil (lazy) |
| L6 | `local_api/` | entry | `bind.py` (stdlib: bind-host validation, port preflight), `app.py` (FastAPI app factory + `serve()`; loopback, body limit, TrustedHost, Origin + content-type checks, structured errors, SSE with disconnect cancellation), `__init__.py` (stdlib, lazy re-exports) | `app.py` only: fastapi, uvicorn, starlette, anyio; L0–L5 |
| L6 | `cli.py` | entry | argparse subcommands `ask`, `index`, `eval-medqa`, `info`, `serve`; `main(argv=None) -> int` | L0–L5 (`local_api` lazily) |
| L6 | `training.py` | **heavy** | pooling, HF encoding, losses, step math, best-checkpoint tracker, seeding (torch at top level allowed) | torch, transformers |

Subpackage files (exact; `__init__.py` exports listed in 02): `offline_asset_manager/{__init__,edge_config,
manifest,hardware,manager}.py`, `edge_llm_engine/{__init__,engine}.py` (exports `EdgeLLMEngine`,
`GenerationStats`, `LlamaCppGenerator`), `hybrid_retriever/{__init__,retriever}.py` (exports `HybridRetriever`,
`IndexBuildReport`), `rag_orchestrator/{__init__,orchestrator,telemetry}.py` (exports `RagOrchestrator`,
`StreamEvent`, `memory_usage_mb`), `local_api/{__init__,bind,app}.py`.

Removed in the merge (must not exist): `harness_lm/api.py`, `harness_lm/orchestrator.py`,
`harness_lm/dashboard_client.py`, `hybrid_retriever/encoder.py` (duplicate encoder), `hybrid_retriever/reranker.py`
(duplicate reranker), `hybrid_retriever/corpus.py` (replaced by `corpora.py`), `offline_asset_manager/config.py`
(replaced by `edge_config.py`), `harness/verify_offline.py` (folded into `verify_local.py`),
`scripts/run_offline.sh`, `scripts/run_offline.ps1`, `tests/test_dashboard.py`. `httpx` is not a runtime
dependency (dev only, for FastAPI's `TestClient`).

Scripts (`scripts/*.py`) are thin entry points over these modules: `download_model.py`, `download_medqa.py`,
`preprocess_medqa.py`, `build_medical_datasets.py`, `distill.py`, `finetune_medqa.py`, `finetune_qwen_qlora.py`,
`export_qwen_gguf.py`, `quantize_onnx.py`, `prepare_offline_bundle.py`, `eval_retriever.py`, `eval_pubmedqa.py`,
`eval_clinical_rag.py`, `calibrate_confidence.py`, `search_compare.py`, `check_gpu.py`. Each resolves paths through `harness_lm.config`
and, when the package is not installed, inserts `<repo>/src` on `sys.path` (one shared 3-line idiom).
`rag_pipeline.py` (repo root) is a backwards-compatible shim over `harness_lm.cli.main`.
`app.py` (repo root) is Streamlit script code that only wires widgets to `RagOrchestrator` and `ui`.

## 3. Inference data flow

```
entry point (cli.main | app.py | local_api.create_app)
   └─ offline.apply_offline_env()            (before any HF / heavy import; HARNESS_LM_ALLOW_NETWORK=1 opts out)
   └─ [offline.enable_socket_guard() if HARNESS_LM_SOCKET_GUARD=1 or edge_config.offline.socket_guard]
OfflineAssetManager(load_edge_config())
   ├─ manifest: models/manifest.json (if present) — every LOADED asset verified (size, then SHA-256, cached)
   ├─ hardware: psutil RAM always; VRAM (nvidia-smi / pynvml) only if some model has max_gpu_layers > 0
   └─ select_llm(): installed (+verified) models only; RAM fallback only to an installed compact model
HybridRetriever.pipeline_for(corpus="medqa-memory", encoder, index_type)
   ├─ corpora.load_corpus → CorpusInfo (fallback medqa-memory-demo + warning when train.jsonl is missing)
   └─ RAGPipeline.index_corpus → FaissVectorStore.load_or_build(cache dir, signature)  (mismatch → rebuild)
        └─ OnnxEncoder.encode(docs, progress=cb)  per-row ONNX runs on a ThreadPoolExecutor
query ─► RAGPipeline.retrieve(query, top_k, mode, use_reranker)     (encode → FAISS/BM25/RRF → [rerank])
                                   ▼
            vector_store.assess_retrieval_confidence(thresholds_for(encoder, corpus)) ──► not confident & abstain
                                                                       ─► ABSTAIN (engine not called)
                                   ▼
   RAGPipeline.prepare_prompt(query, passages, generator=engine, kind="freeform",
                              settings=edge_config.generation_settings(model_id))
        neutralise untrusted text → free-form: keep the END of a query > max_query_tokens (MCQ: never truncated)
        → fit passages to n_ctx − max_tokens − tokens(scaffold) − margin with engine.count_tokens → render the
        model's chat template
                                   ▼
   EdgeLLMEngine.generate / .stream  (lock held only by the worker thread; cancel checked before reset();
                                      reset(); seed; separate lock-wait and no-piece timeouts)
                                   ▼
   RagQueryResponse(answer = RAW model text, cited_indices = valid [n] markers, sources = passages used,
                    flags answer_empty/model_cited/abstained/query_truncated, telemetry, warnings)
```

The engine and reranker are optional. With no engine the orchestrator is **retrieval-only**: `retrieve`
works, `query` raises `EngineNotReadyError` (API: 503), the CLI and app show passages and the reason.

## 4. Indexing data flow (fast + visible)

`harness-lm index --corpus medqa-memory` (or first use in any surface) →
`HybridRetriever.build_index` → per-key lock → `load_or_build` → cache hit: load (`loaded_from_cache=True`);
miss/mismatch/corruption: encode with `OnnxEncoder(workers=W)` where one `InferenceSession` with
`intra_op_num_threads=1` is shared by a `ThreadPoolExecutor(W)` running one row per task
(`W` = `config.resolve_encode_workers(--workers, edge_config.retriever.encode_workers)`: CLI flag > env
`HARNESS_LM_ENCODE_WORKERS` > YAML value if > 0 > `min(8, os.cpu_count())`), results written into a
preallocated array by row index (bit-identical to sequential), `progress(done, total)` called from the
calling thread each time `done` crosses a multiple of `step = max(1, min(64, ceil(total/100)))` and exactly
once with `(total, total)`; then FAISS build + atomic save. No lock spans a whole encode call: a 1-row query
encode on another corpus runs while a 10k-row build is in progress (ORT `run` is thread-safe; each call
tokenises with its own tokenizer copy). The CLI prints `indexing <corpus>: <done>/<total> (<pct>%)` lines to
stderr; the app shows `st.progress`; `harness-lm serve` prebuilds the default corpus before binding and
`/health` lists `indexes_building`. Measured on the dev machine (2026-12-15, 8 threads): the 10,176-passage
`medqa-memory` encoded in ~120 s.

## 5. Training data flows (the human's GPU machine; CPU smoke modes exist for each script)

```
NFCorpus train ─► distill.py ─► select on NFCorpus dev ─► restore best ─► report NFCorpus test
                ─► outputs/harness_lm/{student_hf, student_onnx/student_encoder{,_quantized}.onnx, *.json}

MedQA train ─► preprocess_medqa.py (hash split 90/10; exact + near-dup guard vs official val/test)
            ─► finetune_medqa.py (defaults) ─► outputs/medqa_student_hf, medqa_student{,_quantized}.onnx,
               medqa_training_metrics.json, medqa_training_plot.png

HF parquet (hf_hub_download by filename): MedMCQA train/validation, PubMedQA pqa_artificial/pqa_labeled
            ─► build_medical_datasets.py (deterministic; leakage guard vs MedMCQA validation, MedQA val/test,
               PubMedQA pqa_labeled; exit 1 on any remaining hit)
            ─► data/medmcqa/{train,validation}.jsonl, data/med_knowledge/corpus.jsonl,
               data/sft/medmcqa_rationale_{train,val,test}.jsonl,
               data/rationale_retriever_{train,val}.jsonl, data/med_knowledge/build_manifest.json
            ─► finetune_medqa.py --train-file data/rationale_retriever_train.jsonl --val-file ... \
                 --output-dir outputs/rationale_student --plot-path outputs/rationale_training_plot.png
               (never touches the MedQA artifacts)
            ─► finetune_qwen_qlora.py (val = selection, test = reported once) ─► outputs/qwen_med_qlora/
               {adapter/, merged/, qlora_metrics.json}
            ─► export_qwen_gguf.py --llama-cpp-dir <llama.cpp checkout @ LLAMA_CPP_TAG>
               ─► models/llms/qwen2.5-1.5b-med-qlora.Q4_K_M.gguf + manifest entry
            ─► eval_clinical_rag.py (MedMCQA validation, seeded n=500) ─► results/clinical_rag_eval.json
```

## 6. Evaluation data flow

All MCQ scoring goes through `evaluation.evaluate_mcq` (strict letter parsing, parse failure = wrong,
Wilson CI) after `evaluation.leakage_guard`: exact `data.assert_disjoint` (raises), then rule Q on the corpus
documents' source questions and rule P on the passage texts (04 §2.2–2.3; removed and counted). The MCQ
retrieval query is the question stem; answering goes through `pipeline.answer_mcq_with(engine, …)` (engines
and shared pipelines are never mutated). `evaluate_medqa_rag` (MedQA official test, corpus = train case
memory) and `clinical_eval.evaluate_clinical_rag` (MedMCQA validation, 4 options) share it; each writes a
results envelope + sibling predictions JSONL (03 §6). Configurations differ by one factor and are compared
with paired exact McNemar tests, reported with Holm-adjusted p-values.

## 7. Artifacts (all paths from `config.Paths`, repo-root relative)

| Artifact | Path | In git | Produced by |
|---|---|---|---|
| Edge runtime config | `config/edge_config.yaml` | yes | human-edited |
| Distilled student tokenizer + config | `outputs/harness_lm/student_hf/{config.json,tokenizer.json,tokenizer_config.json}` | yes | distill.py |
| Distilled student INT8 ONNX | `outputs/harness_lm/student_onnx/student_encoder_quantized.onnx` | yes | distill.py |
| Distillation metrics | `outputs/harness_lm/{training_metrics.json,best_metrics.json}` | yes | distill.py |
| MedQA student tokenizer + config | `outputs/medqa_student_hf/{config.json,tokenizer.json,tokenizer_config.json}` | yes | finetune_medqa.py |
| MedQA student INT8 ONNX | `outputs/medqa_student_quantized.onnx` | yes | finetune_medqa.py |
| MedQA fine-tune metrics + plot | `outputs/medqa_training_metrics.json`, `outputs/medqa_training_plot.png` | yes | finetune_medqa.py |
| Rationale student (optional) | `outputs/rationale_student_hf/`, `outputs/rationale_student_quantized.onnx`, `outputs/rationale_training_metrics.json`, `outputs/rationale_training_plot.png` | yes once trained | finetune_medqa.py (rationale flags) |
| FP32 ONNX, safetensors, checkpoints | `outputs/**/model.safetensors`, `*_student.onnx`, `models/*_checkpoints/` | no | training scripts |
| FAISS caches | `outputs/harness_lm/faiss_index_<name>/` | no | any surface / `harness-lm index` |
| MedQA raw splits | `data/medqa_raw/{train,val,test}.jsonl` | **val only** | download_medqa.py |
| Retriever splits + manifest | `data/medqa_retriever_{train,val}.jsonl`, `data/medqa_retriever_manifest.json` | no | preprocess_medqa.py |
| MedMCQA normalised splits | `data/medmcqa/{train,validation}.jsonl` | no | build_medical_datasets.py |
| Med-knowledge corpus + build manifest | `data/med_knowledge/corpus.jsonl`, `data/med_knowledge/build_manifest.json` | no (manifest: yes) | build_medical_datasets.py |
| SFT splits | `data/sft/medmcqa_rationale_{train,val,test}.jsonl` | no | build_medical_datasets.py |
| Rationale retriever pairs | `data/rationale_retriever_{train,val}.jsonl` | no | build_medical_datasets.py |
| Phi-2 GGUF (default LLM) | `models/phi-2.Q4_K_M.gguf` | no | download_model.py |
| TinyLlama GGUF (optional compact) | `models/llms/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf` | no | download_model.py `--tinyllama` |
| Qwen-med GGUF (optional) | `models/llms/qwen2.5-1.5b-med-qlora.Q4_K_M.gguf` | no | export_qwen_gguf.py |
| Qwen base model (training input) | `models/hf/Qwen2.5-1.5B-Instruct/` | no | finetune_qwen_qlora.py `--download-base` |
| QLoRA adapter / merged / metrics | `outputs/qwen_med_qlora/{adapter/,merged/,qlora_metrics.json}` | metrics only | finetune_qwen_qlora.py |
| Local cross-encoder copy | `models/cross-encoder-ms-marco-MiniLM-L-6-v2/` | no | download_model.py `--reranker` |
| Asset manifest | `models/manifest.json` | no (machine/bundle specific) | prepare_offline_bundle.py, export_qwen_gguf.py |
| Evaluation results | `results/*.json` (+ `*.predictions.jsonl`) | yes | eval scripts / CLI |
| Pre-fix numbers | `results/historical/` | yes | moved, with README |

Assets are referenced **in place**; no copying step exists. A fresh clone runs retrieval with zero extra
downloads (committed INT8 students + val split → `medqa-memory-demo` fallback with a warning).

## 8. Configuration and environment

Precedence (low → high): `config.py` defaults → `config/edge_config.yaml` (validated, 02 §8) → environment
→ CLI flags / request fields. Nothing reads `.env`.

| Env var | Effect |
|---|---|
| `HARNESS_LM_ROOT` | repository root (default: auto-detected, else CWD) |
| `HARNESS_LM_CONFIG` | path of the edge config (default `<root>/config/edge_config.yaml`) |
| `HARNESS_LM_N_THREADS` | llama.cpp CPU threads (else `min(hardware.cpu_threads_cap, physical cores)`) |
| `HARNESS_LM_N_GPU_LAYERS` | explicit llama.cpp GPU layers (overrides the computed value; 0 = CPU) |
| `HARNESS_LM_ENCODE_WORKERS` | ONNX encode thread-pool size (≥ 1); a CLI `--workers` wins, it wins over the YAML value |
| `HARNESS_LM_ALLOW_NETWORK` | `1` → runtime entry points do NOT set the HF offline variables |
| `HARNESS_LM_SOCKET_GUARD` | `1` → entry points activate the socket guard (test aid, not a security boundary) |
| `HF_HUB_OFFLINE`, `TRANSFORMERS_OFFLINE`, `HF_DATASETS_OFFLINE`, `HF_HUB_DISABLE_TELEMETRY`, `STREAMLIT_BROWSER_GATHER_USAGE_STATS` | set to `1`/`1`/`1`/`1`/`false` with `setdefault` semantics by `offline.apply_offline_env()` (an explicit user value wins). Environment variables only affect code that reads them after they are set: Streamlit reads its server/browser config at server start, so the dashboard's loopback bind and telemetry opt-out come from `.streamlit/config.toml`, not from `app.py` |

## 9. Platforms and versions

- Python **3.10–3.12** (`requires-python = ">=3.10,<3.13"`); Windows: `py -3.12 -m venv .venv`.
- Core runtime deps: numpy, faiss-cpu, onnxruntime, tokenizers, pydantic>=2, pyyaml, psutil.
  Extras: `rerank` (sentence-transformers, torch, transformers), `llm` (llama-cpp-python; CPU wheels from
  `https://abetlen.github.io/llama-cpp-python/whl/cpu`), `app` (streamlit), `api` (fastapi, uvicorn),
  `train` (torch, transformers, datasets, ir_datasets, huggingface_hub, pandas, pyarrow, matplotlib, onnx,
  tqdm), `qlora` (peft, accelerate, bitsandbytes — bitsandbytes only where a wheel exists), `dev` (pytest,
  ruff, httpx). `requirements.txt` mirrors core+rerank+llm+app+api+train; `requirements-gpu.txt` adds CUDA
  torch + `qlora`.
- GPU: training only (CUDA torch). Inference never needs a GPU; GPU offload of GGUF layers only when the
  installed llama.cpp build supports it AND some model config sets `max_gpu_layers > 0`.
- llama.cpp for GGUF export: checkout pinned at `config.LLAMA_CPP_TAG` (README gives build commands for
  Windows (CMake + MSVC) and Linux).

## 10. Resolved design decisions

| # | Decision |
|---|---|
| D1 | **Single config module.** Every path/model id/URL/default lives in `config.py`; paths resolve against the repo root. No other module contains an `outputs/`, `models/`, `data/`, `results/` literal (B2). `config/edge_config.yaml` overrides values but its schema defaults are derived from `config.py`. |
| D2 | **Light imports.** `import harness_lm` and every module except `training.py` and `local_api/` import without torch, transformers, sentence-transformers, llama_cpp, streamlit, datasets, fastapi, uvicorn, peft, bitsandbytes, httpx (B1). No `torch.float8_e8m0fnu` monkey-patch anywhere. |
| D3 | **Dependency injection.** `RAGPipeline`, `HybridRetriever`, `RagOrchestrator`, `create_app` take their collaborators; `from_defaults` / `from_config` do the real loading. Tests use fakes. |
| D4 | **Retrieval-only degradation.** A missing/unverifiable/unloadable GGUF, missing llama_cpp, or missing reranker never disables retrieval in any surface. |
| D5 | **No leakage by construction.** Eval code takes corpus + eval examples, runs `data.assert_disjoint` (exact, raises) and `data.filter_near_duplicates` (corpus side removed, counted) before scoring; built corpora/SFT/pairs are guarded at build time (04 §2). |
| D6 | **Deterministic evaluation.** Greedy MCQ (`temperature=0.0`), fixed `seed` passed per call, `reset()` before each completion, seeded sampling; results record config + provenance. |
| D7 | **One shared encoder, exporter, generator, prompt builder.** `onnx_utils.OnnxEncoder` is the only ONNX encoder; `edge_llm_engine.EdgeLLMEngine` the only llama.cpp wrapper; `prompts` the only prompt builder; `RAGPipeline.retrieve` / `.prepare_prompt` the only retrieval / packing paths. |
| D8 | **Index cache correctness.** Cache dir name = corpus key, encoder key, index type (+ content hash for custom corpora); reuse requires matching corpus hash, model signature (ONNX + tokenizer SHA-256 prefixes + max_length), index type, HNSW M; atomic save; any mismatch/corruption → log + rebuild, never a permanent error. |
| D9 | **Offline after setup.** Downloads only in `download_*.py`, `build_medical_datasets.py`, `prepare_offline_bundle.py --fetch-reranker`, and training scripts' explicit `--download-*` flags. Runtime HF loads pass `local_files_only=True` (B8). No remote fonts/assets in the app. |
| D10 | **Logging, not print, in the library** (B3). CLI, scripts and the API's `serve` print. |
| D11 | **Committed metrics are honest.** Docs quote only numbers present in committed JSON produced by the current code, with split, n, CI and path. Pre-fix and antigravity-branch numbers are historical (`harness/doc_claims.json`). |
| D12 | **Core first, edge on top (E1/E2).** The edge subpackages wrap core modules; they never re-implement encoding, search, fusion, confidence, prompt building, parsing or llama.cpp access. |
| D13 | **Edge config + manifest (E2).** `config/edge_config.yaml` (pydantic v2, `extra="forbid"` at every level, paths relative to root and confined to it) is the runtime config. Assets are used in place. `models/manifest.json` (SHA-256 + size) is generated from whatever configured assets exist; it is an **integrity record since bundling, not a signature** — authenticity of third-party downloads comes from `config.PINNED_SHA256`, enforced by `download_model.py` and `prepare_offline_bundle.py`. Verification of LOADED assets: manifest present → every loaded asset with an entry must match (else refused, `ASSET_CHECKSUM_MISMATCH`); `strict` → every loaded *model* asset (encoder ONNX, tokenizer, GGUF, reranker file) must have an entry and a manifest must exist; corpus files are verified only when they have an entry. Hashes are cached per (path, size, mtime_ns) for the process (documented limitation, 04 §8). |
| D14 | **Hardware probe without torch.** psutil for RAM; VRAM via `nvidia-smi --query-gpu` (2 s timeout) or `pynvml` if importable, only when some model allows GPU layers; GPU support via `llama_cpp.llama_supports_gpu_offload()` only if llama_cpp is importable. Selection never picks an uninstalled/unverified model; a RAM fallback that has no installed target keeps the default and warns. |
| D15 | **One llama.cpp engine.** `EdgeLLMEngine` implements `Generator` + `stream()`; `generation.LlamaCppGenerator` is its Phi-2-default subclass with the legacy signature (re-exported lazily). Lock held only inside the worker thread; streaming via worker + unbounded queue + cancel event; the worker re-checks cancel after acquiring the lock and before `reset()` (a cancelled queued call never generates); lock wait and generation have separate timeouts (`lock_wait_timeout_s`, `generation_timeout_s`). Token counting uses the same tokenize call as `create_completion` (`add_bos=True, special=True`). |
| D16 | **Never rewrite model text.** Answers are returned raw; sources are listed separately; `cited_indices` come only from `[n]`/`[Document n]` markers with valid indices; flags `answer_empty`, `model_cited`. No fabricated answers or citations. |
| D17 | **Untrusted text is neutralised** (special-token strings, role cues, document markers) in queries and passages before templating; HTML only through `ui` (escape); model output shown as escaped plain text (no markdown, images, LaTeX). |
| D18 | **Budget includes the query.** Free-form: a query longer than `max_query_tokens` keeps its END (flag `query_truncated`). MCQ: question and options are never truncated; passages are fitted around them; a scaffold that cannot fit raises `ContextOverflowError` (API 413; evaluation counts it as `context_overflows`). Settings come from the selected model's `EdgeConfig.generation_settings(model_id)`. |
| D19 | **Default corpus = `medqa-memory`** in every surface (CLI, app, API, orchestrator, verify scripts); fallback `medqa-memory-demo` with warning + download command; `demo` only when explicitly selected. |
| D20 | **Fast visible indexing.** Parallel per-row encoding (shared session, `intra_op_num_threads=1`, thread pool), progress callbacks, persistent caches, `harness-lm index` to prebuild. |
| D21 | **Dashboard in-process.** `app.py` uses `RagOrchestrator` directly (no API process, no httpx); the live teacher comparison is removed from the app (`scripts/search_compare.py` remains). |
| D22 | **Everything listens on loopback only by default.** API: bind `127.0.0.1`, body-size middleware (64 KiB, counted on the stream), `TrustedHostMiddleware(allowed_hosts=edge_config.api.allowed_hosts)`, 403 for a non-loopback `Origin`, 415 for non-JSON POST bodies, no CORS, sync handlers, structured `EdgeError` bodies, SSE with an `error` event for any exception and cancellation on client disconnect; request `corpus` is a registry key (never a path). Non-loopback bind requires `--allow-non-loopback` and logs a warning. Dashboard: `.streamlit/config.toml` sets `server.address = "127.0.0.1"`, `headless = true`, `browser.gatherUsageStats = false`, `browser.serverAddress = "localhost"` (Streamlit reads these at server start; env vars set inside `app.py` are too late). |
| D23 | **Offline guard is a test aid**, implemented in `harness_lm.offline` (re-exported by `harness/offline_guard.py`): patches `socket.socket.connect/connect_ex/sendto/sendmsg`, `socket.create_connection`, `socket.getaddrinfo`, `socket.gethostbyname(_ex)`; not a security boundary — a real air gap is an OS firewall / disconnected machine. |
| D24 | **Knowledge build is deterministic and leakage-guarded** (E4): HF parquet via `hf_hub_download` by filename, sorted inputs, seeded sampling, no pinned snapshot paths, `pqa_labeled` never used as corpus/SFT, near-duplicate containment rule (04 §2.3), build manifest with sources/counts/removals/hashes. |
| D25 | **Clinical evaluation** (E5) is MedMCQA validation (4 options), seeded sample (default n=500), one-factor configs, strict parsing, McNemar vs declared baselines; no hand-picked items. |
| D26 | **GPU work is the human's**; every training/export script has a CPU `--smoke` mode with tiny local models tested here; QLoRA SFT template is the inference template (`prompts.build_mcq_prompt(..., template="chatml", style="rationale")`). |
| D27 | **Shell launchers removed.** `scripts/run_offline.{sh,ps1}` are deleted; `harness-lm serve` (port preflight, loopback) and `streamlit run app.py` are the documented commands. |
| D28 | **One harness.** `CLAUDE.md` + `context/01–04` + `harness/` are authoritative for every agent; `GEMINI.md` and `.agents/**` only point to them. |
| D29 | **Custom corpora never come from a request path.** `corpora.load_corpus` accepts registry keys only; custom text enters through `corpora.load_custom_corpus(text)` from the CLI (`--corpus FILE.txt`, read by the CLI) or the app upload; the retriever keeps at most `CUSTOM_CORPUS_CACHE_SIZE` (4) custom pipelines (LRU). |
| D30 | **Calibrated abstention.** The global confidence thresholds were tuned on the 8-doc demo corpus and do not separate off-domain queries on case-memory corpora (04 §4.1, measured). Thresholds are per (encoder, corpus), produced by `scripts/calibrate_confidence.py` without any evaluation split, committed in `config/edge_config.yaml`; uncalibrated pairs warn. |
| D31 | **Leakage rules Q and P.** Every derived item is checked by its source question (rule Q: exact key, 8-gram containment, or stem-Jaccard/phrase + ≥ 2 shared options) and by its own text (rule P), against every evaluation set, at build time and at evaluation time (04 §2). SFT/pair splits are by near-duplicate group, with per-split context pools and same-split negatives (04 §2.7). |
| D32 | **SFT = inference format.** SFT rows store prompt prefix / context passages / suffix (their concatenation is the inference prompt), the trainer fits passages passage-wise, labels the `<|im_end|>` end token and caps targets under the inference `mcq_max_tokens`; rationale-style parsing uses only the first "Final Answer" cue. |
| D33 | **Build phases and single file ownership** (§11). |

## 11. Build phases and file ownership

**Phase 0 (one agent, before any parallel work): areas `tooling`, `config`, `offline`.** Phase 0 delivers
`errors.py`, `config.py` (every constant, `Paths`, settings, precedence helpers), `contracts.py` (all pydantic
models of 02 §13, including `AssetStatus`/`AssetReport`), `offline.py`, `harness/offline_guard.py`, the shared
test fixtures in `tests/conftest.py` (`FakeEncoder`, `FakeGenerator` (template/mcq_style attributes,
`count_tokens` = whitespace words + specials), `FakeReranker`, `fake_llama_cpp` (monkeypatched module with
`Llama`, `tokenize`, `create_completion(stream=True)`, `reset`, `close`, `llama_supports_gpu_offload`),
`tiny_bert_dir`, `temp_root` (= `tmp_root`: repo-shaped temp dir + `HARNESS_LM_ROOT`, with
`data/medqa_raw/val.jsonl` copied and the committed encoders symlinked or copied)), and `pyproject.toml`.
Area-specific fakes live in that area's test file (e.g. the tiny Qwen2 builder in `tests/test_qlora.py`).

**Then areas in build order** (`harness/hooks/dispatch.py` BUILD_ORDER = `features.json` file order):
`tooling → config → offline → data → generation → retrieval → encoder → engine → assets → knowledge →
pipeline → hybrid → orchestrator → eval → clinical-eval → training → qlora → api → cli → app → docs →
integration → local-model → gpu`. Each area depends only on earlier areas, so areas may run in parallel
once their predecessors are done (e.g. `training` and `qlora` in parallel with `api`/`cli`/`app`).
The `integration` area holds the cross-cutting checks (repo-wide boundary/feature checks, light imports of
every module, merge cleanup, entry-point offline behaviour, `verify_local.py all` / `offline-smoke`,
tampered-asset end-to-end, single-implementation scan); its features keep their original ids and are
verified after `docs`.

**Ownership.** Every file belongs to exactly one area: the `AREAS` paths in `harness/hooks/dispatch.py`.
An agent edits only files of its own area (plus its own test file); a needed change elsewhere is written
into `harness/progress.md` → Blockers for the owner. Shared read-only helpers that already exist (e.g.
`ui.index_name`, `ui.corpus_cache_key`, used by `corpora`/`hybrid_retriever`) keep their signatures.
`harness/verify_local.py`, `harness/hooks/**`, `harness/quality_gate.sh`, `context/**`, `CLAUDE.md` and
`.claude/settings.json` are owned by the human/architect (edits need approval).
