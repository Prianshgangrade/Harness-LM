# 01 — Architecture

Ground truth for components, module boundaries, data flow, artifacts, configuration and resolved design
decisions. If code and this file disagree, this file wins; propose a diff to the human instead of drifting.

## 1. What the system is

HARNESS-LM is an **offline, CPU-first retrieval-augmented QA system** plus the **training pipeline that
produces its retriever**:

- **Training (GPU machine, one-off):** distil `BAAI/bge-large-en-v1.5` (teacher, 335M) into
  `sentence-transformers/all-MiniLM-L6-v2` (student, 22.7M) on BEIR NFCorpus → fine-tune the student on
  MedQA-USMLE question→answer pairs → export ONNX (opset 17) → dynamic INT8 quantization (~23 MB).
- **Inference (any CPU, no network after setup):** INT8 ONNX student encodes the query → FAISS (HNSW or
  Flat, inner product on unit vectors) + Okapi BM25, fused with Reciprocal Rank Fusion → optional
  cross-encoder re-rank → retrieval-confidence gate → Phi-2 2.7B Q4_K_M GGUF via `llama-cpp-python`.
- **Surfaces:** CLI (`harness-lm` / `python rag_pipeline.py`), Streamlit dashboard (`app.py`),
  evaluation scripts writing JSON under `results/`.

## 2. Module map (src layout, package `harness_lm`)

| Module | Kind | Owns | May import (top level) |
|---|---|---|---|
| `config.py` | pure | every path, model id, default setting; `Paths`, `RetrievalSettings`, `RerankSettings`, `GenerationSettings`, `StudentVariant` | stdlib |
| `data.py` | pure | JSONL IO with schema validation, `MedQAExample`, split loading, `DEMO_DOCUMENTS`, case-memory passages, question keys, leakage guard, retriever-example construction, custom-corpus parsing | stdlib, `config` |
| `vector_store.py` | core | `BM25Index`, `FaissVectorStore` (build/search/save/load/load_or_build), RRF fusion, confidence assessment, corpus hash | numpy, faiss, stdlib |
| `onnx_utils.py` | core | `OnnxEncoder` (session + tokenizer + `encode`), `encode_onnx_texts`, `model_signature`; lazy-torch `export_encoder_onnx`, `quantize_onnx_int8`, `export_and_quantize_encoder`, `verify_onnx_parity` | numpy, onnxruntime, tokenizers, stdlib |
| `prompts.py` | pure | prompt templates, stop sequences, abstain text, `fit_passages_to_budget` | stdlib |
| `generation.py` | core | `Generator` protocol, `LlamaCppGenerator` (lazy `llama_cpp`), `parse_option_letter`, `parse_yes_no_maybe` | stdlib, `config`, `prompts` |
| `rerank.py` | core | `Reranker` protocol, `CrossEncoderReranker` (lazy `sentence_transformers`) | stdlib, `config` |
| `pipeline.py` | core | `RAGPipeline` (DI of encoder/reranker/generator), `RAGAnswer`, `RetrievalResult`, `RAGPipeline.from_defaults` | numpy, all of the above |
| `evaluation.py` | core | metric functions (MRR@k, Recall@k, accuracy, Wilson CI, exact McNemar, latency percentiles), MedQA RAG evaluation with closed-book baseline, retriever answer-ranking evaluation, results writer | numpy, stdlib, package modules |
| `training.py` | **heavy** (torch at top level allowed) | pooling (`mean`/`cls`), HF encoding with BGE query instruction, losses (relational KD, MNRL with full false-negative masking, Margin-MSE), optimizer-step arithmetic, best-checkpoint tracker, teacher cache keys, seeding | torch, transformers |
| `ui.py` | pure | HTML-escaping render helpers, latency badges, dashboard CSS + render helpers (the only `unsafe_allow_html` site), cache-key / index-name helpers for `app.py` | stdlib, `html` |
| `cli.py` | entry | argparse subcommands `ask`, `eval-medqa`, `info`; `main(argv=None) -> int` | package modules |

Scripts (`scripts/*.py`) are thin entry points over these modules: `download_model.py`, `download_medqa.py`,
`preprocess_medqa.py`, `distill.py`, `finetune_medqa.py`, `quantize_onnx.py`, `eval_retriever.py`,
`eval_pubmedqa.py`, `search_compare.py`, `check_gpu.py`. Each resolves paths through `harness_lm.config`
and, when the package is not installed, inserts `<repo>/src` on `sys.path` (one shared 3-line idiom).

`rag_pipeline.py` (repo root) is a backwards-compatible shim: `from harness_lm.cli import main`.
`app.py` (repo root) is Streamlit script code that only wires widgets to package functions.

## 3. Inference data flow

```
query ─► OnnxEncoder.encode ─► FaissVectorStore.search(mode)        (semantic | bm25 | hybrid RRF)
                                   │  candidates = rerank.candidates if reranker else top_k
                                   ▼
                     [Reranker.rerank → keep]  (optional, lazy, local or HF-cached model)
                                   ▼
                assess_retrieval_confidence(results, query)  ──► not confident & abstain=True ─► ABSTAIN
                                   ▼
        prompts.build_*_prompt  +  fit_passages_to_budget(n_ctx − max_tokens − margin)
                                   ▼
                  Generator.generate(prompt, max_tokens, temperature, stop)  (Phi-2 / llama.cpp)
                                   ▼
                RAGAnswer(text, passages, confidence, abstained, timings_ms, prompt_tokens)
```

The generator and reranker are optional. With no generator the pipeline is retrieval-only and
`answer()` raises `GeneratorUnavailableError`; the CLI and app degrade to showing passages.

## 4. Training data flow

```
NFCorpus train ──► distill.py  (teacher BGE: CLS + query instruction, cached once)
                    phase 1 relational KD  ─► phase 2 contrastive (+KD)  ─► select on NFCorpus dev
                    restore best ─► report on NFCorpus test (teacher, base student, best FP32, INT8 ONNX)
                    ─► outputs/harness_lm/{student_hf, student_onnx/student_encoder{,_quantized}.onnx, *.json}

MedQA train ──► preprocess_medqa.py (hash split train → retriever train 90% / retriever val 10%;
                 official val + test untouched; overlap assertion)
            ──► finetune_medqa.py (base = outputs/harness_lm/student_hf; MNRL + soft margin or Margin-MSE)
                 select on retriever val ─► restore best ─► test once on official test
            ──► outputs/medqa_student_hf, outputs/medqa_student{,_quantized}.onnx, medqa_training_metrics.json
```

## 5. Artifacts (all paths from `config.Paths`, repo-root relative)

| Artifact | Path | In git |
|---|---|---|
| Distilled student tokenizer + config | `outputs/harness_lm/student_hf/{config.json,tokenizer.json,tokenizer_config.json}` | yes |
| Distilled student INT8 ONNX | `outputs/harness_lm/student_onnx/student_encoder_quantized.onnx` | yes |
| Distilled student weights, FP32 ONNX | `outputs/harness_lm/student_hf/model.safetensors`, `.../student_encoder.onnx` | no (regenerated) |
| Distillation metrics | `outputs/harness_lm/{training_metrics.json,best_metrics.json}` | yes |
| MedQA student tokenizer + config | `outputs/medqa_student_hf/{config.json,tokenizer.json,tokenizer_config.json}` | yes |
| MedQA student INT8 ONNX | `outputs/medqa_student_quantized.onnx` | yes |
| MedQA fine-tune metrics + plot | `outputs/medqa_training_metrics.json`, `outputs/medqa_training_plot.png` | yes |
| FAISS caches | `outputs/harness_lm/faiss_index_<name>/` | no |
| MedQA raw splits | `data/medqa_raw/{train,val,test}.jsonl` | **val only** |
| Retriever splits | `data/medqa_retriever_{train,val}.jsonl` | no |
| Phi-2 GGUF | `models/phi-2.Q4_K_M.gguf` | no |
| Local cross-encoder copy | `models/cross-encoder-ms-marco-MiniLM-L-6-v2/` | no |
| Evaluation results | `results/*.json` | yes |

## 6. Configuration and environment

All defaults live in `config.py`. Environment overrides: `HARNESS_LM_ROOT`, `HARNESS_LM_N_THREADS`,
`HARNESS_LM_N_GPU_LAYERS`. `HF_HUB_OFFLINE=1` is honoured (models load from cache/local dirs only).
CLI flags override settings per run. Nothing reads `.env`.

## 7. Platforms and versions

- Python **3.10–3.12** (`requires-python = ">=3.10,<3.13"`). The machine default 3.14 is unsupported
  (no wheels for parts of the stack). Windows: `py -3.12 -m venv .venv`.
- Core runtime deps: numpy, faiss-cpu, onnxruntime, tokenizers. Optional extras: `rerank`
  (sentence-transformers, torch), `llm` (llama-cpp-python, prebuilt CPU wheels from
  `https://abetlen.github.io/llama-cpp-python/whl/cpu`), `app` (streamlit, psutil), `train` (torch,
  transformers, datasets, ir_datasets, pandas, pyarrow, matplotlib, onnx) — onnxscript is not needed (export uses dynamo=False), `dev` (pytest, ruff).
- GPU (training only): CUDA torch from the PyTorch index (`requirements-gpu.txt`). Inference never
  needs a GPU; `HARNESS_LM_N_GPU_LAYERS` offloads Phi-2 layers when a CUDA llama.cpp build is installed.

## 8. Resolved design decisions

| # | Decision |
|---|---|
| D1 | **Single config module.** Every path/model id/default lives in `config.py`; paths are resolved against the repo root (`HARNESS_LM_ROOT` → `<file>/../../..` if it holds `pyproject.toml` → CWD). No other module contains an `outputs/`, `models/`, `data/` or `results/` literal (rule B2). |
| D2 | **Light imports.** `import harness_lm` and every module except `training.py` import without torch, transformers, sentence-transformers, llama_cpp, streamlit, datasets. Heavy deps are imported inside the function that needs them (rule B1). The `torch.float8_e8m0fnu` monkey-patch is deleted; versions are pinned to compatible ranges instead. |
| D3 | **Dependency injection.** `RAGPipeline(encoder, settings, reranker=None, generator=None, ...)`; `RAGPipeline.from_defaults(...)` does the real loading. Tests use fakes; nothing loads Phi-2 or a cross-encoder unless asked. |
| D4 | **Retrieval-only degradation.** Missing Phi-2 or `llama_cpp` never disables retrieval in the CLI or the app; missing reranker disables only re-ranking. |
| D5 | **No leakage by construction.** Eval code takes `(corpus_examples, eval_examples)` and calls `data.assert_disjoint` before any scoring; answer-bearing passages are built only in `data.py`. See 04 §2. |
| D6 | **Deterministic evaluation.** MCQ generation is greedy (`temperature=0.0`), fixed `seed`; sampling of eval subsets uses a seeded RNG; results JSON records config + provenance. |
| D7 | **One shared encoder and exporter.** Pooling, BGE handling, ONNX export (`dynamo=False`) and INT8 quantization (`QInt8`, per-channel, `quant_pre_process`) exist once (`training.py`, `onnx_utils.py`); scripts call them. Export is verified (onnx.checker + ORT parity vs PyTorch, max abs diff ≤ 1e-4 FP32). |
| D8 | **Index cache correctness.** Cache dir name includes corpus key, encoder key and index type; reuse requires matching corpus hash, model signature (file SHA-256 prefix + max_length), index type and HNSW M; save is atomic (temp files + `os.replace`, metadata last, index checksum verified on load); serialization via `faiss.serialize_index` so non-ASCII Windows paths work. |
| D9 | **Offline after setup.** `scripts/download_model.py` fetches Phi-2 and (with `--reranker`) a local copy of the cross-encoder into `models/`; the reranker loads from the local dir when present. No remote fonts or assets in the app. |
| D10 | **Logging, not print, in the library** (rule B3). CLI and scripts print. |
| D11 | **Committed metrics are honest.** README quotes only numbers present in committed JSON under `outputs/` or `results/`, each labelled with split, n and provenance. Numbers produced by the pre-fix (leaky/buggy) pipeline are marked historical and are not presented as results. |
