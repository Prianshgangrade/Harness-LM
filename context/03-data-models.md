# 03 — Data Models

## 1. MedQA raw split rows (`data/medqa_raw/{train,val,test}.jsonl`)

Source: Hugging Face `bigbio/med_qa`, config `med_qa_en_source` (US, 5 options A–E), read from the parquet
files on the `main` branch (`med_qa_en_source/{train,validation,test}-00000-of-00001.parquet`). HF split
`validation` is saved as `val.jsonl`. Sizes: train 10,178 · val 1,272 · test 1,273. The three official
splits share **zero** questions (verified 2026-12-14).

```json
{"meta_info": "step1", "question": "A 21-year-old ...", "answer_idx": "D", "answer": "Ceftriaxone",
 "options": [{"key": "A", "value": "Chloramphenicol"}, ..., {"key": "E", "value": "..."}]}
```
Invariants checked by `data.parse_medqa_row`: non-empty `question`/`answer`; `answer_idx` is one of the
option keys; the option with that key has value `answer` (exact string match after strip); option keys
unique. Violations raise `DataError("<path>:<line>: <problem>")`.

## 2. Retriever examples (`data/medqa_retriever_{train,val}.jsonl`)

Built by `scripts/preprocess_medqa.py` from **train.jsonl only** via `data.hash_split(train, 0.10)`.
```json
{"query": "<question>", "positive": "<gold answer text>", "negatives": ["<other option>", "...", "..."],
 "qkey": "<question_key>"}
```
`negatives`: up to 3 other options of the same question whose normalised text differs from the positive
(seeded sample). The script also writes `data/medqa_retriever_manifest.json`:
`{"source_split": "train", "holdout_fraction": 0.1, "salt": "harness-lm", "train": n, "val": n,
"overlap_with_official_val": 0, "overlap_with_official_test": 0, "sha256": {...}}` and exits 1 if any
overlap is non-zero.

## 3. Knowledge corpora

| Key | Documents | Use |
|---|---|---|
| `demo` | `data.DEMO_DOCUMENTS` (8 ML/edge sentences) | CLI default, smoke tests |
| `medqa-memory` | `build_case_memory(train)` — "Clinical case … / Correct answer …" | RAG eval + app when train.jsonl exists |
| `medqa-memory-demo` | `build_case_memory(hash_split(val, 0.5)[0])`; sample questions come only from the other half | app/eval fallback on a fresh clone (only val.jsonl committed) — labelled "demo" |
| `custom` | `data.parse_custom_corpus(text)` | app text box / `--corpus FILE.txt` |

The answer-bearing case-memory format exists **only** in `data.case_memory_passage`.

## 4. FAISS index folder (`outputs/harness_lm/faiss_index_<name>/`)

`index.faiss` (bytes of `faiss.serialize_index`) + `metadata.json`:
```json
{"format_version": 2, "index_type": "hnsw", "metric": "inner_product_unit_vectors", "dim": 384,
 "hnsw_m": 32, "ef_construction": 200, "ef_search": 64, "model_signature": "<sha16>:<sha16>:L256",
 "corpus_hash": "<sha256>", "index_sha256": "<sha256 of index.faiss bytes>", "num_documents": 8,
 "documents": ["...", "..."]}
```
Loading a folder with a different `format_version`, a checksum mismatch or `ntotal != num_documents`
raises `ValueError`; `load_or_build` logs it and rebuilds. `<name>` = `ui.index_name(corpus, encoder, type)`.

## 5. Results files (`results/*.json`, written by `evaluation.write_results`)

Common envelope:
```json
{"schema": "harness-lm.results.v1", "created_utc": "2026-12-14T12:00:00Z",
 "provenance": {"command": "...", "git_commit": "<sha or null>", "python": "3.12.10", "platform": "...",
                "encoder": {"key": "medqa_ft", "onnx_sha256": "<16>", "max_length": 256},
                "generator": {"model": "phi-2.Q4_K_M.gguf", "n_ctx": 2048, "n_threads": 8, "seed": 42},
                "packages": {"onnxruntime": "...", "faiss": "...", "llama_cpp": "..."}},
 "...": "payload"}
```

`results/medqa_rag_eval.json` payload:
```json
{"eval_split": "test", "corpus_split": "train", "n": 1273, "seed": 42, "limit": null,
 "leakage_check": {"corpus_questions": 10178, "eval_questions": 1273, "overlap": 0},
 "chance_accuracy": 0.2, "majority_letter": {"letter": "B", "accuracy": 0.0},
 "closed_book": {"n": 1273, "accuracy": 0.0, "ci95": [0.0, 0.0], "parse_failures": 0,
                 "parse_failure_rate": 0.0, "latency_ms": {"n":0,"mean":0,"p50":0,"p95":0,"max":0}},
 "configs": {"hybrid_top3": {"top_k": 3, "mode": "hybrid", "use_reranker": false, "...": "same fields",
             "gold_in_context_rate": 0.0}},
 "paired_vs_closed_book": {"hybrid_top3": {"b_only": 0, "a_only": 0, "p_value": 1.0}}}
```
Per-question `predictions` are written to a sibling `*.predictions.jsonl`, not into the summary.

`results/retriever_eval.json` payload: `{"split": "test", "candidate_pool": n, "candidate_pool_sources":
["train","val","test"], "encoders": {"<name>": {"mrr_at_10", "recall_at_10", "option_accuracy", "n",
"trained_on_eval_split": bool}}}`.
`medqa_rag_eval.json` adds `"encoder_trained_on_eval_split": bool` when `eval_split` is `val` (true for the
pre-fix MedQA student; see `evaluation.encoder_trained_on_split`).
`provenance.encoder` is a list of such dicts when several encoders are evaluated (retriever_eval.json).
`results/pubmedqa_rag_eval.json` payload: `{"dataset", "corpus_documents", "n", "seed", "limit", "retrieval":
{"mode", "top_k", "index_type", "hit_at_k", "hit_ci95"}, "majority_baseline": {"label", "accuracy"},
"generation": <evaluate_mcq result> | null}` (predictions in the sibling `.predictions.jsonl`).
`outputs/artifact_sizes.json`: `{"<variant>": {"fp32_mb", "int8_mb", "reduction_pct", "quantization"}}` with
variant keys `distilled` | `medqa` (written by quantize_onnx.py / the training scripts; MB = 1e6 bytes).
`results/latency.json` payload: `{"corpus": "...", "num_docs": n, "warmup": 5, "repeats": 50,
"threads": {...}, "models": {"<name>": {"p50_ms", "p95_ms", "mean_ms"}}}`.

## 6. Training metrics

`outputs/harness_lm/training_metrics.json` (distill.py):
```json
{"schema": "harness-lm.distill.v2", "dataset": {"train": "beir/nfcorpus/train", "select": "beir/nfcorpus/dev",
 "report": "beir/nfcorpus/test", "synthetic": false}, "teacher": "BAAI/bge-large-en-v1.5",
 "student": "sentence-transformers/all-MiniLM-L6-v2", "max_length": {"query": 64, "passage": 256},
 "baseline_dev_mrr_at_10": 0.0, "history": [{"phase": "phase1-kd", "epoch": 1, "train_loss": 0.0,
 "dev_mrr_at_10": 0.0}], "best": {"phase": "...", "epoch": 1, "dev_mrr_at_10": 0.0},
 "test": {"teacher": {"mrr_at_10": 0.0, "ndcg_at_10": 0.0}, "student_base": {...}, "student_best_fp32": {...},
 "student_int8_onnx": {...}, "n_queries": 0}, "artifacts": {"fp32_mb": 0.0, "int8_mb": 0.0,
 "parity_max_abs_diff": 0.0}}
```
Training scripts may add descriptive keys (e.g. `config`, `train_seconds`, `dataset.n_*_queries`,
`history[].dev_ndcg_at_10`, `test.n_docs`; fine-tune: `history`, `config`, `test_split`,
`candidate_pool_sources`); the fields above are the required minimum. nDCG uses linear gains (BEIR/trec_eval).
`outputs/harness_lm/best_metrics.json`: `{"best_phase", "best_epoch", "best_dev_mrr_at_10"}`.

`outputs/medqa_training_metrics.json` (finetune_medqa.py): `{"schema": "harness-lm.medqa-ft.v2",
"base_model", "loss", "max_length", "epochs", "effective_batch_size", "retriever_split":
{"train": n, "val": n}, "candidate_pool": n, "pre_finetune": {"val": {...}, "test": {...}},
"best": {"step", "val": {"mrr_at_10","recall_at_10","option_accuracy"}}, "test_fp32": {...},
"test_int8_onnx": {...}, "artifacts": {...}}` — test numbers computed once, after selection.

The pre-fix files committed before this rebuild (`outputs/harness_lm/*.json` schema v1 and
`results/medqa_top10_eval.json`) are historical: `results/medqa_top10_eval.json` is moved and the
`outputs/harness_lm/*.json` files are copied (the originals stay next to the committed student until
distill.py overwrites them) to `results/historical/`, with a README explaining why they are not valid results
(leakage / buggy parser / last-epoch export).
