# 03 — Data Models

All JSON is UTF-8, written atomically (temp file + `os.replace`); JSONL = one JSON object per line, `\n`
endings. Paths come from `config.Paths` (02 §2). Field lists are the required minimum unless marked "exact".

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

Built by `scripts/preprocess_medqa.py` from **train.jsonl only** via `data.hash_split(train, 0.10)`, after
removing train questions that are rule-Q near-duplicates of an official val/test question (04 §2.3).
```json
{"query": "<question>", "positive": "<gold answer text>", "negatives": ["<other option>", "...", "..."],
 "qkey": "<question_key>"}
```
`negatives`: up to 3 other options of the same question whose normalised text differs from the positive
(seeded sample). Manifest `data/medqa_retriever_manifest.json`:
`{"source_split": "train", "holdout_fraction": 0.1, "salt": "harness-lm", "train": n, "val": n,
"overlap_with_official_val": 0, "overlap_with_official_test": 0, "near_duplicates_removed": n,
"near_dup_rule": {"ngram": 8, "threshold": 0.5, "stem_jaccard": 0.5, "min_shared_options": 2}, "sha256": {...}}`;
exit 1 if any overlap is non-zero.

Rationale retriever pairs `data/rationale_retriever_{train,val}.jsonl` (build_medical_datasets.py, from
MedMCQA **train** rows that survive 04 §2.2, split 90/10 by near-duplicate group with salt
`"harness-lm-rationale"`, 04 §2.7): same four keys, `positive` = capped cleaned explanation, `negatives` =
capped cleaned explanations of other rows **of the same split** (seeded).

## 3. Knowledge corpora (registry `harness_lm.corpora`)

| Key | Documents | Default? |
|---|---|---|
| `medqa-memory` | `build_case_memory(train)` — "Clinical case: … / Correct answer: …" (≈10.2k passages) | **yes, every surface** |
| `medqa-memory-demo` | `build_case_memory(hash_split(val, 0.5)[0])` (≈636); evaluation questions only from the other half | automatic fallback when train.jsonl is missing (warning + download command) |
| `med-knowledge` | rows of `data/med_knowledge/corpus.jsonl` rendered by `KnowledgePassage.passage()` | explicit |
| `demo` | `data.DEMO_DOCUMENTS` (8 ML/edge sentences) | explicit only (and unit tests) |
| custom | `.txt` file → `data.parse_custom_corpus` | explicit |

The answer-bearing case-memory format exists **only** in `data.case_memory_passage`.

### 3.1 `data/med_knowledge/corpus.jsonl` (exact keys)
```json
{"id": "mmq-<medmcqa id>" | "pqa-<pubid>" | "card-<nn>", "source": "medmcqa_train" | "pubmedqa_artificial" |
 "reference_card", "subject": "Pharmacology" | "" , "text": "<cleaned passage text>"}
```
Sorted by `id`; ids unique; `text` non-empty, ≤ 4000 characters (word-boundary truncation), no line breaks.

### 3.2 `data/med_knowledge/build_manifest.json` (committed)
```json
{"schema": "harness-lm.knowledge-build.v1", "created_utc": "...", "seed": 42, "code_version": "<git sha|null>",
 "sources": {"medmcqa_train": {"repo": "openlifescienceai/medmcqa", "file": "data/train-00000-of-00001.parquet",
                               "revision": "<resolved commit sha>", "sha256": "<parquet sha256>", "rows": n},
             "medmcqa_validation": {...}, "pubmedqa_artificial": {...}, "pubmedqa_labeled": {...},
             "medqa_val": {"path": "data/medqa_raw/val.jsonl", "sha256": "...", "rows": 1272}, "medqa_test": {...}},
 "eval_sets": ["medmcqa_validation", "medqa_val", "medqa_test", "pubmedqa_labeled"],
 "near_dup_rule": {"ngram": 8, "threshold": 0.5, "stem_jaccard": 0.5, "min_shared_options": 2,
                   "short_stem_words": 8, "rules": ["q1", "q2", "q3", "p1", "p2"]},
 "counts": {"corpus": {"medmcqa_train": n, "pubmedqa_artificial": n, "reference_card": n, "total": n},
            "sft": {"train": n, "val": n, "test": n}, "rationale_pairs": {"train": n, "val": n},
            "medmcqa": {"train": n, "validation": n}, "near_dup_groups_merged": n,
            "explanations_capped": n, "sft_context_pool": {"train": n, "val": n, "test": n}},
 "removed": {"invalid_rows": n, "short_explanation": n, "exact_duplicates": n,
             "exact_eval_overlap": {"medmcqa_validation": n, "medqa_val": n, "medqa_test": n, "pubmedqa_labeled": n},
             "question_near_dup_eval_overlap": {"medmcqa_validation": n, "medqa_val": n, "medqa_test": n,
                                                "pubmedqa_labeled": n},
             "passage_near_dup_eval_overlap": {"...": n}, "pubmedqa_labeled_pubids": n,
             "examples": [{"id": "...", "eval_set": "...", "eval_index": n, "rule": "q3", "score": 1.0}]},
 "final_leakage_hits": 0,
 "outputs": {"data/med_knowledge/corpus.jsonl": {"sha256": "...", "rows": n}, "...": {...}}}
```
`examples` holds at most 20 removed items. Two runs with the same inputs and seed produce byte-identical
output files and identical `outputs` hashes (only `created_utc` differs).

### 3.3 `data/medmcqa/{train,validation}.jsonl`
MedQA-row schema (§1) with 4 options A–D plus `"id"` and `"subject"`; `meta_info` = subject; `explanation`
(raw) kept only in train rows. Only `choice_type == "single"` rows with 4 distinct non-empty options.

## 4. SFT JSONL (`data/sft/medmcqa_rationale_{train,val,test}.jsonl`, exact keys)

```json
{"id": "mmq-<id>", "qkey": "<question_key>", "group": "<min qkey of its near-duplicate group>",
 "split": "train" | "val" | "test",
 "prompt_prefix": "<|im_start|>system\n...<|im_end|>\n<|im_start|>user\n",
 "context_passages": ["<neutralised passage 1>", "..."], "context_ids": ["mmq-..", "pqa-.."],
 "prompt_suffix": "Question: ...\nOptions:\nA. ...\n...<|im_end|>\n<|im_start|>assistant\n",
 "prompt": "<prompt_prefix + prompts.render_context_block(context_passages) + prompt_suffix>",
 "target": "<capped cleaned explanation>\nFinal Answer: C", "answer_idx": "C",
 "question": "...", "options": [{"key": "A", "value": "..."}, ...]}
```
`prompt` equals `prompts.build_mcq_prompt(question, options, context_passages, template="chatml",
style="rationale")` and is what inference sends for the same passages. `target` carries no end token; the
trainer appends `<|im_end|>` and labels it (02 §6). The explanation is capped at `SFT_TARGET_MAX_WORDS` (150)
words at build time (counted in `counts.explanations_capped`); the trainer caps again to
`SFT_TARGET_MAX_TOKENS` (240) tokens with the real tokenizer, so a target always fits inside the inference
`mcq_max_tokens` (256) and ends with the "Final Answer" line + `<|im_end|>`.
Splits: near-duplicate groups (04 §2.7) split 90/5/5 (`split_groups`, salt `"harness-lm-sft"`). Context:
BM25 top-k (`--sft-context-k`) over the split's allowed pool (04 §2.7 step 3), never the row's own passage nor
a passage containing ≥ 0.5 of its target's 8-grams. `val` selects checkpoints, `test` is reported once.

## 5. FAISS index folder (`outputs/harness_lm/faiss_index_<name>/`)

`index.faiss` (bytes of `faiss.serialize_index`) + `metadata.json`:
```json
{"format_version": 2, "index_type": "hnsw", "metric": "inner_product_unit_vectors", "dim": 384,
 "hnsw_m": 32, "ef_construction": 200, "ef_search": 64, "model_signature": "<sha16>:<sha16>:L256",
 "corpus_hash": "<sha256>", "index_sha256": "<sha256 of index.faiss bytes>", "num_documents": 8,
 "documents": ["...", "..."]}
```
Loading a folder with a different `format_version`, a checksum mismatch or `ntotal != num_documents`
raises `ValueError`; `load_or_build` logs it and rebuilds. `<name>` = `ui.index_name(corpus_key, encoder_key,
index_type)`; custom corpora use `corpus_key = "custom-<corpus_cache_key[:12]>"`; evaluation corpora filtered
for near-duplicates use `"<key>-nd<sha8 of removed indices>"` when anything was removed.

## 6. Results files (`results/*.json`, written by `evaluation.write_results`)

Common envelope:
```json
{"schema": "harness-lm.results.v1", "created_utc": "2026-12-14T12:00:00Z",
 "provenance": {"command": "...", "git_commit": "<sha or null>", "python": "3.12.10", "platform": "...",
                "encoder": {"key": "medqa_ft", "onnx_sha256": "<16>", "max_length": 256},
                "generator": {"model": "phi-2.Q4_K_M.gguf", "model_id": "phi2", "gguf_sha256": "<16>",
                              "template": "phi2", "n_ctx": 2048, "n_threads": 8, "seed": 42},
                "packages": {"onnxruntime": "...", "faiss": "...", "llama_cpp": "..."}},
 "...": "payload"}
```
`provenance.generator` is a dict keyed by model id when several models are evaluated (clinical eval).
Per-question `predictions` are written to a sibling `*.predictions.jsonl` (rows carry `"config"`), never into
the summary.

`results/medqa_rag_eval.json` payload:
```json
{"eval_split": "test", "corpus_split": "train", "n": 1273, "seed": 42, "limit": null,
 "leakage_check": {"corpus_questions": 10178, "corpus_documents": 10178, "eval_questions": 1273, "overlap": 0,
                   "question_level": true, "near_dup_questions_removed": 0, "near_duplicates_removed": 0,
                   "near_dup_rule": {"ngram": 8, "threshold": 0.5, "stem_jaccard": 0.5, "min_shared_options": 2}},
 "chance_accuracy": 0.2, "majority_letter": {"letter": "B", "accuracy": 0.0},
 "closed_book": {"n": 1273, "accuracy": 0.0, "ci95": [0.0, 0.0], "parse_failures": 0,
                 "parse_failure_rate": 0.0, "letters": "ABCDE", "context_overflows": 0,
                 "latency_ms": {"n":0,"mean":0,"p50":0,"p95":0,"max":0}},
 "configs": {"hybrid_top3": {"top_k": 3, "mode": "hybrid", "use_reranker": false, "...": "same fields",
             "gold_in_context_rate": 0.0, "query_truncated": 0, "mean_passages_in_prompt": 3.0,
             "passages_dropped_total": 0}},
 "paired_vs_closed_book": {"hybrid_top3": {"b_only": 0, "a_only": 0, "p_value": 1.0, "p_value_holm": 1.0}}}
```
`medqa_rag_eval.json` adds `"encoder_trained_on_eval_split": bool` when `eval_split` is `val`.

`results/clinical_rag_eval.json` payload (eval_clinical_rag.py):
```json
{"dataset": "medmcqa", "eval_split": "validation", "n": 500, "seed": 42, "limit": 500, "letters": "ABCD",
 "population": {"validation_rows": 4183, "eligible_single_4opt": n},
 "chance_accuracy": 0.25, "majority_letter": {"letter": "A", "accuracy": 0.0},
 "configs": {"phi2_closed": {"model": "phi2", "template": "phi2", "mcq_style": "letter", "mcq_max_tokens": 16,
                             "corpus": null, "encoder": null, "use_reranker": false, "top_k": 0,
                             "n": 500, "accuracy": 0.0, "ci95": [0.0, 0.0], "parse_failures": 0,
                             "parse_failure_rate": 0.0, "context_overflows": 0, "letters": "ABCD",
                             "latency_ms": {...}},
             "phi2_med_knowledge": {"...": "same", "corpus": "med-knowledge", "encoder": "medqa_ft", "top_k": 3,
                                    "leakage_check": {...}, "gold_in_context_rate": 0.0, "query_truncated": 0,
                                    "mean_passages_in_prompt": 3.0, "passages_dropped_total": 0},
             "qwen_med_closed": {"skipped": "model qwen_med not installed (models/llms/...)"}},
 "comparisons": [{"a": "phi2_med_knowledge", "b": "phi2_closed", "factor": "retrieval",
                  "factor_detail": "closed-book -> med-knowledge top-3 (phi2, template phi2, letter, 16)",
                  "mcnemar": {"b_only": 0, "a_only": 0, "p_value": 1.0}, "p_value_holm": 1.0}],
 "knowledge_build": {"manifest_sha256": "<sha of build_manifest.json>", "corpus_rows": n}}
```
`gold_in_context_rate` for MedMCQA = share of questions whose gold option text (whole-word, casefold) occurs
in a retrieved passage — descriptive only, never used for scoring.

`results/retriever_eval.json` payload (unchanged): `{"split": "test", "candidate_pool": n,
"candidate_pool_sources": ["train","val","test"], "encoders": {"<name>": {"mrr_at_10", "recall_at_10",
"option_accuracy", "n", "trained_on_eval_split": bool}}}`; `provenance.encoder` is a list.
`results/pubmedqa_rag_eval.json` payload: `{"dataset", "evaluation_type": "reading-comprehension
(oracle-context pool)", "corpus_documents", "corpus_fields": ["contexts"], "n", "seed", "limit",
"retrieval": {"mode", "top_k", "index_type", "hit_at_k", "hit_ci95"}, "majority_baseline": {"label",
"accuracy"}, "generation": <evaluate_mcq result> | null}`.
`results/confidence_calibration.json` payload (calibrate_confidence.py, one entry per run key):
`{"<encoder>/<corpus>": {"encoder", "corpus", "calibration_index_documents", "off_domain": {"n", "confident"},
"in_domain": {"source": "medqa_train_holdout" | "medmcqa_rationale_val", "n", "confident", "rate", "ci95"},
"chosen": {"min_semantic", "min_bm25", "min_coverage"}, "defaults_result": {"off_domain_confident",
"in_domain_rate"}}}` (merged into the existing file; other keys kept).
`outputs/artifact_sizes.json`: `{"<variant>": {"fp32_mb", "int8_mb", "reduction_pct", "quantization"}}`,
variant keys `distilled` | `medqa` | `rationale` (MB = 1e6 bytes).
`results/latency.json` payload: `{"corpus", "num_docs", "warmup": 5, "repeats": 50, "threads": {...},
"models": {"<name>": {"p50_ms", "p95_ms", "mean_ms"}}}`.

## 7. Training metrics

`outputs/harness_lm/training_metrics.json` (distill.py, unchanged):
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
`outputs/harness_lm/best_metrics.json`: `{"best_phase", "best_epoch", "best_dev_mrr_at_10"}`.

`outputs/medqa_training_metrics.json` (finetune_medqa.py, MedQA variant): `{"schema": "harness-lm.medqa-ft.v2",
"variant": "medqa", "base_model", "loss", "max_length", "epochs", "max_steps": null, "effective_batch_size",
"train_file", "val_file", "retriever_split": {"train": n, "val": n}, "candidate_pool": n,
"pre_finetune": {"val": {...}, "test": {...}}, "best": {"step", "val": {"mrr_at_10","recall_at_10",
"option_accuracy"}}, "test_fp32": {...}, "test_int8_onnx": {...}, "artifacts": {...}, "plot_path": "..."}`.
Rationale variant (`outputs/rationale_training_metrics.json`): same schema with `"variant": "rationale"`,
`"test_fp32": null`, `"test_int8_onnx": null`, `"test_note": "selection-only; quality is measured by
eval_clinical_rag.py with --encoder rationale_ft"`.

`outputs/qwen_med_qlora/qlora_metrics.json` (finetune_qwen_qlora.py):
```json
{"schema": "harness-lm.qlora.v1", "synthetic": false, "base_model": "Qwen/Qwen2.5-1.5B-Instruct",
 "base_model_sha": "<hf revision or dir hash>", "template": "chatml", "style": "rationale",
 "data": {"train_file": "...", "val_file": "...", "test_file": "...", "build_manifest_sha256": "...",
          "rows": {"train": n, "val": n, "test": n},
          "stats": {"train": {"rows_in","duplicates_removed","context_truncated","target_truncated","dropped_too_long",
                              "rows_out"},
                    "val": {...}, "test": {...}}},
 "config": {"max_length": 1024, "batch_size": 4, "grad_accum": 4, "epochs": 1, "max_steps": null, "lr": 2e-4,
            "lora": {"r": 16, "alpha": 32, "dropout": 0.05, "target_modules": ["q_proj","k_proj","v_proj","o_proj",
            "gate_proj","up_proj","down_proj"]}, "load_in_4bit": true, "precision": "bf16" | "fp16+gradscaler" |
            "fp32", "grad_ckpt": true, "seed": 42},
 "history": [{"step": 200, "train_loss": 0.0, "val_loss": 0.0}],
 "best": {"step": 400, "val_loss": 0.0},
 "test": {"loss": 0.0, "mcq": {"n": n, "accuracy": 0.0, "ci95": [0, 0], "parse_failures": n,
          "parse_failure_rate": 0.0, "letters": "ABCD"}},
 "artifacts": {"adapter_dir": "outputs/qwen_med_qlora/adapter", "merged_dir": "outputs/qwen_med_qlora/merged"},
 "train_seconds": 0.0}
```
`test` is computed once, after restoring the best (lowest `val_loss`) adapter; `test.mcq` uses greedy HF
generation (stop at `<|im_end|>`, `max_new_tokens` 256) with the same prompt and
`generation.parse_option_letter(letters="ABCD", style="rationale")`; it is labelled "SFT test (MedMCQA train
hold-out)".

## 8. Asset manifest (`models/manifest.json`, exact keys)

```json
{"schema": "harness-lm.manifest.v1", "created_utc": "2026-12-15T10:00:00Z",
 "entries": [{"asset_id": "encoder:medqa_ft:onnx", "kind": "encoder_onnx",
              "path": "outputs/medqa_student_quantized.onnx", "sha256": "<64 hex>", "size_bytes": 22877618},
             {"asset_id": "encoder:medqa_ft:tokenizer", "kind": "tokenizer",
              "path": "outputs/medqa_student_hf/tokenizer.json", "sha256": "...", "size_bytes": 0},
             {"asset_id": "llm:phi2", "kind": "gguf", "path": "models/phi-2.Q4_K_M.gguf", "sha256": "...",
              "size_bytes": 1789239136},
             {"asset_id": "reranker:config.json", "kind": "reranker_file",
              "path": "models/cross-encoder-ms-marco-MiniLM-L-6-v2/config.json", "sha256": "...", "size_bytes": 0},
             {"asset_id": "corpus:med-knowledge", "kind": "corpus", "path": "data/med_knowledge/corpus.jsonl", "...": ""}]}
```
`asset_id` patterns: `encoder:<key>:onnx`, `encoder:<key>:tokenizer`, `llm:<model_id>`,
`reranker:<relative file path inside the dir>`, `corpus:<key>` (`corpus:medqa-memory` =
`data/medqa_raw/train.jsonl`, `corpus:med-knowledge` = `data/med_knowledge/corpus.jsonl`; only with
`--include-corpora`). Paths relative POSIX, unique; entries sorted by path. FAISS caches are not listed (they
carry their own checksum, §5). A pinned asset's `sha256` equals `config.PINNED_SHA256`. The manifest is an
integrity record since bundling, not a signature (04 §8).

## 9. Edge config (`config/edge_config.yaml`, committed)

Schema = 02 §8. The committed file states every value explicitly and equals `default_edge_config_yaml()` except
for the `retriever.confidence` mapping (calibrated values, see below):
`version: 2`; `retriever.default_corpus: medqa-memory`; `retriever.default_encoder: medqa_ft`;
encoders `medqa_ft` (`outputs/medqa_student_quantized.onnx`, `outputs/medqa_student_hf`), `distilled`
(`outputs/harness_lm/student_onnx/student_encoder_quantized.onnx`, `outputs/harness_lm/student_hf`),
`rationale_ft` (optional); `llm.default_model: phi2`, `llm.compact_model: tinyllama`; models
`phi2` (`models/phi-2.Q4_K_M.gguf`, template phi2, n_ctx 2048, n_layers 32, min_free_ram_mb 2600,
mcq_style letter, mcq_max_tokens 16, optional false), `qwen_med` (`models/llms/qwen2.5-1.5b-med-qlora.Q4_K_M.gguf`,
chatml, n_ctx 2048, n_layers 28, min_free_ram_mb 1600, mcq_style rationale, mcq_max_tokens 256),
`tinyllama` (`models/llms/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf`, zephyr, n_ctx 2048, n_layers 22,
min_free_ram_mb 1000, letter, 16); all `max_gpu_layers: 0`; `api.host: 127.0.0.1`, `port: 8000`;
`retriever.confidence`: one entry per calibrated pair, at least `medqa_ft/medqa-memory` and
`medqa_ft/medqa-memory-demo`, copied from `results/confidence_calibration.json` (04 §4.1; until the first
calibration run the mapping is empty and surfaces warn "uncalibrated").

## 10. API payloads

Pydantic models of 02 §13 serialised with `model_dump(mode="json")`. Error bodies are exactly
`{"code": "...", "message": "...", "component": "...", "recoverable": bool, "details": {...}}`.
SSE frames: 02 §18.

## 11. Historical files

The pre-fix files (`outputs/harness_lm/*.json` schema v1 copies, `results/medqa_top10_eval.json`) live in
`results/historical/` with a README explaining why they are invalid. The antigravity branch's
`results/clinical_improvement_eval.json` (if ever restored) is historical for the reasons in 04 §10 and is not
cited anywhere.
