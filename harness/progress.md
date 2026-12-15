# Harness Progress — Session Handoff

Read this first in every session; update it last. Source of truth for *what is done* is `harness/features.json`
(machine-checked). This file carries the human-readable handoff: what is active, what is stuck, what is next.

<!-- AUTO:BEGIN (maintained by `python harness/hooks/dispatch.py sync-progress`; do not edit by hand) -->
**Passing features: 74 / 85**  (synced 2026-12-14 18:02Z)

| Area | Passing | Total |
|---|---|---|
| tooling | 6 | 6 |
| config | 3 | 3 |
| data | 8 | 8 |
| retrieval | 7 | 7 |
| encoder | 5 | 5 |
| generation | 5 | 5 |
| pipeline | 7 | 7 |
| eval | 7 | 7 |
| training | 10 | 10 |
| cli | 7 | 7 |
| app | 5 | 5 |
| docs | 4 | 4 |
| local-model | 0 | 6 |
| gpu | 0 | 5 |

**Next unpassed feature:** `LLM-001` (local-model) - Phi-2 GGUF loads through LlamaCppGenerator and greedy generation is identical across two calls. (model)

`python -m pytest tests/test_local_model.py -q --no-skips -k LLM_001`
<!-- AUTO:END -->

## Active area
**Area:** `local-model`

## Done this session (2026-12-14)
- Harness created: `CLAUDE.md`, `context/01-04`, `harness/` (features, hooks + `run.sh`, quality gate,
  verify_local, run_features, doc_claims), `.claude/settings.json`, `tests/conftest.py`.
- Whole codebase rebuilt to the contracts (13 build agents), then audited by 4 adversarial reviewers with
  verifiers; all 16 confirmed findings fixed with tests (llama DLL load failure -> retrieval-only, prompt scaffold
  budget, stale predictions file, contamination flag `encoder_trained_on_eval_split`, full candidate pool,
  download overlap vs on-disk splits, UTF-8 CLI output, partial reranker folder, app pre-fix plot, quantize
  sizes guard, torch>=2.6 / cu126 / cu128 Blackwell, `--prefer-binary`, hooks interpreter, `--debug` before a
  bare question, qrels false-negative mask in distill MNRL).
- 74/85 features pass (every non-hardware feature; `python harness/run_features.py` -> 74/74 PASS).
  Full `bash harness/quality_gate.sh` (incl. network tests) PASS.
- Real measurement: `results/retriever_eval.json` (official test, n=1273, pool 10080).
- Docs rewritten (README, docs/COMMANDS.md, explainers); pre-fix numbers moved/copied to `results/historical/`.

## Not done / next
- LLM-001..006 (`model`): all 7 Phi-2 tests passed earlier in this session (incl. LLM-001 after the KV-cache
  `reset()` fix), but the final re-run after the last generation/pipeline edits was stopped by the human, so
  `passes` stays false. Next: `python harness/run_features.py local-model`, then flip.
- `results/medqa_rag_eval.json` does not exist: the 200-question test-split run was stopped before it wrote.
  Run `harness-lm eval-medqa --eval-split test --corpus-split train [--limit 200]` and fill the README table
  between the MEDQA_RAG_TABLE markers (only numbers present in the JSON; DOC-002 checks this).
- GPU-001..005: on the CUDA machine, README "Testing on your machine" step 6 (retrain, regenerate both evals).
- `COMMANDS.pdf` (repo root) is stale and superseded by `docs/COMMANDS.md`; the human decides whether to delete.

## Blockers
(none)

## Open questions for the human
- The committed encoders come from the pre-fix scripts (MedQA student saw ~90% of official val). Retraining
  (GPU-003..005) is needed before the README can report numbers for a leakage-free retriever.

## Decisions log
- Python 3.12 venv (`py -3.12 -m venv .venv`), not the machine-default 3.14.
- MedQA is downloaded from the `bigbio/med_qa` parquet files on `main` (no loading script; works with
  `datasets` 4+/5+ or without `datasets` at all).
- Phi-2 runs on CPU through the prebuilt llama-cpp-python CPU wheel; `model` tests run on any machine that
  has downloaded the GGUF — only `gpu` tests need the training machine.
- The INT8 ONNX session runs one row at a time (dynamic quantization uses one activation scale per tensor, so a
  padded multi-row run makes embeddings depend on batch-mates); `batch_size` is only the tokenization chunk.
- `LlamaCppGenerator.generate` calls `reset()` before each completion (llama-cpp-python reuses the KV cache of a
  shared prefix, which made greedy output depend on call order).
- Parser: cue words case-insensitive, option letter must be a capital A–E (context/04 §5).
- torch>=2.6 everywhere (transformers 5.x disables torch<2.6); GPU index default cu126, cu128 for Blackwell.

## Gotchas
- Always run tests with the venv: `.venv/Scripts/python.exe -m pytest ...` (Git Bash `python` may be 3.14).
- From Python, `subprocess` `bash` can resolve to the WSL launcher; use `dispatch.find_bash()`.
- Windows consoles/pipes are cp1252: the CLI reconfigures stdout/stderr to UTF-8 (`errors="replace"`).
- ORT `quant_pre_process` writes temp files into the CWD on failure; `quantize_onnx_int8` runs it in a temp dir.
- `*.sh` must stay LF (`.gitattributes`), or the hooks / quality gate break on Windows checkouts.

## Versions (dev machine, Python 3.12.10, CPU only)
numpy 2.5.5, faiss-cpu 1.16.1, onnxruntime 1.32.0, onnx 1.23.2, tokenizers 0.23.3, torch 2.15.0+cpu,
transformers 5.27.1, sentence-transformers 6.3.0, llama-cpp-python 0.3.38 (CPU wheel), streamlit 1.68.0,
datasets 5.2.0, pytest 9.2.0, ruff 0.17.7.
