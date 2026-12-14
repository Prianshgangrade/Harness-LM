# Harness Progress — Session Handoff

Read this first in every session; update it last. Source of truth for *what is done* is `harness/features.json`
(machine-checked). This file carries the human-readable handoff: what is active, what is stuck, what is next.

<!-- AUTO:BEGIN (maintained by `python harness/hooks/dispatch.py sync-progress`; do not edit by hand) -->
<!-- AUTO:END -->

## Active area
**Area:** `tooling`

## Done this session
- Harness created: `CLAUDE.md`, `context/01-04`, `harness/` (features, hooks, quality gate, verify_local,
  doc_claims), `.claude/settings.json`, `tests/conftest.py` (`--no-skips`, fakes, tiny BERT fixture).
- Audit of the pre-harness code (93 verified findings) folded into `context/04` rules and the feature list.

## Blockers
(none)

## Open questions for the human
- The committed MedQA student (`outputs/medqa_student_quantized.onnx`) was trained by the leaky pre-fix
  pipeline. Retraining (GPU-003..005) is needed before MedQA numbers can be published.

## Decisions log
- Python 3.12 venv (`py -3.12 -m venv .venv`), not the machine-default 3.14.
- MedQA is downloaded from the `bigbio/med_qa` parquet files on `main` (no loading script; works with
  `datasets` 4+/5+ or without `datasets` at all).
- Phi-2 runs on CPU through the prebuilt llama-cpp-python CPU wheel; `model` tests run on any machine that
  has downloaded the GGUF — only `gpu` tests need the training machine.

## Gotchas
- Always run tests with the venv: `.venv/Scripts/python.exe -m pytest ...` (Git Bash `python` may be 3.14).
- From Python, `subprocess` `bash` can resolve to the WSL launcher; use `dispatch.find_bash()`.

## Versions (dev machine, Python 3.12.10, CPU only)
numpy 2.5.5, faiss-cpu 1.16.1, onnxruntime 1.32.0, onnx 1.23.2, tokenizers 0.23.3, torch 2.15.0+cpu,
transformers 5.27.1, sentence-transformers 6.3.0, llama-cpp-python 0.3.38 (CPU wheel), streamlit 1.68.0,
datasets 5.2.0, pytest 9.2.0, ruff 0.17.7.
