# Harness Progress — Session Handoff

Read this first in every session; update it last. Source of truth for *what is done* is `harness/features.json`
(machine-checked). This file carries the human-readable handoff: what is active, what is stuck, what is next.

<!-- AUTO:BEGIN (maintained by `python harness/hooks/dispatch.py sync-progress`; do not edit by hand) -->
**Passing features: 166 / 175**  (synced 2026-12-18 18:41Z)

| Area | Passing | Total |
|---|---|---|
| tooling | 5 | 5 |
| config | 4 | 4 |
| offline | 2 | 2 |
| data | 9 | 9 |
| generation | 8 | 8 |
| retrieval | 7 | 7 |
| encoder | 7 | 7 |
| engine | 6 | 6 |
| assets | 7 | 7 |
| knowledge | 10 | 10 |
| pipeline | 9 | 9 |
| hybrid | 8 | 8 |
| orchestrator | 6 | 6 |
| eval | 8 | 8 |
| clinical-eval | 4 | 4 |
| training | 11 | 11 |
| qlora | 5 | 5 |
| api | 4 | 4 |
| cli | 11 | 12 |
| app | 7 | 7 |
| docs | 5 | 5 |
| integration | 13 | 13 |
| local-model | 10 | 10 |
| gpu | 0 | 8 |

**Next unpassed feature:** `CLI-012` (cli) - Pinned hashes (marker network): every config.PINNED_SHA256 entry equals the SHA-256 that Hugging Face reports for that file (LFS/file metadata via huggingface_hub, no full download), and the Phi-2 entry equals 324356668fa5ba9f4135de348447bb2bbe2467eaa1b8fcfb53719de62fbd2499.

`python -m pytest tests/test_cli.py -q --no-skips -k CLI_012`
<!-- AUTO:END -->

## Active area
**Area:** `local-model` verified (`10/10`); remaining work is network (`CLI-012`) and GPU training/eval (`GPU-001`..`GPU-008`).

## Done this session (2026-12-18) — completed takeover & verification (166 / 175)
- Resumed after Claude hit its usage limit at `orchestrator`/`clinical-eval`/`api`/`app` (`23:14` local).
- Fixed remaining gaps across implemented areas:
  - `knowledge`: cleaned docstrings in `scripts/eval_pubmedqa.py` failing `KNW-003`; full `tests/test_knowledge.py` (`58/58`) passing.
  - `app`: removed banned docstring word in `app.py` failing `APP-004`, placed `offline.apply_offline_env()` + `offline.maybe_enable_socket_guard()` before `import streamlit` (`OFL-003`), adjusted `tests/test_app.py` banned-name check for `TOL-007`.
  - `cli`: updated `src/harness_lm/cli.py` (`ask`, `index`, `eval-medqa`, `info --json`, `serve`), `scripts/download_model.py` (`--tinyllama`, `--reranker`, `config.PINNED_SHA256` verification + delete on mismatch), `rag_pipeline.py`, and `tests/test_cli.py` (`CLI-001`..`CLI-011` pass; `CLI-012` marked `network`).
  - `docs`: updated `README.md`, `docs/COMMANDS.md`, `docs/document_2_interview_masterclass.md`, and `tests/test_docs.py` (`DOC-001`..`DOC-005` pass `5/5`).
  - `integration`: removed the 6 deprecated files (`src/harness_lm/api.py`, `src/harness_lm/orchestrator.py`, `src/harness_lm/dashboard_client.py`, `scripts/run_offline.{sh,ps1}`, `tests/test_dashboard.py`), centralized `llama_cpp` GPU probe in `edge_llm_engine.supports_gpu_offload()` and confidence checking in `RAGPipeline.check_confidence()` (`INT-002`), skipped absent optional `rationale_ft` in `harness/verify_local.py` (`TOL-006`), added `test_AST_005`, populated fake reranker files in `test_OFL_004`, and wrote `tests/test_integration.py` (`INT-001`..`INT-002`); all `13/13` integration checks pass.
  - `local-model`: updated `tests/test_local_model.py` for `LLM-004`, `LLM-005`, `LLM-006`, and added `LLM-007`..`LLM-009`; verified `LLM-001`..`LLM-010` (`10/10`) with real Phi-2 GGUF (`offline-generate` `25.5 tok/s`).
- Ran `bash harness/quality_gate.sh all --quick` after final edits -> `RESULT: PASS`.

## Not done / next (requires network or GPU machine)
- **`CLI-012` (`network`):** run `python -m pytest tests/test_cli.py -q --no-skips -k CLI_012` with internet access to verify Hugging Face metadata hashes against `config.PINNED_SHA256`.
- **`GPU-001`..`GPU-008` (`gpu`):** on the GPU machine, run `python scripts/check_gpu.py`, `python harness/verify_local.py gpu`, `scripts/distill.py --device cuda`, `scripts/build_medical_datasets.py`, `scripts/preprocess_medqa.py`, `scripts/finetune_medqa.py --variant medqa` and `--variant rationale`, `scripts/finetune_qwen_qlora.py`, `scripts/export_qwen_gguf.py` (`LLAMA_CPP_TAG = b4600`), `scripts/eval_clinical_rag.py`, and `harness-lm eval-medqa --eval-split test`.

## Blockers
- None on the CPU/dev machine (`fastapi`, `uvicorn`, `httpx`, `peft`, `accelerate`, `llama-cpp-python`, `onnxruntime`, `faiss`, `streamlit` all installed in `.venv`); `bitsandbytes` / CUDA PyTorch + network access are required only for `CLI-012` and `GPU-001`..`GPU-008`.

## Versions (`.venv` on dev machine, Windows Python 3.12.10)
- `llama-cpp-python` 0.3.38 | `LLAMA_CPP_TAG` `b4600`
- `fastapi` 0.168.1 | `uvicorn` 0.57.0 | `httpx` 0.29.0 | `pydantic` 2.14.4
- `peft` 0.22.0 | `accelerate` 1.16.0 | `torch` 2.15.0+cpu
- `onnxruntime` 1.32.0 | `faiss-cpu` 1.16.1 | `streamlit` 1.68.0 | `pytest` 9.2.0
