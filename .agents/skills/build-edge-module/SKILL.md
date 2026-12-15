---
name: build-edge-module
description: >-
  Build, refactor, and offline-verify one HARNESS-LM edge module feature at a time
  against Pydantic v2 contracts, air-gapped socket guards, and 4 GB RAM/VRAM budgets.
  Use when implementing or fixing any feature in harness/features.json.
---

# Build Edge Module Loop

Execute this disciplined single-feature workflow whenever building or refactoring any HARNESS-LM component.

## 1. Pre-Flight Context Check (Required)
1. Read `GEMINI.md`, `.agents/rules/offline-edge-python.md`, `harness/features.json`, and `harness/progress.md`.
2. Select the **highest-priority pending (`"passes": false`) feature** from `harness/features.json` (do not batch multiple unrelated features together).
3. Read the target schemas, config keys, and file paths in `context/01-repo-audit.md`, `context/02-edge-architecture.md`, `context/03-module-contracts.md`, and `context/04-model-manifest.md`.

## 2. Inspect Before Editing
- Inspect existing modules and tests touching the selected feature before changing code.
- Preserve existing working contracts (weighted FAISS + BM25 RRF `lexical_weight=0.35`, `_TOKENIZER_LOCK`, `_llm_lock`, `llm.reset()`).

## 3. Implement Within Edge Invariants
- Enforce `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `HF_DATASETS_OFFLINE=1`, and `HF_HUB_DISABLE_TELEMETRY=1` before Hugging Face imports.
- Resolve paths strictly from `EdgeConfig` (`config/edge_config.yaml`) and verified `models/manifest.json` SHA-256 entries.
- Pass `local_files_only=True` if calling Hugging Face loaders, or load local `tokenizer.json` directly via `tokenizers.Tokenizer.from_file()` without pulling `torch`/`transformers`.
- Implement Pydantic v2 schemas from `context/03-module-contracts.md`, explicit `.close()` cleanup, and hardware RAM/VRAM guards (`n_ctx`, `n_gpu_layers`, `batch_size <= 32`).
- Wait for `.agents/hooks.json` `PostToolUse` syntax + AST checks after every Python edit and fix any flagged violations immediately.

## 4. Offline Verification Gate
1. Write or extend unit/integration tests for the feature using `harness/offline_guard.py` (`offline_guard_context()` / `offline_guard` fixture) to block all non-localhost sockets.
2. Run the feature's `test_cmd` with offline environment flags:
   - Use `.venv\Scripts\python.exe -m unittest ...` (and run `pytest` if installed in `.venv`).
   - Run `.venv\Scripts\python.exe -m py_compile ...` on modified files.
3. For integration features (`F07`, `F17`, `F20`, `F23`), run `.venv\Scripts\python.exe harness\verify_offline.py` and confirm zero `OfflineViolationError` faults and RAM/VRAM within bounds.

## 5. Ledger Handoff
- Mark `"passes": true` in `harness/features.json` **only after observed passing output after your final edit**.
- Update `harness/progress.md` with observed test counts, latency/RAM measurements, updated passing tally, blockers, and the next pending feature ID.
