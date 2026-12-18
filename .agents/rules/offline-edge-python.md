---
trigger: glob
globs: "*.py"
---

# HARNESS-LM Python rules (pointer)

The authoritative rules are in `CLAUDE.md` and `context/04-domain-rules.md` (boundary rules B1–B8, offline,
leakage, citation, generation and reporting rules). Summary only — if anything here seems to differ, the
context files win:

- Paths and defaults come from `harness_lm.config` (B2); runtime config from `config/edge_config.yaml` via
  `harness_lm.offline_asset_manager.load_edge_config`.
- Runtime entry points call `harness_lm.offline.apply_offline_env()` before heavy imports; runtime Hugging Face
  loads pass `local_files_only=True` (B8); no network clients or remote URLs in runtime code (B7).
- Heavy dependencies are imported lazily (B1); `fastapi`/`uvicorn`/`starlette` only in `harness_lm/local_api/app.py`.
- Edit only the files your area owns (`AREAS` in `harness/hooks/dispatch.py`, context/01 §11).
- Library modules log, never print (B3). Errors are `harness_lm.errors.HarnessError` subclasses; the API maps
  them to `contracts.EdgeError` bodies.
- Reuse the single implementations (encoder, llama.cpp engine, prompt builder, retrieval/packing paths, MCQ
  scorer, corpus registry) — never add a second one.
- Tests: pytest, named after the feature id (`test_<ID_underscored>_*`), run with `--no-skips`.
