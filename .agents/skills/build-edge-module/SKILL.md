---
name: build-edge-module
description: >-
  Implement or fix one HARNESS-LM feature from harness/features.json following CLAUDE.md and context/01-04.
  Use when implementing or fixing any feature.
---

# Build one feature (pointer to the single harness)

1. Read `CLAUDE.md`, `harness/progress.md`, and the `context/` sections for the feature's area.
2. Pick the first unpassed feature of the active area (`python harness/hooks/dispatch.py status`).
3. Implement exactly the contract in `context/02-api-contracts.md` / `03-data-models.md` / `04-domain-rules.md`;
   reuse existing modules; write tests named `test_<ID_underscored>_*`.
4. Run the feature's `test_cmd` (pytest with `--no-skips`), `python harness/hooks/dispatch.py check-boundaries`
   and `bash harness/quality_gate.sh <area> --quick`.
5. Only after its `test_cmd` exits 0 in this session: flip `passes`, run
   `python harness/hooks/dispatch.py sync-progress`, update `harness/progress.md`.
