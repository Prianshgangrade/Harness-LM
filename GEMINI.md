# HARNESS-LM — pointer for Gemini / Antigravity agents

This repository has ONE harness. Before any work, read and follow:

1. `CLAUDE.md` — the operating manual (working protocol, build order, non-negotiable rules, harness rules).
2. `context/01-architecture.md`, `context/02-api-contracts.md`, `context/03-data-models.md`,
   `context/04-domain-rules.md` — ground truth for modules, signatures, schemas and rules.
3. `harness/features.json` + `harness/progress.md` — what is done and what is next.

Same rules as `CLAUDE.md`, in particular: build order and file ownership of `context/01-architecture.md` §11
(phase 0 by one agent first; edit only your area's files); one area at a time; flip `passes` only after the feature's
`test_cmd` exits 0 in your session; never edit `context/` or feature text to match code; never evaluate on
data used for training/selection/corpora (exact or near-duplicate); never rewrite model output; quote only
numbers from committed result JSON produced by the current code.

Checks: `python harness/hooks/dispatch.py check-features`, `python harness/hooks/dispatch.py check-boundaries`,
`bash harness/quality_gate.sh <area> --quick`, `python harness/run_features.py <area>`.
