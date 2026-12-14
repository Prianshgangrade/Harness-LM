# HARNESS-LM — Agent Operating Manual

Offline, CPU-first retrieval-augmented QA for medical questions, plus the training pipeline that produces
its retriever. A BGE-Large teacher is distilled into a MiniLM student (NFCorpus), fine-tuned on MedQA,
exported to ONNX and quantized to INT8 (~23 MB). At query time the INT8 encoder + FAISS/BM25 hybrid search
(RRF) + optional cross-encoder re-rank feed a retrieval-confidence gate and Phi-2 (4-bit GGUF via
llama-cpp-python). Surfaces: CLI (`harness-lm`, `rag_pipeline.py`), Streamlit dashboard (`app.py`),
evaluation scripts writing `results/*.json`.

**Design principle: measure honestly. Never evaluate on data used for training, selection or the knowledge
corpus; never report a number the current code did not produce; degrade to retrieval-only instead of
failing; every path and default comes from one config module.**

**`context/` is ground truth.** If code and context disagree, context wins. Never invent module names,
signatures, JSON fields, file paths or thresholds. If something is missing or contradictory, stop and ask,
or propose a context diff. Do not edit `context/` unless told to.

## Context map
| File | Authoritative for |
|---|---|
| `context/01-architecture.md` | module map + allowed imports, inference/training data flow, artifact paths (what is in git), env vars, platforms, resolved decisions D1–D11 |
| `context/02-api-contracts.md` | exact public signatures of every `harness_lm` module and the CLI |
| `context/03-data-models.md` | MedQA/retriever JSONL schemas, corpora, FAISS index folder, results JSON envelopes, training-metrics JSON |
| `context/04-domain-rules.md` | split policy + leakage guard, retrieval/RRF/BM25 rules, abstention rule, option-letter parsing, generation rules, boundary rules B1–B6, metric reporting rules |

Harness: `harness/` (`features.json`, `progress.md`, `verify_local.py`, `quality_gate.sh`, `run_features.py`,
`hooks/dispatch.py` + `hooks/run.sh` (picks the venv / python3 / python for the hooks), `doc_claims.json`),
`.claude/settings.json`, `tests/conftest.py`.

## Working protocol
1. Read `harness/features.json` and `harness/progress.md` before coding (the SessionStart hook prints status).
2. Work ONE area at a time, in build order (file order in `features.json`):
   `tooling → config → data → retrieval → encoder → generation → pipeline → eval → training → cli → app →
   docs → local-model → gpu`. Set `**Area:**` in `progress.md`.
3. A feature is done only when its `test_cmd` exits 0 **in this session**. Then flip `passes`, run
   `python harness/hooks/dispatch.py sync-progress`, update `harness/progress.md`.
4. Logic lives in **pure, unit-tested functions** (`data`, `prompts`, `vector_store`, `evaluation`, `ui`,
   loss/step math in `training`). Scripts, the CLI and `app.py` stay thin.
5. Never report work as complete on failing or skipped tests. Report failures with their output.
6. Keep it simple: exact contracts, simplest correct implementation, focused tests named after the feature
   id. Reuse existing code instead of duplicating it (one encoder, one exporter, one prompt builder).

## Repo layout
```
CLAUDE.md  README.md  pyproject.toml  requirements.txt  requirements-gpu.txt  app.py  rag_pipeline.py
context/  harness/  .claude/  docs/ (COMMANDS.md, explainers; docs/archive = untouched originals)
src/harness_lm/   config data vector_store onnx_utils prompts generation rerank pipeline evaluation
                  training ui cli
scripts/          download_model download_medqa preprocess_medqa distill finetune_medqa quantize_onnx
                  eval_retriever eval_pubmedqa search_compare check_gpu
tests/            conftest.py + test_<area>.py (test names carry the feature id: test_RET_002_*)
outputs/          committed INT8 students, tokenizers, metrics JSON (see context/01 §5)
data/medqa_raw/   val.jsonl committed; train/test downloaded by scripts/download_medqa.py
models/           Phi-2 GGUF + local cross-encoder (gitignored)
results/          evaluation JSON (committed); results/historical = pre-fix numbers, explained
```

## Stack standards
- **Python 3.10–3.12**, one root `.venv` (`py -3.12 -m venv .venv`; the machine default 3.14 is
  unsupported). `pip install -e ".[dev,rerank,llm,app,train]"`; llama-cpp-python CPU wheels come from
  `--extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu`.
- numpy, faiss-cpu, onnxruntime, tokenizers in the core; torch/transformers/sentence-transformers,
  llama-cpp-python, streamlit, datasets are optional extras imported lazily (rule B1).
- pytest (markers `network`, `model`, `gpu`; `--no-skips` in feature test_cmds), ruff (lint + format,
  line length 120).
- Package APIs move: confirm names against the installed version and **record versions in
  `progress.md` → Versions**.
- Unit tests never download anything and never need Phi-2 or a GPU unless marked. Fakes live in
  `tests/conftest.py` (`FakeEncoder`, `FakeGenerator`, `FakeReranker`, `tiny_bert_dir`).

## Non-negotiable rules
- **No leakage.** Official MedQA `val`/`test` never enter training, checkpoint selection, or a corpus scored
  against them; `data.assert_disjoint` runs before every scored evaluation and cannot be bypassed. Answer-
  bearing passages are built only by `data.case_memory_passage`.
- **Honest numbers.** README/docs quote only metrics present in committed JSON produced by the current code,
  with split, n and CI. Pre-fix numbers live in `results/historical/` with the reason they are invalid.
- **Deterministic evaluation.** MCQ generation greedy (`temperature=0.0`), fixed seed, seeded sampling.
  `temperature` is never passed to the `Llama(...)` constructor.
- **No context overflow.** Prompts are fitted to `n_ctx` with the generator's tokenizer.
- **Retrieval-only degradation.** Missing Phi-2 / llama_cpp / cross-encoder never disables retrieval.
- **Escape untrusted text.** Corpus text, user text and model output reach HTML only through `harness_lm.ui`.
- **Shipped artifacts are precious.** Never overwrite `outputs/` encoders or `data/medqa_raw/val.jsonl`
  except through the documented training/download scripts run by the human; smoke runs write to
  `outputs/*_synthetic/` or a temp `HARNESS_LM_ROOT`.

## Harness rules
- Only `features.json` `passes` may change (false → true) and only after `test_cmd` exits 0. Never add,
  delete, reword or reorder features, never edit `test_cmd`. Propose changes to the human.
  `python harness/hooks/dispatch.py check-features` enforces this against git HEAD.
- If a test fails, fix the code. Never weaken a test, add a skip, or edit `context/` to match code.
- Boundary rules B1–B6 (context/04 §7) are enforced by `python harness/hooks/dispatch.py check-boundaries`
  (also run by the quality gate and the post-edit hook).
- `gpu` features (and retraining) run on the human's GPU machine; `model` features need the Phi-2 GGUF.
  Training/download scripts and `pip install` need the human's approval (`.claude/settings.json` asks).
- Quality gate: `bash harness/quality_gate.sh [area] [--quick|--hardware]`; finish a session with it green.
- `python harness/run_features.py [area|ID ...] [--all]` runs the features' `test_cmd`s and prints PASS/FAIL
  (read-only); use it before flipping `passes`.
