# HARNESS-LM — Agent Operating Manual

Offline, CPU-first retrieval-augmented QA for medical questions, plus the training pipelines that produce its
retrievers and optional medical generator. A BGE-Large teacher is distilled into a MiniLM student (NFCorpus),
fine-tuned on MedQA (and optionally on MedMCQA rationales), exported to ONNX and quantized to INT8 (~23 MB).
At query time an offline asset manager (edge config + SHA-256 manifest + torch-free hardware probe) feeds the
INT8 encoder (parallel per-row encoding) + FAISS/BM25 hybrid search (RRF) + optional cross-encoder re-rank +
a retrieval-confidence gate + a token-budgeted, template-aware prompt into one llama.cpp engine (Phi-2 GGUF
default; QLoRA Qwen-med and TinyLlama optional). Answers are returned raw, with sources and parsed citation
indices listed separately, plus telemetry. Default knowledge corpus everywhere: the MedQA **train** case
memory (`medqa-memory`). Surfaces: CLI (`harness-lm ask|index|eval-medqa|info|serve`, `rag_pipeline.py`),
Streamlit dashboard (`app.py`, in-process), loopback FastAPI (`harness_lm.local_api`), evaluation scripts
writing `results/*.json`.

**Design principle: measure honestly. Never evaluate on data used for training, selection, SFT or the
knowledge corpus (exact or near-duplicate); never report a number the current code did not produce; never
rewrite model output; degrade to retrieval-only instead of failing; every path and default comes from one
config module.**

**`context/` is ground truth.** If code and context disagree, context wins. Never invent module names,
signatures, JSON fields, file paths or thresholds. If something is missing or contradictory, stop and ask,
or propose a context diff. Do not edit `context/` unless told to.

## Context map
| File | Authoritative for |
|---|---|
| `context/01-architecture.md` | module map + layers + allowed imports, inference / indexing / training / evaluation data flows, artifact table (what is in git, which script makes it), env vars, platforms, decisions D1–D33, build phases + file ownership (§11) |
| `context/02-api-contracts.md` | exact public signatures of every `harness_lm` module and subpackage, the pydantic contracts, edge-config schema, API endpoints + status codes + SSE events, the CLI, every script's flags |
| `context/03-data-models.md` | MedQA / MedMCQA / retriever / rationale-pair / SFT JSONL schemas, corpora, knowledge build manifest, asset manifest, FAISS index folder, results envelopes (MedQA RAG, clinical eval, …), training metrics (distill, MedQA/rationale fine-tune, QLoRA) |
| `context/04-domain-rules.md` | dataset roles + leakage guard (exact + near-duplicate rules Q and P, SFT group splits + per-split context pools), explanation cleanup, retrieval/RRF/BM25/confidence numbers + calibrated thresholds, option-letter parsing (incl. "Final Answer:"), templates + untrusted-text neutralisation + budget, citation rule, manifest verification table + what it does and does not prove, hardware/model selection, boundary rules B1–B8, metric reporting (Holm), disclaimer |

Harness: `harness/` (`features.json`, `progress.md`, `verify_local.py`, `quality_gate.sh`, `run_features.py`,
`hooks/dispatch.py` + `hooks/run.sh`, `doc_claims.json`, `offline_guard.py` = test-aid re-export of
`harness_lm.offline`), `.claude/settings.json`, `tests/conftest.py`. `GEMINI.md` and `.agents/**` only point
here.

## Working protocol
1. Read `harness/features.json` and `harness/progress.md` before coding (the SessionStart hook prints status).
2. Work ONE area at a time, in build order (file order in `features.json`; every area depends only on
   earlier ones): `tooling → config → offline → data → generation → retrieval → encoder → engine → assets →
   knowledge → pipeline → hybrid → orchestrator → eval → clinical-eval → training → qlora → api → cli → app →
   docs → integration → local-model → gpu`. Phase 0 (`tooling`, `config`, `offline`: errors, config, contracts,
   offline, shared conftest fakes) is done by ONE agent before any parallel work. Edit only the files your area
   owns (`AREAS` paths in `harness/hooks/dispatch.py`, context/01 §11); request other changes in progress.md.
   Set `**Area:**` in `progress.md`. `integration` features (cross-cutting, original ids) are verified last.
3. A feature is done only when its `test_cmd` exits 0 **in this session**. Then flip `passes`, run
   `python harness/hooks/dispatch.py sync-progress`, update `harness/progress.md`.
4. Logic lives in **pure, unit-tested functions** (`data`, `prompts`, `knowledge`, `sft`, `vector_store`,
   `evaluation`, `ui`, selection/verification helpers in `offline_asset_manager`, loss/step math in `training`).
   Scripts, the CLI, the API and `app.py` stay thin.
5. Never report work as complete on failing or skipped tests. Report failures with their output.
6. Keep it simple: exact contracts, simplest correct implementation, focused tests named after the feature
   id. Reuse instead of duplicating: ONE encoder (`onnx_utils.OnnxEncoder`), ONE llama.cpp wrapper
   (`edge_llm_engine.EdgeLLMEngine`), ONE prompt builder (`prompts`), ONE retrieval path
   (`RAGPipeline.retrieve`), ONE packing path (`pipeline.pack_prompt`), ONE MCQ scorer
   (`evaluation.evaluate_mcq`), ONE MCQ answer path (`pipeline.answer_mcq_with`), ONE corpus registry (`corpora`).

## Repo layout
```
CLAUDE.md GEMINI.md README.md pyproject.toml requirements.txt requirements-gpu.txt app.py rag_pipeline.py
config/edge_config.yaml   context/   harness/   .claude/   .agents/ (pointers only)   docs/
src/harness_lm/   errors config offline data prompts ui contracts knowledge sft corpora vector_store
                  onnx_utils rerank generation pipeline evaluation clinical_eval training cli
                  edge_llm_engine/ offline_asset_manager/ hybrid_retriever/ rag_orchestrator/ local_api/
scripts/          download_model download_medqa preprocess_medqa build_medical_datasets distill finetune_medqa
                  finetune_qwen_qlora export_qwen_gguf quantize_onnx prepare_offline_bundle eval_retriever
                  eval_pubmedqa eval_clinical_rag calibrate_confidence search_compare check_gpu
tests/            conftest.py + test_<area>.py (test names carry the feature id: test_RET_002_*)
outputs/          committed INT8 students, tokenizers, metrics JSON (context/01 §7)
data/medqa_raw/   val.jsonl committed; train/test via scripts/download_medqa.py; data/med_knowledge etc. built
models/           GGUFs, local cross-encoder, manifest.json (gitignored)
results/          evaluation JSON (committed); results/historical = invalid pre-fix / antigravity numbers
```

## Stack standards
- **Python 3.10–3.12**, one root `.venv` (`py -3.12 -m venv .venv`). `pip install -e ".[dev,rerank,llm,app,api,train]"`
  (+ `qlora` on the GPU machine); llama-cpp-python CPU wheels from
  `--extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu`.
- Core: numpy, faiss-cpu, onnxruntime, tokenizers, pydantic>=2, pyyaml, psutil. Optional extras imported
  lazily (rule B1); fastapi/uvicorn only in `local_api/`; torch only in `training.py` and scripts; httpx is a
  dev (test) dependency only.
- pytest (markers `network`, `model`, `gpu`, `data` (downloaded MedQA train / knowledge build), `api` (fastapi +
  httpx), `qlora` (peft); `--no-skips` in feature test_cmds), ruff (lint + format, 120).
- Package APIs move: confirm names against the installed version and **record versions in
  `progress.md` → Versions** (llama-cpp-python, fastapi, peft, LLAMA_CPP_TAG).
- Unit tests never download anything and never need a GGUF or a GPU unless marked. Fakes live in
  `tests/conftest.py` (`FakeEncoder`, `FakeGenerator`, `FakeReranker`, fake `llama_cpp` module, `tiny_bert_dir`,
  tiny Qwen2 builder); tests that touch corpora use a temp `HARNESS_LM_ROOT`.

## Non-negotiable rules
- **No leakage.** MedQA val/test, MedMCQA validation and PubMedQA pqa_labeled never enter training, selection,
  SFT, retriever pairs or a corpus scored against them — checked by the SOURCE QUESTION (rule Q: exact key,
  8-gram containment, stem Jaccard/phrase + ≥ 2 shared options) and by the TEXT (rule P), context/04 §2.
  SFT/pair splits are by near-duplicate group with per-split context pools. `evaluation.leakage_guard` runs
  before every scored evaluation; the knowledge build exits 1 on any remaining hit. No hand-picked evaluation
  items; settings of reported configs are fixed before the run. Answer-bearing case-memory passages are built
  only by `data.case_memory_passage`. PubMedQA is labelled reading comprehension (oracle-context pool).
- **Honest numbers.** Docs quote only metrics present in committed JSON produced by the current code, with
  split, n, CI and path; no relative-improvement percentages; claims in `harness/doc_claims.json` are banned.
- **Deterministic evaluation.** Greedy MCQ (`temperature=0.0`), seed passed per call, `reset()` before every
  completion, seeded sampling, strict letter parsing (parse failure = wrong; no substring credit).
- **Never rewrite model output.** Raw answer + separately listed sources + `cited_indices` parsed from
  valid `[n]` markers. No fabricated answers, no appended citations.
- **No context overflow, no prompt injection via data.** Prompts are fitted to `n_ctx` with the engine's own
  tokenizer, the query included (free-form: keep its end; MCQ: never truncated, `ContextOverflowError` counted);
  untrusted text is neutralised before templating; each model gets its own chat template.
- **Offline at runtime.** Entry points apply the HF offline env; runtime HF loads use `local_files_only=True`;
  no network clients or remote URLs in runtime code (B7/B8). The socket guard is a test aid, not an air gap.
- **Verified assets.** If `models/manifest.json` exists every loaded asset must match it (else refused);
  strict mode requires an entry for every loaded model asset. The manifest proves integrity since bundling,
  not authenticity (third-party downloads are checked against `config.PINNED_SHA256`); never call it more.
  Model selection only among installed, usable models.
- **Loopback only.** API and dashboard bind 127.0.0.1 by default; API requests name corpora by key, never by
  path; abstention thresholds are calibrated per (encoder, corpus), never assumed.
- **Retrieval-only degradation.** A missing/unverified GGUF, llama_cpp or cross-encoder never disables
  retrieval; the API returns 503 only for generation.
- **Escape untrusted text.** Corpus text, user text and model output reach HTML only through `harness_lm.ui`;
  model output is shown as escaped plain text (no markdown/images/LaTeX).
- **Default corpus = `medqa-memory`** in every surface, with the `medqa-memory-demo` fallback warning; the
  8-doc `demo` corpus only when explicitly selected.
- **Shipped artifacts are precious.** Never overwrite `outputs/` encoders, `data/medqa_raw/val.jsonl` or
  committed results except through the documented scripts run by the human; smoke runs write to
  `*_synthetic/` paths or a temp `HARNESS_LM_ROOT`.

## Harness rules
- Only `features.json` `passes` may change (false → true) and only after `test_cmd` exits 0. Never add,
  delete, reword or reorder features, never edit `test_cmd`. Propose changes to the human.
  `python harness/hooks/dispatch.py check-features` enforces this against git HEAD (it prints a note and skips
  the comparison while HEAD's file is in another schema).
- If a test fails, fix the code. Never weaken a test, add a skip, or edit `context/` to match code.
- Boundary rules B1–B8 (context/04 §10) are enforced by `python harness/hooks/dispatch.py check-boundaries [area]`
  (area gates scan the area's owned files; `all`/`harness` and INT-001 scan the whole repo; also the post-edit hook).
- `gpu` features (training, QLoRA, GGUF export, final evaluations) run on the human's GPU machine; `model`
  features need the Phi-2 GGUF; `network` features need Hugging Face; `data` features need downloaded data.
  API-* features (marker `api`) need `pip install -e ".[api,dev]"`; QLR-004 (marker `qlora`) needs peft +
  accelerate — the quality gate reports them as SKIP (reason printed) while missing; their test_cmds fail.
  Training/download/build scripts and `pip install` need the human's approval.
- Quality gate: `bash harness/quality_gate.sh [area] [--quick|--hardware]`; finish a session with it green.
- `python harness/run_features.py [area|ID ...] [--all]` runs the features' `test_cmd`s and prints PASS/FAIL
  (read-only); use it before flipping `passes`. `python harness/verify_local.py all|offline-smoke|hardware`
  checks the environment.
