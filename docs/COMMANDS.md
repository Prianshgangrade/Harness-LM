# HARNESS-LM command reference

Generated from the real `--help` output of every entry point (`tests/test_docs.py::test_DOC_001_*` checks that
each command below exists and that every flag is accepted by its parser). Run commands from the repository root
inside the activated `.venv` (Python 3.10–3.12). `harness-lm` is installed by `pip install -e .`;
`python -m harness_lm.cli` is the same program.

Medical disclaimer: for research and demo use only. Answers are not medical advice.

Status: metrics are pending regeneration with the fixed pipeline (the committed encoders still need retraining
on a GPU). Current measured numbers are in `README.md` (Results) and `results/*.json`; pre-fix numbers are
explained in `results/historical/README.md`.

Contents: [Setup](#setup) · [Inference](#inference) · [Evaluation](#evaluation) ·
[Training on a GPU](#training-on-a-gpu) · [Maintenance](#maintenance)

---

## Setup

```bash
py -3.12 -m venv .venv
pip install -r requirements.txt
pip install -e . --no-deps
python scripts/download_model.py
python scripts/download_model.py --reranker --skip-phi2
python scripts/download_medqa.py
```

### `scripts/download_model.py`

Download Phi-2 GGUF (and optionally the cross-encoder) for offline use into `models/`.

| Flag | Meaning |
|---|---|
| `--reranker` | Also make a local copy of `cross-encoder/ms-marco-MiniLM-L-6-v2`. |
| `--skip-phi2` | Do not download Phi-2 (use with `--reranker`). |
| `--force` | Download again even if valid files are present. |

### `scripts/download_medqa.py`

Download the official MedQA (USMLE, 5 options) splits into `data/medqa_raw/{train,val,test}.jsonl`.

| Flag | Meaning |
|---|---|
| `--splits {train,val,test} [...]` | Splits to fetch. |
| `--force` | Overwrite existing files (`val.jsonl` is committed). |

```bash
python scripts/download_medqa.py --splits train test
```

---

## Inference

### `harness-lm` (global)

```
harness-lm [--debug] {ask,eval-medqa,info} ...
```

| Flag | Meaning |
|---|---|
| `--debug` | Show debug logging and full tracebacks (also accepted after every subcommand). |

A bare question is shorthand for `ask`: `harness-lm "How does INT8 quantization shrink models?"`.
Exit codes: 0 success, 1 runtime failure (message on stderr), 2 usage error.

### `harness-lm ask QUESTION`

Retrieve passages and (optionally) answer a question with Phi-2.

| Flag | Meaning |
|---|---|
| `--mode {hybrid,semantic,bm25}` | Retrieval mode (default `hybrid`: RRF of FAISS and BM25, equal weights). |
| `--index-type {hnsw,flat}` | FAISS index (default `hnsw`). |
| `--top-k N` | Passages to return (default 5). |
| `--rerank` | Re-rank candidates with the cross-encoder (retrieve 10, keep `--top-k`). |
| `--encoder {medqa_ft,distilled}` | Student encoder (default: preferred available). |
| `--corpus CORPUS` | `demo` (default), `medqa-memory` (case memory of the official train split), or a path to a `.txt` file with one passage per line. |
| `--no-generate` | Retrieval only; do not load Phi-2. |
| `--no-abstain` | Answer even when retrieval confidence is low. |
| `--rebuild-index` | Ignore the cached FAISS index. |
| `--json` | Print one JSON object instead of text. |
| `--debug` | Debug logging and tracebacks. |

```bash
harness-lm ask "How does INT8 quantization shrink models?"
harness-lm ask "What is the first-line treatment of gonorrhea?" --corpus medqa-memory --top-k 3 --rerank
harness-lm ask "How does BM25 rank documents?" --mode bm25 --no-generate --json
harness-lm ask "How does FAISS HNSW work?" --index-type flat --encoder distilled --rebuild-index
harness-lm ask "what model of car should I buy" --no-abstain
python -m harness_lm.cli ask "How does INT8 quantization shrink models?" --mode semantic
```

Without Phi-2 or `llama_cpp` the command still prints the retrieved passages (retrieval-only degradation);
without the cross-encoder, `--rerank` is skipped with a warning.

### `harness-lm info`

Show resolved paths, which artifacts exist, package versions and thread settings. Flags: `--debug`.

```bash
harness-lm info
```

### `rag_pipeline.py` (legacy entry point)

`python rag_pipeline.py ask|eval-medqa|info ...` behaves exactly like `harness-lm`. The legacy flags are mapped:

| Flag | Meaning |
|---|---|
| `--query QUERY` | Question to answer (maps to `ask QUESTION`). |
| `--eval-medqa` | Run the MedQA evaluation (maps to `eval-medqa`). |
| `--num-eval-samples N` | Evaluation subset size (maps to `--limit`). |
| `--retrieval-mode {hybrid,semantic,bm25}` | `ask --mode`. |
| `--index-type {hnsw,flat}` | `ask --index-type`. |
| `--rebuild-index` | `ask --rebuild-index`. |
| `--abstain-low-confidence` | Accepted and ignored: abstention is on by default (use `--no-abstain`). |
| `--onnx-path`, `--student-hf` | Removed: use `--encoder medqa_ft` or `--encoder distilled`. |
| `--index-dir` | Removed: FAISS caches are managed automatically. |
| `--encoder KEY` | Student encoder key (`medqa_ft` or `distilled`). |
| `--top-k N`, `--rerank`, `--no-generate`, `--no-abstain`, `--json`, `--corpus CORPUS` | Same as `ask`. |
| `--seed SEED` | `eval-medqa --seed`. |
| `--debug` | Show tracebacks. |

```bash
python rag_pipeline.py --query "How do we speed up and compress models for edge devices?"
python rag_pipeline.py --query "How does BM25 work?" --retrieval-mode bm25 --top-k 3 --no-generate
python rag_pipeline.py --eval-medqa --num-eval-samples 50 --seed 42
python rag_pipeline.py ask "How does INT8 quantization shrink models?" --json
```

### Streamlit dashboard

```bash
streamlit run app.py
```

Tabs: "Live retrieval & RAG" (student retrieval, optional BGE teacher comparison, local RAG answer, corpus
switching Demo / MedQA case memory / custom text, retrieval mode, re-ranking, abstention) and
"Benchmarks & training metrics" (artifact footprint, training metrics, evaluation results from `results/`).

---

## Evaluation

All evaluation commands write a results JSON with a provenance block (`evaluation.write_results`); per-question
predictions go to a sibling `*.predictions.jsonl`.

### `harness-lm eval-medqa`

MedQA RAG evaluation with a closed-book baseline (Phi-2 required; greedy, fixed seed). The leakage guard
(`data.assert_disjoint`) runs before scoring and cannot be bypassed.

| Flag | Meaning |
|---|---|
| `--eval-split {test,val}` | Split to score (default `test`). |
| `--corpus-split {train,val-half}` | Case-memory corpus: `train` (default), or `val-half` (half of val; only with `--eval-split val`). |
| `--limit N` | Seeded random subset of N eval questions. |
| `--seed SEED` | Sampling seed (default 42). |
| `--configs {default,quick}` | Retrieval configurations: `default` = `hybrid_top3`, `semantic_top3`, `hybrid_top10_rerank3`; `quick` = `hybrid_top3`. |
| `--encoder {medqa_ft,distilled}` | Student encoder (default: preferred). |
| `--no-closed-book` | Skip the closed-book baseline. |
| `--output PATH` | Results JSON path (default `results/medqa_rag_eval.json`). |
| `--debug` | Debug logging and tracebacks. |

```bash
harness-lm eval-medqa
harness-lm eval-medqa --eval-split test --configs quick --limit 200 --seed 42
harness-lm eval-medqa --eval-split val --corpus-split val-half --no-closed-book --output results/medqa_rag_eval_val.json
```

Note: the committed MedQA student saw most official `val` questions during its (pre-fix) training, so use
`--eval-split test` until it is retrained.

### `scripts/eval_retriever.py`

MedQA answer-string ranking (semantic only, not passage retrieval) for the committed INT8 students: MRR@10 /
Recall@10 over a fixed pool of all distinct answers of every MedQA split on disk, plus option accuracy.

| Flag | Meaning |
|---|---|
| `--split {test,val}` | Official split to score (default `test`). |
| `--limit N` | Seeded random subset of N questions (default: all). |
| `--seed SEED` | Sampling seed (default 42). |
| `--encoders KEY [KEY ...]` | Student keys to evaluate (default: all available). |
| `--output PATH` | Results JSON (default `results/retriever_eval.json`). |
| `--allow-partial-pool` | Smoke runs only: build the candidate pool from the MedQA splits present instead of requiring train+val+test (the splits used are recorded in the JSON). |

```bash
python scripts/eval_retriever.py --split test
python scripts/eval_retriever.py --split test --encoders medqa_ft distilled --limit 300 --seed 42
```

### `scripts/eval_pubmedqa.py`

PubMedQA `pqa_labeled` RAG evaluation; the corpus is all 1,000 abstracts, so each question's own abstract
competes with 999 distractors. Reports retrieval hit@k (Wilson CI), majority baseline and, with Phi-2,
yes/no/maybe accuracy.

| Flag | Meaning |
|---|---|
| `--limit N` | Seeded subset of questions (default 200). |
| `--seed SEED` | Sampling seed. |
| `--top-k N` | Passages per question. |
| `--mode {hybrid,semantic,bm25}` | Retrieval mode. |
| `--index-type {hnsw,flat}` | FAISS index. |
| `--encoder KEY` | Student key (default: preferred available INT8 student). |
| `--no-generate` | Retrieval hit@k only (no Phi-2). |
| `--output PATH` | Results JSON (default `results/pubmedqa_rag_eval.json`). |

```bash
python scripts/eval_pubmedqa.py --no-generate --top-k 3 --mode hybrid
python scripts/eval_pubmedqa.py --limit 200 --seed 42 --index-type flat --encoder medqa_ft --output results/pubmedqa_rag_eval.json
```

### `scripts/search_compare.py`

BGE teacher (PyTorch FP32, CLS pooling + query instruction) vs INT8 ONNX student: rankings and latency
(untimed warm-up, then timed repeats; p50/p95/mean and thread settings).

| Flag | Meaning |
|---|---|
| `--query QUERY` | Search query. |
| `--corpus {demo,medqa-val-sample}` | Demo documents or a seeded sample of MedQA val questions (question text only). |
| `--sample-size N` | Questions for `--corpus medqa-val-sample`. |
| `--teacher-model MODEL` | Teacher HF model id or folder. |
| `--student-onnx PATH` | INT8 ONNX student (default: preferred variant). |
| `--student-tokenizer PATH` | Student tokenizer folder or `tokenizer.json`. |
| `--max-length N` | Max tokens for both models (default 256). |
| `--top-k N` | Results shown per model (default 3). |
| `--warmup N` | Untimed warm-up runs (default 5). |
| `--repeats N` | Timed runs (default 50). |
| `--seed SEED` | Sampling seed (default 42). |
| `--output [PATH]` | Write results JSON (no value: `results/latency.json`). |

```bash
python scripts/search_compare.py --query "How does INT8 quantization shrink models?"
python scripts/search_compare.py --corpus medqa-val-sample --sample-size 500 --warmup 5 --repeats 50 --output
```

---

## Training on a GPU

Install the CUDA torch build first (see the comments in `requirements-gpu.txt`):

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements-gpu.txt
pip install -e . --no-deps
python scripts/check_gpu.py
```

Pick `cu126` (default), `cu124` (torch 2.6 only) or `cu128` (required for RTX 50-series / Blackwell); torch 2.6+
is required. Order: `distill.py` → `download_medqa.py` → `preprocess_medqa.py` → `finetune_medqa.py` → re-run the evaluations.

### `scripts/check_gpu.py`

Report torch/CUDA devices and llama.cpp GPU-offload support (exit 0 even without a GPU). No flags.

### `scripts/distill.py`

Distil the BGE teacher into the MiniLM student: train on NFCorpus train, select on dev (untouched baseline
included), restore the best, export FP32 + INT8 ONNX, report once on test. Phase 1 = relational KD; phase 2 =
MNRL (in-batch + hard negatives, false negatives masked) + KD.

| Flag | Meaning |
|---|---|
| `--train-dataset ID` | ir_datasets id used for training. |
| `--dev-dataset ID` | ir_datasets id used for selection. |
| `--test-dataset ID` | ir_datasets id reported once. |
| `--synthetic` | Smoke test on a tiny built-in dataset; writes to `outputs/harness_lm_synthetic`, never the shipped dir. |
| `--max-train-queries N` | Seeded subset of train queries (smoke). |
| `--max-eval-queries N` | Seeded subset of dev/test queries (smoke). |
| `--teacher-model MODEL` | Teacher (BGE convention: CLS + instruction). |
| `--student-model MODEL` | Student base model (mean pooling). |
| `--teacher-cache-dir DIR` | Also cache teacher embeddings on disk (keyed by texts, model, max length, pooling, instruction). |
| `--phase1-epochs N` | Relational-KD epochs (default 1). |
| `--phase2-epochs N` | Contrastive + KD epochs (default 2). |
| `--kd-weight W` | Weight of the KD term in phase 2 (default 0.5). |
| `--temperature T` | Softmax temperature for KD and MNRL. |
| `--batch-size N` | Queries per micro-batch (default 32). |
| `--grad-accum N` | Micro-batches per optimizer step (default 1). |
| `--lr LR` | AdamW peak learning rate (default 2e-5). |
| `--weight-decay W` | AdamW weight decay (default 0.01). |
| `--warmup-ratio R` | Linear warm-up share of each phase. |
| `--max-grad-norm N` | Gradient clipping norm (default 1.0). |
| `--negatives {teacher-hard,random}` | Hard negatives from the teacher's top-ranked unjudged passages, or random unjudged passages. |
| `--hard-negative-depth N` | Teacher top-N pool for hard negatives. |
| `--query-max-length N` | Query tokens (default 64). |
| `--passage-max-length N` | Passage tokens (default 256). |
| `--eval-batch-size N` | Batch size for evaluation encoding. |
| `--teacher-batch-size N` | Batch size for teacher encoding. |
| `--seed SEED` | Random seed (default 42). |
| `--device {auto,cpu,cuda}` | Training device. |
| `--no-amp` | Disable fp16 autocast on CUDA. |
| `--output-dir DIR` | Artifact folder (default `outputs/harness_lm`; with `--synthetic`: `outputs/harness_lm_synthetic`). |

```bash
python scripts/distill.py --device cuda
python scripts/distill.py --device cuda --phase1-epochs 1 --phase2-epochs 2 --batch-size 32 --grad-accum 2 --teacher-cache-dir outputs/teacher_cache
python scripts/distill.py --synthetic --device cpu
```

### `scripts/preprocess_medqa.py`

Build the MedQA retriever fine-tuning data (`data/medqa_retriever_{train,val}.jsonl` + manifest) from the
official **train** split only (90/10 hash split); exits 1 if any question overlaps official val/test. No flags.

```bash
python scripts/preprocess_medqa.py
```

### `scripts/finetune_medqa.py`

Fine-tune the student on MedQA retriever pairs, select on the retriever val split (10 % train holdout), restore
the best, export FP32 + INT8 ONNX and score the official test split once.

| Flag | Meaning |
|---|---|
| `--base-model PATH` | Base HF model (default `outputs/harness_lm/student_hf`, written by `distill.py`). |
| `--teacher-model MODEL` | Teacher for `--use-teacher-margins`. |
| `--use-teacher-margins` | Margin-MSE against cached teacher margins (instead of MNRL + soft margin). |
| `--epochs N` | Training epochs (default 3). |
| `--batch-size N` | Rows per micro-batch (default 32). |
| `--grad-accum N` | Micro-batches per optimizer step (default 1). |
| `--lr LR` | AdamW peak learning rate (default 2e-5). |
| `--weight-decay W` | AdamW weight decay (default 0.01). |
| `--warmup-ratio R` | Linear warm-up share of all steps. |
| `--max-grad-norm N` | Gradient clipping norm (default 1.0). |
| `--max-length N` | Tokens for questions and answers (default 256). |
| `--temperature T` | MNRL softmax temperature (default 0.05). |
| `--soft-margin-weight W` | Weight of the soft margin term (default 0.5). |
| `--margin M` | Soft margin (default 0.15). |
| `--num-negatives N` | Hard negatives per row (cycled if fewer). |
| `--val-check-steps N` | Also validate every N optimizer steps (0: per epoch). |
| `--eval-batch-size N` | Batch size for evaluation encoding. |
| `--max-train-examples N` | Seeded subset of train rows (smoke). |
| `--max-val-examples N` | Seeded subset of val rows (smoke). |
| `--seed SEED` | Random seed (default 42). |
| `--device {auto,cpu,cuda}` | Training device. |
| `--no-amp` | Disable fp16 autocast on CUDA. |

```bash
python scripts/finetune_medqa.py --device cuda
python scripts/finetune_medqa.py --device cuda --epochs 3 --batch-size 32 --grad-accum 2 --val-check-steps 200
python scripts/finetune_medqa.py --device cuda --use-teacher-margins --num-negatives 3
```

### `scripts/quantize_onnx.py`

Quantize an FP32 ONNX text encoder to dynamic INT8 (`QInt8`, per-channel, after `quant_pre_process`). The
training scripts already do this; use it to re-quantize an existing FP32 export.

| Flag | Meaning |
|---|---|
| `--variant {distilled,medqa}` | Which student's default paths. |
| `--input-model PATH` | FP32 ONNX model (default: by variant). |
| `--output-model PATH` | INT8 ONNX output (default: by variant). |

```bash
python scripts/quantize_onnx.py --variant medqa
python scripts/quantize_onnx.py --input-model outputs/harness_lm/student_onnx/student_encoder.onnx --output-model outputs/harness_lm/student_onnx/student_encoder_quantized.onnx
```

After retraining, re-run the evaluations:

```bash
python scripts/eval_retriever.py --split test
harness-lm eval-medqa --eval-split test
```

---

## Maintenance

```bash
harness-lm info
python harness/verify_local.py all
python harness/verify_local.py hardware
python harness/hooks/dispatch.py check-boundaries
python harness/hooks/dispatch.py check-features
python harness/hooks/dispatch.py sync-progress
python harness/hooks/dispatch.py status
python harness/run_features.py
python harness/run_features.py --all
python harness/run_features.py --list
bash harness/quality_gate.sh --quick
bash harness/quality_gate.sh docs
bash harness/quality_gate.sh --hardware
python -m pytest -m "not network and not model and not gpu"
python -m pytest tests/test_docs.py -q --no-skips
python -m ruff check .
python -m ruff format --check .
```

- `harness/verify_local.py` checks: `python`, `deps`, `ml-deps`, `artifacts`, `onnx`, `phi2`, `llama`, `gpu`,
  `medqa-splits`; `all` = everything that needs no GPU or Phi-2; `hardware` = `gpu phi2 llama medqa-splits`.
  Read-only.
- `harness/run_features.py [TARGETS...] [--all] [--list] [-v] [--timeout S]`: runs the `test_cmd` of every
  feature (or of the named areas / ids) and prints a PASS/FAIL table; skips the `local-model` and `gpu` areas
  unless `--all`; never edits `features.json`.
- `harness/quality_gate.sh [TARGET] [--quick|--hardware]`: ruff lint + format check + pytest per area plus the
  harness checks; `--quick` = offline CPU-only markers, default = no `model`/`gpu`, `--hardware` = everything.
- `harness/hooks/dispatch.py check-boundaries` enforces boundary rules B1–B6 (context/04 §7).
