# HARNESS-LM

Offline, CPU-first retrieval-augmented question answering for medical multiple-choice and free-text questions,
plus the training pipeline that produces its retriever.

- **Retriever:** a MiniLM student (`sentence-transformers/all-MiniLM-L6-v2`, 22.7M parameters) distilled from
  `BAAI/bge-large-en-v1.5` on BEIR NFCorpus, fine-tuned on MedQA-USMLE question→answer pairs, exported to ONNX
  (opset 17) and dynamically quantized to INT8 (`QInt8`, per-channel, after `quant_pre_process`). Each committed
  INT8 encoder is ~23 MB on disk (22,877,618 bytes; MB = 10^6 bytes).
- **Search:** FAISS (HNSW or Flat, inner product on unit vectors) + Okapi BM25, fused with Reciprocal Rank
  Fusion (equal weights, `rrf_k = 60`); optional cross-encoder re-ranking
  (`cross-encoder/ms-marco-MiniLM-L-6-v2`).
- **Abstention gate:** retrieval is confident when the best cosine similarity is ≥ 0.40, or when the best BM25
  score is ≥ 3.0 and the top result contains at least half of the query's distinct terms. Otherwise the system
  answers "Insufficient evidence in the indexed corpus …" and does not call the generator (`--no-abstain`
  turns this off).
- **Generator:** Phi-2 (2.7B) as a 4-bit `Q4_K_M` GGUF through `llama-cpp-python`, with prompts fitted to the
  context window by the generator's own tokenizer. Without Phi-2 the system degrades to retrieval-only.
- **Surfaces:** the `harness-lm` CLI (`ask`, `index`, `eval-medqa`, `info`, `serve`; plus legacy
  `python rag_pipeline.py`), a loopback-only local HTTP API (`harness-lm serve`), an in-process loopback-only
  Streamlit dashboard (`app.py`, `.streamlit/config.toml`), and evaluation scripts writing JSON under `results/`.
- **Edge configuration & integrity manifest:** runtime settings live in `config/edge_config.yaml` (single config
  for offline env, hardware profile, encoders, confidence thresholds, LLMs, and API bind). `scripts/prepare_offline_bundle.py`
  records file SHA-256 digests in `models/manifest.json`. The asset manifest proves integrity since bundling and not
  authenticity (no cryptographic signing). `HARNESS_LM_SOCKET_GUARD` is an in-process test aid, not an OS air gap.

> **Medical disclaimer.** Disclaimer: for research and demo use only. Answers are not medical advice. Every CLI,
> API, and dashboard surface carries this disclaimer.

All commands and flags: **[docs/COMMANDS.md](docs/COMMANDS.md)** (it supersedes the old `COMMANDS.pdf`).

## Quick start (inference, CPU, no training)

Requires Python 3.10–3.12 (3.13+ lacks wheels for parts of the stack). The INT8 encoders, their tokenizers and
the official MedQA `val` split are committed; you only download Phi-2 (and optionally the cross-encoder).

### Windows (PowerShell)

```powershell
git clone https://github.com/Prianshgangrade/Harness-LM.git
cd Harness-LM
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e . --no-deps
python scripts/download_model.py
python scripts/download_model.py --reranker --skip-phi2
harness-lm index
harness-lm ask "How does INT8 quantization shrink models?"
harness-lm serve
streamlit run app.py
```

### Linux / macOS

```bash
git clone https://github.com/Prianshgangrade/Harness-LM.git
cd Harness-LM
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e . --no-deps
python scripts/download_model.py
harness-lm index
harness-lm ask "How does INT8 quantization shrink models?"
harness-lm serve
streamlit run app.py
```

`requirements.txt` installs the CPU runtime plus every optional extra (re-ranking, Phi-2, API, app, training) and
pulls the prebuilt llama-cpp-python CPU wheel from `https://abetlen.github.io/llama-cpp-python/whl/cpu`.
Alternatively install the package with explicit extras (add the same `--extra-index-url` for llama-cpp-python):

```bash
pip install -e ".[dev,rerank,llm,api,app,train]" --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
```

Useful variants:

```bash
harness-lm ask "What is the first-line treatment of gonorrhea?" --mode hybrid --top-k 3
harness-lm ask "How does BM25 rank documents?" --corpus demo --no-generate --json
harness-lm ask "How does INT8 quantization shrink models?" --rerank
harness-lm index --corpus all --workers 2
harness-lm info --json
python scripts/prepare_offline_bundle.py --check
python rag_pipeline.py --query "How do we speed up and compress models for edge devices?"
```

- **Default corpus & fallback:** `ask` (and `POST /retrieve`, `POST /query`) defaults to `medqa-memory` (case memory
  from official `train.jsonl`). If `data/medqa_raw/train.jsonl` is absent, it automatically falls back to
  `medqa-memory-demo` (val-half demo memory) and warns on stderr to run `python scripts/download_medqa.py`.
- **Loopback-only API & dashboard:** `harness-lm serve` binds `127.0.0.1:8000` by default and refuses non-loopback
  hosts unless `--allow-non-loopback` is passed; `streamlit run app.py` binds `127.0.0.1` via `.streamlit/config.toml`
  with telemetry disabled and calls `RagOrchestrator` in-process (no API hop).
- **Local HTTP API (`harness-lm serve`):** exposes `GET /health`, `GET /metrics`, `POST /retrieve`, and `POST /query`
  (JSON or `stream: true` SSE). Example client using stdlib `urllib.request`:

```python
import json, urllib.request

req = urllib.request.Request(
    "http://127.0.0.1:8000/retrieve",
    data=json.dumps({"query": "How does INT8 quantization shrink models?", "corpus": "demo"}).encode(),
    headers={"Content-Type": "application/json"},
)
with urllib.request.urlopen(req, timeout=10) as resp:
    print(json.loads(resp.read()))
```

- **Offline manifest & test guard:** `python scripts/prepare_offline_bundle.py` writes `models/manifest.json`. The
  manifest proves integrity since bundling, not authenticity. `HARNESS_LM_SOCKET_GUARD` / `offline.socket_guard` is an
  in-process test aid (not an OS-level air gap). Environment overrides include `HARNESS_LM_ROOT`,
  `HARNESS_LM_CONFIG`, `HARNESS_LM_N_THREADS`, `HARNESS_LM_ENCODE_WORKERS`, and `HARNESS_LM_N_GPU_LAYERS`.

## Retraining on a GPU

Inference never needs a GPU. Retraining does, and it is required before MedQA retriever numbers can be published
for a leakage-free model (see "About the committed encoders" below). Install the CUDA build of torch first,
exactly as `requirements-gpu.txt` explains (two steps, so pip cannot swap in a CPU torch):

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements-gpu.txt
pip install -e . --no-deps
python scripts/check_gpu.py
```

Pick the PyTorch index that matches your driver (`nvidia-smi`): `cu126` (default), `cu124` (torch 2.6 only), or
`cu128`, which RTX 50-series (Blackwell) cards require. torch 2.6 or newer is required, because transformers 5.x
turns PyTorch off on older builds. `scripts/check_gpu.py` warns when the installed torch has no kernels for your
GPU or when transformers cannot use it. Then:

```bash
# 1. Distil BGE-Large -> MiniLM on NFCorpus (train / select on dev / report once on test)
python scripts/distill.py --device cuda
# 2. Official MedQA splits -> data/medqa_raw/{train,val,test}.jsonl & GGUF models
python scripts/download_medqa.py
python scripts/download_model.py --reranker --tinyllama
# 3. Build med-knowledge corpus, MedMCQA SFT splits, and rationale retriever pairs
python scripts/build_medical_datasets.py
# 4. Retriever pairs from the official TRAIN split only (90/10 hash split, overlap assertion)
python scripts/preprocess_medqa.py
# 5. Fine-tune MedQA and rationale students (best-checkpoint restore + INT8 ONNX export)
python scripts/finetune_medqa.py --device cuda --variant medqa
python scripts/finetune_medqa.py --device cuda --variant rationale
# 6. QLoRA SFT for Qwen2.5-1.5B-Instruct and GGUF export (llama.cpp tag b4600 = LLAMA_CPP_TAG)
python scripts/finetune_qwen_qlora.py --download-base
python scripts/export_qwen_gguf.py --llama-cpp-dir path/to/llama.cpp
# 7. Calibrate confidence thresholds & bundle integrity manifest
python scripts/calibrate_confidence.py --encoder medqa_ft --corpus medqa-memory
python scripts/prepare_offline_bundle.py
# 8. Re-measure with the new artifacts
python scripts/eval_retriever.py --split test
harness-lm eval-medqa --eval-split test
python scripts/eval_clinical_rag.py --configs all --limit 500
```

`distill.py` and `finetune_medqa.py` restore the best checkpoint, export FP32 ONNX, quantize to INT8, verify
ONNX/PyTorch parity, and write `outputs/harness_lm/training_metrics.json`, `outputs/medqa_training_metrics.json`
and `outputs/artifact_sizes.json`. `finetune_medqa.py` starts from the weights written by `distill.py`
(the committed `student_hf` folder holds only config and tokenizer). `scripts/quantize_onnx.py` re-quantizes an
existing FP32 export. A CPU smoke run that never touches the shipped artifacts:

```bash
python scripts/distill.py --synthetic --device cpu
```

## Evaluation methodology

- **Splits (never violated).** MedQA retriever training uses the official `train` split minus a 10 % hash
  holdout; checkpoint selection uses that holdout; the RAG knowledge corpus is the case memory of `train`;
  results are reported once on the official `test` split (default) or `val`. NFCorpus: train on `train`,
  select on `dev`, report on `test`. Official MedQA `train`/`val`/`test` share zero questions.
- **Leakage guard.** Every scored evaluation calls `data.assert_disjoint(corpus, eval)` first and records
  `{"corpus_questions", "eval_questions", "overlap": 0}` in the results JSON; overlap raises `LeakageError` and
  there is no bypass flag. Answer-bearing passages are produced only by `data.case_memory_passage`.
- **Answer-string ranking.** `scripts/eval_retriever.py` ranks a fixed pool of every distinct gold answer of
  all MedQA splits on disk by cosine similarity to the question (MRR@10, Recall@10 of the question's own gold
  answer) and reports option accuracy (the gold option scores highest among the question's own options). It is
  semantic-only answer-string ranking, not passage retrieval.
- **MedQA RAG.** `harness-lm eval-medqa` answers each question with Phi-2 greedily (`temperature=0.0`, fixed
  seed, max 16 tokens), parses the option letter with `generation.parse_option_letter` (unparseable = wrong and
  counted as a parse failure), and compares each retrieval configuration with a closed-book baseline (same
  prompt, no context).
- **Statistics.** Accuracy is reported with n and a Wilson 95 % interval; configurations are compared with the
  paired exact McNemar test (a difference is called an improvement only at p < 0.05); no relative-improvement
  percentages; every results file carries a provenance block (command, git commit, encoder hashes, package
  versions).
- **PubMedQA evaluation.** `scripts/eval_pubmedqa.py` scores `pqa_labeled` strictly as reading comprehension over each
  question's own abstracts without indexing explanatory answers.

## Results

All numbers below are read from committed JSON written by the current code; each table cites its file.

### Retriever: MedQA answer-string ranking

Source: `results/retriever_eval.json` (`python scripts/eval_retriever.py --split test`). Split `test` (official
MedQA test), n = 1273 questions per encoder, candidate pool = 10080 distinct answer strings, INT8 ONNX encoders
as committed, semantic ranking only.

| Encoder | MRR@10 | Recall@10 | Option accuracy | n |
|---|---|---|---|---|
| `medqa_ft` (MedQA fine-tuned INT8) | 0.0404 | 0.1092 | 0.2255 | 1273 |
| `distilled` (NFCorpus-distilled INT8) | 0.0149 | 0.0330 | 0.1940 | 1273 |

Option accuracy has five options per question, so chance is one in five.

### MedQA RAG with Phi-2 (official test split)

<!-- MEDQA_RAG_TABLE:BEGIN -->
Not measured yet with the current code; no number is quoted until `results/medqa_rag_eval.json` exists. Produce
it with `harness-lm eval-medqa --eval-split test --corpus-split train` (Phi-2 on CPU takes about 30 s per
question for the four configurations; add `--limit 200` for a seeded sample) and copy the accuracy, 95 % CI,
parse-failure rate and McNemar p of each configuration from that file into a table here.
<!-- MEDQA_RAG_TABLE:END -->

### About the committed encoders

The committed INT8 encoders were trained by the **pre-fix** training scripts: the MedQA student was fine-tuned
on data that included roughly nine in ten of the official MedQA `val` questions, and the distilled student was
trained and selected on NFCorpus `test` queries (and exported from the last epoch, not the best). They must be
retrained with the fixed scripts on a GPU ("Retraining on a GPU" above). The `test`-split numbers above remain
valid **as a measurement of the committed artifacts**, because the official MedQA `test` split was never used
in any training or selection; numbers on MedQA `val` would not be valid for the committed MedQA student.

Pre-fix numbers and the reasons they are invalid: [results/historical/README.md](results/historical/README.md).

## Repository layout

```text
CLAUDE.md  README.md  pyproject.toml  requirements.txt  requirements-gpu.txt  app.py  rag_pipeline.py
context/          ground truth: architecture, API contracts, data models, domain rules
harness/          features.json, progress.md, verify_local.py, quality_gate.sh, hooks/, doc_claims.json
docs/             COMMANDS.md + interview/explainer documents (docs/archive = untouched originals)
src/harness_lm/   config data vector_store onnx_utils prompts generation rerank pipeline evaluation
                  training ui cli
scripts/          download_model download_medqa preprocess_medqa distill finetune_medqa quantize_onnx
                  eval_retriever eval_pubmedqa search_compare check_gpu
tests/            conftest.py + test_<area>.py (test names carry the feature id, e.g. test_RET_002_*)
outputs/          committed INT8 students, tokenizers, metrics JSON
data/medqa_raw/   val.jsonl committed; train/test downloaded by scripts/download_medqa.py
models/           Phi-2 GGUF + local cross-encoder (gitignored)
results/          evaluation JSON (committed); results/historical = pre-fix numbers, explained
```

## Testing on your machine

Every feature in `harness/features.json` has a test command, and all of them can run on your machine. The
steps below go from the fastest checks to the GPU-only ones. Run them from the repository root with the venv
activated (Windows: `.\.venv\Scripts\Activate.ps1`; Linux: `source .venv/bin/activate`).

### 0. Install the test tools

```bash
pip install "pytest>=8" "ruff>=0.6"
python harness/verify_local.py all
```

`verify_local.py all` checks the Python version, the dependencies, the committed artifacts and the ONNX
encoders, and writes nothing. `python harness/verify_local.py hardware` also checks Phi-2, llama-cpp-python and
CUDA.

### 1. Offline unit tests (CPU, a few minutes, no downloads)

```bash
python -m pytest -m "not network and not model and not gpu"
bash harness/quality_gate.sh --quick
```

The quality gate runs ruff (lint and format), the boundary checks B1–B6, the `features.json` integrity check and
pytest for each area. On Windows, run `bash` from Git Bash.

### 2. Network tests (downloads MedQA and the cross-encoder into temporary folders)

```bash
python -m pytest -m "network"
bash harness/quality_gate.sh
```

### 3. Phi-2 tests (CPU, about 5–10 minutes)

```bash
python scripts/download_model.py
python -m pytest -m "model" --no-skips
```

These load `models/phi-2.Q4_K_M.gguf` for real. They cover deterministic greedy decoding, MCQ parsing,
context-window fitting, `harness-lm ask`, a small `eval-medqa` run and the dashboard with generation.

### 4. Every feature at once

```bash
python harness/run_features.py
python harness/run_features.py --all
python harness/run_features.py retrieval CLI-003
python harness/hooks/dispatch.py status
```

`run_features.py` runs each feature's `test_cmd` exactly as written in `harness/features.json` and prints a
PASS/FAIL table. By default it skips the Phi-2 and GPU areas; `--all` includes them, and you can also name areas
or feature ids. Add `-v` to see the output of failing features. It never edits `features.json`.

### 5. End-to-end smoke tests by hand

```bash
harness-lm info
harness-lm ask "How does INT8 quantization shrink models?"
harness-lm ask "What model of car should I buy?"
python rag_pipeline.py --query "How do we speed up and compress models for edge devices?"
python scripts/download_medqa.py
harness-lm ask "What is the first-line treatment of gonorrhea?" --corpus medqa-memory --rerank
harness-lm eval-medqa --eval-split test --limit 20 --output medqa_check.json
python scripts/eval_retriever.py --split test --output retriever_check.json
python scripts/distill.py --synthetic --device cpu
streamlit run app.py
```

The off-topic car question should be refused before Phi-2 is called ("Insufficient evidence ..."), because its
retrieval confidence is low. The synthetic distillation run writes only to `outputs/harness_lm_synthetic/`.
`eval-medqa` and `eval_retriever.py` without `--output` overwrite the committed files in `results/`, so pass
`--output` with a scratch path when you only want to check that they run.

### 6. GPU machine: training and the GPU features

```bash
python scripts/check_gpu.py
python harness/verify_local.py gpu
python -m pytest tests/test_gpu_training.py -k GPU_002 --no-skips
python scripts/distill.py --device cuda
python -m pytest tests/test_gpu_training.py -k GPU_003 --no-skips
python scripts/download_medqa.py
python scripts/preprocess_medqa.py
python scripts/finetune_medqa.py --device cuda
python -m pytest tests/test_gpu_training.py -k GPU_004 --no-skips
python scripts/eval_retriever.py --split test
harness-lm eval-medqa --eval-split test --corpus-split train
python -m pytest tests/test_gpu_training.py -k GPU_005 --no-skips
bash harness/quality_gate.sh --hardware
```

GPU-002 runs one mixed-precision training step on CUDA. GPU-003 and GPU-004 check the artifacts written by the
real distillation and fine-tuning runs. GPU-005 passes only after both evaluations are regenerated with the
retrained encoders and the README tables cite them; `--limit N` shortens the Phi-2 evaluation (about 30 s per
question on an 8-core CPU, faster with `HARNESS_LM_N_GPU_LAYERS` and a CUDA build of llama.cpp).

Pytest markers: `network` (downloads a Hugging Face model or dataset), `model` (needs
`models/phi-2.Q4_K_M.gguf` and llama-cpp-python), `gpu` (needs CUDA). Unit tests use fakes
(`tests/conftest.py`) and download nothing unless marked. `--no-skips` turns every skip into a failure.

## Project harness

The repository is developed with an agent harness:

- `CLAUDE.md` — operating manual (working protocol, non-negotiable rules: no leakage, honest numbers,
  deterministic evaluation, retrieval-only degradation).
- `context/` — ground truth: `01-architecture.md` (modules, data flow, artifacts, decisions),
  `02-api-contracts.md` (public signatures), `03-data-models.md` (JSONL and results schemas),
  `04-domain-rules.md` (split policy, retrieval/abstention/parsing rules, boundary rules B1–B6, reporting rules).
- `harness/` — `features.json` (feature list with test commands), `progress.md` (handoff),
  `quality_gate.sh`, `verify_local.py`, `run_features.py`, `hooks/dispatch.py` (`check-boundaries`,
  `check-features`) and `doc_claims.json` (claims that documentation must not repeat).

## License

MIT.
