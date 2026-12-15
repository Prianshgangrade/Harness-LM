# HARNESS-LM Rebuild Progress Ledger

Last Updated: 2026-12-02
Active Phase: Complete — All 6 Edge Modules Rebuilt + Qwen2.5-1.5B-Med-QLoRA & Clinical RAG Upgrades Verified Offline
Active Module: `edge-dashboard` + Clinical Knowledge Corpus (`med_knowledge`), Rationale Retriever (`med_rationale_int8`), & `qwen25_15b_med_q4` GGUF Complete
Passing Features: `23 / 23` (`F01`–`F23` verified under offline guards)

---

## Hardware Profile Detected (Current Dev Workstation)

- **OS:** Windows (`f:\harness_llm`)
- **CPU:** `12` logical cores (`os.cpu_count() = 12`)
- **System RAM:** `23.37 GB` total — runtime edge budget ceiling: `<= 4096 MB`
- **GPU / VRAM:** `NVIDIA GeForce GTX 1650`, `4095.7 MB` total (`~3.45 GB` free idle)
- **Active Edge Profiles:**
  - `standard_4gb` (default): `Qwen2.5-1.5B-Med-QLoRA Q4_K_M` (`qwen25_15b_med_q4`, `940.37 MB`, `n_ctx=1024`, `prompt_format=chatml`) + `medqa_ft_int8` / `med_rationale_int8` ONNX + FAISS HNSW
  - `phi2_q4`: `Phi-2 2.7B Q4_K_M` (`1.79 GB`, `n_ctx=1024`, `prompt_format=instruct`)
  - `compact_edge`: `TinyLlama 1.1B Q4_K_M` (`n_ctx=1024`, `prompt_format=instruct`)

---

## Clinical RAG & QLoRA Upgrade Benchmarks (`scripts/eval_clinical_rag.py`)

- **Suggestion 1 — Curated Explanatory Corpus (`med_knowledge`):**
  - `6,511` passages (`data/med_knowledge_corpus.jsonl`): `11` structured Biostatistics & Study-Design reference cards + `1,000` cached PubMedQA `long_answer` rationales + `5,500` clean MedMCQA train clinical explanations.
- **Suggestion 3 — Contrastive Rationale Retriever (`med_rationale_int8`) + Reranking:**
  - Fine-tuned MiniLM (`scripts/finetune_medqa.py`, `612 MB` peak VRAM, `90` steps) on `10,311` contrastive pairs (`900` val): **Val MRR@10 `0.4043 → 0.4591`, Recall@10 `0.5967 → 0.6411`**. Preserved `medqa_ft_int8` (`0.1579` MedQA test MRR@10) intact as default `medqa_val` variant while wiring `med_rationale_int8` cleanly into `config/edge_config.yaml` and `indexes/med_knowledge_med_rationale_int8_hnsw/`.
- **Suggestion 4 — QLoRA Fine-Tuned `Qwen2.5-1.5B-Instruct` (`qwen25_15b_med_q4`):**
  - 4-bit NF4 `r=8` QLoRA (`scripts/finetune_qwen_qlora.py`, `lr=5e-5`, `max_length=352`, `16` optimizer steps) on `3,139` verdict-first clinical rationale SFT examples (`PubMedQA` + `MedMCQA` explanations + biostatistics elimination):
    - **Validation Loss:** `0.5976 → 0.2450` (Step 8: `0.3029`, Step 16: `0.2450`)
    - **Peak Training VRAM:** `1,979.1 MB` (strictly inside GTX 1650 `4 GB` VRAM limit)
    - **Quantized GGUF Artifact:** `models/llms/qwen2.5-1.5b-med-qlora.Q4_K_M.gguf` (`940.37 MB`) via `llama.cpp b12900`
- **3-Way Held-Out Offline Clinical Evaluation (`16` untouched `MedMCQA` val MCQs + Acupuncture Case-Series MCQ):**
  - Original `Phi-2 + medqa_val` (before prompt/corpus/QLoRA upgrades): Acupuncture=`F` (False), Held-out=`4/16` (`25.0%`), `11–12 tok/s`
  - `Phi-2 + medqa_val` (with updated `PROMPT_INSTRUCTION`): Acupuncture=`B` (True), Held-out=`5/16` (`31.25%`), RSS=`2,764.6 MB`, `~11–12 tok/s`
  - `Phi-2 + med_knowledge + Cross-Encoder`: Acupuncture=`B` (True), Held-out=`6/16` (`37.5%`), RSS=`3,166.66 MB`
  - `Base Qwen2.5-1.5B-Instruct (4-bit GPU) + med_knowledge + Cross-Encoder`: Acupuncture=`B` (True), Held-out=`5/16` (`31.25%`)
  - **`Qwen2.5-1.5B-Med-QLoRA (Q4_K_M) + med_knowledge + med_rationale_int8 + Cross-Encoder`:**
    - **Acupuncture Case-Series MCQ:** **`(B) Case series [1]` (`True`)**
    - **Held-out MedMCQA Accuracy:** **`7/16` (`43.75%`; `47.06%` overall `8/17`, `+75%` relative over original `25.0%` baseline)**
    - **Throughput / Memory:** **`20.09–21.53 tokens/sec`**, **`2,385.11 MB` RSS** (`781 MB` leaner than `Phi-2 + reranker`, `100%` citation rate)

---

## Verified Air-Gapped Runtime & Harness Telemetry (`HF_HUB_OFFLINE=1` + `offline_guard`)

- **Manifest (`models/manifest.json`):** `21 / 21` SHA-256 verified entries (`all_required_valid=True` in `2575.11 ms`).
- **End-to-End `harness/verify_offline.py` (`qwen25_15b_med_q4`, `n_ctx=1024`):**
  - `offline_guard_active=True`, `verified_assets=21`, `failures=[]`, exit code `0`.
  - Retrieval latency: `3.58–6.13 ms`; Qwen TTFT: `1279.36–1446.10 ms`; Generation throughput: `21.71–22.29 tokens/sec`; Process RSS: `565.77 MB` (`<< 4096 MB`).
  - `Q5_OOD_ABSTAIN`: `abstained=True`, `wall_ms=4.93 ms`, `ttft_ms=0.0`, `citations=0`.
- **Dashboard & Launcher Fix + Full Offline Suite (`streamlit 1.68.0` / `starlette 1.10.0`):**
  - Upgraded `streamlit` `1.58.0 -> 1.68.0` to fix Starlette `1.10.0` `SelectiveGZipMiddleware` `RuntimeError: Expected ASGI message 'http.response.start', but got 'http.response.body'`; verified `63/63` HTML static/font/JS assets return `200 OK` (with `Accept-Encoding: gzip`), WebSocket `/_stcore/stream` handshake succeeds, and live `POST /query` SSE on `med_knowledge` + `med_rationale_int8` + reranker returns `Final Answer: B Option [1]` at `21.16 tok/s` (`2124.80 MB` RSS).
  - Wired `retriever_variant` (`auto (recommended)` -> `med_rationale_int8` for `med_knowledge`) + QLoRA/rationale artifacts tab in [app.py](file:///f:/harness_llm/app.py), `--corpus med_knowledge`/`--variant`/`--reranker` in [rag_pipeline.py](file:///f:/harness_llm/rag_pipeline.py), and loopback port-conflict preflight + `python -m streamlit` invocation in [scripts/run_offline.ps1](file:///f:/harness_llm/scripts/run_offline.ps1).
  - Re-ran `ruff check`, `scripts/run_offline.ps1 -CheckOnly`, `rag_pipeline.py --corpus med_knowledge`, `harness/verify_offline.py`, and full `.venv\Scripts\pytest.exe tests\ -v`: **`34 passed, 4 subtests passed` (`141.26s`), `0` failures**.

---

## Launch Commands

- **Windows:** `powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\run_offline.ps1`
- **Linux / macOS:** `./scripts/run_offline.sh`
- **Air-Gapped End-to-End Check:** `python harness/verify_offline.py`
