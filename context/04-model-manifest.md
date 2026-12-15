# Context 04 — Offline Model Manifest & Air-Gapped Bundle Checklist

Canonical portable directory layout, required runtime assets anchored to what exists on disk today, and a repeatable one-time online-to-offline bundle workflow.

---

## 1. Target Local Folder Layout (Edge Runtime Bundle)

```text
harness_llm/
├── config/
│   └── edge_config.yaml
├── harness/                                   # Context-engineering & progress tracker
│   ├── features.json
│   └── progress.md
├── models/
│   ├── manifest.json                          # SHA-256 + size_bytes registry for all assets
│   ├── llms/
│   │   ├── phi-2.Q4_K_M.gguf                  # Current: models/phi-2.Q4_K_M.gguf (1,706.35 MB)
│   │   └── tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf # Current: models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf (637.81 MB)
│   ├── retrievers/
│   │   ├── medqa_minilm_int8/
│   │   │   ├── model_quantized.onnx           # Current: outputs/medqa_student_quantized.onnx (21.82 MB)
│   │   │   ├── tokenizer.json                 # Current: outputs/medqa_student_hf/tokenizer.json (0.68 MB)
│   │   │   ├── tokenizer_config.json
│   │   │   └── config.json
│   │   └── distilled_minilm_int8/
│   │       ├── model_quantized.onnx           # Current: outputs/harness_lm/student_onnx/student_encoder_quantized.onnx (21.82 MB)
│   │       ├── tokenizer.json                 # Current: outputs/harness_lm/student_hf/tokenizer.json (0.68 MB)
│   │       ├── tokenizer_config.json
│   │       └── config.json
│   └── cross_encoder/                         # Optional Stage-2 reranker (must mirror locally!)
│       └── ms-marco-MiniLM-L-6-v2/            # Currently ONLY in %USERPROFILE%\.cache\huggingface\hub\
├── indexes/
│   ├── demo_medqa_ft_int8_hnsw/
│   │   ├── index.faiss                        # Current: outputs/harness_lm/faiss_index_demo_medqa_ft_hnsw/index.faiss
│   │   └── metadata.json
│   └── medqa_val_medqa_ft_int8_hnsw/
│       ├── index.faiss                        # Current: outputs/harness_lm/faiss_index_medqa_qa_medqa_ft_hnsw/index.faiss (2.19 MB)
│       └── metadata.json                      # (0.97 MB; 1,272 docs)
└── data/
    └── medqa_raw/
        ├── val.jsonl                          # 1.35 MB (1,272 validation cases)
        └── test.jsonl                         # 1.38 MB (1,273 test cases, optional eval)
```

---

## 2. Current vs. Target Asset Matrix (Exact Disk Footprint)

| Component | Current Path on Disk | Size (MB) | Runtime Bundle? | Notes |
|---|---|---|---|---|
| **Phi-2 Generator (INT4 GGUF)** | `models/phi-2.Q4_K_M.gguf` | `1,706.35` | **Yes** (`standard_4gb`) | Default LLM (`2.78B` params) |
| **TinyLlama Generator (INT4 GGUF)** | `models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf` | `637.81` | **Yes** (`compact_edge`) | Low-RAM (<4 GB) fallback LLM |
| **MedQA Retriever (INT8 ONNX)** | `outputs/medqa_student_quantized.onnx` | `21.82` | **Yes** (Primary) | Trained `MNRL + Soft Margin`; `0.1463` Test MRR@10 |
| **MedQA Tokenizer** | `outputs/medqa_student_hf/tokenizer.json` (+ configs) | `0.68` | **Yes** | Fast Rust `tokenizers.Tokenizer` input |
| **Distilled Retriever (INT8 ONNX)** | `outputs/harness_lm/student_onnx/student_encoder_quantized.onnx` | `21.82` | Optional | General biomedical baseline (`0.5339` NFCorpus MRR@10) |
| **Distilled Tokenizer** | `outputs/harness_lm/student_hf/tokenizer.json` (+ configs) | `0.68` | Optional | Paired with `distilled_minilm_int8` |
| **Cross-Encoder Reranker** | `%USERPROFILE%\.cache\huggingface\hub\models--cross-encoder--ms-marco-MiniLM-L-6-v2` | `~80–91` | Optional | **Must copy into `models/cross_encoder/`**; disabled by default on MedQA |
| **MedQA FAISS HNSW Index** | `outputs/harness_lm/faiss_index_medqa_qa_medqa_ft_hnsw/` | `3.16` | **Yes** | `1,272` vectors (`384-d`), rebuilds BM25 from `metadata.json` |
| **Demo FAISS HNSW Index** | `outputs/harness_lm/faiss_index_demo_medqa_ft_hnsw/` | `0.02` | **Yes** | `8` demo vectors (`384-d`) |
| **MedQA Validation Data** | `data/medqa_raw/val.jsonl` | `1.35` | **Yes** | Corpus source & RAG UI passages |
| *FP32 ONNX Encoders (2×)* | `outputs/medqa_student.onnx`, `outputs/harness_lm/student_onnx/student_encoder.onnx` | `172.40` | **No (Dev Only)** | Strip from offline edge runtime archive |
| *PyTorch HF Weights (3×)* | `*/model.safetensors` (`student_hf`, `medqa_student_hf`, `medqa_retriever_checkpoints/best`) | `259.97` | **No (Dev Only)** | Only needed for training/ONNX re-export |
| *Leftover Teacher Index & Cache* | `outputs/harness_lm/faiss_index_medqa_qa_teacher_hnsw/`, `models--BAAI--bge-large-en-v1.5` | `~1,345` | **No (Train Only)** | Teacher (`335M`) never ships in edge runtime |

**Minimum Air-Gapped Bundle Footprint:**
- **Full Dual-LLM Edge Bundle** (`Phi-2` + `TinyLlama` + both `INT8 ONNX` retrievers + `indexes/` + `data/val.jsonl`): **`~2.39 GB`** (`~1.73 GB` without `TinyLlama`).
- **Ultra-Compact Edge Bundle** (`TinyLlama` + `MedQA INT8 ONNX` + `indexes/` + `data/val.jsonl`): **`~664 MB`**!

---

## 3. `models/manifest.json` Schema Example

```json
{
  "schema_version": 1,
  "generated_at_utc": "2026-12-01T15:00:00Z",
  "assets": [
    {
      "asset_id": "medqa_ft_int8_onnx",
      "kind": "onnx_int8",
      "relative_path": "models/retrievers/medqa_minilm_int8/model_quantized.onnx",
      "sha256": "<64-hex-sha256>",
      "size_bytes": 22877618,
      "required": true
    },
    {
      "asset_id": "phi2_q4_gguf",
      "kind": "gguf_llm",
      "relative_path": "models/llms/phi-2.Q4_K_M.gguf",
      "sha256": "<64-hex-sha256>",
      "size_bytes": 1789239136,
      "required": true
    }
  ]
}
```

---

## 4. One-Time Online-to-Offline Bundle Preparation Checklist

Run steps 1–6 **once** on a connected build machine before transferring to an air-gapped target:

1. **Install Frozen Runtime Dependencies (including FastAPI Control Plane):**
   - Install `fastapi` + `uvicorn` + `pydantic>=2.0` + `pyyaml` alongside core runtime deps (`onnxruntime`, `tokenizers`, `faiss-cpu`, `llama-cpp-python`, `numpy`, `psutil`, `streamlit`). Download wheels (`pip download -r requirements-edge.txt -d wheelhouse/`) if target installs offline.
2. **Download / Consolidate All Weights Locally:**
   - Verify `phi-2.Q4_K_M.gguf` and `tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf` are in `models/llms/`.
   - Copy quantized ONNX + `tokenizer.json`/`config.json`/`tokenizer_config.json` into `models/retrievers/medqa_minilm_int8/` and `models/retrievers/distilled_minilm_int8/` (exclude FP32 `.onnx` and `.safetensors`).
   - *(Optional)* Snapshot `cross-encoder/ms-marco-MiniLM-L-6-v2` into `models/cross_encoder/ms-marco-MiniLM-L-6-v2/` via `snapshot_download(..., local_dir=..., local_dir_use_symlinks=False)` (or export to ONNX) so Hugging Face cache is not needed at runtime.
3. **Prepare Local Datasets & Pre-Build FAISS Indexes:**
   - Ensure `data/medqa_raw/val.jsonl` (and `test.jsonl` if evaluating offline) is present.
   - Pre-build `indexes/` (`index.faiss` + `metadata.json`) for every configured corpus and index type (`hnsw` and/or `flat`) with the exact normalized ONNX SHA-256 signature.
4. **Generate `models/manifest.json` Checksums:**
   - Compute SHA-256 and `st_size` for every required file in `models/`, `indexes/`, and `data/` and write `models/manifest.json`.
5. **Lock Dashboard & Runtime Configs:**
   - Verify `.streamlit/config.toml` sets `fileWatcherType = "none"` and `[browser] gatherUsageStats = false`.
   - Verify zero external URLs (`https://fonts.googleapis.com`, Hub IDs) exist in runtime code and `config/edge_config.yaml` points only to relative local paths.
6. **Air-Gapped Acceptance Gate (Before Shipping):**
   - Disconnect network (or run in a network-isolated namespace) with:
     `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1`
   - Run unit tests (`unittest`), start `local-api` on `127.0.0.1:8000`, verify `GET /health == 200`, `POST /retrieve`, and `POST /query` across both `Demo` and `MedQA` corpora, and confirm zero outbound sockets (`netstat` / DNS) and `<= 4 GB` peak RSS.
