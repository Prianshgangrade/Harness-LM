# HARNESS-LM: Edge-Optimized RAG with Knowledge Distillation & ONNX Inference

HARNESS-LM is an edge-optimized Retrieval-Augmented Generation (RAG) pipeline designed to bring powerful LLM question-answering to resource-constrained environments (like mobile/NPU). It demonstrates advanced model compression, quantization, and cross-platform runtime integration.

## 🚀 Key Features

- **Knowledge Distillation:** Compresses a large 335M-parameter dense retriever (BGE-Large) into a highly efficient 22.8MB MiniLM student model using a two-phase distillation process (L2 alignment $\rightarrow$ contrastive learning).
- **Offline FAISS Vector Store & Hybrid Retrieval (BM25 + Semantic):** Indexes L2-normalized dense embeddings in a local, in-process **FAISS** vector store (`IndexHNSWFlat` / `IndexFlatIP`) paired with Okapi **BM25** lexical search and Reciprocal Rank Fusion (RRF) in `src/harness_lm/vector_store.py`, with disk persistence (`index.faiss` + SHA-256 cache validation) and low-confidence abstention.
- **Edge Deployment via ONNX:** The student encoder is exported to ONNX (opset 17) with dynamic axes and optimized using post-training INT8 quantization, achieving a **74.7% size reduction** (86.2MB $\rightarrow$ 21.8MB) while retaining accuracy (0.53 MRR@10 on NFCorpus distillation).
- **Domain-Specific Fine-Tuning:** The retriever is fine-tuned on the MedQA-USMLE dataset (`scripts/finetune_medqa.py`) using Multiple-Negatives Ranking Loss (in-batch + hard negatives), gradient accumulation, and FP16 mixed-precision at `max_length=256`.
- **Cross-Platform Inference:** Integrates the quantized ONNX retriever, FAISS + BM25 hybrid retrieval, and a 4-bit GGUF generative LLM (Phi-2, 2.7B parameters) using **ONNX Runtime execution providers** and a **C++ inference backend** via `llama.cpp`.
- **Latency & Profiling Dashboard:** Includes a Streamlit dashboard (`app.py`) for side-by-side Teacher (FP32), Student (INT8), and Full RAG comparison with corpus switching (Demo / MedQA / Custom), Hybrid vs. Semantic vs. BM25 toggles, Cross-Encoder re-ranking, and evaluation charts.

## 🛠️ Architecture

1. **Retrieval (Student ONNX + FAISS + BM25 Hybrid Store):** An INT8-quantized `MiniLM-L6` embedding model hosted via ONNX Runtime encodes queries into 384-d unit vectors and executes **semantic similarity search** in a local **FAISS** vector store (`IndexHNSWFlat` / `IndexFlatIP`), fused with Okapi **BM25** lexical scores via Reciprocal Rank Fusion (RRF).
2. **Re-ranking:** A cross-encoder re-ranker (`cross-encoder/ms-marco-MiniLM-L-6-v2`) scores and sorts the top candidates.
3. **Generation (C++ Backend):** A 4-bit quantized Phi-2 LLM processes the query and retrieved context (with low-confidence guarding) to generate grounded answers.

## 📁 Project Structure

```text
├── src/harness_lm/          # Core package (vector_store.py, onnx_utils.py, pipeline.py)
├── outputs/                 # Prebuilt INT8 ONNX student encoders, tokenizers & metrics
├── data/medqa_raw/val.jsonl # MedQA clinical validation passages (1,272 docs)
├── scripts/                 # Model download utility + optional training/eval scripts
├── tests/                   # Unit and ONNX integration tests
├── app.py                   # Interactive Streamlit RAG comparison & profiling dashboard
├── rag_pipeline.py          # Root CLI entrypoint
└── COMMANDS.pdf             # Printable setup & usage command guide for cloning/running
```

## ⚙️ Quick Start (No Training Required)

Pre-distilled and MedQA fine-tuned **INT8 ONNX student encoders** (`~22.9 MB`), their tokenizers, and the MedQA validation passages are already included in this repository. You only need to install dependencies and download the quantized Phi-2 generator model (`~1.79 GB`).

> 📄 See **[`COMMANDS.pdf`](./COMMANDS.pdf)** for full OS-specific setup instructions, troubleshooting, and all CLI options.

### Requirements
- Python 3.9+
- Git
- C++ Build Tools / CMake (only needed if `pip` cannot fetch a prebuilt `llama-cpp-python` wheel for your platform)
- Windows / Linux / macOS

```bash
# 1. Clone the repository
git clone https://github.com/Prianshgangrade/Harness-LM.git
cd Harness-LM

# 2. Create and activate a virtual environment
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux / macOS:      source .venv/bin/activate

# 3. Install dependencies and the local harness_lm package
pip install -r requirements.txt
# Or on Windows with NVIDIA CUDA 12.4 GPU:
# pip install -r requirements-windows-cuda.txt
pip install -e . --no-build-isolation --no-deps

# 4. Download the 4-bit Phi-2 GGUF generator (~1.79 GB, one-time setup)
python scripts/download_model.py

# 5. Run unit tests, CLI RAG, or the interactive Streamlit dashboard
python -m unittest discover -s tests -v
python rag_pipeline.py --query "How do we speed up and compress models for edge devices?"
streamlit run app.py
```

### Optional: Re-Train / Re-Distill From Scratch
Only needed if you want to reproduce distillation or fine-tuning yourself:
```bash
python scripts/distill.py
python scripts/quantize_onnx.py
python scripts/download_medqa.py
python scripts/preprocess_medqa.py
python scripts/finetune_medqa.py
```

## 📊 Performance Metrics

- **Compression (Retriever):** `BAAI/bge-large-en-v1.5` (335M) $\rightarrow$ `MiniLM-L6` ONNX FP32 (`86.20 MB`) $\rightarrow$ INT8 (`21.82 MB`, **74.7% ONNX reduction**).
- **Query Latency:** `3.13 ms` (MedQA INT8 ONNX student + Hybrid FAISS/BM25) vs. `289.00 ms` (Teacher FP32 baseline in `scripts/search_compare.py`).
- **Distillation (`beir/nfcorpus/test`):** **`0.5339 MRR@10`** distilled student checkpoint.
- **MedQA Fine-Tuning & INT8 Retention (`MNRL + Soft Margin 0.15`, `max_length=256`):**
  - **Full Validation (`1,145` queries):** `0.0480` $\rightarrow$ **`0.1579 MRR@10`** (`0.1100` $\rightarrow$ **`0.3572 Recall@10`**); INT8 ONNX retains **`0.1498 MRR@10`** (`94.9%` of FP32) and **`0.3328 Recall@10`** (`0.3336` in Hybrid `lw=0.35`).
  - **Held-Out Test (`1,273` queries):** **`0.1511 MRR@10`** / `0.3119 Recall@10` (FP32), with INT8 ONNX retaining **`0.1463 MRR@10`** (**96.8% retention**) and **`0.3071 Recall@10`**.
