# HARNESS-LM: Edge-Optimized RAG with Knowledge Distillation & ONNX Inference

HARNESS-LM is an edge-optimized Retrieval-Augmented Generation (RAG) pipeline designed to bring powerful LLM question-answering to resource-constrained environments (like mobile/NPU). It demonstrates advanced model compression, quantization, and cross-platform runtime integration.

## 🚀 Key Features

- **Knowledge Distillation:** Compresses a large 335M-parameter dense retriever (BGE-Large) into a highly efficient 22.8MB MiniLM student model using a two-phase distillation process (L2 alignment $\rightarrow$ contrastive learning).
- **Edge Deployment via ONNX:** The student encoder is exported to ONNX (opset 17) with dynamic axes and optimized using post-training INT8 quantization, achieving a **74.7% size reduction** (86.2MB $\rightarrow$ 21.8MB) while retaining accuracy (0.53 MRR@10).
- **Domain-Specific Fine-Tuning:** The retriever is fine-tuned on the MedQA-USMLE dataset using InfoNCE + triplet-margin loss, gradient accumulation, and FP16 mixed-precision for specialized medical question-answering.
- **Cross-Platform Inference:** Integrates the quantized ONNX retriever and a 4-bit GGUF generative LLM (Phi-2, 2.7B parameters) using **ONNX Runtime execution providers** and a **C++ inference backend** via `llama.cpp`.
- **Latency & Profiling Dashboard:** Includes a Streamlit-based performance dashboard for real-time latency and memory tracking, allowing side-by-side benchmarking of the Teacher (FP32), Student (INT8), and Full RAG pipelines.

## 🛠️ Architecture

1. **Retrieval (Student ONNX):** An INT8-quantized `MiniLM-L6` embedding model hosted via ONNX Runtime retrieves relevant context.
2. **Re-ranking:** A cross-encoder re-ranker accurately scores and sorts the top candidates.
3. **Generation (C++ Backend):** A 4-bit quantized Phi-2 LLM processes the query and retrieved context to generate a highly accurate answer, orchestrated completely in C++ for maximum speed.

## ⚙️ Project Setup

### Requirements
- Python 3.9+
- CMake & C++ Build Tools (for llama.cpp backend)
- Windows/Linux OS

```bash
# 1. Install core dependencies
pip install -r requirements.txt
pip install -r requirements-windows-cuda.txt  # If using Windows + NVIDIA GPU

# 2. Distill the model
python harness_lm_distill.py

# 3. Export to ONNX and Quantize to INT8
python quantize_onnx.py

# 4. Fine-Tune on MedQA
python download_medqa.py
python preprocess_medqa_retriever.py
python finetune_retriever_medqa.py

# 5. Run the RAG Pipeline & Dashboard
python app.py
```

## 📊 Performance Metrics

- **Compression:** 335M parameters $\rightarrow$ 22.8MB binary (**~93% reduction**)
- **Speedup:** Per-query latency reduced by **10–15$\times$**
- **Accuracy:** Achieves **0.53 MRR@10** on MS MARCO with the lightweight student model.
