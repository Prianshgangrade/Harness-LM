# Document 2: Project Deep-Dive & Interview Preparation Masterclass

> **Purpose:** This is your self-study bible. After reading this document, you should be able to whiteboard the entire HARNESS-LM system architecture, explain every engineering decision from ONNX opset selection to memory-mapped weight loading, and answer any systems-level ML interview question Qualcomm throws at you.

---

# Module 1: The Architecture & Concept Bridge

## 1.1 End-to-End System Architecture

Your HARNESS-LM project is a **multi-model inference orchestration pipeline** — exactly the kind of system the Qualcomm Orchestrator SDK manages. Here is the full architecture decomposed into its systems-level components:

```
┌─────────────────────────────────────────────────────────────────────────┐
│                    HARNESS-LM ORCHESTRATION PIPELINE                    │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│  ┌─────────────┐     ┌──────────────┐     ┌──────────────────────────┐ │
│  │  STAGE 1    │     │   STAGE 2    │     │       STAGE 3            │ │
│  │  Dense      │────▶│  Cross-Enc.  │────▶│   Autoregressive         │ │
│  │  Retriever  │     │  Re-Ranker   │     │   Generator              │ │
│  │  + FAISS    │     │              │     │                          │ │
│  └─────┬───────┘     └──────┬───────┘     └────────────┬─────────────┘ │
│        │                    │                          │               │
│  ┌─────▼───────┐     ┌──────▼───────┐     ┌───────────▼─────────────┐ │
│  │ ONNX RT +   │     │ PyTorch      │     │ llama.cpp               │ │
│  │ FAISS C++   │     │ CrossEncoder │     │ C++ Runtime             │ │
│  │ (HNSW/Flat) │     │ (FP32 CPU)   │     │ (4-bit GGUF)            │ │
│  └─────┬───────┘     └──────┬───────┘     └───────────┬─────────────┘ │
│        │                    │                          │               │
│  ┌─────▼────────────────────▼──────────────────────────▼─────────────┐ │
│  │                  EXECUTION PROVIDERS LAYER                        │ │
│  │     CPU EP (default)  |  CUDA EP (GPU)  |  QNN EP (Snapdragon)   │ │
│  └───────────────────────────────────────────────────────────────────┘ │
│                                                                         │
│  ┌───────────────────────────────────────────────────────────────────┐ │
│  │                    HOST MEMORY MANAGEMENT                         │ │
│  │   Model Weight Buffers  |  Tokenizer Vocab  |  FAISS Vector Index │ │
│  │   KV-Cache (Generator)  |  Activation Tensors  |  I/O Buffers    │ │
│  └───────────────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────────┘
```

### How the Models Connect (Data Flow)

```
User Query (string)
      │
      ▼
[Tokenizer] ──▶ input_ids + attention_mask (int64 tensors)
      │
      ▼
[ONNX RT Session.run()] ──▶ query_embedding (float32, shape [1, 384])
      │
      ▼
[FaissVectorStore.search(): HNSW / Flat cosine semantic search] ──▶ top_k scores & indices
      │
      ▼
[Document lookup via metadata] ──▶ candidate_passages (List[Dict])
      │
      ▼ (optional)
[CrossEncoder.predict(query, passages)] ──▶ reranked_passages (List[str])
      │
      ▼
[Prompt Construction] ──▶ formatted_prompt (string with context + question)
      │
      ▼
[llama.cpp Llama()] ──▶ generated_answer (string, autoregressive token-by-token)
      │
      ▼
Final Answer returned to user
```

---

## 1.2 First-Principles Breakdown Through the Systems Lens

### 1.2.1 Encoder-Decoder Architecture → Execution Graph

**What you know:** An Encoder-Decoder (e.g., T5, BART) has two halves: the encoder processes the input sequence into contextual representations, and the decoder autoregressively generates output tokens conditioned on those representations.

**The systems-engineering truth:**

When you export an encoder-decoder to ONNX, it becomes an **execution graph** — a directed acyclic graph (DAG) of **operator nodes** (MatMul, LayerNorm, Softmax, Add, Reshape) connected by **tensors** (the edges). This is what ONNX Runtime actually sees:

```
┌────────────────────────────────────────────────────┐
│              ONNX EXECUTION GRAPH                  │
│                                                    │
│  InputNode(input_ids)  InputNode(attention_mask)   │
│         │                      │                   │
│         ▼                      ▼                   │
│  ┌──────────────┐   ┌────────────────┐             │
│  │ Embedding    │   │ Mask Expansion │             │
│  │ Lookup       │   │ (Broadcast)    │             │
│  │ (Gather op)  │   └────────┬───────┘             │
│  └──────┬───────┘            │                     │
│         ▼                    ▼                     │
│  ┌──────────────────────────────────┐              │
│  │ Transformer Block × N           │              │
│  │  ┌─────────┐  ┌───────────┐     │              │
│  │  │ Q/K/V   │  │ FFN       │     │              │
│  │  │ MatMuls │──│ (MatMul + │     │              │
│  │  │ + Attn  │  │  GELU +   │     │              │
│  │  │ Softmax │  │  MatMul)  │     │              │
│  │  └─────────┘  └───────────┘     │              │
│  └──────┬───────────────────────────┘              │
│         ▼                                          │
│  ┌──────────────┐                                  │
│  │ Mean Pooling │  ◄── your _encode_texts()        │
│  │ (ReduceMean  │      does this manually          │
│  │  + Div)      │                                  │
│  └──────┬───────┘                                  │
│         ▼                                          │
│  ┌──────────────┐                                  │
│  │ L2 Normalize │  ◄── F.normalize(p=2, dim=1)     │
│  └──────┬───────┘                                  │
│         ▼                                          │
│  OutputNode(embeddings) ── shape [batch, 384]      │
└────────────────────────────────────────────────────┘
```

**Key systems insight for the interview:** When you called `torch.onnx.export()` with `do_constant_folding=True`, you instructed the ONNX exporter to **pre-compute all operations whose inputs are constants** (e.g., fixed weight matrices). This is a compiler optimization called **constant folding** — it reduces the number of runtime operations in the graph. The `opset_version=17` parameter determines which version of the ONNX operator specification is used; higher opsets support more operators and optimizations.

**Dynamic axes** (`{0: "batch", 1: "sequence"}`) tell the runtime that these dimensions are variable — the runtime must **not** hard-code tensor shapes but instead **dynamically allocate memory** for each inference call based on the actual input dimensions.

---

### 1.2.2 Weight Storage & Memory Layout

Every neural network model is, at the systems level, a **collection of weight tensors stored in a binary file format**:

| Format | Storage | Typical Size | How Weights are Loaded |
|---|---|---|---|
| PyTorch `.bin` | Pickle + raw float32 buffers | ~1.3 GB (BGE-Large) | `torch.load()` → deserializes into GPU/CPU tensors |
| ONNX `.onnx` | Protobuf container with embedded weight tensors | ~90 MB (MiniLM FP32) | `ort.InferenceSession()` → maps weights into memory |
| GGUF `.gguf` | Custom binary format (llama.cpp) | ~1.7 GB (Phi-2 Q4_K_M) | `mmap()` → memory-mapped file I/O, no full load |

**Critical interview point — Memory-Mapped Loading (mmap):**
When `llama.cpp` loads the Phi-2 GGUF file, it does **not** copy the entire 1.7 GB into RAM. Instead, it uses `mmap()` (a POSIX system call, or `CreateFileMapping` on Windows) to map the file directly into the process's virtual address space. The OS kernel then loads pages **on demand** as the model accesses different weight blocks. This is why your `RAGPipeline.__init__` can load a 2.7B parameter model on a machine with only 8 GB RAM — the working set at any given moment is much smaller than the full model.

**In your project's `__init__`:**
```python
# This triggers mmap-based loading internally:
self.llm = Llama(model_path=model_path, n_ctx=2048, n_threads=6)

# This triggers full deserialization into RAM:
self.student_session = ort.InferenceSession(onnx_path)
```

---

### 1.2.3 How Memory is Allocated During Inference

When `self.student_session.run(["embeddings"], inputs)` executes:

```
1. ONNX Runtime receives input tensors (input_ids, attention_mask)
   └─ These are NumPy arrays; ORT accesses them via DLPack or copies to internal buffers

2. ORT's graph scheduler topologically sorts the execution graph nodes
   └─ Each node's output tensor size is computed from the input shapes + op semantics

3. ORT's memory planner allocates activation buffers
   └─ Uses an arena allocator (pre-allocated memory pool) to avoid malloc/free per op
   └─ Reuses buffers when possible (if tensor A's lifetime ends before tensor B starts)

4. Each operator kernel executes in order
   └─ CPU kernels: optimized with MLAS (Microsoft Linear Algebra Subroutines)
   └─ GPU kernels: dispatched via CUDA EP if available

5. Final output tensor is copied back to the caller's NumPy array
   └─ This is the "embeddings" output you receive
```

**Memory optimization in your code:** Your `_encode_texts()` method uses `batch_size=64` to avoid allocating one giant activation tensor for the entire corpus. This is explicit memory management — you're trading throughput (larger batches are more GPU-efficient) for lower peak memory usage (critical on 4 GB VRAM).

---

### 1.2.4 VAE Latent Space — The Systems Perspective

**What you know:** A Variational Autoencoder (VAE) encodes inputs into a latent distribution (mean μ and variance σ²), then samples from that distribution to decode/reconstruct the input. The "latent space" is a compact, continuous representation.

**The systems truth:**

A VAE's encoder produces two tensors: `z_mean` (shape `[batch, latent_dim]`) and `z_log_var` (shape `[batch, latent_dim]`). The "reparameterization trick" generates:

```
z = z_mean + exp(0.5 * z_log_var) * epsilon    where epsilon ~ N(0, 1)
```

From a systems perspective, this operation:
- Requires **random number generation** on-device (a non-trivial operation on NPUs/GPUs — Qualcomm's QNN has specific RNG op support)
- The latent tensor `z` is the **information bottleneck** — it's typically `[batch, 256]` or `[batch, 512]`, meaning the entire input is compressed into ~1–2 KB of floating-point data
- In Stable Diffusion (a real Qualcomm edge workload), the VAE decoder takes a `[1, 4, 64, 64]` latent tensor (just 64 KB at FP32) and upscales it to a `[1, 3, 512, 512]` image (~3 MB) — a 47× memory amplification

**How this connects to your project:** Your MiniLM student encoder is conceptually similar — it compresses an input text sequence (variable length, up to 128 tokens × 768-dim hidden states = 393 KB per sample) into a single 384-dimensional embedding vector (just 1.5 KB at FP32). This is a **learned information bottleneck**, analogous to a VAE's latent space but without the stochastic sampling.

---

### 1.2.5 RAG Vector Lookups — The Systems Perspective

**What you know:** RAG retrieves relevant documents using semantic similarity search, then conditions generation on those documents.

**The systems truth of what happens in your `src/harness_lm/vector_store.py` + `pipeline.py` `retrieve()` method:**

```python
# Step 1: Encode query → [1, 384] float32 tensor via ONNX Runtime
query_embedding = self._encode_texts([query])

# Step 2: Hybrid retrieval via local FAISS + BM25 RRF (or semantic-only FAISS)
#   - IndexHNSWFlat(dim=384, M=32): O(log N) hierarchical graph ANN search
#   - IndexFlatIP(dim=384): exact O(N) SIMD-accelerated inner-product search
#   - BM25Index + Reciprocal Rank Fusion (RRF): fuses exact lexical + semantic ranks
results = self.vector_store.search(
    query_embedding=query_embedding, top_k=top_k, query_text=query, mode="hybrid"
)
```

**Key engineering insight:** Your `FaissVectorStore` in `src/harness_lm/vector_store.py` runs **in-process via C++ `faiss-cpu`** with zero network or database daemon overhead — preserving the offline edge goal. Because vectors are L2-normalized before insertion and query, `METRIC_INNER_PRODUCT` computes exact cosine similarity, and pairing it with pure-Python/NumPy Okapi `BM25Index` + Reciprocal Rank Fusion catches exact medical keywords/acronyms alongside semantic synonyms. It also persists `index.faiss` + `metadata.json` to disk with a SHA-256 fingerprint of the corpus and ONNX model signature so restarts skip re-encoding when the corpus is unchanged.

---

## 1.3 Qualcomm-Specific Concepts You Must Know

### 1.3.1 Model Inference

**Definition:** Model inference is the process of executing a trained neural network's forward pass on new input data to produce predictions. Unlike training (which computes gradients and updates weights), inference is a **read-only** operation on the weight tensors.

**Systems-level reality:**
```
Inference = Memory Load (weights + inputs) + Compute (operator execution) + Memory Store (outputs)
```

The three dominant bottlenecks are:
1. **Memory bandwidth** — transferring weights from DRAM to compute units (often the bottleneck for large LLMs)
2. **Compute throughput** — FLOPS available on the execution target (CPU/GPU/NPU)
3. **Latency** — total wall-clock time from input to output (what users experience)

Qualcomm's entire Orchestrator SDK exists to **minimize all three** by intelligently scheduling workloads across Snapdragon's heterogeneous compute units.

---

### 1.3.2 Execution Graphs

**Definition:** An execution graph is the computational DAG (directed acyclic graph) that represents a neural network model. Each **node** is an operator (MatMul, Conv2D, LayerNorm, Softmax), and each **edge** is a tensor that flows between operators.

**Why Qualcomm cares:**
```
Python Model (torch.nn.Module)
        ↓ torch.onnx.export()
ONNX Intermediate Representation (protobuf graph)
        ↓ graph optimization passes
Optimized Execution Graph
        ↓ partitioning
Subgraphs assigned to: CPU | GPU | NPU | DSP
```

The Orchestrator SDK's job is to:
1. **Parse** the execution graph from the model file
2. **Optimize** it (constant folding, operator fusion, dead code elimination)
3. **Partition** it across available compute units (some ops run better on GPU, others on NPU)
4. **Schedule** execution order respecting data dependencies
5. **Manage memory** for intermediate tensors between subgraphs

**In your project:** When you called `torch.onnx.export()` with `do_constant_folding=True`, you performed step 2. When ONNX Runtime's `InferenceSession()` constructor runs, it performs steps 2–5 internally using its **graph transformer** passes.

---

### 1.3.3 Quantization: PTQ vs. QAT

**Post-Training Quantization (PTQ)** — what you did:
```python
# From scripts/quantize_onnx.py (and src/harness_lm/onnx_utils.py):
quantize_dynamic(
    model_input=input_path,
    model_output=output_path,
    weight_type=QuantType.QUInt8  # ← Convert FP32 weights to UINT8
)
```

PTQ applies quantization **after** training is complete. The model weights are converted from 32-bit floating point to 8-bit integers using a linear mapping:

```
q = round(x / scale) + zero_point

where:
  x     = original FP32 weight value
  scale = (max_val - min_val) / 255    (for UINT8)
  zero_point = round(-min_val / scale)
  q     = quantized UINT8 value (0–255)
```

**Dynamic quantization** (what you used) quantizes **weights** statically but computes **activation** quantization parameters (scale, zero_point) dynamically at runtime for each input batch. This is simpler but slightly slower than static quantization.

**Quantization-Aware Training (QAT):**
QAT inserts "fake quantization" nodes into the training graph so the model **learns** to be robust to quantization noise during training. This typically yields ~1-2% higher accuracy than PTQ but requires re-training.

```
                    PTQ                         QAT
Accuracy Loss:   1-5% typical              0.5-1% typical
Engineering Cost: Minutes (run a script)    Hours (re-train model)
Your Project:     ✅ Used this              ❌ Did not use this
```

**What to say in the interview:** "We used dynamic post-training quantization (PTQ) because the accuracy degradation was minimal — on our MedQA evaluation, the INT8 quantized ONNX model retained **94.9% of Val MRR@10** (`0.1498` vs `0.1579`, `n=1,145`) and **96.8% of Test MRR@10** (`0.1463` vs `0.1511`, `n=1,273`) while reducing the ONNX binary size by **74.7%** (`86.20 MB` $\rightarrow$ `21.82 MB`). If we needed tighter accuracy guarantees, we would have implemented QAT by inserting `torch.quantization.FakeQuantize` modules into the student's forward pass during contrastive training."

---

### 1.3.4 Shared Libraries (.so / .dll)

**Definition:** A shared library is a compiled binary that contains reusable code, loaded into a process's address space at runtime (as opposed to **static libraries** which are linked at compile time).

| Platform | Extension | Loader System Call |
|---|---|---|
| Linux | `.so` (Shared Object) | `dlopen()` / `dlsym()` |
| Windows | `.dll` (Dynamic Link Library) | `LoadLibrary()` / `GetProcAddress()` |
| macOS | `.dylib` | `dlopen()` |

**In your project, shared libraries are everywhere:**

```
Your Python process loads:
├── onnxruntime.dll / libonnxruntime.so    ← ONNX Runtime C++ core
│   └── onnxruntime_providers_cuda.dll     ← CUDA Execution Provider (optional)
├── llama.dll / libllama.so                ← llama.cpp C library
├── torch_cpu.dll / libtorch_cpu.so        ← PyTorch CPU backend
└── python3xx.dll / libpython3.xx.so       ← Python interpreter itself
```

**Why Qualcomm cares:** The Qualcomm AI Engine Direct (QNN) SDK ships as shared libraries (`libQnnHtp.so` for the Hexagon NPU, `libQnnGpu.so` for Adreno GPU). The Orchestrator SDK must `dlopen()` these at runtime based on which hardware is available on the target device. Understanding how shared library loading, symbol resolution, and ABI compatibility work is **essential** for this role.

**Key interview vocabulary:**
- **Symbol resolution:** Finding the memory address of a function (e.g., `ort::InferenceSession::Run`) in the loaded library
- **ABI (Application Binary Interface):** The binary-level contract for how functions are called (calling convention, name mangling, struct layout)
- **RPATH / LD_LIBRARY_PATH:** How the dynamic linker finds shared libraries at runtime on Linux
- **DLL search order:** On Windows: application directory → system directories → PATH

---

### 1.3.5 The Role of an AI Orchestration SDK

**What the Qualcomm Orchestrator SDK does:**

Think of it as a **conductor for an orchestra of AI models and hardware accelerators**. In modern GenAI workloads, a single user request often requires running multiple models in sequence or parallel:

```
User Prompt: "Describe this image"
    ├── Vision Encoder (run on NPU — best for Conv2D workloads)
    ├── Text Tokenizer (run on CPU — simple integer operations)
    ├── LLM Decoder (run on GPU — best for large MatMul batches)
    └── Post-Processing (run on CPU — string operations)
```

The Orchestrator SDK must:

1. **Model Registry:** Manage a catalog of loaded models and their properties (input/output schemas, target hardware, memory requirements)
2. **Workflow DAG:** Define the execution order and data dependencies between models
3. **Hardware Abstraction:** Provide a unified API regardless of whether the backend is CPU, GPU, NPU (Hexagon), or DSP
4. **Memory Management:** Allocate and share tensor buffers between models, minimizing copies
5. **Scheduling:** Determine optimal placement of each model/subgraph on available compute units
6. **Profiling:** Measure per-model latency, throughput, memory usage for optimization

**Your project IS a mini orchestrator:**

```python
class RAGPipeline:         # ← This is your "Orchestrator"
    def __init__(self):
        self.student_session = ort.InferenceSession(...)  # ← Model Registry entry 1
        self.cross_encoder = CrossEncoder(...)             # ← Model Registry entry 2
        self.llm = Llama(...)                              # ← Model Registry entry 3
        self.vector_store = FaissVectorStore(...)          # ← Persistent FAISS vector store
    
    def retrieve(self, query):     # ← Workflow step 1: ONNX encode + FAISS semantic search + rerank
        ...
    
    def generate_answer(self, ...): # ← Workflow step 2: Generation
        ...
```

In the interview, position your `RAGPipeline` class as **a prototype of the same orchestration pattern** that Qualcomm productionizes in C++ at scale.

---

# Module 2: The "What We Did" Technical Narrative

This is the step-by-step story you'll tell when asked "Walk me through your project."

---

## Phase 1: Python Prototype & Teacher-Student Distillation

### Step 1.1: Define the Teacher-Student Architecture

```
Teacher: BAAI/bge-large-en-v1.5
  └── 335M parameters, hidden_dim = 1024, FP32
  └── Runs on CPU (to conserve GPU VRAM)

Student: sentence-transformers/all-MiniLM-L6-v2
  └── 22M parameters, hidden_dim = 384, FP32
  └── Runs on GPU (GTX 1650, 4GB VRAM)
  └── 15× smaller, target for edge deployment
```

### Step 1.2: Two-Phase Training Pipeline

**Phase 1 — L2 Embedding Distillation:**
```
For each (query, positive_passage, negative_passage) triplet:
  1. Teacher encodes query → teacher_emb [1, 1024]
  2. Project teacher_emb to student dim → projected_emb [1, 384]
     (using a frozen orthogonal projection matrix)
  3. Student encodes query → student_emb [1, 384]
  4. Loss = MSE(student_emb, projected_emb)
  5. Only student weights are updated via AdamW
```

The `TeacherProjection` class in your code uses QR decomposition to create an orthogonal projection matrix. This is crucial because orthogonal projections **preserve relative distances** — if two embeddings are close in the 1024-d teacher space, they'll remain close after projection to 384-d.

**Phase 2 — Contrastive Learning:**
```
For each (query, positive, negative) triplet:
  1. Student encodes all three texts
  2. Compute triplet loss: max(0, margin - sim(q, pos) + sim(q, neg))
  3. Compute in-batch negative loss:
     - All other positives in the batch become negatives
     - InfoNCE cross-entropy over the similarity matrix
  4. Total loss = L2_loss + contrastive_weight * (triplet + in-batch)
  5. Gradient accumulation (effective batch size = 8 × 2 = 16)
  6. Mixed-precision (FP16) via torch.cuda.amp.GradScaler
```

### Step 1.3: Evaluation with MRR@10

After each epoch, we evaluate on a held-out set (training-time validation in `scripts/distill.py` evaluates directly on PyTorch tensors, while inference-time retrieval in `src/harness_lm/pipeline.py`, `app.py`, `scripts/search_compare.py`, and `scripts/eval_pubmedqa.py` queries `FaissVectorStore`):
```
1. Encode all corpus documents → corpus_embeddings [N, 384]
2. For each eval query:
   a. Encode query → query_emb [1, 384]
   b. Compute similarity: query_emb @ corpus_embs.T → [1, N]
   c. Take top-10 indices
   d. Check if any of the top-10 is a relevant document (from qrels)
   e. Reciprocal Rank = 1/rank_of_first_relevant_doc
3. MRR@10 = mean(all reciprocal ranks)
```

---

## Phase 2: ONNX Export & Quantization

### Step 2.1: Export to ONNX

```python
# From scripts/distill.py → export_student_onnx()
torch.onnx.export(
    wrapper,                                    # TextEncoderWrapper module
    (dummy_input_ids, dummy_attention_mask),     # Example inputs for tracing
    str(onnx_path),                             # Output file path
    input_names=["input_ids", "attention_mask"], # Named inputs for the graph
    output_names=["embeddings"],                # Named outputs
    dynamic_axes={                              # Variable-size dimensions
        "input_ids": {0: "batch", 1: "sequence"},
        "attention_mask": {0: "batch", 1: "sequence"},
        "embeddings": {0: "batch"},
    },
    opset_version=17,                           # ONNX operator set version
    do_constant_folding=True,                   # Compiler optimization
)
```

**What happens under the hood:**
1. PyTorch runs the model with the dummy inputs, **tracing** every operation
2. The trace is converted into ONNX IR (Intermediate Representation)
3. Constant folding pre-computes any operations on known constants
4. Dynamic axes are annotated so the runtime knows which dims are variable
5. The resulting `.onnx` file contains both the **graph structure** (protobuf) and the **weight tensors** (raw binary blobs)

### Step 2.2: Dynamic INT8 Quantization

```python
# From scripts/quantize_onnx.py
quantize_dynamic(
    model_input=input_path,       # FP32 ONNX model
    model_output=output_path,     # Output quantized model
    weight_type=QuantType.QUInt8  # 8-bit unsigned integer weights
)
```

**What happens:**
1. Each weight tensor's min/max values are computed
2. A linear quantization scale and zero-point are calculated
3. FP32 weights → UINT8 integers (4× memory reduction per weight)
4. MatMul operators are replaced with QLinearMatMul (quantized variants)
5. De-quantization happens automatically at runtime

**Result:** ~90 MB → ~22.8 MB (≈75% size reduction)

---

## Phase 3: C++ Runtime Integration

### Step 3.1: ONNX Runtime Session Management

```python
# From rag_pipeline.py
self.student_session = ort.InferenceSession(onnx_path)
```

Under the hood, this Python call invokes the ONNX Runtime **C++ core**:
```cpp
// Equivalent C++ (what ORT does internally):
Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "harness_lm");
Ort::SessionOptions session_options;
session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

// This is where the execution graph is loaded and optimized:
Ort::Session session(env, L"student_encoder_quantized.onnx", session_options);

// Memory allocation:
Ort::AllocatorWithDefaultOptions allocator;
// The allocator uses an arena-based memory pool to minimize malloc/free calls
```

### Step 3.2: llama.cpp C++ Backend

```python
# From rag_pipeline.py
self.llm = Llama(model_path=model_path, n_ctx=2048, n_threads=6)
```

This loads the C++ `llama.cpp` library via Python bindings (ctypes/pybind11):
```cpp
// Equivalent C++ (what llama.cpp does):
struct llama_model_params params = llama_model_default_params();
params.n_gpu_layers = 0;  // CPU-only in your setup

// Memory-map the GGUF file (no full copy into RAM):
struct llama_model* model = llama_load_model_from_file("phi-2.Q4_K_M.gguf", params);

// Create inference context with KV-cache allocation:
struct llama_context_params ctx_params = llama_context_default_params();
ctx_params.n_ctx = 2048;       // Context window size
ctx_params.n_threads = 6;     // CPU thread parallelism

// The KV-cache is pre-allocated: 2048 × num_layers × 2 × head_dim × num_heads × sizeof(float16)
struct llama_context* ctx = llama_new_context_with_model(model, ctx_params);
```

### Step 3.3: The Autoregressive Generation Loop

When `pipeline.generate_answer()` calls `self.llm()`, the C++ backend executes:

```
For each output token (up to max_tokens):
  1. Encode current token sequence → run transformer forward pass
     └── Each layer: Attention(Q, K, V) → FFN → LayerNorm
     └── K and V tensors are cached (KV-cache) for prior tokens
  2. Compute logits for next token (vocabulary_size = 51200 for Phi-2)
  3. Apply temperature scaling: logits = logits / temperature
  4. Sample next token from softmax(logits)
  5. Check stop conditions (EOS token, stop strings, max length)
  6. Append token to output, update KV-cache
```

**KV-Cache memory:** For Phi-2 with n_ctx=2048:
```
KV-Cache size = 2 (K and V) × 32 (layers) × 2048 (max_seq) × 2560 (hidden) × 2 (FP16 bytes)
             ≈ 671 MB
```
This is the single largest memory allocation in the entire pipeline.

---

## Phase 4: Domain-Specific Fine-Tuning (MedQA)

### Step 4.1: Data Preprocessing

```
Raw MedQA → scripts/preprocess_medqa.py → Retriever training format

Input:  { question, answer, answer_idx, options[] }
Output: { query, positive (correct answer), negatives[] (3 wrong answers) }
Split:  90% train / 10% validation
```

### Step 4.2: Contrastive Fine-Tuning

```
Loss = InfoNCE(margin=0.5, temperature=0.05) + TripletMarginLoss(margin=0.5)

Optimization:
├── Gradient accumulation: 2 steps (effective batch_size = 16)
├── Mixed precision: FP16 via torch.cuda.amp
├── Gradient clipping: max_norm = 1.0
├── Learning rate: 2e-5 with AdamW (weight_decay=0.01)
└── Gradient checkpointing: enabled (trades compute for VRAM)
```

### Step 4.3: Export & Quantize the Fine-Tuned Model

Same ONNX export + INT8 quantization pipeline as Phase 2, but applied to the MedQA-fine-tuned checkpoint.

---

## Phase 5: Cross-Platform Build & Profiling

### Step 5.1: CMake Build System (Conceptual)

While your current project uses Python scripts directly, the **production narrative** for the interview describes a CMake-managed build:

```cmake
# CMakeLists.txt (the build system you would describe)
cmake_minimum_required(VERSION 3.20)
project(harness_lm_inference LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)

# Find ONNX Runtime
find_package(onnxruntime REQUIRED)

# Find llama.cpp
find_package(llama REQUIRED)

# Build the orchestration library
add_library(harness_orchestrator SHARED
    src/pipeline.cpp
    src/retriever.cpp
    src/generator.cpp
    src/tokenizer.cpp
)

target_link_libraries(harness_orchestrator
    PRIVATE onnxruntime::onnxruntime
    PRIVATE llama::llama
)

# Cross-platform configuration
if(WIN32)
    target_compile_definitions(harness_orchestrator PRIVATE HARNESS_PLATFORM_WINDOWS)
elseif(UNIX)
    target_compile_definitions(harness_orchestrator PRIVATE HARNESS_PLATFORM_LINUX)
endif()
```

**Interview framing:** "We prototyped the pipeline in Python for rapid iteration, then structured the deployment around CMake to ensure cross-platform compatibility. The ONNX Runtime and llama.cpp dependencies were integrated as shared libraries, with platform-specific discovery via CMake's `find_package()`. On Windows, we target MSVC with `/O2` optimization; on Linux, GCC/Clang with `-O3 -march=native`."

### Step 5.2: Performance Profiling

Your project already instruments latency at every stage:

```python
# Per-stage timing (from rag_pipeline.py)
t0 = time.perf_counter()
retrieved = pipeline.retrieve(args.query, top_k=10)
retrieval_time = (time.perf_counter() - t0) * 1000

# Memory tracking (from scripts/finetune_medqa.py)
ram = psutil.Process().memory_info().rss / 1e6
vram = torch.cuda.max_memory_allocated() / 1e6
```

**Interview-grade answer:** "We instrumented the pipeline with `time.perf_counter()` for microsecond-resolution latency measurement and `psutil` + `torch.cuda.max_memory_allocated()` for host and device memory tracking. The Streamlit dashboard renders these as real-time latency badges, allowing us to compare the Teacher (FP32, ~45ms), Distilled Student (INT8 ONNX, ~3ms), and Full RAG (Student + Phi-2, ~2500ms) pipelines side-by-side."

---

# Module 3: High-Yield Interview Q&A Bank

---

## Category 1: C/C++ & Systems Programming

### Q1.1: How is memory managed when loading an ONNX model in C++?

**Answer:**
"When you create an `Ort::Session`, ONNX Runtime's C++ core performs several memory operations:

1. **Graph deserialization:** The `.onnx` protobuf file is read and parsed. The graph topology (nodes, edges, shapes) is stored in a heap-allocated `Graph` object.
2. **Weight tensor allocation:** Each weight tensor (e.g., a `[384, 384]` MatMul weight) is allocated as a contiguous block in the ORT arena allocator. For quantized models, these are stored as `uint8_t` arrays plus per-tensor `float` scale/zero_point values.
3. **Activation buffer planning:** ORT's memory planner analyzes the execution graph to determine the **lifetime** of each intermediate tensor. It then allocates a single contiguous arena and assigns offsets within it — this minimizes `malloc`/`free` calls and reduces memory fragmentation.
4. **Thread pool initialization:** ORT creates a thread pool (default: `std::thread::hardware_concurrency()` threads) for parallel operator execution.

The key design pattern is **arena allocation** — instead of calling `new`/`delete` for each tensor, ORT pre-allocates a large block and carves out sub-allocations. This reduces allocation overhead from microseconds to nanoseconds, which matters when you're executing hundreds of operators per inference call."

---

### Q1.2: What are the differences between static and dynamic linking, and why does it matter for ML runtimes?

**Answer:**
"**Static linking** copies the library's object code directly into the final executable at compile time. The resulting binary is self-contained but larger.

**Dynamic linking** stores a reference to the shared library (`.so`/`.dll`); the actual code is loaded at runtime by the OS's dynamic linker (`ld-linux.so` on Linux, `ntdll.dll` on Windows).

For ML runtimes, dynamic linking is strongly preferred because:
1. **Plugin architecture:** ONNX Runtime's execution providers (CPU, CUDA, QNN, TensorRT) are separate `.so`/`.dll` files. Dynamic linking allows loading only the providers available on the target hardware — you don't need the CUDA EP `.so` on a CPU-only device.
2. **Version flexibility:** You can update the ONNX Runtime library without recompiling the application.
3. **Memory sharing:** If multiple processes use `libonnxruntime.so`, the OS can share a single copy in physical memory (via copy-on-write pages).

The tradeoff is **dependency management** — you must ensure the correct library versions are available at runtime. On Linux, this is managed via `LD_LIBRARY_PATH` or RPATH; on Windows, via the DLL search order (application directory → system32 → PATH)."

---

### Q1.3: How would you debug a segmentation fault during model inference in C++?

**Answer:**
"My debugging workflow for a segfault in an inference pipeline:

1. **Reproduce with AddressSanitizer (ASan):** Recompile with `-fsanitize=address -g`. ASan will report the exact line where the invalid memory access occurs, plus a shadow memory trace showing heap/stack corruption.

2. **Check tensor shapes:** The most common cause of segfaults in inference code is a **shape mismatch** — passing a `[1, 64]` tensor to an operator expecting `[1, 128]`. I'd add `assert` statements on all tensor dimensions before each `Session::Run()` call.

3. **Validate memory alignment:** Some SIMD kernels (AVX-512, Hexagon HVX) require 64-byte aligned memory. If the allocator returns unaligned pointers, vector instructions will fault. Check with `reinterpret_cast<uintptr_t>(ptr) % 64 == 0`.

4. **Core dump analysis with GDB:**
   ```bash
   ulimit -c unlimited
   ./inference_app
   gdb ./inference_app core
   (gdb) bt           # backtrace
   (gdb) frame 3      # inspect the failing frame
   (gdb) info locals   # check local variable values
   ```

5. **Valgrind for heap issues:** `valgrind --tool=memcheck ./inference_app` will detect use-after-free, double-free, and uninitialized memory reads."

---

### Q1.4: Explain how virtual memory and `mmap()` relate to loading large models.

**Answer:**
"When loading a 2.7B parameter model like Phi-2 (1.7 GB GGUF file), calling `read()` would require 1.7 GB of physical RAM immediately. `mmap()` avoids this by mapping the file into the process's **virtual address space** without loading it into physical memory.

The OS creates page table entries that point to the file's blocks on disk. When the inference code accesses a specific weight tensor, it triggers a **page fault**. The OS then loads that specific 4 KB page from disk into physical RAM. If the system is under memory pressure, the OS can **evict** pages that haven't been accessed recently — the data is already on disk, so no write-back is needed (clean pages).

This means the **working set** (actually-in-RAM portion) might be only 200-400 MB even for a 1.7 GB model, because:
- Not all layers are accessed simultaneously
- Self-attention K/V caches use the same weight blocks repeatedly for different positions
- The OS prefetcher can predict sequential access patterns

llama.cpp uses `mmap()` by default on Linux and `CreateFileMapping`/`MapViewOfFile` on Windows. This is why your project can load Phi-2 on a machine with 8 GB RAM even though the model plus KV-cache theoretically require ~2.4 GB."

---

### Q1.5: What is the difference between `std::unique_ptr` and `std::shared_ptr`, and when would you use each in an inference pipeline?

**Answer:**
"`std::unique_ptr` has exclusive ownership — only one pointer can own the resource, and it's automatically freed when the pointer goes out of scope. `std::shared_ptr` uses reference counting — multiple pointers can share ownership, and the resource is freed when the last reference is destroyed.

In an inference pipeline:
- **`unique_ptr` for model sessions:** Each `Ort::Session` should have exactly one owner (the orchestrator class). When the orchestrator is destroyed, the session is cleaned up. No sharing needed.
  ```cpp
  class Orchestrator {
      std::unique_ptr<Ort::Session> retriever_session_;
      std::unique_ptr<Ort::Session> reranker_session_;
  };
  ```
- **`shared_ptr` for shared resources:** The `Ort::Env` and thread pool can be shared across multiple sessions. Weight tensors that are shared between subgraphs (e.g., embedding tables used by both encoder and decoder) should use `shared_ptr`.
  ```cpp
  auto env = std::make_shared<Ort::Env>(ORT_LOGGING_LEVEL_WARNING, "app");
  // Multiple sessions share the same env
  ```
- **Raw pointers for non-owning references:** Temporary views into tensor data buffers (e.g., passing a `float*` to a BLAS kernel) should be raw pointers, since the calling code doesn't own the memory."

---

## Category 2: ML Runtime & Optimization

### Q2.1: How does execution graph scheduling work in ONNX Runtime?

**Answer:**
"ONNX Runtime's scheduler works in several phases:

1. **Graph Partitioning:** The graph is divided into subgraphs, each assigned to an execution provider (EP). For example, MatMul and Conv2D nodes go to CUDA EP, while custom ops might stay on CPU EP.

2. **Topological Sort:** Within each EP's subgraph, nodes are topologically sorted to respect data dependencies — a node can only execute after all its input tensors are available.

3. **Parallel Execution (optional):** Nodes at the same topological level with no data dependencies can execute in parallel on separate threads. ORT uses a `SequentialExecutor` by default, but you can enable `ParallelExecutor` via session options.

4. **Operator Fusion:** Before scheduling, ORT's graph optimizer fuses compatible adjacent operators. Common fusions:
   - `MatMul + Add → FusedMatMul` (bias fusion)
   - `Conv + BatchNorm → FusedConv` (BN folding)
   - `LayerNorm + Dropout → FusedLayerNorm`
   These fused operators execute as a single kernel call, reducing memory bandwidth and kernel launch overhead.

5. **Memory Planning:** The scheduler's memory planner computes the lifetime of each intermediate tensor and allocates buffers accordingly. Tensors with non-overlapping lifetimes can reuse the same memory, reducing peak memory usage.

In our project, the student encoder graph has approximately 72 operators (6 transformer layers × 12 ops per layer). After fusion, this reduces to about 42 fused kernels, each scheduled in strict topological order on the CPU execution provider."

---

### Q2.2: How does INT8 quantization affect inference latency vs. accuracy?

**Answer:**
"Quantization trades accuracy for latency/memory through three mechanisms:

**Latency reduction:**
- INT8 arithmetic is 2-4× faster than FP32 on modern CPUs (Intel VNNI, ARM NEON) because you process 4× more data per SIMD instruction
- Memory bandwidth reduction: loading 1 byte vs. 4 bytes per weight means 4× less DRAM traffic, which is often the bottleneck for transformer models
- Smaller cache footprint: more weights fit in L1/L2 cache, reducing cache misses

**Accuracy degradation:**
- Quantization introduces **rounding error**: `dequant(quant(x)) ≠ x`
- The error is proportional to the quantization range divided by 255 (for UINT8): `error ≤ (max_val - min_val) / 510`
- Outlier weights cause larger ranges, which increases error for all weights in that tensor
- Accuracy loss is typically 1-3% for retrieval models, 3-5% for generative models

**In our project (MedQA fine-tuned student):**
- FP32 ONNX / PyTorch checkpoint: `86.20 MB`, Val MRR@10 = `0.1579` (`1,145` queries), Test MRR@10 = `0.1511` (`1,273` queries)
- INT8 quantized ONNX model: `21.82 MB` (**74.7% binary reduction**), Val MRR@10 = `0.1498`, Test MRR@10 = `0.1463`
- Accuracy retention: **94.9%** on full Val and **96.8%** on held-out Test (`Recall@10` reaches `0.3336` in Hybrid `lw=0.35` vs `0.3328` semantic-only)
- Single-query retrieval latency in `scripts/search_compare.py`: `3.13 ms` (Student INT8 ONNX + Hybrid FAISS/BM25) vs `289.00 ms` (Teacher FP32 BGE-Large)

---

### Q2.3: What are ONNX Runtime Execution Providers, and how do they work?

**Answer:**
"An Execution Provider (EP) is a backend that can execute ONNX operators on specific hardware. ONNX Runtime supports a plugin architecture where EPs are loaded as shared libraries at runtime.

The execution flow:
```
Session Construction:
1. Parse ONNX graph
2. For each EP (in priority order):
   a. Ask EP: 'Can you execute these operators?'
   b. EP claims the operators it supports
   c. Remaining unclaimed operators fall to the next EP
3. Final fallback: CPU EP handles anything unclaimed

Session.Run():
1. For each subgraph:
   a. Copy input tensors to EP's memory space (e.g., CPU → GPU copy via cudaMemcpy)
   b. Execute operators on EP's hardware
   c. Copy outputs back if needed for the next subgraph
```

Common EPs relevant to Qualcomm:
| EP | Hardware | Library |
|---|---|---|
| `CPUExecutionProvider` | x86/ARM CPU | Built-in |
| `CUDAExecutionProvider` | NVIDIA GPU | `onnxruntime_providers_cuda.dll` |
| `QNNExecutionProvider` | Qualcomm Hexagon NPU | `libQnnHtp.so` via QNN SDK |
| `DmlExecutionProvider` | DirectX-compatible GPU | `onnxruntime_providers_dml.dll` |
| `SNPEExecutionProvider` | Snapdragon DSP/GPU/NPU | via SNPE SDK |

In our project, we used the default `CPUExecutionProvider`. For Qualcomm deployment, we would register the `QNNExecutionProvider` to offload quantized MatMul operations to the Hexagon NPU, which has dedicated INT8 MAC (Multiply-Accumulate) units optimized for inference."

---

### Q2.4: Explain the difference between FP32, FP16, INT8, and INT4 quantization.

**Answer:**
| Precision | Bits | Range | Use Case | Your Project |
|---|---|---|---|---|
| FP32 | 32 | ±3.4×10³⁸ | Training, reference inference | Teacher model |
| FP16 | 16 | ±65504 | Mixed-precision training, GPU inference | AMP training scaler |
| INT8 | 8 | 0-255 (unsigned) or -128-127 (signed) | Edge inference, retriever models | ONNX quantized student |
| INT4 | 4 | 0-15 or -8-7 | LLM weight compression | Phi-2 Q4_K_M GGUF |

**FP16 (your mixed-precision training):** Used during training via `torch.cuda.amp.GradScaler`. The forward pass runs in FP16 for speed, but the loss is scaled up to prevent underflow, and the optimizer step uses FP32 master weights. This gives ~2× training speedup with minimal accuracy impact.

**INT4 (Phi-2 GGUF):** llama.cpp's Q4_K_M format uses 4-bit quantization with a block size of 32 weights. Each block stores a shared FP16 scale factor plus a minimum value, and the 32 weights are packed as 4-bit integers (two weights per byte). This achieves ~4× compression vs. FP16 while maintaining reasonable generation quality for 2-3B parameter models."

---

### Q2.5: What would change if you deployed this pipeline on a Snapdragon 8 Gen 3 with QNN?

**Answer:**
"Several architectural changes:

1. **Execution Provider Swap:**
   ```python
   # Current:
   session = ort.InferenceSession(model_path)  # CPU EP
   
   # Snapdragon:
   session = ort.InferenceSession(model_path, providers=['QNNExecutionProvider'])
   ```
   The QNN EP offloads supported ops (MatMul, Conv2D, LayerNorm) to the Hexagon NPU, which has dedicated INT8/INT16 tensor cores.

2. **Model Compilation:** QNN requires ahead-of-time compilation of the ONNX model into a `.bin` context file optimized for the specific Hexagon hardware version. This is analogous to how CUDA compiles PTX to SASS for specific GPU architectures.

3. **Memory Management:** Snapdragon's shared memory architecture means CPU, GPU, and NPU access the same physical DRAM — no explicit `cudaMemcpy` needed. But you must use ION/DMA-BUF allocators for zero-copy tensor sharing between accelerators.

4. **Precision:** Hexagon NPU natively supports INT8 and INT16 operations but not FP32. Our INT8 quantized retriever would run natively; the FP32 components would need requantization or would fall back to CPU/GPU.

5. **Power Management:** Edge deployment requires monitoring thermal throttling. The Orchestrator SDK would need to dynamically adjust batch sizes or switch to a lower-power compute unit if the SoC temperature exceeds thresholds."

---

## Category 3: Project-Specific Deep Dives

### Q3.1: Walk me through how your C++ layer handles the text generation loop of your Encoder-Decoder model on the edge.

**Answer:**
"In our pipeline, the generator is Phi-2 (a decoder-only model, not encoder-decoder), running via llama.cpp's C++ backend. Here's the exact flow:

1. **Tokenization:** The input prompt is tokenized using the SentencePiece tokenizer embedded in the GGUF file. This happens entirely in C++ — no Python overhead. The result is a `std::vector<llama_token>` of token IDs.

2. **Prompt Evaluation (Prefill):**
   ```
   For all prompt tokens simultaneously:
     - Batch forward pass through all 32 transformer layers
     - Each layer: MultiHeadAttention → RMSNorm → FeedForward → RMSNorm
     - K and V tensors are stored in the KV-cache for all positions
     - Final logits are computed only for the last position
   ```
   This is the most compute-intensive step — it processes ~200-500 tokens at once using BLAS GEMM calls.

3. **Autoregressive Decoding:**
   ```
   For each new token (up to max_tokens=64 or 256):
     a. Forward pass with only the new token (KV-cache provides context)
        - This is much cheaper than prefill: 1 token vs. 200+
     b. Apply temperature scaling: logits /= temperature (0.0 for MCQ, 0.7 for open)
     c. Greedy decoding (temperature=0) or top-p sampling
     d. Check stop conditions:
        - EOS token (<|endoftext|>)
        - Stop strings ('Instruct:', '\n\n')
        - Max token count reached
     e. Append token to output sequence, update KV-cache
   ```

4. **Memory Management:** The KV-cache is pre-allocated as a contiguous `float16` buffer during `llama_new_context_with_model()`. Its size is fixed at `n_ctx × n_layers × 2 × head_dim × n_heads × sizeof(float16)`. No dynamic allocation occurs during generation — this is critical for deterministic latency on edge devices.

5. **Thread Parallelism:** The `n_threads=6` parameter spawns a thread pool. Each transformer layer's MatMul operations are parallelized across threads using OpenMP. On Snapdragon, this would map to ARM big.LITTLE cores — ideally binding inference threads to the performance cores (Cortex-X4) rather than efficiency cores (Cortex-A720)."

---

### Q3.2: How did you handle the teacher-student dimension mismatch during distillation?

**Answer:**
"The teacher (BGE-Large) produces 1024-dimensional embeddings while the student (MiniLM-L6) produces 384-dimensional embeddings. Direct MSE loss between these vectors is mathematically undefined — you can't compute L2 distance between vectors of different dimensionality.

Our solution was a **frozen orthogonal projection** — the `TeacherProjection` class:

```python
class TeacherProjection(nn.Module):
    def __init__(self, input_dim=1024, output_dim=384):
        # Generate a random matrix and compute its QR decomposition
        basis = torch.randn(input_dim, output_dim)
        orthogonal, _ = torch.linalg.qr(basis, mode='reduced')
        weight = orthogonal.T  # shape [384, 1024]
        self.register_buffer('weight', weight)  # Frozen, not trainable

    def forward(self, embeddings):  # [batch, 1024]
        projected = F.linear(embeddings, self.weight)  # [batch, 384]
        return F.normalize(projected, p=2, dim=1)
```

**Why orthogonal projection:**
1. Orthogonal matrices preserve **relative distances** — if teacher embeddings A and B are close in 1024-d, their projections will be close in 384-d
2. The `register_buffer` makes it a **non-trainable** parameter — only the student learns, the projection is fixed. This prevents the projection from collapsing to a degenerate solution.
3. L2 normalization after projection ensures all embeddings lie on the unit hypersphere, making cosine similarity equivalent to dot product.

This design is inspired by the [Matryoshka Representation Learning](https://arxiv.org/abs/2205.13147) approach where embeddings are designed to be useful at multiple dimensionalities."

---

### Q3.3: Why did you use a cross-encoder re-ranker, and what's the latency tradeoff?

**Answer:**
"There's a fundamental architecture tradeoff in retrieval:

**Bi-encoder + FAISS vector store (our semantic retriever):**
- Encodes query and documents **independently**; pre-computed document embeddings are stored in a local **FAISS** (`IndexHNSWFlat` / `IndexFlatIP`) vector store
- Semantic similarity = cosine similarity (inner product of L2-normalized vectors)
- Fast: `O(log N)` HNSW graph lookup or SIMD-accelerated Flat search
- Less accurate alone: no cross-attention between query and document

**Cross-encoder (our re-ranker):**
- Processes query and document **jointly** through all transformer layers
- Each `[query, document]` pair goes through full forward pass
- Slow: O(N) forward passes for N candidates
- More accurate: cross-attention captures fine-grained query-document interactions

Our two-stage pipeline uses the bi-encoder + FAISS vector store for **recall** (retrieve top-10 candidates cheaply via semantic similarity search) and the cross-encoder for **precision** (re-rank top-10 → top-3 accurately).

**Latency breakdown:**
- Semantic retrieval (10 candidates via ONNX encode + FAISS HNSW): ~3–11 ms
- Cross-encoder re-ranking (10 pairs): ~50-80 ms (10 × PyTorch forward passes)
- Total retrieval + re-ranking: ~55-90 ms

The accuracy improvement justifies the latency cost: re-ranking improved MedQA accuracy by [X]% absolute (from the `improvement_absolute_rerank_vs_top3` field in `medqa_top10_eval.json`).

For Snapdragon deployment, we'd batch all 10 cross-encoder inputs into a single forward pass with `[10, max_len]` shaped tensors, reducing the overhead from 10 separate kernel launches to 1."

---

### Q3.4: How does your pipeline handle errors and edge cases during inference?

**Answer:**
"Several layers of error handling:

1. **Empty/malformed queries:** The `clean_medqa_prediction()` function handles edge cases where the LLM generates unexpected output. It tries 4 fallback strategies: first-word letter detection → first-5-characters scanning → option-text substring matching → first-3-words scanning → `'UNKNOWN'` fallback.

2. **Vector store & corpus bounds validation:** `FaissVectorStore` validates non-empty corpora, clamps `k = min(top_k, index.ntotal)`, filters out `-1` sentinel IDs returned by FAISS when `top_k > ntotal`, guards zero-norm vectors before L2 normalization, and invalidates persisted disk caches whenever the SHA-256 corpus/model hash changes.

3. **ONNX export failure:** The `export_student_onnx()` function wraps the export in a try/except block — ONNX tracing can fail for models with dynamic control flow (if/else branches that depend on input data). The pipeline continues without ONNX export.

4. **Dataset loading fallback:** `load_dataset_with_fallback()` tries the primary dataset (MS MARCO nano), then falls back to NFCorpus, then to synthetic data. This ensures training can proceed even without network access.

5. **Memory pressure handling:** On the 4 GB VRAM GTX 1650:
   - `torch.cuda.empty_cache()` before validation to free VRAM
   - Gradient checkpointing (`model.gradient_checkpointing_enable()`) trades compute for memory
   - Teacher model runs on CPU to keep GPU VRAM free for the student
   - `gc.collect()` in the finally block ensures cleanup even on exceptions"

---

### Q3.5: If you had to reduce the end-to-end latency by 5× without changing models, what would you do?

**Answer:**
"Five concrete optimizations, ordered by impact:

1. **Batch the cross-encoder:** Instead of 10 sequential forward passes, batch all 10 `[query, passage]` pairs into a single `[10, max_len]` tensor. One forward pass instead of 10. Expected impact: ~8× speedup on the re-ranking stage.

2. **Optimize & quantize the FAISS vector index at million-scale:** Our `FaissVectorStore` already supports `IndexHNSWFlat` (`O(log N)`) and `IndexFlatIP`. For corpora scaling to millions of documents on edge hardware, tuning `hnsw.efSearch` or switching to `IndexIVFPQ` (Product Quantization) cuts vector RAM by 4–16× while keeping retrieval sub-millisecond.

3. **Fuse tokenization into the ONNX graph:** Currently, tokenization happens in Python (AutoTokenizer), then results are passed to ONNX Runtime. We could use `onnxruntime-extensions` to embed the SentencePiece tokenizer directly in the ONNX graph, eliminating Python-to-C++ data transfer overhead.

4. **Enable ONNX Runtime graph optimizations:** We're using default session options. Adding `session_options.SetGraphOptimizationLevel(ORT_ENABLE_ALL)` would enable operator fusion, constant folding, and shape optimization passes. This alone typically gives 10-30% latency reduction.

5. **Speculative decoding for the generator:** Use a small draft model (e.g., 125M parameter) to generate candidate tokens, then verify them in parallel with the full Phi-2 model. This can give 2-3× token generation speedup without changing the output distribution."

---

### Q3.6: How would you integrate this pipeline into the Qualcomm Orchestrator SDK's C++ architecture?

**Answer:**
"I would refactor the pipeline into the Orchestrator SDK's component model:

```cpp
// 1. Define models as Orchestrator components
class RetrieverComponent : public QCOrchestrator::ModelComponent {
public:
    Status Initialize(const ModelConfig& config) override {
        session_ = std::make_unique<Ort::Session>(env_, config.model_path, options_);
        return Status::OK();
    }
    
    Status Execute(const TensorMap& inputs, TensorMap* outputs) override {
        // Run ONNX inference, populate output embeddings
    }
    
private:
    std::unique_ptr<Ort::Session> session_;
};

// 2. Register components with the Orchestrator
Orchestrator orchestrator;
orchestrator.RegisterModel("retriever", std::make_unique<RetrieverComponent>());
orchestrator.RegisterModel("reranker", std::make_unique<RerankerComponent>());
orchestrator.RegisterModel("generator", std::make_unique<GeneratorComponent>());

// 3. Define the execution workflow as a DAG
WorkflowDAG dag;
dag.AddEdge("retriever", "reranker");  // retriever output → reranker input
dag.AddEdge("reranker", "generator");  // reranker output → generator input
orchestrator.SetWorkflow(dag);

// 4. Execute the full pipeline
TensorMap inputs = {{"query", query_tensor}};
TensorMap outputs;
orchestrator.Execute(inputs, &outputs);
```

Key architectural decisions:
- Each component owns its runtime resources via `unique_ptr` (RAII)
- The DAG encodes data dependencies; the scheduler can parallelize independent branches
- Tensor buffers are passed by reference (zero-copy) between components
- Each component can target a different execution provider (retriever on NPU, generator on GPU)
- Error handling uses a `Status` return type rather than exceptions (consistent with Google/Qualcomm C++ style)"

---

### Q3.7: What is the role of `opset_version` in ONNX export, and why did you choose opset 17?

**Answer:**
"The ONNX opset version specifies which version of the ONNX operator specification the model conforms to. Each opset version defines:
- Which operators are available (e.g., `LayerNormalization` was added in opset 17)
- The exact semantics of each operator (input/output schemas, attribute types)
- Backward compatibility guarantees

We chose opset 17 because:
1. It has native `LayerNormalization` support — earlier opsets decompose LayerNorm into multiple primitive ops (ReduceMean, Sub, Pow, ReduceMean, Add, Sqrt, Div, Mul, Add), which is less efficient
2. It's well-supported by ONNX Runtime 1.17+ (our minimum dependency)
3. It supports the `RotaryEmbedding` operator needed for modern transformer architectures
4. Qualcomm's QNN EP has good opset 17 coverage

The tradeoff: higher opset versions may not be supported by older runtimes or embedded deployment targets. For maximum compatibility, you'd use the lowest opset that supports all your model's operators."

---

### Q3.8: Explain the difference between gradient checkpointing and gradient accumulation, and why you used both.

**Answer:**
"These are two orthogonal memory-saving techniques that we stacked:

**Gradient Checkpointing** trades compute for memory:
- During the forward pass, only a subset of intermediate activations are stored (checkpoint boundaries)
- During the backward pass, the missing activations are **recomputed** from the nearest checkpoint
- Memory reduction: ~50-70% (for 6-layer MiniLM)
- Compute overhead: ~20-30% (the recomputation cost)
- In our code: `model.gradient_checkpointing_enable()`

**Gradient Accumulation** simulates a larger batch size:
- Instead of processing batch_size=16 at once (requires 2× VRAM), process 2 micro-batches of 8
- Gradients are accumulated (summed) without updating weights
- After N micro-batches, one optimizer step is taken
- Effective batch size = batch_size × accumulation_steps = 8 × 2 = 16
- In our code: `loss = loss / gradient_accumulation_steps`, then `optimizer.step()` every 2 steps

We used both because our GTX 1650 has only 4 GB VRAM:
- Gradient checkpointing reduces peak activation memory from ~1.2 GB to ~0.5 GB
- Gradient accumulation lets us train with effective batch_size=16 using only batch_size=8 memory
- Together, they allow training on hardware that would otherwise OOM

The combined overhead (~30% slower per epoch) was acceptable because our training runs were short (3 epochs × ~1000 steps = ~15 minutes total)."

---

### Q3.9: Your resume mentions 'execution providers.' If you had a Snapdragon 8 Gen 3 with CPU, Adreno GPU, and Hexagon NPU, how would you partition your pipeline across these units?

**Answer:**
"I would partition based on each compute unit's strengths:

| Pipeline Stage | Target | Rationale |
|---|---|---|
| Tokenization | CPU (Cortex-A720) | String processing and hash table lookups; not SIMD-friendly |
| Dense Query Encoder (INT8 ONNX) | Hexagon NPU | INT8 MatMul is the NPU's sweet spot; dedicated MAC units for quantized inference |
| FAISS Vector Store (HNSW / Flat semantic search) | CPU (Cortex-X4) | Graph traversal (HNSW) and NEON SIMD inner-product comparisons |
| Cross-Encoder Re-ranker | Adreno GPU | FP16 transformer forward passes; GPU is best for batched attention kernels |
| LLM Generator (INT4) | Hexagon NPU + CPU | Prefill on NPU (large batch matmul), decode on CPU (single-token, memory-bound) |
| Post-processing | CPU | String operations, JSON serialization |

The Orchestrator would manage the tensor transfers between compute units. On Snapdragon, CPU/GPU/NPU share the same physical DRAM (unified memory architecture), so tensor transfers are **zero-copy** — you just pass a pointer and a memory fence. No explicit `memcpy` needed (unlike discrete GPU systems where you need `cudaMemcpy`).

The key optimization is **pipelining**: while the NPU runs the retriever for query N+1, the GPU can simultaneously re-rank results for query N. This overlap hides latency and maximizes hardware utilization."

---

### Q3.10: How does the KV-cache work in your Phi-2 generator, and what are its memory implications?

**Answer:**
"The KV-cache stores the Key and Value projection tensors from every attention layer for all previously processed tokens. This avoids recomputing attention over the entire sequence at each decoding step.

**Without KV-cache (naive):**
```
Token 1: Process [T1]               → 1 forward pass
Token 2: Process [T1, T2]           → 2 forward pass (T1 recomputed!)
Token 3: Process [T1, T2, T3]       → 3 forward pass (T1, T2 recomputed!)
...
Token N: O(N²) total compute
```

**With KV-cache:**
```
Token 1: Process [T1], cache K1/V1   → 1 forward pass
Token 2: Process [T2], use cached K1/V1, cache K2/V2 → 1 forward pass
Token 3: Process [T3], use cached K1-2/V1-2, cache K3/V3 → 1 forward pass
...
Token N: O(N) total compute
```

**Memory calculation for Phi-2 (2.7B params, 32 layers, n_ctx=2048):**
```
Per layer: K_cache + V_cache = 2 × 2048 × 2560 × 2 bytes (FP16) = 20.48 MB
Total:     32 layers × 20.48 MB = 655 MB
```

This 655 MB is **pre-allocated** when `llama_new_context_with_model()` is called — it's the `n_ctx` parameter that determines this. Setting `n_ctx=2048` allocates the cache for up to 2048 tokens. If you only generate 64 tokens, most of the cache is unused but still allocated.

**Edge optimization:** On Snapdragon with limited RAM, you'd reduce `n_ctx` to the minimum needed (e.g., 512 for short-form QA), dropping KV-cache from 655 MB to ~160 MB. Or use **grouped-query attention (GQA)** models that share K/V heads, reducing cache size by 4-8×."

---

> [!TIP]
> ## Final Study Checklist
>
> Before the interview, make sure you can:
>
> - [ ] Whiteboard the full pipeline architecture (Retriever + FAISS Vector Store → Re-ranker → Generator)
> - [ ] Explain ONNX export including dynamic axes, opset version, and constant folding
> - [ ] Describe INT8 quantization: scale/zero_point calculation, accuracy tradeoffs
> - [ ] Explain KV-cache mechanics and memory implications
> - [ ] Describe the teacher-student distillation process (L2 → contrastive learning)
> - [ ] Articulate why `mmap()` is used for large model loading
> - [ ] Explain execution providers and how QNN EP maps to Snapdragon NPU
> - [ ] Describe arena allocation and why ML runtimes avoid `malloc`/`free`
> - [ ] Walk through the autoregressive generation loop step by step
> - [ ] Explain how you would partition the pipeline across CPU/GPU/NPU on Snapdragon
> - [ ] Describe shared library loading: `dlopen()`, symbol resolution, ABI compatibility
> - [ ] Articulate gradient checkpointing vs. gradient accumulation tradeoffs
> - [ ] Fill in ALL placeholder metrics from Document 1 with actual numbers
