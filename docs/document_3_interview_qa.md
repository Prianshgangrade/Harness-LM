# Module 3: High-Yield Interview Q&A (Categorized)

This document provides a bank of highly realistic, engineering-focused interview questions tailored specifically to your **HARNESS-LM** project and edge AI roles at companies like **Qualcomm**. The answers are designed to demonstrate a deep understanding of low-level systems programming, ML runtime optimization, and high-level architectural design.

---

## 1. C/C++ & Systems Programming Questions

### Q: How do you handle memory management during model loading on edge devices where RAM is severely constrained?
**A:** "In edge environments, loading a multi-gigabyte model entirely into heap memory is usually a non-starter. For HARNESS-LM, the generative backend utilizes `llama.cpp`, which leverages memory-mapped files (`mmap`). Instead of allocating RAM and copying the model weights from disk to memory via standard `fread` or stream buffers, `mmap` maps the model file directly into the virtual address space of the process. 

This has two massive benefits for edge deployment: First, it enables zero-copy loading; the OS handles paging chunks of the model into physical RAM only when those specific weights are accessed during inference. Second, it allows the OS to seamlessly evict memory pages if system RAM gets full, preventing Out-Of-Memory (OOM) kills. For the ONNX retriever, we ensure that memory allocation is done via arena allocators provided by ONNX Runtime, which pools memory to prevent fragmentation and reduces the overhead of constant `malloc`/`free` calls during the dynamic sequence lengths of RAG queries."

### Q: When integrating a C++ inference backend like `llama.cpp` with a high-level application (like a Python RAG pipeline), how do you manage shared libraries and cross-boundary data transfers?
**A:** "The integration relies on building the C++ backend as a shared library (`.so` on Linux, `.dll` on Windows) using CMake, and binding it using C-Foreign Function Interfaces (FFI) or `pybind11`. The most critical engineering challenge here is minimizing serialization and data copying across the language boundary. 

When Python sends a tokenized prompt to the C++ backend, we don't want to copy that array multiple times. We pass pointers to the underlying contiguous memory buffers (e.g., NumPy arrays or PyTorch tensors) directly to the C++ runtime. We must strictly ensure ABI (Application Binary Interface) compatibility and guarantee that the garbage collector in Python doesn't free the memory while the C++ asynchronous generation loop is executing. We handle this by explicitly pinning memory and managing lifecycle ownership on the C++ side until the final output string buffer is yielded back."

### Q: You mentioned deploying on both Windows/Linux and targeting edge architectures. What are the main cross-platform execution issues you've encountered at the C++ layer?
**A:** "Cross-platform edge deployment primarily exposes issues with hardware abstraction, specifically SIMD (Single Instruction, Multiple Data) intrinsics. A matrix multiplication loop written using Intel AVX/AVX2 intrinsics for a Windows/Linux x86 machine will not compile for an ARM-based edge device like a Snapdragon processor. 

To handle this, the C++ backend utilizes compile-time branching macros (`#ifdef __ARM_NEON` vs `#ifdef __AVX2__`) to route the execution to the correct hardware-specific implementation. Additionally, there are strict memory alignment requirements; for instance, AVX instructions often require 32-byte memory alignment. If memory allocated on an ARM device isn't properly aligned when executing NEON instructions, it can result in silent performance degradation or segfaults. Finally, standard library differences—like how threads and mutexes are scheduled between MSVC and GCC/Clang—require careful use of `<thread>` abstractions to ensure the thread pool for matrix operations doesn't thrash the OS scheduler."

---

## 2. ML Runtime & Optimization Questions

### Q: Explain how ONNX Runtime (ORT) execution providers work. How do you ensure the execution graph runs efficiently on hardware accelerators like an NPU or DSP?
**A:** "ONNX Runtime uses a modular architecture where the core engine orchestrates execution, but the actual computation is delegated to hardware-specific Execution Providers (EPs)—like the QNN (Qualcomm Neural Network) EP for Snapdragon NPUs, or CUDA/TensorRT for Nvidia GPUs. 

When ORT loads the INT8 Student MiniLM model, it performs a process called graph partitioning. It traverses the computation graph and asks the target EP, 'Which of these nodes can you execute?' The EP claims the nodes it supports (e.g., INT8 MatMuls). ORT then partitions the graph into subgraphs. The critical engineering task here is avoiding 'fallback to CPU'. If a specific activation function in our retriever isn't supported by the NPU, ORT slices the graph, moves data from NPU memory to CPU memory, computes the activation, and moves it back. This memory bandwidth overhead can completely destroy latency gains. To optimize this, we sometimes have to fuse nodes or replace unsupported ops with mathematical equivalents during the ONNX export phase to ensure the *entire* subgraph stays on the accelerator."

### Q: You achieved a ~75% size reduction with INT8 quantization on the embedding model. How does post-training quantization work under the hood, and why doesn't it catastrophically degrade your MRR@10 accuracy?
**A:** "Post-Training Quantization (PTQ) maps floating-point 32-bit (FP32) weights to 8-bit integers. We use an affine quantization scheme where the real value $r$ is approximated by $r = S \times (q - Z)$, where $S$ is the FP32 scale factor and $Z$ is the integer zero-point. 

We used a calibration dataset during export. The engine passes representative inputs through the model to observe the dynamic range (min/max) of activations. Instead of naive min/max scaling—which is highly vulnerable to outliers causing precision collapse—we use Kullback-Leibler (KL) divergence to find a threshold that minimizes the information loss between the FP32 distribution and the quantized INT8 distribution. The reason our MRR@10 only dropped minimally (maintaining 0.53) is that semantic similarity search in our FAISS vector store relies on the relative cosine similarity (inner product of L2-normalized vectors), not the absolute magnitude. As long as the *direction* of the embedding vector is preserved, the relative ranking of documents remains highly accurate."

### Q: Why did you choose 4-bit GGUF quantization for the generative LLM (Phi-2) but INT8 for the retriever?
**A:** "This comes down to the fundamental performance bottlenecks of the respective architectures. Autoregressive LLMs like Phi-2 are heavily **memory bandwidth bound** during the generation phase (decoding). Every single token generated requires fetching the entire model weight matrix from RAM to the compute units. By crushing the weights to 4-bit GGUF, we drastically reduce the bytes-per-parameter transfer rate, directly translating to higher tokens-per-second, even with the slight overhead of de-quantizing to FP16 in registers before computation.

Conversely, embedding models process the entire document at once (pre-filling). They are **compute-bound**. The matrix operations are massive. INT8 is natively supported by almost all integer vector units (like AVX-VNNI or ARM DOT instructions), allowing us to execute INT8 matrix multiplications directly without de-quantizing, maximizing compute throughput. Going down to 4-bit on an encoder model often results in severe representation collapse because the final pooling layer requires high precision to project a meaningful dense vector."

---

## 3. Project-Specific Deep Dives (HARNESS-LM)

### Q: Walk me through exactly how your C++ layer handles the text generation loop of the Phi-2 model on the edge. Don't skip the details.
**A:** "The generation loop is divided into two distinct phases: Pre-filling and Autoregressive Decoding.

1.  **Pre-filling (Prompt Processing):** When the RAG pipeline passes the retrieved context and user query, the C++ layer first tokenizes the string. We allocate the KV (Key-Value) Cache based on the maximum context window. The engine processes all input tokens in parallel. It computes the self-attention Keys and Values for the prompt and writes them directly into the KV Cache memory. This phase is compute-heavy (matrix-matrix multiplication).
2.  **Autoregressive Loop:** To generate the first new token, the model outputs a logits vector over the vocabulary. We apply a temperature/top-p sampling algorithm to select the token ID. 
3.  **KV Cache Updating:** For the next token, we *do not* recompute the entire prompt. We only pass the newly generated single token into the model. The model computes the Key and Value for just this single token, appends it to the KV Cache, and then performs attention using the *entire* cached sequence (matrix-vector multiplication). 
4.  **Termination:** This loop continues until the sampler selects the End-Of-Sequence (EOS) token or we hit the hard-coded max token limit. The C++ layer then decodes the integer IDs back to a UTF-8 string and yields it to the Python wrapper."

### Q: You distilled a 335M parameter teacher into a 22.8MB student. Explain the architecture of this two-phase distillation process.
**A:** "Distilling a dense retriever requires aligning the high-dimensional latent space of the student to the teacher. 
**Phase 1 is L2 Alignment:** We pass the same corpus chunks through both the 335M BGE-Large (Teacher) and the MiniLM (Student). We use Mean Squared Error (MSE) loss strictly on the output embedding vectors. Because the Teacher outputs 1024-dimensional vectors and the Student outputs 384-dimensional vectors, we insert a linear projection layer on the student's output to match the dimensions before calculating the loss. This forces the student to roughly mimic the teacher's vector space.
**Phase 2 is Contrastive Learning:** Simple MSE isn't enough for search tasks. We fine-tune using InfoNCE (Normalized Temperature-scaled Cross Entropy) loss. We feed the student a query, a positive document, and several hard-negative documents (documents the teacher thought were relevant, but are actually wrong). The loss function explicitly penalizes the student if the dot-product similarity between the query and the hard-negative is too close to the positive. This creates sharp boundaries in the embedding space, making the lightweight model highly discriminative."

### Q: How did you profile the latency of your pipeline, and what systemic bottlenecks did you identify when moving to the edge?
**A:** "I built a profiling dashboard using Streamlit that tracks two distinct metrics: Time-To-First-Token (TTFT) and Inter-Token Latency. 

When profiling the RAG pipeline, I noticed TTFT was unexpectedly high. By inserting high-resolution timers (`std::chrono` in C++ and `time.perf_counter` in Python), I identified that the bottleneck wasn't the LLM's pre-fill phase, but the ONNX runtime initialization and data-transfer overhead during retrieval. Creating the ORT Session and allocating the input tensors for the INT8 student model on every query was causing a ~150ms delay. 

I optimized this by keeping the ORT Session persistent in memory across queries and utilizing ORT's `IOBinding` API. IOBinding allows us to pin the input/output tensors directly in the memory space of the hardware accelerator, avoiding the implicit host-to-device memory copies that normally happen when moving strings from Python into the ONNX execution provider. This optimization shaved our retrieval latency down significantly, matching the 10-15x speedup target."

### Q: Why did you choose FAISS (`IndexHNSWFlat` / `IndexFlatIP`) for your vector store instead of a server-based vector database like Qdrant or Milvus, and does it still fit edge constraints?
**A:** "Yes — `faiss-cpu` is an in-process C++ library with zero network overhead and no background database server process, making it ideal for offline edge deployment alongside ONNX Runtime and `llama.cpp`. In `src/harness_lm/vector_store.py`, we L2-normalize all 384-d embeddings and use `METRIC_INNER_PRODUCT` so FAISS performs exact or `O(log N)` HNSW cosine semantic similarity search via CPU SIMD (AVX2 on x86, NEON on ARM), fused with Okapi BM25 lexical search via Reciprocal Rank Fusion (RRF) for exact medical keywords. We also persist `index.faiss` and `metadata.json` to disk with a SHA-256 fingerprint of the corpus and ONNX model signature so edge devices don't waste battery and startup time re-encoding unchanged documents."
