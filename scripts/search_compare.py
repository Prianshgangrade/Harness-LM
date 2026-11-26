import argparse
import time
from typing import List
import numpy as np
import torch
if not hasattr(torch, "float8_e8m0fnu"):
    torch.float8_e8m0fnu = getattr(torch, "float8_e4m3fn", torch.float16)
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer
import onnxruntime as ort

from harness_lm.onnx_utils import encode_onnx_texts, resolve_default_student_paths
from harness_lm.vector_store import FaissVectorStore, RetrievalMode

# Sample documents for search testing
DOCUMENTS = [
    "Vector search and dense retrieval use neural representations to locate relevant materials.",
    "Contrastive learning matches positive examples together while pushing negative examples away.",
    "ONNX models are optimized for edge devices and mobile phones, maximizing inference speed.",
    "Dynamic quantization converts weights to INT8 to save model size and memory usage.",
    "MS MARCO is a passage retrieval dataset based on real queries from Microsoft Bing search.",
    "Cooking recipes usually involve fresh ingredients, cooking times, and step-by-step instructions.",
    "Organic farming avoids synthetic fertilizers and pesticides to grow crops naturally.",
    "Artificial intelligence is transforming industries through automated reasoning and deep neural nets.",
]

def load_teacher(model_name: str):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).eval()
    return tokenizer, model

def load_onnx_student(model_path: str):
    session = ort.InferenceSession(model_path)
    return session

def encode_teacher(texts: List[str], tokenizer, model) -> np.ndarray:
    encoded = tokenizer(texts, padding=True, truncation=True, max_length=128, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**encoded)
        # Mean pooling
        attention_mask = encoded["attention_mask"]
        mask = attention_mask.unsqueeze(-1).type_as(outputs.last_hidden_state)
        summed = (outputs.last_hidden_state * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1.0)
        pooled = summed / counts
        normalized = F.normalize(pooled, p=2, dim=1)
    return normalized.cpu().numpy()

def encode_onnx(texts: List[str], tokenizer, session) -> np.ndarray:
    return encode_onnx_texts(texts, tokenizer, session, max_length=256)

def main() -> None:
    default_onnx, default_hf = resolve_default_student_paths()
    parser = argparse.ArgumentParser(description="HARNESS-LM Side-by-Side Search Comparison")
    parser.add_argument("--query", default="How does contrastive learning work?", help="Search query")
    parser.add_argument("--teacher-model", default="BAAI/bge-large-en-v1.5", help="Teacher model")
    parser.add_argument("--onnx-student", default=default_onnx, help="Quantized Student ONNX model")
    parser.add_argument("--student-hf", default=default_hf, help="Student tokenizer directory")
    parser.add_argument("--index-type", choices=["hnsw", "flat"], default="hnsw", help="FAISS vector index type")
    parser.add_argument("--retrieval-mode", choices=["hybrid", "semantic", "bm25"], default="hybrid", help="Retrieval mode")
    args = parser.parse_args()

    print("Loading models...")
    teacher_tok, teacher_model = load_teacher(args.teacher_model)
    student_tok = AutoTokenizer.from_pretrained(args.student_hf)
    student_session = load_onnx_student(args.onnx_student)

    print(f"\nIndexing documents into FAISS ({args.index_type.upper()}) + BM25 vector stores...")
    # Encode corpus and build FAISS + BM25 stores
    t0 = time.perf_counter()
    teacher_docs = encode_teacher(DOCUMENTS, teacher_tok, teacher_model)
    teacher_store = FaissVectorStore(index_type=args.index_type).build(DOCUMENTS, teacher_docs)
    teacher_doc_time = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    student_docs = encode_onnx(DOCUMENTS, student_tok, student_session)
    student_store = FaissVectorStore(index_type=args.index_type).build(DOCUMENTS, student_docs)
    student_doc_time = (time.perf_counter() - t0) * 1000

    print(f"Teacher corpus encoding + indexing time: {teacher_doc_time:.2f} ms")
    print(f"Student corpus encoding + indexing time: {student_doc_time:.2f} ms")

    print(f"\nRunning Query: '{args.query}' (mode={args.retrieval_mode})")
    
    # Encode Query & Search FAISS/BM25 vector store
    t0 = time.perf_counter()
    teacher_query = encode_teacher([args.query], teacher_tok, teacher_model)
    teacher_results = teacher_store.search(teacher_query, top_k=3, query_text=args.query, mode=args.retrieval_mode)
    teacher_q_time = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    student_query = encode_onnx([args.query], student_tok, student_session)
    student_results = student_store.search(student_query, top_k=3, query_text=args.query, mode=args.retrieval_mode)
    student_q_time = (time.perf_counter() - t0) * 1000

    print("\n" + "="*50)
    print(f"TEACHER SEARCH RESULTS (BAAI/bge-large-en-v1.5 | FAISS {args.index_type.upper()} | {args.retrieval_mode})")
    print(f"Latency: {teacher_q_time:.2f} ms")
    print("-"*50)
    for rank, item in enumerate(teacher_results, 1):
        print(f"{rank}. [Score: {item['score']:.4f} | Cos: {item['semantic_score']:.4f} | BM25: {item['bm25_score']:.2f}] {item['text']}")

    print("\n" + "="*50)
    print(f"DISTILLED INT8 STUDENT SEARCH RESULTS (MiniLM | FAISS {args.index_type.upper()} | {args.retrieval_mode})")
    print(f"Latency: {student_q_time:.2f} ms")
    print("-"*50)
    for rank, item in enumerate(student_results, 1):
        print(f"{rank}. [Score: {item['score']:.4f} | Cos: {item['semantic_score']:.4f} | BM25: {item['bm25_score']:.2f}] {item['text']}")
    print("="*50)

if __name__ == "__main__":
    main()
