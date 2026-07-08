import argparse
import time
from typing import List, Tuple
import numpy as np
import torch
if not hasattr(torch, "float8_e8m0fnu"):
    torch.float8_e8m0fnu = getattr(torch, "float8_e4m3fn", torch.float16)
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer
import onnxruntime as ort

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
    # ONNX inputs are numpy arrays
    encoded = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=128,
        return_tensors="np"
    )
    inputs = {
        "input_ids": encoded["input_ids"],
        "attention_mask": encoded["attention_mask"]
    }
    outputs = session.run(["embeddings"], inputs)
    return outputs[0]

def search(query: str, doc_embeddings: np.ndarray, query_embedding: np.ndarray) -> List[Tuple[int, float]]:
    # Cosine similarities
    similarities = query_embedding @ doc_embeddings.T
    scores = similarities[0]
    indices = np.argsort(scores)[::-1]
    return [(int(idx), float(scores[idx])) for idx in indices]

def main() -> None:
    parser = argparse.ArgumentParser(description="HARNESS-LM Side-by-Side Search Comparison")
    parser.add_argument("--query", default="How does contrastive learning work?", help="Search query")
    parser.add_argument("--teacher-model", default="BAAI/bge-large-en-v1.5", help="Teacher model")
    parser.add_argument("--onnx-student", default="outputs/harness_lm/student_onnx/student_encoder_quantized.onnx", help="Quantized Student ONNX model")
    parser.add_argument("--student-hf", default="outputs/harness_lm/student_hf", help="Student tokenizer directory")
    args = parser.parse_args()

    print("Loading models...")
    teacher_tok, teacher_model = load_teacher(args.teacher_model)
    student_tok = AutoTokenizer.from_pretrained(args.student_hf)
    student_session = load_onnx_student(args.onnx_student)

    print("\nIndexing documents...")
    # Encode corpus
    t0 = time.perf_counter()
    teacher_docs = encode_teacher(DOCUMENTS, teacher_tok, teacher_model)
    teacher_doc_time = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    student_docs = encode_onnx(DOCUMENTS, student_tok, student_session)
    student_doc_time = (time.perf_counter() - t0) * 1000

    print(f"Teacher corpus encoding time: {teacher_doc_time:.2f} ms")
    print(f"Student corpus encoding time: {student_doc_time:.2f} ms")

    print(f"\nRunning Query: '{args.query}'")
    
    # Encode Query
    t0 = time.perf_counter()
    teacher_query = encode_teacher([args.query], teacher_tok, teacher_model)
    teacher_q_time = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    student_query = encode_onnx([args.query], student_tok, student_session)
    student_q_time = (time.perf_counter() - t0) * 1000

    # Search
    teacher_results = search(args.query, teacher_docs, teacher_query)
    student_results = search(args.query, student_docs, student_query)

    print("\n" + "="*50)
    print("TEACHER SEARCH RESULTS (BAAI/bge-large-en-v1.5)")
    print(f"Latency: {teacher_q_time:.2f} ms")
    print("-"*50)
    for rank, (idx, score) in enumerate(teacher_results[:3], 1):
        print(f"{rank}. [Score: {score:.4f}] {DOCUMENTS[idx]}")

    print("\n" + "="*50)
    print("DISTILLED INT8 STUDENT SEARCH RESULTS (MiniLM)")
    print(f"Latency: {student_q_time:.2f} ms")
    print("-"*50)
    for rank, (idx, score) in enumerate(student_results[:3], 1):
        print(f"{rank}. [Score: {score:.4f}] {DOCUMENTS[idx]}")
    print("="*50)

if __name__ == "__main__":
    main()
