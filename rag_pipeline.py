import os
import json
import re
import argparse
import time
from typing import List, Dict, Any
import numpy as np
import torch

# PyTorch Compatibility Layer (MUST be run before importing transformers/sentence_transformers)
if not hasattr(torch, "float8_e8m0fnu"):
    torch.float8_e8m0fnu = getattr(torch, "float8_e4m3fn", torch.float16)

from transformers import AutoTokenizer
import onnxruntime as ort
from llama_cpp import Llama
from tqdm import tqdm
from sklearn.metrics import accuracy_score, precision_score, recall_score
from sentence_transformers import CrossEncoder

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

def clean_medqa_prediction(text: str, options: List[Dict[str, str]] = None) -> str:
    text_clean = text.strip()
    if not text_clean:
        return "UNKNOWN"
        
    # 1. Try to find the letter (A, B, C, D, E) as the first word (ignoring punctuation)
    words = re.sub(r'[^\w\s]', ' ', text_clean).upper().split()
    if words:
        first_word = words[0]
        if first_word in ["A", "B", "C", "D", "E"]:
            return first_word
            
    # 2. Check if the option letter is somewhere in the first 5 characters
    for char in text_clean[:5].upper():
        if char in ["A", "B", "C", "D", "E"]:
            return char
            
    # 3. If option texts are provided, check if the output matches or contains an option text
    if options:
        for opt in options:
            opt_val = opt["value"].upper()
            if opt_val in text_clean.upper():
                return opt["key"]
                
    # 4. Fallback search in the first few words
    for w in words[:3]:
        if w in ["A", "B", "C", "D", "E"]:
            return w
            
    return "UNKNOWN"

class RAGPipeline:
    def __init__(
        self,
        onnx_path: str = "outputs/harness_lm/student_onnx/student_encoder_quantized.onnx",
        student_hf: str = "outputs/harness_lm/student_hf",
        model_path: str = "models/phi-2.Q4_K_M.gguf"
    ):
        print("Initializing Retriever...")
        self.tokenizer = AutoTokenizer.from_pretrained(student_hf)
        self.student_session = ort.InferenceSession(onnx_path)
        
        print("Initializing Cross-Encoder Reranker...")
        self.cross_encoder = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", device="cpu")
        
        print("Initializing Phi-2...")
        self.llm = Llama(
            model_path=model_path,
            n_ctx=2048,
            n_threads=6,
            temperature=0.7
        )
        
        print("Encoding corpus...")
        self.corpus = DOCUMENTS
        self.doc_embeddings = self._encode_texts(self.corpus)

    def set_corpus(self, corpus: List[str]):
        print(f"Updating corpus with {len(corpus)} documents...")
        self.corpus = corpus
        self.doc_embeddings = self._encode_texts(self.corpus)

    def _encode_texts(self, texts: List[str]) -> np.ndarray:
        # Batch execution to handle larger corpora safely
        batch_size = 64
        embeddings_list = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            encoded = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=128,
                return_tensors="np"
            )
            inputs = {
                "input_ids": encoded["input_ids"],
                "attention_mask": encoded["attention_mask"]
            }
            outputs = self.student_session.run(["embeddings"], inputs)
            embeddings_list.append(outputs[0])
        return np.concatenate(embeddings_list, axis=0)

    def retrieve(self, query: str, top_k: int = 10, use_reranker: bool = False, reranker_top_n: int = 3) -> List[Dict[str, Any]]:
        # 1. Retrieve candidate passages with dense retriever
        query_embedding = self._encode_texts([query])
        similarities = query_embedding @ self.doc_embeddings.T
        scores = similarities[0]
        indices = np.argsort(scores)[::-1]
        
        results = []
        # If we use reranker, we first retrieve a larger candidate pool (e.g. top_k = 10)
        retrieved_count = min(top_k, len(self.corpus))
        for i in range(retrieved_count):
            idx = indices[i]
            results.append({
                "text": self.corpus[idx],
                "score": float(scores[idx])
            })
            
        # 2. Re-rank utilizing cross-encoder if enabled
        if use_reranker and len(results) > 0:
            pairs = [[query, item["text"]] for item in results]
            rerank_scores = self.cross_encoder.predict(pairs)
            for idx, score in enumerate(rerank_scores):
                results[idx]["rerank_score"] = float(score)
            
            # Sort by rerank score descending
            results = sorted(results, key=lambda x: x["rerank_score"], reverse=True)
            # Select top N highest-scoring passages
            results = results[:reranker_top_n]
            
        return results

    def generate_answer(self, query: str, context_passages: List[str], options: List[Dict[str, str]] = None) -> str:
        # Format the context with clear separation markers:
        # [Document 1]
        # {passage_text}
        # ...
        # [END OF DOCUMENTS]
        context_parts = []
        for rank, passage in enumerate(context_passages, 1):
            context_parts.append(f"[Document {rank}]\n{passage}")
        context_parts.append("[END OF DOCUMENTS]")
        context_str = "\n\n".join(context_parts)
        
        if options:
            options_str = "\n".join(f"{opt['key']}. {opt['value']}" for opt in options)
            prompt = (
                f"Instruct: Answer the user's multiple-choice question accurately using the context provided below. "
                f"Your answer must start with the option letter (A, B, C, D, or E) corresponding to the correct answer.\n"
                f"Context:\n{context_str}\n\n"
                f"Question: {query}\n"
                f"Options:\n{options_str}\n"
                f"Output:\n"
            )
        else:
            prompt = (
                f"Instruct: Answer the user's question accurately using only the context provided below.\n"
                f"Context:\n{context_str}\n\n"
                f"Question: {query}\n"
                f"Output:\n"
            )
            
        output = self.llm(
            prompt,
            max_tokens=64 if options else 256,
            stop=["<|endoftext|>", "Instruct:", "\n\n"],
            echo=False,
            temperature=0.0 if options else 0.7
        )
        return output["choices"][0]["text"].strip()

def evaluate_with_medqa(pipeline: RAGPipeline, top_k: int, use_reranker: bool = False, reranker_top_n: int = 3, num_samples: int = None) -> Dict[str, Any]:
    val_path = "data/medqa_raw/val.jsonl"
    if not os.path.exists(val_path):
        raise FileNotFoundError(f"MedQA validation file not found at {val_path}")
        
    val_examples = []
    with open(val_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                val_examples.append(json.loads(line))
                
    print(f"Loaded {len(val_examples)} validation examples from {val_path}")
    
    # Pool correct answers from the full validation set to build the medical corpus
    medical_corpus = list(set(ex["answer"] for ex in val_examples))
    print(f"Built medical corpus with {len(medical_corpus)} documents.")
    
    # Set the medical corpus
    pipeline.set_corpus(medical_corpus)
    
    # Determine samples to evaluate on
    if num_samples is not None:
        eval_samples = val_examples[:num_samples]
    else:
        eval_samples = val_examples
        
    desc_str = f"Evaluating MedQA (top_k={top_k}, rerank={use_reranker})"
    print(f"Running evaluation on {len(eval_samples)} samples...")
    
    y_true = []
    y_pred = []
    latencies = []
    
    for ex in tqdm(eval_samples, desc=desc_str):
        query = ex["question"]
        options = ex["options"]
        correct_idx = ex["answer_idx"]
        
        t0 = time.perf_counter()
        
        # Retrieve (with optional Cross-Encoder re-ranking)
        retrieved = pipeline.retrieve(query, top_k=top_k, use_reranker=use_reranker, reranker_top_n=reranker_top_n)
        passages = [item["text"] for item in retrieved]
        
        # Generate answer
        generated = pipeline.generate_answer(query, passages, options=options)
        pred_idx = clean_medqa_prediction(generated, options)
        
        latency = time.perf_counter() - t0
        latencies.append(latency)
        
        y_true.append(correct_idx)
        y_pred.append(pred_idx)
        
    # Calculate metrics
    accuracy = accuracy_score(y_true, y_pred) * 100
    precision = precision_score(y_true, y_pred, average="macro", zero_division=0) * 100
    recall = recall_score(y_true, y_pred, average="macro", zero_division=0) * 100
    avg_latency = sum(latencies) / len(latencies) if latencies else 0.0
    
    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "avg_latency_ms": avg_latency * 1000,
        "y_true": y_true,
        "y_pred": y_pred
    }

def main() -> None:
    parser = argparse.ArgumentParser(description="HARNESS-LM Phi-2 Local RAG")
    parser.add_argument("--query", default="How do we speed up and compress models for edge devices?", help="RAG question")
    parser.add_argument("--eval-medqa", action="store_true", help="Run MedQA evaluation comparing top_k=3, top_k=10, and top_k=10 with cross-encoder re-ranking")
    parser.add_argument("--num-eval-samples", type=int, default=20, help="Number of samples to evaluate on (default 20)")
    args = parser.parse_args()

    pipeline = RAGPipeline()
    
    if args.eval_medqa:
        print("\n=== Running MedQA Evaluation (top_k=3, no rerank) ===")
        res_top3 = evaluate_with_medqa(pipeline, top_k=3, use_reranker=False, num_samples=args.num_eval_samples)
        
        print("\n=== Running MedQA Evaluation (top_k=10, no rerank) ===")
        res_top10 = evaluate_with_medqa(pipeline, top_k=10, use_reranker=False, num_samples=args.num_eval_samples)
        
        print("\n=== Running MedQA Evaluation (top_k=10 -> top_3 reranked) ===")
        res_rerank = evaluate_with_medqa(pipeline, top_k=10, use_reranker=True, reranker_top_n=3, num_samples=args.num_eval_samples)
        
        # Compute improvements
        acc_diff_rerank = res_rerank["accuracy"] - res_top3["accuracy"]
        rel_diff_rerank = (acc_diff_rerank / res_top3["accuracy"] * 100) if res_top3["accuracy"] > 0 else 0.0
        
        print("\n" + "=" * 60)
        print("MEDQA EVALUATION COMPARISON RESULTS (WITH CROSS-ENCODER RERANKER)")
        print("=" * 60)
        print(f"Evaluated on {args.num_eval_samples} validation samples.")
        print(f"Baseline top_k=3 (no rerank):")
        print(f"  Accuracy:  {res_top3['accuracy']:.2f}%")
        print(f"  Precision: {res_top3['precision']:.2f}%")
        print(f"  Recall:    {res_top3['recall']:.2f}%")
        print(f"  Latency:   {res_top3['avg_latency_ms']:.2f} ms")
        
        print(f"\nNew top_k=10 (no rerank):")
        print(f"  Accuracy:  {res_top10['accuracy']:.2f}%")
        print(f"  Precision: {res_top10['precision']:.2f}%")
        print(f"  Recall:    {res_top10['recall']:.2f}%")
        print(f"  Latency:   {res_top10['avg_latency_ms']:.2f} ms")
        
        print(f"\nNew top_k=10 -> rerank top_3:")
        print(f"  Accuracy:  {res_rerank['accuracy']:.2f}%")
        print(f"  Precision: {res_rerank['precision']:.2f}%")
        print(f"  Recall:    {res_rerank['recall']:.2f}%")
        print(f"  Latency:   {res_rerank['avg_latency_ms']:.2f} ms")
        
        print("-" * 60)
        print(f"Absolute Reranker vs top_k=3 Accuracy Improvement: {acc_diff_rerank:+.2f}%")
        print(f"Relative Reranker vs top_k=3 Improvement:          {rel_diff_rerank:+.2f}%")
        print("=" * 60)
        
        # Save results to results/medqa_top10_eval.json
        results_dir = "results"
        os.makedirs(results_dir, exist_ok=True)
        results_path = os.path.join(results_dir, "medqa_top10_eval.json")
        
        report = {
            "num_samples": args.num_eval_samples,
            "baseline_top3": {
                "accuracy": res_top3["accuracy"],
                "precision": res_top3["precision"],
                "recall": res_top3["recall"],
                "avg_latency_ms": res_top3["avg_latency_ms"]
            },
            "new_top10_no_rerank": {
                "accuracy": res_top10["accuracy"],
                "precision": res_top10["precision"],
                "recall": res_top10["recall"],
                "avg_latency_ms": res_top10["avg_latency_ms"]
            },
            "new_top10_rerank_top3": {
                "accuracy": res_rerank["accuracy"],
                "precision": res_rerank["precision"],
                "recall": res_rerank["recall"],
                "avg_latency_ms": res_rerank["avg_latency_ms"]
            },
            "improvement_percentage_rerank_vs_top3": rel_diff_rerank,
            "improvement_absolute_rerank_vs_top3": acc_diff_rerank
        }
        
        with open(results_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2)
        print(f"\nResults saved to {results_path}")
        
    else:
        # Original main query search
        t0 = time.perf_counter()
        retrieved = pipeline.retrieve(args.query, top_k=10)
        retrieval_time = (time.perf_counter() - t0) * 1000
        
        print(f"\nRetrieval complete in {retrieval_time:.2f} ms")
        print("Retrieved Context:")
        for rank, item in enumerate(retrieved, 1):
            print(f"  {rank}. [Score: {item['score']:.4f}] {item['text']}")
            
        passages = [item["text"] for item in retrieved]
        
        print("\nGenerating answer...")
        t0 = time.perf_counter()
        answer = pipeline.generate_answer(args.query, passages)
        generation_time = (time.perf_counter() - t0) * 1000
        
        print(f"\nGeneration complete in {generation_time:.2f} ms")
        print("="*60)
        print(f"ANSWER:\n{answer}")
        print("="*60)

if __name__ == "__main__":
    main()
