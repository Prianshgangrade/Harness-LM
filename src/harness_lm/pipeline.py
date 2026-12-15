"""End-to-end HARNESS-LM RAG pipeline combining ONNX INT8 retrieval, FAISS+BM25 hybrid search, Cross-Encoder re-ranking, and Phi-2 GGUF generation."""

from __future__ import annotations

import argparse
import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

# Pre-load PyArrow & Pandas before PyTorch on Windows to avoid arrow.dll 0xc0000005 init conflicts.
try:
    import pyarrow  # noqa: F401
    import pandas  # noqa: F401
except ImportError:
    pass

import torch

# PyTorch Compatibility Layer (MUST be run before importing transformers/sentence_transformers)
if not hasattr(torch, "float8_e8m0fnu"):
    torch.float8_e8m0fnu = getattr(torch, "float8_e4m3fn", torch.float16)

import onnxruntime as ort
from llama_cpp import Llama
from sentence_transformers import CrossEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score
from tqdm import tqdm
from transformers import AutoTokenizer

from harness_lm.onnx_utils import encode_onnx_texts, resolve_default_student_paths
from harness_lm.vector_store import (
    FaissVectorStore,
    IndexType,
    RetrievalMode,
    assess_retrieval_confidence,
    build_model_signature,
)

DEMO_DOCUMENTS = [
    "Vector search and dense retrieval use neural representations to locate relevant materials.",
    "Contrastive learning matches positive examples together while pushing negative examples away.",
    "ONNX models are optimized for edge devices and mobile phones, maximizing inference speed.",
    "Dynamic quantization converts weights to INT8 to save model size and memory usage.",
    "MS MARCO is a passage retrieval dataset based on real queries from Microsoft Bing search.",
    "Cooking recipes usually involve fresh ingredients, cooking times, and step-by-step instructions.",
    "Organic farming avoids synthetic fertilizers and pesticides to grow crops naturally.",
    "Artificial intelligence is transforming industries through automated reasoning and deep neural nets.",
]


def load_medqa_passages(val_path: str = "data/medqa_raw/val.jsonl", max_docs: Optional[int] = None) -> List[str]:
    """Load MedQA validation examples formatted as self-contained Question + Answer clinical passages."""
    if not os.path.exists(val_path):
        raise FileNotFoundError(f"MedQA validation file not found at {val_path}")

    passages: List[str] = []
    with open(val_path, "r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            item = json.loads(line)
            passages.append(f"Clinical Case: {item['question']} | Correct Answer: {item['answer']}")
            if max_docs is not None and len(passages) >= max_docs:
                break
    return passages


def clean_medqa_prediction(text: str, options: Optional[List[Dict[str, str]]] = None) -> str:
    """Extract normalized MCQ option letter (A-E) from Phi-2 generation output."""
    text_clean = text.strip()
    if not text_clean:
        return "UNKNOWN"

    words = re.sub(r"[^\w\s]", " ", text_clean).upper().split()
    if words and words[0] in ("A", "B", "C", "D", "E"):
        return words[0]

    for char in text_clean[:5].upper():
        if char in ("A", "B", "C", "D", "E"):
            return char

    if options:
        for opt in options:
            if opt["value"].upper() in text_clean.upper():
                return opt["key"]

    for word in words[:3]:
        if word in ("A", "B", "C", "D", "E"):
            return word

    return "UNKNOWN"


class RAGPipeline:
    """Multi-stage local RAG orchestrator: ONNX Encoder -> FAISS/BM25 -> Cross-Encoder -> Phi-2."""

    def __init__(
        self,
        onnx_path: Optional[str] = None,
        student_hf: Optional[str] = None,
        model_path: str = "models/phi-2.Q4_K_M.gguf",
        index_dir: Optional[str] = "outputs/harness_lm/faiss_index",
        index_type: IndexType = "hnsw",
        retrieval_mode: RetrievalMode = "hybrid",
        max_length: int = 256,
        min_semantic_confidence: float = 0.40,
        force_rebuild_index: bool = False,
    ) -> None:
        default_onnx, default_hf = resolve_default_student_paths()
        onnx_path = onnx_path or default_onnx
        student_hf = student_hf or default_hf
        if not Path(student_hf).exists():
            raise FileNotFoundError(
                f"Student tokenizer directory not found at '{student_hf}'."
            )
        if not Path(onnx_path).exists():
            raise FileNotFoundError(
                f"Quantized student ONNX model not found at '{onnx_path}'."
            )
        if not Path(model_path).exists():
            raise FileNotFoundError(
                f"Phi-2 GGUF model not found at '{model_path}'. "
                "Download it first by running: python scripts/download_model.py"
            )

        print("Initializing Retriever...")
        self.tokenizer = AutoTokenizer.from_pretrained(student_hf)
        self.student_session = ort.InferenceSession(onnx_path)
        self.model_signature = build_model_signature(onnx_path, Path(student_hf) / "tokenizer.json")
        self.default_index_dir = index_dir
        self.index_type: IndexType = index_type
        self.retrieval_mode: RetrievalMode = retrieval_mode
        self.max_length = max_length
        self.min_semantic_confidence = min_semantic_confidence
        self.vector_store: Optional[FaissVectorStore] = None

        print("Initializing Cross-Encoder Reranker...")
        self.cross_encoder = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", device="cpu")

        print("Initializing Phi-2...")
        self.llm = Llama(
            model_path=model_path,
            n_ctx=2048,
            n_threads=6,
            temperature=0.7,
        )
        self._llm_lock = threading.Lock()

        print("Indexing corpus in FAISS vector store...")
        self.corpus = DEMO_DOCUMENTS
        self.set_corpus(
            self.corpus,
            index_dir=self.default_index_dir,
            force_rebuild=force_rebuild_index,
        )

    def set_corpus(
        self,
        corpus: List[str],
        index_dir: Optional[str] = None,
        force_rebuild: bool = False,
    ) -> None:
        """Index or reload a document corpus in the persistent FAISS + BM25 vector store."""
        if (
            not force_rebuild
            and self.vector_store is not None
            and self.vector_store.matches(
                corpus,
                model_signature=self.model_signature,
                index_type=self.index_type,
            )
        ):
            self.corpus = self.vector_store.documents
            return

        target_dir = index_dir if index_dir is not None else self.default_index_dir
        print(f"Preparing FAISS ({self.index_type.upper()}) + BM25 index for {len(corpus)} documents...")
        store, loaded_from_cache = FaissVectorStore.load_or_build(
            documents=corpus,
            encode_fn=self._encode_texts,
            index_dir=target_dir,
            index_type=self.index_type,
            model_signature=self.model_signature,
            force_rebuild=force_rebuild,
        )
        self.vector_store = store
        self.corpus = store.documents
        if loaded_from_cache and target_dir:
            print(f"Loaded persisted FAISS index from {target_dir} ({len(self.corpus)} vectors).")
        elif target_dir:
            print(f"Built and saved FAISS index to {target_dir} ({len(self.corpus)} vectors).")

    def _encode_texts(self, texts: List[str]) -> np.ndarray:
        return encode_onnx_texts(
            texts=texts,
            tokenizer=self.tokenizer,
            session=self.student_session,
            max_length=self.max_length,
            batch_size=64,
        )

    def retrieve(
        self,
        query: str,
        top_k: int = 10,
        use_reranker: bool = False,
        reranker_top_n: int = 3,
        mode: Optional[RetrievalMode] = None,
    ) -> List[Dict[str, Any]]:
        """Retrieve candidate passages via hybrid/semantic/bm25 search with optional re-ranking."""
        if self.vector_store is None or not self.vector_store.is_built:
            return []

        active_mode = mode or self.retrieval_mode
        query_embedding = None if active_mode == "bm25" else self._encode_texts([query])
        retrieved_count = min(top_k, len(self.corpus))
        results = self.vector_store.search(
            query_embedding=query_embedding,
            top_k=retrieved_count,
            query_text=query,
            mode=active_mode,
        )

        if use_reranker and results:
            pairs = [[query, item["text"]] for item in results]
            rerank_scores = self.cross_encoder.predict(pairs)
            for idx, score in enumerate(rerank_scores):
                results[idx]["rerank_score"] = float(score)

            results = sorted(results, key=lambda item: item["rerank_score"], reverse=True)
            results = results[:reranker_top_n]

        return results

    def check_confidence(self, results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Evaluate whether retrieved results meet minimum semantic/lexical confidence."""
        return assess_retrieval_confidence(results, min_semantic_score=self.min_semantic_confidence)

    def generate_answer(
        self,
        query: str,
        context_passages: List[str],
        options: Optional[List[Dict[str, str]]] = None,
        confident: bool = True,
        abstain_on_low_confidence: bool = False,
    ) -> str:
        """Generate a grounded answer from Phi-2 using retrieved passages."""
        if not confident and abstain_on_low_confidence and not options:
            return (
                "Insufficient evidence in the indexed local corpus to answer this query reliably "
                "(low semantic and lexical retrieval confidence)."
            )

        context_parts = [f"[Document {rank}]\n{passage}" for rank, passage in enumerate(context_passages, 1)]
        context_parts.append("[END OF DOCUMENTS]")
        context_str = "\n\n".join(context_parts)

        if options:
            options_str = "\n".join(f"{opt['key']}. {opt['value']}" for opt in options)
            prompt = (
                "Instruct: Answer the user's multiple-choice question accurately using the context provided below. "
                "Your answer must start with the option letter (A, B, C, D, or E) corresponding to the correct answer.\n"
                f"Context:\n{context_str}\n\n"
                f"Question: {query}\n"
                f"Options:\n{options_str}\n"
                "Output:\n"
            )
        else:
            grounding_rule = (
                "If the context does not contain the answer, explicitly say that the indexed documents do not cover it."
                if not confident
                else "Answer the user's question accurately using only the context provided below."
            )
            prompt = (
                f"Instruct: {grounding_rule}\n"
                f"Context:\n{context_str}\n\n"
                f"Question: {query}\n"
                "Output:\n"
            )

        with self._llm_lock:
            self.llm.reset()
            output = self.llm(
                prompt,
                max_tokens=64 if options else 256,
                stop=["<|endoftext|>", "Instruct:", "\n\n"],
                echo=False,
                temperature=0.0 if options else 0.7,
            )
        return output["choices"][0]["text"].strip()


def evaluate_with_medqa(
    pipeline: RAGPipeline,
    top_k: int,
    use_reranker: bool = False,
    reranker_top_n: int = 3,
    num_samples: Optional[int] = None,
    force_rebuild_index: bool = False,
) -> Dict[str, Any]:
    """Evaluate end-to-end RAG accuracy, precision, recall, and latency on MedQA val."""
    val_path = "data/medqa_raw/val.jsonl"
    if not os.path.exists(val_path):
        raise FileNotFoundError(f"MedQA validation file not found at {val_path}")

    val_examples = []
    with open(val_path, "r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                val_examples.append(json.loads(line))

    print(f"Loaded {len(val_examples)} validation examples from {val_path}")
    medical_corpus = sorted(set(ex["answer"] for ex in val_examples))
    print(f"Built medical corpus with {len(medical_corpus)} documents.")

    medqa_index_dir = (
        str(Path(pipeline.default_index_dir).parent / "faiss_index_medqa")
        if pipeline.default_index_dir
        else None
    )
    pipeline.set_corpus(medical_corpus, index_dir=medqa_index_dir, force_rebuild=force_rebuild_index)

    eval_samples = val_examples[:num_samples] if num_samples is not None else val_examples
    desc_str = f"Evaluating MedQA ({pipeline.retrieval_mode}, top_k={top_k}, rerank={use_reranker})"
    print(f"Running evaluation on {len(eval_samples)} samples...")

    y_true = []
    y_pred = []
    latencies = []

    for ex in tqdm(eval_samples, desc=desc_str):
        query = ex["question"]
        options = ex["options"]
        correct_idx = ex["answer_idx"]

        t0 = time.perf_counter()
        retrieved = pipeline.retrieve(
            query,
            top_k=top_k,
            use_reranker=use_reranker,
            reranker_top_n=reranker_top_n,
        )
        passages = [item["text"] for item in retrieved]
        generated = pipeline.generate_answer(query, passages, options=options)
        pred_idx = clean_medqa_prediction(generated, options)
        latencies.append(time.perf_counter() - t0)

        y_true.append(correct_idx)
        y_pred.append(pred_idx)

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
        "y_pred": y_pred,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="HARNESS-LM Phi-2 Local RAG with FAISS + BM25 Hybrid Search")
    parser.add_argument("--query", default="How do we speed up and compress models for edge devices?", help="RAG question")
    parser.add_argument("--eval-medqa", action="store_true", help="Run MedQA evaluation comparing top_k=3, top_k=10, and top_k=10 with cross-encoder re-ranking")
    parser.add_argument("--num-eval-samples", type=int, default=20, help="Number of samples to evaluate on (default 20)")
    parser.add_argument("--index-type", choices=["hnsw", "flat"], default="hnsw", help="FAISS vector index type (default: hnsw)")
    parser.add_argument("--retrieval-mode", choices=["hybrid", "semantic", "bm25"], default="hybrid", help="Retrieval mode (default: hybrid)")
    parser.add_argument("--onnx-path", default=None, help="Quantized student ONNX path (auto-selects MedQA fine-tuned ONNX if present)")
    parser.add_argument("--student-hf", default=None, help="Student tokenizer directory (auto-selected alongside --onnx-path)")
    parser.add_argument("--index-dir", default="outputs/harness_lm/faiss_index", help="Directory for persisted FAISS index")
    parser.add_argument("--rebuild-index", action="store_true", help="Force rebuild of the FAISS vector index")
    parser.add_argument("--abstain-low-confidence", action="store_true", help="Refuse answering when retrieval confidence is below threshold")
    args = parser.parse_args()

    pipeline = RAGPipeline(
        onnx_path=args.onnx_path,
        student_hf=args.student_hf,
        index_dir=args.index_dir,
        index_type=args.index_type,
        retrieval_mode=args.retrieval_mode,
        force_rebuild_index=args.rebuild_index,
    )

    if args.eval_medqa:
        print("\n=== Running MedQA Evaluation (top_k=3, no rerank) ===")
        res_top3 = evaluate_with_medqa(
            pipeline,
            top_k=3,
            use_reranker=False,
            num_samples=args.num_eval_samples,
            force_rebuild_index=args.rebuild_index,
        )

        print("\n=== Running MedQA Evaluation (top_k=10, no rerank) ===")
        res_top10 = evaluate_with_medqa(pipeline, top_k=10, use_reranker=False, num_samples=args.num_eval_samples)

        print("\n=== Running MedQA Evaluation (top_k=10 -> top_3 reranked) ===")
        res_rerank = evaluate_with_medqa(pipeline, top_k=10, use_reranker=True, reranker_top_n=3, num_samples=args.num_eval_samples)

        acc_diff_rerank = res_rerank["accuracy"] - res_top3["accuracy"]
        rel_diff_rerank = (acc_diff_rerank / res_top3["accuracy"] * 100) if res_top3["accuracy"] > 0 else 0.0

        print("\n" + "=" * 60)
        print("MEDQA EVALUATION COMPARISON RESULTS (WITH CROSS-ENCODER RERANKER)")
        print("=" * 60)
        print(f"Evaluated on {args.num_eval_samples} validation samples.")
        for label, res in [
            ("Baseline top_k=3 (no rerank)", res_top3),
            ("New top_k=10 (no rerank)", res_top10),
            ("New top_k=10 -> rerank top_3", res_rerank),
        ]:
            print(f"\n{label}:")
            print(f"  Accuracy:  {res['accuracy']:.2f}%")
            print(f"  Precision: {res['precision']:.2f}%")
            print(f"  Recall:    {res['recall']:.2f}%")
            print(f"  Latency:   {res['avg_latency_ms']:.2f} ms")

        print("-" * 60)
        print(f"Absolute Reranker vs top_k=3 Accuracy Improvement: {acc_diff_rerank:+.2f}%")
        print(f"Relative Reranker vs top_k=3 Improvement:          {rel_diff_rerank:+.2f}%")
        print("=" * 60)

        results_dir = "results"
        os.makedirs(results_dir, exist_ok=True)
        results_path = os.path.join(results_dir, "medqa_top10_eval.json")
        report = {
            "num_samples": args.num_eval_samples,
            "retrieval_mode": args.retrieval_mode,
            "baseline_top3": {k: res_top3[k] for k in ("accuracy", "precision", "recall", "avg_latency_ms")},
            "new_top10_no_rerank": {k: res_top10[k] for k in ("accuracy", "precision", "recall", "avg_latency_ms")},
            "new_top10_rerank_top3": {k: res_rerank[k] for k in ("accuracy", "precision", "recall", "avg_latency_ms")},
            "improvement_percentage_rerank_vs_top3": rel_diff_rerank,
            "improvement_absolute_rerank_vs_top3": acc_diff_rerank,
        }
        with open(results_path, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2)
        print(f"\nResults saved to {results_path}")
    else:
        t0 = time.perf_counter()
        retrieved = pipeline.retrieve(args.query, top_k=5)
        retrieval_time = (time.perf_counter() - t0) * 1000
        confidence = pipeline.check_confidence(retrieved)

        print(f"\nRetrieval ({args.retrieval_mode}) complete in {retrieval_time:.2f} ms")
        if not confidence["confident"]:
            print(f"[WARNING] {confidence['reason']}")
        print("Retrieved Context:")
        for rank, item in enumerate(retrieved, 1):
            print(
                f"  {rank}. [Score: {item['score']:.4f} | Cos: {item['semantic_score']:.4f} | "
                f"BM25: {item['bm25_score']:.2f}] {item['text']}"
            )

        passages = [item["text"] for item in retrieved]
        print("\nGenerating answer...")
        t0 = time.perf_counter()
        answer = pipeline.generate_answer(
            args.query,
            passages,
            confident=confidence["confident"],
            abstain_on_low_confidence=args.abstain_low_confidence,
        )
        generation_time = (time.perf_counter() - t0) * 1000

        print(f"\nGeneration complete in {generation_time:.2f} ms")
        print("=" * 60)
        print(f"ANSWER:\n{answer}")
        print("=" * 60)


if __name__ == "__main__":
    main()
