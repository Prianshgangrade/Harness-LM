from datasets import load_dataset
import torch
# PyTorch Compatibility Layer (MUST be run before importing transformers)
if not hasattr(torch, "float8_e8m0fnu"):
    torch.float8_e8m0fnu = getattr(torch, "float8_e4m3fn", torch.float16)

import time
import re
from typing import List, Dict, Any
import numpy as np
from transformers import AutoTokenizer
import onnxruntime as ort
from llama_cpp import Llama
from tqdm import tqdm

class PubMedQARAG:
    def __init__(
        self,
        onnx_path: str = "outputs/harness_lm/student_onnx/student_encoder_quantized.onnx",
        student_hf: str = "outputs/harness_lm/student_hf",
        model_path: str = "models/phi-2.Q4_K_M.gguf"
    ):
        print("Loading retriever models...")
        self.tokenizer = AutoTokenizer.from_pretrained(student_hf)
        self.student_session = ort.InferenceSession(onnx_path)
        
        print("Loading Phi-2 model...")
        self.llm = Llama(
            model_path=model_path,
            n_ctx=2048,
            n_threads=6,
            temperature=0.0  # Set temperature to 0 for deterministic evaluation outputs
        )

    def encode_texts(self, texts: List[str]) -> np.ndarray:
        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=256,  # Medical texts can be longer
            return_tensors="np"
        )
        inputs = {
            "input_ids": encoded["input_ids"],
            "attention_mask": encoded["attention_mask"]
        }
        outputs = self.student_session.run(["embeddings"], inputs)
        return outputs[0]

    def run_generation(self, query: str, context: str) -> str:
        prompt = (
            f"Instruct: Answer the user's question accurately using only the context provided below. "
            f"Your answer must start with one of the following words: 'yes', 'no', or 'maybe'.\n"
            f"Context:\n{context}\n\n"
            f"Question: {query}\n"
            f"Output:\n"
        )
        output = self.llm(
            prompt,
            max_tokens=64,
            stop=["<|endoftext|>", "Instruct:", "\n\n"],
            echo=False
        )
        return output["choices"][0]["text"].strip()

def clean_label(text: str) -> str:
    # Convert to lowercase and find the first occurrence of yes/no/maybe
    text_clean = re.sub(r'[^\w\s]', '', text).lower().strip()
    words = text_clean.split()
    if not words:
        return "unknown"
    first_word = words[0]
    if first_word in ["yes", "no", "maybe"]:
        return first_word
    # Fallback search in the first few words
    for w in words[:3]:
        if w in ["yes", "no", "maybe"]:
            return w
    return "unknown"

def main() -> None:
    print("Loading PubMedQA (pqa_labeled) dataset...")
    # Loading the expert-labeled training split
    ds = load_dataset("qiaojin/PubMedQA", "pqa_labeled", split="train", trust_remote_code=True)
    
    # Select first 20 samples
    samples = list(ds.select(range(20)))
    print(f"Loaded {len(samples)} PubMedQA evaluation samples.")
    
    # 1. Prepare and pool the abstracts to serve as RAG corpus
    corpus = []
    for item in samples:
        abstract_text = " ".join(item["context"]["contexts"])
        corpus.append(abstract_text)
        
    # Initialize pipeline
    rag = PubMedQARAG()
    
    # 2. Encode the abstract corpus using our ONNX Student Retriever
    print("\nEncoding 20 abstracts into the dense vector database...")
    corpus_embeddings = rag.encode_texts(corpus)
    
    # 3. Benchmark loop
    correct_count = 0
    total_count = 0
    mismatches = []
    
    print("\nStarting evaluation of 20 queries...")
    for idx, item in enumerate(tqdm(samples, desc="Evaluating")):
        question = item["question"]
        ground_truth = item["final_decision"].strip().lower()  # "yes", "no", "maybe"
        
        # Retrieval
        q_emb = rag.encode_texts([question])
        similarities = q_emb @ corpus_embeddings.T
        scores = similarities[0]
        top_indices = np.argsort(scores)[::-1][:1]  # Retrieve top 1 abstract
        
        retrieved_context = "\n\n".join(corpus[i] for i in top_indices)
        
        # Generation
        generated_answer = rag.run_generation(question, retrieved_context)
        pred_label = clean_label(generated_answer)
        
        is_correct = (pred_label == ground_truth)
        if is_correct:
            correct_count += 1
        else:
            mismatches.append({
                "index": idx,
                "question": question,
                "truth": ground_truth,
                "predicted": pred_label,
                "raw_response": generated_answer
            })
        total_count += 1

    accuracy = (correct_count / total_count) * 100
    print("\n" + "="*60)
    print("PubMedQA EVALUATION BENCHMARK RESULTS")
    print(f"Total Questions Evaluated: {total_count}")
    print(f"Correct Answers: {correct_count}")
    print(f"Accuracy Score: {accuracy:.2f}%")
    print("="*60)
    
    if mismatches:
        print("\nFirst 5 prediction mismatches for inspection:")
        print("-"*60)
        for m in mismatches[:5]:
            print(f"Sample #{m['index']}")
            print(f"Question: {m['question']}")
            print(f"Ground Truth: {m['truth']}")
            print(f"Predicted: {m['predicted']}")
            print(f"Raw Output: {m['raw_response']}")
            print("-"*60)

if __name__ == "__main__":
    main()
