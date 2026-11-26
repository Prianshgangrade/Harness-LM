import os
import json
import random
import numpy as np

def main():
    print("=" * 60)
    print("Step 1: Loading raw MedQA JSONL files...")
    print("=" * 60)

    # Set random seed for reproducibility as requested
    random.seed(42)
    np.random.seed(42)

    raw_dir = "data/medqa_raw"
    # We load train.jsonl and val.jsonl (dev split) for formatting and splitting
    files_to_load = ["train.jsonl", "val.jsonl"]
    
    raw_examples = []
    for file_name in files_to_load:
        path = os.path.join(raw_dir, file_name)
        if not os.path.exists(path):
            print(f"Warning: File {path} not found. Skipping.")
            continue
            
        print(f"Loading {path}...")
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    raw_examples.append(json.loads(line))
                    
    if not raw_examples:
        print("\nERROR: No raw MedQA examples loaded. Please run download_medqa.py first.")
        return
        
    print(f"Loaded {len(raw_examples)} raw examples in total.")

    print("\n" + "=" * 60)
    print("Step 2: Formatting examples for Retriever training...")
    print("=" * 60)

    formatted_examples = []
    
    for example in raw_examples:
        query = example.get("question", "")
        correct_idx = example.get("answer_idx", "")
        correct_answer = example.get("answer", "")
        options = example.get("options", [])
        
        # Identify incorrect options
        incorrect_options = []
        for opt in options:
            # Check if key matches the correct answer index
            if opt.get("key") != correct_idx:
                incorrect_options.append(opt.get("value", ""))
                
        # Sample exactly 3 incorrect answers
        if len(incorrect_options) >= 3:
            negatives = random.sample(incorrect_options, 3)
        else:
            # Fallback if there are fewer options (should not happen for standard 5-option MedQA)
            negatives = incorrect_options
            
        formatted_examples.append({
            "query": query,
            "positive": correct_answer,
            "negatives": negatives
        })

    # Shuffle the dataset to mix train/dev splits before the 90/10 split
    random.shuffle(formatted_examples)

    # Split into train/val (90/10)
    total_count = len(formatted_examples)
    split_idx = int(total_count * 0.9)
    train_data = formatted_examples[:split_idx]
    val_data = formatted_examples[split_idx:]

    print(f"Total formatted examples: {total_count}")
    print(f" - Train split size (90%): {len(train_data)}")
    print(f" - Val split size (10%): {len(val_data)}")

    # 5. Save as data/medqa_retriever_train.jsonl and data/medqa_retriever_val.jsonl
    print("\n" + "=" * 60)
    print("Step 3: Saving formatted retriever splits...")
    print("=" * 60)

    output_dir = "data"
    os.makedirs(output_dir, exist_ok=True)
    
    train_path = os.path.join(output_dir, "medqa_retriever_train.jsonl")
    val_path = os.path.join(output_dir, "medqa_retriever_val.jsonl")

    # Save Train Split
    print(f"Saving to {train_path}...")
    with open(train_path, 'w', encoding='utf-8') as f:
        for ex in train_data:
            f.write(json.dumps(ex, ensure_ascii=False) + '\n')
            
    # Save Val Split
    print(f"Saving to {val_path}...")
    with open(val_path, 'w', encoding='utf-8') as f:
        for ex in val_data:
            f.write(json.dumps(ex, ensure_ascii=False) + '\n')

    # 6. Print statistics: total positive pairs, average negatives per query
    print("\n" + "=" * 60)
    print("Step 4: Summary Statistics")
    print("=" * 60)
    
    # Calculate stats for train and val combined
    total_positives = len(formatted_examples)
    avg_negatives = sum(len(ex["negatives"]) for ex in formatted_examples) / total_positives if total_positives > 0 else 0.0
    
    print(f"Overall Dataset:")
    print(f" - Total positive pairs: {total_positives}")
    print(f" - Average negatives per query: {avg_negatives:.4f}")
    
    # Split-specific stats
    train_positives = len(train_data)
    train_avg_neg = sum(len(ex["negatives"]) for ex in train_data) / train_positives if train_positives > 0 else 0.0
    val_positives = len(val_data)
    val_avg_neg = sum(len(ex["negatives"]) for ex in val_data) / val_positives if val_positives > 0 else 0.0
    
    print(f"\nTrain Split:")
    print(f" - Positive pairs: {train_positives}")
    print(f" - Average negatives per query: {train_avg_neg:.4f}")
    
    print(f"\nValidation Split:")
    print(f" - Positive pairs: {val_positives}")
    print(f" - Average negatives per query: {val_avg_neg:.4f}")

    # 7. Show 2 sample formatted examples
    print("\n" + "=" * 60)
    print("Step 5: Formatted Sample Examples (First 2 from train split)")
    print("=" * 60)
    for i in range(min(2, len(train_data))):
        print(f"\n--- Sample {i+1} ---")
        print(json.dumps(train_data[i], indent=2))
        
    print("\n" + "=" * 60)
    print("Preprocessing Complete!")
    print("=" * 60)

if __name__ == "__main__":
    main()
