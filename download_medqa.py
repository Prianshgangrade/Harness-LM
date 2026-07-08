import os
import json
import traceback
import pandas as pd
from tqdm import tqdm
from datasets import load_dataset

def main():
    print("=" * 60)
    print("Step 1: Loading MedQA dataset from Hugging Face...")
    print("=" * 60)

    # Define target directory
    output_dir = "data/medqa_raw"
    os.makedirs(output_dir, exist_ok=True)

    dataset = None
    # We will try loading med_qa_en_usmle_source first as requested, 
    # and fallback to med_qa_en_source if it raises a ValueError.
    configs_to_try = ["med_qa_en_usmle_source", "med_qa_en_source"]
    
    for config in configs_to_try:
        try:
            print(f"Attempting to load config '{config}'...")
            dataset = load_dataset("bigbio/med_qa", config, trust_remote_code=True)
            print(f"Successfully loaded MedQA dataset with config: '{config}'")
            break
        except Exception as e:
            print(f"Could not load config '{config}' due to error: {e}")
            
    if dataset is None:
        print("\nERROR: Failed to load any of the English MedQA configs from Hugging Face.")
        print("Please check your internet connection or check if the dataset configuration name has changed.")
        return

    # 2. Print dataset statistics (train/validation/test sizes)
    print("\n" + "=" * 60)
    print("Step 2: Dataset Split Statistics")
    print("=" * 60)
    splits = list(dataset.keys())
    print(f"Available splits: {splits}")
    for split in splits:
        print(f" - Split '{split}': {len(dataset[split])} examples")

    # 3. Displays 3 sample examples with their full structure
    print("\n" + "=" * 60)
    print("Step 3: Sample Examples (First 3 from 'train' split)")
    print("=" * 60)
    train_split_name = 'train' if 'train' in dataset else splits[0]
    samples = dataset[train_split_name].select(range(min(3, len(dataset[train_split_name]))))
    for i, sample in enumerate(samples):
        print(f"\n--- Example {i+1} ---")
        print(json.dumps(sample, indent=2))

    # 4. Saves the dataset to data/medqa_raw/ in JSONL format
    print("\n" + "=" * 60)
    print("Step 4: Saving dataset splits to data/medqa_raw/")
    print("=" * 60)
    
    # Map HF split names to target file names
    split_mapping = {
        'train': 'train.jsonl',
        'validation': 'val.jsonl',
        'test': 'test.jsonl'
    }
    
    # If standard names differ, use what's available
    for split in splits:
        target_name = split_mapping.get(split, f"{split}.jsonl")
        output_path = os.path.join(output_dir, target_name)
        print(f"Saving '{split}' split to {output_path}...")
        
        with open(output_path, 'w', encoding='utf-8') as f:
            for example in tqdm(dataset[split], desc=f"Writing {target_name}"):
                f.write(json.dumps(example, ensure_ascii=False) + '\n')
        print(f"Saved {len(dataset[split])} records to {output_path}")

    # 5. Creates a data exploration report
    print("\n" + "=" * 60)
    print("Step 5: Generating Data Exploration Report")
    print("=" * 60)
    
    # Let's combine all splits into a single DataFrame for aggregate analysis, but also show per-split info
    all_dfs = []
    for split in splits:
        df_split = pd.DataFrame(dataset[split])
        df_split['split'] = split
        all_dfs.append(df_split)
    
    df_all = pd.concat(all_dfs, ignore_index=True)
    
    # Analyze distribution of answer choices (A/B/C/D/E)
    print("\n[1] Distribution of Answer Choices (across all splits):")
    answer_idx_counts = df_all['answer_idx'].value_counts()
    answer_idx_pcts = df_all['answer_idx'].value_counts(normalize=True) * 100
    choice_dist = pd.DataFrame({
        'Count': answer_idx_counts,
        'Percentage (%)': answer_idx_pcts
    }).sort_index()
    print(choice_dist.to_string())
    
    # Question length statistics
    print("\n[2] Question Length Statistics (by character and word count):")
    df_all['char_length'] = df_all['question'].apply(len)
    df_all['word_length'] = df_all['question'].apply(lambda x: len(x.split()))
    
    len_stats = df_all[['char_length', 'word_length']].describe().transpose()
    print(len_stats[['min', 'max', 'mean', '50%', 'std']].rename(columns={'50%': 'median'}).to_string())
    
    # Unique medical skills/topics
    print("\n[3] Unique Medical Skills/Topics (from meta_info field):")
    if 'meta_info' in df_all.columns:
        meta_counts = df_all['meta_info'].value_counts(dropna=False)
        meta_pcts = df_all['meta_info'].value_counts(dropna=False, normalize=True) * 100
        meta_df = pd.DataFrame({
            'Count': meta_counts,
            'Percentage (%)': meta_pcts
        })
        print(meta_df.to_string())
    else:
        print("No 'meta_info' field found in the dataset.")
        
    print("\n" + "=" * 60)
    print("Data Download and Exploration Complete!")
    print("=" * 60)

if __name__ == "__main__":
    main()
