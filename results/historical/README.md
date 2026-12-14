# Historical (pre-fix) results — NOT valid measurements

Every file in this folder was produced by the code as it was **before** the leakage/parser/selection fixes
(the audit that led to `context/04-domain-rules.md`). They are kept for transparency only. **None of these
numbers may be quoted as a result.** This folder is the only place in the repository where the old headline
numbers appear; every line that quotes one is labelled *historical*.

Current, valid numbers are produced by the fixed code and live in `results/*.json` (see the Results section of
the top-level `README.md`). The committed encoders themselves were trained by the pre-fix scripts and still
need retraining with the fixed `scripts/distill.py` / `scripts/preprocess_medqa.py` / `scripts/finetune_medqa.py`
on a GPU machine (see README → "Retraining on a GPU").

## Files

| File | Origin | Status |
|---|---|---|
| `medqa_top10_eval.json` | moved from `results/medqa_top10_eval.json` (old `rag_pipeline.py --eval-medqa`) | invalid |
| `distill_training_metrics_v1.json` | byte copy of `outputs/harness_lm/training_metrics.json` (old `scripts/distill.py`, schema v1) | invalid |
| `distill_best_metrics_v1.json` | byte copy of `outputs/harness_lm/best_metrics.json` (old `scripts/distill.py`) | invalid |

The originals of the two distillation files stay in `outputs/harness_lm/` next to the committed student until
the fixed `scripts/distill.py` overwrites them (context/03 §6).

## Why each number is invalid

### `medqa_top10_eval.json` — end-to-end MedQA RAG accuracy

Content (historical): n = 20 questions; `baseline_top3` accuracy 40.0 %, `new_top10_no_rerank` 35.0 %,
`new_top10_rerank_top3` 30.0 %, "improvement_percentage_rerank_vs_top3" −25.0 (historical, invalid).

1. **Leakage — eval corpus = gold answers.** The old `evaluate_with_medqa` built its retrieval "corpus" as
   `sorted(set(ex["answer"] for ex in val_examples))`: the gold answer strings of the very questions being
   scored. Retrieval acted as a label oracle, not a knowledge base. The app's MedQA corpus was worse still:
   each passage was the val question itself plus its `Correct Answer:` line, so querying a val question
   retrieved its own answer key. Fixed: the RAG corpus is now the case memory of the official **train**
   split only (`data.case_memory_passage`), and `data.assert_disjoint` runs before every scored evaluation.
2. **Leakage — official val in fine-tuning.** The old `preprocess_medqa.py` merged `train.jsonl` and
   `val.jsonl` before a random 90/10 split, so about 90 % of the official val questions (~1,145 of 1,272)
   were in the retriever's training data — and these 20 questions came from val. Fixed: retriever data is
   built from the official train split only (10 % hash holdout for selection), with an overlap assertion.
3. **Buggy option-letter parser.** The old `clean_medqa_prediction` scanned the **first 5 characters** of the
   output for any letter A–E: "The answer is D" → `E` (from "THE A"), "Answer: D" → `A`, "Ceftriaxone" → `C`,
   and the article in "A patient …" → `A`. Every accuracy (and the macro precision/recall over letters) in
   this file was computed on mis-parsed labels. Fixed: `generation.parse_option_letter` (context/04 §5);
   unparseable outputs count as wrong and are reported as parse failures.
4. **n = 20 with no confidence interval.** The Wilson 95 % interval for the historical 8/20 is roughly
   [0.22, 0.61], which
   contains chance (0.20 for five options) and all three configurations; the "−25 %" relative change is a
   difference of two questions. The 20 questions were the first 20 val rows, not a seeded sample, and there
   was no closed-book baseline. Fixed: full official test split (n = 1273) by default, seeded sampling,
   Wilson CIs, paired exact McNemar test vs closed-book, no relative-improvement percentages.
5. **Non-deterministic generation.** The old code passed `temperature` to the `Llama(...)` constructor (where
   it is ignored), so MCQ answers were sampled. Fixed: greedy `temperature=0.0` per call, fixed seed.
6. **Stale file.** The JSON lacks the `retrieval_mode` key the old code wrote, so it came from an even older
   revision than the one audited; it has no provenance block.

Also invalid by the same reasoning: the "re-ranking" conclusions drawn from this file (the historical file
shows re-ranking *lower* than top-3; neither direction is supported by n = 20).

### `distill_training_metrics_v1.json` / `distill_best_metrics_v1.json` — distillation MRR@10

Content (historical): `best_mrr_at_10` 0.5339 (phase-1, epoch 1) and 0.4662 (phase-2, epoch 2) on
`beir/nfcorpus/test`, 258 train / 65 eval queries (historical, invalid).

1. **NFCorpus test used for training and selection.** The old `distill.py` used `beir/nfcorpus/test` (its
   "primary" dataset id (an MS MARCO nano id, historical) does not exist in ir_datasets, so the fallback always ran),
   split its queries 80/20 into 258 training and 65 "eval" queries, chose the best epoch on those 65 queries
   and reported the same maximum. The number is selection-biased, has a very wide interval at n = 65, and
   is not comparable with BEIR NFCorpus test results. Fixed: train on `beir/nfcorpus/train`, select on
   `beir/nfcorpus/dev`, report once on `beir/nfcorpus/test`.
2. **Last-epoch export instead of best.** After the loop the old script exported and saved the in-memory
   **final** model over the best checkpoint (historical: phase 2 scored 0.4662 on the same 65 queries), so
   the shipped student is not the model the historical 0.5339 headline describes. Fixed: `training.BestCheckpoint` restores the best
   checkpoint (the untouched base student included as a candidate) before saving and export.
3. **BGE teacher wrongly pooled.** The teacher `BAAI/bge-large-en-v1.5` was mean-pooled with no query
   instruction; BGE is trained with CLS pooling and the query prefix
   "Represent this sentence for searching relevant passages: ". The distillation targets were a degraded
   teacher. Fixed: `training.teacher_encode` (CLS + L2 + instruction on queries only).
4. **Random-projection L2 phase.** Phase 1 regressed only query embeddings onto a fixed random orthogonal
   1024→384 projection of the teacher (passages got no loss), which does not transfer the teacher's ranking.
   Fixed: relational KD — KL(teacher ‖ student) over in-batch query→passage score distributions.
5. **INT8 never measured.** The number came from the FP32 PyTorch student; the INT8 ONNX model was never
   evaluated, so no "INT8 retains …" statement was ever backed. Fixed: the new script reports teacher, base
   student, best FP32 and INT8 ONNX on test, all with the same max lengths.

### Other pre-fix numbers that appeared in the old README and docs (no file backs them)

All of the following are historical and invalid; none was produced by any committed JSON:

- historical MedQA fine-tune numbers: val MRR@10 0.0480 → 0.1579, Recall@10 0.1100 → 0.3572 (n = 1,145);
  historical test MRR@10 0.1511 / Recall@10 0.3119;
  historical "INT8 retains" 0.1498 / 0.1463 MRR@10, 0.3328 / 0.3071 Recall@10;
  historical "94.9 % / 96.8 % retention" and "0.3336 in Hybrid lw=0.35". Invalid because the "validation" set was
  ~90 % official-val questions also used in training (leakage), the candidate pool was the eval split's own
  gold answers (so val and test pools differed and the metric was closed-set answer classification), the
  val number was selection-biased, the metrics file was git-ignored, and no script ever evaluated the INT8
  ONNX model or hybrid retrieval in a metric loop.
- historical latency: 3.13 ms (student) vs 289 ms (teacher), "~92×". A single cold timing with no warm-up on
  the 8-document demo corpus, with the mis-pooled teacher and different max lengths. Fixed:
  `scripts/search_compare.py` warms up ≥ 5 runs, times ≥ 50, reports p50/p95 and thread settings.
- historical sizes: "86.20 MB → 21.82 MB, 74.7 %" mixed MiB and MB. Sizes are now MB = 10^6 bytes; the
  committed INT8 encoders are 22,877,618 bytes each (~22.9 MB). FP32 sizes come from
  `outputs/artifact_sizes.json` once the training scripts are re-run.

## Leakage policy now in force (context/04 §1–2)

| Purpose | MedQA | NFCorpus |
|---|---|---|
| train the retriever | `train` minus its 10 % hash holdout | `beir/nfcorpus/train` |
| select checkpoints | 10 % hash holdout of `train` | `beir/nfcorpus/dev` |
| knowledge corpus for RAG | case memory of `train` | – |
| report once | official `test` (default) or `val` | `beir/nfcorpus/test` |
