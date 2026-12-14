# 04 — Domain Rules

## 1. Evaluation splits (never violated)

| Purpose | MedQA | NFCorpus |
|---|---|---|
| train the retriever | `train` minus its 10% hash holdout | `beir/nfcorpus/train` |
| select checkpoints / tune | 10% hash holdout of `train` | `beir/nfcorpus/dev` |
| knowledge corpus for RAG | case memory of `train` | – |
| report (once, after selection) | official `test` (default) or official `val` | `beir/nfcorpus/test` |

- Official `val` and `test` never enter training, selection or a corpus that is scored against them.
- A number computed on data used for selection is labelled "selection" and never presented as held-out.
- Synthetic data (`--synthetic`) is only for smoke tests, writes to `outputs/*_synthetic/`, and never
  overwrites shipped artifacts.

## 2. Leakage guard

Every evaluation that pairs a corpus with eval questions calls
`data.assert_disjoint(corpus_examples, eval_examples)` before scoring and records
`{"corpus_questions", "eval_questions", "overlap": 0}` in the results. Overlap > 0 raises `LeakageError`;
there is no flag to bypass it. The fallback corpus `medqa-memory-demo` is half of `val` and its questions
are drawn only from the other half. The eval-set answers are never used as a corpus (the former
"set of gold answers" corpus is removed).

Note on the committed MedQA student: it was fine-tuned by the pre-fix pipeline, which mixed ~90% of the
official `val` questions into training. Until it is retrained with the fixed `preprocess_medqa.py`,
evaluations must use the official `test` split (never seen in training) and README must say so.

## 3. Retrieval

- Embeddings are L2-normalised; FAISS uses inner product (= cosine).
- Hybrid = weighted RRF of the semantic ranking and the BM25 ranking: `Σ w/(rrf_k + rank)`, `rrf_k=60`,
  **default weights 1.0/1.0** (a BM25-only hit must be able to enter the top-k). Candidate pool per list
  `max(3·top_k, 50)` capped at corpus size.
- Every returned result reports exact cosine and full-corpus BM25 regardless of which list produced it.
- BM25: Okapi, k1 = 1.5, b = 0.75, IDF `log((N − df + 0.5)/(df + 0.5) + 1)`; tokens `[a-z0-9]+` after
  lowercasing, stopwords removed; a query of only stopwords has no lexical terms (no raw-token fallback).

## 4. Retrieval confidence (abstention)

`confident = max_cosine ≥ min_semantic_score (0.40)` **or**
`(max_bm25 ≥ min_bm25_score (3.0) and query_term_coverage ≥ 0.5)`, where `query_term_coverage` is the share
of the query's unique lexical terms present in the top result's text. In `bm25` mode without embeddings,
only the lexical clause applies. No results → not confident. An off-domain query such as
"what model of car should I buy" against the demo corpus must be **not** confident; "how does INT8
quantization shrink models" must be confident. When not confident and abstention is on, the answer is
`prompts.ABSTAIN_MESSAGE` and the generator is not called.

## 5. Option-letter parsing (`generation.parse_option_letter`)

Applied to the raw model output; first rule that fires wins; returns `None` when nothing fires.
1. Leading letter: `^\s*[\(\[]?([A-E])[\)\].:]` or the whole stripped text is a single letter A–E.
   ("A 45-year-old …" does **not** match: a letter followed by a space and a lowercase word is an article.)
2. Explicit cue: `(answer|option|choice)\s*(is|:|=)?\s*[\(\[]?([A-E])\b` — the cue words are
   case-insensitive, the letter must be a capital A–E ("the answer is a beta blocker" does not parse as A).
   Rule 1 likewise accepts capitals only.
3. Option text: whole-word, case-insensitive match of option values in the text; if exactly one option
   matches, return its key; if several match, return the one whose match starts earliest, unless two
   start at the same position (then `None`).
Letters outside `letters` are ignored. Predictions of `None` count as wrong and as a parse failure.

## 6. Generation

- Phi-2 instruct format: `Instruct: … \nOutput:`. Context block uses `[Document n]` and ends with
  `[END OF DOCUMENTS]`.
- Free-form: `temperature=0.2`, `max_tokens=256`, stops `STOP_FREEFORM` (no blank-line stop).
- MCQ: `temperature=0.0`, `max_tokens=16`, stops `STOP_MCQ`. Closed-book MCQ = same prompt without context.
- Context budget: `n_ctx − max_tokens − tokens(prompt without passages) − context_safety_margin`; passages
  are fitted with `fit_passages_to_budget` using the generator's own tokenizer. A prompt can never exceed
  `n_ctx`.
- `temperature` is a call argument, never a `Llama(...)` constructor argument. `seed` is fixed.
- Whitespace-only output → `prompts.NO_ANSWER_MESSAGE` (free-form) or parse failure (MCQ).

## 7. Boundary rules (enforced by `python harness/hooks/dispatch.py check-boundaries`)

- **B1** No top-level import of torch / transformers / sentence_transformers / llama_cpp / streamlit /
  datasets / ir_datasets / matplotlib in `src/harness_lm/*` except `training.py`.
- **B2** No `outputs/`, `models/`, `data/`, `results/` path literals outside `config.py` (tests exempt).
- **B3** No `print(` in `src/harness_lm/*` except `cli.py`.
- **B4** The string "Correct Answer" (case-insensitive) appears only in `data.py` (tests exempt).
- **B5** `unsafe_allow_html=True` appears only in `ui.py`; `app.py` renders HTML through `ui` helpers that
  escape all untrusted text (corpus text, user text, model output).
- **B6** No embedded tokens/secrets (HF `hf_…`, `sk-…`, GitHub tokens, private keys).

## 8. Reporting metrics

- Accuracy always with n and a Wilson 95% interval; parse-failure rate alongside. No macro
  precision/recall over option letters.
- Config comparisons use the paired exact McNemar test; a difference is only called an improvement when
  p < 0.05. Relative-improvement percentages are not reported.
- Retrieval: MRR@10 and Recall@10 with the exact candidate pool size; MedQA answer-string ranking is named
  "answer-string ranking", never "passage retrieval".
- Latency: warm-up ≥ 5 runs, then ≥ 50 timed runs; report p50/p95 and the hardware/thread settings.
- Sizes in MB = 10^6 bytes.
- README numbers must come from committed JSON produced by the current code, cited by path.

## 9. Safety of the demo

The app and CLI print a one-line disclaimer that answers are for research/demo use, not medical advice.
