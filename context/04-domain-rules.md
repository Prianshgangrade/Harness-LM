# 04 — Domain Rules

## 1. Data roles per dataset (never violated)

| Purpose | MedQA (USMLE) | MedMCQA | PubMedQA | NFCorpus |
|---|---|---|---|---|
| train a retriever | `train` minus its 10% hash holdout | `train` (rationale pairs) minus 10% holdout | – | `train` |
| select checkpoints / tune | 10% hash holdout of `train` | 10% group holdout of `train` (rationale pairs); SFT `val` (5% of groups) | – | `dev` |
| knowledge corpus for RAG | case memory of `train` (`medqa-memory`) | `train` explanations (`med-knowledge`) | `pqa_artificial` contexts (`med-knowledge`) | – |
| QLoRA SFT | – | `train` (90/5/5 by near-duplicate group, §2.7) | – | – |
| report (once, after selection) | official `test` (default) or `val` | `validation` (clinical eval); SFT `test` (training report only) | `pqa_labeled` (eval_pubmedqa, reading comprehension) | `test` |

- Every evaluation set — MedQA `val` + `test`, MedMCQA `validation`, PubMedQA `pqa_labeled` — never enters
  training, selection, SFT, retriever pairs or a corpus scored against it. `pqa_labeled` is never used to
  build `med-knowledge` or SFT data.
- **One documented exception — PubMedQA reading comprehension.** `eval_pubmedqa.py` is a
  *reading-comprehension (oracle-context pool)* evaluation: its retrieval corpus is the `contexts` of every
  `pqa_labeled` row (never `long_answer`, never `final_decision`, which state the answer), the passage text is
  built by `eval_pubmedqa.py` itself (it never calls `knowledge.parse_pubmedqa_row`, which appends
  `long_answer`), and every result and README line names it "reading-comprehension (oracle-context pool)",
  never open-domain QA.
- A number computed on data used for selection is labelled "selection" and never presented as held-out.
- **Pre-registration.** Encoder, quantisation type, `top_k`, model set and every other setting of a reported
  configuration are fixed in code (`clinical_eval.CLINICAL_CONFIGS`, `evaluation` defaults) before the
  evaluation run. A setting chosen by looking at evaluation-set results (e.g. `rationale_ft` vs `medqa_ft`
  picked on MedMCQA validation) turns that set into a selection set for that choice: the number is labelled
  "selection" and a held-out claim needs a different set.
- Synthetic / `--smoke` data is only for tests, writes to `*_synthetic/` paths or a temp `HARNESS_LM_ROOT`,
  and never overwrites shipped artifacts.

## 2. Leakage guard

### 2.1 Exact
`data.question_key` (sha1 of casefolded, whitespace-collapsed text). `data.assert_disjoint(corpus_examples,
eval_examples)` runs before every scored evaluation; overlap > 0 raises `LeakageError`; no bypass flag.

### 2.2 Where the guard runs
Two rules (§2.3): **rule Q** compares a *source question* (stem + options) with each evaluation question;
**rule P** compares a *passage text* with each evaluation question. Every derived item is checked by the
question of the row it came from (rule Q) AND by its own text (rule P): an explanation usually does not
restate its question, so a passage check alone misses a train row that duplicates an evaluation question.

- `evaluation.leakage_guard` before every MCQ evaluation (MedQA RAG, clinical eval, CLI `eval-medqa`):
  (1) exact check of corpus examples vs eval examples (`assert_disjoint`, raises `LeakageError`);
  (2) rule Q: documents whose source example is a question near-duplicate of an eval question are removed
  (`leakage_check.near_dup_questions_removed`); (3) rule P on the remaining documents (removed,
  `leakage_check.near_duplicates_removed`). The eval set is never altered to make a check pass.
- `preprocess_medqa.py`: exact overlap with official val/test → exit 1; train questions that are rule-Q
  near-duplicates of a val/test question are removed from the train pool before splitting (counted).
- `build_medical_datasets.py`, MedMCQA train rows: a row is **dropped from every output** (corpus passage,
  SFT row, rationale pair) when its question is an exact (`question_key`) or rule-Q near-duplicate of ANY
  evaluation question (MedMCQA validation, MedQA val, MedQA test; PubMedQA `pqa_labeled` questions have no
  options and are matched by rule Q clause q1/q2 only). On top of that, each corpus passage, SFT row
  (target + context passages) and rationale pair (positive + negatives) is checked by rule P against every
  evaluation question. PubMedQA artificial rows whose `pubid` is in `pqa_labeled` are removed, and their
  passages pass rule P. Every removal is recorded in `removed`. After writing, the outputs are re-checked
  from disk (rule Q on the source rows joined by id + rule P on every text); `final_leakage_hits` must be 0,
  otherwise exit 1. `--check` re-runs only this verification (exit 1 on any hit or hash mismatch).
- MedQA fallback memory `medqa-memory-demo` = half of `val`; its questions are drawn only from the other half.

### 2.3 Near-duplicate rules (exact definitions)
Normalisation: `words(t) = normalize_for_overlap(t)`: casefold, replace every run of non-alphanumeric
characters (Unicode `\W` and `_`) by one space, split on whitespace. `S8(t)` = set of contiguous word
8-grams (`NEAR_DUP_NGRAM = 8`; empty when `|words(t)| < 8`). `containment(e, c) = |S8(e) ∩ S8(c)| / |S8(e)|`.
`contains_phrase(e, c)` = `words(e)` occurs as a contiguous subsequence of `words(c)` (`words(e)` non-empty).
`O(q)` = set of normalised option texts (`" ".join(words(option))`, empty ones dropped).
`J(e, c)` = Jaccard of the word *sets* of the two stems. Constants: `NEAR_DUP_THRESHOLD = 0.5`,
`NEAR_DUP_STEM_JACCARD = 0.5`, `NEAR_DUP_MIN_SHARED_OPTIONS = 2`, `SHORT_STEM_WORDS = 8`.
"Long" eval stem: `|words(e)| ≥ 8`; "short": `1 ≤ |words(e)| < 8`.

**Rule Q (question vs question; both are MCQ stems, options when known).** `c` is a near-duplicate of `e` iff
- q1: `question_key(e) == question_key(c)`; or
- q2: `e` is long and `containment(e, c) ≥ 0.5`; or
- q3: `|O(e) ∩ O(c)| ≥ 2` and (`J(e, c) ≥ 0.5` or `contains_phrase(e, c)`).
(q3 needs options on both sides; a one-word variant of a 12-word stem with the same options matches by q3;
a short stem such as "Drug of choice for absence seizures is" matches its exact copy by q1, a one-word
variant with ≥ 2 shared options by q3, and never matches an unrelated question that merely shares a generic
stem such as "All of the following are true except", because q3 also needs 2 shared options.)

**Rule P (eval question vs passage text `c`, no options on the passage side).** `c` is a near-duplicate of `e` iff
- p1: `e` is long and `containment(e, c) ≥ 0.5`; or
- p2: `e` is short, `contains_phrase(e, c)`, and (`e` has no options or at least 2 elements of `O(e)` occur
  contiguously in `words(c)`).

Reported score: containment for q2/p1, `1.0` for q1/q3/p2. Implementation: inverted indexes (8-gram →
eval ids, word → eval ids, option text → eval ids) to find candidate eval items, then exact set arithmetic
(no MinHash, no sampling); results never depend on iteration order. Both rules run at build time and at
evaluation time with the same functions (`data.NearDupIndex`).

### 2.7 SFT and rationale-pair splits and contexts (no leakage inside the training data)
1. MedMCQA train rows that survive §2.2 are grouped: rows that are rule-Q near-duplicates of each other are
   joined by union-find (`knowledge.group_near_duplicates`; group id = smallest member index). Exact
   `question_key` duplicates are the simplest case of a group.
2. Groups (never rows) are split 90/5/5 into SFT `train`/`val`/`test` by `hash(salt + min question_key of the
   group)` (`knowledge.split_groups`). Rationale pairs use the same grouping with a 90/10 split and their own
   salt. Counted in the build manifest (`near_dup_groups_merged`, rows per split).
3. Context pools per split (BM25 over `med-knowledge` passages, `--sft-context-k` passages):
   `train` rows draw only from passages that are not the passage of any `val`/`test` row and contain < 0.5
   (8-gram containment) of any `val`/`test` target; `val` rows draw from passages that are not a `test` row's
   passage and contain < 0.5 of any `test` target; every row excludes its own passage and any passage
   containing ≥ 0.5 of its own target's 8-grams.
4. Rationale-pair negatives come only from rows of the same split.
5. The deployed `med-knowledge` corpus still contains every surviving MedMCQA train explanation (they are
   training data, not evaluation data); SFT `test` numbers are "SFT test (MedMCQA train hold-out)", never
   MedMCQA validation numbers.

### 2.4 Committed MedQA student
Fine-tuned by the pre-fix pipeline that mixed ~90% of official `val` into training: evaluations with it use
the official `test` split, and `encoder_trained_on_eval_split` flags any `val` evaluation.

### 2.5 MedMCQA explanation cleanup (`knowledge.clean_explanation`, applied in order)
1. Normalise newlines, strip each line, drop empty lines.
2. Drop whole lines that match `^(?:ref(?:erence)?s?\b\s*[:.\-]|source\s*:)` (case-insensitive).
3. On the last remaining line, delete a trailing segment matching
   `\s*[\(\[]?\bref(?:erence)?s?\b\s*[:.\-].*$` (case-insensitive) — the word must be exactly
   `Ref`/`Refs`/`Reference`/`References` followed by `:`, `.` or `-`.
4. Delete one leading answer-key prefix at the start of the text:
   `^\s*ans(?:wer)?\b\.?\s*(?:is\s*)?[:\-]?\s*[\(\['"]?[a-d][\)\]'"]?\s*(?:,?\s*i\.?\s?e\.?\s*,?)?\s*` (case-insensitive).
5. Join lines with a single space, collapse whitespace, strip.
Never deletes text because a book/author name appears ("Parkinson", "Parkland formula", "Harrison's
sign", "Robbins" in prose stay). "Refractory anemia" stays (no `:`/`.`/`-` after "Ref").
Example: `"Ans. is 'c' i.e., Ringer lactate. Ref: Harrison 19/e p 123"` → `"Ringer lactate."`.

### 2.6 Reference cards
`knowledge.REFERENCE_CARDS` are generic textbook definitions written independently of any evaluation item;
they contain no vignette, no question, no options, no answer letter; they pass the same near-dup guard.
The antigravity "acupuncture" item and any card written for it are removed; no hand-picked evaluation items
exist anywhere.

## 3. Retrieval (numbers unchanged)

- Embeddings are L2-normalised; FAISS uses inner product (= cosine).
- Hybrid = weighted RRF of the semantic and BM25 rankings: `Σ w/(rrf_k + rank)`, `rrf_k=60`,
  **default weights 1.0/1.0**. Candidate pool per list `max(3·top_k, 50)` capped at corpus size.
- Every returned result reports exact cosine and full-corpus BM25 regardless of which list produced it.
- BM25: Okapi, k1 = 1.5, b = 0.75, IDF `log((N − df + 0.5)/(df + 0.5) + 1)`; tokens `[a-z0-9]+` after
  lowercasing, stopwords removed; a stopword-only query has no lexical terms (no raw-token fallback).
- Encoding: one row per ONNX run (batch-invariant INT8 activations); parallel workers share one session
  with `intra_op_num_threads=1`; output bit-identical to sequential.
- Index caches: 01 D8; a cache problem always leads to a rebuild, never to a permanent error.

## 4. Retrieval confidence (abstention) — unchanged

`confident = max_cosine ≥ 0.40` **or** `(max_bm25 ≥ 3.0 and query_term_coverage ≥ 0.5)`; coverage = share
of the query's unique lexical terms present in the top result. `bm25` mode: only the lexical clause. No
results → not confident. "what model of car should I buy" on `demo` → not confident; "how does INT8
quantization shrink models" → confident. Not confident + abstain → `ABSTAIN_MESSAGE`, generator not called.

**Offline-smoke probe strings (fixed; used by `verify_local.py offline-smoke`, TOL-008).** In-domain (must be
confident, hybrid mode, `medqa_ft`, top_k 5): `IN_DOMAIN_PROBES` =
"A 45-year-old man presents with crushing chest pain radiating to the left arm and ST elevation",
"first-line treatment for community acquired pneumonia",
"newborn with bilious vomiting and a double bubble sign on abdominal x-ray".
Off-domain (must NOT be confident): `OFF_DOMAIN_PROBE` = "how do I configure a kubernetes ingress controller".
They are constants in `config.py`.

### 4.1 Calibrated thresholds per (encoder, corpus)
Measured 2026-12-15 with the committed students (hybrid, top 5, 20 general-domain vs 8 medical queries):
under the global defaults EVERY off-domain query except a few was "confident" on `medqa-memory` and
`medqa-memory-demo` (max cosine of off-domain queries: `medqa_ft` 0.602 train / 0.513 demo; `distilled`
0.692 / 0.651; in-domain minima: `medqa_ft` 0.629 / 0.529, `distilled` 0.755 / 0.704), and the lexical clause
fired for off-domain queries with coverage 0.5. The 0.40/3.0/0.5 defaults were tuned on the 8-doc `demo`
corpus and are **not valid for case-memory corpora**. Therefore:
- `RetrieverSection.confidence["<encoder>/<corpus>"]` overrides the defaults; `HybridRetriever` and every
  surface use `thresholds_for(encoder, corpus)`.
- `scripts/calibrate_confidence.py --encoder KEY --corpus KEY` (CPU, offline) computes them:
  off-domain set = `config.OFF_DOMAIN_CALIBRATION_QUERIES` (≥ 40, none medical, includes `OFF_DOMAIN_PROBE`);
  in-domain set = 200 seeded question stems of the 10% hash holdout of MedQA **train** (`hash_split(train,
  0.10)[1]`) for case-memory corpora, queried against a calibration index of the corpus WITHOUT those
  questions' own passages (`medqa-memory`: built from the other 90%; `medqa-memory-demo`: val-half, already
  disjoint), and 200 seeded MedMCQA rationale-pair `val` questions for `med-knowledge` (their passages
  excluded). No evaluation split is used. Grid: `min_semantic` 0.30..0.95 step 0.01, `min_bm25` 3..40 step 1,
  `min_coverage` ∈ {0.5, 0.6, 0.75, 1.0}. Chosen = the combination with **zero** confident off-domain queries
  that maximises the in-domain confident rate; ties → larger `min_semantic`, then larger `min_coverage`,
  then larger `min_bm25`. Output `results/confidence_calibration.json` (03 §6) + the YAML snippet; the human
  commits the snippet into `config/edge_config.yaml` (source = "calibrated: …@created_utc").
- Pairs without an entry use the global defaults and `harness-lm info` / `/health` warn
  "uncalibrated confidence thresholds for <encoder>/<corpus>".
- The calibrated rate is descriptive (Wilson CI) and is never presented as QA accuracy.

## 5. Option-letter parsing (`generation.parse_option_letter`)

Signature `parse_option_letter(text, options=None, letters="ABCDE", style="letter")`. Applied to the raw
model output; `letters` = allowed letters (`"ABCDE"` MedQA, `"ABCD"` MedMCQA; callers pass the example's
option keys). Only the cue words are case-insensitive; **answer letters are always case-sensitive
capitals** (compile cue parts with inline `(?i:...)` groups, never the whole pattern with `re.IGNORECASE`).
A rule "fires" only when it yields a letter in `letters`; a rule that matches an out-of-set letter does not
fire and the next rule is tried (exception: rule 0, below). `None` counts as wrong and as a parse failure.
Substring presence of the gold option text is **never** credited.

0. **Final-answer cue.** Cue regex `(?i:final\s+answer)(?i:\s*(?:is)?)\s*[:\-]?\s*\**\s*[\(\[]?([A-E])(?![A-Za-z])`.
   If `(?i:final\s+answer)` occurs anywhere in the text, the **FIRST** occurrence decides: its letter if it is in
   `letters`, else `None`; rules 1–3 are NOT tried and later cues are ignored (text after the committed answer
   is runaway continuation).
- `style="rationale"` (models whose `mcq_style` is `rationale`): **only rule 0 applies**; no cue → `None`.
- `style="letter"` (default): if no cue occurs, rules 1–3 in order:
1. Leading letter: `^\s*[\(\[]?([A-E])(?:[\)\]:]|\.(?![A-Za-z]))` or the whole stripped text is a single
   letter. "A 45-year-old …" does **not** match (a letter followed by a space and a word is an article);
   "E.g., …" does **not** match (letter + `.` + letter).
2. Answer cue: the **LAST** match of `\b(?i:answer)(?i:\s+is|\s*[:=])\s*[\(\[]?([A-E])(?![A-Za-z])` —
   i.e. "answer is X" / "answer: X" / "answer = X". "option X" or "choice X" alone never fire ("Option A is
   incorrect … the answer is C" → C; "the answer is a beta blocker" does not parse).
3. Option text: whole-word, case-insensitive match of option values (normalised whitespace); exactly one
   option matches → its key; several → `None` (no earliest-mention credit).

## 6. Generation

### 6.1 Templates and stops
`phi2`: `Instruct: {system}\n{user}\nOutput:` (byte-identical to the pre-merge prompts); `chatml` (Qwen):
`<|im_start|>system…<|im_end|>…<|im_start|>assistant\n`; `zephyr` (TinyLlama): `<|system|>\n…</s>\n<|user|>\n…</s>\n<|assistant|>\n`.
Stops from `prompts.stops_for`. Context block `[Document n]` … `[END OF DOCUMENTS]` in every template.
The model config chooses the template; an engine never receives a prompt rendered for another template.

### 6.2 Sampling and determinism
Free-form `temperature=0.2`, `max_tokens=256`; MCQ greedy `temperature=0.0`, `max_tokens = mcq_max_tokens`
(16 for `letter`, 256 for `rationale` models). `seed` passed to every completion; `llm.reset()` before every
completion; `temperature` never passed to `Llama(...)`. Closed-book MCQ = same prompt without context.

### 6.3 Untrusted text neutralisation (`prompts.neutralize_untrusted`, applied to query, options, passages)
1. `<|` → `< |` and `|>` → `| >` (kills `<|im_start|>`, `<|endoftext|>`, `<|user|>`, …).
2. `</s>` → `< /s>`, `<s>` → `< s>`.
3. At a line start (after optional whitespace), `Instruct:`, `Output:`, `Question:`, `Context:`, `Options:`,
   `System:`, `User:`, `Assistant:` (case-insensitive) → the word followed by ` -` instead of `:`.
4. `[END OF DOCUMENTS]` → `(END OF DOCUMENTS)`; `[Document ` → `(Document ` (case-insensitive).
Result contains none of the template special tokens; applying it twice changes nothing.

### 6.4 Budget (single path: `pipeline.pack_prompt`, wrapped by `RAGPipeline.prepare_prompt`)
Settings come from the `settings` argument (the selected model's `EdgeConfig.generation_settings(model_id)`
when called by the orchestrator / clinical eval), else the pipeline's `generation_settings`.
1. `q = neutralize(query)`.
   - `kind="freeform"`: if `count_tokens(q) > max_query_tokens` → keep the **end** of the query
     (`truncate_to_tokens(q, …, keep="end")`: drop leading words), `query_truncated=True`.
   - `kind="mcq"`: the question and the options are **never** truncated.
2. `scaffold = render(prompt with q and no passages)`; `budget = n_ctx − max_tokens − count(scaffold) −
   context_safety_margin`; `budget ≤ 0` → `ContextOverflowError` (for MCQ: the item is recorded as a
   `context_overflow` — prediction `None`, counted in the results — never silently cut).
3. Passages (neutralised, rank order) fitted with `fit_passages_to_budget(…, budget)`; `passages_dropped`
   counted. 4. Final prompt rendered; assert `count(prompt) + max_tokens ≤ n_ctx` (else `ContextOverflowError`).
Token counts always via the engine's own `count_tokens` (= `create_completion` tokenisation).

### 6.5 Empty output
Whitespace-only → `answer_empty=True` (orchestrator, raw text kept) / `NO_ANSWER_MESSAGE` (`RAGAnswer.text`,
CLI display) / parse failure (MCQ).

## 7. Citations (never rewrite model text)

The answer is returned exactly as generated. Sources = the passages that were in the prompt, numbered as in
the prompt, listed separately. `cited_indices = prompts.parse_citations(answer, len(sources))`; `model_cited =
bool(cited_indices)`; `Source.cited = index in cited_indices`. Nothing is appended to, prepended to or
substituted in the answer; an empty answer is never replaced by passage text. UIs label uncited answers
"model gave no citation" instead of inventing one.

## 8. Asset manifest and verification (`AssetVerifier.check`)

| Manifest | Entry for asset | `strict` | Result |
|---|---|---|---|
| present | yes, size differs | any | refused, `ASSET_CHECKSUM_MISMATCH` (no hashing needed) |
| present | yes, sha256 differs | any | refused, `ASSET_CHECKSUM_MISMATCH` |
| present | yes, matches | any | usable, verified |
| present | no | false | usable, unverified (warning) |
| present | no | true | refused, `ASSET_NOT_IN_MANIFEST` |
| absent | – | false | usable, unverified (warning, once) |
| absent | – | true | refused, `MANIFEST_MISSING` |
| any | file missing | any | refused, `ASSET_MISSING` |
`manifest.verify=false` → every existing file usable/unverified (strict ignored, warning). Invalid manifest
JSON → `MANIFEST_INVALID` for every asset. A refused GGUF → retrieval-only; a refused encoder → that encoder
unavailable (the default falls back to the next available variant with a warning; none → `AssetError`).

**Strict scope.** The `strict` rows apply to *model* kinds only (`encoder_onnx`, `tokenizer`, `gguf`,
`reranker_file`). Corpus files (`data/medqa_raw/train.jsonl` = `corpus:medqa-memory`,
`data/med_knowledge/corpus.jsonl` = `corpus:med-knowledge`) are verified when an entry exists (mismatch →
refused, `CorpusUnavailableError` with code `ASSET_CHECKSUM_MISMATCH` in details) and are usable without an
entry in every mode.

**What verification means (state it this way in docs).** The manifest records integrity *since bundling*:
it is generated from the files on disk and is writable by the same user, so it is **not a signature and not
an authenticity check**. Authenticity of third-party downloads comes from `config.PINNED_SHA256`
(Phi-2 GGUF, TinyLlama GGUF, every file of the local cross-encoder copy): `download_model.py` and
`prepare_offline_bundle.py` refuse a file whose SHA-256 differs from its pin (exit 1); the manifest entry of
a pinned asset must equal the pin. Known limits, documented in README: the per-process hash cache keys on
(path, size, mtime_ns), so a same-size replacement with a restored mtime inside one running process is not
re-hashed; llama.cpp memory-maps the GGUF after verification (time-of-check vs time-of-use). Neither is a
defence against an attacker with write access to the bundle.

## 9. Hardware and model selection

- RAM: `psutil.virtual_memory()`; VRAM probed only when some model has `max_gpu_layers > 0` (02 §8).
- `n_gpu_layers`: `HARNESS_LM_N_GPU_LAYERS` if set; else 0 if `max_gpu_layers == 0`, profile `cpu_only`, no GPU,
  or `llama_gpu_offload` is not True; else `min(max_gpu_layers, n_layers, floor((free_vram_mb −
  vram_reserve_mb) / (gguf_size_mb / n_layers)))`, floored at 0.
- `select_llm(requested)`: candidates = configured models whose GGUF exists and is usable under §8.
  Explicit request → that model or an error. Otherwise profile `compact` → `compact_model`; `default`/`auto`/
  `cpu_only` → `default_model`; with `auto`, if `available_ram_mb < default.min_free_ram_mb + ram_headroom_mb`
  and `compact_model` is a usable candidate whose requirement fits → choose it (reason "low RAM"); if no
  usable compact model → keep the default and add a warning (never select an uninstalled model). If the
  chosen default is not usable → the first usable model in config order with a warning; none → retrieval-only.

## 10. Boundary rules (enforced by `python harness/hooks/dispatch.py check-boundaries`)

- **B1** No top-level import of torch / transformers / sentence_transformers / llama_cpp / streamlit / datasets /
  ir_datasets / matplotlib / fastapi / uvicorn / starlette / peft / bitsandbytes / accelerate / httpx / pandas /
  pyarrow in `src/harness_lm/**`, except `training.py` (torch, transformers) and `local_api/app.py` (fastapi,
  uvicorn, starlette, anyio). `local_api/__init__.py` and `local_api/bind.py` stay stdlib-only.
- **B2** No `outputs/`, `models/`, `data/`, `results/` path literals outside `config.py` (tests exempt).
- **B3** No `print(` in `src/harness_lm/**` except `cli.py`.
- **B4** The string "Correct Answer" (case-insensitive) appears only in `data.py` (tests exempt).
- **B5** `unsafe_allow_html=True` appears only in `ui.py`.
- **B6** No embedded tokens/secrets (HF `hf_…`, `sk-…`, GitHub tokens, private keys).
- **B7** No network client imports (`requests`, `httpx`, `urllib3`, `aiohttp`, `urllib.request`, `http.client`)
  and no `http(s)://` URL literal other than loopback (`127.0.0.1`, `localhost`) in `src/harness_lm/**` (except
  `config.py`) and `app.py`.
- **B8** Every `from_pretrained(`/`CrossEncoder(`/`SentenceTransformer(` call in `src/harness_lm/**` (except
  `training.py`) and `app.py` passes `local_files_only=True`.

## 11. Reporting metrics

- Accuracy always with n, the evaluated split and a Wilson 95% interval; parse-failure rate alongside. No
  macro precision/recall over option letters. Chance and majority-letter baselines reported.
- Config comparisons use the paired exact McNemar test between configs differing by one factor. Factors:
  `retrieval` (closed-book vs top-k context, same model and template), `corpus` (two corpora, everything else
  equal), `rerank` (with vs without the cross-encoder), `model` (= **the model together with its configured
  template, `mcq_style` and `mcq_max_tokens`**; always written out in full in the results and README). Every
  results file reports raw p-values AND Holm–Bonferroni adjusted p-values over all comparisons in that file;
  a difference is only called an improvement when the **Holm-adjusted** p < 0.05. **Relative-improvement
  percentages are not reported.**
- Each MCQ config also reports `context_overflows`, `query_truncated` (always 0 for MCQ),
  `mean_passages_in_prompt` and `passages_dropped_total`, so a "top_k=3" config that ran with fewer passages
  is visible.
- Retrieval: MRR@10 / Recall@10 with the exact candidate pool; MedQA answer-string ranking is called
  "answer-string ranking".
- Latency: warm-up ≥ 5 runs, then ≥ 50 timed runs; p50/p95 + hardware/thread settings. Generation
  telemetry: TTFT, tokens/s, prompt/completion tokens. Memory: current and **peak** RSS measured in the
  process that did the work, before it exits.
- Sizes in MB = 10^6 bytes. README/docs numbers must come from committed JSON produced by the current code,
  cited by path. Claims in `harness/doc_claims.json` are forbidden; the only exemptions are lines that carry
  the marker `(historical, invalid:` and lines under a Markdown heading containing the word "Historical".
- "Air-gapped" is never claimed from tests: the socket guard is a test aid; an air gap is an OS-level
  property (firewall / disconnected machine).

## 12. Safety of the demo

The app, CLI, API (`disclaimer` field) and README state that answers are for research/demo use, not medical
advice.
