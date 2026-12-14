# 02 — API Contracts

Public signatures every module must expose exactly (names, parameters, return shapes, errors). Private
helpers are free. Type hints use `from __future__ import annotations`; Python 3.10+ syntax is allowed.

## 1. `harness_lm.config` (exists; see file)

`Paths(root=...)` properties/methods: `outputs_dir models_dir data_dir results_dir medqa_raw_dir
medqa_split(split) retriever_split(split) teacher_margins_cache distill_dir distilled_hf
distilled_onnx_fp32 distilled_onnx_int8 distill_metrics distill_best_metrics medqa_hf medqa_onnx_fp32
medqa_onnx_int8 medqa_training_metrics medqa_training_plot finetune_checkpoint_dir phi2_gguf
reranker_local_dir index_dir(name) medqa_eval_results retriever_eval_results pubmedqa_eval_results
latency_results artifact_sizes`.
Dataclasses: `RetrievalSettings`, `RerankSettings`, `GenerationSettings`, `StudentVariant`.
Functions: `student_variants(paths=None)`, `available_student_variants(paths=None) -> dict[str, StudentVariant]`,
`default_student_variant(paths=None)` (raises `FileNotFoundError` naming every candidate).
Constants: `TEACHER_MODEL, BGE_QUERY_INSTRUCTION, STUDENT_BASE_MODEL, RERANKER_MODEL, PHI2_REPO_ID,
PHI2_FILENAME, MEDQA_HF_REPO, MEDQA_HF_CONFIG, ONNX_INPUT_NAMES, ONNX_OUTPUT_NAME, ONNX_OPSET, EMBEDDING_DIM,
INDEX_TYPES, RETRIEVAL_MODES, SPLITS`.

## 2. `harness_lm.data` (pure, stdlib)

```python
class DataError(ValueError): ...            # bad file / schema; message names path and 1-based line
class LeakageError(RuntimeError): ...       # corpus and eval overlap

@dataclass(frozen=True)
class MedQAExample:
    question: str; answer: str; answer_idx: str            # "A".."E"
    options: tuple[tuple[str, str], ...]                    # (("A","Chloramphenicol"), ...), sorted by key
    meta_info: str = ""
    def options_dicts(self) -> list[dict[str, str]]         # [{"key": "A", "value": "..."}...]
    @property
    def key(self) -> str                                    # question_key(self.question)

DEMO_DOCUMENTS: tuple[str, ...]                             # the 8 demo passages (unchanged text)

def read_jsonl(path, required_keys: Iterable[str] = ()) -> list[dict]      # DataError on bad JSON/missing keys
def write_jsonl(path, rows: Iterable[Mapping]) -> int                       # atomic (tmp + os.replace), utf-8, \n
def parse_medqa_row(row: Mapping, where: str = "") -> MedQAExample        # validates answer_idx ∈ option keys,
                                                                            #   answer == options[answer_idx]
def load_medqa_split(split, paths=None, limit=None) -> list[MedQAExample]  # FileNotFoundError names the
                                                                            #   download command
def question_key(text: str) -> str          # sha1 of casefolded, whitespace-collapsed text (hex, 16 chars)
def assert_disjoint(corpus: Iterable[MedQAExample], evaluation: Iterable[MedQAExample],
                    corpus_name="corpus", eval_name="eval") -> None        # LeakageError with overlap count
def case_memory_passage(ex: MedQAExample) -> str
        # f"Clinical case: {ex.question}\nCorrect answer: {ex.answer}"  (the ONLY answer-bearing format)
def build_case_memory(examples: Sequence[MedQAExample]) -> list[str]       # dedup by key, order preserved
def hash_split(examples: Sequence[MedQAExample], holdout_fraction: float, salt: str = "harness-lm")
        -> tuple[list[MedQAExample], list[MedQAExample]]                   # deterministic by question_key
def make_retriever_examples(examples: Sequence[MedQAExample], num_negatives: int = 3, seed: int = 42)
        -> list[dict]                       # {"query","positive","negatives":[...],"qkey"} ; negatives = other options
                                            #   whose text != positive (case/space-insensitive)
def parse_custom_corpus(text: str, max_docs: int = 500, max_chars: int = 2000)
        -> tuple[list[str], list[str]]      # (docs, warnings): one passage per non-empty line, stripped,
                                            #   deduped, truncated to max_chars, capped at max_docs
```

## 3. `harness_lm.vector_store`

```python
IndexType, RetrievalMode                                     # re-exported from config
def tokenize_lexical(text: str) -> list[str]                # lowercase [a-z0-9]+ minus stopwords; may be []
class BM25Index:
    def __init__(self, k1=1.5, b=0.75); def build(self, documents) -> BM25Index
    def score_all(self, query: str) -> np.ndarray            # float32, len = num_docs
    def search(self, query: str, top_k=10) -> list[tuple[int, float]]   # only scores > 0, descending
    def max_query_score(self, query: str) -> float           # Σ idf(t)·(k1+1) over unique matched-vocab terms
def l2_normalize(vectors) -> np.ndarray                     # C-contiguous float32 2-D; zero rows stay zero
def compute_corpus_hash(documents, index_type, model_signature="", hnsw_m=32) -> str
def rrf_fuse(ranked_lists: Sequence[Sequence[int]], weights: Sequence[float], k: int = 60)
        -> list[tuple[int, float]]                           # Σ w_i/(k+rank_i), descending, ties by first list
def assess_retrieval_confidence(results, query: str | None = None, *, min_semantic_score=0.40,
                                min_bm25_score=3.0, bm25: BM25Index | None = None) -> dict
        # {"confident": bool, "max_semantic_score": float, "max_bm25_score": float,
        #  "query_term_coverage": float, "reason": str}   rule in 04 §4
class FaissVectorStore:
    INDEX_FILENAME = "index.faiss"; METADATA_FILENAME = "metadata.json"; FORMAT_VERSION = 2
    def __init__(self, index_type="hnsw", hnsw_m=32, ef_construction=200, ef_search=64)
    is_built: bool (property); documents: list[str]; dim: int; corpus_hash: str; model_signature: str
    def build(self, documents, embeddings, model_signature="") -> FaissVectorStore
    def matches(self, documents, model_signature="", index_type=None, hnsw_m=None) -> bool
    def search(self, query_embedding=None, top_k=10, query_text=None, mode="semantic", rrf_k=60,
               semantic_weight=1.0, lexical_weight=1.0, candidate_pool=None) -> list[dict]
        # each result: {"index","text","score","semantic_score","bm25_score","retrieval_mode"}
        #   semantic_score = exact cosine for every returned doc when a query embedding is given, else 0.0
        #   bm25_score     = full-corpus BM25 for every returned doc when query_text is given, else 0.0
        #   score          = cosine (semantic) | bm25 (bm25) | RRF (hybrid)
    def save(self, index_dir) -> Path                        # atomic, see 01 D8
    @classmethod load(cls, index_dir) -> FaissVectorStore    # ValueError on checksum/count mismatch
    @classmethod load_or_build(cls, documents, encode_fn, index_dir=None, index_type="hnsw",
        model_signature="", force_rebuild=False, hnsw_m=32, ef_construction=200, ef_search=64)
        -> tuple[FaissVectorStore, bool]                     # (store, loaded_from_cache); cache errors are
                                                             #   logged (warning) then rebuilt; a failing save
                                                             #   is logged, not raised
```

## 4. `harness_lm.onnx_utils`

```python
def create_session(onnx_path, providers: Sequence[str] | None = None, intra_op_threads: int | None = None)
        -> ort.InferenceSession                             # default providers ["CPUExecutionProvider"]
def encode_onnx_texts(texts, tokenizer, session, max_length=256, batch_size=64) -> np.ndarray
        # (n, dim) float32; [] -> shape (0, 0); accepts tokenizers.Tokenizer or HF tokenizer; feeds exactly the
        # session's declared inputs (input_ids, attention_mask, and token_type_ids=0 if declared);
        # does not leave padding/truncation changed on a caller-owned Tokenizer (works on a copy).
        # batch_size is the tokenization chunk; the session runs ONE ROW AT A TIME on unpadded tokens, because
        # dynamic INT8 quantization computes one activation scale per input tensor (a padded multi-row run
        # makes each embedding depend on its batch-mates). Result: batch-invariant embeddings.
def file_sha256(path, prefix: int | None = 16) -> str
def model_signature(onnx_path, tokenizer_json, max_length: int) -> str
        # f"{sha256(onnx)[:16]}:{sha256(tokenizer)[:16]}:L{max_length}"
class OnnxEncoder:
    def __init__(self, onnx_path, tokenizer_path, max_length=256, batch_size=64, providers=None)
        # tokenizer_path: dir containing tokenizer.json, or the json file itself
    onnx_path: Path; max_length: int; signature: str (property); dim: int (property, from a probe encode)
    def encode(self, texts: Sequence[str]) -> np.ndarray     # unit-norm rows
    @classmethod from_variant(cls, variant: StudentVariant, **kw) -> OnnxEncoder
# lazy-torch export side
def export_encoder_onnx(encoder_model, onnx_path, sequence_length=128, opset=ONNX_OPSET) -> Path
        # mean-pool + L2 wrapper, inputs ONNX_INPUT_NAMES, output ONNX_OUTPUT_NAME, dynamic batch+sequence,
        # dynamo=False when supported; runs onnx.checker
def quantize_onnx_int8(fp32_path, int8_path, per_channel=True) -> Path   # quant_pre_process then
                                                                          # quantize_dynamic(QInt8)
def verify_onnx_parity(encoder_model, tokenizer, onnx_path, texts=None, atol=1e-4) -> float  # max abs diff;
                                                                          # raises AssertionError if > atol
def export_and_quantize_encoder(encoder_model, tokenizer, onnx_path, quantized_onnx_path=None,
        hf_save_dir=None, sequence_length=128) -> dict      # {"fp32_path","int8_path","fp32_mb","int8_mb",
                                                             #  "parity_max_abs_diff"}; MB = 1e6 bytes
def resolve_default_student_paths(paths=None) -> tuple[str, str]   # kept for compatibility; raises
                                                                    # FileNotFoundError if none exist
```

## 5. `harness_lm.prompts` (pure)

```python
STOP_FREEFORM: tuple[str, ...] = ("<|endoftext|>", "\nInstruct:", "\nQuestion:", "[Document", "[END OF DOCUMENTS]")
STOP_MCQ: tuple[str, ...] = ("<|endoftext|>", "\nInstruct:", "\nQuestion:", "\n\n")
ABSTAIN_MESSAGE: str          # "Insufficient evidence in the indexed corpus to answer this reliably ..."
NO_ANSWER_MESSAGE: str        # returned when the model produced only whitespace
def format_context(passages: Sequence[str]) -> str          # "[Document 1]\n...\n\n[Document 2]...\n\n[END OF DOCUMENTS]"
def build_freeform_prompt(question, passages, confident=True) -> str
def build_mcq_prompt(question, options: Sequence[tuple[str,str]] | Sequence[dict], passages=()) -> str
        # passages=() -> closed-book variant (no Context block)
def fit_passages_to_budget(passages, count_tokens: Callable[[str], int], budget_tokens: int,
                           min_passage_tokens: int = 32) -> list[str]
        # keep rank order; drop lower-ranked passages that do not fit; truncate the last kept passage
        # (word boundary) if useful; never returns more tokens than budget_tokens (sum of count_tokens)
```

## 6. `harness_lm.generation`

```python
class GeneratorUnavailableError(RuntimeError): ...
class Generator(Protocol):
    n_ctx: int
    def count_tokens(self, text: str) -> int: ...
    def generate(self, prompt: str, *, max_tokens: int, temperature: float, stop: Sequence[str]) -> str: ...
class LlamaCppGenerator:      # implements Generator
    def __init__(self, settings: GenerationSettings | None = None, paths: Paths | None = None)
        # FileNotFoundError naming `python scripts/download_model.py`; GeneratorUnavailableError if
        # llama_cpp is not importable; Llama(model_path, n_ctx, n_threads, n_gpu_layers, seed, verbose=False)
        # — never passes temperature to the constructor
def parse_option_letter(text: str, options: Sequence[tuple[str,str]] | Sequence[dict] | None = None,
                        letters: str = "ABCDE") -> str | None       # rules in 04 §5
def parse_yes_no_maybe(text: str) -> str | None                     # "yes" | "no" | "maybe" | None
```

## 7. `harness_lm.rerank`

```python
class Reranker(Protocol):
    def score(self, query: str, passages: Sequence[str]) -> list[float]: ...
class CrossEncoderReranker:
    def __init__(self, model: str | Path | None = None, paths=None, device="cpu")
        # model None -> local dir Paths.reranker_local_dir if it exists, else RERANKER_MODEL (HF cache)
    def score(self, query, passages) -> list[float]
def rerank(results: list[dict], scores: Sequence[float], keep: int) -> list[dict]
        # copies dicts, adds "rerank_score", stable sort desc, truncates to keep
```

## 8. `harness_lm.pipeline`

```python
@dataclass
class RAGAnswer:
    text: str; passages: list[dict]; confidence: dict; abstained: bool
    timings_ms: dict[str, float]          # keys: "retrieve", "rerank", "generate", "total"
    prompt_tokens: int | None = None
class RAGPipeline:
    def __init__(self, encoder, settings: RetrievalSettings | None = None, *, reranker=None,
                 rerank_settings: RerankSettings | None = None, generator=None,
                 generation_settings: GenerationSettings | None = None)
        # encoder: object with encode(texts)->ndarray and `signature` str (OnnxEncoder or a fake)
    store: FaissVectorStore | None; corpus: list[str]
    def index_corpus(self, documents, index_dir=None, force_rebuild=False) -> bool   # True if from cache
    def retrieve(self, query, top_k=None, mode=None, use_reranker=None) -> list[dict]
        # use_reranker None -> True iff a reranker is set; mode "bm25" never calls the encoder.
        # Re-ranking: keep = top_k if given else rerank_settings.keep; candidates = max(rerank_settings.candidates,
        # keep). use_reranker=True with no reranker loaded -> logged warning, results returned un-reranked (D4).
    def check_confidence(self, results, query) -> dict
    def answer(self, query, *, top_k=None, mode=None, use_reranker=None, abstain_on_low_confidence=True)
        -> RAGAnswer                      # GeneratorUnavailableError if no generator
    def answer_mcq(self, question, options, passages: Sequence[str] = ()) -> tuple[str | None, str]
        # (parsed letter or None, raw text); greedy temperature 0.0, STOP_MCQ, mcq_max_tokens, budgeted
    @classmethod
    def from_defaults(cls, variant_key=None, *, settings=None, load_reranker=False, load_generator=True,
                      generation_settings=None, paths=None) -> RAGPipeline
        # load_generator failures (missing GGUF / llama_cpp) -> logged warning, generator=None
```

## 9. `harness_lm.evaluation`

```python
def reciprocal_rank(ranked_ids: Sequence, relevant: Collection, k: int = 10) -> float
def mrr_at_k(rankings: Sequence[Sequence], relevants: Sequence[Collection], k=10) -> float
def recall_at_k(rankings, relevants, k=10) -> float
def accuracy(y_true, y_pred) -> float                         # None/“UNKNOWN” predictions count as wrong
def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]
def mcnemar_exact(a_correct: Sequence[bool], b_correct: Sequence[bool]) -> dict
        # {"b_only": int, "a_only": int, "p_value": float}  (two-sided exact binomial on discordant pairs)
def latency_summary(ms: Sequence[float]) -> dict             # {"n","mean","p50","p95","max"}
def sample_examples(examples, limit: int | None, seed: int) -> list   # seeded, order-stable subset
def evaluate_mcq(predict: Callable[[MedQAExample], tuple[str|None, str]], examples) -> dict
        # {"n","accuracy","ci95":[lo,hi],"parse_failures","parse_failure_rate","latency_ms":{...},
        #  "predictions":[{"key","gold","pred","raw"}...]}
def evaluate_medqa_rag(pipeline: RAGPipeline, eval_examples, corpus_examples, configs: Sequence[dict],
                       *, index_dir=None, include_closed_book=True) -> dict
        # calls data.assert_disjoint first; indexes build_case_memory(corpus_examples); each config dict:
        # {"name","top_k","mode","use_reranker"}; returns {"configs": {name: evaluate_mcq-result + 
        #  "gold_in_context_rate"}, "closed_book": {...}, "paired_vs_closed_book": {name: mcnemar},
        #  "n", "leakage_check", "chance_accuracy", "majority_letter"}; the caller adds eval_split/corpus_split/
        #  seed/limit. Raises ValueError for a use_reranker config without a reranker.
def evaluate_answer_ranking(encode: Callable[[Sequence[str]], np.ndarray], examples, candidate_pool: Sequence[str],
                            k=10) -> dict
        # keys are f"mrr_at_{k}"/f"recall_at_{k}" (mrr_at_10/recall_at_10 at the default k).
        # MedQA "answer-string ranking": rank candidate_pool (fixed, all distinct answers of train+val+test)
        # per question; {"n","mrr_at_10","recall_at_10","option_accuracy"} where option_accuracy = share of
        # questions whose own gold option scores highest among its own options
def write_results(path, payload: dict, provenance: dict) -> Path
        # adds {"schema": "harness-lm.results.v1", "created_utc", "provenance": {...}}; atomic write;
        # every "predictions" list moves to the sibling <stem>.predictions.jsonl (rows carry "config")
def build_provenance(command: str | Sequence[str], encoder=None, generator_settings=None) -> dict
        # context/03 §5 provenance block; encoder may be one encoder/variant/dict or a list of them (-> list)
```

## 10. `harness_lm.training` (torch at top level allowed)

```python
def set_seed(seed: int) -> None
def pool(last_hidden_state, attention_mask, mode: Literal["mean","cls"]) -> Tensor
def encode_hf(model, tokenizer, texts, *, device, max_length, batch_size=32, pooling="mean",
              normalize=True, query_instruction: str | None = None, grad=False, amp=False) -> Tensor
def teacher_encode(model, tokenizer, texts, *, is_query: bool, device, max_length, batch_size=32) -> Tensor
        # BGE convention: CLS pooling, L2, BGE_QUERY_INSTRUCTION prepended iff is_query
def relational_kd_loss(s_q, s_p, t_q, t_p, temperature=0.05) -> Tensor
        # KL(teacher || student) over in-batch query→passage score distributions (row-wise softmax)
def mnrl_loss(q, p, negs: list[Tensor], positives_text, negatives_text: list[list[str]],
              temperature=0.05, extra_mask: Tensor | None = None) -> Tensor
        # candidates = [p] + negs; masks EVERY column whose text equals the row's positive (except its own).
        # negs: K tensors of shape (B, d) with negs[k][j] = embedding of negatives_text[j][k] (per-row text lists,
        # as in the retriever JSONL "negatives" field); column B*(k+1)+j is negs[k][j]. Text match is
        # casefold + whitespace-collapse. extra_mask (bool, (B, B*(1+K))) ORs in known false negatives
        # (distill.py: columns judged relevant to the row's query in the qrels); column i is never masked.
def margin_mse_loss(q, p, negs, t_pos, t_negs) -> Tensor
def soft_margin_loss(q, p, negs, margin=0.15) -> Tensor
def optimizer_steps_per_epoch(num_batches: int, grad_accum: int) -> int   # ceil
def accumulation_divisor(step_index: int, num_batches: int, grad_accum: int) -> int
        # micro-batches in the current accumulation window (last window may be shorter)
class BestCheckpoint:
    def __init__(self, mode="max"); best: float | None; best_step: Any
    def update(self, value, model, step) -> bool          # deep-copies state_dict to CPU on improvement
    def restore(self, model) -> None                      # RuntimeError if nothing recorded
def teacher_cache_key(texts_digest: str, model: str, max_length: int, pooling: str, instruction: str|None) -> str
def digest_texts(texts: Iterable[str]) -> str            # sha256 over length-prefixed utf-8
```

## 11. `harness_lm.ui` (pure)

```python
def esc(text) -> str                                   # html.escape + neutralise "$" and "*" ("&#36;" "&#42;")
def result_card_html(rank: int, item: dict) -> str      # escaped text + score line (+rerank if present)
def results_block_html(results: Sequence[dict], empty_text="No matching documents found.") -> str
        # ONE html string: <div class='card'>…items…</div>
def passages_block_html(passages: Sequence[str]) -> str
def answer_block_html(answer: str) -> str
def latency_badge_html(label: str, ms: float, slow: bool = False) -> str
def corpus_cache_key(documents: Sequence[str]) -> str   # sha256 of length-prefixed docs (16 hex)
def index_name(corpus_key: str, encoder_key: str, index_type: str) -> str   # f"{corpus}_{encoder}_{type}"
```

## 12. `harness_lm.cli`

```
harness-lm ask "question" [--mode hybrid|semantic|bm25] [--index-type hnsw|flat] [--top-k N]
               [--rerank] [--encoder medqa_ft|distilled] [--corpus demo|medqa-memory|FILE.txt]
               [--no-generate] [--no-abstain] [--rebuild-index] [--json]
harness-lm eval-medqa [--eval-split test|val] [--corpus-split train|val-half] [--limit N] [--seed 42]
               [--configs default|quick] [--encoder ...] [--no-closed-book] [--output PATH]
harness-lm info            # resolved paths, which artifacts exist, versions, thread settings
```
`main(argv=None) -> int`; exit 0 success, 1 runtime failure (message on stderr), 2 usage error.
`ask` with no subcommand: `harness-lm "question"` is accepted (legacy `--query` flag also accepted by
`rag_pipeline.py`). `--eval-medqa` on `rag_pipeline.py` maps to `eval-medqa`.
