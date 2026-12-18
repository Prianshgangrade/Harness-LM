# 02 — API Contracts

Public signatures every module must expose exactly (names, parameters, return shapes, errors). Private
helpers are free. Type hints use `from __future__ import annotations`; Python 3.10+ syntax is allowed.
"(unchanged)" means the signature in the pre-merge `main` contract stays exactly as it was.

## 1. `harness_lm.errors` (pure, stdlib)

```python
class ErrorCode(str, Enum):
    VALIDATION_ERROR; CONFIG_INVALID; ASSET_MISSING; ASSET_CHECKSUM_MISMATCH; ASSET_NOT_IN_MANIFEST;
    MANIFEST_MISSING; MANIFEST_INVALID; CORPUS_UNAVAILABLE; INDEX_BUILD_FAILED; ENGINE_NOT_READY;
    CONTEXT_OVERFLOW; GENERATION_FAILED; GENERATION_TIMEOUT; OFFLINE_POLICY_VIOLATION; INTERNAL_ERROR
    # value == name

class HarnessError(Exception):
    code: ErrorCode = ErrorCode.INTERNAL_ERROR
    def __init__(self, message: str, *, code: ErrorCode | None = None, component: str = "",
                 details: Mapping[str, Any] | None = None, recoverable: bool = True)
    message: str; component: str; details: dict; recoverable: bool
    def to_dict(self) -> dict      # {"code","message","component","recoverable","details"} (JSON-safe)

class ConfigError(HarnessError, ValueError):            code = CONFIG_INVALID
class AssetError(HarnessError, FileNotFoundError):      code = ASSET_MISSING        # also used with
                                                        #   ASSET_CHECKSUM_MISMATCH / ASSET_NOT_IN_MANIFEST /
                                                        #   MANIFEST_MISSING / MANIFEST_INVALID
class CorpusUnavailableError(HarnessError, FileNotFoundError): code = CORPUS_UNAVAILABLE
class GeneratorUnavailableError(HarnessError, RuntimeError):   code = ENGINE_NOT_READY
EngineNotReadyError = GeneratorUnavailableError          # alias, same class
class ContextOverflowError(HarnessError, ValueError):   code = CONTEXT_OVERFLOW
class GenerationError(HarnessError, RuntimeError):      code = GENERATION_FAILED
class GenerationTimeoutError(GenerationError):          code = GENERATION_TIMEOUT
class OfflineViolationError(HarnessError, RuntimeError): code = OFFLINE_POLICY_VIOLATION
```
`GeneratorUnavailableError("msg")` (positional message only) must keep working (legacy call sites).

## 2. `harness_lm.config` (pure)

`Paths(root=...)` — all main properties (unchanged): `outputs_dir models_dir data_dir results_dir medqa_raw_dir
medqa_split(split) retriever_split(split) retriever_manifest teacher_margins_cache distill_dir distilled_hf
distilled_onnx_fp32 distilled_onnx_int8 distill_metrics distill_best_metrics medqa_hf medqa_onnx_fp32
medqa_onnx_int8 medqa_training_metrics medqa_training_plot finetune_checkpoint_dir phi2_gguf reranker_local_dir
index_dir(name) medqa_eval_results retriever_eval_results pubmedqa_eval_results latency_results artifact_sizes
historical_results_dir`, plus:

| Property / method | Value (relative to root) |
|---|---|
| `config_dir`, `edge_config` | `config/`, `config/edge_config.yaml` (env `HARNESS_LM_CONFIG` overrides `edge_config`) |
| `manifest` | `models/manifest.json` |
| `llms_dir`, `tinyllama_gguf`, `qwen_med_gguf` | `models/llms/`, `models/llms/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf`, `models/llms/qwen2.5-1.5b-med-qlora.Q4_K_M.gguf` |
| `qwen_base_dir` | `models/hf/Qwen2.5-1.5B-Instruct` |
| `medmcqa_dir`, `medmcqa_split(split)` | `data/medmcqa/`, `data/medmcqa/{train,validation}.jsonl` (split ∈ `MEDMCQA_SPLITS`) |
| `med_knowledge_dir`, `med_knowledge_corpus`, `med_knowledge_manifest` | `data/med_knowledge/`, `.../corpus.jsonl`, `.../build_manifest.json` |
| `sft_dir`, `sft_split(split)` | `data/sft/`, `data/sft/medmcqa_rationale_{train,val,test}.jsonl` |
| `rationale_retriever_split(split)` | `data/rationale_retriever_{train,val}.jsonl` |
| `rationale_hf`, `rationale_onnx_fp32`, `rationale_onnx_int8`, `rationale_training_metrics`, `rationale_training_plot`, `rationale_checkpoint_dir` | `outputs/rationale_student_hf`, `outputs/rationale_student.onnx`, `outputs/rationale_student_quantized.onnx`, `outputs/rationale_training_metrics.json`, `outputs/rationale_training_plot.png`, `models/rationale_retriever_checkpoints/best` |
| `qlora_dir`, `qlora_adapter_dir`, `qlora_merged_dir`, `qlora_metrics` | `outputs/qwen_med_qlora/`, `.../adapter`, `.../merged`, `.../qlora_metrics.json` |
| `clinical_eval_results` | `results/clinical_rag_eval.json` |
| `confidence_calibration` | `results/confidence_calibration.json` |
| `relative(path) -> str` | POSIX path relative to root; `ValueError` if outside root |

Dataclasses (frozen, validated in `__post_init__`):
- `RetrievalSettings` (unchanged fields) **+** `encode_workers: int = field(default_factory=resolve_encode_workers)`
  (must be ≥ 1). `encode_batch_size` stays (tokenisation chunk). `lexical_weight` default stays **1.0**.
- `RerankSettings` (unchanged).
- `GenerationSettings` (unchanged fields; `n_threads` default = `resolve_n_threads()`) **+** `max_query_tokens:
  int = 256` (≥ 16), `template: str = "phi2"` (∈ `TEMPLATES`, a tuple constant in `config` that `prompts`
  imports), `n_batch: int = 512`, `use_mmap: bool = True`, `generation_timeout_s: float = 120.0` (> 0),
  `lock_wait_timeout_s: float = 300.0` (> 0), `mcq_style: Literal["letter","rationale"] = "letter"`.
- `StudentVariant` (unchanged).

Precedence helpers (the only places these values are resolved; CLI flag > env > YAML > default):
```python
def resolve_encode_workers(cli: int | None = None, yaml_value: int = 0) -> int
    # cli if not None (>= 1) -> env HARNESS_LM_ENCODE_WORKERS (int >= 1, else ConfigError) -> yaml_value if > 0
    #   -> min(8, os.cpu_count() or 1)
def resolve_n_threads(cap: int | None = None) -> int
    # env HARNESS_LM_N_THREADS (int >= 1, else ConfigError) -> min(cap or 8, physical cores
    #   (psutil.cpu_count(logical=False), imported lazily) or os.cpu_count() or 1)
def resolve_n_gpu_layers() -> int | None     # env HARNESS_LM_N_GPU_LAYERS (int >= 0) or None
```

Functions: `student_variants(paths=None)` → `[medqa_ft, distilled, rationale_ft]` in that order
(`rationale_ft` = `outputs/rationale_student_quantized.onnx` + `outputs/rationale_student_hf`);
`available_student_variants(paths=None)`; `default_student_variant(paths=None)` (unchanged semantics).

Constants (main's, plus): `CORPUS_MEDQA_MEMORY = "medqa-memory"`, `CORPUS_MEDQA_MEMORY_DEMO =
"medqa-memory-demo"`, `CORPUS_MED_KNOWLEDGE = "med-knowledge"`, `CORPUS_DEMO = "demo"`, `CORPUS_KEYS =
(medqa-memory, medqa-memory-demo, med-knowledge, demo)`, `DEFAULT_CORPUS = "medqa-memory"`,
`MEDMCQA_HF_REPO = "openlifescienceai/medmcqa"`, `MEDMCQA_FILES = {"train": "data/train-00000-of-00001.parquet",
"validation": "data/validation-00000-of-00001.parquet"}`, `MEDMCQA_SPLITS = ("train", "validation")`,
`PUBMEDQA_HF_REPO = "qiaojin/PubMedQA"`, `PUBMEDQA_FILES = {"pqa_artificial": "pqa_artificial/train-00000-of-00001.parquet",
"pqa_labeled": "pqa_labeled/train-00000-of-00001.parquet"}`, `QWEN_BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"`,
`TINYLLAMA_REPO_ID = "TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF"`, `TINYLLAMA_FILENAME`, `QWEN_MED_GGUF_FILENAME`,
`LLAMA_CPP_REPO_URL = "https://github.com/ggml-org/llama.cpp"`, `LLAMA_CPP_TAG` (a release tag, e.g. `"b4600"`;
the implementer pins one that converts Qwen2.5 and records it in progress.md), `LLAMA_CPP_WHEEL_INDEX =
"https://abetlen.github.io/llama-cpp-python/whl/cpu"`, `LLAMA_CPP_INSTALL_HINT` (moved here from
generation.py), `OFFLINE_ENV_DEFAULTS` (01 §8 table), `NEAR_DUP_NGRAM = 8`, `NEAR_DUP_THRESHOLD = 0.5`,
`NEAR_DUP_STEM_JACCARD = 0.5`, `NEAR_DUP_MIN_SHARED_OPTIONS = 2`, `SHORT_STEM_WORDS = 8` (04 §2.3),
`TEMPLATES = ("phi2", "chatml", "zephyr")`, `CUSTOM_CORPUS_KEY_RE = r"^custom-[0-9a-f]{12}$"`,
`CUSTOM_CORPUS_CACHE_SIZE = 4`, `SFT_TARGET_MAX_WORDS = 150`, `SFT_TARGET_MAX_TOKENS = 240`
(= qwen_med `mcq_max_tokens` 256 − 16), `IN_DOMAIN_PROBES` / `OFF_DOMAIN_PROBE` (04 §4),
`OFF_DOMAIN_CALIBRATION_QUERIES` (tuple of ≥ 40 general-domain queries, none medical; 04 §4.1),
`MAX_REQUEST_BYTES = 65536`, and
`PINNED_SHA256: dict[str, str]` — relative path → SHA-256 of third-party downloads: `models/phi-2.Q4_K_M.gguf`
= `324356668fa5ba9f4135de348447bb2bbe2467eaa1b8fcfb53719de62fbd2499` (hashed from the copy on the dev machine
2026-12-15), the TinyLlama GGUF and every file of the cross-encoder copy (values filled from Hugging Face LFS /
file metadata by the implementer and checked by the `network` feature CLI-012).
HF parquet file names are verified by the `network` feature KNW-010; if the hub layout differs, the
human approves the corrected constants.

## 3. `harness_lm.offline` (pure, stdlib)

```python
def apply_offline_env(enabled: bool | None = None) -> dict[str, str]
    # enabled None -> not (os.environ.get("HARNESS_LM_ALLOW_NETWORK") == "1"); when enabled, os.environ.setdefault
    # for every OFFLINE_ENV_DEFAULTS item; returns {name: value_now} for those names. Idempotent.
def offline_env_active() -> bool                 # HF_HUB_OFFLINE == "1" and TRANSFORMERS_OFFLINE == "1"
def enable_socket_guard() -> None                # patches the functions of 01 D23; loopback (127.0.0.0/8, ::1,
                                                 #   "localhost", AF_UNIX) allowed; others raise OfflineViolationError
def disable_socket_guard() -> None               # restores the exact original callables; idempotent
def socket_guard_active() -> bool
@contextmanager
def socket_guard() -> Iterator[None]
def maybe_enable_socket_guard(config_flag: bool = False) -> bool
    # enables iff HARNESS_LM_SOCKET_GUARD == "1" or config_flag; returns whether active
```
`harness/offline_guard.py` re-exports `enable_socket_guard as enable_offline_guard`, `disable_socket_guard as
disable_offline_guard`, `socket_guard as offline_guard_context`, `OfflineViolationError` (test aid only).

## 4. `harness_lm.data` (pure, stdlib)

Unchanged: `DataError`, `LeakageError`, `MedQAExample`, `DEMO_DOCUMENTS`, `read_jsonl`, `write_jsonl`,
`parse_medqa_row`, `load_medqa_split`, `question_key`, `assert_disjoint`, `case_memory_passage`,
`build_case_memory`, `hash_split`, `make_retriever_examples`, `parse_custom_corpus`.
`MedQAExample.answer_idx` may be any option key ("A".."E"); 4-option examples (MedMCQA) are valid.

Added (near-duplicate guard, rules Q and P of 04 §2.3):
```python
def normalize_for_overlap(text: str) -> list[str]      # casefold, every non-alphanumeric run -> one space, split
def word_shingles(words: Sequence[str], n: int = NEAR_DUP_NGRAM) -> frozenset[str]
        # contiguous n-word shingles joined by " "; fewer than n words -> frozenset() (rules handle short stems)
def contains_phrase(needle: Sequence[str], haystack: Sequence[str]) -> bool   # contiguous word subsequence
def option_set(options) -> frozenset[str]              # normalised option texts (" ".join(words)), empties dropped;
                                                       #   accepts MedQAExample.options pairs, dicts or strings
EvalItem = MedQAExample | str                          # str = question without options (PubMedQA)
@dataclass(frozen=True)
class NearDupHit:
    index: int; eval_index: int; rule: Literal["q1","q2","q3","p1","p2"]; score: float
class NearDupIndex:
    def __init__(self, eval_items: Sequence[EvalItem])
    def question_hit(self, question: str, options=()) -> NearDupHit | None   # rule Q; index = -1; first eval index
                                                                             #   (lowest) among matches
    def passage_hit(self, text: str) -> NearDupHit | None                    # rule P; idem
    def question_hits(self, items: Sequence[EvalItem]) -> list[NearDupHit]   # ordered by index
    def passage_hits(self, texts: Sequence[str]) -> list[NearDupHit]         # ordered by index
def filter_near_duplicates(texts: Sequence[str], eval_items: Sequence[EvalItem]) -> tuple[list[str], list[dict]]
        # rule P; (kept texts in order, removed [{"index","eval_index","rule","score"}])
def filter_question_near_duplicates(examples: Sequence[MedQAExample], eval_items: Sequence[EvalItem])
        -> tuple[list[MedQAExample], list[dict]]          # rule Q; same removed-row shape
def assert_no_near_duplicates(texts, eval_items, *, name="corpus", eval_name="eval") -> None
        # rule P; LeakageError with hit count + first 3 hits
def eval_question_texts(examples: Iterable[MedQAExample]) -> list[str]   # question stems (options excluded)
```
`preprocess_medqa.py` uses `filter_question_near_duplicates(train, val + test)`.

## 5. `harness_lm.knowledge` (pure)

```python
REFERENCE_CARDS: tuple[str, ...]      # generic biostatistics/epidemiology definitions (study designs, bias types,
                                      #   sensitivity/specificity/PPV/NPV, NNT, likelihood ratios, CI, p-value,
                                      #   power, incidence/prevalence, relative/attributable risk, odds ratio);
                                      #   each a definition, never a question/option list/vignette.
@dataclass(frozen=True)
class KnowledgePassage:
    id: str; source: Literal["medmcqa_train", "pubmedqa_artificial", "reference_card"]; subject: str; text: str
    def passage(self) -> str          # f"[{subject}] {text}" if subject else text  (what gets indexed)
def parse_medmcqa_row(row: Mapping, where: str = "") -> tuple[MedQAExample, str, str]
        # -> (example with options A-D from opa..opd, answer_idx = "ABCD"[cop], meta_info = subject_name,
        #     explanation (raw, may be ""), row id); DataError if cop not in 0..3, choice_type != "single",
        #     an option empty, options not distinct (casefold), or question empty
def clean_explanation(raw: str) -> str          # rules in 04 §2.5; idempotent
def parse_pubmedqa_row(row: Mapping, where: str = "") -> tuple[str, str, str]   # (pubid, question, passage text =
                                                # " ".join(contexts) + " " + long_answer, whitespace-collapsed)
def medmcqa_passages(rows: Iterable[tuple[MedQAExample, str, str]], min_words: int = 12) -> list[KnowledgePassage]
def pubmedqa_passages(rows: Iterable[tuple[str, str, str]], exclude_pubids: Collection[str]) -> list[KnowledgePassage]
def reference_card_passages() -> list[KnowledgePassage]
def dedup_passages(passages: Sequence[KnowledgePassage]) -> tuple[list[KnowledgePassage], int]
        # exact dedup on " ".join(normalize_for_overlap(text)); first occurrence wins; returns (kept, removed_count)
def cap_explanation(explanation: str, max_words: int = SFT_TARGET_MAX_WORDS) -> tuple[str, bool]
        # cleaned explanation cut at a word boundary to <= max_words words; (text, truncated)
def rationale_target(explanation: str, answer_idx: str, max_words: int = SFT_TARGET_MAX_WORDS) -> str
        # f"{cap_explanation(clean_explanation(explanation), max_words)[0]}\nFinal Answer: {answer_idx}"
        #   (the "Final Answer" line is always present; no end token here - the trainer appends it, sft §6)
def group_near_duplicates(examples: Sequence[MedQAExample]) -> list[int]
        # union-find over rule Q (04 §2.3) among the examples; returns group id per example = smallest member
        #   index; deterministic
def split_groups(keys: Sequence[str], groups: Sequence[int], fractions: Sequence[float], salt: str)
        -> list[int]                                       # split index per row; every member of a group gets the
                                                           #   split of hash(salt + min key of the group)
def make_sft_record(ex: MedQAExample, explanation: str, context: Sequence[str], *, row_id: str, split: str) -> dict
        # 03 §4 schema; parts from prompts.build_mcq_prompt_parts(question, options, context,
        #   template="chatml", style="rationale"); "prompt" = "".join(parts)
def make_rationale_pairs(rows, split_of: Sequence[int], num_negatives: int = 3, seed: int = 42) -> dict[str, list[dict]]
        # {"train": [...], "val": [...]}; split_of[i] = 0 (train) / 1 (val) from split_groups(..., (0.9, 0.1),
        # "harness-lm-rationale"); each pair {"query": question, "positive": capped cleaned explanation,
        # "negatives": [explanations of OTHER rows of the SAME split, seeded], "qkey": question_key(question)}
def sft_context_pools(passage_ids: Sequence[str], passage_texts: Sequence[str], row_split: Mapping[str, str],
                      targets_by_split: Mapping[str, Sequence[str]]) -> dict[str, list[int]]
        # 04 §2.7 step 3: allowed passage indices per split ("train","val","test")
```

## 6. `harness_lm.sft` (pure; tokenizer passed in)

```python
@dataclass(frozen=True)
class SFTFeatures:
    input_ids: list[int]; labels: list[int]; passages_kept: int; context_truncated: bool; target_truncated: bool
def build_sft_features(record: Mapping, *, tokenize: Callable[[str], list[int]], max_length: int,
                       end_token: str = "<|im_end|>", target_max_tokens: int = SFT_TARGET_MAX_TOKENS,
                       ignore_index: int = -100) -> SFTFeatures | None
        # record = an SFT JSONL row (03 §4). tokenize(text) must tokenise special tokens as specials and add no
        #   BOS/EOS (Qwen2 tokenizer: add_special_tokens=False). Steps:
        # 1. target = record["target"]; while len(tokenize(target + end_token)) > target_max_tokens: drop the last
        #    explanation word (the "Final Answer: X" line is always kept) -> target_truncated
        # 2. target_ids = tokenize(target + end_token)  (the LAST labelled id is the end-token id)
        # 3. passages fitted passage-wise: prompts.fit_passages_to_budget(record["context_passages"], count,
        #    max_length - len(ids(prefix)) - len(ids(suffix)) - len(target_ids) - len(ids(render_context_block([]))))
        #    then context = prompts.render_context_block(kept) (always ends with "[END OF DOCUMENTS]" + "\n\n"
        #    when non-empty) -> context_truncated = fewer/shorter passages than stored
        # 4. input_ids = ids(prefix) + ids(context) + ids(suffix) + target_ids; None (row dropped) if
        #    prefix + suffix + target_ids alone exceed max_length
        # 5. labels = ignore_index for every prompt position, target ids (incl. end token) for target positions
@dataclass
class SFTStats:
    rows_in: int; duplicates_removed: int; context_truncated: int; target_truncated: int; dropped_too_long: int
    rows_out: int
```
Segment rule (prompts §7): `prompt_prefix` ends right after the user-role header newline
(`"<|im_start|>user\n"`), the context block starts with `"Context:"` and ends with `"\n\n"`, the suffix starts
with `"Question:"`. For every non-truncated row `ids(prefix) + ids(context) + ids(suffix) == ids(prompt)`
(QLR-002 checks this with the real Qwen2 tokenizer files when present, else the tiny test tokenizer).

## 7. `harness_lm.prompts` (pure)

Unchanged: `STOP_FREEFORM`, `STOP_MCQ` (these ARE the phi2 stops), `ABSTAIN_MESSAGE`, `NO_ANSWER_MESSAGE`,
`format_context`, `fit_passages_to_budget`.
```python
TEMPLATES = config.TEMPLATES                            # ("phi2", "chatml", "zephyr"), imported not redefined
@dataclass(frozen=True)
class PromptParts:
    prefix: str; context: str; suffix: str               # "".join == the full prompt
def render_context_block(passages: Sequence[str]) -> str
        # "" when no passages, else "Context:\n" + format_context(neutralised passages) + "\n\n"
def build_mcq_prompt_parts(question, options, passages=(), *, template="phi2", style="letter") -> PromptParts
        # prefix = template header up to and including the user-turn opening (chatml: "...<|im_start|>user\n";
        #   phi2: "Instruct: {system}\n"; zephyr: "...<|user|>\n"), context = render_context_block(passages),
        #   suffix = question + options + answer instruction + the template's assistant opening
@dataclass(frozen=True)
class ChatTemplate:
    name: str; special_tokens: tuple[str, ...]; stop_freeform: tuple[str, ...]; stop_mcq: tuple[str, ...]
    def render(self, system: str, user: str) -> str
        # phi2:   f"Instruct: {system}\n{user}\nOutput:"
        # chatml: f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"
        # zephyr: f"<|system|>\n{system}</s>\n<|user|>\n{user}</s>\n<|assistant|>\n"
def get_template(name: str) -> ChatTemplate          # ValueError for unknown names
def stops_for(template: str, kind: Literal["freeform","mcq"], style: str = "letter") -> tuple[str, ...]
        # phi2 freeform = STOP_FREEFORM, phi2 mcq = STOP_MCQ; chatml = ("<|im_end|>", "<|endoftext|>", "<|im_start|>");
        # zephyr = ("</s>", "<|user|>", "<|system|>"); style "rationale" never contains "\n\n"
def neutralize_untrusted(text: str) -> str           # 04 §6.3; idempotent
def build_freeform_prompt(question, passages, confident=True, *, template: str = "phi2") -> str
def build_mcq_prompt(question, options, passages=(), *, template: str = "phi2",
                     style: Literal["letter","rationale"] = "letter") -> str
        # = "".join(build_mcq_prompt_parts(...)); neutralises question, options and passages; phi2 + letter
        # output is byte-identical to the pre-merge prompts for inputs without untrusted markers; "rationale"
        # asks for a short explanation ending with a line "Final Answer: <letter>"
def truncate_to_tokens(text: str, count_tokens: Callable[[str], int], max_tokens: int,
                       keep: Literal["start","end"] = "start") -> tuple[str, bool]
        # word-boundary truncation keeping the start (drop trailing words) or the end (drop leading words);
        # (text, truncated); result count_tokens <= max_tokens
def parse_citations(text: str, num_passages: int) -> list[int]
        # markers "[n]", "[n, m]", "[Document n]" (case-insensitive); unique valid 1..num_passages in order of first
        # appearance; invalid indices ignored
```

## 8. `harness_lm.offline_asset_manager` (pydantic v2; all models `ConfigDict(extra="forbid")`)

Package layout (exact files; `__init__.py` re-exports exactly the names listed):
`offline_asset_manager/{__init__,edge_config,manifest,hardware,manager}.py` — exports `EdgeConfig`,
`load_edge_config`, `default_edge_config_yaml`, `ConfidenceThresholds`, `Manifest`, `ManifestEntry`,
`AssetVerifier`, `load_manifest`, `write_manifest`, `sha256_file`, `entry_for`, `GpuInfo`, `HardwareReport`,
`probe_gpu`, `probe_hardware`, `parse_nvidia_smi`, `gpu_layers_for`, `LLMChoice`, `OfflineAssetManager`.
(The antigravity file `offline_asset_manager/config.py` is replaced by `edge_config.py` and must not exist.)

`edge_config.py` (schema; YAML keys = field names; defaults derived from `config.py`):
```python
class OfflineSection:   enforce_env: bool = True; socket_guard: bool = False
class ManifestSection:  verify: bool = True; strict: bool = False      # path = Paths.manifest (not configurable)
class HardwareSection:  profile: Literal["auto","default","compact","cpu_only"] = "auto"
                        ram_headroom_mb: int = 512 (>=0); vram_reserve_mb: int = 512 (>=0)
                        cpu_threads_cap: int = 8 (>=1)       # used by config.resolve_n_threads(cap)
class EncoderEntry:     onnx: RelPath; tokenizer_dir: RelPath; optional: bool = False
class RerankerSection:  enabled: bool = False; local_dir: RelPath; candidates: int = 10; keep: int = 3
class ConfidenceThresholds: min_semantic: float (0..1); min_bm25: float (>=0); min_coverage: float (0..1)
                        source: str        # "calibrated: results/confidence_calibration.json@<created_utc>" | "default"
class RetrieverSection: default_encoder: str = "medqa_ft"; encoders: dict[str, EncoderEntry]  # medqa_ft, distilled,
                        #   rationale_ft (optional=True)
                        default_corpus: Literal[CORPUS_KEYS] = "medqa-memory"
                        max_length: int = 256 (8..512); encode_workers: int = 0
                        #   (0 = unset; effective value = config.resolve_encode_workers(cli, yaml_value))
                        index_type: Literal["hnsw","flat"] = "hnsw"; mode: Literal["hybrid","semantic","bm25"] = "hybrid"
                        top_k: int = 5 (1..50); rrf_k: int = 60; semantic_weight: float = 1.0; lexical_weight: float = 1.0
                        min_semantic_confidence: float = 0.40; min_bm25_confidence: float = 3.0
                        min_term_coverage: float = 0.5        # global defaults (04 §4)
                        confidence: dict[str, ConfidenceThresholds] = {}
                        #   key "<encoder>/<corpus>" (e.g. "medqa_ft/medqa-memory"); overrides the global defaults for
                        #   that pair; values written from scripts/calibrate_confidence.py output (04 §4.1)
                        reranker: RerankerSection
    def thresholds_for(self, encoder: str, corpus: str) -> ConfidenceThresholds   # override or global defaults
class LLMEntry:         gguf: RelPath; template: Literal["phi2","chatml","zephyr"]; n_ctx: int = 2048 (256..32768)
                        n_batch: int = 512; n_layers: int (>=1); max_gpu_layers: int = 0 (>=0); use_mmap: bool = True
                        min_free_ram_mb: int (>=0); mcq_style: Literal["letter","rationale"] = "letter"
                        mcq_max_tokens: int = 16 (1..1024); optional: bool = True
class LLMSection:       default_model: str = "phi2"; compact_model: str | None = "tinyllama"
                        models: dict[str, LLMEntry]     # phi2 (optional=False), qwen_med, tinyllama
                        seed: int = 42; freeform_temperature: float = 0.2; freeform_max_tokens: int = 256
                        context_safety_margin: int = 64; max_query_tokens: int = 256
                        generation_timeout_s: float = 120.0; lock_wait_timeout_s: float = 300.0
class ApiSection:       host: str = "127.0.0.1"; port: int = 8000 (1..65535)
                        allowed_hosts: list[str] = ["127.0.0.1", "localhost"]; max_query_chars: int = 4096
class EdgeConfig:       version: Literal[2] = 2; offline; manifest; hardware; retriever; llm; api
    def resolve(self, rel: str, paths: Paths | None = None) -> Path     # root / rel
    def retrieval_settings(self, *, workers: int | None = None) -> RetrievalSettings
        # every retriever field mapped; encode_workers = resolve_encode_workers(workers, retriever.encode_workers)
    def rerank_settings(self) -> RerankSettings
    def generation_settings(self, model_id: str, paths: Paths | None = None) -> GenerationSettings
        # model entry (gguf path, template, n_ctx, n_batch, use_mmap, mcq_style, mcq_max_tokens) + llm section
        # (seed, freeform_temperature -> temperature, freeform_max_tokens -> max_tokens, context_safety_margin,
        # max_query_tokens, generation_timeout_s, lock_wait_timeout_s); n_threads =
        # resolve_n_threads(hardware.cpu_threads_cap); n_gpu_layers from select_llm (04 §9)
RelPath = Annotated[str, AfterValidator(...)]   # non-empty, relative, POSIX, no ".." segment, no drive letter
def load_edge_config(path: str | Path | None = None, paths: Paths | None = None) -> EdgeConfig
        # path None -> Paths.edge_config; missing file -> EdgeConfig() (defaults); YAML/validation errors ->
        # ConfigError(code CONFIG_INVALID, details={"errors": [{"loc": "llm.models.phi2.n_ctx", "msg": ...}]});
        # validators: default_model/compact_model/default_encoder must be keys of their dicts; a dict key must match
        # ^[a-z0-9_]+$; keep <= candidates
def default_edge_config_yaml() -> str      # YAML text equal to the committed config/edge_config.yaml
```

`manifest.py`:
```python
MANIFEST_SCHEMA = "harness-lm.manifest.v1"
class ManifestEntry:  asset_id: str; kind: Literal["encoder_onnx","tokenizer","gguf","reranker_file","corpus"]
                      path: RelPath; sha256: str (64 lowercase hex); size_bytes: int (>=0)
class Manifest:       schema_: Literal[MANIFEST_SCHEMA] (alias "schema"); created_utc: str; entries: list[ManifestEntry]
    def by_path(self) -> dict[str, ManifestEntry]
def sha256_file(path: str | Path, chunk_size: int = 4 << 20) -> str
def load_manifest(path: str | Path) -> Manifest | None         # None if missing; AssetError(MANIFEST_INVALID) if bad;
                                                                # duplicate paths/asset_ids -> MANIFEST_INVALID
def write_manifest(entries: Sequence[ManifestEntry], path: str | Path) -> Path   # sorted by path; atomic
def entry_for(path: Path, *, asset_id: str, kind: str, paths: Paths | None = None) -> ManifestEntry
class AssetVerifier:
    def __init__(self, manifest: Manifest | None, *, verify: bool = True, strict: bool = False, paths: Paths | None = None)
    def check(self, path: Path, *, asset_id: str) -> AssetStatus    # rules 04 §8; hashing cached per
                                                                     #   (resolved path, size, mtime_ns); never raises
    def require(self, path: Path, *, asset_id: str) -> AssetStatus   # raises AssetError(code from status) if not usable
```
`AssetStatus` (pydantic, in `contracts`): `asset_id, path, exists, size_bytes, in_manifest, verified,
usable, code: ErrorCode | None, message`.

`hardware.py`:
```python
class GpuInfo:         available: bool; name: str | None; total_vram_mb: float; free_vram_mb: float; source: Literal["nvidia-smi","pynvml","none"]
class HardwareReport:  cpu_count: int; total_ram_mb: float; available_ram_mb: float; gpu: GpuInfo | None
                       llama_gpu_offload: bool | None; probe_ms: float
def parse_nvidia_smi(output: str) -> GpuInfo            # "<free>, <total>, <name>" CSV lines; first GPU
def probe_gpu(timeout_s: float = 2.0) -> GpuInfo        # pynvml if importable, else nvidia-smi --query-gpu=
                                                        #   memory.free,memory.total,name --format=csv,noheader,nounits;
                                                        #   any failure -> available False; never imports torch
def probe_hardware(*, want_gpu: bool) -> HardwareReport # want_gpu False -> gpu None, llama_gpu_offload None
def gpu_layers_for(entry: LLMEntry, gguf_size_mb: float, gpu: GpuInfo | None, llama_gpu_offload: bool | None,
                   vram_reserve_mb: int) -> int         # 04 §9 formula
```

`manager.py`:
```python
class LLMChoice:   model_id: str | None; entry: LLMEntry | None; path: str | None; n_gpu_layers: int
                   reason: str; warnings: list[str]
class OfflineAssetManager:
    def __init__(self, config: EdgeConfig | None = None, *, paths: Paths | None = None,
                 probe: Callable[..., HardwareReport] = probe_hardware)
    config: EdgeConfig; paths: Paths; verifier: AssetVerifier; cold_start_ms: dict[str, float]
    @classmethod from_config(cls, path=None, *, paths=None) -> OfflineAssetManager
    def hardware(self) -> HardwareReport                    # cached; want_gpu = any model max_gpu_layers > 0
    def encoder_variant(self, key: str | None = None) -> StudentVariant   # AssetError if missing/unverified
    def load_encoder(self, key: str | None = None, *, workers: int | None = None) -> OnnxEncoder
            # verifies ONNX + tokenizer.json (require) then OnnxEncoder(..., max_length, workers)
    def installed_llms(self) -> dict[str, AssetStatus]      # configured models whose GGUF exists (status inside)
    def select_llm(self, requested: str | None = None, *, profile: str | None = None) -> LLMChoice   # 04 §9
    def load_llm(self, requested: str | None = None, **overrides) -> EdgeLLMEngine | None
            # requested None: None + logged reason when nothing usable; requested explicit & unusable -> AssetError /
            # GeneratorUnavailableError
    def reranker_dir(self) -> Path | None                   # the ONLY place the reranker copy is verified: every file
                                                            #   of Paths.reranker_local_dir checked (04 §8); returns
                                                            #   the dir (passed as CrossEncoderReranker(model=dir)) or
                                                            #   None (+ logged reason) when missing/refused
    def report(self) -> AssetReport                         # contracts.AssetReport
```

## 9. `harness_lm.vector_store` (Appendix A.3, one addition)

`load_or_build(...)` keeps its signature; `encode_fn` is called once with the full document list.
`assess_retrieval_confidence(results, query=None, *, min_semantic_score=0.40, min_bm25_score=3.0,
min_term_coverage=0.5, bm25=None)` — the coverage threshold of 04 §4 becomes a parameter (default unchanged).
`RetrievalSettings` gains `min_term_coverage: float = 0.5`; `RAGPipeline.check_confidence(results, query,
thresholds: ConfidenceThresholds | None = None)` uses the given thresholds, else the settings.

## 10. `harness_lm.onnx_utils`

Unchanged: `file_sha256`, `model_signature`, `export_encoder_onnx`, `quantize_onnx_int8`, `verify_onnx_parity`,
`export_and_quantize_encoder`, `resolve_default_student_paths`.
```python
ProgressFn = Callable[[int, int], None]          # (done, total)
def create_session(onnx_path, providers=None, intra_op_threads: int | None = None) -> ort.InferenceSession
        # explicit SessionOptions: graph_optimization_level ORT_ENABLE_ALL, intra_op_num_threads if given,
        # inter_op_num_threads = 1; providers default ("CPUExecutionProvider",)
def encode_onnx_texts(texts, tokenizer, session, max_length=256, batch_size=64, *, workers: int = 1,
                      progress: ProgressFn | None = None) -> np.ndarray
        # one row per session.run (unchanged invariants); workers > 1 and len(texts) > 1 -> a ThreadPoolExecutor
        # (workers) created for this call runs rows; results placed by row index: output is bit-identical
        # (np.array_equal) to workers=1. Progress: step = max(1, min(64, ceil(total / 100))); progress(done, total)
        # is called from the calling thread whenever done crosses a multiple of step, and exactly once with
        # (total, total) at the end (never twice): at most ceil(total / step) + 1 calls, done non-decreasing.
        # Tokenisation happens on the calling thread with a per-call tokenizer copy (the caller's Tokenizer is never
        # mutated or shared across calls); session.run is called concurrently (ORT InferenceSession.run is
        # thread-safe). No lock spans a whole call.
class OnnxEncoder:
    def __init__(self, onnx_path, tokenizer_path, max_length=256, batch_size=64, providers=None,
                 workers: int | None = None)
        # workers None -> RetrievalSettings().encode_workers; session intra_op_num_threads = 1 if workers > 1 else
        # None (ORT default). Thread-safe WITHOUT a whole-call lock: concurrent encode() calls run concurrently
        # (a 1-row query encode is never blocked by a 10k-row index build in another thread); close() waits for
        # in-flight calls (reader count) before dropping the session
    onnx_path; max_length; workers: int; signature (property); dim (property)
    def encode(self, texts: Sequence[str], *, progress: ProgressFn | None = None) -> np.ndarray
    @classmethod from_variant(cls, variant, **kw) -> OnnxEncoder
    def close(self) -> None                     # drops the session; idempotent; context manager supported
```

## 11. `harness_lm.edge_llm_engine`

```python
class EdgeLLMEngine:                    # implements generation.Generator
    def __init__(self, model_path: str | Path, *, model_id: str = "phi2", template: str = "phi2",
                 n_ctx: int = 2048, n_threads: int | None = None, n_gpu_layers: int = 0, n_batch: int = 512,
                 seed: int = 42, use_mmap: bool = True, timeout_s: float = 120.0,
                 mcq_style: str = "letter", mcq_max_tokens: int = 16)
        # FileNotFoundError(AssetError) naming the download/export command when model_path is missing;
        # GeneratorUnavailableError(LLAMA_CPP_INSTALL_HINT) when llama_cpp is not importable or the DLL fails;
        # Llama(model_path=str, n_ctx, n_threads, n_gpu_layers, n_batch, seed, use_mmap, verbose=False) — never
        # temperature; records load_ms. Extra keyword: lock_wait_timeout_s: float = 300.0
    model_id: str; template: str; n_ctx: int; seed: int; mcq_style: str; mcq_max_tokens: int; load_ms: float
    def count_tokens(self, text: str) -> int
        # len(llm.tokenize(text.encode("utf-8"), add_bos=True, special=True)) under the lock
    def generate(self, prompt: str, *, max_tokens: int, temperature: float, stop: Sequence[str]) -> str
        # = "".join(self.stream(...)) semantics; ContextOverflowError if count_tokens(prompt) + max_tokens > n_ctx
    def stream(self, prompt: str, *, max_tokens: int, temperature: float, stop: Sequence[str],
               cancel: threading.Event | None = None) -> Iterator[str]
        # worker thread (daemon):
        #   1. acquired = lock.acquire(timeout=lock_wait_timeout_s); not acquired -> put ("timeout","lock_wait"), exit
        #   2. if cancel is set -> release, put ("cancelled",), exit WITHOUT reset() / create_completion
        #   3. put ("started",); llm.reset(); llm.create_completion(prompt, max_tokens, temperature, top_p=1.0,
        #      stop=list(stop), seed=self.seed, stream=True); each piece -> queue; cancel checked between pieces
        #      (set -> stop iterating, finish_reason "cancelled"); release the lock in `finally`
        # consumer (the caller's thread; never holds the lock):
        #   - before "started": waits up to lock_wait_timeout_s (+1 s) -> GenerationTimeoutError(details
        #     {"phase": "lock_wait"}) and sets cancel (the worker then exits at step 1 or 2 without generating)
        #   - after "started": no piece for timeout_s -> cancel + GenerationTimeoutError(details {"phase": "generate"})
        #   - close()/GeneratorExit at any time -> cancel set (a queued call never reaches create_completion)
        #   - worker exception -> GenerationError re-raised (message without traceback)
    last_stats: GenerationStats | None    # set after each generate/stream completes
    def close(self) -> None                # llm.close() if available, drop reference; idempotent; __enter__/__exit__
@dataclass
class GenerationStats:
    prompt_tokens: int; completion_tokens: int
    lock_wait_ms: float       # stream() call -> lock acquired
    prompt_eval_ms: float     # create_completion called -> first piece (prompt processing)
    ttft_ms: float            # stream() call -> first piece (= lock_wait_ms + prompt_eval_ms + overhead)
    generation_ms: float      # first piece -> last piece (decode)
    tokens_per_s: float       # completion_tokens / (generation_ms / 1000); 0.0 when < 2 tokens
    finish_reason: Literal["stop","length","cancelled","timeout","error"]
class LlamaCppGenerator(EdgeLLMEngine):
    def __init__(self, settings: GenerationSettings | None = None, paths: Paths | None = None)
        # Phi-2 defaults from GenerationSettings (model_path None -> Paths.phi2_gguf, template "phi2");
        # FileNotFoundError naming `python scripts/download_model.py` (GEN-004 contract kept)
```

## 12. `harness_lm.generation`

```python
from harness_lm.errors import GeneratorUnavailableError        # re-export
# LlamaCppGenerator, EdgeLLMEngine: re-exported LAZILY through a module-level __getattr__ (PEP 562), so
# `generation` imports without `edge_llm_engine` (build order: generation before engine; no import cycle)
@runtime_checkable
class Generator(Protocol):
    n_ctx: int
    def count_tokens(self, text: str) -> int: ...
    def generate(self, prompt: str, *, max_tokens: int, temperature: float, stop: Sequence[str]) -> str: ...
    # optional attributes read with getattr: template (default "phi2"), mcq_style ("letter"),
    # mcq_max_tokens (GenerationSettings.mcq_max_tokens), model_id ("unknown"), stream(...)
def parse_option_letter(text: str, options=None, letters: str = "ABCDE",
                        style: Literal["letter","rationale"] = "letter") -> str | None   # rules 04 §5
def parse_yes_no_maybe(text: str) -> str | None                                          # unchanged
```

## 13. `harness_lm.contracts` (pydantic v2, `extra="forbid"`)

```python
class EdgeError:          code: ErrorCode; message: str; component: str = ""; recoverable: bool = True
                          details: dict[str, Any] = {}
    @classmethod from_exception(cls, exc: BaseException) -> EdgeError
        # HarnessError -> its fields; pydantic ValidationError -> VALIDATION_ERROR with details.errors;
        # anything else -> INTERNAL_ERROR, message "internal error" (no repr/traceback leaked)
class AssetStatus:        (see §8)
class AssetReport:        config_path: str; manifest_path: str; manifest_present: bool; strict: bool
                          assets: list[AssetStatus]; hardware: dict; llm: dict   # LLMChoice as dict
                          offline_env: bool; socket_guard: bool; cold_start_ms: dict[str, float]
CorpusKey = Annotated[str, AfterValidator(...)]  # one of CORPUS_KEYS or matching CUSTOM_CORPUS_KEY_RE; anything else
                                                 #   (a path, "../x.txt", "C:/x.txt") -> VALIDATION_ERROR (422)
class RetrieveRequest:    query: str (1..max_query_chars, stripped non-empty)
                          corpus: CorpusKey | None = None    # None -> edge_config.retriever.default_corpus
                          encoder: str | None = None; mode: Literal[...] | None = None; index_type: Literal[...] | None = None
                          top_k: int | None = Field(None, ge=1, le=50); use_reranker: bool = False
class Passage:            rank: int (>=1); doc_id: int (>=0); text: str; score: float; semantic_score: float
                          bm25_score: float; rerank_score: float | None = None; retrieval_mode: str
class Confidence:         confident: bool; max_semantic_score: float; max_bm25_score: float
                          query_term_coverage: float; reason: str
class RetrievalTimings:   encode_ms: float; search_ms: float; rerank_ms: float; total_ms: float
class RetrieveResponse:   query: str; corpus: str; corpus_label: str; corpus_fallback: bool; encoder: str
                          index_type: str; mode: str; num_documents: int; loaded_from_cache: bool; cold: bool
                          passages: list[Passage]; confidence: Confidence; timings: RetrievalTimings; warnings: list[str]
class RagQueryRequest:    query: str; corpus: CorpusKey | None = None; encoder; mode; index_type; top_k; use_reranker
                          (same constraints as RetrieveRequest); max_tokens: int | None = Field(None, ge=16, le=1024)
                          temperature: float | None = Field(None, ge=0.0, le=1.5); abstain: bool = True
                          stream: bool = False
class Source:             index: int (>=1, the [n] in the prompt); doc_id: int; text: str; semantic_score: float
                          bm25_score: float; rerank_score: float | None; cited: bool
class QueryTelemetry:     cold: bool; encode_ms; search_ms; rerank_ms; prompt_build_ms; lock_wait_ms; prompt_eval_ms
                          ttft_ms; generation_ms; total_ms; prompt_tokens: int; completion_tokens: int
                          tokens_per_s: float    # engine GenerationStats fields (02 §11); ttft_ms measured from the
                                                 #   start of the request (retrieval included)
                          rss_mb: float; peak_rss_mb: float
class RagQueryResponse:   query: str; corpus: str; corpus_fallback: bool; model_id: str | None; answer: str
                          abstained: bool; answer_empty: bool; model_cited: bool; cited_indices: list[int]
                          sources: list[Source]; confidence: Confidence; query_truncated: bool
                          passages_dropped: int; finish_reason: str | None; telemetry: QueryTelemetry
                          warnings: list[str]; disclaimer: str
class HealthResponse:     status: Literal["ok","degraded"]; mode: Literal["full","retrieval_only"]
                          model_id: str | None; llm_reason: str; default_corpus: str; corpus_fallback: bool
                          loaded_indexes: dict[str, int]; indexes_building: list[str]   # "<corpus>/<encoder>/<type>"
                          confidence_calibrated: bool    # default encoder/corpus pair has a calibrated entry
                          manifest_present: bool; strict: bool
                          offline_env: bool; socket_guard: bool; rss_mb: float; peak_rss_mb: float
                          cold_start_ms: dict[str, float]; warnings: list[str]
class MetricsResponse:    requests_total: int; queries_total: int; retrievals_total: int; abstentions_total: int
                          errors_total: int; warm_query_ms: dict  # latency_summary of warm totals
                          ttft_ms: dict; tokens_per_s: dict       # latency_summary-shaped
                          cold_start_ms: dict[str, float]; rss_mb: float; peak_rss_mb: float
```
`DISCLAIMER` (= cli.DISCLAIMER text) is defined once in `contracts` and imported by cli/app.

## 14. `harness_lm.corpora`

```python
@dataclass(frozen=True)
class CorpusInfo:
    key: str                  # effective key ("medqa-memory-demo" after a fallback; "custom-<hash12>" for custom)
    requested: str; label: str; documents: tuple[str, ...]; fallback: bool; warning: str | None
    source_split: str | None  # "train" | "val-half" | None
    examples: tuple[MedQAExample, ...]          # source MCQ examples (for leakage checks), else ()
    example_documents: tuple[int | None, ...]   # per document: index into `examples` of its source, None if none
def corpus_label(key: str) -> str
def load_corpus(key: str | None = None, paths: Paths | None = None, *, with_examples: bool = False,
                default: str | None = None) -> CorpusInfo
    # key None -> `default` (callers pass edge_config.retriever.default_corpus) -> DEFAULT_CORPUS.
    # ONLY registry keys; never a filesystem path (anything else -> CorpusUnavailableError listing CORPUS_KEYS)
    # "medqa-memory": build_case_memory(train); examples always set; missing train -> medqa-memory-demo with
    #   warning "MedQA train split not found (data/medqa_raw/train.jsonl); using the MedQA val-half demo memory.
    #   Run: python scripts/download_medqa.py" (fallback=True)
    # "medqa-memory-demo": build_case_memory(hash_split(val, 0.5)[0]), source_split "val-half"
    # "med-knowledge": KnowledgePassage.passage() of corpus.jsonl rows; missing -> CorpusUnavailableError naming
    #   `python scripts/build_medical_datasets.py`; with_examples=True -> examples = rows of
    #   data/medmcqa/train.jsonl whose "mmq-<id>" is a corpus id (joined by id; example_documents maps them;
    #   pqa-/card- passages map to None); missing train.jsonl with with_examples -> CorpusUnavailableError
    # "demo": DEMO_DOCUMENTS
    # a manifest entry corpus:<key> that mismatches -> CorpusUnavailableError (details code ASSET_CHECKSUM_MISMATCH)
def load_custom_corpus(text: str, *, label: str = "custom") -> CorpusInfo
    # parse_custom_corpus(text); key "custom-<corpus_cache_key(docs)[:12]>"; no docs -> CorpusUnavailableError.
    # Callers: CLI `--corpus FILE.txt` (the CLI reads the file) and the app's upload. Never reachable from the API.
def available_corpora(paths=None) -> dict[str, bool]      # key -> loadable without fallback
```

## 15. `harness_lm.pipeline`

```python
@dataclass
class RAGAnswer:          # unchanged fields; timings_ms keys: "encode","search","retrieve","rerank","generate","total"
    text: str; passages: list[dict]; confidence: dict; abstained: bool; timings_ms: dict[str, float]
    prompt_tokens: int | None = None
@dataclass(frozen=True)
class PreparedPrompt:
    prompt: str; passages: list[str]; prompt_tokens: int; max_tokens: int; stop: tuple[str, ...]
    temperature: float; query_truncated: bool; passages_dropped: int; template: str; style: str
def pack_prompt(generator: Generator, query: str, passages: Sequence[str], *, settings: GenerationSettings,
                kind: Literal["freeform","mcq"] = "freeform", options=None, confident: bool = True,
                max_tokens: int | None = None, temperature: float | None = None) -> PreparedPrompt
        # THE packing path (04 §6.4); pure apart from generator.count_tokens; template/mcq_style/mcq_max_tokens
        # read from the generator's attributes (fallback: settings); thread-safe (no shared mutable state)
def answer_mcq_with(generator: Generator, question, options, passages=(), *, settings: GenerationSettings,
                    letters: str | None = None) -> tuple[str | None, str]
        # pack_prompt(kind="mcq") -> generator.generate(greedy 0.0, stops_for(template,"mcq",style), mcq_max_tokens)
        # -> parse_option_letter(raw, options, letters or "".join(option keys), style); ContextOverflowError
        # propagates (the evaluator records it as a context_overflow); closed-book = passages=()
class RAGPipeline:
    def __init__(...)                                         # unchanged
    def index_corpus(self, documents, index_dir=None, force_rebuild=False, *, progress: ProgressFn | None = None) -> bool
        # progress None -> encoder.encode(texts) (fakes keep working); else encoder.encode(texts, progress=progress)
    def retrieve(...); def check_confidence(...)               # unchanged (the ONLY retrieval path)
    def prepare_prompt(self, query: str, passages: Sequence[str], *, kind: Literal["freeform","mcq"] = "freeform",
                       options=None, confident: bool = True, generator=None, settings: GenerationSettings | None = None,
                       max_tokens: int | None = None, temperature: float | None = None) -> PreparedPrompt
        # = pack_prompt(generator or self.generator (GeneratorUnavailableError if none), ...,
        #   settings=settings or self.generation_settings)
    def answer(self, query, *, top_k=None, mode=None, use_reranker=None, abstain_on_low_confidence=True) -> RAGAnswer
        # unchanged behaviour, implemented on prepare_prompt; RAGAnswer.text = NO_ANSWER_MESSAGE only for empty output
    def answer_mcq(self, question, options, passages=(), *, generator=None, settings=None,
                   letters: str | None = None) -> tuple[str | None, str]
        # = answer_mcq_with(generator or self.generator, ..., settings or self.generation_settings, letters);
        # never mutates self (a shared pipeline can serve several engines concurrently)
    @classmethod
    def from_defaults(cls, variant_key=None, *, settings=None, load_reranker=False, load_generator=True,
                      generation_settings=None, paths=None, assets: OfflineAssetManager | None = None,
                      model: str | None = None) -> RAGPipeline
        # loads encoder/LLM/reranker through the asset manager (manifest rules apply); generator failures ->
        # logged warning, generator None
```

## 16. `harness_lm.hybrid_retriever`

```python
@dataclass(frozen=True)
class IndexBuildReport:
    corpus: str; encoder: str; index_type: str; num_documents: int; loaded_from_cache: bool; seconds: float
    index_dir: str; fallback: bool; warning: str | None
class HybridRetriever:
    def __init__(self, assets: OfflineAssetManager, *, settings: RetrievalSettings | None = None,
                 rerank_settings: RerankSettings | None = None, reranker: Reranker | None = None,
                 encoder_factory: Callable[[str], Any] | None = None)   # factory default assets.load_encoder
    def pipeline_for(self, corpus: str | None = None, encoder: str | None = None, index_type: str | None = None, *,
                     progress: ProgressFn | None = None, rebuild: bool = False) -> tuple[RAGPipeline, CorpusInfo]
        # corpus None -> assets.config.retriever.default_corpus; a registry key or a registered custom key
        # (unregistered custom key -> CorpusUnavailableError). One RAGPipeline per (effective corpus key, encoder
        # key, index type); first call indexes into Paths.index_dir(ui.index_name(corpus_key, encoder_key,
        # index_type)) under a per-key lock (other keys build concurrently; the key is listed in
        # building_indexes() while it builds); one OnnxEncoder per encoder key shared by all corpora (no
        # whole-call lock, 02 §10). Custom-corpus pipelines are kept in an LRU of CUSTOM_CORPUS_CACHE_SIZE (4):
        # the least recently used one is dropped (its on-disk cache stays) when a fifth is registered.
    def register_custom_corpus(self, info: CorpusInfo) -> str   # from corpora.load_custom_corpus; returns info.key
    def building_indexes(self) -> list[str]
    def build_index(self, corpus=None, encoder=None, index_type=None, *, progress=None, rebuild=False) -> IndexBuildReport
    def retrieve(self, request: RetrieveRequest) -> RetrieveResponse
        # cold = first retrieve on that key since its index was loaded/built; use_reranker without a reranker ->
        # warning "reranker unavailable" and un-reranked results; confidence uses
        # assets.config.retriever.thresholds_for(encoder, effective corpus) (04 §4.1)
    def loaded_indexes(self) -> dict[str, int]            # "<corpus>/<encoder>/<type>" -> num documents
    def close(self) -> None
```

## 17. `harness_lm.rag_orchestrator`

```python
@dataclass(frozen=True)
class StreamEvent:
    type: Literal["retrieval", "token", "done"]; data: Any   # RetrieveResponse | str | RagQueryResponse
class RagOrchestrator:
    def __init__(self, assets: OfflineAssetManager, retriever: HybridRetriever, engine: Generator | None, *,
                 llm_reason: str = "")
    @classmethod
    def from_config(cls, config_path=None, *, load_llm: bool = True, model: str | None = None,
                    paths: Paths | None = None, reranker: bool | None = None) -> RagOrchestrator
        # applies offline env + optional socket guard first; never raises for a missing/unusable LLM
        # (retrieval-only, llm_reason set); raises AssetError only if no encoder is usable
    engine: Generator | None; model_id: str | None; llm_reason: str
    def retrieve(self, request: RetrieveRequest) -> RetrieveResponse
    def query(self, request: RagQueryRequest) -> RagQueryResponse       # EngineNotReadyError if engine None
        # packs with pipeline.prepare_prompt(..., generator=self.engine,
        #   settings=assets.config.generation_settings(self.model_id)) — so edge_config llm.max_query_tokens,
        #   context_safety_margin, freeform_temperature/max_tokens apply; request max_tokens/temperature override
    def stream_query(self, request: RagQueryRequest) -> Iterator[StreamEvent]
        # retrieval, then token* (only when not abstained), then done; done.answer == "".join(tokens);
        # closing the iterator (close()/GeneratorExit, also before the first token) cancels generation and the
        # engine lock is free afterwards; exceptions propagate to the caller
    def register_custom_corpus(self, text: str) -> CorpusInfo        # load_custom_corpus + retriever registration
    def build_index(self, corpus=None, *, progress=None, rebuild=False) -> IndexBuildReport
    def health(self) -> HealthResponse
    def metrics(self) -> MetricsResponse
    def close(self) -> None
def memory_usage_mb() -> tuple[float, float]     # (current RSS, peak RSS): psutil rss; peak = memory_info().peak_wset
                                                 #   on Windows, resource.getrusage ru_maxrss (KiB Linux, bytes macOS)
```

## 18. `harness_lm.local_api`

Files: `local_api/bind.py` (stdlib only: `validate_bind_host`, `port_available`), `local_api/app.py` (the only
file that imports fastapi/starlette/uvicorn/anyio at top level: `create_app`, `serve`), `local_api/__init__.py`
(stdlib only; re-exports `validate_bind_host`, `port_available` from `bind` and lazy wrappers `create_app`,
`serve` that import `app` on call). `import harness_lm.local_api` therefore works without fastapi.
```python
def create_app(orchestrator: RagOrchestrator | None = None, *, config: EdgeConfig | None = None,
               orchestrator_factory: Callable[[], RagOrchestrator] | None = None) -> FastAPI
def validate_bind_host(host: str, allow_non_loopback: bool = False) -> str   # ConfigError for non-loopback unless allowed
def port_available(host: str, port: int) -> bool
def serve(host: str | None = None, port: int | None = None, *, allow_non_loopback: bool = False,
          config_path=None, prebuild: bool = True) -> int
    # preflight (exit 1 + message if port busy); builds the orchestrator; prebuild -> build_index(default corpus)
    # with progress lines on stderr BEFORE binding; then uvicorn.run(app, host, port)
```
Middleware (pure ASGI, outermost first): (1) body limit — counts the bytes of every `http.request` message,
including chunked bodies without Content-Length; more than `MAX_REQUEST_BYTES` (64 KiB) → 413
`VALIDATION_ERROR` (details `{"limit": 65536}`) without reading further; (2) `TrustedHostMiddleware
(allowed_hosts=edge_config.api.allowed_hosts)` → 400; (3) origin check — an `Origin` header whose host is not
`127.0.0.1`/`localhost`/`[::1]` → 403 `VALIDATION_ERROR`; (4) POST with a content type other than
`application/json` (parameters such as `; charset=utf-8` allowed) → 415 `VALIDATION_ERROR`.

| Method + path | Request | 200 response | Errors (body = `EdgeError`) |
|---|---|---|---|
| `GET /health` | – | `HealthResponse` | 500 INTERNAL_ERROR |
| `GET /metrics` | – | `MetricsResponse` | 500 |
| `POST /retrieve` | `RetrieveRequest` | `RetrieveResponse` (works without an LLM) | 422 VALIDATION_ERROR, 404 CORPUS_UNAVAILABLE, 503 ASSET_* , 500 |
| `POST /query` (`stream=false`) | `RagQueryRequest` | `RagQueryResponse` | 422, 404, 413 CONTEXT_OVERFLOW, 503 ENGINE_NOT_READY / ASSET_*, 504 GENERATION_TIMEOUT, 500 |
| `POST /query` (`stream=true`) | `RagQueryRequest` | `text/event-stream` | errors before the first event → JSON error as above; after → `error` event |

Status map: VALIDATION_ERROR/CONFIG_INVALID 422 · CORPUS_UNAVAILABLE 404 · CONTEXT_OVERFLOW 413 ·
ENGINE_NOT_READY and ASSET_* / MANIFEST_* 503 · GENERATION_TIMEOUT 504 · everything else 500 (plus the
middleware statuses 400/403/413/415 above). No CORS middleware. All route handlers are plain `def` (run in
the threadpool). `corpus` in a request body is a `CorpusKey` (02 §13): a path → 422; an unregistered custom key
→ 404 (custom corpora can only be registered in-process by the CLI or the app, never through the API).
SSE framing: `event: <type>\ndata: <one-line JSON>\n\n`; types: `retrieval` (`RetrieveResponse`),
`token` (`{"text": str}`), `done` (`RagQueryResponse`), `error` (`EdgeError`, last event). Any exception
raised while streaming produces exactly one `error` event and ends the stream.
Disconnect: the `def` handler returns `StreamingResponse(_events())` where `_events` is an **async** generator
that pulls the orchestrator's sync iterator with `anyio.to_thread.run_sync(next, it)` and calls `it.close()`
(in a thread) in its `finally`; Starlette cancels it when the client disconnects, so generation is cancelled
and the engine lock is released (API-003 drives the ASGI app directly with an `http.disconnect` message).

## 19. `harness_lm.evaluation`

Unchanged: `reciprocal_rank`, `mrr_at_k`, `recall_at_k`, `accuracy`, `wilson_interval`, `mcnemar_exact`,
`latency_summary`, `sample_examples`, `evaluate_answer_ranking`, `write_results`, `build_provenance`,
`encoder_trained_on_split`.
```python
def evaluate_mcq(predict, examples, *, letters: str | None = None) -> dict
        # letters None -> per example "".join(option keys); result carries "letters" (the set used, e.g. "ABCD"),
        # "context_overflows" (predict raised ContextOverflowError -> pred None, counted wrong), and when predict
        # returns a third element (PreparedPrompt) "query_truncated", "mean_passages_in_prompt",
        # "passages_dropped_total"
def holm_adjust(p_values: Sequence[float]) -> list[float]     # Holm-Bonferroni step-down, monotone, capped at 1.0
def leakage_guard(corpus_examples: Sequence[MedQAExample], corpus_documents: Sequence[str],
                  eval_examples: Sequence[MedQAExample], *, example_documents: Sequence[int | None] | None = None,
                  corpus_name="corpus", eval_name="eval") -> tuple[list[str], dict]
        # 04 §2.2: (1) assert_disjoint(corpus_examples, eval) (exact, raises LeakageError); (2) rule Q: documents
        # whose source example (example_documents[d] = index into corpus_examples; None = no source; default:
        # document i <-> example i when the lengths match, else no question-level step and "question_level": false)
        # is a near-duplicate of an eval question are removed; (3) rule P on the remaining documents.
        # -> (kept documents in order, {"corpus_questions","corpus_documents","eval_questions","overlap": 0,
        #     "question_level": bool, "near_dup_questions_removed": n, "near_duplicates_removed": n,
        #     "near_dup_rule": {"ngram": 8, "threshold": 0.5, "stem_jaccard": 0.5, "min_shared_options": 2}})
def evaluate_medqa_rag(pipeline, eval_examples, corpus_examples, configs, *, index_dir=None,
                       include_closed_book=True, progress=None) -> dict
        # as before, but uses leakage_guard (example_documents from build_case_memory order); indexes the FILTERED
        # case memory; retrieval query = the question stem; MCQ through pipeline.answer_mcq_with
```

## 19b. `harness_lm.clinical_eval` (L4; owned by the clinical-eval area; imports `evaluation`)

```python
CLINICAL_CONFIGS: tuple[dict, ...]
    # {"name","model","corpus"(None = closed-book),"encoder","use_reranker","top_k","mode","baseline"(name|None),
    #  "factor"}; encoder "medqa_ft", top_k 3, mode "hybrid" fixed here (pre-registered, 04 §1)
    # phi2_closed(None) · phi2_med_knowledge(phi2_closed, "retrieval") ·
    # phi2_medqa_memory(phi2_med_knowledge, "corpus") · phi2_med_knowledge_rerank(phi2_med_knowledge, "rerank") ·
    # qwen_med_closed(phi2_closed, "model") · qwen_med_med_knowledge(qwen_med_closed, "retrieval")
    # factor "model" = model + its template/mcq_style/mcq_max_tokens (04 §11), recorded per comparison
def evaluate_clinical_rag(eval_examples, configs, *, engine_for: Callable[[str], Generator | None],
                          pipeline_for: Callable[[dict], RAGPipeline | None],
                          corpus_for: Callable[[str], CorpusInfo], settings_for: Callable[[str], GenerationSettings],
                          letters: str = "ABCD") -> dict
        # per config: skipped {"skipped": reason} if its model/corpus/reranker is unavailable (never silent).
        # Retrieval configs: corpus = corpus_for(key) loaded with_examples=True; leakage_guard(info.examples,
        #   info.documents, eval, example_documents=info.example_documents) BEFORE scoring; the pipeline indexes the
        #   kept documents; retrieval query = the question stem; passages -> answer_mcq_with(engine, ...,
        #   settings=settings_for(model), letters). Closed-book: answer_mcq_with(engine, question, options, (), ...).
        #   Engines and shared pipelines are never mutated.
        # "comparisons": [{"a","b","factor","factor_detail","mcnemar": {...}, "p_value_holm"}] for every config whose
        #   baseline ran; Holm over all comparisons of the run.
```

## 20. `harness_lm.ui` (pure)

Unchanged helpers plus: `answer_text_html(text: str) -> str` (escaped, `white-space: pre-wrap`, no markdown),
`sources_block_html(sources: Sequence[Mapping]) -> str` (escaped, marks cited ones), `warning_html(text)`,
`progress_text(done: int, total: int) -> str` (`"Indexing 1,234 / 10,178 (12%)"`). `esc` also neutralises
`` ` ``, `[`, `]`, `!`, `<`, `>` so no markdown/image syntax survives rendering.

## 21. CLI (`harness_lm.cli`, `harness-lm`)

```
harness-lm ask "question" [--corpus medqa-memory|medqa-memory-demo|med-knowledge|demo|FILE.txt]   (default: edge config
               default_corpus = medqa-memory; FILE.txt is read by the CLI and passed to corpora.load_custom_corpus)
               [--mode hybrid|semantic|bm25] [--index-type hnsw|flat] [--top-k N] [--rerank]
               [--encoder medqa_ft|distilled|rationale_ft] [--model phi2|qwen_med|tinyllama]
               [--no-generate] [--no-abstain] [--rebuild-index] [--workers N] [--json] [--config PATH]
harness-lm index [--corpus KEY|FILE.txt|all] [--encoder KEY|all] [--index-type hnsw|flat|both]
               [--workers N] [--rebuild] [--json] [--config PATH]
harness-lm eval-medqa [--eval-split test|val] [--corpus-split train|val-half] [--limit N] [--seed 42]
               [--configs default|quick] [--encoder ...] [--model ...] [--no-closed-book] [--output PATH]
harness-lm info [--json] [--config PATH]   # root, config path + validity, default corpus (+ fallback state),
               # encoders, LLMs (installed/verified/selected + reason), manifest state, offline env, threads, workers
harness-lm serve [--host 127.0.0.1] [--port 8000] [--allow-non-loopback] [--config PATH]
```
`main(argv=None) -> int`; exit 0 success, 1 runtime failure (message on stderr, traceback only with
`--debug`), 2 usage error. `harness-lm "question"` = `ask`. Progress lines and fallback warnings go to
stderr; `--json` output on stdout is one JSON document (`RetrieveResponse` / `RagQueryResponse` /
list of `IndexBuildReport`). `index --corpus all` = every key of `available_corpora` that is loadable without
fallback plus `medqa-memory-demo`; an explicitly requested unavailable corpus → exit 1. `serve` without the
`api` extra → exit 1 with `pip install -e ".[api]"`. stdout/stderr reconfigured to UTF-8 (`errors="replace"`).
`rag_pipeline.py`: legacy `--query`, `--eval-medqa` (unchanged).

## 22. Script CLIs

```
scripts/download_model.py [--reranker] [--tinyllama] [--skip-phi2] [--force]
    # every downloaded file is checked against config.PINNED_SHA256 (mismatch -> file deleted, exit 1)
scripts/calibrate_confidence.py --encoder KEY --corpus medqa-memory|medqa-memory-demo|med-knowledge
        [--n-in-domain 200] [--seed 42] [--output PATH (default Paths.confidence_calibration)] [--smoke]
    # 04 §4.1; prints the YAML snippet for config/edge_config.yaml; --smoke: fake encoder + tiny corpora, temp root
scripts/build_medical_datasets.py [--max-medmcqa-train N (default all)] [--max-pubmedqa N (default 20000)]
        [--sft-context none|bm25 (default bm25)] [--sft-context-k 2] [--seed 42] [--skip-download]
        [--check] [--only corpus|sft|pairs|all (default all)]
    # --skip-download: use cached parquet (HF cache) only; --check: re-verify existing outputs, write nothing,
    # exit 1 on any leakage hit or hash mismatch with build_manifest.json
scripts/eval_clinical_rag.py [--limit 500] [--seed 42] [--configs all|phi2|<name,...>] [--top-k 3]
        [--encoder KEY] [--output PATH (default Paths.clinical_eval_results)] [--smoke]
    # --smoke: fake engine + demo-sized corpus under the current root; never writes the default output path
scripts/finetune_qwen_qlora.py [--base-model DIR (default Paths.qwen_base_dir)] [--download-base]
        [--train-file] [--val-file] [--test-file] [--output-dir (default Paths.qlora_dir)]
        [--max-length 1024] [--batch-size 4] [--grad-accum 4] [--epochs 1] [--max-steps N] [--lr 2e-4]
        [--lora-r 16] [--lora-alpha 32] [--lora-dropout 0.05] [--eval-every 200] [--max-val N] [--seed 42]
        [--no-4bit] [--no-grad-ckpt] [--smoke]
    # --smoke: builds a tiny random Qwen2 model + tokenizer locally (no download), LoRA without 4-bit on CPU,
    # synthetic SFT rows, writes under outputs/qwen_med_qlora_synthetic
scripts/export_qwen_gguf.py --llama-cpp-dir DIR [--hf-dir (default Paths.qlora_merged_dir)]
        [--out (default Paths.qwen_med_gguf)] [--quant-type Q4_K_M] [--keep-f16] [--no-manifest] [--python PY]
    # finds DIR/convert_hf_to_gguf.py and the quantize binary among DIR/build/bin/{Release/,}llama-quantize[.exe],
    # DIR/bin/llama-quantize[.exe], DIR/llama-quantize[.exe]; missing -> exit 1 printing LLAMA_CPP_REPO_URL,
    # LLAMA_CPP_TAG and the build commands; on success upserts the GGUF's manifest entry and prints the
    # post-export evaluation command (eval_clinical_rag.py --configs qwen_med_closed,qwen_med_med_knowledge)
scripts/prepare_offline_bundle.py [--config PATH] [--check] [--fetch-reranker] [--include-corpora]
    # writes Paths.manifest for every configured asset that exists (encoders' ONNX + tokenizer.json, GGUFs,
    # reranker dir files; corpus files with --include-corpora: corpus:medqa-memory = data/medqa_raw/train.jsonl,
    # corpus:med-knowledge); never copies; a pinned asset (config.PINNED_SHA256) whose hash differs from its pin
    # -> exit 1, no manifest written; --check: verify only, exit 1 on any mismatch/missing-entry;
    # --fetch-reranker: the only network action (local copy of the cross-encoder)
scripts/finetune_medqa.py  (main's flags) + [--train-file PATH] [--val-file PATH] [--output-dir DIR]
        [--plot-path PATH] [--metrics-path PATH] [--checkpoint-dir DIR] [--max-steps N] [--variant medqa|rationale]
    # defaults = MedQA artifacts; --variant rationale switches every default to the rationale_* Paths; explicit
    # flags override; the test split for rationale = none (selection only, metrics say so)
```

## 23. Modules whose contract is unchanged

- `harness_lm.rerank`: `Reranker`, `CrossEncoderReranker(model=None, paths=None, device="cpu")`, `rerank(...)`
  unchanged, except that `CrossEncoderReranker` always passes `local_files_only=True` (offline rule B8) and
  `model=None` resolves to `Paths.reranker_local_dir` if it exists (unverified: `rerank` is L1 and never imports
  the asset manager), else `RERANKER_MODEL` from the HF cache. Verified loading = `OfflineAssetManager.
  reranker_dir()` passing the verified dir as `model` (what `from_defaults`, `HybridRetriever` and the
  orchestrator do).
- `harness_lm.training`: unchanged (Appendix A.10), still the only module allowed to import
  torch/transformers at top level.
- `harness_lm.vector_store`: unchanged (§9).

## Appendix A — Pre-merge signatures that remain in force (verbatim)

The blocks below are copied from the pre-merge contract. Where §1–§23 above add parameters or behaviour, the
sections above win; everything not mentioned above stays exactly as written here.

### A.2 `harness_lm.data` (pure, stdlib)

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

### A.3 `harness_lm.vector_store`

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

### A.4 `harness_lm.onnx_utils`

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

### A.5 `harness_lm.prompts` (pure)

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

### A.6 `harness_lm.generation`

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

### A.7 `harness_lm.rerank`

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

### A.8 `harness_lm.pipeline`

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

### A.9 `harness_lm.evaluation`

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

### A.10 `harness_lm.training` (torch at top level allowed)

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

### A.11 `harness_lm.ui` (pure)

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

