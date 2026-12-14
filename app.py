"""HARNESS-LM Streamlit dashboard: live retrieval comparison, local RAG answers and committed metrics.

Thin wiring over the `harness_lm` package (context/01 §2): the INT8 ONNX student (`OnnxEncoder`), FAISS/BM25
hybrid search through `RAGPipeline`, the optional cross-encoder (`CrossEncoderReranker`), the optional Phi-2
generator (`LlamaCppGenerator`) and the committed metrics JSON. All HTML goes through `harness_lm.ui`
(rule B5); every path comes from `harness_lm.config.Paths` (rule B2). Missing Phi-2, llama-cpp-python, the
cross-encoder or the teacher never disables retrieval (decision D4).

Run with: streamlit run app.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import streamlit as st

_REPO = Path(__file__).resolve().parent
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

st.set_page_config(page_title="HARNESS-LM RAG Dashboard", page_icon=":material/bolt:", layout="wide")

try:
    from harness_lm import ui
    from harness_lm.config import (
        TEACHER_MODEL,
        GenerationSettings,
        Paths,
        RerankSettings,
        RetrievalSettings,
        available_student_variants,
    )
    from harness_lm.data import (
        DEMO_DOCUMENTS,
        assert_disjoint,
        build_case_memory,
        hash_split,
        load_medqa_split,
        parse_custom_corpus,
    )
    from harness_lm.generation import GeneratorUnavailableError
    from harness_lm.pipeline import RAGAnswer, RAGPipeline
    from harness_lm.rerank import rerank
    from harness_lm.vector_store import FaissVectorStore
except ImportError as _exc:  # pragma: no cover - only on a broken install
    st.error(f"Could not import the harness_lm package ({_exc}). Install it with: pip install -e .")
    st.stop()

DISCLAIMER = "For research and demo use only. Answers are not medical advice."
GENERATION_UNAVAILABLE = (
    "Generation unavailable: run `python scripts/download_model.py` to download Phi-2 "
    "(and install the `llm` extra). Retrieval still works."
)
CUSTOM_DEFAULT_TEXT = (
    "Serotonin syndrome can cause agitation, tremor, diaphoresis, hyperreflexia and hyperthermia.\n"
    "Selective serotonin reuptake inhibitors (SSRIs) increase synaptic serotonin by blocking reuptake.\n"
    "Metformin is first-line therapy for type 2 diabetes and decreases hepatic gluconeogenesis."
)
DEMO_QUERY = "How does INT8 quantization shrink models for edge devices?"
MODE_LABELS = {
    "Hybrid (BM25 + FAISS, RRF)": "hybrid",
    "FAISS semantic only": "semantic",
    "BM25 lexical only": "bm25",
}
OWN_QUESTION = "(type your own question)"
STORE_CACHE_ENTRIES = 4
TEACHER_KEY = "teacher"


# ------------------------------------------------------------------------------------------------ cached loaders
@st.cache_resource(max_entries=2, show_spinner="Loading the INT8 student encoder...")
def load_encoder(variant_key: str, onnx_path: str, tokenizer_json: str, max_length: int) -> Any:
    """Load (and warm up) one INT8 ONNX student; cached per variant file and max_length."""
    from harness_lm.onnx_utils import OnnxEncoder

    encoder = OnnxEncoder(onnx_path, tokenizer_json, max_length=max_length)
    encoder.encode(["warm-up query"])  # first ORT run allocates; keep it out of the measured latency
    return encoder


@st.cache_resource(max_entries=1, show_spinner="Loading the cross-encoder re-ranker...")
def load_reranker(root: str) -> Any:
    """Load (and warm up) the cross-encoder; raises on failure so a failure is never cached."""
    from harness_lm.rerank import CrossEncoderReranker

    reranker = CrossEncoderReranker(paths=Paths(root=Path(root)))
    reranker.score("warm-up", ["warm-up passage"])
    return reranker


@st.cache_resource(max_entries=1, show_spinner="Loading Phi-2 (GGUF)...")
def load_generator(model_path: str, n_ctx: int, n_threads: int, n_gpu_layers: int, seed: int) -> Any:
    """Load Phi-2 through llama.cpp; raises FileNotFoundError / GeneratorUnavailableError (never cached)."""
    from harness_lm.generation import LlamaCppGenerator

    settings = GenerationSettings(
        model_path=Path(model_path), n_ctx=n_ctx, n_threads=n_threads, n_gpu_layers=n_gpu_layers, seed=seed
    )
    return LlamaCppGenerator(settings)


@st.cache_resource(max_entries=1, show_spinner=False)
def load_teacher() -> tuple[Any, Any]:
    """Load the BGE-Large teacher on CPU in FP32 (eval mode). The cached model is never modified afterwards."""
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(TEACHER_MODEL)
    model = AutoModel.from_pretrained(TEACHER_MODEL).float().eval()
    return tokenizer, model


def teacher_embed(texts: list[str], *, is_query: bool, max_length: int) -> Any:
    """Encode with the BGE convention (CLS, L2, query instruction) via `harness_lm.training.teacher_encode`."""
    import torch

    from harness_lm.training import teacher_encode

    tokenizer, model = load_teacher()
    with torch.inference_mode():
        emb = teacher_encode(model, tokenizer, texts, is_query=is_query, device="cpu", max_length=max_length)
    return emb.detach().cpu().float().numpy()


@st.cache_data(max_entries=2, show_spinner="Loading MedQA case memory...")
def load_medqa_corpus(root: str) -> dict[str, Any]:
    """MedQA case memory: `train` if downloaded, else half of `val` (demo) with questions from the other half.

    Returns `{"key", "label", "docs", "samples"}`; samples are held-out questions (never in the corpus).
    """
    paths = Paths(root=Path(root))
    if paths.medqa_split("train").is_file():
        corpus_examples = load_medqa_split("train", paths)
        sample_examples = load_medqa_split("val", paths) if paths.medqa_split("val").is_file() else []
        key, split_text = "medqa-memory", "train split"
    else:
        memory, held_out = hash_split(load_medqa_split("val", paths), 0.5)
        corpus_examples, sample_examples = memory, held_out
        key, split_text = "medqa-memory-demo", "demo: half of the val split"
    assert_disjoint(corpus_examples, sample_examples, corpus_name="case memory", eval_name="sample questions")
    docs = build_case_memory(corpus_examples)
    return {
        "key": key,
        "label": f"MedQA case memory ({split_text}, {len(docs):,} cases)",
        "docs": docs,
        "samples": [ex.question for ex in sample_examples[:50]],
    }


def _medqa_available(paths: Paths) -> bool:
    return paths.medqa_split("train").is_file() or paths.medqa_split("val").is_file()


def _medqa_label(paths: Paths) -> str:
    """Selectbox label without loading the corpus (the count is shown once it is loaded)."""
    if paths.medqa_split("train").is_file():
        return "MedQA case memory (train split)"
    return "MedQA case memory (demo: half of the val split)"


@st.cache_resource(max_entries=STORE_CACHE_ENTRIES, show_spinner="Indexing the corpus with the student...")
def get_student_store(
    corpus_hash: str,
    variant_key: str,
    index_type: str,
    index_dir: str | None,
    _documents: tuple[str, ...],
    _encoder: Any,
    _force_rebuild: bool = False,
) -> tuple[FaissVectorStore, bool, float]:
    """FAISS + BM25 store for (corpus content, encoder, index type); returns (store, from_cache, build_ms)."""
    start = time.perf_counter()
    builder = RAGPipeline(_encoder, RetrievalSettings(index_type=index_type))  # type: ignore[arg-type]
    from_cache = builder.index_corpus(list(_documents), index_dir=index_dir, force_rebuild=_force_rebuild)
    assert builder.store is not None
    return builder.store, from_cache, (time.perf_counter() - start) * 1000.0


@st.cache_resource(max_entries=2, show_spinner=False)
def get_teacher_store(
    corpus_hash: str,
    index_type: str,
    index_dir: str | None,
    max_length: int,
    _documents: tuple[str, ...],
    _force_rebuild: bool = False,
) -> tuple[FaissVectorStore, bool, float]:
    """FAISS + BM25 store encoded by the teacher; returns (store, from_cache, build_ms)."""
    s = RetrievalSettings(index_type=index_type)  # type: ignore[arg-type]
    start = time.perf_counter()
    store, from_cache = FaissVectorStore.load_or_build(
        list(_documents),
        lambda texts: teacher_embed(list(texts), is_query=False, max_length=max_length),
        index_dir=index_dir,
        index_type=s.index_type,
        model_signature=f"{TEACHER_MODEL}|cls|L{max_length}",
        force_rebuild=_force_rebuild,
        hnsw_m=s.hnsw_m,
        ef_construction=s.hnsw_ef_construction,
        ef_search=s.hnsw_ef_search,
    )
    return store, from_cache, (time.perf_counter() - start) * 1000.0


# ------------------------------------------------------------------------------------------------ helpers
def read_json(path: Path) -> Any:
    """Parsed JSON at `path`, or None if missing/unreadable."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def abstain_hint(corpus_kind: str) -> str:
    """Corpus-specific advice shown when the pipeline abstains."""
    if corpus_kind == "demo":
        return "The demo corpus only covers ML / edge-deployment topics; try the MedQA case memory or a custom corpus."
    if corpus_kind == "medqa":
        return "No sufficiently similar solved case was found in the case memory; try rephrasing the question."
    return "Your pasted passages do not seem to cover this question; add relevant passages."


def mib(n_bytes: float) -> float:
    """Bytes to MiB (2**20)."""
    return n_bytes / float(2**20)


def process_ram_mib() -> float | None:
    """Resident set size of this process in MiB, or None when psutil is not installed."""
    try:
        import psutil
    except ImportError:
        return None
    return mib(psutil.Process().memory_info().rss)


def file_mb(path: Path) -> float | None:
    """File size in MB (10**6 bytes), or None when absent."""
    return path.stat().st_size / 1e6 if path.is_file() else None


# ------------------------------------------------------------------------------------------------ page
paths = Paths()
root_str = str(paths.root)
ui.render_css(st)
ui.render_html(
    st,
    ui.header_html(
        "HARNESS-LM RAG Comparison & Profiling Dashboard",
        "Offline CPU RAG: INT8 ONNX student + FAISS (HNSW/Flat) + BM25 hybrid (RRF) + optional cross-encoder "
        "+ Phi-2 4-bit GGUF",
    ),
)
st.caption(DISCLAIMER)

variants = available_student_variants(paths)
if not variants:
    st.error(
        "No INT8 student encoder found under the configured outputs folder "
        f"({paths.outputs_dir}). Run the training/export scripts or restore the committed encoders."
    )
    st.stop()

with st.sidebar:
    st.header("Pipeline controls")

    corpus_labels: dict[str, str] = {"Demo corpus (8 ML/edge passages)": "demo"}
    if _medqa_available(paths):
        corpus_labels[_medqa_label(paths)] = "medqa"
    corpus_labels["Custom text (one passage per line)"] = "custom"
    corpus_label = st.selectbox("Knowledge corpus", list(corpus_labels), index=0, key="corpus")
    corpus_kind = corpus_labels[corpus_label]

    custom_text = ""
    if corpus_kind == "custom":
        custom_text = st.text_area(
            "Paste passages (one per line)", value=CUSTOM_DEFAULT_TEXT, height=150, key="custom_text"
        )

    variant_labels = {v.label: k for k, v in variants.items()}
    variant_key = variant_labels[st.selectbox("Student encoder", list(variant_labels), index=0, key="variant")]
    mode = MODE_LABELS[st.selectbox("Retrieval mode", list(MODE_LABELS), index=0, key="mode")]
    index_type = st.radio("FAISS index type", ["hnsw", "flat"], horizontal=True, index=0, key="index_type")
    context_n = st.slider("Context passages", min_value=1, max_value=10, value=3, key="context_n")

    reranker_failed = st.session_state.get("reranker_error")
    if reranker_failed:
        st.session_state["use_reranker"] = False
    use_reranker = st.checkbox(
        "Cross-encoder re-ranking",
        value=False,
        key="use_reranker",
        disabled=bool(reranker_failed),
        help="Loads cross-encoder/ms-marco-MiniLM-L-6-v2 (local copy via scripts/download_model.py --reranker).",
    )
    if reranker_failed:
        st.warning(f"Re-ranker unavailable, re-ranking disabled: {reranker_failed}")
    rerank_candidates = st.slider(
        "Re-rank candidate pool", min_value=5, max_value=30, value=10, disabled=not use_reranker, key="rr_pool"
    )

    with st.expander("Confidence and fusion"):
        min_semantic = st.slider("Min cosine for confidence", 0.0, 0.9, 0.40, 0.05, key="min_sem")
        min_bm25 = st.slider("Min BM25 for confidence", 0.0, 10.0, 3.0, 0.5, key="min_bm25")
        abstain = st.checkbox("Abstain on low retrieval confidence", value=True, key="abstain")
        semantic_weight = st.slider("RRF semantic weight", 0.0, 2.0, 1.0, 0.05, key="w_sem")
        lexical_weight = st.slider("RRF lexical weight", 0.0, 2.0, 1.0, 0.05, key="w_lex")

    enable_teacher = st.checkbox(
        "Compare with the teacher (BGE-Large, 335M)",
        value=False,
        key="teacher",
        help="Downloads BAAI/bge-large-en-v1.5 (~1.34 GB) on first use and encodes the corpus on CPU.",
    )
    if st.button("Rebuild FAISS index", help="Re-encode the corpus once and overwrite the persisted index."):
        get_student_store.clear()
        get_teacher_store.clear()
        st.session_state["force_rebuild"] = True

    st.divider()
    st.subheader("Telemetry")
    telemetry_slot = st.container()
    ram_slot = st.empty()

# ------------------------------------------------------------------------------------------------ corpus
corpus_key: str | None
samples: list[str] = []
if corpus_kind == "demo":
    documents = list(DEMO_DOCUMENTS)
    corpus_key = "demo"
elif corpus_kind == "medqa":
    medqa = load_medqa_corpus(root_str)
    documents, corpus_key, samples = list(medqa["docs"]), medqa["key"], list(medqa["samples"])
    st.sidebar.caption(medqa["label"])
else:
    documents, corpus_warnings = parse_custom_corpus(custom_text)
    for message in corpus_warnings:
        st.warning(message)
    if not documents:
        st.warning("The custom corpus is empty: paste at least one passage in the sidebar to search it.")
        st.stop()
    corpus_key = None  # custom corpora stay in memory (bounded by the cache), never written to disk

corpus_hash = ui.corpus_cache_key(documents)
force_rebuild = bool(st.session_state.pop("force_rebuild", False))

# ------------------------------------------------------------------------------------------------ components
variant = variants[variant_key]
base_settings = RetrievalSettings()
encoder = load_encoder(variant_key, str(variant.onnx_path), str(variant.tokenizer_json), base_settings.max_length)
student_index_dir = str(paths.index_dir(ui.index_name(corpus_key, variant_key, index_type))) if corpus_key else None
store, store_from_cache, store_ms = get_student_store(
    corpus_hash, variant_key, index_type, student_index_dir, tuple(documents), encoder, force_rebuild
)

reranker = None
if use_reranker:
    try:
        reranker = load_reranker(root_str)
    except Exception as exc:  # optional component: never disable retrieval
        st.session_state["reranker_error"] = str(exc) or type(exc).__name__
        st.rerun()

gen_defaults = GenerationSettings()
generator = None
generator_error = ""
try:
    generator = load_generator(
        str(gen_defaults.resolved_model_path(paths)),
        gen_defaults.n_ctx,
        gen_defaults.n_threads,
        gen_defaults.n_gpu_layers,
        gen_defaults.seed,
    )
except (FileNotFoundError, GeneratorUnavailableError) as exc:
    generator_error = str(exc)
except Exception as exc:  # llama.cpp failures must not take the dashboard down
    generator_error = f"{type(exc).__name__}: {exc}"

settings = RetrievalSettings(
    index_type=index_type,  # type: ignore[arg-type]
    mode=mode,  # type: ignore[arg-type]
    top_k=context_n,
    semantic_weight=semantic_weight,
    lexical_weight=lexical_weight,
    min_semantic_confidence=min_semantic,
    min_bm25_confidence=min_bm25,
)
pipeline = RAGPipeline(
    encoder,
    settings,
    reranker=reranker,
    rerank_settings=RerankSettings(candidates=max(rerank_candidates, context_n), keep=context_n),
    generator=generator,
    generation_settings=gen_defaults,
)
pipeline.store = store
pipeline.corpus = list(store.documents)

with telemetry_slot:
    st.metric("Indexed vectors", f"{int(store.index.ntotal)} x {store.dim}-d")
    if student_index_dir and (Path(student_index_dir) / FaissVectorStore.INDEX_FILENAME).is_file():
        size_kb = (Path(student_index_dir) / FaissVectorStore.INDEX_FILENAME).stat().st_size / 1024.0
        how = "loaded from disk cache" if store_from_cache else "built and saved"
        st.caption(f"FAISS {index_type.upper()} {how} in {store_ms:.1f} ms ({size_kb:.1f} KiB on disk)")
    else:
        st.caption(f"In-memory FAISS {index_type.upper()} index built in {store_ms:.1f} ms")
    st.caption(f"Phi-2: {'loaded' if generator is not None else 'not available'}")

# ------------------------------------------------------------------------------------------------ tabs
tab_live, tab_metrics = st.tabs(["Live retrieval & RAG", "Benchmarks & training metrics"])

with tab_live:
    default_query = DEMO_QUERY if corpus_kind == "demo" else ""
    if samples:
        choice = st.selectbox(
            "Sample held-out question (never part of the case memory)",
            [OWN_QUESTION, *samples],
            index=0,
            key="sample_question",
            format_func=lambda q: q if len(q) <= 160 else q[:157] + "...",
        )
        if choice != OWN_QUESTION:
            default_query = choice
    elif corpus_kind == "custom":
        default_query = "What are the symptoms of serotonin syndrome?"

    with st.form("query_form"):
        query = st.text_area("Question", value=default_query, height=90)
        submitted = st.form_submit_button("Search & answer", type="primary")
    query = (query or "").strip()

    if not query:
        st.info("Enter a question and press 'Search & answer'.")
    else:
        col_teacher, col_student, col_rag = st.columns(3)

        # ---- student retrieval (retrieve and rerank timed separately)
        n_retrieve = max(rerank_candidates, context_n) if reranker is not None else context_n
        t0 = time.perf_counter()
        candidates = pipeline.retrieve(query, top_k=n_retrieve, mode=mode, use_reranker=False)
        retrieve_ms = (time.perf_counter() - t0) * 1000.0
        rerank_ms = 0.0
        if reranker is not None and candidates:
            t0 = time.perf_counter()
            scores = reranker.score(query, [r["text"] for r in candidates])
            student_results = rerank(candidates, scores, context_n)
            rerank_ms = (time.perf_counter() - t0) * 1000.0
        else:
            student_results = candidates[:context_n]
        confidence = pipeline.check_confidence(student_results, query)

        with col_student:
            st.subheader("Student retrieval")
            onnx_mb = file_mb(variant.onnx_path) or 0.0
            st.caption(f"{variant.label} ({onnx_mb:.1f} MB) | FAISS {index_type.upper()} | {mode}")
            badges = ui.latency_badge_html("Retrieval", retrieve_ms)
            if reranker is not None:
                badges += " " + ui.latency_badge_html("Rerank", rerank_ms)
            ui.render_html(st, badges)
            ui.render_html(st, ui.results_block_html(student_results))
            st.caption(
                f"Confidence: {'confident' if confidence['confident'] else 'low'} | "
                f"max cosine {confidence['max_semantic_score']:.3f} | max BM25 {confidence['max_bm25_score']:.2f} | "
                f"term coverage {confidence['query_term_coverage']:.2f}"
            )

        # ---- teacher retrieval (optional, same k as the student)
        with col_teacher:
            st.subheader("Teacher retrieval")
            if not enable_teacher:
                st.info("Tick 'Compare with the teacher' in the sidebar to run the BGE-Large baseline.")
            else:
                try:
                    with st.spinner("Loading the teacher and encoding the corpus (first time can take minutes)..."):
                        teacher_dir = (
                            str(paths.index_dir(ui.index_name(corpus_key, TEACHER_KEY, index_type)))
                            if corpus_key
                            else None
                        )
                        t_store, _, _ = get_teacher_store(
                            corpus_hash, index_type, teacher_dir, settings.max_length, tuple(documents), force_rebuild
                        )
                        t0 = time.perf_counter()
                        q_emb = (
                            None
                            if mode == "bm25"
                            else teacher_embed([query], is_query=True, max_length=settings.max_length)
                        )
                        teacher_results = t_store.search(
                            query_embedding=q_emb,
                            top_k=context_n,
                            query_text=query,
                            mode=mode,
                            rrf_k=settings.rrf_k,
                            semantic_weight=settings.semantic_weight,
                            lexical_weight=settings.lexical_weight,
                            candidate_pool=max(3 * context_n, settings.min_candidate_pool),
                        )
                        teacher_ms = (time.perf_counter() - t0) * 1000.0
                    st.caption(f"{TEACHER_MODEL} (FP32, CPU) | FAISS {index_type.upper()} | {mode}")
                    ui.render_html(st, ui.latency_badge_html("Retrieval", teacher_ms, slow=teacher_ms > retrieve_ms))
                    ui.render_html(st, ui.results_block_html(teacher_results))
                except Exception as exc:  # download/offline/memory failures: keep the rest of the page
                    st.warning(f"Teacher comparison unavailable: {exc}")

        # ---- generation (only on form submit; results kept for later reruns with the same settings)
        with col_rag:
            st.subheader("Local RAG answer")
            st.caption("Student retrieval + optional cross-encoder + Phi-2 2.7B (Q4_K_M GGUF)")
            if generator is None:
                st.info(GENERATION_UNAVAILABLE)
                if generator_error:
                    st.caption(generator_error)
                ui.render_html(st, ui.passages_block_html([r["text"] for r in student_results]))
            else:
                answer_key = (
                    query,
                    corpus_hash,
                    variant_key,
                    mode,
                    index_type,
                    context_n,
                    reranker is not None,
                    rerank_candidates,
                    abstain,
                    min_semantic,
                    min_bm25,
                    semantic_weight,
                    lexical_weight,
                )
                if submitted:
                    try:
                        with st.spinner("Generating with Phi-2..."):
                            result = pipeline.answer(
                                query,
                                top_k=context_n,
                                mode=mode,
                                use_reranker=reranker is not None,
                                abstain_on_low_confidence=abstain,
                            )
                        st.session_state["last_answer"] = (answer_key, result)
                    except Exception as exc:
                        st.error(f"Generation failed: {exc}")
                cached = st.session_state.get("last_answer")
                if cached and cached[0] == answer_key:
                    result: RAGAnswer = cached[1]
                    timings = result.timings_ms
                    ui.render_html(
                        st,
                        ui.latency_badge_html("Retrieve", timings.get("retrieve", 0.0))
                        + " "
                        + ui.latency_badge_html("Rerank", timings.get("rerank", 0.0))
                        + " "
                        + ui.latency_badge_html("Generate", timings.get("generate", 0.0)),
                    )
                    if result.abstained:
                        st.warning(f"Abstained: {result.confidence.get('reason', 'low retrieval confidence')}")
                        st.caption(abstain_hint(corpus_kind))
                    ui.render_html(st, ui.passages_block_html([r["text"] for r in result.passages]))
                    ui.render_html(st, ui.answer_block_html(result.text))
                else:
                    st.info("Press 'Search & answer' to generate an answer with these settings.")
                    ui.render_html(st, ui.passages_block_html([r["text"] for r in student_results]))
            st.caption(DISCLAIMER)

with tab_metrics:
    st.subheader("Artifact footprint")
    st.caption("Sizes in MB (10^6 bytes). FP32 ONNX files are not committed; their sizes come from the export record.")
    size_rows: list[dict[str, Any]] = []
    sizes = read_json(paths.artifact_sizes)
    if isinstance(sizes, dict):
        for name, rec in sizes.items():
            if isinstance(rec, dict):
                size_rows.append(
                    {
                        "Artifact": f"{name} (export record)",
                        "FP32 MB": rec.get("fp32_mb"),
                        "INT8 MB": rec.get("int8_mb"),
                        "Reduction %": rec.get("reduction_pct"),
                    }
                )
    for v in variants.values():
        size_rows.append({"Artifact": f"{v.label} (on disk)", "FP32 MB": None, "INT8 MB": file_mb(v.onnx_path)})
    gguf_mb = file_mb(gen_defaults.resolved_model_path(paths))
    if gguf_mb is not None:
        size_rows.append(
            {"Artifact": "Phi-2 Q4_K_M GGUF (on disk)", "FP32 MB": None, "INT8 MB": None, "GGUF MB": gguf_mb}
        )
    st.dataframe(size_rows, width="stretch", hide_index=True)

    historical: list[tuple[str, Any]] = []
    valid_schemas = {"harness-lm.distill.v2", "harness-lm.medqa-ft.v2"}
    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Training metrics")
        shown = False
        medqa_current = False
        for title, path in (
            ("Distillation (NFCorpus)", paths.distill_metrics),
            ("MedQA fine-tuning", paths.medqa_training_metrics),
        ):
            payload = read_json(path)
            if payload is None:
                continue
            if isinstance(payload, dict) and payload.get("schema") in valid_schemas:
                shown = True
                medqa_current = medqa_current or path == paths.medqa_training_metrics
                with st.expander(title, expanded=False):
                    st.json(payload)
            else:
                historical.append((path.name, payload))
        best = read_json(paths.distill_best_metrics)
        if best is not None and not (isinstance(best, dict) and "best_dev_mrr_at_10" in best):
            historical.append((paths.distill_best_metrics.name, best))
        elif best is not None:
            st.json(best)
        if not shown:
            st.info("No training metrics produced by the current pipeline are committed yet.")
        # The plot is current only when its metrics JSON comes from the fixed fine-tune script; the committed
        # pre-fix plot is shown with the historical results instead.
        plot_is_current = medqa_current and paths.medqa_training_plot.is_file()
        if plot_is_current:
            st.image(str(paths.medqa_training_plot), caption="MedQA fine-tuning curve", width="stretch")

    with col_b:
        st.subheader("Evaluation results")
        any_results = False
        if paths.results_dir.is_dir():
            for path in sorted(paths.results_dir.glob("*.json")):
                payload = read_json(path)
                if isinstance(payload, dict) and payload.get("schema") == "harness-lm.results.v1":
                    any_results = True
                    with st.expander(path.name, expanded=False):
                        configs = payload.get("configs")
                        if isinstance(configs, dict):
                            rows = [
                                {
                                    "config": name,
                                    "n": cfg.get("n"),
                                    "accuracy": cfg.get("accuracy"),
                                    "ci95": str(cfg.get("ci95")),
                                    "parse_failure_rate": cfg.get("parse_failure_rate"),
                                }
                                for name, cfg in configs.items()
                                if isinstance(cfg, dict)
                            ]
                            st.dataframe(rows, width="stretch", hide_index=True)
                        st.json(payload)
                else:
                    historical.append((path.name, payload))
        if not any_results:
            st.info("No evaluation results produced by the current code are committed yet.")

    if paths.historical_results_dir.is_dir():
        for path in sorted(paths.historical_results_dir.glob("*.json")):
            historical.append((f"historical/{path.name}", read_json(path)))
    if historical:
        with st.expander("Historical / invalid results (pre-fix pipeline: leakage, buggy parser) - not valid"):
            st.caption("Kept for transparency only; these numbers must not be quoted as results.")
            for name, payload in historical:
                st.text(name)
                st.json(payload if payload is not None else {})
            if paths.medqa_training_plot.is_file() and not plot_is_current:
                st.image(
                    str(paths.medqa_training_plot),
                    caption="Pre-fix MedQA fine-tuning curve (trained on official val) - historical, not a result",
                    width="stretch",
                )

# ------------------------------------------------------------------------------------------------ RAM (end of run)
ram_mib = process_ram_mib()
ram_slot.metric("Process RAM (RSS)", f"{ram_mib:.0f} MiB" if ram_mib is not None else "n/a (install psutil)")
