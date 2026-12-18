"""HARNESS-LM Streamlit dashboard: in-process RAG over the `RagOrchestrator` (context/01 D21).

Thin wiring only (context/01 section 2): every retrieval, index build, generation and health call goes through
one cached `harness_lm.rag_orchestrator.RagOrchestrator`, and every piece of corpus text, user text and model
output reaches HTML only through `harness_lm.ui` (rule B5: escaped, model output as plain text, no Markdown).
The default corpus is the MedQA case memory (`medqa-memory`, official train split) with the `medqa-memory-demo`
fallback warning; the 8-sentence `demo` corpus is used only when selected. A missing GGUF / llama.cpp leaves the
dashboard retrieval-only with a "Generation unavailable" notice (decision D4). There is no API process, no HTTP
client and no live reference-LLM comparison (`scripts/search_compare.py` keeps that). The loopback bind and the
telemetry opt-out live in `.streamlit/config.toml` (read at server start, D22).

Run with: streamlit run app.py
"""

from __future__ import annotations

import contextlib
import json
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

_REPO = Path(__file__).resolve().parent
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

from harness_lm import offline  # noqa: E402

offline.apply_offline_env()  # before anything below can load Hugging Face code (setdefault semantics)
offline.maybe_enable_socket_guard()

import streamlit as st  # noqa: E402

st.set_page_config(page_title="HARNESS-LM RAG Dashboard", page_icon=":material/bolt:", layout="wide")

try:
    from harness_lm import ui  # noqa: E402
    from harness_lm.config import (
        CORPUS_DEMO,
        CORPUS_MED_KNOWLEDGE,
        CORPUS_MEDQA_MEMORY,
        CORPUS_MEDQA_MEMORY_DEMO,
        Paths,
    )
    from harness_lm.contracts import DISCLAIMER, RagQueryRequest, RetrieveRequest
    from harness_lm.corpora import available_corpora, corpus_label
    from harness_lm.errors import HarnessError
except ImportError as _exc:  # pragma: no cover - only on a broken install
    st.error(f"Could not import the harness_lm package ({type(_exc).__name__}). Install it with: pip install -e .")
    st.stop()

CUSTOM = "custom"
AUTO_MODEL = "auto"
DOWNLOAD_MODEL_HINT = "Run `python scripts/download_model.py` to download Phi-2 (and install the `llm` extra)."
DEMO_QUERY = "How does INT8 quantization shrink models for edge devices?"
KNOWLEDGE_QUERY = "What is the first-line treatment for type 2 diabetes?"
CUSTOM_QUERY = "What are the symptoms of serotonin syndrome?"
OWN_QUESTION = "(type your own question)"
MAX_SAMPLES = 50
MODE_LABELS = {"hybrid": "Hybrid (BM25 + FAISS, RRF)", "semantic": "FAISS semantic only", "bm25": "BM25 lexical only"}
STREAM_REFRESH_S = 0.1


# ------------------------------------------------------------------------------------------------ cached resources
@st.cache_resource(max_entries=2, show_spinner="Loading the encoder, the retriever and the local LLM...")
def get_orchestrator(config_path: str, config_mtime: float | None, model: str | None, root: str) -> Any:
    """The ONE in-process `RagOrchestrator`, created once per (config path, config mtime, model, root) and reused by
    every rerun and session. `from_config` applies the offline env, never raises for a missing LLM (retrieval-only)
    and raises `AssetError` only when no encoder is usable (that failure is not cached)."""
    from harness_lm.rag_orchestrator import RagOrchestrator  # heavy (onnxruntime, faiss): loaded on first use

    del config_mtime  # part of the cache key only: editing the YAML creates a fresh orchestrator
    return RagOrchestrator.from_config(config_path, model=model, paths=Paths(root=Path(root)))


@st.cache_data(max_entries=4, show_spinner=False)
def held_out_questions(root: str, corpus_key: str) -> list[str]:
    """Sample questions that are NOT in the selected case memory: the other half of `hash_split(val)` for the demo
    memory, the official val split for the train memory (and for the knowledge corpus, which is leakage-guarded
    against val). Empty for every other corpus or when val is missing."""
    from harness_lm.data import hash_split, load_medqa_split

    paths = Paths(root=Path(root))
    if corpus_key not in (CORPUS_MEDQA_MEMORY, CORPUS_MEDQA_MEMORY_DEMO, CORPUS_MED_KNOWLEDGE):
        return []
    if not paths.medqa_split("val").is_file():
        return []
    val = load_medqa_split("val", paths)
    pool = hash_split(val, 0.5)[1] if corpus_key == CORPUS_MEDQA_MEMORY_DEMO else val
    return [ex.question for ex in pool[:MAX_SAMPLES]]


# ------------------------------------------------------------------------------------------------ helpers
def read_json(path: Path) -> Any:
    """Parsed JSON at `path`, or None if missing/unreadable."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def installed_models(cfg: Any, paths: Paths) -> list[str]:
    """Configured LLM ids whose GGUF file exists (the asset manager still verifies the one that is loaded)."""
    return [mid for mid, entry in cfg.llm.models.items() if cfg.resolve(entry.gguf, paths).is_file()]


def corpus_option_label(key: str, corpora: dict[str, bool]) -> str:
    """Sidebar label of a corpus option; the MedQA option names its split (and the demo fallback)."""
    if key == CORPUS_MEDQA_MEMORY:
        if corpora[CORPUS_MEDQA_MEMORY]:
            return "MedQA case memory (official train split)"
        return "MedQA case memory (train split not downloaded: demo memory from half of the val split)"
    if key == CORPUS_MEDQA_MEMORY_DEMO:
        return "MedQA case memory demo (half of the val split)"
    if key == CORPUS_DEMO:
        return "Demo corpus (8 ML/edge sentences)"
    if key == CUSTOM:
        return "Custom corpus (upload or paste text, one passage per line)"
    return corpus_label(key)


def show_error(exc: BaseException, what: str) -> None:
    """Show a failure without leaking a repr/traceback; HarnessError messages are rendered escaped."""
    if isinstance(exc, HarnessError):
        ui.render_html(st, ui.warning_html(f"{what}: {exc.message}"))
    else:
        st.error(f"{what}: unexpected {type(exc).__name__} (see the server log).")


def progress_callback(slot: Any) -> Callable[[int, int], None]:
    """A `progress(done, total)` callback that drives one `st.progress` bar labelled with `ui.progress_text`."""
    state: dict[str, Any] = {"bar": None}

    def report(done: int, total: int) -> None:
        fraction = 1.0 if total <= 0 else max(0.0, min(1.0, done / total))
        text = ui.progress_text(done, total)
        if state["bar"] is None:
            state["bar"] = slot.progress(fraction, text=text)
        else:
            state["bar"].progress(fraction, text=text)

    return report


def build_index(orc: Any, corpus: str, encoder: str | None, index_type: str | None, **kwargs: Any) -> Any:
    """Build (or load) the selected index through the orchestrator; non-default encoder / index type go through
    its retriever (same per-key locks and progress reporting)."""
    if encoder is None and index_type is None:
        return orc.build_index(corpus, **kwargs)
    return orc.retriever.build_index(corpus, encoder, index_type, **kwargs)


def render_answer(resp: Any) -> None:
    """Render a `RagQueryResponse`: raw answer as escaped plain text, sources listed separately, flags, telemetry."""
    t = resp.telemetry
    ui.render_html(
        st,
        ui.latency_badge_html("Retrieval", t.encode_ms + t.search_ms + t.rerank_ms)
        + " "
        + ui.latency_badge_html("TTFT", t.ttft_ms)
        + " "
        + ui.latency_badge_html("Total", t.total_ms),
    )
    if resp.abstained:
        st.warning(f"Abstained: retrieval confidence is too low ({resp.confidence.reason}). The LLM was not called.")
    ui.render_html(st, ui.answer_text_html(resp.answer))
    if resp.answer_empty:
        st.warning("The model returned an empty answer.")
    if not resp.abstained and not resp.model_cited:
        st.caption("Uncited answer: the model gave no citation; the sources below are the passages it was shown.")
    if resp.query_truncated or resp.passages_dropped:
        st.caption(
            f"Prompt fitting: query truncated = {resp.query_truncated}, passages dropped = {resp.passages_dropped}."
        )
    for message in resp.warnings:
        ui.render_html(st, ui.warning_html(message))
    ui.render_html(st, ui.sources_block_html([s.model_dump() for s in resp.sources]))
    st.caption(
        f"{resp.model_id or 'no model'} | prompt {t.prompt_tokens} tok | completion {t.completion_tokens} tok | "
        f"{t.tokens_per_s:.1f} tok/s | finish: {resp.finish_reason or 'n/a'}"
    )


def benchmarks_tab(paths: Paths) -> None:
    """Committed metrics JSON (current schemas only; anything else is listed as historical / not valid)."""
    st.subheader("Evaluation results")
    st.caption("Read from committed JSON produced by the evaluation scripts; sizes in MB = 10^6 bytes.")
    historical: list[tuple[str, Any]] = []
    shown = False
    if paths.results_dir.is_dir():
        for path in sorted(paths.results_dir.glob("*.json")):
            payload = read_json(path)
            if isinstance(payload, dict) and payload.get("schema") == "harness-lm.results.v1":
                shown = True
                with st.expander(path.name, expanded=False):
                    st.json(payload)
            else:
                historical.append((path.name, payload))
    if not shown:
        st.info("No evaluation results produced by the current code are committed yet.")
    st.subheader("Training metrics")
    for title, path, schema in (
        ("Distillation (NFCorpus)", paths.distill_metrics, "harness-lm.distill.v2"),
        ("MedQA fine-tuning", paths.medqa_training_metrics, "harness-lm.medqa-ft.v2"),
    ):
        payload = read_json(path)
        if isinstance(payload, dict) and payload.get("schema") == schema:
            with st.expander(title, expanded=False):
                st.json(payload)
        elif payload is not None:
            historical.append((path.name, payload))
    if paths.historical_results_dir.is_dir():
        historical += [
            (f"historical/{p.name}", read_json(p)) for p in sorted(paths.historical_results_dir.glob("*.json"))
        ]
    if historical:
        with st.expander("Historical / invalid results (pre-fix pipeline) - not valid, do not quote"):
            for name, payload in historical:
                st.text(name)
                st.json(payload if payload is not None else {})


# ------------------------------------------------------------------------------------------------ page
paths = Paths()
ui.render_css(st)
ui.render_html(
    st,
    ui.header_html(
        "HARNESS-LM Offline Medical RAG",
        "INT8 ONNX student + FAISS/BM25 hybrid retrieval (RRF) + optional cross-encoder + local llama.cpp LLM",
    ),
)
st.caption(DISCLAIMER)

try:
    from harness_lm.offline_asset_manager import load_edge_config

    cfg = load_edge_config(paths=paths)
except HarnessError as exc:
    show_error(exc, "Invalid edge config")
    st.stop()

corpora = available_corpora(paths)
corpus_options = [CORPUS_MEDQA_MEMORY]
if corpora[CORPUS_MEDQA_MEMORY] and corpora[CORPUS_MEDQA_MEMORY_DEMO]:
    corpus_options.append(CORPUS_MEDQA_MEMORY_DEMO)  # without train, medqa-memory already IS the demo memory
if corpora[CORPUS_MED_KNOWLEDGE]:
    corpus_options.append(CORPUS_MED_KNOWLEDGE)
corpus_options += [CORPUS_DEMO, CUSTOM]
default_corpus = cfg.retriever.default_corpus
if default_corpus == CORPUS_MEDQA_MEMORY_DEMO and default_corpus not in corpus_options:
    default_corpus = CORPUS_MEDQA_MEMORY

with st.sidebar:
    st.header("Pipeline controls")
    corpus_choice = st.selectbox(
        "Knowledge corpus",
        corpus_options,
        index=corpus_options.index(default_corpus) if default_corpus in corpus_options else 0,
        format_func=lambda key: corpus_option_label(key, corpora),
        key="corpus",
    )
    custom_text = ""
    if corpus_choice == CUSTOM:
        uploaded = st.file_uploader("Upload a .txt corpus (one passage per line)", type=["txt"], key="custom_file")
        if uploaded is not None:
            custom_text = uploaded.getvalue().decode("utf-8", errors="replace")
        else:
            custom_text = st.text_area("...or paste passages (one per line)", height=150, key="custom_text")

    models = installed_models(cfg, paths)
    model_choice = st.selectbox(
        "Local LLM",
        [AUTO_MODEL, *models],
        format_func=lambda m: "auto (edge config + hardware)" if m == AUTO_MODEL else m,
        key="model",
        help="Only installed GGUF models are listed; none installed -> retrieval-only.",
    )

# ------------------------------------------------------------------------------------------------ orchestrator
config_path = paths.edge_config
try:
    config_mtime = config_path.stat().st_mtime if config_path.is_file() else None
    orc = get_orchestrator(
        str(config_path), config_mtime, None if model_choice == AUTO_MODEL else model_choice, str(paths.root)
    )
except Exception as exc:  # AssetError: no usable encoder; never cached
    show_error(exc, "The retriever could not start")
    st.stop()

encoder_keys = []
for key in cfg.retriever.encoders:
    with contextlib.suppress(HarnessError, FileNotFoundError):
        orc.assets.encoder_variant(key)
        encoder_keys.append(key)

with st.sidebar:
    default_encoder = cfg.retriever.default_encoder
    encoder_choice = st.selectbox(
        "Student encoder",
        encoder_keys,
        index=encoder_keys.index(default_encoder) if default_encoder in encoder_keys else 0,
        key="encoder",
    )
    mode = st.selectbox(
        "Retrieval mode",
        list(MODE_LABELS),
        index=list(MODE_LABELS).index(cfg.retriever.mode),
        format_func=MODE_LABELS.__getitem__,
        key="mode",
    )
    index_type = st.radio(
        "FAISS index type",
        ["hnsw", "flat"],
        index=["hnsw", "flat"].index(cfg.retriever.index_type),
        horizontal=True,
        key="index_type",
    )
    top_k = st.slider("Passages (top-k)", min_value=1, max_value=10, value=min(cfg.retriever.top_k, 10), key="top_k")
    use_reranker = st.checkbox("Cross-encoder re-ranking", value=False, key="use_reranker")
    abstain = st.checkbox("Abstain on low retrieval confidence", value=True, key="abstain")
    with st.expander("Generation"):
        max_tokens = st.slider("Max new tokens", 16, 1024, 256, 16, key="max_tokens")
        temperature = st.slider("Temperature", 0.0, 1.5, 0.2, 0.05, key="temperature")
    rebuild = st.button("Rebuild index", help="Re-encode the selected corpus and overwrite its index cache.")
    st.divider()
    st.subheader("Telemetry")
    telemetry_slot = st.container()

# ------------------------------------------------------------------------------------------------ corpus + index
if corpus_choice == CUSTOM:
    if not custom_text.strip():
        st.warning(
            "No passages found: the custom corpus is empty. Upload a .txt file or paste at least one passage "
            "(one per line) in the sidebar."
        )
        st.stop()
    try:
        info = orc.register_custom_corpus(custom_text)  # text, never a path (D29)
    except HarnessError as exc:
        show_error(exc, "No passages found: the custom corpus is empty")
        st.stop()
    if info.warning:
        st.warning(info.warning)
    corpus_key = info.key
else:
    corpus_key = corpus_choice

progress_slot = st.empty()
try:
    report = build_index(
        orc,
        corpus_key,
        None if encoder_choice == cfg.retriever.default_encoder else encoder_choice,
        None if index_type == cfg.retriever.index_type else index_type,
        progress=progress_callback(progress_slot),
        rebuild=rebuild,
    )
except Exception as exc:
    show_error(exc, "Index unavailable")
    st.stop()
if report.warning:
    st.warning(report.warning)  # e.g. the medqa-memory -> medqa-memory-demo fallback with the download command

# ------------------------------------------------------------------------------------------------ tabs
tab_live, tab_health, tab_bench = st.tabs(["Live retrieval & RAG", "Health & metrics", "Benchmarks"])

with tab_live:
    samples = held_out_questions(str(paths.root), report.corpus)
    if report.corpus == CORPUS_DEMO:
        default_query = DEMO_QUERY
    elif report.corpus == CORPUS_MED_KNOWLEDGE and not samples:
        default_query = KNOWLEDGE_QUERY
    elif corpus_choice == CUSTOM:
        default_query = CUSTOM_QUERY
    else:
        default_query = samples[0] if samples else ""

    if st.session_state.get("query_corpus") != report.corpus:  # a new corpus gets its own default question
        st.session_state["query_corpus"] = report.corpus
        st.session_state["query"] = default_query
        st.session_state.pop("last_answer", None)

    if samples:

        def _use_sample() -> None:
            choice = st.session_state.get("sample_question")
            if choice and choice != OWN_QUESTION:
                st.session_state["query"] = choice

        st.selectbox(
            "Sample held-out question (never part of the selected corpus)",
            [OWN_QUESTION, *samples],
            index=0,
            key="sample_question",
            on_change=_use_sample,
            format_func=lambda q: q if len(q) <= 160 else q[:157] + "...",
        )

    with st.form("query_form"):
        st.text_area("Question", height=110, key="query")
        submitted = st.form_submit_button("Search & answer", type="primary")
    query = (st.session_state.get("query") or "").strip()

    if not query:
        st.info("Enter a question and press 'Search & answer'.")
    else:
        retrieval_fields = {
            "query": query,
            "corpus": corpus_key,
            "encoder": encoder_choice,
            "mode": mode,
            "index_type": index_type,
            "top_k": top_k,
            "use_reranker": use_reranker,
        }
        col_ret, col_rag = st.columns(2)
        with col_ret:
            st.subheader("Retrieval")
            try:
                retrieval = orc.retrieve(RetrieveRequest(**retrieval_fields))
            except Exception as exc:  # validation (e.g. too long) or index errors: keep the page alive
                show_error(exc, "Retrieval failed")
                retrieval = None
            if retrieval is not None:
                st.caption(
                    f"{retrieval.corpus_label} | {retrieval.num_documents:,} passages | {retrieval.encoder} | "
                    f"FAISS {retrieval.index_type.upper()} | {retrieval.mode}"
                )
                t = retrieval.timings
                ui.render_html(
                    st,
                    ui.latency_badge_html("Retrieval", t.total_ms)
                    + (" " + ui.latency_badge_html("Rerank", t.rerank_ms) if use_reranker else ""),
                )
                for message in retrieval.warnings:
                    if message != report.warning:
                        ui.render_html(st, ui.warning_html(message))
                ui.render_html(st, ui.results_block_html([p.model_dump() for p in retrieval.passages]))
                c = retrieval.confidence
                st.caption(
                    f"Confidence: {'confident' if c.confident else 'low'} ({c.reason}) | max cosine "
                    f"{c.max_semantic_score:.3f} | max BM25 {c.max_bm25_score:.2f} | term coverage "
                    f"{c.query_term_coverage:.2f}"
                )

        with col_rag:
            st.subheader("Local RAG answer")
            if orc.engine is None:
                st.info(f"Generation unavailable: {orc.llm_reason}. {DOWNLOAD_MODEL_HINT} Retrieval still works.")
            else:
                answer_key = (
                    tuple(sorted(retrieval_fields.items())),
                    max_tokens,
                    temperature,
                    abstain,
                    orc.model_id,
                )
                if submitted:
                    live = st.empty()
                    pieces: list[str] = []
                    last_draw = 0.0
                    try:
                        request = RagQueryRequest(
                            **retrieval_fields, max_tokens=max_tokens, temperature=temperature, abstain=abstain
                        )
                        with contextlib.closing(orc.stream_query(request)) as events:
                            for event in events:
                                if event.type == "token":
                                    pieces.append(event.data)
                                    if time.perf_counter() - last_draw >= STREAM_REFRESH_S:
                                        ui.render_html(live, ui.answer_text_html("".join(pieces)))
                                        last_draw = time.perf_counter()
                                elif event.type == "done":
                                    st.session_state["last_answer"] = (answer_key, event.data)
                    except Exception as exc:
                        show_error(exc, "Generation failed")
                    live.empty()
                cached = st.session_state.get("last_answer")
                if cached and cached[0] == answer_key:
                    render_answer(cached[1])
                else:
                    st.info(f"Press 'Search & answer' to generate an answer with {orc.model_id}.")
            st.caption(DISCLAIMER)

with tab_health:
    health = orc.health()
    metrics = orc.metrics()
    cols = st.columns(3)
    cols[0].metric("Mode", health.mode)
    cols[1].metric("Model", health.model_id or "none")
    cols[2].metric("Process RAM (RSS)", f"{health.rss_mb:.0f} MB", help=f"peak {health.peak_rss_mb:.0f} MB")
    st.json(health.model_dump())
    st.json(metrics.model_dump())

with tab_bench:
    benchmarks_tab(paths)

with telemetry_slot:
    how = "loaded from disk cache" if report.loaded_from_cache else "built and saved"
    st.caption(f"Index {report.corpus}/{report.encoder}/{report.index_type}: {report.num_documents:,} passages")
    st.caption(f"{how} in {report.seconds:.1f} s")
    st.caption(f"LLM: {orc.model_id or 'not loaded (retrieval-only)'}")
