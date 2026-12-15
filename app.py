"""HARNESS-LM strictly offline Streamlit dashboard backed exclusively by local-api."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import httpx
import streamlit as st

from harness_lm.contracts import (
    EdgeRuntimeError,
    HealthResponse,
    MetricsResponse,
    RagQueryRequest,
    RagQueryResponse,
    RetrievalMode,
    RetrieveRequest,
    RetrieveResponse,
)
from harness_lm.dashboard_client import (
    DEFAULT_LOCAL_API_URL,
    LocalApiClient,
    format_profiler_history_row,
)

for _env_key, _env_val in (
    ("HF_HUB_OFFLINE", "1"),
    ("TRANSFORMERS_OFFLINE", "1"),
    ("HF_DATASETS_OFFLINE", "1"),
    ("HF_HUB_DISABLE_TELEMETRY", "1"),
    ("STREAMLIT_BROWSER_GATHER_USAGE_STATS", "false"),
):
    os.environ[_env_key] = _env_val

st.set_page_config(
    page_title="HARNESS-LM Offline Edge Dashboard",
    page_icon="⚡",
    layout="wide",
)

# Strictly local system fonts only (zero Google Fonts / external CSS URLs).
st.markdown(
    """
<style>
    html, body, [class*="css"] {
        font-family: system-ui, -apple-system, 'Segoe UI', Roboto, Ubuntu, sans-serif;
    }
    code, pre {
        font-family: 'Cascadia Code', 'Consolas', 'Courier New', monospace;
    }
    .edge-banner {
        display: flex;
        flex-wrap: wrap;
        gap: 0.75rem;
        align-items: center;
        padding: 0.75rem 1rem;
        border-radius: 10px;
        border: 1px solid rgba(16, 185, 129, 0.35);
        background: rgba(16, 185, 129, 0.08);
        margin-bottom: 1rem;
    }
    .edge-pill {
        font-size: 0.84rem;
        font-weight: 600;
        padding: 0.22rem 0.6rem;
        border-radius: 6px;
        background: rgba(255, 255, 255, 0.06);
        border: 1px solid rgba(255, 255, 255, 0.12);
    }
    .edge-pill-ok {
        color: #10B981;
        border-color: rgba(16, 185, 129, 0.45);
        background: rgba(16, 185, 129, 0.14);
    }
    .citation-card {
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 8px;
        padding: 0.65rem 0.85rem;
        margin-bottom: 0.45rem;
        font-size: 0.88rem;
    }
</style>
""",
    unsafe_allow_html=True,
)

_PRESET_QUERIES: dict[str, list[str]] = {
    "demo": [
        "How do ONNX quantization and edge inference work?",
        "How does RRF combine dense FAISS and sparse BM25 scores?",
        "What is the orbital eccentricity of Neptune's moon Triton in radians?",
    ],
    "med_knowledge": [
        (
            "A study is designed to evaluate the feasibility of acupuncture in children with chronic headaches. "
            "Sixty children with chronic headaches are recruited for the study. In addition to their usual therapy, "
            "all children are treated with acupuncture three times a week for 2 months. Which of the following "
            "best describes this study design? (A) Case-control (B) Case series (C) Crossover (D) Cross-sectional "
            "(E) Historical cohort (F) Randomized clinical trial"
        ),
        "What are the symptoms and management of excess serotonin?",
        "What is the orbital eccentricity of Neptune's moon Triton in radians?",
    ],
    "medqa_val": [
        "What are the symptoms and management of excess serotonin?",
        "What is the first-line pharmacotherapy for acute ischemic stroke?",
        "What is the orbital eccentricity of Neptune's moon Triton in radians?",
    ],
}

_MODE_LABELS: dict[str, RetrievalMode] = {
    "Hybrid RRF": "hybrid",
    "Dense INT8": "semantic",
    "BM25": "bm25",
}


def _load_json_if_exists(relative_path: str) -> dict[str, Any] | None:
    target = Path(relative_path)
    if not target.exists():
        return None
    try:
        loaded = json.loads(target.read_text(encoding="utf-8"))
        return loaded if isinstance(loaded, dict) else {"data": loaded}
    except (OSError, json.JSONDecodeError):
        return None


def _get_api_client() -> LocalApiClient:
    api_url = st.session_state.get("api_base_url") or os.environ.get("HARNESS_LM_API_URL", DEFAULT_LOCAL_API_URL)
    client_override = st.session_state.get("_test_httpx_client")
    return LocalApiClient(base_url=str(api_url), client_override=client_override)


def _render_status_bar(health: HealthResponse | None, conn_error: str | None) -> None:
    st.title("HARNESS-LM — Air-Gapped Edge RAG Console")
    if health is None:
        st.error(
            f"Local backend unavailable at `{os.environ.get('HARNESS_LM_API_URL', DEFAULT_LOCAL_API_URL)}`: "
            f"{conn_error or 'Connection refused'}. "
            "Start both services locally with `.\\scripts\\run_offline.ps1` (Windows) or `./scripts/run_offline.sh`."
        )
        return

    airgap_label = "AIR-GAPPED: OK" if health.offline_mode else "OFFLINE ENV WARNING"
    vram_text = (
        f"{max(0.0, health.total_vram_mb - health.free_vram_mb):.0f} / {health.total_vram_mb:.0f} MB VRAM"
        if health.total_vram_mb > 0.0
        else "CPU Mode (0 MB VRAM)"
    )
    st.markdown(
        f"""
<div class="edge-banner">
    <span class="edge-pill edge-pill-ok">{airgap_label}</span>
    <span class="edge-pill">Retriever: {health.loaded_retriever} INT8 ({health.retriever_size_mb:.1f} MB)</span>
    <span class="edge-pill">LLM: {health.loaded_llm} ({health.llm_quantization})</span>
    <span class="edge-pill">Device: {health.device_mode}</span>
    <span class="edge-pill">n_ctx: {health.n_ctx}</span>
    <span class="edge-pill">RSS RAM: {health.process_rss_mb:.1f} MB</span>
    <span class="edge-pill">{vram_text}</span>
</div>
""",
        unsafe_allow_html=True,
    )


def _render_citations(response: RagQueryResponse, retrieval: RetrieveResponse | None) -> None:
    if response.abstained:
        st.warning(
            f"Low-Confidence Abstention Triggered — {response.confidence.reason} "
            f"(max_semantic={response.confidence.max_semantic_score:.3f}, "
            f"max_bm25={response.confidence.max_bm25_score:.2f})"
        )
    if response.citations:
        st.markdown("**Inline Grounded Source Citations**")
        for cite in response.citations:
            st.markdown(
                f"<div class='citation-card'>"
                f"<strong>[{cite.ref_index}] doc_id={cite.doc_id}</strong> &nbsp;|&nbsp; "
                f"semantic={cite.semantic_score:.3f} &nbsp;|&nbsp; bm25={cite.bm25_score:.2f}<br>"
                f"{cite.snippet}</div>",
                unsafe_allow_html=True,
            )
    elif retrieval is not None and retrieval.results:
        with st.expander("Inspect Rejected Top Candidates (Below Confidence Threshold)"):
            for item in retrieval.results[:3]:
                st.caption(
                    f"doc_id={item.doc_id} | sem={item.semantic_score:.3f} | bm25={item.bm25_score:.2f}: {item.text}"
                )


def _render_profiler_panel(
    latest: RagQueryResponse | None,
    metrics: MetricsResponse | None,
    history: list[dict[str, Any]],
) -> None:
    st.subheader("Latency & Hardware Profiler")
    if latest is not None:
        lat = latest.latency
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Retrieval (ms)", f"{lat.retrieval_ms:.2f}")
        c2.metric("TTFT (ms)", f"{lat.ttft_ms:.1f}")
        c3.metric("Speed (tok/s)", f"{lat.tokens_per_sec:.2f}")
        c4.metric("Total Query (ms)", f"{lat.total_ms:.1f}")
        c5.metric("Context Budget", f"{latest.prompt_tokens_used} / {latest.n_ctx}")
        ratio = min(1.0, float(latest.prompt_tokens_used) / max(1, latest.n_ctx))
        st.progress(ratio, text=f"Prompt context utilization: {latest.prompt_tokens_used}/{latest.n_ctx} tokens")
    else:
        st.info("Submit an offline RAG query to capture live retrieval, TTFT, tok/s, and memory telemetry.")

    if history:
        st.markdown("**Recent Queries — Stage Latency & Footprint**")
        st.dataframe(history, width="stretch", hide_index=True)
        chart_rows = [
            {
                "Retrieval (ms)": r["Retrieval (ms)"],
                "TTFT (ms)": r["TTFT (ms)"],
                "Total (ms)": r["Total (ms)"],
            }
            for r in history
        ]
        st.line_chart(chart_rows, width="stretch")

        mem_rows = [{"RSS (MB)": r["RSS (MB)"], "Peak VRAM (MB)": r["Peak VRAM (MB)"]} for r in history]
        st.bar_chart(mem_rows, width="stretch")

    if metrics is not None:
        st.markdown("**Local API Service Telemetry (`/metrics`)**")
        m1, m2, m3, m4, m5, m6 = st.columns(6)
        m1.metric("Requests", metrics.requests_total)
        m2.metric("Abstentions", metrics.abstentions_total)
        m3.metric("Errors", metrics.errors_total)
        m4.metric("Warm p50 / p95", f"{metrics.warm_latency_p50_ms:.0f} / {metrics.warm_latency_p95_ms:.0f} ms")
        m5.metric("Cold Start", f"{metrics.cold_start_total_ms:.0f} ms")
        m6.metric("Peak RSS / VRAM", f"{metrics.process_rss_mb:.0f} / {metrics.peak_vram_mb:.0f} MB")


if "query_history" not in st.session_state:
    st.session_state["query_history"] = []
if "last_response" not in st.session_state:
    st.session_state["last_response"] = None
if "last_retrieval" not in st.session_state:
    st.session_state["last_retrieval"] = None

client = _get_api_client()

with st.sidebar:
    st.header("Offline RAG Controls")
    corpus_id = st.selectbox("Local Indexed Corpus", options=["demo", "med_knowledge", "medqa_val"], key="corpus_id")
    variant_choice = st.selectbox(
        "ONNX Retriever Variant",
        options=["auto (recommended)", "medqa_ft_int8", "med_rationale_int8", "distilled_int8"],
        index=0,
        key="retriever_variant_choice",
    )
    resolved_variant = (
        ("med_rationale_int8" if corpus_id == "med_knowledge" else "medqa_ft_int8")
        if variant_choice == "auto (recommended)"
        else variant_choice
    )
    st.caption(f"Active Retriever: `{resolved_variant}`")
    mode_label = st.radio(
        "Retrieval Mode",
        options=list(_MODE_LABELS.keys()),
        index=0,
        key="retrieval_mode_label",
    )
    retrieval_mode = _MODE_LABELS[mode_label]
    top_k = st.slider("Top-K Passages", min_value=1, max_value=20, value=5, key="top_k")
    use_reranker = st.checkbox("Stage-2 Local Cross-Encoder Rerank", value=False, key="use_reranker")
    max_output_tokens = st.slider("Max Output Tokens", min_value=32, max_value=256, value=140, key="max_output_tokens")
    abstain_toggle = st.checkbox("Abstain Below Confidence Threshold", value=True, key="abstain_toggle")
    stream_toggle = st.checkbox("Stream Tokens via SSE", value=True, key="stream_toggle")
    if st.button("Refresh /health", key="refresh_health"):
        st.rerun()

health_data: HealthResponse | None = None
metrics_data: MetricsResponse | None = None
conn_err_msg: str | None = None

try:
    health_data = client.fetch_health()
    metrics_data = client.fetch_metrics()
except (httpx.HTTPError, EdgeRuntimeError) as exc:
    conn_err_msg = str(exc)

_render_status_bar(health_data, conn_err_msg)

tab_console, tab_artifacts = st.tabs(["Offline RAG Console & Profiler", "Offline Model & Training Artifacts"])

with tab_console:
    presets = _PRESET_QUERIES.get(corpus_id, _PRESET_QUERIES["demo"])
    selected_preset = st.selectbox("Sample Edge Prompts", options=["(Custom)", *presets], key=f"preset_{corpus_id}")
    default_prompt = presets[0] if selected_preset == "(Custom)" else selected_preset

    query_text = st.text_input(
        "Ask a grounded question against the verified local corpus:",
        value=default_prompt,
        key=f"query_input_{corpus_id}",
    )

    run_clicked = st.button(
        "Run Air-Gapped RAG Query",
        type="primary",
        key="run_rag_query",
        disabled=(health_data is None or not query_text.strip()),
    )

    if run_clicked and health_data is not None and query_text.strip():
        req = RagQueryRequest(
            query=query_text.strip(),
            retrieval=RetrieveRequest(
                query=query_text.strip(),
                corpus_id=corpus_id,
                retriever_variant=resolved_variant,
                mode=retrieval_mode,
                top_k=top_k,
                use_reranker=use_reranker,
            ),
            max_output_tokens=max_output_tokens,
            abstain_on_low_confidence=abstain_toggle,
            stream=stream_toggle,
        )

        answer_placeholder = st.empty()
        retrieved_obj: RetrieveResponse | None = None
        final_obj: RagQueryResponse | None = None

        try:
            if stream_toggle:
                chunks: list[str] = []
                for event_name, payload in client.stream_query(req):
                    if event_name == "retrieval":
                        retrieved_obj = payload
                    elif event_name == "delta":
                        chunks.append(payload.token)
                        answer_placeholder.markdown(f"**Streaming Local Answer:**\n\n{''.join(chunks)}")
                    elif event_name == "final":
                        final_obj = payload
            else:
                final_obj = client.query(req)

            if final_obj is not None:
                answer_placeholder.markdown(f"**Grounded Local Answer ({final_obj.model_id}):**\n\n{final_obj.answer}")
                st.session_state["last_response"] = final_obj
                st.session_state["last_retrieval"] = retrieved_obj
                try:
                    metrics_data = client.fetch_metrics()
                except (httpx.HTTPError, EdgeRuntimeError):
                    pass
                st.session_state["query_history"].append(format_profiler_history_row(final_obj, metrics_data))
                st.session_state["query_history"] = st.session_state["query_history"][-25:]
        except (httpx.HTTPError, EdgeRuntimeError) as exc:
            st.error(f"Offline RAG execution error: {exc}")
    elif st.session_state.get("last_response") is not None:
        prev_resp: RagQueryResponse = st.session_state["last_response"]
        st.markdown(f"**Latest Grounded Answer ({prev_resp.model_id}):**\n\n{prev_resp.answer}")

    if st.session_state.get("last_response") is not None:
        _render_citations(st.session_state["last_response"], st.session_state.get("last_retrieval"))

    st.divider()
    _render_profiler_panel(
        latest=st.session_state.get("last_response"),
        metrics=metrics_data,
        history=st.session_state.get("query_history", []),
    )

with tab_artifacts:
    st.subheader("Offline Training & Verification Artifacts")
    c_left, c_right = st.columns(2)
    with c_left:
        medqa_ft = _load_json_if_exists("outputs/medqa_training_metrics.json")
        if medqa_ft:
            st.markdown("**MedQA Bi-Encoder Fine-Tuning Metrics**")
            st.json(medqa_ft)
        else:
            st.info("No `outputs/medqa_training_metrics.json` found on disk.")
        qwen_qlora = _load_json_if_exists("outputs/qwen15b_qlora_metrics.json")
        if qwen_qlora:
            st.markdown("**Qwen2.5-1.5B Clinical Rationale QLoRA Metrics**")
            st.json(qwen_qlora)
        med_rat = _load_json_if_exists("outputs/medqa_rationale_metrics.json")
        if med_rat:
            st.markdown("**Medical Rationale Retriever Metrics (`med_rationale_int8`)**")
            st.json(med_rat)
    with c_right:
        clinical_eval = _load_json_if_exists("results/clinical_improvement_eval.json")
        if clinical_eval:
            st.markdown("**Clinical End-to-End Evaluation (`results/clinical_improvement_eval.json`)**")
            st.json(clinical_eval)
        medqa_eval = _load_json_if_exists("results/medqa_top10_eval.json")
        if medqa_eval:
            st.markdown("**MedQA Top-10 Evaluation**")
            st.json(medqa_eval)
        if Path("outputs/medqa_training_plot.png").exists():
            st.image("outputs/medqa_training_plot.png", caption="MedQA Contrastive Fine-Tuning Curve", width="stretch")
