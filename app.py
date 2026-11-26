"""HARNESS-LM interactive RAG comparison and profiling dashboard."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

# PyTorch Compatibility Layer (MUST be run before importing transformers/sentence_transformers)
if not hasattr(torch, "float8_e8m0fnu"):
    torch.float8_e8m0fnu = getattr(torch, "float8_e4m3fn", torch.float16)

import onnxruntime as ort
import streamlit as st
from llama_cpp import Llama
from sentence_transformers import CrossEncoder
from transformers import AutoModel, AutoTokenizer

try:
    import psutil
except ImportError:
    psutil = None

from harness_lm.onnx_utils import encode_onnx_texts
from harness_lm.pipeline import DEMO_DOCUMENTS, load_medqa_passages
from harness_lm.vector_store import (
    FaissVectorStore,
    IndexType,
    RetrievalMode,
    assess_retrieval_confidence,
    build_model_signature,
)

st.set_page_config(
    page_title="HARNESS-LM RAG Dashboard",
    page_icon="⚡",
    layout="wide",
)

st.markdown(
    """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }

    .main {
        background-color: #0E1117;
    }

    .title-text {
        font-size: 2.6rem;
        font-weight: 700;
        background: linear-gradient(90deg, #FF4B4B, #FF8E53);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.4rem;
    }

    .subtitle-text {
        font-size: 1.05rem;
        color: #8A92A6;
        margin-bottom: 1.5rem;
    }

    .card {
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.06);
        border-radius: 12px;
        padding: 1.25rem;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.2);
        margin-bottom: 1rem;
    }

    .latency-badge {
        font-size: 0.9rem;
        font-weight: 600;
        color: #10B981;
        background: rgba(16, 185, 129, 0.12);
        padding: 0.25rem 0.65rem;
        border-radius: 6px;
        display: inline-block;
        margin-bottom: 0.8rem;
    }

    .latency-badge-slow {
        color: #EF4444;
        background: rgba(239, 68, 68, 0.12);
    }

    .result-item {
        border-left: 3px solid #FF4B4B;
        padding-left: 10px;
        margin-bottom: 12px;
        font-size: 0.92rem;
    }

    .score-text {
        font-size: 0.78rem;
        color: #8A92A6;
    }
</style>
""",
    unsafe_allow_html=True,
)


def _discover_student_variants() -> Dict[str, Dict[str, str]]:
    variants: Dict[str, Dict[str, str]] = {}
    if Path("outputs/medqa_student_quantized.onnx").exists() and Path("outputs/medqa_student_hf").exists():
        variants["MedQA Fine-Tuned Student (INT8 ONNX)"] = {
            "key": "medqa_ft",
            "onnx_path": "outputs/medqa_student_quantized.onnx",
            "hf_dir": "outputs/medqa_student_hf",
        }
    if Path("outputs/harness_lm/student_onnx/student_encoder_quantized.onnx").exists() and Path(
        "outputs/harness_lm/student_hf"
    ).exists():
        variants["Distilled Student (INT8 ONNX)"] = {
            "key": "distilled",
            "onnx_path": "outputs/harness_lm/student_onnx/student_encoder_quantized.onnx",
            "hf_dir": "outputs/harness_lm/student_hf",
        }
    return variants


@st.cache_resource
def load_teacher_model() -> Tuple[Any, Any]:
    tok = AutoTokenizer.from_pretrained("BAAI/bge-large-en-v1.5")
    model = AutoModel.from_pretrained("BAAI/bge-large-en-v1.5").eval()
    return tok, model


@st.cache_resource
def load_student_runtime(onnx_path: str, hf_dir: str) -> Tuple[Any, ort.InferenceSession, str]:
    tok = AutoTokenizer.from_pretrained(hf_dir)
    session = ort.InferenceSession(onnx_path)
    signature = build_model_signature(onnx_path, Path(hf_dir) / "tokenizer.json")
    return tok, session, signature


@st.cache_resource
def load_reranker_and_llm() -> Tuple[CrossEncoder, Llama]:
    model_path = Path("models/phi-2.Q4_K_M.gguf")
    if not model_path.exists():
        raise FileNotFoundError(
            f"Phi-2 GGUF model not found at '{model_path}'. "
            "Run `python scripts/download_model.py` first to download it (~1.79 GB)."
        )
    cross_encoder = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", device="cpu")
    llm = Llama(
        model_path=str(model_path),
        n_ctx=2048,
        n_threads=6,
        temperature=0.7,
    )
    return cross_encoder, llm


def encode_teacher_texts(texts: List[str], tokenizer: Any, model: Any, batch_size: int = 16) -> np.ndarray:
    """Encode texts with BGE-Large (using CUDA FP16 in small batches for large corpora if available)."""
    device = torch.device("cuda" if torch.cuda.is_available() and len(texts) > 32 else "cpu")
    model_ref = model.half().to(device) if device.type == "cuda" else model
    embeddings_list: List[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            encoded = tokenizer(batch, padding=True, truncation=True, max_length=256, return_tensors="pt").to(device)
            outputs = model_ref(**encoded)
            mask = encoded["attention_mask"].unsqueeze(-1).type_as(outputs.last_hidden_state)
            pooled = (outputs.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
            normed = torch.nn.functional.normalize(pooled.float(), p=2, dim=1)
            embeddings_list.append(normed.cpu().numpy())
    if device.type == "cuda":
        model.to("cpu").float()
        torch.cuda.empty_cache()
    return np.concatenate(embeddings_list, axis=0).astype(np.float32, copy=False)


@st.cache_resource
def get_student_vector_store(
    corpus_key: str,
    documents: Tuple[str, ...],
    variant_key: str,
    onnx_path: str,
    hf_dir: str,
    index_type: IndexType,
    rebuild_nonce: int,
) -> Tuple[FaissVectorStore, bool, Optional[str], float]:
    tok, session, signature = load_student_runtime(onnx_path, hf_dir)
    index_dir: Optional[str] = None
    if corpus_key != "custom":
        index_dir = f"outputs/harness_lm/faiss_index_{corpus_key}_{variant_key}"

    t0 = time.perf_counter()
    store, loaded_from_cache = FaissVectorStore.load_or_build(
        documents=list(documents),
        encode_fn=lambda docs: encode_onnx_texts(docs, tok, session, max_length=256, batch_size=64),
        index_dir=index_dir,
        index_type=index_type,
        model_signature=signature,
        force_rebuild=(rebuild_nonce > 0),
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000
    return store, loaded_from_cache, index_dir, elapsed_ms


@st.cache_resource
def get_teacher_vector_store(
    corpus_key: str,
    documents: Tuple[str, ...],
    index_type: IndexType,
    rebuild_nonce: int,
) -> Tuple[FaissVectorStore, bool, Optional[str], float]:
    teacher_tok, teacher_model = load_teacher_model()
    index_dir: Optional[str] = None
    if corpus_key != "custom":
        index_dir = f"outputs/harness_lm/faiss_index_{corpus_key}_teacher"

    t0 = time.perf_counter()
    store, loaded_from_cache = FaissVectorStore.load_or_build(
        documents=list(documents),
        encode_fn=lambda docs: encode_teacher_texts(docs, teacher_tok, teacher_model),
        index_dir=index_dir,
        index_type=index_type,
        model_signature="BAAI/bge-large-en-v1.5",
        force_rebuild=(rebuild_nonce > 0),
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000
    return store, loaded_from_cache, index_dir, elapsed_ms


def _render_retrieval_column(
    title: str,
    caption: str,
    latency_ms: float,
    slow_badge: bool,
    results: List[Dict[str, Any]],
) -> None:
    st.markdown(title, unsafe_allow_html=True)
    st.caption(caption)
    badge_cls = "latency-badge latency-badge-slow" if slow_badge else "latency-badge"
    st.markdown(f"<div class='{badge_cls}'>Latency: {latency_ms:.2f} ms</div>", unsafe_allow_html=True)

    st.markdown("<div class='card'>", unsafe_allow_html=True)
    if not results:
        st.markdown("<div class='score-text'>No matching documents found.</div>", unsafe_allow_html=True)
    for rank, item in enumerate(results, 1):
        rerank_str = f" | Rerank: {item['rerank_score']:.3f}" if "rerank_score" in item else ""
        st.markdown(
            f"<div class='result-item'>{item['text']}<br>"
            f"<span class='score-text'>Rank {rank} | Score: {item['score']:.4f} | "
            f"Cosine: {item['semantic_score']:.4f} | BM25: {item['bm25_score']:.2f}{rerank_str}</span></div>",
            unsafe_allow_html=True,
        )
    st.markdown("</div>", unsafe_allow_html=True)


def _load_json_if_exists(path: str) -> Optional[Dict[str, Any]]:
    file_path = Path(path)
    if not file_path.exists():
        return None
    with file_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


st.markdown("<div class='title-text'>⚡ HARNESS-LM RAG Comparison & Profiling Dashboard</div>", unsafe_allow_html=True)
st.markdown(
    "<div class='subtitle-text'>Offline Edge RAG: INT8 ONNX Encoder + FAISS (HNSW/Flat) + BM25 Hybrid Search (RRF) + Cross-Encoder Re-Ranker + Phi-2 4-bit GGUF</div>",
    unsafe_allow_html=True,
)

student_variants = _discover_student_variants()
if not student_variants:
    st.error("No quantized ONNX student models found in `outputs/`. Run distillation or fine-tuning first.")
    st.stop()

with st.sidebar:
    st.header("Pipeline Controls")

    corpus_options = ["Demo Corpus (8 docs)"]
    if Path("data/medqa_raw/val.jsonl").exists():
        corpus_options.append("MedQA Clinical Passages (1,272 docs)")
    corpus_options.append("Custom Text Corpus")

    selected_corpus_label = st.selectbox("Knowledge Base Corpus", corpus_options, index=0)
    custom_text_input = ""
    if selected_corpus_label == "Custom Text Corpus":
        custom_text_input = st.text_area(
            "Paste documents (one passage per line):",
            value=(
                "Excess serotonin (serotonin syndrome) can cause agitation, tremor, diaphoresis, hyperreflexia, and hyperthermia.\n"
                "Selective serotonin reuptake inhibitors (SSRIs) increase synaptic serotonin by inhibiting SERT reuptake.\n"
                "Metformin is first-line therapy for type 2 diabetes and works by decreasing hepatic gluconeogenesis."
            ),
            height=140,
        )

    variant_label = st.selectbox("Student ONNX Model", list(student_variants.keys()), index=0)
    selected_variant = student_variants[variant_label]

    mode_label = st.selectbox(
        "Retrieval Mode",
        ["Hybrid (BM25 + FAISS RRF)", "FAISS Semantic Only", "BM25 Lexical Only"],
        index=0,
    )
    mode_map: Dict[str, RetrievalMode] = {
        "Hybrid (BM25 + FAISS RRF)": "hybrid",
        "FAISS Semantic Only": "semantic",
        "BM25 Lexical Only": "bm25",
    }
    retrieval_mode = mode_map[mode_label]

    index_type_label = st.radio("FAISS Index Type", ["hnsw", "flat"], horizontal=True, index=0)
    index_type: IndexType = "hnsw" if index_type_label == "hnsw" else "flat"

    top_k = st.slider("Top-K Retrieval Candidates", min_value=3, max_value=20, value=10)
    use_reranker = st.checkbox("Enable Cross-Encoder Re-Ranker", value=True)
    reranker_top_n = st.slider("Re-Ranked Context Passages", min_value=1, max_value=5, value=3, disabled=not use_reranker)
    min_confidence = st.slider("Min Semantic Confidence Threshold", min_value=0.0, max_value=0.80, value=0.40, step=0.05)
    abstain_low_conf = st.checkbox("Abstain on Low Retrieval Confidence", value=True)
    enable_teacher = st.checkbox(
        "Compare Teacher Model (BGE-Large 335M)",
        value=False,
        help="Optional: downloads BGE-Large 335M (~1.34 GB) on first enable to compare against the 22.9 MB INT8 student.",
    )

    if "rebuild_nonce" not in st.session_state:
        st.session_state.rebuild_nonce = 0
    if st.button("Rebuild Persisted FAISS Index"):
        st.session_state.rebuild_nonce += 1

if selected_corpus_label.startswith("Demo"):
    corpus_key = "demo"
    active_docs = DEMO_DOCUMENTS
elif selected_corpus_label.startswith("MedQA"):
    corpus_key = "medqa_qa"
    active_docs = load_medqa_passages("data/medqa_raw/val.jsonl")
else:
    corpus_key = "custom"
    active_docs = [line.strip() for line in custom_text_input.splitlines() if line.strip()]
    if not active_docs:
        active_docs = DEMO_DOCUMENTS

try:
    cross_encoder, llm = load_reranker_and_llm()
    student_tok, student_session, _ = load_student_runtime(
        selected_variant["onnx_path"], selected_variant["hf_dir"]
    )
    student_store, student_cached, student_idx_dir, student_build_ms = get_student_vector_store(
        corpus_key=corpus_key,
        documents=tuple(active_docs),
        variant_key=selected_variant["key"],
        onnx_path=selected_variant["onnx_path"],
        hf_dir=selected_variant["hf_dir"],
        index_type=index_type,
        rebuild_nonce=st.session_state.rebuild_nonce,
    )
    pipeline_ready = True
except Exception as exc:
    st.error(f"Error loading pipeline components: {exc}")
    pipeline_ready = False

with st.sidebar:
    st.divider()
    st.subheader("System & Vector Store Telemetry")
    if pipeline_ready:
        ram_mb = psutil.Process().memory_info().rss / 1e6 if psutil is not None else 0.0
        st.metric("Process RAM", f"{ram_mb:.0f} MB" if psutil else "N/A")
        st.metric("Indexed Vectors (ntotal)", f"{student_store.index.ntotal} ({student_store.dim}-d)")
        if student_idx_dir and (Path(student_idx_dir) / "index.faiss").exists():
            idx_kb = (Path(student_idx_dir) / "index.faiss").stat().st_size / 1024.0
            status_txt = "Loaded from disk cache" if student_cached else f"Built in {student_build_ms:.1f} ms"
            st.caption(f"FAISS Persistence: {status_txt} ({idx_kb:.1f} KB on disk)")
        else:
            st.caption(f"In-memory index built in {student_build_ms:.1f} ms")

tab_live, tab_metrics = st.tabs(["🔍 Live RAG & Retrieval Comparison", "📊 Benchmarks & Training Metrics"])

with tab_live:
    default_q = (
        "What are the symptoms and management of excess serotonin?"
        if corpus_key != "demo"
        else "How do we speed up and compress models for edge devices?"
    )
    query = st.text_input("Enter your RAG search query:", value=default_q)

    if pipeline_ready and query:
        col1, col2, col3 = st.columns(3)

        with col1:
            if enable_teacher:
                teacher_tok, teacher_model = load_teacher_model()
                teacher_store, _, _, _ = get_teacher_vector_store(
                    corpus_key=corpus_key,
                    documents=tuple(active_docs),
                    index_type=index_type,
                    rebuild_nonce=st.session_state.rebuild_nonce,
                )
                t0 = time.perf_counter()
                teacher_q_emb = (
                    None
                    if retrieval_mode == "bm25"
                    else encode_teacher_texts([query], teacher_tok, teacher_model)
                )
                teacher_results = teacher_store.search(
                    query_embedding=teacher_q_emb,
                    top_k=min(3, len(active_docs)),
                    query_text=query,
                    mode=retrieval_mode,
                )
                t_latency = (time.perf_counter() - t0) * 1000
                _render_retrieval_column(
                    "<h3 style='color: #FF8E53;'>🔍 Column 1: Teacher Model</h3>",
                    f"BAAI/bge-large-en-v1.5 (335M) | FAISS {index_type.upper()} | {retrieval_mode}",
                    t_latency,
                    slow_badge=True,
                    results=teacher_results,
                )
            else:
                st.markdown("<h3 style='color: #FF8E53;'>🔍 Column 1: Teacher Model</h3>", unsafe_allow_html=True)
                st.info("Enable 'Compare Teacher Model' in the sidebar to run the 335M BGE-Large baseline.")

        with col2:
            t0 = time.perf_counter()
            student_q_emb = (
                None
                if retrieval_mode == "bm25"
                else encode_onnx_texts([query], student_tok, student_session, max_length=256)
            )
            student_candidates = student_store.search(
                query_embedding=student_q_emb,
                top_k=min(top_k, len(active_docs)),
                query_text=query,
                mode=retrieval_mode,
            )
            retrieval_latency = (time.perf_counter() - t0) * 1000

            rerank_latency = 0.0
            display_student = student_candidates
            if use_reranker and student_candidates:
                t_r = time.perf_counter()
                pairs = [[query, item["text"]] for item in student_candidates]
                rerank_scores = cross_encoder.predict(pairs)
                ranked = []
                for item, r_score in zip(student_candidates, rerank_scores):
                    updated = dict(item)
                    updated["rerank_score"] = float(r_score)
                    ranked.append(updated)
                ranked.sort(key=lambda x: x["rerank_score"], reverse=True)
                display_student = ranked[:reranker_top_n]
                rerank_latency = (time.perf_counter() - t_r) * 1000
            else:
                display_student = student_candidates[:3]

            onnx_mb = Path(selected_variant["onnx_path"]).stat().st_size / 1e6
            _render_retrieval_column(
                "<h3 style='color: #FF4B4B;'>⚡ Column 2: Student + Hybrid/FAISS</h3>",
                f"{variant_label} ({onnx_mb:.1f} MB) | FAISS {index_type.upper()} | {retrieval_mode}"
                + (f" + Rerank ({rerank_latency:.1f} ms)" if use_reranker else ""),
                retrieval_latency,
                slow_badge=False,
                results=display_student,
            )

        with col3:
            st.markdown("<h3 style='color: #10B981;'>🤖 Column 3: Full Local RAG</h3>", unsafe_allow_html=True)
            st.caption("Retriever + FAISS/BM25 + Optional Cross-Encoder + Phi-2 2.7B (INT4 GGUF)")

            confidence = assess_retrieval_confidence(display_student, min_semantic_score=min_confidence)
            top_passages = [item["text"] for item in display_student]

            t0 = time.perf_counter()
            if not confidence["confident"] and abstain_low_conf:
                answer = (
                    "⚠️ Insufficient evidence in the indexed local corpus to answer this query reliably. "
                    "Try switching to the MedQA Clinical Passages or Custom Text Corpus in the sidebar."
                )
            else:
                context_str = "\n".join(f"- {p}" for p in top_passages)
                rule = (
                    "Answer the user's question accurately using only the context provided below."
                    if confidence["confident"]
                    else "If the context does not contain the answer, clearly state that the documents do not cover it."
                )
                prompt = (
                    f"Instruct: {rule}\n"
                    f"Context:\n{context_str}\n\n"
                    f"Question: {query}\n"
                    "Output:\n"
                )
                output = llm(
                    prompt,
                    max_tokens=180,
                    stop=["<|endoftext|>", "Instruct:", "\n\n"],
                    echo=False,
                )
                answer = output["choices"][0]["text"].strip()
            gen_latency = (time.perf_counter() - t0) * 1000
            total_latency = retrieval_latency + rerank_latency + gen_latency

            st.markdown(
                f"<div class='latency-badge'>Total Latency: {total_latency:.2f} ms</div>",
                unsafe_allow_html=True,
            )
            if not confidence["confident"]:
                st.warning(confidence["reason"])

            st.markdown("<div class='card'>", unsafe_allow_html=True)
            st.markdown("<strong>Context Passages Used:</strong>", unsafe_allow_html=True)
            for p in top_passages:
                st.markdown(
                    f"<div style='font-size: 0.84rem; color: #8A92A6; margin-bottom: 6px;'>• {p}</div>",
                    unsafe_allow_html=True,
                )
            st.markdown("<hr style='border-color: rgba(255,255,255,0.08);'>", unsafe_allow_html=True)
            st.markdown(
                f"<strong>Generated Answer:</strong><br><div style='margin-top: 6px;'>{answer}</div>",
                unsafe_allow_html=True,
            )
            st.markdown("</div>", unsafe_allow_html=True)

with tab_metrics:
    st.subheader("Artifact Footprint & Compression Summary")
    artifact_paths = [
        ("Student FP32 ONNX (Distilled)", "outputs/harness_lm/student_onnx/student_encoder.onnx"),
        ("Student INT8 ONNX (Distilled)", "outputs/harness_lm/student_onnx/student_encoder_quantized.onnx"),
        ("Student FP32 ONNX (MedQA Fine-Tuned)", "outputs/medqa_student.onnx"),
        ("Student INT8 ONNX (MedQA Fine-Tuned)", "outputs/medqa_student_quantized.onnx"),
        ("Phi-2 2.7B 4-bit GGUF", "models/phi-2.Q4_K_M.gguf"),
    ]
    artifact_rows = [
        {"Component": label, "Path": path, "Size (MB)": round(Path(path).stat().st_size / 1e6, 2)}
        for label, path in artifact_paths
        if Path(path).exists()
    ]
    if artifact_rows:
        st.dataframe(artifact_rows, use_container_width=True, hide_index=True)

    col_m1, col_m2 = st.columns(2)
    with col_m1:
        st.subheader("MedQA Fine-Tuning Metrics")
        medqa_ft_metrics = _load_json_if_exists("outputs/medqa_training_metrics.json")
        if medqa_ft_metrics:
            st.json(medqa_ft_metrics)
        else:
            st.info("Run `scripts/finetune_medqa.py` to populate `outputs/medqa_training_metrics.json`.")

        distill_metrics = _load_json_if_exists("outputs/harness_lm/training_metrics.json")
        if distill_metrics:
            st.subheader("Distillation Metrics")
            st.json(distill_metrics)

    with col_m2:
        st.subheader("MedQA End-to-End RAG Evaluation")
        medqa_eval = _load_json_if_exists("results/medqa_top10_eval.json")
        if medqa_eval:
            st.json(medqa_eval)

        if Path("outputs/medqa_training_plot.png").exists():
            st.subheader("MedQA Training Curve")
            st.image("outputs/medqa_training_plot.png", use_container_width=True)
