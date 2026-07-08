import time
import torch
import numpy as np

# PyTorch Compatibility Layer (MUST be run before importing transformers)
if not hasattr(torch, "float8_e8m0fnu"):
    torch.float8_e8m0fnu = getattr(torch, "float8_e4m3fn", torch.float16)

import streamlit as st
from transformers import AutoModel, AutoTokenizer
import onnxruntime as ort
from llama_cpp import Llama

# App Config
st.set_page_config(
    page_title="HARNESS-LM RAG Dashboard",
    page_icon="⚡",
    layout="wide"
)

# Custom Styling (Dark theme with sleek glassmorphism metrics)
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    .main {
        background-color: #0E1117;
    }
    
    .title-text {
        font-size: 2.8rem;
        font-weight: 700;
        background: linear-gradient(90deg, #FF4B4B, #FF8E53);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    
    .subtitle-text {
        font-size: 1.1rem;
        color: #8A92A6;
        margin-bottom: 2.5rem;
    }
    
    .card {
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-radius: 12px;
        padding: 1.5rem;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.2);
        margin-bottom: 1rem;
        transition: transform 0.2s ease, border 0.2s ease;
    }
    
    .card:hover {
        transform: translateY(-2px);
        border: 1px solid rgba(255, 75, 75, 0.2);
    }
    
    .latency-badge {
        font-size: 0.95rem;
        font-weight: 600;
        color: #10B981;
        background: rgba(16, 185, 129, 0.1);
        padding: 0.25rem 0.6rem;
        border-radius: 6px;
        display: inline-block;
        margin-bottom: 1rem;
    }
    
    .latency-badge-slow {
        color: #EF4444;
        background: rgba(239, 68, 68, 0.1);
    }
    
    .result-item {
        border-left: 3px solid #FF4B4B;
        padding-left: 10px;
        margin-bottom: 12px;
        font-size: 0.95rem;
    }
    
    .score-text {
        font-size: 0.8rem;
        color: #8A92A6;
    }
</style>
""", unsafe_allow_html=True)

# Document Corpus
DOCUMENTS = [
    "Vector search and dense retrieval use neural representations to locate relevant materials.",
    "Contrastive learning matches positive examples together while pushing negative examples away.",
    "ONNX models are optimized for edge devices and mobile phones, maximizing inference speed.",
    "Dynamic quantization converts weights to INT8 to save model size and memory usage.",
    "MS MARCO is a passage retrieval dataset based on real queries from Microsoft Bing search.",
    "Cooking recipes usually involve fresh ingredients, cooking times, and step-by-step instructions.",
    "Organic farming avoids synthetic fertilizers and pesticides to grow crops naturally.",
    "Artificial intelligence is transforming industries through automated reasoning and deep neural nets.",
]

# Cache Resource Loading
@st.cache_resource
def load_models():
    # 1. Load BGE Teacher
    teacher_tokenizer = AutoTokenizer.from_pretrained("BAAI/bge-large-en-v1.5")
    teacher_model = AutoModel.from_pretrained("BAAI/bge-large-en-v1.5").eval()
    
    # 2. Load Student
    student_tokenizer = AutoTokenizer.from_pretrained("outputs/harness_lm/student_hf")
    student_session = ort.InferenceSession("outputs/harness_lm/student_onnx/student_encoder_quantized.onnx")
    
    # 3. Load Phi-2 GGUF
    llm = Llama(
        model_path="models/phi-2.Q4_K_M.gguf",
        n_ctx=2048,
        n_threads=6,
        temperature=0.7
    )
    
    return {
        "teacher_tok": teacher_tokenizer,
        "teacher_model": teacher_model,
        "student_tok": student_tokenizer,
        "student_session": student_session,
        "llm": llm
    }

# Load Models
try:
    models = load_models()
    models_loaded = True
except Exception as e:
    st.error(f"Error loading models. Please verify that the model has finished downloading. Details: {e}")
    models_loaded = False

# Embed Corpus (Teacher & Student)
if models_loaded:
    @st.cache_data
    def embed_corpus():
        # Teacher encoding
        teacher_tok = models["teacher_tok"]
        teacher_model = models["teacher_model"]
        encoded = teacher_tok(DOCUMENTS, padding=True, truncation=True, max_length=128, return_tensors="pt")
        with torch.no_grad():
            outputs = teacher_model(**encoded)
            mask = encoded["attention_mask"].unsqueeze(-1).type_as(outputs.last_hidden_state)
            summed = (outputs.last_hidden_state * mask).sum(dim=1)
            counts = mask.sum(dim=1).clamp(min=1.0)
            teacher_embeddings = torch.nn.functional.normalize(summed / counts, p=2, dim=1).numpy()
            
        # Student encoding
        student_tok = models["student_tok"]
        student_session = models["student_session"]
        encoded_st = student_tok(DOCUMENTS, padding=True, truncation=True, max_length=128, return_tensors="np")
        inputs = {
            "input_ids": encoded_st["input_ids"],
            "attention_mask": encoded_st["attention_mask"]
        }
        student_embeddings = student_session.run(["embeddings"], inputs)[0]
        
        return teacher_embeddings, student_embeddings

    teacher_docs, student_docs = embed_corpus()

# App Header
st.markdown("<div class='title-text'>⚡ HARNESS-LM RAG Comparison Dashboard</div>", unsafe_allow_html=True)
st.markdown("<div class='subtitle-text'>Compare standard Teacher model retrieval with our distilled, INT8 quantized Student ONNX encoder and a local TinyLlama-based RAG pipeline.</div>", unsafe_allow_html=True)

# Search Input
query = st.text_input("Enter your RAG search query:", value="How can we accelerate inference for mobile models?")

if models_loaded and query:
    # --- Column Layout ---
    col1, col2, col3 = st.columns(3)
    
    # --- 1. Teacher Retrieval ---
    with col1:
        st.markdown("<h3 style='color: #FF8E53;'>🔍 Column 1: Teacher Model</h3>", unsafe_allow_html=True)
        st.caption("Model: BAAI/bge-large-en-v1.5 (335M params, FP32)")
        
        t0 = time.perf_counter()
        teacher_tok = models["teacher_tok"]
        teacher_model = models["teacher_model"]
        encoded_q = teacher_tok([query], padding=True, truncation=True, max_length=128, return_tensors="pt")
        with torch.no_grad():
            outputs_q = teacher_model(**encoded_q)
            mask_q = encoded_q["attention_mask"].unsqueeze(-1).type_as(outputs_q.last_hidden_state)
            summed_q = (outputs_q.last_hidden_state * mask_q).sum(dim=1)
            counts_q = mask_q.sum(dim=1).clamp(min=1.0)
            teacher_q_emb = torch.nn.functional.normalize(summed_q / counts_q, p=2, dim=1).numpy()
        
        similarities = teacher_q_emb @ teacher_docs.T
        scores = similarities[0]
        indices = np.argsort(scores)[::-1]
        t_latency = (time.perf_counter() - t0) * 1000
        
        st.markdown(f"<div class='latency-badge latency-badge-slow'>Latency: {t_latency:.2f} ms</div>", unsafe_allow_html=True)
        
        st.markdown("<div class='card'>", unsafe_allow_html=True)
        for rank, idx in enumerate(indices[:3], 1):
            st.markdown(f"<div class='result-item'>{DOCUMENTS[idx]}<br><span class='score-text'>Rank {rank} | Score: {scores[idx]:.4f}</span></div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)
        
    # --- 2. Student Retrieval ---
    with col2:
        st.markdown("<h3 style='color: #FF4B4B;'>⚡ Column 2: Distilled Student</h3>", unsafe_allow_html=True)
        st.caption("Model: MiniLM-L6 (ONNX Quantized INT8, 22.8MB)")
        
        t0 = time.perf_counter()
        student_tok = models["student_tok"]
        student_session = models["student_session"]
        encoded_st_q = student_tok([query], padding=True, truncation=True, max_length=128, return_tensors="np")
        inputs_st = {
            "input_ids": encoded_st_q["input_ids"],
            "attention_mask": encoded_st_q["attention_mask"]
        }
        student_q_emb = student_session.run(["embeddings"], inputs_st)[0]
        
        similarities_st = student_q_emb @ student_docs.T
        scores_st = similarities_st[0]
        indices_st = np.argsort(scores_st)[::-1]
        st_latency = (time.perf_counter() - t0) * 1000
        
        st.markdown(f"<div class='latency-badge'>Latency: {st_latency:.2f} ms</div>", unsafe_allow_html=True)
        
        st.markdown("<div class='card'>", unsafe_allow_html=True)
        for rank, idx in enumerate(indices_st[:3], 1):
            st.markdown(f"<div class='result-item'>{DOCUMENTS[idx]}<br><span class='score-text'>Rank {rank} | Score: {scores_st[idx]:.4f}</span></div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)
        
    # --- 3. Full Local RAG ---
    with col3:
        st.markdown("<h3 style='color: #10B981;'>🤖 Column 3: Full Local RAG</h3>", unsafe_allow_html=True)
        st.caption("Retriever: Student ONNX + Generator: Phi-2 2.7B (INT4 GGUF)")
        
        # 1. Retrieve Context Passages (Top-2)
        top_passages = [DOCUMENTS[idx] for idx in indices_st[:2]]
        context_str = "\n".join(f"- {p}" for p in top_passages)
        
        prompt = (
            f"Instruct: Answer the user's question accurately using only the context provided below.\n"
            f"Context:\n{context_str}\n\n"
            f"Question: {query}\n"
            f"Output:\n"
        )
        
        # 2. Run Generation
        t0 = time.perf_counter()
        llm = models["llm"]
        output = llm(
            prompt,
            max_tokens=150,
            stop=["<|endoftext|>", "Instruct:", "\n\n"],
            echo=False
        )
        answer = output["choices"][0]["text"].strip()
        rag_latency = (time.perf_counter() - t0) * 1000
        
        st.markdown(f"<div class='latency-badge'>Total Latency: {st_latency + rag_latency:.2f} ms</div>", unsafe_allow_html=True)
        
        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.markdown("<strong>Retrieved Context Passages:</strong>", unsafe_allow_html=True)
        for p in top_passages:
            st.markdown(f"<div style='font-size: 0.85rem; color: #8A92A6; margin-bottom: 5px;'>• {p}</div>", unsafe_allow_html=True)
        st.markdown("<hr style='border-color: rgba(255,255,255,0.05);'>", unsafe_allow_html=True)
        st.markdown(f"<strong>Generated Answer:</strong><br><div style='margin-top: 5px;'>{answer}</div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)
