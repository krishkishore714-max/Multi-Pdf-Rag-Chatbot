"""Streamlit-based RAG Chatbot application.

This is the main UI file that users interact with.
It handles PDF uploads, model selection, and the chat interface.
"""

import streamlit as st
import os
import hashlib
import tempfile
import time
from pathlib import Path
from dotenv import load_dotenv

from document_processor import DocumentProcessor
from vector_store import VectorStore
from rag_chain import RAGChain
from ollama_utils import check_ollama_running, get_ollama_models, get_ollama_models_detailed
from config import DEFAULT_LLM_MODEL, DEFAULT_TEMPERATURE, DEFAULT_TOP_K, CHROMA_PERSIST_DIR

# Load environment variables from .env file
load_dotenv()


# --- Page Config ---
st.set_page_config(page_title="RAG Chatbot v2", page_icon="🤖", layout="wide")

# --- Premium Dark Theme ---
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

/* ===== GLOBAL ===== */
 html, body, .stApp { font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; }
.stApp { background: linear-gradient(160deg, #0a0a1a 0%, #1a1035 40%, #0d1b2a 100%); }
[data-testid="stHeader"] { background: transparent !important; }
footer { visibility: hidden; }

/* ===== SIDEBAR ===== */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, rgba(13, 10, 35, 0.97), rgba(15, 20, 45, 0.99)) !important;
    border-right: 1px solid rgba(124, 77, 255, 0.12) !important;
}
[data-testid="stSidebar"] [data-testid="stMarkdown"] { color: #d0c8e8; }

/* ===== CHAT MESSAGES ===== */
[data-testid="stChatMessage"] {
    border-radius: 16px !important; padding: 1rem 1.5rem !important;
    margin-bottom: 0.75rem !important;
    border: 1px solid rgba(255,255,255,0.05) !important;
    animation: msgFadeIn 0.4s ease-out;
}
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
    background: linear-gradient(135deg, rgba(255,255,255,0.04), rgba(255,255,255,0.01)) !important;
    border-left: 3px solid rgba(196,181,253,0.5) !important;
}
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"]) {
    background: linear-gradient(135deg, rgba(139,92,246,0.08), rgba(99,102,241,0.03)) !important;
    border-left: 3px solid rgba(139,92,246,0.8) !important;
}
[data-testid="stChatMessage"] [data-testid="stCaption"] {
    color: rgba(196,181,253,0.45) !important; font-size: 0.73rem !important;
}

/* ===== CHAT INPUT ===== */
[data-testid="stChatInput"] textarea {
    background: rgba(255,255,255,0.03) !important;
    border: 1px solid rgba(124,77,255,0.2) !important;
    border-radius: 14px !important; color: #e8e0f0 !important;
    transition: all 0.3s ease !important;
}
[data-testid="stChatInput"] textarea:focus {
    border-color: rgba(139,92,246,0.5) !important;
    box-shadow: 0 0 20px rgba(139,92,246,0.1) !important;
}

/* ===== STATUS COMPONENT ===== */
[data-testid="stStatus"] {
    background: rgba(139,92,246,0.06) !important;
    border: 1px solid rgba(139,92,246,0.15) !important;
    border-radius: 12px !important;
}

/* ===== FILE UPLOADER ===== */
[data-testid="stFileUploader"] section {
    border: 2px dashed rgba(139,92,246,0.2) !important;
    border-radius: 16px !important; transition: all 0.3s ease;
}
[data-testid="stFileUploader"] section:hover {
    border-color: rgba(139,92,246,0.4) !important;
    background: rgba(139,92,246,0.03) !important;
}

/* ===== BUTTONS ===== */
.stButton > button {
    background: linear-gradient(135deg, #7c3aed, #6366f1) !important;
    color: white !important; border: none !important;
    border-radius: 12px !important; font-weight: 600 !important;
    transition: all 0.3s ease !important;
}
.stButton > button:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 8px 25px rgba(124,58,237,0.3) !important;
}

/* ===== SCROLLBAR ===== */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: rgba(0,0,0,0.1); }
::-webkit-scrollbar-thumb { background: rgba(139,92,246,0.3); border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: rgba(139,92,246,0.5); }

/* ===== MISC ===== */
hr { border-color: rgba(139,92,246,0.1) !important; }
.stAlert {
    background: rgba(99,102,241,0.08) !important;
    border: 1px solid rgba(99,102,241,0.18) !important;
    border-radius: 12px !important;
}
[data-testid="stToggle"] label span { color: #c4b5fd !important; }

/* ===== ANIMATIONS ===== */
@keyframes msgFadeIn {
    from { opacity: 0; transform: translateY(8px); }
    to   { opacity: 1; transform: translateY(0); }
}
@keyframes gradShift {
    0%   { background-position: 0% 50%; }
    50%  { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}
@keyframes pulse {
    0%, 100% { opacity: 0.5; }
    50%      { opacity: 1; }
}
@keyframes float {
    0%, 100% { transform: translateY(0); }
    50%      { transform: translateY(-3px); }
}

/* ===== CUSTOM CLASSES ===== */
.hero-title {
    font-size: 2.5rem; font-weight: 800; line-height: 1.2; margin-bottom: 0;
    background: linear-gradient(135deg, #c084fc, #818cf8, #67e8f9);
    background-size: 200% 200%;
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    background-clip: text; animation: gradShift 4s ease infinite;
}
.hero-sub {
    color: rgba(196,181,253,0.55); font-size: 0.92rem;
    font-weight: 400; margin-top: 4px; letter-spacing: 0.3px;
}
.sidebar-brand { text-align: center; padding: 0.8rem 0; }
.sidebar-brand-icon { font-size: 2.2rem; margin-bottom: 2px; animation: float 3s ease-in-out infinite; }
.sidebar-brand-name { font-weight: 700; color: #c4b5fd; font-size: 1.1rem; }
.status-pill {
    display: inline-flex; align-items: center; gap: 6px;
    padding: 4px 14px; border-radius: 20px;
    font-size: 0.7rem; font-weight: 600; letter-spacing: 0.3px;
    margin-top: 8px;
    background: rgba(52,211,153,0.1); color: #34d399;
    border: 1px solid rgba(52,211,153,0.2);
}
.status-dot {
    width: 7px; height: 7px; border-radius: 50%;
    background: #34d399; animation: pulse 2s ease-in-out infinite;
}
.section-lbl {
    font-size: 0.68rem; font-weight: 700; color: rgba(196,181,253,0.4);
    text-transform: uppercase; letter-spacing: 1.5px; margin: 0.6rem 0 0.4rem 0;
}
.metric-row { display: flex; gap: 10px; margin: 0.8rem 0 0.5rem 0; }
.metric-card {
    flex: 1; background: rgba(255,255,255,0.025);
    border: 1px solid rgba(255,255,255,0.05);
    border-radius: 12px; padding: 14px 8px; text-align: center;
    transition: all 0.2s ease;
}
.metric-card:hover {
    background: rgba(255,255,255,0.04);
    border-color: rgba(139,92,246,0.2);
    transform: translateY(-2px);
}
.metric-val {
    font-size: 1.25rem; font-weight: 700;
    background: linear-gradient(135deg, #c084fc, #818cf8);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    background-clip: text;
}
.metric-lbl {
    font-size: 0.6rem; color: rgba(196,181,253,0.35);
    margin-top: 3px; text-transform: uppercase; letter-spacing: 0.8px;
}
.doc-card {
    background: linear-gradient(135deg, rgba(99,102,241,0.07), rgba(139,92,246,0.03));
    border: 1px solid rgba(139,92,246,0.1);
    border-radius: 12px; padding: 10px 16px; margin-bottom: 6px;
    display: flex; align-items: center; gap: 10px;
    transition: all 0.25s ease;
}
.doc-card:hover {
    background: linear-gradient(135deg, rgba(99,102,241,0.12), rgba(139,92,246,0.07));
    border-color: rgba(139,92,246,0.25); transform: translateX(4px);
}
.doc-name { font-weight: 600; color: #e0d8f0; font-size: 0.84rem; }
.doc-size { color: rgba(196,181,253,0.35); font-size: 0.7rem; margin-left: auto; }
.info-banner {
    background: linear-gradient(135deg, rgba(99,102,241,0.08), rgba(139,92,246,0.04));
    border: 1px solid rgba(139,92,246,0.15); border-radius: 14px;
    padding: 20px 24px; color: #c4b5fd;
    display: flex; align-items: center; gap: 12px; font-size: 0.88rem;
}
.chat-sep {
    height: 1px; border: none; margin: 1.2rem 0;
    background: linear-gradient(90deg, transparent, rgba(139,92,246,0.2), transparent);
}
.sidebar-footer {
    text-align: center; padding: 0.5rem 0;
    color: rgba(196,181,253,0.25); font-size: 0.65rem; letter-spacing: 0.3px;
}
</style>
""", unsafe_allow_html=True)

# --- Animated Header ---
st.markdown("""
<div style="padding: 0.3rem 0 0.2rem 0;">
    <div class="hero-title">🤖 Multi-PDF RAG Chatbot</div>
    <div class="hero-sub">Powered by Local Ollama · Intelligent Document Analysis with Reranking & Web Search</div>
</div>
""", unsafe_allow_html=True)

# --- Ollama Health Check ---
if not check_ollama_running():
    st.error("⚠️ Ollama is not running! Please start it with `ollama serve` in your terminal.")
    st.stop()

# --- Sidebar: Settings & Toggles ---
with st.sidebar:
    # Branding
    st.markdown("""
    <div class="sidebar-brand">
        <div class="sidebar-brand-icon">🦙</div>
        <div class="sidebar-brand-name">Ollama RAG</div>
        <div class="status-pill">
            <div class="status-dot"></div>
            Connected
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    # Pipeline controls
    st.markdown('<div class="section-lbl">⚡ Pipeline Controls</div>', unsafe_allow_html=True)
    enable_reranking = st.toggle("🎯 Enable Reranking", value=False, help="Uses local CPU-optimized FlashRank to re-order and select the most relevant retrieved chunks")
    enable_web_search = st.toggle("🌐 Enable Web Search", value=False, help="Uses DuckDuckGo Search alongside local PDFs to augment results")

    st.divider()

    # Model configuration
    st.markdown('<div class="section-lbl">🤖 Model Configuration</div>', unsafe_allow_html=True)
    available_models = get_ollama_models()
    model_details = get_ollama_models_detailed()

    if not available_models:
        st.warning("No chat models found! Only embedding models are installed.")
        available_models = [DEFAULT_LLM_MODEL]

    default_index = available_models.index(DEFAULT_LLM_MODEL) if DEFAULT_LLM_MODEL in available_models else 0
    selected_model = st.selectbox("🤖 Select LLM", available_models, index=default_index)
    temperature = st.slider("🌡️ Temperature", 0.0, 1.0, DEFAULT_TEMPERATURE, 0.1)

    st.divider()

    # Retrieval settings
    st.markdown('<div class="section-lbl">📊 Retrieval Settings</div>', unsafe_allow_html=True)
    if enable_reranking:
        top_k = st.slider("Initial Chunks (k)", 5, 30, 10, help="Number of candidate chunks fetched initially from the vector store")
        rerank_top_n = st.slider("Final Chunks (top_n)", 1, 10, 3, help="Number of highest scoring chunks sent to the LLM after reranking")
    else:
        top_k = st.slider("Retrieved Chunks (k)", 1, 10, DEFAULT_TOP_K, help="Number of chunks sent directly to the LLM")
        rerank_top_n = 3

    # Available models
    if model_details:
        st.divider()
        st.markdown('<div class="section-lbl">📋 Installed Models</div>', unsafe_allow_html=True)
        for m in model_details:
            icon = "✅" if m["name"] == selected_model else "⚪"
            st.caption(f"{icon} **{m['name']}** — {m['size']}")

    st.divider()
    st.markdown("""
    <div class="sidebar-footer">
        Built with Ollama 🦙 · LangChain 🦜 · ChromaDB · FlashRank
    </div>
    """, unsafe_allow_html=True)


# --- Caching: Initialize unified chatbot for the current active files ---
@st.cache_resource
def initialize_chatbot(file_paths, combined_hash, model, temp, k, web_search_on, reranking_on, rerank_top_n):
    if not file_paths:
        rag = RAGChain(
            model=model, 
            temperature=temp, 
            k=k, 
            enable_web_search=web_search_on,
            enable_reranking=reranking_on,
            rerank_top_n=rerank_top_n
        )
        rag.build(None)
        return rag

    # Unique directory name based on combination of active file hashes
    db_path = Path(CHROMA_PERSIST_DIR) / f"session_{combined_hash}"
    
    vs = VectorStore(persist_dir=db_path)

    # If the collection folder does not exist, or is empty, we must build it
    if not db_path.exists() or not list(db_path.glob("**/*")):
        # Start fresh collection
        vectordb = vs.load_existing_vectorstore()
        for fpath in file_paths:
            processor = DocumentProcessor(fpath)
            processed_documents = processor.process_pdf()
            vs.add_documents_batched(processed_documents)
        vectordb = vs.vectorstore
    else:
        # Reuse existing database
        vectordb = vs.load_existing_vectorstore()

    rag = RAGChain(
        model=model, 
        temperature=temp, 
        k=k, 
        enable_web_search=web_search_on,
        enable_reranking=reranking_on,
        rerank_top_n=rerank_top_n
    )
    rag.build(vectordb)
    return rag


# --- File Upload (Multi-file enabled) ---
uploaded_files = st.file_uploader(
    "📄 Upload one or more PDF documents", 
    type=["pdf"], 
    accept_multiple_files=True
)

file_hashes = []
temp_paths = []

if uploaded_files:
    # 1. Compute combined hash of all uploaded documents
    # Save files to temp directory & compute individual/combined hashes
    for idx, file in enumerate(uploaded_files):
        fbytes = file.getvalue()
        fhash = hashlib.sha256(fbytes).hexdigest()
        file_hashes.append(fhash)

        # Use a single shared temp folder instead of creating a new one every time
        temp_dir = os.path.join(tempfile.gettempdir(), "rag_chatbot_uploads")
        os.makedirs(temp_dir, exist_ok=True)
        temp_path = os.path.join(temp_dir, f"{fhash}_{file.name}")
        if not os.path.exists(temp_path):
            with open(temp_path, "wb") as f:
                f.write(file.getbuffer())
        temp_paths.append(temp_path)

# Sort hashes to ensure order independence in cache lookup
combined_hash = hashlib.sha256("".join(sorted(file_hashes)).encode()).hexdigest() if file_hashes else "no_pdf_mode"
cache_key = f"{combined_hash}_{selected_model}_{temperature}_{top_k}_{enable_web_search}_{enable_reranking}_{rerank_top_n}"

with st.spinner("Processing documents & building chatbot pipeline..."):
    qa_chain = initialize_chatbot(
        temp_paths, 
        combined_hash, 
        selected_model, 
        temperature, 
        top_k, 
        enable_web_search,
        enable_reranking,
        rerank_top_n
    )

# Reset chat history if active file combination or model/search toggles change
if "cache_key" not in st.session_state or st.session_state.cache_key != cache_key:
    st.session_state.messages = []
    st.session_state.cache_key = cache_key

if "messages" not in st.session_state:
    st.session_state.messages = []

# Display list of active documents or notify pure chat mode
if uploaded_files:
    # Dashboard metrics row
    doc_count = len(uploaded_files)
    total_kb = sum(f.size for f in uploaded_files) / 1024
    total_str = f"{total_kb:.0f} KB" if total_kb < 1024 else f"{total_kb / 1024:.1f} MB"
    rr_status = "ON" if enable_reranking else "OFF"
    ws_status = "ON" if enable_web_search else "OFF"
    st.markdown(f"""
    <div class="metric-row">
        <div class="metric-card">
            <div class="metric-val">{doc_count}</div>
            <div class="metric-lbl">Documents</div>
        </div>
        <div class="metric-card">
            <div class="metric-val">{total_str}</div>
            <div class="metric-lbl">Total Size</div>
        </div>
        <div class="metric-card">
            <div class="metric-val">{rr_status}</div>
            <div class="metric-lbl">Reranking</div>
        </div>
        <div class="metric-card">
            <div class="metric-val">{ws_status}</div>
            <div class="metric-lbl">Web Search</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Document cards
    st.markdown('<div class="section-lbl">📚 Active Documents</div>', unsafe_allow_html=True)
    for f in uploaded_files:
        sz = f"{f.size / 1024:.1f} KB" if f.size < 1024 * 1024 else f"{f.size / (1024*1024):.1f} MB"
        st.markdown(f"""
        <div class="doc-card">
            <span style="font-size: 1.2rem;">📄</span>
            <span class="doc-name">{f.name}</span>
            <span class="doc-size">{sz}</span>
        </div>
        """, unsafe_allow_html=True)
else:
    st.markdown("""
    <div class="info-banner">
        <span style="font-size: 1.5rem;">💡</span>
        <span>Upload PDF documents to start analyzing, or chat directly using the model's knowledge and web search.</span>
    </div>
    """, unsafe_allow_html=True)

st.markdown('<div class="chat-sep"></div>', unsafe_allow_html=True)

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        # Show timing metadata for assistant messages
        if msg["role"] == "assistant" and "metadata" in msg:
            meta = msg["metadata"]
            retrieval_ms = sum(s["time_ms"] for s in meta.get("steps", []))
            st.caption(
                f"⏱️ **{meta['total_time']:.1f}s total** "
                f"(retrieval: {retrieval_ms / 1000:.1f}s · "
                f"generation: {meta['generation_time']:.1f}s) · "
                f"Model: `{meta['model']}`"
            )

# Chat input with streaming response and timing
if prompt := st.chat_input("Ask a question..."):
    # Format chat history (excluding the new prompt)
    formatted_history = [(msg["role"], msg["content"]) for msg in st.session_state.messages]

    st.chat_message("user").markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("assistant"):
        total_start = time.time()

        # Phase 1: Show "thinking" steps with live status indicator
        with st.status("🧠 Thinking...", expanded=True) as status:
            context_dict, thinking_meta = qa_chain.prepare_context(
                prompt, chat_history=formatted_history
            )
            for step in thinking_meta["steps"]:
                st.write(f"{step['name']} — `{step['time_ms']}ms`")
                if step.get("detail"):
                    st.caption(step["detail"])

            retrieval_ms = sum(s["time_ms"] for s in thinking_meta["steps"])
            status.update(
                label=f"✅ Context ready ({retrieval_ms}ms) — generating response...",
                state="complete",
                expanded=False
            )

        # Phase 2: Stream the LLM response
        generation_start = time.time()
        response = st.write_stream(qa_chain.stream_response(context_dict))
        generation_time = time.time() - generation_start

        total_time = time.time() - total_start

        # Show timing summary below the response
        st.caption(
            f"⏱️ **{total_time:.1f}s total** "
            f"(retrieval: {retrieval_ms / 1000:.1f}s · "
            f"generation: {generation_time:.1f}s) · "
            f"Model: `{selected_model}`"
        )

    # Store response with metadata so timing persists on page re-render
    st.session_state.messages.append({
        "role": "assistant",
        "content": response,
        "metadata": {
            "total_time": total_time,
            "generation_time": generation_time,
            "steps": thinking_meta["steps"],
            "model": selected_model
        }
    })
