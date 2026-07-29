"""Streamlit-based RAG Chatbot application powered by Groq API & SentenceTransformers.

Cloud-Deployable Track (Streamlit Community Cloud / HuggingFace / Render).
"""

import streamlit as st
import os
import hashlib
import tempfile
import time
from pathlib import Path
from dotenv import load_dotenv

from document_processor import DocumentProcessor
from groq_vector_store import GroqVectorStore
from groq_rag_chain import GroqRAGChain, SUPPORTED_GROQ_MODELS, DEFAULT_GROQ_MODEL

# Load environment variables
load_dotenv()

# --- Page Config ---
st.set_page_config(page_title="RAG Chatbot (Groq Cloud)", page_icon="⚡", layout="wide")

# --- Custom Dark Styling ---
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

html, body, .stApp { font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; }
.stApp { background: linear-gradient(160deg, #090a16 0%, #120e2e 40%, #0a1726 100%); }
[data-testid="stHeader"] { background: transparent !important; }
footer { visibility: hidden; }

/* ===== SIDEBAR ===== */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, rgba(11, 9, 30, 0.97), rgba(13, 18, 40, 0.99)) !important;
    border-right: 1px solid rgba(139, 92, 246, 0.15) !important;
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

/* ===== INPUTS & BUTTONS ===== */
[data-testid="stChatInput"] textarea {
    background: rgba(255,255,255,0.03) !important;
    border: 1px solid rgba(124,77,255,0.2) !important;
    border-radius: 14px !important; color: #e8e0f0 !important;
}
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

/* ===== CUSTOM CLASSES ===== */
.hero-title {
    font-size: 2.5rem; font-weight: 800; line-height: 1.2; margin-bottom: 0;
    background: linear-gradient(135deg, #f472b6, #c084fc, #60a5fa);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
}
.hero-sub {
    color: rgba(196,181,253,0.65); font-size: 0.92rem; font-weight: 400; margin-top: 4px;
}
.sidebar-brand { text-align: center; padding: 0.8rem 0; }
.sidebar-brand-icon { font-size: 2.2rem; margin-bottom: 2px; }
.sidebar-brand-name { font-weight: 700; color: #c4b5fd; font-size: 1.1rem; }
.status-pill-green {
    display: inline-flex; align-items: center; gap: 6px;
    padding: 4px 14px; border-radius: 20px; font-size: 0.7rem; font-weight: 600;
    background: rgba(52,211,153,0.1); color: #34d399; border: 1px solid rgba(52,211,153,0.2);
}
.status-pill-yellow {
    display: inline-flex; align-items: center; gap: 6px;
    padding: 4px 14px; border-radius: 20px; font-size: 0.7rem; font-weight: 600;
    background: rgba(251,191,36,0.1); color: #fbbf24; border: 1px solid rgba(251,191,36,0.2);
}
.section-lbl {
    font-size: 0.68rem; font-weight: 700; color: rgba(196,181,253,0.4);
    text-transform: uppercase; letter-spacing: 1.5px; margin: 0.6rem 0 0.4rem 0;
}
.metric-row { display: flex; gap: 10px; margin: 0.8rem 0 0.5rem 0; }
.metric-card {
    flex: 1; background: rgba(255,255,255,0.025); border: 1px solid rgba(255,255,255,0.05);
    border-radius: 12px; padding: 12px 8px; text-align: center;
}
.metric-val {
    font-size: 1.2rem; font-weight: 700;
    background: linear-gradient(135deg, #c084fc, #818cf8);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
}
.metric-lbl { font-size: 0.6rem; color: rgba(196,181,253,0.35); margin-top: 3px; }
.doc-card {
    background: linear-gradient(135deg, rgba(99,102,241,0.07), rgba(139,92,246,0.03));
    border: 1px solid rgba(139,92,246,0.1); border-radius: 12px; padding: 10px 16px; margin-bottom: 6px;
    display: flex; align-items: center; gap: 10px;
}
.doc-name { font-weight: 600; color: #e0d8f0; font-size: 0.84rem; }
.doc-size { color: rgba(196,181,253,0.35); font-size: 0.7rem; margin-left: auto; }
</style>
""", unsafe_allow_html=True)

# --- Header ---
st.markdown("""
<div style="padding: 0.3rem 0 0.2rem 0;">
    <div class="hero-title">⚡ Groq RAG Cloud Chatbot</div>
    <div class="hero-sub">Ultra-Fast Online Document Analysis with Groq Cloud API & SentenceTransformers</div>
</div>
""", unsafe_allow_html=True)

# --- API Key Management ---
# Priority: session_state (saved) > .env > st.secrets > manual input
if "saved_groq_key" not in st.session_state:
    st.session_state.saved_groq_key = ""

# Load default key from environment or secrets
default_api_key = os.getenv("GROQ_API_KEY", "")
if not default_api_key:
    try:
        if "GROQ_API_KEY" in st.secrets:
            default_api_key = st.secrets["GROQ_API_KEY"]
    except Exception:
        pass

# If we have a saved key in session, use that; otherwise use default
if st.session_state.saved_groq_key:
    active_key = st.session_state.saved_groq_key
elif default_api_key:
    active_key = default_api_key
    st.session_state.saved_groq_key = default_api_key
else:
    active_key = ""

# --- Sidebar Configuration ---
with st.sidebar:
    st.markdown("""
    <div class="sidebar-brand">
        <div class="sidebar-brand-icon">⚡</div>
        <div class="sidebar-brand-name">Groq Cloud RAG</div>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    # API Key Section
    st.markdown('<div class="section-lbl">🔑 API Authentication</div>', unsafe_allow_html=True)

    if active_key:
        # Show masked key and status
        masked = active_key[:8] + "•" * 20 + active_key[-4:]
        st.markdown(f'<div class="status-pill-green">🟢 Key Active: <code>{masked}</code></div>', unsafe_allow_html=True)

        # Toggle to change key
        want_change = st.toggle("🔄 Change API Key", value=False)
        if want_change:
            new_key = st.text_input(
                "Enter new Groq API Key",
                type="password",
                placeholder="gsk_...",
                help="Get your free key at https://console.groq.com"
            )
            if new_key:
                if st.button("💾 Save & Use New Key", use_container_width=True):
                    st.session_state.saved_groq_key = new_key
                    active_key = new_key
                    st.rerun()
    else:
        # No key at all — must enter one
        st.markdown('<div class="status-pill-yellow">🟡 Groq Key Required</div>', unsafe_allow_html=True)
        new_key = st.text_input(
            "Groq API Key",
            type="password",
            placeholder="gsk_...",
            help="Get your free key at https://console.groq.com"
        )
        if new_key:
            if st.button("💾 Save API Key", use_container_width=True):
                st.session_state.saved_groq_key = new_key
                active_key = new_key
                st.rerun()

    groq_api_key = active_key

    st.divider()

    # Pipeline & Model Controls
    st.markdown('<div class="section-lbl">⚡ Model & Pipeline</div>', unsafe_allow_html=True)
    selected_model = st.selectbox("🤖 Groq Model", SUPPORTED_GROQ_MODELS, index=0)
    temperature = st.slider("🌡️ Temperature", 0.0, 1.0, 0.2, 0.1)

    enable_reranking = st.toggle("🎯 FlashRank Reranking", value=True, help="CPU-friendly reranker for higher document accuracy")
    enable_web_search = st.toggle("🌐 Web Search", value=False, help="Supplement PDF search with DuckDuckGo")

    st.divider()
    st.markdown('<div class="section-lbl">📊 Retrieval Settings</div>', unsafe_allow_html=True)
    top_k = st.slider("Initial Chunks (k)", 5, 30, 15, help="Higher values retrieve more document sections — use 15+ for broad questions")
    rerank_top_n = st.slider("Final Chunks (top_n)", 2, 12, 6, help="Chunks sent to LLM after reranking — use 6+ for questions spanning many sections") if enable_reranking else 6

    st.divider()
    st.caption("📦 **Embedding Model**: `sentence-transformers/all-MiniLM-L6-v2`")


# Check if Groq API Key is present
if not groq_api_key:
    st.warning("👈 Please enter your **Groq API Key** in the sidebar to get started!")
    st.info("💡 Get a free, high-speed API key at **[console.groq.com](https://console.groq.com)**")
    st.stop()


# --- Cache Vector Store Initialization ---
@st.cache_resource
def get_groq_chatbot(file_hashes_tuple, file_paths_tuple):
    """Process files, initialize SentenceTransformers vector store, and return chunks count."""
    all_chunks = []
    total_pages = 0

    for file_path in file_paths_tuple:
        doc_processor = DocumentProcessor(file_path, chunk_size=2000, chunk_overlap=400)
        chunks = doc_processor.process_pdf()
        all_chunks.extend(chunks)
        total_pages += len(set(doc.metadata.get("page", 0) for doc in chunks))

    persist_dir = tempfile.mkdtemp(prefix="groq_chroma_")
    vector_store = GroqVectorStore(persist_dir=persist_dir)
    vectorstore_instance = vector_store.create_from_documents(all_chunks)

    stats = {
        "num_files": len(file_paths_tuple),
        "total_pages": total_pages,
        "total_chunks": len(all_chunks),
    }
    return vector_store, vectorstore_instance, stats


# --- Session State Management ---
if "messages" not in st.session_state:
    st.session_state.messages = []
if "uploaded_file_info" not in st.session_state:
    st.session_state.uploaded_file_info = []


# --- File Upload Section ---
st.markdown('<div class="section-lbl">📂 Upload Document Collection</div>', unsafe_allow_html=True)
uploaded_files = st.file_uploader(
    "Upload PDFs for Instant RAG Search",
    type=["pdf"],
    accept_multiple_files=True
)

file_paths = []
file_hashes = []
uploaded_file_details = []

if uploaded_files:
    temp_dir = tempfile.gettempdir()
    for uploaded_file in uploaded_files:
        file_bytes = uploaded_file.read()
        file_hash = hashlib.md5(file_bytes).hexdigest()

        save_path = os.path.join(temp_dir, f"{file_hash}_{uploaded_file.name}")
        if not os.path.exists(save_path):
            with open(save_path, "wb") as f:
                f.write(file_bytes)

        file_paths.append(save_path)
        file_hashes.append(file_hash)
        size_str = f"{len(file_bytes) / 1024:.1f} KB" if len(file_bytes) < 1024*1024 else f"{len(file_bytes)/(1024*1024):.1f} MB"
        uploaded_file_details.append({"name": uploaded_file.name, "size": size_str})

# Main processing logic
vectorstore_obj = None
stats = None

if file_paths:
    with st.status("⚡ Indexing documents with SentenceTransformers...", expanded=False) as status:
        file_hashes_tuple = tuple(file_hashes)
        file_paths_tuple = tuple(file_paths)
        vector_store_mgr, vectorstore_obj, stats = get_groq_chatbot(file_hashes_tuple, file_paths_tuple)
        status.update(label=f"✅ Indexed {stats['total_chunks']} chunks from {stats['num_files']} file(s)", state="complete")

    # Render metrics dashboard
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(f'<div class="metric-card"><div class="metric-val">{stats["num_files"]}</div><div class="metric-lbl">Uploaded PDFs</div></div>', unsafe_allow_html=True)
    with col2:
        st.markdown(f'<div class="metric-card"><div class="metric-val">{stats["total_chunks"]}</div><div class="metric-lbl">Embedded Chunks</div></div>', unsafe_allow_html=True)
    with col3:
        st.markdown(f'<div class="metric-card"><div class="metric-val">SentenceTransformers</div><div class="metric-lbl">Vector Engine</div></div>', unsafe_allow_html=True)

    # Document details expander
    with st.expander("📄 Document Inventory", expanded=False):
        for doc in uploaded_file_details:
            st.markdown(f'<div class="doc-card"><span>📄</span><span class="doc-name">{doc["name"]}</span><span class="doc-size">{doc["size"]}</span></div>', unsafe_allow_html=True)

st.markdown('<div class="chat-sep"></div>', unsafe_allow_html=True)

# Clear Conversation Button
col_title, col_clear = st.columns([5, 1])
with col_clear:
    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# --- Initialize Groq RAG Chain ---
rag_chain = None
if groq_api_key:
    try:
        rag_chain = GroqRAGChain(
            groq_api_key=groq_api_key,
            model=selected_model,
            temperature=temperature,
            k=top_k,
            enable_web_search=enable_web_search,
            enable_reranking=enable_reranking,
            rerank_top_n=rerank_top_n
        )
        rag_chain.build(vectorstore_obj)
    except Exception as e:
        st.error(f"❌ Failed to initialize Groq API client: {e}")
        st.stop()

# Render Chat History
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        if "metadata" in message and message["metadata"].get("steps"):
            with st.expander("⚡ Pipeline Execution Details"):
                for step in message["metadata"]["steps"]:
                    st.caption(f"**{step['name']}** ({step['time_ms']}ms) — {step['detail']}")

# Chat Input Handler
if prompt := st.chat_input("Ask a question about your documents..."):
    if not rag_chain:
        st.error("Please enter a valid Groq API Key in the sidebar to ask questions.")
        st.stop()

    # Format chat history for LangChain prompt
    formatted_history = []
    for msg in st.session_state.messages:
        if msg["role"] == "user":
            formatted_history.append(("human", msg["content"]))
        elif msg["role"] == "assistant":
            formatted_history.append(("ai", msg["content"]))

    # Display user query
    with st.chat_message("user"):
        st.markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    # Generate assistant response
    with st.chat_message("assistant"):
        try:
            with st.status("🔍 Analyzing documents & generating response...", expanded=True) as status_box:
                context_dict, metadata = rag_chain.prepare_context(prompt, formatted_history)
                status_box.update(label="⚡ Streaming Groq response...", state="running")

            # Stream response
            response_placeholder = st.empty()
            full_response = ""
            for chunk in rag_chain.stream_response(context_dict):
                full_response += chunk
                response_placeholder.markdown(full_response + "▌")

            response_placeholder.markdown(full_response)

            # Show pipeline timing breakdown
            if metadata.get("steps"):
                with st.expander("⚡ Pipeline Timing Breakdown"):
                    for step in metadata["steps"]:
                        st.caption(f"**{step['name']}** ({step['time_ms']}ms) — {step['detail']}")

            st.session_state.messages.append({
                "role": "assistant",
                "content": full_response,
                "metadata": metadata
            })
        except Exception as e:
            st.error(f"⚠️ Groq API Streaming Error: {e}")
            st.info("💡 Please verify your Groq API key or check your rate limits at https://console.groq.com")
