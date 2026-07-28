# 🤖 Multi-PDF RAG Chatbot Suite (Local & Cloud Tracks)

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?logo=langchain&logoColor=white)
![Ollama](https://img.shields.io/badge/Ollama-Local_LLM-black)
![Groq](https://img.shields.io/badge/Groq-Cloud_LLM-orange)

An intelligent, multi-document Retrieval-Augmented Generation (RAG) system with dual execution tracks:
1. **🦙 Local Ollama Track (`app.py`)**: 100% private, offline execution on your own machine.
2. **⚡ Groq Cloud Track (`app_groq.py`)**: Ultra-fast online deployment for **Streamlit Community Cloud**, **HuggingFace Spaces**, and **Render**.

---

## ⚡ Comparison of Tracks

| Feature | 🦙 Local Ollama Track (`app.py`) | ⚡ Groq Cloud Track (`app_groq.py`) |
|---|---|---|
| **Target Deployment** | Local Machine / Private Server | Streamlit Cloud / Online Hosting |
| **LLM Inference** | Ollama (`llama3`, `deepseek-r1`) | Groq Cloud API (`llama-3.3-70b-versatile`) |
| **Embeddings** | `OllamaEmbeddings` | `SentenceTransformers` (`all-MiniLM-L6-v2`) |
| **Data Privacy** | 100% Offline & Air-gapped | Cloud LLM API (Groq) |
| **Setup Cost** | Requires local GPU/CPU | Zero setup, runs in standard Python |
| **API Key Needed?** | ❌ No | ✅ Groq API Key (Free) |
| **Cloud Deployable?** | ❌ Requires custom GPU VPS | ✅ 1-Click Streamlit Cloud Deploy |

---

## ✨ Features (Both Tracks)

- **📚 Multi-PDF Support**: Upload and analyze multiple PDF documents simultaneously.
- **🔀 Multi-Query Expansion**: Generates 3 semantic query variants to maximize chunk recall.
- **🎯 FlashRank Reranking**: CPU-friendly ONNX reranker to score and select top context chunks.
- **🌐 Web Search Fallback**: DuckDuckGo integration to supplement PDF knowledge with live web data.
- **🔑 Flexible API Key Management**: Save, view, or change Groq API Key via sidebar UI or Streamlit Secrets.
- **🎨 Premium Dark UI**: Custom dark theme with streaming responses, step timing breakdowns, and document stats.

---

## 🏗️ Tech Stack

- **Frontend**: Streamlit
- **Orchestration**: LangChain
- **LLMs**: Ollama (Local) / Groq Cloud API (Online)
- **Embeddings**: OllamaEmbeddings / HuggingFace `sentence-transformers`
- **Vector DB**: ChromaDB
- **Reranker**: FlashRank
- **Document Parser**: PyMuPDF4LLM

---

## 🚀 Quick Start Guide

### 1. Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/Chatbot.git
cd Chatbot

# Create and activate a virtual environment
python -m venv venv

# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

---

### 2. Running Track 1: 🦙 Local Ollama Track

1. Start your local Ollama server:
   ```bash
   ollama serve
   ```
2. Pull your desired models:
   ```bash
   ollama pull llama3
   ollama pull nomic-embed-text
   ```
3. Run the application:
   ```bash
   streamlit run app.py
   ```

---

### 3. Running Track 2: ⚡ Online Groq Cloud Track (Locally)

1. Get a free Groq API Key at **[console.groq.com](https://console.groq.com)**.
2. Run the application:
   ```bash
   streamlit run app_groq.py
   ```
3. Enter your Groq API Key in the sidebar input box (or add `GROQ_API_KEY=gsk_...` to a `.env` file).

---

## 🌐 Deploying to Streamlit Community Cloud

Deploying the Groq Cloud track online takes under 2 minutes:

1. **Push your code to GitHub**:
   ```bash
   git add .
   git commit -m "Deploy Groq RAG Chatbot"
   git push origin main
   ```

2. **Deploy on Streamlit**:
   - Go to **[share.streamlit.io](https://share.streamlit.io)** and click **New App**.
   - Select your repository and branch (`main`).
   - Set **Main file path**: `app_groq.py`.

3. **Configure Secrets (Optional but Recommended)**:
   - In your Streamlit Cloud Dashboard, go to **App Settings > Secrets**.
   - Add your Groq API Key:
     ```toml
     GROQ_API_KEY = "gsk_your_actual_groq_api_key_here"
     ```
   - Click **Save** & **Deploy**!

---

## 📂 Project Structure

```
Chatbot/
├── app.py                     # Streamlit UI (Local Ollama Track)
├── app_groq.py                # Streamlit UI (Cloud Groq Track)
├── rag_chain.py               # RAG chain for Ollama
├── groq_rag_chain.py          # RAG chain for Groq API
├── vector_store.py            # Vector DB for Ollama embeddings
├── groq_vector_store.py       # Vector DB for SentenceTransformers
├── document_processor.py      # Shared PDF loader & Markdown splitter
├── reranker.py                # Shared FlashRank reranker module
├── config.py                  # Shared defaults & constants
├── requirements.txt           # Python dependencies
├── .env.example               # Environment variables template
├── .streamlit/
│   └── secrets.toml.example   # Streamlit Cloud secrets template
└── README.md                  # Project documentation
```

---

## 🔒 Security & Privacy

- `.env` and `.streamlit/secrets.toml` are strictly included in `.gitignore` to prevent accidental exposure of API keys.
- User uploaded files and vector databases (`chroma_db/`, `chroma_db_groq/`) are excluded from Git tracking.

---

## 📄 License

Distributed under the MIT License. See `LICENSE` for details.
