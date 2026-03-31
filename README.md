# 🔍 LangChain RAG Starter

A beginner-friendly, production-inspired **Retrieval-Augmented Generation (RAG)** chatbot built with:

- 🦜 **LangChain** — document loading, splitting, retrieval, and LCEL chain composition
- 🧠 **OpenAI** — embeddings (`text-embedding-ada-002`) + LLM (`gpt-3.5-turbo`)
- 📦 **FAISS** — local in-memory vector store (no cloud DB needed)
- 📡 **FastAPI** — REST API backend
- 🔭 **Langfuse** — full observability and tracing for every pipeline step
- 🌐 **Plain HTML** — minimal frontend to ask questions in the browser

---

## 🏗️ Architecture

```
User Question (index.html)
        │
        ▼
  FastAPI /chat endpoint  (main.py)
        │
        ▼
  rag_chat_bot()  (rag_optimized.py)
        │
        ├── load_env()               ← loads API keys from .env
        ├── init_langfuse()          ← authenticates Langfuse tracing
        ├── load_documents()         ← reads data.txt via TextLoader
        ├── split_documents()        ← chunks with RecursiveTextSplitter
        ├── build_vector_store()     ← embeds chunks → FAISS index
        ├── build_retriever()        ← MMR retriever (k=3, fetch_k=10)
        ├── build_prompt()           ← ChatPromptTemplate
        ├── build_llm()              ← ChatOpenAI gpt-3.5-turbo
        ├── build_rag_chain()        ← LCEL: retriever | prompt | llm
        └── ask_question()           ← invokes chain, returns answer
                │
                ▼
        Answer → API → Browser

Every step above is traced in Langfuse with @observe(name="...")
```

---

## 📁 Project Structure

```
langchain-rag-starter/
│
├── main.py              # FastAPI app — exposes /ask and /chat endpoints
├── rag_optimized.py     # Full RAG pipeline with modular @observe functions
├── index.html           # Simple browser UI for the chatbot
├── data.txt             # Sample knowledge base (replace with your own)
│
├── requirements.txt     # All Python dependencies
├── .env.example         # Template for your API keys
├── .gitignore           # Excludes .env, __pycache__, FAISS files, etc.
└── README.md            # This file
```

---

## ⚙️ Setup — Step by Step

### 1. Clone the repo

```bash
git clone https://github.com/YOUR_USERNAME/langchain-rag-starter.git
cd langchain-rag-starter
```

### 2. Create a virtual environment

```bash
python -m venv venv

# macOS / Linux
source venv/bin/activate

# Windows
venv\Scripts\activate
```

> ✅ Recommended Python version: **3.11.x**

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Set up your API keys

```bash
cp .env.example .env
```

Now open `.env` and fill in your real keys:

```env
OPENAI_API_KEY=sk-your-openai-key
LANGFUSE_PUBLIC_KEY=pk-lf-your-public-key
LANGFUSE_SECRET_KEY=sk-lf-your-secret-key
LANGFUSE_HOST=https://cloud.langfuse.com
```

**Where to get keys:**
- OpenAI → [platform.openai.com/api-keys](https://platform.openai.com/api-keys)
- Langfuse → [cloud.langfuse.com](https://cloud.langfuse.com) → Sign up (free) → Settings → API Keys

### 5. Start the FastAPI backend

```bash
uvicorn main:app --reload
```

You should see:
```
INFO:     Uvicorn running on http://127.0.0.1:8000
```

### 6. Open the chatbot UI

In a separate terminal:

```bash
python -m http.server 3000
```

Then open your browser: **http://localhost:3000/index.html**

Type a question and click **Ask**!

---

## 🔭 Langfuse Observability

Every module in `rag_optimized.py` is wrapped with `@observe(name="...")` — this means every time you ask a question, Langfuse records a full trace like:

```
rag_pipeline
  ├── langfuse_init
  ├── document_loader
  ├── text_splitter
  ├── vector_store_builder
  ├── retriever_builder
  ├── prompt_builder
  ├── llm_builder
  ├── rag_chain_builder
  └── ask_question
        └── (LangChain spans via CallbackHandler)
```

**To view your traces:**
1. Go to [cloud.langfuse.com](https://cloud.langfuse.com)
2. Open your project
3. Click **Traces** in the left sidebar
4. You'll see latency, tokens used, and cost per step

---

## 🛠️ How to Use Your Own Data

1. Replace `data.txt` with your own content — any plain text file works
2. You can also swap `TextLoader` in `rag_optimized.py` with other LangChain loaders:
   - `PyPDFLoader` → for PDF files
   - `CSVLoader` → for CSV files
   - `WebBaseLoader` → for web pages
3. Adjust `chunk_size` and `chunk_overlap` in `split_documents()` based on your document length
4. Change the LLM model in `build_llm()` — e.g., `"gpt-4o"` for more powerful responses

---

## 💡 Key Concepts Explained

| Concept | What it does in this project |
|---|---|
| **TextLoader** | Reads `data.txt` into LangChain Document objects |
| **RecursiveTextSplitter** | Breaks documents into 300-char chunks with 30-char overlap |
| **OpenAIEmbeddings** | Converts each chunk into a vector using `text-embedding-ada-002` |
| **FAISS** | Stores and searches vectors locally in memory |
| **MMR Retriever** | Retrieves top-3 diverse, relevant chunks per query |
| **ChatPromptTemplate** | Formats context + question into a structured LLM prompt |
| **LCEL chain (`\|`)** | Pipes retriever → formatter → prompt → LLM → parser |
| **Langfuse @observe** | Wraps each function as a named span in the trace tree |

---

## 🤝 Contributing

Pull requests are welcome! If you find a bug or want to add a feature (streaming, PDF support, Chroma vector store, etc.), feel free to open an issue.

---

## 📄 License

MIT License — free to use, modify, and share.

---

## 🙋 Questions?

If you get stuck during setup, open a GitHub Issue and describe your error. Include your Python version (`python --version`) and the full error message.
