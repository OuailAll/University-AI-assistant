# 🎓 University RAG Assistant

A local, multilingual **Retrieval-Augmented Generation (RAG)** assistant designed to answer questions from university PDF documents (**Arabic, French, and English**) with source citations and conversational follow-up support — built from scratch in Python using **Ollama**, **FAISS**, **SentenceTransformers**, and **Streamlit**.

---

## 📌 Table of Contents

- [Overview & Problem Statement](#-overview--problem-statement)
- [Key Features](#-key-features)
- [System Architecture & Pipeline](#-system-architecture--pipeline)
- [Design Decisions & Technical Rationale](#-design-decisions--technical-rationale)
- [Project Structure](#-project-structure)
- [Prerequisites](#-prerequisites)
- [Installation & Setup](#-installation--setup)
- [Usage](#-usage)
- [Configuration Guide](#-configuration-guide)
- [Team & Contributors](#-team--contributors)
- [Notes & Future View](#-notes--future-view)

---

## 🎯 Overview & Problem Statement

University regulations, course catalogs, and administrative guides are often scattered across large PDF files in multiple languages (**Arabic, French, and English**). Searching manually is slow, while general-purpose LLMs often **hallucinate** or lack institution-specific facts.

This project solves both problems by:
1. Indexing official university PDFs into a local vector store (**FAISS**).
2. Retrieving only the most relevant excerpts for each user question.
3. Constraining a local LLM (**Ollama**) to answer **strictly from the retrieved context** with numbered citations (`[1]`, `[2]`).

---

## ✨ Key Features

- **Multilingual Support:** Handles Arabic, French, and English queries seamlessly using `BAAI/bge-m3` embeddings and `qwen3.5:2b` for answering.
- **100% Local & Offline:** No cloud APIs or external data transfer; runs completely offline after model download.
- **Conversational Follow-up Handling:** Rewrites context-dependent questions (e.g., *"What are its requirements?"*) into standalone search queries before retrieval (`rewrite_question`).
- **Noise & Hallucination Control:** Combines similarity thresholds (`MIN_SCORE`), sentence-level relevance extraction (`extract_relevant_sentences`), low-temperature decoding, and strict fallback (`NOT_FOUND`).
- **Source Attribution:** Displays exact source filenames and chunk/page references for every answer.
- **Interactive Streamlit UI:** Clean chat interface with response-time tracking and grounded source display.

---

## 🏗️ System Architecture & Pipeline

The system runs **100% locally and offline** in two clear phases: **Document Indexing** (pre-processing) and **Local Query & Inference** (real-time).

```mermaid
flowchart TD
    subgraph Indexing["1. Document Indexing (ingest.py)"]
        direction LR
        A["University PDFs"] --> B["PyMuPDF<br/>Text Extraction"]
        B --> C["Chunking<br/>(500 / 100)"]
        C --> D["BAAI/bge-m3<br/>Embeddings"]
        D --> E[("FAISS Index<br/>+ chunks.json")]
    end

    subgraph Inference["2. Local Query & Inference (rag.py + app.py)"]
        direction LR
        Q["User Question<br/>+ History"] --> R["Query Rewriter<br/>(Ollama, temp=0)"]
        R --> S["FAISS Cosine<br/>Search"]
        S --> F["Sentence<br/>Filtering"]
        F --> G["Numbered<br/>Context [1][2]"]
        G --> L["Ollama LLM<br/>(Strict Prompt)"]
        L --> U["Cited Answer<br/>or NOT_FOUND"]
    end

    E -.-> S
```

### Step-by-Step Query Flow
1. **Query Rewriting:** If chat history exists, `rewrite_question()` resolves pronouns and implicit references into a standalone query without mixing unrelated topics.
2. **Vector Retrieval:** `semantic_search()` embeds the rewritten query and retrieves the `TOP_K` most similar chunks from FAISS, discarding any chunk below `MIN_SCORE`.
3. **Sentence-Level Compression:** `extract_relevant_sentences()` ranks sentences inside each retrieved chunk against the query vector and keeps only the `MAX_SENTENCES` most relevant sentences, reducing prompt noise.
4. **Grounded Generation:** `build_messages()` + `add_history()` assemble the system prompt, numbered context `[1]`, `[2]`, recent turns, and the question, then call `ollama.chat()`.
5. **Safe Fallback:** If no relevant context passes the threshold (or the answer is not in the context), the assistant returns `NOT_FOUND` instead of guessing.

---

## 🧠 Design Decisions & Technical Rationale

This section explains **why** each component and strategy was chosen:

| Component / Choice | Selected Option | Why We Chose It |
| :--- | :--- | :--- |
| **Framework** | **Custom / Native Python** (no LangChain/LlamaIndex) | Full visibility and control over prompts, retrieval, and debugging; lightweight dependencies; working without a framework was chosen because the project has an educational and applied purpose and is not commercial, so building from scratch leads to a deeper understanding of functions, context, and core RAG principles. |
| **Embedding Model** | **`BAAI/bge-m3`** | One of the strongest open-source multilingual embedding models; handles Arabic, French, and English in the same vector space. Chosen for two reasons: (1) high multilingual accuracy across the target languages, and (2) strong ability to understand and link questions with relevant context, reducing confusion and preventing hallucinations. |
| **Vector Store** | **`FAISS` (`IndexFlatIP`)** | Fast, zero-server local vector search. Combined with `normalize_embeddings=True`, Inner Product (`IP`) computes **exact cosine similarity** without approximation loss. |
| **LLM Runtime & Model** | **`Ollama` (`qwen3.5:2b`)** | Runs 100% locally with zero API cost; `2B` parameter size provides fast responses on standard laptops while supporting multilingual text. |
| **PDF Parser** | **`PyMuPDF` (`pymupdf`)** | Significantly faster and cleaner text extraction than `PyPDF2` on multi-page university PDFs. |
| **Chunking Strategy** | **500 chars / 100 overlap** | Small enough to keep embeddings focused and fit within a local 2B model's context window, while the 100-char overlap prevents cutting sentences/ideas at boundaries. |
| **Query Rewriting** | **LLM-based standalone rewrite** | Raw follow-up questions (e.g., *"How much does it cost?"*) fail semantic search. Rewriting before retrieval ensures FAISS searches with full context. |
| **Sentence Filtering** | **`extract_relevant_sentences`** | Small LLMs lose accuracy when given long, noisy chunks. Keeping only the top sentences focuses attention on the exact answer. |
| **Index Management** | **Pre-built Static Index (`ingest.py`)** | Keeps the official university knowledge base clean, curated, and reproducible, while restricting end-user interaction strictly to querying. |

---

## 📁 Project Structure

```text
.
├── app.py              # Streamlit web UI, chat history & session controls
├── rag.py              # FAISS search, query rewriting, sentence filtering & LLM generation
├── ingest.py           # PDF text extraction, chunking & FAISS index builder
├── config_ingest.py    # Central configuration (models, chunking, thresholds, paths)
├── requirements.txt    # Python dependencies for easy installation
├── PDF/                # Source university PDF documents folder
└── faiss_index/        # Generated vector index (faiss.index) and metadata (chunks.json), created after running ingest.py
```

---

## ⚙️ Prerequisites

1. **Python 3.10+**
2. **[Ollama](https://ollama.com/)** installed and running locally.
3. Pull the LLM model configured in `config_ingest.py`:
   ```bash
   ollama pull qwen3.5:2b
   ```

---

## 🚀 Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/<your-username>/<your-repo>.git
   cd <your-repo>
   ```

2. **Create and activate a virtual environment (recommended):**
   ```bash
   python -m venv venv
   # Windows
   venv\Scripts\activate
   # Linux / macOS
   source venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

---

## ▶️ Usage

### 1. Build the Vector Index
Place your PDF documents inside the `PDF/` folder, then run:
```bash
python ingest.py
```
This processes all PDFs, creates overlapping chunks, computes embeddings, and saves `faiss.index` and `chunks.json` into `faiss_index/`.

### 2. Launch the Web Interface
```bash
streamlit run app.py
```

### 3. (Optional) CLI Mode
To test queries directly in the terminal without Streamlit:
```bash
python rag.py
```

---

## 🔧 Configuration Guide

All hyperparameters are centralized in `config_ingest.py` for easy tuning:

| Parameter | Default | Purpose & Tuning Notes |
| :--- | :--- | :--- |
| `EMB_MODEL` | `BAAI/bge-m3` | Multilingual embedding model used in both ingestion and retrieval (must match between indexing and querying). |
| `LLM_MODEL` | `qwen3.5:2b` | Local Ollama model used for query rewriting and answer generation. |
| `CHUNK_SIZE` | `500` | Character length per chunk. Smaller = more precise search; larger = more surrounding context. |
| `CHUNK_OVERLAP` | `100` | Shared characters between adjacent chunks to avoid splitting key sentences. |
| `TOP_K` | `2` | Number of chunks retrieved from FAISS per query. |
| `MIN_SCORE` | `0.35` | Minimum cosine similarity required to accept a chunk (filters out irrelevant results). |
| `MAX_SENTENCES` | `2` | Maximum sentences retained per chunk after sentence-level ranking. |
| `SENT_MIN_SCORE` | `0.4` | Similarity threshold for sentence filtering inside each chunk. |
| `MAX_TURNS` | `3` | Number of recent conversation turns (`user` + `assistant` pairs) passed to the model. |
| `NOT_FOUND` | `"I don't know based on the provided documents."` | Standard fallback response when no grounded answer is found. |

---

## 👥 Team & Contributors

This project was developed collaboratively by:

| Name | GitHub |
| :--- | :--- |
| **Salhi doua** | [@salhidoaa](https://github.com/salhidoaa) |
| **Mohammed benslemane** | [@bm381](https://github.com/bm381) |
| **Saida Hadjadj** |  |
| **Talbi nour elyakine** |  [@NOUR1639](https://github.com/NOUR1639) |
| **Nadji abd albasir** | |
| **Hamadou abd el illahe** | [@Hjdjdbcbe](https://github.com/Hjdjdbcbe) |
| **Allaoui Ouail Chaaraf Eddine** | [@OuailAll](https://github.com/OuailAll) |

---

## 📝 Notes 

- **Hybrid Search (FAISS + BM25 with RRF):** Not used in this version because during testing on our trial dataset, dense semantic search retrieved the same `TOP_K` results as hybrid search.
- **File Uploading:** End-user file uploading is intentionally disabled. Index and chunk generation are built strictly offline by the maintainers so that users interact only at query time. Allowing arbitrary user uploads would drift away from the core curated RAG concept and introduce risks such as indexing duplicate documents that already exist in the knowledge base.
- **Future View:** This project is purely educational and has no commercial goals or plans for monetization. Consequently, active development may stop at this stage — the project served as an initial foundation and learning experience so that future work can be built with greater precision, organization, and stronger system engineering.
- **PDF Files:** No PDF files are included in this repository due to privacy and data sensitivity reasons. The documents used during our testing are private and may contain sensitive information, so they were intentionally omitted.
