# 🛡️ Enterprise Hybrid RAG System

An end-to-end, privacy-focused Retrieval-Augmented Generation (RAG) system built to ingest business documents, compute embeddings locally, and execute high-accuracy hybrid search queries.
![Enterprise RAG System Interface](preview1.png)
### Key Features
* **Hybrid Search Engine:** Combines dense semantic similarity (Cosine Distance) and sparse keyword retrieval (BM25 full-text search) using **Reciprocal Rank Fusion (RRF)** for optimal retrieval accuracy.
* **100% Free & Local Processing:** Uses `sentence-transformers/all-MiniLM-L6-v2` (384-dimensional embeddings) to eliminate API costs and ensure complete data privacy.
* **Scalable Vector Database:** Powered by PostgreSQL with the native `pgvector` extension for efficient vector index management and fast similarity searches.
* **Interactive Web Interface:** Streamlit-powered dashboard for seamless document ingestion (PDF/TXT) and real-time interactive querying.

### Tech Stack
* **Language & Frameworks:** Python, Streamlit
* **Database & Vector Extension:** PostgreSQL, `pgvector`, `psycopg2`
* **Embeddings:** Hugging Face SentenceTransformers (`all-MiniLM-L6-v2`)
* **Document Parsing:** `pypdf`
