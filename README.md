# Build Your Own Document Q&A System

LangChain-based RAG (Retrieval Augmented Generation) pipeline: load documents, chunk, embed, store in Chroma, and answer questions with optional agent and evaluation.

**Tech stack:** Python 3.11, LangChain, LangChain-OpenAI, ChromaDB, OpenAI embeddings (`text-embedding-3-small`), ChatOpenAI (`gpt-4o-mini`).

---

## Prerequisites and setup

- **Python:** 3.11 recommended (3.14 has Chroma/Pydantic compatibility issues).
- **Environment:** Create a `.env` file in the project root with your OpenAI API key:
  ```
  OPENAI_API_KEY=sk-...
  ```
- **Virtual environment:**
  ```powershell
  py -3.11 -m venv venv
  .\venv\Scripts\Activate.ps1
  ```
- **Dependencies:**
  ```powershell
  pip install -r requirements.txt
  ```
  Key packages: langchain, langchain-openai, langchain-community, langchain-text-splitters, chromadb, pypdf, python-dotenv, numpy.

---

## Scripts and what they do

| Script | Purpose |
|--------|--------|
| **verify_setup.py** | Checks Python version and that LangChain (and key packages) import; no API calls. |
| **setup_env.py** | Loads `.env`, validates `OPENAI_API_KEY` format and optionally tests it with a short ChatOpenAI call; runs core imports (loaders, splitter, Chroma, prompts, create_agent, tool). |
| **embedding_demo.py** | Embeds 4 short texts with `OpenAIEmbeddings(text-embedding-3-small)`, prints dimensions and first 10 values; computes cosine similarity (Python–Python vs Python–Dog) with numpy. |
| **chunking_demo.py** | Demonstrates `RecursiveCharacterTextSplitter`: one config (chunk_size=150, overlap=30, separators) vs fixed-size (overlap=0, separators=[""]); uses a sample AI/RAG paragraph. |
| **create_sample_doc.py** | Writes the RAG intro content to `sample_rag_document.txt` (path via `Path(__file__).parent`). |
| **load_document_demo.py** | Loads `sample_rag_document.txt` with `TextLoader`, prints doc count, first 300 chars, and metadata (source). |
| **split_document_demo.py** | Loads same file, splits with `RecursiveCharacterTextSplitter(500, 100)`, prints chunk count and stats (avg/min/max) and first chunk. |
| **vectorstore_demo.py** | Builds Chroma from 5 sample sentences with OpenAI embeddings, persists to `chroma_demo_db`, runs similarity search for "What is Python?" (k=2). |
| **index_and_retrieve_demo.py** | Loads and chunks `sample_rag_document.txt`, builds Chroma with embeddings, persists to `rag_vector_db`, runs query "What are the benefits of RAG?" (k=1) and prints chunk + metadata. |
| **rag_agent_demo.py** | Loads `rag_vector_db`, defines `retrieve_context` tool (@tool, k=3), creates agent with `create_agent(model, tools, system_prompt)`, then runs 3 test questions via `rag_agent.stream(..., stream_mode="values")` and prints tool calls and final answers. |
| **tutoring_rag_pipeline.py** | **Full pipeline (Steps 1–6):** (1) Load from `my tutoring docs` (PDFs + TXT), (2) Chunk with two sizes (500 and 1000) and use 500, (3) Embed and store in `my_rag_homework_db`, (4) Retrieval test (3 queries + relevance annotation), (5) RAG chain (RetrievalQA, custom prompt, top 3 chunks + annotation per query), (6) Eval (5 questions, retrieval/faithfulness/correctness metrics). |
| **run_step4_only.py** | Loads `my_rag_homework_db`, runs only Step 4 retrieval test (3 queries, top chunks, relevance annotation). |
| **run_step5_only.py** | Loads same DB, runs only Step 5 (RetrievalQA, 3 queries, top 3 chunks, relevance annotation, answers, sources). |
| **run_step6_only.py** | Loads DB and qa_chain, runs only Step 6 eval (5 questions, metrics, final scores). |

---

## Pipeline steps (1–6) in detail

- **Step 1 – Load:** `DirectoryLoader` for `my tutoring docs`: `**/*.pdf` (PyPDFLoader) and `**/*.txt` (TextLoader); combined into `documents`. Handles empty folder.
- **Step 2 – Chunk:** `RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100, separators=...)`; test both 500 and 1000, report stats; use `chunks_500` for the rest.
- **Step 3 – Embed and store:** `OpenAIEmbeddings(text-embedding-3-small)`, `Chroma.from_documents(chunks, ...)` persisted to `my_rag_homework_db`.
- **Step 4 – Retrieval test:** Three fixed queries; for each, `similarity_search(query, k=3)`, print top 3 chunks (preview + source), then a short relevance annotation (Yes/No/Partial and why).
- **Step 5 – RAG chain:** Custom `PromptTemplate` (context + question, "use context when possible"); `RetrievalQA.from_chain_type(stuff, retriever k=3, return_source_documents=True)`. For each of the same 3 queries: print top 3 retrieved chunks, annotation, full answer, and source filenames.
- **Step 6 – Eval:** Five questions aligned to real tutoring docs (Averages, SAT English, C-14, SAT math, one out-of-docs). For each: invoke chain, parse expected phrase from "Expected: ...", compute retrieval_ok (phrase in answer), faithfulness (in-docs vs out-of-docs), correctness (retrieval_ok for in-docs, faithful for out-of-docs). Print per-question results and final scores: Retrieval, Faithfulness, Correctness (X/5 and percentage). Windows-safe labels [OK]/[X].

---

## Folder and file layout

- **my tutoring docs/** – Input PDFs and .txt for the tutoring pipeline (e.g. Averages.pdf, Digital-SAT-Standard-English-Conventions-2.pdf, SAT writing PDF).
- **sample_rag_document.txt** – Sample RAG intro text (created by create_sample_doc.py; used by load/split/index demos).
- **chroma_demo_db/** – Chroma DB from vectorstore_demo.py (ignored in .gitignore).
- **rag_vector_db/** – Chroma DB from index_and_retrieve_demo.py and rag_agent_demo.py (ignored).
- **my_rag_homework_db/** – Chroma DB from tutoring pipeline Steps 3–6 (ignored).
- **.env** – OpenAI API key (ignored).

---

## How to run

**Full pipeline (Steps 1–6):**
```powershell
.\venv\Scripts\python.exe tutoring_rag_pipeline.py
```

**Step-only scripts (require existing my_rag_homework_db):**
```powershell
.\venv\Scripts\python.exe run_step4_only.py
.\venv\Scripts\python.exe run_step5_only.py
.\venv\Scripts\python.exe run_step6_only.py
```

**Demos (in any order after deps installed):**
```powershell
.\venv\Scripts\python.exe verify_setup.py
.\venv\Scripts\python.exe setup_env.py
.\venv\Scripts\python.exe embedding_demo.py
.\venv\Scripts\python.exe chunking_demo.py
.\venv\Scripts\python.exe create_sample_doc.py
.\venv\Scripts\python.exe load_document_demo.py
.\venv\Scripts\python.exe split_document_demo.py
.\venv\Scripts\python.exe vectorstore_demo.py
.\venv\Scripts\python.exe index_and_retrieve_demo.py
.\venv\Scripts\python.exe rag_agent_demo.py
```

---

## Step 6 evaluation metrics

- **Retrieval:** Answer contains at least one word of the expected phrase (parsed from "Expected: ...") for in-docs questions.
- **Faithfulness:** For in-docs questions, answer does not say "not found"; for the single out-of-docs question, answer does say "not found" (or "don't know").
- **Correctness:** For in-docs questions, same as retrieval_ok; for out-of-docs, same as faithfulness.
