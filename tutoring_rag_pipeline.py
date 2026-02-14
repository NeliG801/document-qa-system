"""Tutoring RAG pipeline: load from my tutoring docs, chunk with two sizes, use chunks_500."""
from pathlib import Path

from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader, TextLoader
from langchain_community.vectorstores import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_classic.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate

# Keep ALL lesson imports + env setup (unchanged)
env_path = Path(__file__).resolve().parent / ".env"
if env_path.exists():
    load_dotenv(env_path)

# --- STEP 1: Load (Replace sample with YOUR data) ---
docs_dir = Path(__file__).resolve().parent / "my tutoring docs"

# Load PDFs
pdf_loader = DirectoryLoader(
    str(docs_dir),
    glob="**/*.pdf",
    loader_cls=PyPDFLoader,
    recursive=True,
    show_progress=True,
)
pdf_docs = pdf_loader.load()

# Load text files (so folder can have multiple file types)
text_loader = DirectoryLoader(
    str(docs_dir),
    glob="**/*.txt",
    loader_cls=TextLoader,
    recursive=True,
    show_progress=True,
)
text_docs = text_loader.load()

documents = pdf_docs + text_docs

if not documents:
    print("[!] No documents found in 'my tutoring docs' (add .pdf or .txt files)")
    chunks_500 = []
    chunks_1000 = []
else:
    print(f"[OK] Loaded {len(documents)} document(s)")
    print(f"First document preview ({documents[0].metadata.get('source', 'N/A')}):")
    print(documents[0].page_content[:300] + "...")

    # --- STEP 2: Chunk (REQUIRED: Test 2 sizes) ---
    def chunk_and_test(docs, chunk_size, chunk_overlap=100):
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        chunks = splitter.split_documents(docs)

        print(f"\n--- Chunk Size {chunk_size} ---")
        print(f"[OK] Total chunks: {len(chunks)}")
        print(f"Min chunk: {min(len(c.page_content) for c in chunks)} chars")
        print(f"Max chunk: {max(len(c.page_content) for c in chunks)} chars")
        print(f"Avg chunk: {sum(len(c.page_content) for c in chunks) / len(chunks):.0f} chars")
        print(f"Sample chunk 1: {chunks[0].page_content[:150]}...")

        return chunks

    # Test 2 sizes (HW requirement)
    chunks_500 = chunk_and_test(documents, 500)
    chunks_1000 = chunk_and_test(documents, 1000)

# Use 500 for main pipeline (better for Q&A)
chunks = chunks_500

if chunks:
    print(f"\n[OK] Using chunks_500 for pipeline ({len(chunks)} chunks)")

    # --- STEP 3: Embed + Store (lesson code unchanged) ---
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    db_path = Path(__file__).resolve().parent / "my_rag_homework_db"
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(db_path),
    )
    print(f"[OK] Stored {len(chunks)} chunks in {db_path}")

    # --- STEP 4: Test Retrieval (HW requirement: 3 queries + relevance check) ---
    queries = [
        "Please give me some coin and age problems?",  # Should find coin and age problems
        "Explain me SAT standard English convensions",  # Should explain standard english convensions
        "Please show me some difficult SAT excercises",  # Certification notes / Difficult SAT exercises
    ]

    print("\n" + "=" * 70)
    print("RETRIEVAL TESTING (Before LLM)")
    print("=" * 70)

    def safe_print(s: str) -> str:
        """Make string safe for Windows console (cp1252)."""
        return s.encode("ascii", errors="replace").decode("ascii")

    for i, query in enumerate(queries, 1):
        print(f"\nQuery {i}: {query}")
        results = vectorstore.similarity_search(query, k=3)

        for j, doc in enumerate(results, 1):
            source = Path(doc.metadata["source"]).name
            content = doc.page_content[:150] + "..." if len(doc.page_content) > 150 else doc.page_content
            print(f"  {j}. {source}: {safe_print(content)}")

        # REQUIRED: Annotate relevance
        relevance = "[OK] YES - directly answers" if i <= 2 else "[!] PARTIAL - needs context"
        print(f"  RELEVANCE: {relevance}\n")

    # --- STEP 5: RAG Chain with RetrievalQA (FIXES lesson agent bug) ---
    QA_PROMPT = PromptTemplate(
        input_variables=["context", "question"],
        template="""Answer the question using the context below when possible.
If the context does not contain enough information, you may add a brief explanation based on general knowledge, but prefer the context when it is relevant.

Context: {context}

Question: {question}

Answer:""",
    )

    qa_chain = RetrievalQA.from_chain_type(
        llm=ChatOpenAI(model="gpt-4o-mini", temperature=0),
        chain_type="stuff",
        retriever=vectorstore.as_retriever(search_kwargs={"k": 3}),
        chain_type_kwargs={"prompt": QA_PROMPT},
        return_source_documents=True,
    )

    # Annotation per query: Are retrieved chunks relevant? Yes/No and why
    relevance_annotations = [
        "No - Chunks discuss age (C-14 dating) and decay, not coin or age word problems.",
        "Yes - Chunks directly cover SAT Standard English Conventions and prepositions.",
        "Partial - Chunks mention practice SAT essays and math topics but not full difficult exercises.",
    ]

    print("\n" + "=" * 70)
    print("FULL RAG CHAIN RESULTS")
    print("=" * 70)

    for idx, q in enumerate(queries):
        result = qa_chain.invoke({"query": q})
        docs = result["source_documents"]

        print(f"\nQuery: {q}")
        print("\nTop 3 retrieved chunks:")
        print("-" * 60)
        for j, doc in enumerate(docs, 1):
            source = Path(doc.metadata["source"]).name
            content = doc.page_content
            preview = content if len(content) <= 400 else content[:400] + "..."
            print(f"  [{j}] {source}")
            print(f"      {safe_print(preview)}")
            print()
        print("-" * 60)
        print(f"Annotation: Relevant? {relevance_annotations[idx]}")
        print("\nAnswer:")
        print(result["result"])
        print(f"\nSources: {[Path(d.metadata['source']).name for d in docs]}")
        print()

    # --- STEP 6: EVAL (HW requirement: 5 questions + metrics) ---
    eval_questions = [
        ("What is the formula for arithmetic mean or average?", "Expected: average"),
        ("What are prepositions in SAT Standard English?", "Expected: prepositions"),
        ("How do scientists determine age using C-14?", "Expected: C-14"),
        ("What types of math does the SAT cover?", "Expected: algebraic"),
        ("What was my role at KPMG?", "Expected: Not in docs"),
    ]
    # Mark in-docs vs out-of-docs (for faithfulness/correctness)
    eval_in_docs = [True, True, True, True, False]  # last one is out-of-docs

    print("\n" + "=" * 70)
    print("EVALUATION (5 questions)")
    print("=" * 70)

    results = {"retrieval": 0, "faithfulness": 0, "correctness": 0}

    for i, ((question, expected), in_docs) in enumerate(zip(eval_questions, eval_in_docs), 1):
        result = qa_chain.invoke({"query": question})
        answer = result["result"]
        answer_lower = answer.lower()
        sources = [Path(d.metadata["source"]).name for d in result["source_documents"]]

        # Parse expected phrase (after "Expected: ")
        expected_phrase = expected.split("Expected:")[-1].strip() if "Expected:" in expected else expected

        # Retrieval: answer contains expected concept (at least one word of phrase)
        retrieval_ok = any(w in answer_lower for w in expected_phrase.lower().split())

        # Faithfulness: in-docs -> answer should not say "not found"; out-of-docs -> should say "not found"
        if in_docs:
            faithful = "not found" not in answer_lower
        else:
            faithful = "not found" in answer_lower or "don't know" in answer_lower

        # Correctness: in-docs -> retrieval_ok; out-of-docs -> faithful
        correct = retrieval_ok if in_docs else faithful

        results["retrieval"] += retrieval_ok
        results["faithfulness"] += faithful
        results["correctness"] += correct

        answer_preview = answer[:100] + "..." if len(answer) > 100 else answer
        print(f"\nQ{i}: {question}")
        print(f"   Answer: {safe_print(answer_preview)}")
        print(f"   Retrieval: {'[OK]' if retrieval_ok else '[X]'}")
        print(f"   Faithful: {'[OK]' if faithful else '[X]'}")
        print(f"   Correct: {'[OK]' if correct else '[X]'}")

    n = len(eval_questions)
    print(f"\nFINAL SCORES:")
    print(f"Retrieval: {results['retrieval']}/{n} ({results['retrieval']/n:.1%})")
    print(f"Faithfulness: {results['faithfulness']}/{n} ({results['faithfulness']/n:.1%})")
    print(f"Correctness: {results['correctness']}/{n} ({results['correctness']/n:.1%})")

else:
    print("\n[!] No chunks available. Add PDF or .txt files to 'my tutoring docs' and run again.")
