"""Run only STEP 5: RAG chain (RetrievalQA) against existing my_rag_homework_db."""
from pathlib import Path

from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import Chroma
from langchain_classic.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate

env_path = Path(__file__).resolve().parent / ".env"
if env_path.exists():
    load_dotenv(env_path)

# Load existing vector store
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
db_path = Path(__file__).resolve().parent / "my_rag_homework_db"
vectorstore = Chroma(persist_directory=str(db_path), embedding_function=embeddings)

queries = [
    "Please give me some coin and age problems?",
    "Explain me SAT standard English convensions",
    "Please show me some difficult SAT excercises",
]

# STEP 5: RAG Chain with RetrievalQA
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

def safe_print(s: str) -> str:
    """Make string safe for Windows console (cp1252)."""
    return s.encode("ascii", errors="replace").decode("ascii")


# Annotation per query: Are retrieved chunks relevant? Yes/No and why
RELEVANCE_ANNOTATIONS = [
    "No - Chunks discuss age (C-14 dating) and decay, not coin or age word problems.",
    "Yes - Chunks directly cover SAT Standard English Conventions and prepositions.",
    "Partial - Chunks mention practice SAT essays and math topics but not full difficult exercises.",
]

print("=" * 70)
print("FULL RAG CHAIN RESULTS")
print("=" * 70)

for i, q in enumerate(queries):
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
    print(f"Annotation: Relevant? {RELEVANCE_ANNOTATIONS[i]}")
    print("\nAnswer:")
    print(result["result"])
    print(f"\nSources: {[Path(d.metadata['source']).name for d in docs]}")
    print()
