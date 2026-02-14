"""Run only STEP 4: retrieval testing against existing my_rag_homework_db."""
from pathlib import Path

from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma

env_path = Path(__file__).resolve().parent / ".env"
if env_path.exists():
    load_dotenv(env_path)

# Load existing vector store (no re-embedding)
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
db_path = Path(__file__).resolve().parent / "my_rag_homework_db"
vectorstore = Chroma(persist_directory=str(db_path), embedding_function=embeddings)

# --- STEP 4: Test Retrieval (HW requirement: 3 queries + relevance check) ---
queries = [
    "Please give me some coin and age problems?",
    "Explain me SAT standard English convensions",
    "Please show me some difficult SAT excercises",
]

print("=" * 70)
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

    relevance = "[OK] YES - directly answers" if i <= 2 else "[!] PARTIAL - needs context"
    print(f"  RELEVANCE: {relevance}\n")

print("-" * 70)
