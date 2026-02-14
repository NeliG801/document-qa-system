"""Demo: Chroma vector store with similarity search."""
from pathlib import Path

from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma

# Load .env from project directory
env_path = Path(__file__).resolve().parent / ".env"
if env_path.exists():
    load_dotenv(env_path)

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

# Create a simple vector store with sample documents
sample_docs = [
    "Python is a high-level programming language known for its simplicity.",
    "Machine learning is a subset of artificial intelligence.",
    "Vector databases enable semantic search over large text collections.",
    "LangChain is a framework for building LLM applications.",
    "RAG combines retrieval and generation for grounded AI responses.",
]

# Split into chunks (we already covered chunking strategies in Part 4)
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=100,
    chunk_overlap=20,
)

# For this demo, we'll treat each sentence as a chunk
chunks = sample_docs

# Create embeddings and store in ChromaDB
db_path = Path(__file__).resolve().parent / "chroma_demo_db"
vectorstore = Chroma.from_texts(
    texts=chunks,
    embedding=embeddings,
    persist_directory=str(db_path),
)

print(f"[OK] Created vector store with {len(chunks)} documents")
print(f"Database saved to: {db_path}")

# Test similarity search
query = "What is Python?"
results = vectorstore.similarity_search(query, k=2)

print(f"\nQuery: '{query}'")
print(f"\nTop {len(results)} results:")
for i, doc in enumerate(results, 1):
    print(f"\n  {i}. {doc.page_content}")
