"""Demo: Index document chunks in Chroma and run similarity search."""
from pathlib import Path

from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma

# Load .env
env_path = Path(__file__).resolve().parent / ".env"
if env_path.exists():
    load_dotenv(env_path)

# Load and split document
doc_path = Path(__file__).resolve().parent / "sample_rag_document.txt"
loader = TextLoader(str(doc_path))
documents = loader.load()

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100,
    separators=["\n\n", "\n", ". ", " ", ""],
)
chunks = text_splitter.split_documents(documents)

# Initialize embeddings
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

# Create vector store from chunks
# This will:
# 1. Generate embeddings for all chunks
# 2. Store them in ChromaDB
# 3. Persist to disk for later use

db_path = Path(__file__).resolve().parent / "rag_vector_db"
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory=str(db_path),
)

print("[OK] Created vector store!")
print(f"Database saved to: {db_path}")
print(f"Stored {len(chunks)} document chunks")

# Test retrieval
test_query = "What are the benefits of RAG?"
results = vectorstore.similarity_search(test_query, k=1)

print(f"\nTest query: '{test_query}'")
print(f"\nRetrieved {len(results)} relevant chunks:")
print("-" * 60)
for i, doc in enumerate(results, 1):
    content = doc.page_content
    print(f"\n{i}. {content[:200]}..." if len(content) > 200 else f"\n{i}. {content}")
    print(f"   Metadata: {doc.metadata}")
