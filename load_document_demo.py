"""Demo: Load a document with LangChain TextLoader."""
from pathlib import Path

from langchain_community.document_loaders import TextLoader

# Resolve path relative to script directory
doc_path = Path(__file__).resolve().parent / "sample_rag_document.txt"

# Load the document
loader = TextLoader(str(doc_path))
documents = loader.load()

print(f"[OK] Loaded {len(documents)} document(s)")
print("First document preview:")
print("-" * 60)
print(documents[0].page_content[:300] + "...")
print("-" * 60)
print(f"\nDocument metadata: {documents[0].metadata}")
