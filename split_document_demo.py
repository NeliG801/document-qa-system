"""Demo: Split loaded documents into chunks with RecursiveCharacterTextSplitter."""
from pathlib import Path

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Load the document
doc_path = Path(__file__).resolve().parent / "sample_rag_document.txt"
loader = TextLoader(str(doc_path))
documents = loader.load()

# Create text splitter
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,  # Size of each chunk
    chunk_overlap=100,  # Overlap between chunks (important!)
    separators=["\n\n", "\n", ". ", " ", ""],  # Try to split at these boundaries
)

# Split documents into chunks
chunks = text_splitter.split_documents(documents)

print(f"[OK] Split document into {len(chunks)} chunks")
print("\nChunk statistics:")
print(f"  Average chunk size: {sum(len(c.page_content) for c in chunks) / len(chunks):.0f} characters")
print(f"  Min chunk size: {min(len(c.page_content) for c in chunks)} characters")
print(f"  Max chunk size: {max(len(c.page_content) for c in chunks)} characters")

print("\nFirst chunk preview:")
print("-" * 60)
print(chunks[0].page_content)
print("-" * 60)
