"""Demo: Text chunking with RecursiveCharacterTextSplitter."""
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Sample document for chunking demonstration
sample_document = """
Artificial Intelligence (AI) is transforming how we work and live. 
Machine learning, a subset of AI, enables computers to learn from data without explicit programming.

Natural Language Processing (NLP) is another key area of AI. 
It allows computers to understand and generate human language.

Large Language Models (LLMs) like GPT-4 represent a breakthrough in NLP. 
They can generate human-like text and understand context.

Retrieval Augmented Generation (RAG) combines LLMs with information retrieval. 
This allows AI systems to answer questions using up-to-date information from knowledge bases.
"""

# Strategy 1: Recursive Character Text Splitter (Recommended)
recursive_splitter = RecursiveCharacterTextSplitter(
    chunk_size=150,
    chunk_overlap=30,
    separators=["\n\n", "\n", ". ", " ", ""],
)

chunks_recursive = recursive_splitter.split_text(sample_document)

print("Original document length:", len(sample_document), "characters")
print(f"\nRecursive Splitter Results ({len(chunks_recursive)} chunks):")
print("-" * 60)
for i, chunk in enumerate(chunks_recursive, 1):
    print(f"\nChunk {i} ({len(chunk)} chars):")
    print(f"  {chunk[:100]}..." if len(chunk) > 100 else f"  {chunk}")

# Strategy 2: Fixed-size chunks (for comparison)
fixed_splitter = RecursiveCharacterTextSplitter(
    chunk_size=100,
    chunk_overlap=0,
    separators=[""],
)

chunks_fixed = fixed_splitter.split_text(sample_document)

print(f"\n\nFixed-size Splitter Results ({len(chunks_fixed)} chunks):")
print("-" * 60)
for i, chunk in enumerate(chunks_fixed[:3], 1):  # Show first 3
    print(f"\nChunk {i} ({len(chunk)} chars):")
    print(f"  {chunk[:100]}..." if len(chunk) > 100 else f"  {chunk}")

print("\n[OK] Recursive splitter respects sentence boundaries better!")
