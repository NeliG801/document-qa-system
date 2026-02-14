"""Demo: OpenAI embeddings and cosine similarity."""
from pathlib import Path

from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
import numpy as np

# Load .env from project directory
env_path = Path(__file__).resolve().parent / ".env"
if env_path.exists():
    load_dotenv(env_path)

# Initialize the embedding model
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

# Example texts to embed
texts = [
    "Python is a programming language",
    "Coding in Python is fun",
    "Dogs are loyal pets",
    "Cats are independent animals",
]

# Generate embeddings
text_embeddings = embeddings.embed_documents(texts)

print(f"Number of texts: {len(texts)}")
print(f"Embedding dimensions: {len(text_embeddings[0])}")
print(f"\nFirst embedding (first 10 values): {text_embeddings[0][:10]}")


def cosine_similarity(vec1, vec2):
    """Calculate cosine similarity between two vectors."""
    return np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))


# Compare similarities
similarity_01 = cosine_similarity(text_embeddings[0], text_embeddings[1])  # Python texts
similarity_02 = cosine_similarity(text_embeddings[0], text_embeddings[2])  # Python vs Dog

print("\nSimilarity Scores:")
print(f"  'Python is a programming language' vs 'Coding in Python is fun': {similarity_01:.4f}")
print(f"  'Python is a programming language' vs 'Dogs are loyal pets': {similarity_02:.4f}")
print("\n[OK] Similar topics have higher similarity scores!")
