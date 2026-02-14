"""Run only STEP 6: evaluation (5 questions + metrics) against existing my_rag_homework_db."""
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

# RAG chain (same as pipeline Step 5)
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


# STEP 6: EVAL (5 questions + metrics)
eval_questions = [
    ("What is the formula for arithmetic mean or average?", "Expected: average"),
    ("What are prepositions in SAT Standard English?", "Expected: prepositions"),
    ("How do scientists determine age using C-14?", "Expected: C-14"),
    ("What types of math does the SAT cover?", "Expected: algebraic"),
    ("What was my role at KPMG?", "Expected: Not in docs"),
]
eval_in_docs = [True, True, True, True, False]

print("=" * 70)
print("EVALUATION (5 questions)")
print("=" * 70)

results = {"retrieval": 0, "faithfulness": 0, "correctness": 0}

for i, ((question, expected), in_docs) in enumerate(zip(eval_questions, eval_in_docs), 1):
    result = qa_chain.invoke({"query": question})
    answer = result["result"]
    answer_lower = answer.lower()

    expected_phrase = expected.split("Expected:")[-1].strip() if "Expected:" in expected else expected
    retrieval_ok = any(w in answer_lower for w in expected_phrase.lower().split())

    if in_docs:
        faithful = "not found" not in answer_lower
    else:
        faithful = "not found" in answer_lower or "don't know" in answer_lower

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
