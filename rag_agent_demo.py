"""Demo: RAG agent with retrieval tool and create_agent (modern LangChain pattern)."""
from pathlib import Path

from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import Chroma
from langchain_core.tools import tool
from langchain.agents import create_agent

# Load .env
env_path = Path(__file__).resolve().parent / ".env"
if env_path.exists():
    load_dotenv(env_path)

# Load existing vector store (run index_and_retrieve_demo.py first if needed)
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
db_path = Path(__file__).resolve().parent / "rag_vector_db"
vectorstore = Chroma(persist_directory=str(db_path), embedding_function=embeddings)

# Initialize LLM
model = ChatOpenAI(
    model="gpt-4o-mini",  # Fast and cost-effective
    temperature=0,  # Deterministic responses
)

# Create a retrieval tool using the modern @tool decorator pattern
# This follows the latest LangChain documentation pattern
@tool(response_format="content_and_artifact")
def retrieve_context(query: str):
    """Retrieve information from the document store to help answer a query."""
    retrieved_docs = vectorstore.similarity_search(query, k=3)
    serialized = "\n\n".join(
        (f"Source: {doc.metadata}\nContent: {doc.page_content}")
        for doc in retrieved_docs
    )
    return serialized, retrieved_docs

# Create the RAG agent using create_agent (modern pattern)
tools = [retrieve_context]
system_prompt = (
    "You have access to a tool that retrieves context from documents. "
    "Use the tool to help answer user queries. Always cite your sources."
)

rag_agent = create_agent(model, tools=tools, system_prompt=system_prompt)

print("[OK] RAG agent created using modern LangChain pattern!")
print("\nAgent configuration:")
print(f"  LLM: {model.model_name}")
print("  Retrieval: Top 3 chunks")
print("  Pattern: Agent with @tool decorator (latest LangChain docs)")

# Test questions using the modern agent pattern
questions = [
    "What is RAG?",
    "How does RAG work?",
    "What are the benefits of RAG?",
]

for question in questions:
    print(f"\n{'='*70}")
    print(f"Question: {question}")
    print(f"{'='*70}\n")

    # Use agent.stream() with stream_mode="values" (modern pattern)
    for event in rag_agent.stream(
        {"messages": [{"role": "user", "content": question}]},
        stream_mode="values",
    ):
        # Get the last message from the event
        last_message = event["messages"][-1]

        # Display tool calls if present
        if hasattr(last_message, "tool_calls") and last_message.tool_calls:
            print("Tool Calls:")
            for tool_call in last_message.tool_calls:
                print(f"  - {tool_call.get('name', 'unknown')}: {tool_call.get('args', {})}")
            print()

        # Display the final answer
        if hasattr(last_message, "content") and last_message.content:
            print(f"Answer:\n{last_message.content}\n")

    print("-" * 70)
