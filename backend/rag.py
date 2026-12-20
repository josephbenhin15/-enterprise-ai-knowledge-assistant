from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_ollama import OllamaLLM

# Embedding model
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# ChromaDB
vector_store = Chroma(
    collection_name="documents",
    embedding_function=embeddings,
    persist_directory="./chroma_db"
)

# LLM
llm = OllamaLLM(
    model="llama3.2:1b"
)

# Ask question
question = input("Ask a question: ")

# Retrieve relevant chunks
results = vector_store.similarity_search(question, k=3)

print("\nRetrieved information:\n")

for i, result in enumerate(results):
    print(f"--- Chunk {i + 1} ---")
    print(result.page_content)
    print()

# Combine retrieved chunks
context = "\n\n".join(
    result.page_content for result in results
)

# Prompt
prompt = f"""
You are an AI knowledge assistant.

Answer the question using only the relevant information
provided in the context.

Do not use information from your general knowledge.

If the answer cannot be found in the context, say:
"I could not find this information in the document."

Context:
{context}

Question:
{question}

Answer:
"""

print("Generating answer...\n")

answer = llm.invoke(prompt)

print("Answer:")
print(answer)