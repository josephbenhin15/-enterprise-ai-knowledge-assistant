
import os

from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_ollama import OllamaLLM

# Initialize FastAPI
app = FastAPI()

# Allow requests from the React frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Create uploads directory
UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

# Initialize embedding model
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Initialize ChromaDB
vector_store = Chroma(
    collection_name="documents",
    embedding_function=embeddings,
    persist_directory="./chroma_db",
)

# Initialize Ollama LLM
llm = OllamaLLM(model="llama3.2:3b")


class ChatRequest(BaseModel):
    question: str


@app.get("/")
def home():
    return {
        "message": "AI Knowledge Assistant Backend is running"
    }


@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        return {
            "message": "Only PDF files are supported"
        }

    file_path = os.path.join(UPLOAD_DIR, file.filename)

    with open(file_path, "wb") as buffer:
        buffer.write(await file.read())

    reader = PdfReader(file_path)
    text = ""

    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"

    if not text.strip():
        return {
            "message": "No readable text found in the PDF"
        }

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
    )

    chunks = text_splitter.split_text(text)

    metadatas = [
        {"source": file.filename}
        for _ in chunks
    ]

    vector_store.add_texts(
        texts=chunks,
        metadatas=metadatas,
    )

    return {
        "message": "Document uploaded and processed successfully",
        "filename": file.filename,
        "chunks_created": len(chunks),
    }


@app.post("/chat")
def chat(request: ChatRequest):
    # Retrieve relevant document chunks
    results = vector_store.similarity_search(
        request.question,
        k=5,
    )

    if not results:
        return {
            "question": request.question,
            "answer": "I could not find this information in the uploaded documents.",
            "sources": [],
        }

    context = "\n\n".join(
        result.page_content
        for result in results
    )

    # Collect source filenames
    sources = []

    for result in results:
        source = result.metadata.get("source")

        if source and source not in sources:
            sources.append(source)

    # Build the RAG prompt
    prompt = f"""
You are an AI Knowledge Assistant that answers questions
using uploaded documents.

Use only the information provided in the context below.
Do not invent facts or use outside knowledge.

Context:
{context}

Question:
{request.question}

Instructions:
- Read the context carefully.
- Answer directly using relevant information.
- Ignore unrelated information.
- If the answer is present, provide it clearly.
- If the answer is absent, say:
  "I could not find this information in the uploaded documents."
- Keep the answer concise.

Answer:
"""

    answer = llm.invoke(prompt)

    return {
        "question": request.question,
        "answer": answer,
        "sources": sources,
    }
