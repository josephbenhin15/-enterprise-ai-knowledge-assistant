
import re
import time
from pathlib import Path
from typing import Optional
from urllib.parse import quote

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import Response
from pydantic import BaseModel, Field

from prometheus_client import (
    Counter,
    Histogram,
    Gauge,
    generate_latest,
    CONTENT_TYPE_LATEST,
)

from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_ollama import OllamaLLM


# =====================================================
# 1. CONFIGURATION
# =====================================================

BASE_DIR = Path(__file__).resolve().parent

UPLOAD_DIR = BASE_DIR / "uploads"
CHROMA_DIR = BASE_DIR / "chroma_db"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
CHROMA_DIR.mkdir(parents=True, exist_ok=True)


# =====================================================
# 2. PROMETHEUS METRICS
# =====================================================

rag_requests_total = Counter(
    "rag_requests_total",
    "Total number of RAG chat requests",
)

rag_errors_total = Counter(
    "rag_errors_total",
    "Total number of failed RAG chat requests",
)

rag_retrieval_latency = Histogram(
    "rag_retrieval_latency_seconds",
    "Time spent retrieving document chunks",
    buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10),
)

rag_generation_latency = Histogram(
    "rag_generation_latency_seconds",
    "Time spent generating answers using the LLM",
    buckets=(0.1, 0.5, 1, 2, 5, 10, 20, 30, 60, 120),
)

rag_request_latency = Histogram(
    "rag_request_latency_seconds",
    "Total time spent processing RAG chat requests",
    buckets=(0.1, 0.5, 1, 2, 5, 10, 20, 30, 60, 120),
)

rag_chunks_retrieved = Histogram(
    "rag_chunks_retrieved",
    "Number of document chunks retrieved per request",
    buckets=(0, 1, 2, 3, 5, 10, 20, 50, 100),
)

rag_documents_retrieved = Gauge(
    "rag_documents_retrieved",
    "Number of distinct documents in the latest completed retrieval",
)

rag_last_retrieval_chunks = Gauge(
    "rag_last_retrieval_chunks",
    "Number of chunks in the latest completed retrieval",
)

rag_retrieval_modes_total = Counter(
    "rag_retrieval_modes_total",
    "Number of requests by retrieval mode",
    ["mode"],
)


# =====================================================
# 3. FASTAPI INITIALIZATION
# =====================================================

app = FastAPI(
    title="Enterprise AI Knowledge Assistant",
    description="Multi-document RAG with Prometheus monitoring",
    version="4.0.0",
)


# =====================================================
# 4. CORS CONFIGURATION
# =====================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:5174",
        "http://127.0.0.1:5174",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =====================================================
# 5. PDF FILE SERVING
# =====================================================

app.mount(
    "/files",
    StaticFiles(directory=str(UPLOAD_DIR)),
    name="files",
)

# Backward-compatible route for older frontend builds.
app.mount(
    "/pdfs",
    StaticFiles(directory=str(UPLOAD_DIR)),
    name="pdfs",
)


# =====================================================
# 6. EMBEDDING MODEL
# =====================================================

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# =====================================================
# 7. CHROMADB INITIALIZATION
# =====================================================

vector_store = Chroma(
    collection_name="documents",
    embedding_function=embeddings,
    persist_directory=str(CHROMA_DIR),
)


# =====================================================
# 8. OLLAMA INITIALIZATION
# =====================================================

llm = OllamaLLM(
    model="llama3.2:3b"
)


# =====================================================
# 9. TEXT SPLITTER
# =====================================================

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=700,
    chunk_overlap=100,
)


# =====================================================
# 10. REQUEST MODELS
# =====================================================

class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    question: str
    selected_document: Optional[str] = None
    history: list[ChatMessage] = Field(default_factory=list)


# =====================================================
# 11. PAGE NUMBER DETECTION
# =====================================================

def extract_requested_pages(question: str) -> list[int]:
    """
    Detect references such as:
    page 2
    pages 2 and 4
    pages 2, 4 and 5
    pages 2-4
    pages 2 to 4
    """

    requested_pages = set()

    pattern = (
        r"\bpages?\s+"
        r"(\d+(?:\s*(?:,|and|&|to|-)\s*\d+)*)"
    )

    matches = re.findall(
        pattern,
        question,
        flags=re.IGNORECASE,
    )

    for match in matches:

        page_tokens = re.findall(
            r"\d+\s*(?:to|-)\s*\d+|\d+",
            match,
            flags=re.IGNORECASE,
        )

        for token in page_tokens:

            range_match = re.fullmatch(
                r"(\d+)\s*(?:to|-)\s*(\d+)",
                token,
                flags=re.IGNORECASE,
            )

            if range_match:

                start = int(range_match.group(1))
                end = int(range_match.group(2))

                if (
                    start > 0
                    and end >= start
                    and end - start <= 100
                ):
                    requested_pages.update(
                        range(start, end + 1)
                    )

            else:

                page_number = int(token)

                if page_number > 0:
                    requested_pages.add(page_number)

    return sorted(requested_pages)


# =====================================================
# 12. HOME ENDPOINT
# =====================================================

@app.get("/")
def home():
    return {
        "message": (
            "Enterprise AI Knowledge Assistant "
            "Backend is running"
        ),
        "version": "4.0.0",
    }


# =====================================================
# 13. HEALTH CHECK
# =====================================================

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "Enterprise AI Knowledge Assistant",
        "version": "4.0.0",
        "vector_store": "connected",
        "llm_provider": "Ollama",
        "llm_model": "llama3.2:3b",
    }


# =====================================================
# 14. PROMETHEUS METRICS ENDPOINT
# =====================================================

@app.get("/metrics")
def metrics():

    return Response(
        content=generate_latest(),
        media_type=CONTENT_TYPE_LATEST,
    )


# =====================================================
# 15. LIST UPLOADED DOCUMENTS
# =====================================================

@app.get("/documents")
def list_documents():

    try:

        stored_data = vector_store.get(
            include=["metadatas"]
        )

        documents = {}

        metadatas = stored_data.get("metadatas") or []

        for metadata in metadatas:

            if not metadata:
                continue

            filename = metadata.get("source")

            if not filename:
                continue

            page = metadata.get("page")

            if filename not in documents:
                documents[filename] = set()

            if page is not None:
                documents[filename].add(int(page))

        result = []

        for filename, pages in documents.items():

            result.append({
                "filename": filename,
                "pages_indexed": len(pages),
            })

        result.sort(
            key=lambda item: item["filename"].lower()
        )

        return {
            "documents": result
        }

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=f"Could not retrieve documents: {str(e)}",
        )


# =====================================================
# 16. UPLOAD AND PROCESS PDF
# =====================================================

@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    """Index a PDF, TXT, or Markdown document in ChromaDB."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="Filename is missing")

    filename = Path(file.filename).name
    extension = Path(filename).suffix.lower()
    if extension not in {".pdf", ".txt", ".md", ".markdown"}:
        raise HTTPException(
            status_code=415,
            detail="Unsupported file type. Upload PDF, TXT, or Markdown.",
        )

    temp_path = UPLOAD_DIR / filename
    try:
        content = await file.read()
        if not content:
            raise HTTPException(status_code=400, detail="Uploaded file is empty")
        if len(content) > 25 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="File exceeds the 25 MB limit")

        # Decode text formats before replacing the previous indexed version.
        if extension in {".txt", ".md", ".markdown"}:
            try:
                raw_text = content.decode("utf-8-sig")
            except UnicodeDecodeError as exc:
                raise HTTPException(status_code=422, detail="Text file must use UTF-8 encoding") from exc
            page_texts = [(1, raw_text)]
            total_pages = 1
        else:
            temp_path.write_bytes(content)
            try:
                reader = PdfReader(str(temp_path))
                if reader.is_encrypted:
                    raise HTTPException(status_code=422, detail="Password-protected PDFs are not supported")
                page_texts = [(i + 1, page.extract_text() or "") for i, page in enumerate(reader.pages)]
                total_pages = len(reader.pages)
            except HTTPException:
                raise
            except Exception as exc:
                raise HTTPException(status_code=422, detail=f"Could not read PDF: {exc}") from exc

        texts, metadatas = [], []
        for page_number, page_text in page_texts:
            if not page_text.strip():
                continue
            for chunk in text_splitter.split_text(page_text):
                if chunk.strip():
                    texts.append(chunk)
                    metadatas.append({"source": filename, "page": page_number, "file_type": extension.lstrip(".")})

        if not texts:
            raise HTTPException(
                status_code=422,
                detail="No readable text found. Scanned PDFs may require OCR.",
            )

        # Only replace the old index after the new file has been parsed successfully.
        existing = vector_store.get(where={"source": filename})
        existing_ids = existing.get("ids") or []
        vector_store.add_texts(texts=texts, metadatas=metadatas)
        if existing_ids:
            vector_store.delete(ids=existing_ids)
        temp_path.write_bytes(content)

        indexed_pages = len({m["page"] for m in metadatas})
        return {
            "success": True,
            "message": "Document uploaded and indexed successfully",
            "filename": filename,
            "file_type": extension.lstrip("."),
            "total_pages": total_pages,
            "pages_indexed": indexed_pages,
            "chunks_created": len(texts),
        }
    except HTTPException:
        raise
    except Exception as exc:
        print("UPLOAD ERROR:", str(exc))
        raise HTTPException(status_code=500, detail=f"Document processing failed: {exc}") from exc
    finally:
        await file.close()


# =====================================================
# 17. CHAT / RAG ENDPOINT WITH MONITORING
# =====================================================

@app.post("/chat")
def chat(request: ChatRequest):

    request_start = time.perf_counter()

    rag_requests_total.inc()

    try:

        question = request.question.strip()

        selected_document = (
            request.selected_document or ""
        ).strip()

        if not question:
            raise HTTPException(
                status_code=400,
                detail="Question cannot be empty",
            )

        # ---------------------------------------------
        # DETECT REQUESTED PAGE NUMBERS
        # ---------------------------------------------

        requested_pages = extract_requested_pages(question)

        # ---------------------------------------------
        # START RETRIEVAL TIMER
        # ---------------------------------------------

        retrieval_start = time.perf_counter()

        # ---------------------------------------------
        # RETRIEVAL MODE 1:
        # PAGE-SPECIFIC RETRIEVAL
        # ---------------------------------------------

        if requested_pages:

            filters = []

            if selected_document:
                filters.append({
                    "source": selected_document
                })

            filters.append({
                "page": {
                    "$in": requested_pages
                }
            })

            if len(filters) == 1:
                metadata_filter = filters[0]
            else:
                metadata_filter = {
                    "$and": filters
                }

            stored_data = vector_store.get(
                where=metadata_filter,
                include=[
                    "documents",
                    "metadatas",
                ],
            )

            stored_documents = (
                stored_data.get("documents") or []
            )

            stored_metadatas = (
                stored_data.get("metadatas") or []
            )

            results = []

            for document_text, metadata in zip(
                stored_documents,
                stored_metadatas,
            ):

                if document_text and metadata:

                    results.append({
                        "content": document_text,
                        "metadata": metadata,
                        "score": None,
                    })

            results.sort(
                key=lambda item: (
                    item["metadata"].get("source", ""),
                    int(item["metadata"].get("page", 0)),
                )
            )

            retrieval_mode = "page_specific"

        # ---------------------------------------------
        # RETRIEVAL MODE 2:
        # PER-DOCUMENT SEMANTIC RETRIEVAL
        # ---------------------------------------------

        else:

            if selected_document:

                document_names = [selected_document]

            else:

                stored_data = vector_store.get(
                    include=["metadatas"]
                )

                document_names = sorted({
                    metadata.get("source")
                    for metadata in (
                        stored_data.get("metadatas") or []
                    )
                    if metadata and metadata.get("source")
                })

            results_with_scores = []

            # Retrieve up to three chunks from each document.
            for filename in document_names:

                document_results = (
                    vector_store.similarity_search_with_score(
                        query=question,
                        k=3,
                        filter={
                            "source": filename
                        },
                    )
                )

                for document, score in document_results:

                    results_with_scores.append({
                        "content": document.page_content,
                        "metadata": document.metadata,
                        "score": float(score),
                    })

            # Lower distance generally means higher similarity.
            results_with_scores.sort(
                key=lambda item: item["score"]
            )

            results = results_with_scores

            retrieval_mode = "per_document_semantic"

        # ---------------------------------------------
        # RECORD RETRIEVAL METRICS
        # ---------------------------------------------

        retrieval_duration = (
            time.perf_counter() - retrieval_start
        )

        rag_retrieval_latency.observe(
            retrieval_duration
        )

        rag_retrieval_modes_total.labels(
            mode=retrieval_mode
        ).inc()

        distinct_documents = {
            item["metadata"].get("source")
            for item in results
            if item["metadata"].get("source")
        }

        rag_chunks_retrieved.observe(len(results))

        rag_last_retrieval_chunks.set(len(results))

        rag_documents_retrieved.set(
            len(distinct_documents)
        )

        # ---------------------------------------------
        # HANDLE EMPTY RETRIEVAL
        # ---------------------------------------------

        if not results:

            if requested_pages:

                requested_page_text = ", ".join(
                    str(page)
                    for page in requested_pages
                )

                answer = (
                    f"I could not find indexed text for page(s) "
                    f"{requested_page_text} in the selected document(s). "
                    f"The requested page(s) may contain scanned images "
                    f"or may not have been indexed."
                )

            else:

                answer = (
                    "I could not find relevant information "
                    "in the selected document(s)."
                )

            return {
                "question": question,
                "selected_document": selected_document,
                "answer": answer,
                "sources": [],
                "retrieval_mode": retrieval_mode,
                "requested_pages": requested_pages,
                "retrieved_context": [],
            }

        # ---------------------------------------------
        # BUILD CONTEXT AND CITATIONS
        # ---------------------------------------------

        context_parts = []
        sources = []
        seen_sources = set()

        for result in results:

            metadata = result["metadata"]
            content = result["content"]

            source = metadata.get(
                "source",
                "Unknown document",
            )

            page = metadata.get("page")

            if page is not None:
                page_label = f"Page {page}"
            else:
                page_label = "Page Unknown"

            context_parts.append(
                f"""
Source: {source}
{page_label}

Content:
{content}
"""
            )

            source_key = (source, page)

            if source_key not in seen_sources:

                encoded_filename = quote(
                    source,
                    safe="",
                )

                pdf_url = f"/files/{encoded_filename}"

                if page is not None:
                    pdf_url += f"#page={page}"

                sources.append({
                    "filename": source,
                    "page": (
                        page
                        if page is not None
                        else "Unknown"
                    ),
                    "url": pdf_url,
                })

                seen_sources.add(source_key)

        context = "\n\n".join(context_parts)

        # ---------------------------------------------
        # CONVERSATION HISTORY
        # ---------------------------------------------

        history_context = ""

        for message in request.history[-10:]:

            if (
                message.role in {"user", "assistant"}
                and message.content.strip()
            ):

                history_context += (
                    f"\n{message.role.upper()}: "
                    f"{message.content}\n"
                )

        # ---------------------------------------------
        # RETRIEVAL INSTRUCTIONS
        # ---------------------------------------------

        if requested_pages:

            page_instruction = (
                "The user explicitly requested particular page numbers. "
                "Answer using ONLY the content retrieved from those "
                "requested pages. Do not use information from other pages."
            )

        else:

            page_instruction = (
                "Answer using the retrieved document passages. "
                "For cross-document questions, compare the evidence "
                "from different documents."
            )

        # ---------------------------------------------
        # RAG PROMPT
        # ---------------------------------------------

        prompt = f"""
You are an Enterprise AI Knowledge Assistant.

Answer questions using the provided document context.

DOCUMENT CONTEXT:

{context}

PREVIOUS CONVERSATION:

{history_context}

CURRENT USER QUESTION:

{question}

RETRIEVAL INSTRUCTIONS:

{page_instruction}

IMPORTANT RULES:

1. Use only the provided document context for factual answers.
2. Do not invent information.
3. Do not use outside knowledge.
4. Answer the current question directly.
5. Use conversation history only to understand follow-up questions.
6. Do not treat previous assistant answers as verified evidence.
7. If information is absent from the context, clearly state that.
8. Do not invent page numbers or source references.
9. Keep the response clear, structured and professional.
10. When comparing documents, organize findings by document name.
11. Distinguish explicitly stated information from inferred information.
12. Do not claim that information is identical across documents
    unless the retrieved evidence supports that conclusion.
13. Only attribute statements to documents when their retrieved
    passages support those statements.
14. If evidence from a document is insufficient, state that limitation.
15. Identify common skills and document-specific skills separately.
16. Do not imply every document discusses a topic merely because
    one document discusses it.
17. Do not claim every uploaded document was fully examined.
18. Do not cite a source unless its retrieved content supports
    the associated statement.

ANSWER:
"""

        # ---------------------------------------------
        # GENERATE ANSWER USING OLLAMA
        # ---------------------------------------------

        generation_start = time.perf_counter()

        answer = llm.invoke(prompt)

        generation_duration = (
            time.perf_counter() - generation_start
        )

        rag_generation_latency.observe(
            generation_duration
        )

        return {
            "question": question,
            "selected_document": selected_document,
            "answer": str(answer).strip(),
            "sources": sources,
            "retrieval_mode": retrieval_mode,
            "requested_pages": requested_pages,
            "retrieved_context": [
                {
                    "filename": item["metadata"].get("source"),
                    "page": item["metadata"].get("page"),
                    "content": item["content"],
                    "score": item.get("score"),
                }
                for item in results
            ],
        }

    except Exception as e:

        rag_errors_total.inc()

        print("CHAT ERROR:", str(e))

        if isinstance(e, HTTPException):
            raise

        raise HTTPException(
            status_code=500,
            detail=f"Question answering failed: {str(e)}",
        )

    finally:

        total_duration = (
            time.perf_counter() - request_start
        )

        rag_request_latency.observe(
            total_duration
        )


# =====================================================
# 18. DELETE DOCUMENT
# =====================================================

@app.delete("/documents/{filename}")
def delete_document(filename: str):

    filename = Path(filename).name

    try:

        existing = vector_store.get(
            where={"source": filename}
        )

        existing_ids = existing.get("ids") or []

        if not existing_ids:
            raise HTTPException(
                status_code=404,
                detail="Document not found",
            )

        vector_store.delete(ids=existing_ids)

        file_path = UPLOAD_DIR / filename

        if file_path.exists():
            file_path.unlink()

        return {
            "success": True,
            "message": "Document deleted successfully",
            "filename": filename,
        }

    except HTTPException:
        raise

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=f"Document deletion failed: {str(e)}",
        )
