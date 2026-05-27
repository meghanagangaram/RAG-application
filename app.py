from io import BytesIO
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from langchain_core.documents import Document
from pydantic import BaseModel, Field

from src.config import (
    LANGCHAIN_PROJECT,
    LANGCHAIN_TRACING,
    MAX_UPLOAD_SIZE_MB,
    TOP_K,
)

from src.document_processor import chunk_documents, clean_text
from src.retriever import retrieve
from src.vector_store import (
    create_vector_store,
    load_vector_store,
    vector_store_stats,
)

try:
    from langsmith import traceable
except Exception:
    def traceable(*args, **kwargs):
        def decorator(func):
            return func
        return decorator


app = FastAPI(
    title="React + Python RAG API",
    description="Clean documents, chunk them, embed them into ChromaDB, and retrieve ranked context.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

ALLOWED_EXTENSIONS = {".txt", ".pdf"}


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1)
    search_type: Literal["hybrid", "similarity", "keyword", "mmr"] = "hybrid"
    rerank: bool = True
    k: int = Field(default=TOP_K, ge=1, le=20)


class RetrievedChunk(BaseModel):
    rank: int
    score: float
    source: str
    chunk_index: int | None = None
    content: str


class QueryResponse(BaseModel):
    question: str
    answer: str
    chunks: list[RetrievedChunk]
    search_type: str
    rerank: bool


def _extract_text(filename: str, content: bytes) -> str:
    ext = Path(filename).suffix.lower()

    if ext == ".txt":
        return content.decode("utf-8", errors="replace")

    if ext == ".pdf":
        if content[:4] != b"%PDF":
            raise HTTPException(
                status_code=400,
                detail="Invalid PDF file."
            )

        from pypdf import PdfReader

        reader = PdfReader(BytesIO(content))

        return "\n".join(
            page.extract_text() or ""
            for page in reader.pages
        )

    raise HTTPException(
        status_code=400,
        detail="Only .txt and .pdf files are supported."
    )


def _build_answer(question: str, chunks: list[RetrievedChunk]) -> str:
    if not chunks:
        return "No relevant information found."

    context = " ".join(chunk.content for chunk in chunks[:3])

    trimmed = context[:900].strip()

    return (
        "Based on retrieved documents: "
        + trimmed
        + ("..." if len(context) > 900 else "")
    )


@app.get("/", include_in_schema=False)
async def root():
    return RedirectResponse(url="/docs")


@app.get("/api/health")
async def health():
    try:
        stats = vector_store_stats()

        return {
            "status": "ok",
            "langsmith_tracing": LANGCHAIN_TRACING,
            "langsmith_project": LANGCHAIN_PROJECT,
            **stats,
        }

    except Exception as e:
        return {
            "status": "error",
            "message": str(e),
        }


@app.get("/api/stats")
async def stats():
    return vector_store_stats()


@app.post("/api/documents")
@traceable(name="upload_and_index_document")
async def upload_document(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="No file selected."
        )

    ext = Path(file.filename).suffix.lower()

    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Only .txt and .pdf files are supported."
        )

    content = await file.read()

    if not content:
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is empty."
        )

    max_bytes = MAX_UPLOAD_SIZE_MB * 1024 * 1024

    if len(content) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds {MAX_UPLOAD_SIZE_MB} MB."
        )

    raw_text = _extract_text(file.filename, content)

    cleaned = clean_text(raw_text)

    if not cleaned:
        raise HTTPException(
            status_code=400,
            detail="No readable text found."
        )

    document = Document(
        page_content=cleaned,
        metadata={"source": file.filename},
    )

    chunks = chunk_documents([document])

    if not chunks:
        raise HTTPException(
            status_code=400,
            detail="No chunks generated."
        )

    create_vector_store(chunks)

    return {
        "filename": file.filename,
        "characters": len(cleaned),
        "chunks_added": len(chunks),
        "stats": vector_store_stats(),
    }


@app.post("/api/query", response_model=QueryResponse)
@traceable(name="rag_query")
async def query_documents(payload: QueryRequest):
    try:
        collection = load_vector_store()

        if collection is None or collection.count() == 0:
            raise HTTPException(
                status_code=400,
                detail="No indexed documents found."
            )

        ranked = retrieve(
            collection,
            payload.question,
            search_type=payload.search_type,
            rerank=payload.rerank,
            k=payload.k,
        )

        chunks = [
            RetrievedChunk(
                rank=index,
                score=round(float(score), 6),
                source=str(doc.metadata.get("source", "unknown")),
                chunk_index=doc.metadata.get("chunk_index"),
                content=doc.page_content,
            )
            for index, (doc, score) in enumerate(ranked, start=1)
        ]

        return QueryResponse(
            question=payload.question,
            answer=_build_answer(payload.question, chunks),
            chunks=chunks,
            search_type=payload.search_type,
            rerank=payload.rerank,
        )

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e),
        )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
    )