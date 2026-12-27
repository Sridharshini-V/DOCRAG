"""Document upload, listing, inspection, and deletion endpoints."""

from typing import List

from fastapi import APIRouter, File, HTTPException, Query, UploadFile, status

from app.config import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    MAX_CHUNK_SIZE,
    MIN_CHUNK_SIZE,
)
from app.schemas import (
    ChunkItem,
    DeleteResponse,
    DocumentDetail,
    DocumentSummary,
    UploadResponse,
)
from app.services.store import document_store

router = APIRouter(prefix="/documents", tags=["Documents"])


@router.post("/upload", response_model=UploadResponse, status_code=status.HTTP_201_CREATED)
async def upload_document(
    file: UploadFile = File(...),
    chunk_size: int = Query(default=DEFAULT_CHUNK_SIZE, ge=MIN_CHUNK_SIZE, le=MAX_CHUNK_SIZE),
    chunk_overlap: int = Query(default=DEFAULT_CHUNK_OVERLAP, ge=0, le=500),
) -> UploadResponse:
    """Upload a PDF or TXT file, extract text, chunk it, and update the TF-IDF index."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename in upload request.")

    raw_bytes = await file.read()
    try:
        summary = document_store.ingest_bytes(
            original_filename=file.filename,
            raw_bytes=raw_bytes,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return UploadResponse(
        document=summary,
        message=f"Indexed '{summary.filename}' into {summary.chunk_count} searchable chunks.",
    )


@router.post("/load-samples", response_model=List[DocumentSummary])
def load_sample_documents() -> List[DocumentSummary]:
    """Load bundled sample documentation files into the real RAG pipeline."""
    return document_store.load_sample_documents()


@router.get("", response_model=List[DocumentSummary])
def list_documents() -> List[DocumentSummary]:
    """List all uploaded and indexed documents."""
    return document_store.list_documents()


@router.get("/{doc_id}", response_model=DocumentDetail)
def get_document(doc_id: str) -> DocumentDetail:
    """Retrieve document metadata together with its extracted text chunks."""
    detail = document_store.get_document(doc_id)
    if detail is None:
        raise HTTPException(status_code=404, detail="Document not found.")
    return detail


@router.get("/{doc_id}/chunks", response_model=List[ChunkItem])
def get_document_chunks(doc_id: str) -> List[ChunkItem]:
    """Retrieve all text chunks generated for a document."""
    chunks = document_store.get_document_chunks(doc_id)
    if chunks is None:
        raise HTTPException(status_code=404, detail="Document not found.")
    return chunks


@router.delete("/{doc_id}", response_model=DeleteResponse)
def delete_document(doc_id: str) -> DeleteResponse:
    """Delete a document and rebuild the TF-IDF retrieval index."""
    filename = document_store.delete_document(doc_id)
    if filename is None:
        raise HTTPException(status_code=404, detail="Document not found.")
    return DeleteResponse(
        deleted_id=doc_id,
        filename=filename,
        message=f"Removed '{filename}' and refreshed the TF-IDF index.",
    )
