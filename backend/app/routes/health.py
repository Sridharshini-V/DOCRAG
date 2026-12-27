"""Health and knowledge-base statistics endpoints."""

from fastapi import APIRouter

from app.schemas import StatsResponse
from app.services.store import document_store

router = APIRouter(tags=["System"])


@router.get("/health")
def health_check() -> dict:
    """Simple health probe for the backend API."""
    return {"status": "ok", "service": "DOCARG API"}


@router.get("/stats", response_model=StatsResponse)
def get_stats() -> StatsResponse:
    """Return live document, chunk, word, and vocabulary statistics."""
    return document_store.get_stats()
