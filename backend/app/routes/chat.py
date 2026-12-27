"""Interactive RAG chatbot endpoints."""

from fastapi import APIRouter, HTTPException

from app.schemas import ChatRequest, ChatResponse, SuggestionsResponse
from app.services.store import document_store

router = APIRouter(prefix="/chat", tags=["Chat"])


@router.post("", response_model=ChatResponse)
def ask_question(payload: ChatRequest) -> ChatResponse:
    """Answer a user question strictly from uploaded documents via TF-IDF RAG."""
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    return document_store.chat(
        question=question,
        top_k=payload.top_k,
        doc_ids=payload.doc_ids,
        min_similarity=payload.min_similarity,
    )


@router.get("/suggestions", response_model=SuggestionsResponse)
def get_suggestions() -> SuggestionsResponse:
    """Return suggested starter questions derived from indexed documents."""
    return SuggestionsResponse(suggestions=document_store.get_suggestions())
