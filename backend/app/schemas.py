"""Pydantic schemas for DOCARG API requests and responses."""

from typing import List, Optional
from pydantic import BaseModel, Field


class DocumentSummary(BaseModel):
    id: str
    filename: str
    file_type: str
    size_bytes: int
    page_count: int
    chunk_count: int
    word_count: int
    char_count: int
    uploaded_at: str
    key_terms: List[str] = Field(default_factory=list)


class ChunkItem(BaseModel):
    chunk_id: str
    doc_id: str
    filename: str
    chunk_index: int
    page_number: int
    text: str
    word_count: int
    char_count: int


class DocumentDetail(DocumentSummary):
    chunks: List[ChunkItem] = Field(default_factory=list)


class UploadResponse(BaseModel):
    document: DocumentSummary
    message: str


class DeleteResponse(BaseModel):
    deleted_id: str
    filename: str
    message: str


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=10)
    doc_ids: Optional[List[str]] = None
    min_similarity: Optional[float] = Field(default=None, ge=0.0, le=1.0)


class SourceReference(BaseModel):
    ref_id: int
    chunk_id: str
    doc_id: str
    filename: str
    page_number: int
    chunk_index: int
    score: float
    matched_terms: List[str] = Field(default_factory=list)
    excerpt: str
    text: str


class ChatResponse(BaseModel):
    question: str
    answer: str
    supported: bool
    confidence: float
    confidence_level: str
    intent: str
    references: List[SourceReference] = Field(default_factory=list)
    retrieved_count: int
    used_chunk_ids: List[str] = Field(default_factory=list)
    query_terms: List[str] = Field(default_factory=list)
    reason: Optional[str] = None


class StatsResponse(BaseModel):
    document_count: int
    chunk_count: int
    total_words: int
    vocabulary_size: int
    supported_extensions: List[str]


class SuggestionsResponse(BaseModel):
    suggestions: List[str]
