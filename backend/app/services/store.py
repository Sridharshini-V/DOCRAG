"""Persistent document store and TF-IDF index manager for DOCARG."""

from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from threading import Lock
from typing import Dict, List, Optional
from uuid import uuid4

from app.config import (
    ALLOWED_EXTENSIONS,
    CHUNKS_FILE,
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    MAX_FILE_SIZE_BYTES,
    METADATA_FILE,
    SAMPLE_DOCS_DIR,
    UPLOADS_DIR,
)
from app.core.chunker import TextChunk, chunk_pages
from app.core.extractor import extract_document
from app.core.nlp import extract_key_terms
from app.core.rag import RAGEngine
from app.core.retriever import TfidfRetriever
from app.schemas import (
    ChatResponse,
    ChunkItem,
    DocumentDetail,
    DocumentSummary,
    StatsResponse,
)


def _safe_filename(original_name: str) -> str:
    """Keep a readable, path-traversal-safe display filename."""
    name = Path(original_name).name.strip()
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name)
    return name or "document.txt"


def _write_json_atomic(path: Path, payload: object) -> None:
    """Write JSON atomically via a temporary sibling file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_path.replace(path)


class DocumentStore:
    """Coordinates document persistence, chunking, TF-IDF indexing, and RAG queries."""

    def __init__(self) -> None:
        self._lock = Lock()
        self.documents: Dict[str, Dict] = {}
        self.chunks: List[TextChunk] = []
        self.retriever = TfidfRetriever()
        self.rag = RAGEngine(self.retriever)
        self._load_state()

    def _load_state(self) -> None:
        """Load persisted documents and chunks from disk and build the TF-IDF index."""
        with self._lock:
            if METADATA_FILE.exists():
                try:
                    raw_docs = json.loads(METADATA_FILE.read_text(encoding="utf-8"))
                    if isinstance(raw_docs, list):
                        self.documents = {item["id"]: item for item in raw_docs if "id" in item}
                except (json.JSONDecodeError, OSError):
                    self.documents = {}

            if CHUNKS_FILE.exists():
                try:
                    raw_chunks = json.loads(CHUNKS_FILE.read_text(encoding="utf-8"))
                    if isinstance(raw_chunks, list):
                        self.chunks = [
                            TextChunk(**c)
                            for c in raw_chunks
                            if c.get("doc_id") in self.documents
                        ]
                except (json.JSONDecodeError, OSError, TypeError):
                    self.chunks = []

            self.retriever.build_index(self.chunks)

    def _save_state_locked(self) -> None:
        """Persist current documents and chunks (caller must hold self._lock)."""
        doc_list = list(self.documents.values())
        doc_list.sort(key=lambda d: d.get("uploaded_at", ""), reverse=True)
        _write_json_atomic(METADATA_FILE, doc_list)
        _write_json_atomic(CHUNKS_FILE, [asdict(c) for c in self.chunks])

    def _to_summary(self, record: Dict) -> DocumentSummary:
        return DocumentSummary(
            id=record["id"],
            filename=record["filename"],
            file_type=record["file_type"],
            size_bytes=record["size_bytes"],
            page_count=record["page_count"],
            chunk_count=record["chunk_count"],
            word_count=record["word_count"],
            char_count=record["char_count"],
            uploaded_at=record["uploaded_at"],
            key_terms=record.get("key_terms", []),
        )

    def ingest_bytes(
        self,
        original_filename: str,
        raw_bytes: bytes,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    ) -> DocumentSummary:
        """Validate, save, extract, chunk, and index a PDF or TXT document."""
        display_name = _safe_filename(original_filename)
        suffix = Path(display_name).suffix.lower()

        if suffix not in ALLOWED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file type '{suffix or 'unknown'}'. Please upload a PDF or TXT file."
            )
        if not raw_bytes:
            raise ValueError("The uploaded file is empty.")
        if len(raw_bytes) > MAX_FILE_SIZE_BYTES:
            limit_mb = MAX_FILE_SIZE_BYTES // (1024 * 1024)
            raise ValueError(f"File exceeds the {limit_mb} MB upload limit.")

        doc_id = uuid4().hex[:12]
        stored_path = UPLOADS_DIR / f"{doc_id}{suffix}"
        stored_path.write_bytes(raw_bytes)

        try:
            pages = extract_document(stored_path)
            doc_chunks = chunk_pages(
                doc_id=doc_id,
                filename=display_name,
                pages=pages,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
            if not doc_chunks:
                raise ValueError("Could not generate text chunks from the document.")
        except Exception:
            if stored_path.exists():
                stored_path.unlink(missing_ok=True)
            raise

        full_text = "\n\n".join(page.text for page in pages)
        record = {
            "id": doc_id,
            "filename": display_name,
            "stored_filename": stored_path.name,
            "file_type": suffix.lstrip(".").upper(),
            "size_bytes": len(raw_bytes),
            "page_count": len(pages),
            "chunk_count": len(doc_chunks),
            "word_count": len(full_text.split()),
            "char_count": len(full_text),
            "uploaded_at": datetime.now(timezone.utc).isoformat(),
            "key_terms": extract_key_terms(full_text, top_n=6),
        }

        with self._lock:
            self.documents[doc_id] = record
            self.chunks.extend(doc_chunks)
            self.retriever.build_index(self.chunks)
            self._save_state_locked()

        return self._to_summary(record)

    def load_sample_documents(self) -> List[DocumentSummary]:
        """Ingest bundled sample TXT docs that are not already loaded by filename."""
        if not SAMPLE_DOCS_DIR.exists():
            return []

        existing_names = {d["filename"].lower() for d in self.documents.values()}
        loaded: List[DocumentSummary] = []

        for sample_path in sorted(SAMPLE_DOCS_DIR.glob("*.txt")):
            if sample_path.name.lower() in existing_names:
                continue
            summary = self.ingest_bytes(sample_path.name, sample_path.read_bytes())
            loaded.append(summary)

        return loaded

    def list_documents(self) -> List[DocumentSummary]:
        """Return all indexed documents sorted newest first."""
        with self._lock:
            items = list(self.documents.values())
        items.sort(key=lambda d: d.get("uploaded_at", ""), reverse=True)
        return [self._to_summary(item) for item in items]

    def get_document(self, doc_id: str) -> Optional[DocumentDetail]:
        """Return metadata plus all chunks for a single document."""
        with self._lock:
            record = self.documents.get(doc_id)
            if not record:
                return None
            doc_chunks = [
                ChunkItem(**asdict(c)) for c in self.chunks if c.doc_id == doc_id
            ]
        summary = self._to_summary(record)
        return DocumentDetail(**summary.model_dump(), chunks=doc_chunks)

    def get_document_chunks(self, doc_id: str) -> Optional[List[ChunkItem]]:
        """Return chunks belonging to the specified document."""
        with self._lock:
            if doc_id not in self.documents:
                return None
            return [ChunkItem(**asdict(c)) for c in self.chunks if c.doc_id == doc_id]

    def delete_document(self, doc_id: str) -> Optional[str]:
        """Delete a document, its stored file, and its chunks, then reindex."""
        with self._lock:
            record = self.documents.pop(doc_id, None)
            if not record:
                return None

            stored_name = record.get("stored_filename")
            if stored_name:
                file_path = UPLOADS_DIR / stored_name
                if file_path.exists():
                    file_path.unlink(missing_ok=True)

            self.chunks = [c for c in self.chunks if c.doc_id != doc_id]
            self.retriever.build_index(self.chunks)
            self._save_state_locked()
            return record["filename"]

    def get_stats(self) -> StatsResponse:
        """Return aggregate knowledge-base statistics."""
        with self._lock:
            doc_count = len(self.documents)
            chunk_count = len(self.chunks)
            total_words = sum(d.get("word_count", 0) for d in self.documents.values())
            vocab_size = self.retriever.vocabulary_size
        return StatsResponse(
            document_count=doc_count,
            chunk_count=chunk_count,
            total_words=total_words,
            vocabulary_size=vocab_size,
            supported_extensions=["PDF", "TXT"],
        )

    def get_suggestions(self, max_items: int = 4) -> List[str]:
        """Generate grounded starter prompts from indexed documents' key terms."""
        with self._lock:
            docs = list(self.documents.values())

        if not docs:
            return []

        suggestions: List[str] = []
        seen_terms = set()

        for doc in docs:
            terms = [t for t in doc.get("key_terms", []) if t not in seen_terms]
            if terms:
                primary = terms[0]
                seen_terms.add(primary)
                suggestions.append(f"What does {doc['filename']} explain about {primary}?")
            if len(terms) >= 2 and len(suggestions) < max_items:
                secondary = terms[1]
                seen_terms.add(secondary)
                suggestions.append(f"List the key points regarding {primary} and {secondary}.")
            if len(suggestions) >= max_items:
                break

        return suggestions[:max_items]

    def chat(
        self,
        question: str,
        top_k: int = 5,
        doc_ids: Optional[List[str]] = None,
        min_similarity: Optional[float] = None,
    ) -> ChatResponse:
        """Run the RAG pipeline over the currently indexed documents."""
        with self._lock:
            valid_doc_ids = None
            if doc_ids is not None:
                valid_doc_ids = [did for did in doc_ids if did in self.documents]
                if not valid_doc_ids and doc_ids:
                    return ChatResponse(
                        question=question.strip(),
                        answer="None of the selected documents are currently available in the library.",
                        supported=False,
                        confidence=0.0,
                        confidence_level="none",
                        intent="general",
                        references=[],
                        retrieved_count=0,
                        used_chunk_ids=[],
                        query_terms=[],
                        reason="no_selected_documents",
                    )
            return self.rag.answer(
                question=question,
                top_k=top_k,
                doc_ids=valid_doc_ids,
                min_similarity=min_similarity,
            )


document_store = DocumentStore()
