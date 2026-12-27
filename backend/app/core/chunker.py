"""Sentence-aware overlapping text chunker preserving page metadata."""

from dataclasses import dataclass
from typing import List

from app.config import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE
from app.core.extractor import ExtractedPage
from app.core.nlp import split_sentences


@dataclass
class TextChunk:
    """A single indexed chunk of a processed document."""

    chunk_id: str
    doc_id: str
    filename: str
    chunk_index: int
    page_number: int
    text: str
    word_count: int
    char_count: int


def _split_long_sentence(sentence: str, max_chars: int, overlap: int) -> List[str]:
    """Fallback splitter for single sentences longer than max_chars."""
    words = sentence.split()
    pieces: List[str] = []
    current_words: List[str] = []
    current_len = 0

    for word in words:
        addition = len(word) + (1 if current_words else 0)
        if current_words and current_len + addition > max_chars:
            pieces.append(" ".join(current_words))
            # Retain trailing words for overlap
            overlap_words: List[str] = []
            overlap_len = 0
            for prev_word in reversed(current_words):
                next_len = overlap_len + len(prev_word) + (1 if overlap_words else 0)
                if next_len > overlap:
                    break
                overlap_words.insert(0, prev_word)
                overlap_len = next_len
            current_words = overlap_words
            current_len = sum(len(w) for w in current_words) + max(0, len(current_words) - 1)

        current_words.append(word)
        current_len += len(word) + (1 if len(current_words) > 1 else 0)

    if current_words:
        pieces.append(" ".join(current_words))
    return pieces


def chunk_pages(
    doc_id: str,
    filename: str,
    pages: List[ExtractedPage],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> List[TextChunk]:
    """Split extracted document pages into overlapping sentence-aware chunks."""
    if chunk_overlap >= chunk_size:
        chunk_overlap = max(0, chunk_size // 4)

    chunks: List[TextChunk] = []
    chunk_idx = 0

    for page in pages:
        sentences = split_sentences(page.text)
        if not sentences:
            continue

        # Normalize overly long sentences so no chunk explodes in size
        expanded: List[str] = []
        for sent in sentences:
            if len(sent) > chunk_size:
                expanded.extend(_split_long_sentence(sent, chunk_size, chunk_overlap))
            else:
                expanded.append(sent)

        current_sentences: List[str] = []
        current_len = 0

        for sent in expanded:
            sent_len = len(sent)
            separator = 1 if current_sentences else 0

            if current_sentences and current_len + separator + sent_len > chunk_size:
                chunk_text = " ".join(current_sentences).strip()
                if chunk_text:
                    chunks.append(
                        TextChunk(
                            chunk_id=f"{doc_id}_c{chunk_idx}",
                            doc_id=doc_id,
                            filename=filename,
                            chunk_index=chunk_idx,
                            page_number=page.page_number,
                            text=chunk_text,
                            word_count=len(chunk_text.split()),
                            char_count=len(chunk_text),
                        )
                    )
                    chunk_idx += 1

                # Build overlap window from trailing sentences of previous chunk
                overlap_sentences: List[str] = []
                overlap_len = 0
                for prev in reversed(current_sentences):
                    next_len = overlap_len + len(prev) + (1 if overlap_sentences else 0)
                    if next_len > chunk_overlap and overlap_sentences:
                        break
                    overlap_sentences.insert(0, prev)
                    overlap_len = next_len
                    if overlap_len >= chunk_overlap:
                        break

                current_sentences = overlap_sentences
                current_len = sum(len(s) for s in current_sentences) + max(
                    0, len(current_sentences) - 1
                )

            current_sentences.append(sent)
            current_len += len(sent) + (1 if len(current_sentences) > 1 else 0)

        if current_sentences:
            chunk_text = " ".join(current_sentences).strip()
            if chunk_text:
                chunks.append(
                    TextChunk(
                        chunk_id=f"{doc_id}_c{chunk_idx}",
                        doc_id=doc_id,
                        filename=filename,
                        chunk_index=chunk_idx,
                        page_number=page.page_number,
                        text=chunk_text,
                        word_count=len(chunk_text.split()),
                        char_count=len(chunk_text),
                    )
                )
                chunk_idx += 1

    return chunks
