"""TF-IDF document chunk retriever built with scikit-learn and custom NLP."""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app.core.chunker import TextChunk
from app.core.nlp import light_stem, raw_tokenize, tokenize


@dataclass
class RetrievedChunk:
    """A chunk scored and matched against a user query."""

    chunk: TextChunk
    score: float
    matched_terms: List[str] = field(default_factory=list)
    matched_stems: Set[str] = field(default_factory=set)
    query_coverage: float = 0.0


def _tfidf_tokenizer(text: str) -> List[str]:
    """Tokenizer hook for TfidfVectorizer using DOCARG's custom NLP pipeline."""
    return tokenize(text, remove_stopwords=True, stem=True)


class TfidfRetriever:
    """Maintains an in-memory TF-IDF matrix over all document chunks."""

    def __init__(self) -> None:
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.tfidf_matrix = None
        self.chunks: List[TextChunk] = []
        self.vocabulary_size: int = 0

    def build_index(self, chunks: Sequence[TextChunk]) -> None:
        """Rebuild the TF-IDF index from the supplied list of chunks."""
        self.chunks = list(chunks)
        if not self.chunks:
            self.vectorizer = None
            self.tfidf_matrix = None
            self.vocabulary_size = 0
            return

        corpus = [c.text for c in self.chunks]
        vectorizer = TfidfVectorizer(
            tokenizer=_tfidf_tokenizer,
            token_pattern=None,
            lowercase=False,
            ngram_range=(1, 2),
            sublinear_tf=True,
            smooth_idf=True,
            norm="l2",
            min_df=1,
        )

        try:
            matrix = vectorizer.fit_transform(corpus)
        except ValueError:
            # Occurs only if all chunks contained exclusively stopwords/punctuation
            self.vectorizer = None
            self.tfidf_matrix = None
            self.vocabulary_size = 0
            return

        self.vectorizer = vectorizer
        self.tfidf_matrix = matrix
        self.vocabulary_size = len(vectorizer.vocabulary_)

    def get_idf_map(self) -> Dict[str, float]:
        """Return mapping from vocabulary term/ngram to its IDF weight."""
        if self.vectorizer is None:
            return {}
        vocab = self.vectorizer.vocabulary_
        idf_values = self.vectorizer.idf_
        return {term: float(idf_values[idx]) for term, idx in vocab.items()}

    def search(
        self,
        query: str,
        top_k: int = 5,
        doc_ids: Optional[Sequence[str]] = None,
    ) -> List[RetrievedChunk]:
        """Retrieve top-k chunks most similar to the query via TF-IDF cosine similarity."""
        if not self.chunks or self.vectorizer is None or self.tfidf_matrix is None:
            return []

        query_stems = tokenize(query, remove_stopwords=True, stem=True)
        unique_query_stems = set(query_stems)
        if not unique_query_stems:
            return []

        query_vec = self.vectorizer.transform([query])
        if query_vec.nnz == 0:
            return []

        similarities = cosine_similarity(query_vec, self.tfidf_matrix).ravel()
        allowed_docs = set(doc_ids) if doc_ids else None

        ranked_indices = np.argsort(similarities)[::-1]
        results: List[RetrievedChunk] = []

        for idx in ranked_indices:
            score = float(similarities[idx])
            if score <= 0.0:
                break

            chunk = self.chunks[idx]
            if allowed_docs is not None and chunk.doc_id not in allowed_docs:
                continue

            # Identify human-readable surface words in the chunk matching query stems
            matched_surface: List[str] = []
            matched_stems: Set[str] = set()
            seen_surface: Set[str] = set()

            for surface in raw_tokenize(chunk.text):
                stem = light_stem(surface)
                if stem in unique_query_stems:
                    matched_stems.add(stem)
                    if surface not in seen_surface:
                        seen_surface.add(surface)
                        matched_surface.append(surface)

            coverage = len(matched_stems) / len(unique_query_stems)
            results.append(
                RetrievedChunk(
                    chunk=chunk,
                    score=round(score, 4),
                    matched_terms=matched_surface,
                    matched_stems=matched_stems,
                    query_coverage=round(coverage, 4),
                )
            )
            if len(results) >= top_k:
                break

        return results
