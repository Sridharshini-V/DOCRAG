"""Retrieval-Augmented Generation (RAG) engine for DOCARG.

Combines TF-IDF retrieval with strict grounding checks and extractive
sentence synthesis to generate accurate, cited answers while abstaining
whenever the uploaded documents do not support the question.
"""

from dataclasses import dataclass
import re
from typing import Dict, List, Optional, Sequence, Set, Tuple

from app.config import (
    DEFAULT_TOP_K,
    HIGH_CONFIDENCE_THRESHOLD,
    MAX_ANSWER_SENTENCES,
    MIN_SENTENCE_SCORE,
    MIN_SIMILARITY_THRESHOLD,
    STRONG_SIMILARITY_THRESHOLD,
)
from app.core.nlp import detect_query_intent, split_sentences, tokenize
from app.core.retriever import RetrievedChunk, TfidfRetriever
from app.schemas import ChatResponse, SourceReference


@dataclass
class _CandidateSentence:
    text: str
    ref_id: int
    chunk_id: str
    doc_id: str
    filename: str
    page_number: int
    chunk_score: float
    sentence_order: int
    score: float
    stems: Set[str]
    matched_stems: Set[str]


def _make_excerpt(text: str, matched_terms: List[str], max_len: int = 240) -> str:
    """Create a concise preview centered around the first matching term."""
    compact = re.sub(r"\s+", " ", text).strip()
    if len(compact) <= max_len:
        return compact

    start = 0
    lower = compact.lower()
    for term in matched_terms:
        pos = lower.find(term.lower())
        if pos != -1:
            start = max(0, pos - 60)
            break

    end = min(len(compact), start + max_len)
    if end == len(compact):
        start = max(0, end - max_len)

    snippet = compact[start:end].strip()
    if start > 0:
        snippet = "..." + snippet
    if end < len(compact):
        snippet = snippet + "..."
    return snippet


def _jaccard(a: Set[str], b: Set[str]) -> float:
    if not a or not b:
        return 0.0
    union = len(a | b)
    return len(a & b) / union if union else 0.0


def _intent_bonus(sentence: str, intent: str) -> float:
    """Boost sentences whose phrasing matches the user's question intent."""
    lower = sentence.lower()
    if intent == "definition":
        if re.search(r"\b(?:is a|is an|is the|are|refers to|defined as|means|stands for|represents)\b", lower):
            return 0.16
    elif intent == "procedure":
        if re.search(r"\b(?:first|second|third|then|next|finally|step|install|run|upload|configure|create|use)\b", lower):
            return 0.14
        if re.match(r"^(?:[-*•]|\d+[.)])\s+", sentence):
            return 0.14
    elif intent == "list":
        if re.match(r"^(?:[-*•]|\d+[.)])\s+", sentence) or ":" in sentence:
            return 0.15
        if re.search(r"\b(?:include|includes|including|consist|such as|types|features|components)\b", lower):
            return 0.12
    elif intent == "reason":
        if re.search(r"\b(?:because|due to|since|therefore|thus|so that|ensures|prevents|helps|reason|purpose)\b", lower):
            return 0.16
    elif intent == "comparison":
        if re.search(r"\b(?:whereas|however|unlike|while|compared to|instead|difference|both|better)\b", lower):
            return 0.15
    return 0.0


def _clean_sentence_for_display(sentence: str) -> str:
    """Trim leading list markers when embedding a sentence inline."""
    s = re.sub(r"\s+", " ", sentence).strip()
    return s


def _score_sentence(
    sentence: str,
    stems: List[str],
    query_stems: Set[str],
    query_bigrams: Set[str],
    idf_map: Dict[str, float],
    chunk_score: float,
    intent: str,
) -> Tuple[float, Set[str]]:
    """Compute a grounded relevance score for a single candidate sentence."""
    if not stems:
        return 0.0, set()

    stem_set = set(stems)
    matched = stem_set & query_stems
    if not matched:
        return 0.0, set()

    # IDF-weighted term recall (rare technical terms matter more than generic words)
    total_idf = sum(idf_map.get(t, 1.0) for t in query_stems) or 1.0
    matched_idf = sum(idf_map.get(t, 1.0) for t in matched)
    idf_recall = matched_idf / total_idf

    # Bigram overlap bonus for multi-word concepts (e.g., "cosine similarity", "api key")
    sent_bigrams = {f"{stems[i]} {stems[i + 1]}" for i in range(len(stems) - 1)}
    bigram_bonus = 0.0
    if query_bigrams:
        overlap = len(sent_bigrams & query_bigrams)
        if overlap:
            bigram_bonus = min(0.25, 0.14 * overlap)

    # Slight penalty for very short fragments (like bare headings)
    word_count = len(sentence.split())
    length_factor = 1.0
    if word_count < 5:
        length_factor = 0.55
    elif word_count > 65:
        length_factor = 0.9

    score = (
        0.50 * idf_recall
        + 0.30 * chunk_score
        + bigram_bonus
        + _intent_bonus(sentence, intent)
    ) * length_factor

    return score, matched


class RAGEngine:
    """Grounded Retrieval-Augmented Generation engine using TF-IDF."""

    def __init__(self, retriever: TfidfRetriever) -> None:
        self.retriever = retriever

    def answer(
        self,
        question: str,
        top_k: int = DEFAULT_TOP_K,
        doc_ids: Optional[Sequence[str]] = None,
        min_similarity: Optional[float] = None,
    ) -> ChatResponse:
        """Retrieve supporting chunks and synthesize a grounded, cited response."""
        threshold = (
            MIN_SIMILARITY_THRESHOLD if min_similarity is None else min_similarity
        )
        cleaned_question = question.strip()
        intent = detect_query_intent(cleaned_question)
        query_stem_list = tokenize(cleaned_question, remove_stopwords=True, stem=True)
        query_stems = set(query_stem_list)
        query_bigrams = {
            f"{query_stem_list[i]} {query_stem_list[i + 1]}"
            for i in range(len(query_stem_list) - 1)
        }

        if not self.retriever.chunks:
            return ChatResponse(
                question=cleaned_question,
                answer=(
                    "No documents have been uploaded yet. Please upload one or more "
                    "PDF or TXT files in the Document Library, then ask your question again."
                ),
                supported=False,
                confidence=0.0,
                confidence_level="none",
                intent=intent,
                references=[],
                retrieved_count=0,
                used_chunk_ids=[],
                query_terms=sorted(query_stems),
                reason="empty_knowledge_base",
            )

        if not query_stems:
            return ChatResponse(
                question=cleaned_question,
                answer=(
                    "Please enter a more specific question containing key terms from "
                    "your uploaded documents so I can retrieve relevant evidence."
                ),
                supported=False,
                confidence=0.0,
                confidence_level="none",
                intent=intent,
                references=[],
                retrieved_count=0,
                used_chunk_ids=[],
                query_terms=[],
                reason="no_query_terms",
            )

        retrieved = self.retriever.search(cleaned_question, top_k=top_k, doc_ids=doc_ids)

        if not retrieved:
            return ChatResponse(
                question=cleaned_question,
                answer=(
                    "I could not find any matching information in the selected documents "
                    "to answer this question. Please rephrase your question or upload "
                    "a document that covers this topic."
                ),
                supported=False,
                confidence=0.0,
                confidence_level="none",
                intent=intent,
                references=[],
                retrieved_count=0,
                used_chunk_ids=[],
                query_terms=sorted(query_stems),
                reason="no_matches",
            )

        # Build source reference objects only for chunks above a minimal display floor
        top_result = retrieved[0]
        references: List[SourceReference] = []
        for idx, item in enumerate(retrieved, start=1):
            references.append(
                SourceReference(
                    ref_id=idx,
                    chunk_id=item.chunk.chunk_id,
                    doc_id=item.chunk.doc_id,
                    filename=item.chunk.filename,
                    page_number=item.chunk.page_number,
                    chunk_index=item.chunk.chunk_index,
                    score=item.score,
                    matched_terms=item.matched_terms,
                    excerpt=_make_excerpt(item.chunk.text, item.matched_terms),
                    text=item.chunk.text,
                )
            )

        # Strict grounding check to prevent unsupported / hallucinated answers
        best_coverage = max(item.query_coverage for item in retrieved)
        best_matched_count = max(len(item.matched_stems) for item in retrieved)
        is_multi_term = len(query_stems) >= 2

        below_threshold = top_result.score < threshold
        weak_overlap = (
            is_multi_term
            and best_matched_count < 2
            and top_result.score < STRONG_SIMILARITY_THRESHOLD
        )
        single_term_weak = (not is_multi_term) and top_result.score < max(threshold, 0.14)

        if below_threshold or weak_overlap or single_term_weak:
            # Show references only when there is mild lexical similarity so users see what was checked
            visible_refs = [r for r in references if r.score >= 0.08][:3]
            return ChatResponse(
                question=cleaned_question,
                answer=(
                    "I cannot reliably answer this question based on the uploaded documents. "
                    "The retrieved passages do not contain strong enough evidence to support a factual response. "
                    "Try asking with terms that appear in your documentation or upload a more relevant file."
                ),
                supported=False,
                confidence=round(min(0.35, top_result.score), 3),
                confidence_level="low",
                intent=intent,
                references=visible_refs,
                retrieved_count=len(retrieved),
                used_chunk_ids=[],
                query_terms=sorted(query_stems),
                reason="insufficient_grounding" if below_threshold or single_term_weak else "low_term_coverage",
            )

        # Extract and score candidate sentences from qualifying chunks
        idf_map = self.retriever.get_idf_map()
        candidates: List[_CandidateSentence] = []
        qualifying_floor = max(threshold * 0.75, 0.08)

        for ref_idx, item in enumerate(retrieved, start=1):
            if item.score < qualifying_floor:
                continue
            chunk_sentences = split_sentences(item.chunk.text)
            for s_idx, sent in enumerate(chunk_sentences):
                s_stems = tokenize(sent, remove_stopwords=True, stem=True)
                s_score, matched = _score_sentence(
                    sentence=sent,
                    stems=s_stems,
                    query_stems=query_stems,
                    query_bigrams=query_bigrams,
                    idf_map=idf_map,
                    chunk_score=item.score,
                    intent=intent,
                )
                if s_score >= MIN_SENTENCE_SCORE:
                    candidates.append(
                        _CandidateSentence(
                            text=_clean_sentence_for_display(sent),
                            ref_id=ref_idx,
                            chunk_id=item.chunk.chunk_id,
                            doc_id=item.chunk.doc_id,
                            filename=item.chunk.filename,
                            page_number=item.chunk.page_number,
                            chunk_score=item.score,
                            sentence_order=s_idx,
                            score=s_score,
                            stems=set(s_stems),
                            matched_stems=matched,
                        )
                    )

        if not candidates:
            return ChatResponse(
                question=cleaned_question,
                answer=(
                    "The documents briefly mention related terms, but no clear sentence "
                    "directly answers your question. Please review the source references "
                    "or refine your query."
                ),
                supported=False,
                confidence=round(min(0.32, top_result.score), 3),
                confidence_level="low",
                intent=intent,
                references=references[:3],
                retrieved_count=len(retrieved),
                used_chunk_ids=[],
                query_terms=sorted(query_stems),
                reason="no_direct_sentence",
            )

        # MMR-style selection to maximize relevance while avoiding duplicate overlapping sentences
        candidates.sort(key=lambda c: c.score, reverse=True)
        selected: List[_CandidateSentence] = []
        covered_stems: Set[str] = set()

        # Always keep the top candidate
        first = candidates[0]
        selected.append(first)
        covered_stems |= first.matched_stems

        for cand in candidates[1:]:
            if len(selected) >= MAX_ANSWER_SENTENCES:
                break
            # Skip near-duplicates from overlapping chunks
            if any(_jaccard(cand.stems, s.stems) >= 0.62 for s in selected):
                continue
            # Prefer sentences that add new query terms or meet high relevance
            new_terms = cand.matched_stems - covered_stems
            if new_terms or cand.score >= first.score * 0.62:
                selected.append(cand)
                covered_stems |= cand.matched_stems

        # Sort selected sentences by ref rank then document order for smooth reading
        selected.sort(key=lambda c: (c.ref_id, c.sentence_order))

        answer_text = _format_grounded_answer(selected, intent)
        used_chunk_ids = list(dict.fromkeys(s.chunk_id for s in selected))
        used_ref_ids = set(s.ref_id for s in selected)

        # Keep references focused on relevant chunks, prioritizing those cited in the answer
        active_refs = [
            ref for ref in references if ref.ref_id in used_ref_ids or ref.score >= qualifying_floor
        ]

        # Calculate overall grounded confidence score in [0, 1]
        combined_coverage = len(covered_stems) / len(query_stems)
        raw_conf = 0.50 * min(1.0, top_result.score / 0.55) + 0.35 * combined_coverage + 0.15 * min(1.0, best_coverage)
        confidence = round(max(0.0, min(0.99, raw_conf)), 3)

        if top_result.score >= HIGH_CONFIDENCE_THRESHOLD and combined_coverage >= 0.6:
            level = "high"
        elif confidence >= 0.45:
            level = "medium"
        else:
            level = "low"

        return ChatResponse(
            question=cleaned_question,
            answer=answer_text,
            supported=True,
            confidence=confidence,
            confidence_level=level,
            intent=intent,
            references=active_refs,
            retrieved_count=len(retrieved),
            used_chunk_ids=used_chunk_ids,
            query_terms=sorted(query_stems),
            reason=None,
        )


def _format_grounded_answer(selected: List[_CandidateSentence], intent: str) -> str:
    """Format selected grounded sentences with inline numeric citations."""
    if not selected:
        return ""

    # Deduplicate trailing punctuation artifacts and format cleanly
    formatted_items: List[Tuple[str, int]] = []
    for sent in selected:
        text = sent.text.strip()
        # Strip leading bullet marker for uniform formatting
        cleaned = re.sub(r"^(?:[-*•])\s+", "", text).strip()
        if not cleaned.endswith((".", "!", "?", ":")):
            cleaned += "."
        formatted_items.append((cleaned, sent.ref_id))

    if intent in {"list", "procedure"} and len(formatted_items) >= 2:
        intro = (
            "Based on the uploaded documents, here are the relevant steps and details:"
            if intent == "procedure"
            else "Based on the uploaded documents, the key points are:"
        )
        bullets = [f"- {text} [{ref_id}]" for text, ref_id in formatted_items]
        return intro + "\n\n" + "\n".join(bullets)

    # Concise grounded paragraph for definition, reason, comparison, or general questions
    parts = [f"{text} [{ref_id}]" for text, ref_id in formatted_items]
    return " ".join(parts)
