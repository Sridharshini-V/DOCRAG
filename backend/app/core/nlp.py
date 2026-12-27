"""Lightweight pure-Python NLP utilities for DOCARG.

Intentionally implemented without NLTK or spaCy to keep the stack minimal,
transparent, and deterministic.
"""

from collections import Counter
import re
from typing import List, Set


STOPWORDS: Set[str] = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by",
    "can", "could", "did", "do", "does", "doing", "done", "each", "either",
    "for", "from", "had", "has", "have", "having", "he", "her", "here", "hers",
    "him", "his", "how", "i", "if", "in", "into", "is", "it", "its", "itself",
    "just", "let", "may", "me", "might", "more", "most", "much", "must", "my",
    "no", "nor", "not", "now", "of", "on", "once", "only", "or", "other", "our",
    "ours", "out", "over", "own", "s", "same", "shall", "she", "should", "so",
    "some", "such", "t", "than", "that", "the", "their", "theirs", "them",
    "then", "there", "these", "they", "this", "those", "through", "to", "too",
    "under", "until", "up", "us", "very", "was", "we", "were", "what", "when",
    "where", "which", "while", "who", "whom", "whose", "why", "will", "with",
    "would", "you", "your", "yours", "about", "above", "across", "after",
    "again", "against", "all", "also", "am", "among", "any", "around", "because",
    "before", "below", "between", "both", "during", "even", "few", "further",
    "get", "give", "go", "like", "made", "make", "many", "new", "off", "one",
    "per", "really", "say", "see", "since", "still", "take", "tell", "use",
    "used", "using", "well", "whether", "within", "without", "yes", "yet",
    "please", "explain", "describe", "define", "list", "show", "give", "know",
    "mean", "means", "meaning", "work", "works", "according", "based", "document",
    "documents", "doc", "docs", "file", "files", "text", "mention", "mentions",
    "say", "says", "said", "does", "anything", "something", "everything",
}

# Abbreviations that should not trigger sentence splits
_ABBREVIATIONS = {
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "vs", "etc", "e.g", "i.e",
    "fig", "eq", "no", "vol", "pp", "al", "inc", "ltd", "co", "corp", "st",
    "approx", "est", "ref", "sec", "ch",
}

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)*")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_MULTI_SPACE_RE = re.compile(r"[ \t\f\v]+")
_HYPHEN_BREAK_RE = re.compile(r"([A-Za-z])-\s*\n\s*([A-Za-z])")
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def clean_text(text: str) -> str:
    """Normalize raw extracted text while preserving paragraph structure."""
    if not text:
        return ""

    # Normalize Unicode punctuation common in PDFs
    replacements = {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": " - ",
        "\u00a0": " ",
        "\u2022": "- ",
        "\ufb01": "fi",
        "\ufb02": "fl",
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)

    text = _CONTROL_RE.sub("", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Join words split across PDF line breaks (e.g., "documen-\ntation")
    text = _HYPHEN_BREAK_RE.sub(r"\1\2", text)

    lines = []
    for line in text.split("\n"):
        cleaned_line = _MULTI_SPACE_RE.sub(" ", line).strip()
        lines.append(cleaned_line)

    normalized = "\n".join(lines)
    normalized = _MULTI_NEWLINE_RE.sub("\n\n", normalized)
    return normalized.strip()


def split_paragraphs(text: str) -> List[str]:
    """Split normalized text into non-empty paragraphs."""
    cleaned = clean_text(text)
    if not cleaned:
        return []
    return [p.strip() for p in re.split(r"\n{2,}", cleaned) if p.strip()]


def split_sentences(text: str) -> List[str]:
    """Split text into sentences while respecting abbreviations and numbers."""
    if not text or not text.strip():
        return []

    # Collapse single line breaks inside paragraphs so wrapped lines stay one sentence
    blocks = re.split(r"\n{2,}", text.strip())
    sentences: List[str] = []

    for block in blocks:
        # Preserve explicit bullet/numbered list items as separate units
        raw_lines = [line.strip() for line in block.split("\n") if line.strip()]
        merged_segments: List[str] = []
        buffer = ""

        for line in raw_lines:
            is_bullet = bool(re.match(r"^(?:[-*•]|\d+[.)])\s+", line))
            if is_bullet:
                if buffer:
                    merged_segments.append(buffer.strip())
                    buffer = ""
                merged_segments.append(line)
            else:
                buffer = f"{buffer} {line}".strip() if buffer else line
        if buffer:
            merged_segments.append(buffer.strip())

        for seg in merged_segments:
            seg = _MULTI_SPACE_RE.sub(" ", seg).strip()
            if not seg:
                continue

            parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\-])", seg)
            current = ""
            for part in parts:
                part = part.strip()
                if not part:
                    continue
                if not current:
                    current = part
                    continue

                prev_word_match = re.search(r"([A-Za-z.]+)\.$", current)
                if prev_word_match:
                    token = prev_word_match.group(1).lower()
                    if token in _ABBREVIATIONS or len(token) == 1:
                        current = f"{current} {part}"
                        continue

                sentences.append(current)
                current = part

            if current:
                sentences.append(current)

    return [s for s in sentences if len(s.strip()) > 1]


def light_stem(word: str) -> str:
    """Apply lightweight rule-based English suffix stemming."""
    w = word.lower().strip()
    if len(w) <= 3 or w.isdigit():
        return w

    # Irregular/common endings first
    suffix_map = (
        ("ization", "iz"),
        ("ational", "at"),
        ("fulness", "ful"),
        ("ousness", "ous"),
        ("iveness", "iv"),
        ("ication", "ic"),
        ("alities", "al"),
        ("ities", "it"),
        ("ation", "at"),
        ("ition", "it"),
        ("ement", ""),
        ("ment", ""),
        ("ness", ""),
        ("ance", ""),
        ("ence", ""),
        ("able", ""),
        ("ible", ""),
        ("ting", "t"),
        ("ning", "n"),
        ("ring", "r"),
        ("ming", "m"),
        ("ping", "p"),
        ("ies", "y"),
        ("ied", "y"),
        ("ing", ""),
        ("ers", ""),
        ("ors", ""),
        ("ion", ""),
        ("ism", ""),
        ("ist", ""),
        ("ity", ""),
        ("ive", ""),
        ("ous", ""),
        ("ful", ""),
        ("est", ""),
        ("ed", ""),
        ("er", ""),
        ("or", ""),
        ("ly", ""),
        ("es", ""),
        ("s", ""),
    )

    for suffix, replacement in suffix_map:
        if w.endswith(suffix):
            # Do not strip trailing 's' from words ending in 'ss' (e.g., "access")
            if suffix == "s" and w.endswith("ss"):
                continue
            # Avoid mangling words like "does", "goes", or short verbs ending in "-es"
            if suffix == "es" and len(w) <= 5 and not w.endswith(("ches", "shes", "xes", "zes")):
                continue
            stem = w[: -len(suffix)] + replacement
            if len(stem) >= 3:
                # Normalize doubled consonants after stripping -ing/-ed (e.g. "runn" -> "run")
                if len(stem) >= 4 and stem[-1] == stem[-2] and stem[-1] not in {"l", "s", "z"}:
                    stem = stem[:-1]
                # Remove trailing silent 'e' consistently only for longer stems
                if len(stem) > 4 and stem.endswith("e"):
                    stem = stem[:-1]
                return stem

    if len(w) > 4 and w.endswith("e"):
        return w[:-1]

    return w


def raw_tokenize(text: str) -> List[str]:
    """Return lowercase surface word tokens without stopword removal or stemming."""
    if not text:
        return []
    return [tok.lower() for tok in _TOKEN_RE.findall(text)]


def tokenize(
    text: str,
    remove_stopwords: bool = True,
    stem: bool = True,
) -> List[str]:
    """Tokenize text into normalized NLP terms suitable for TF-IDF."""
    if not text:
        return []

    tokens: List[str] = []
    for match in _TOKEN_RE.findall(text):
        lower = match.lower()
        # Keep short meaningful acronyms/digits (e.g., "ai", "2", "3d"), drop single letters
        if len(lower) == 1 and not lower.isdigit():
            continue
        if remove_stopwords and lower in STOPWORDS:
            continue
        # Handle hyphenated terms by emitting whole token plus stem if useful
        if "-" in lower:
            parts = [p for p in lower.split("-") if p and (not remove_stopwords or p not in STOPWORDS)]
            for part in parts:
                if len(part) > 1 or part.isdigit():
                    tokens.append(light_stem(part) if stem else part)
        else:
            tokens.append(light_stem(lower) if stem else lower)

    return tokens


def extract_key_terms(text: str, top_n: int = 6) -> List[str]:
    """Extract readable top key terms (surface forms) from a document."""
    if not text:
        return []

    raw_counts: Counter = Counter()
    for match in _TOKEN_RE.findall(text):
        lower = match.lower()
        if len(lower) < 3 or lower.isdigit() or lower in STOPWORDS:
            continue
        if "-" in lower:
            continue
        raw_counts[lower] += 1

    return [term for term, _ in raw_counts.most_common(top_n)]


def detect_query_intent(query: str) -> str:
    """Classify the question intent to guide grounded answer formatting."""
    q = query.lower().strip()
    if re.search(r"^(?:what is|what are|define|definition of|explain what|meaning of)\b", q):
        return "definition"
    if re.search(r"\b(?:how to|how do|how does|steps|procedure|process|workflow|guide)\b", q):
        return "procedure"
    if re.search(r"\b(?:list|types of|kinds of|examples of|features|benefits|advantages|disadvantages|components)\b", q):
        return "list"
    if re.search(r"\b(?:why|reason|cause|purpose of)\b", q):
        return "reason"
    if re.search(r"\b(?:compare|difference|versus|vs\.?)\b", q):
        return "comparison"
    return "general"
