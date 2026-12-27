"""Text extraction for PDF and TXT documents."""

from dataclasses import dataclass
from pathlib import Path
from typing import List

from app.core.nlp import clean_text


@dataclass
class ExtractedPage:
    """Represents text extracted from a single document page."""

    page_number: int
    text: str


def extract_text_from_txt(file_path: Path) -> List[ExtractedPage]:
    """Read and clean text from a .txt file with encoding fallbacks."""
    raw_bytes = file_path.read_bytes()
    if not raw_bytes.strip():
        raise ValueError("The uploaded TXT file is empty.")

    content = ""
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            content = raw_bytes.decode(encoding)
            break
        except UnicodeDecodeError:
            continue

    # Respect form-feed page breaks if present
    raw_pages = content.split("\f")
    pages: List[ExtractedPage] = []
    for idx, page_text in enumerate(raw_pages, start=1):
        cleaned = clean_text(page_text)
        if cleaned:
            pages.append(ExtractedPage(page_number=idx, text=cleaned))

    if not pages:
        raise ValueError("No readable text could be extracted from the TXT file.")
    return pages


def extract_text_from_pdf(file_path: Path) -> List[ExtractedPage]:
    """Extract cleaned page-by-page text from a .pdf file using pypdf."""
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise RuntimeError(
            "pypdf is required to extract PDF text. Install dependencies from requirements.txt."
        ) from exc

    try:
        reader = PdfReader(str(file_path))
    except Exception as exc:
        raise ValueError(f"Could not open PDF file: {exc}") from exc

    if reader.is_encrypted:
        try:
            result = reader.decrypt("")
            if result == 0:
                raise ValueError("Encrypted PDF files with a password are not supported.")
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError("Encrypted PDF files are not supported.") from exc

    if not reader.pages:
        raise ValueError("The uploaded PDF contains no pages.")

    pages: List[ExtractedPage] = []
    for page_num, page in enumerate(reader.pages, start=1):
        raw_text = page.extract_text() or ""
        cleaned = clean_text(raw_text)
        if cleaned:
            pages.append(ExtractedPage(page_number=page_num, text=cleaned))

    if not pages:
        raise ValueError(
            "No extractable text found in the PDF. It may be scanned or image-only."
        )

    return pages


def extract_document(file_path: Path) -> List[ExtractedPage]:
    """Dispatch document extraction based on file extension."""
    suffix = file_path.suffix.lower()
    if suffix == ".txt":
        return extract_text_from_txt(file_path)
    if suffix == ".pdf":
        return extract_text_from_pdf(file_path)
    raise ValueError(f"Unsupported file format '{suffix}'. Only PDF and TXT are supported.")
