"""Application configuration for DOCARG."""

from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
UPLOADS_DIR = DATA_DIR / "uploads"
INDEX_DIR = DATA_DIR / "index"
SAMPLE_DOCS_DIR = BASE_DIR / "sample_docs"

METADATA_FILE = INDEX_DIR / "documents.json"
CHUNKS_FILE = INDEX_DIR / "chunks.json"

ALLOWED_EXTENSIONS = {".pdf", ".txt"}
MAX_FILE_SIZE_BYTES = 20 * 1024 * 1024  # 20 MB

# Chunking defaults
DEFAULT_CHUNK_SIZE = 600
DEFAULT_CHUNK_OVERLAP = 120
MIN_CHUNK_SIZE = 150
MAX_CHUNK_SIZE = 2000

# Retrieval & RAG defaults
DEFAULT_TOP_K = 5
MAX_TOP_K = 10
MIN_SIMILARITY_THRESHOLD = 0.12
STRONG_SIMILARITY_THRESHOLD = 0.28
HIGH_CONFIDENCE_THRESHOLD = 0.36
MAX_ANSWER_SENTENCES = 5
MIN_SENTENCE_SCORE = 0.15

# CORS origins for local React dev server
CORS_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
]

for directory in (UPLOADS_DIR, INDEX_DIR):
    directory.mkdir(parents=True, exist_ok=True)
