# DOCARG — Documentation-Oriented Augmentation & Retrieval Generation

**DOCARG** is a modular, full-stack Retrieval-Augmented Generation (RAG) web application that answers questions strictly from uploaded **PDF** and **TXT** documents using custom pure-Python NLP preprocessing, **TF-IDF** vector retrieval, cosine similarity ranking, and grounded extractive answer synthesis—with **no NLTK, no spaCy, and no dummy responses**.

---

## Key Features

- **PDF & TXT Upload**: Drag-and-drop multi-file uploader with server-side validation, 20 MB limit, and customizable chunk size and overlap.
- **Real Text Extraction**: Page-by-page PDF extraction (`pypdf`) and encoding-safe TXT extraction (UTF-8, CP1252, Latin-1).
- **Custom Lightweight NLP**: Pure-Python text normalization, hyphenated line-break repair, abbreviation-safe sentence segmentation, stopword removal, and rule-based suffix stemming (**no NLTK or spaCy**).
- **Sentence-Aware Overlapping Chunking**: Splits documents cleanly at sentence boundaries while preserving page numbers and chunk metadata.
- **TF-IDF Retrieval**: Unigram + bigram `TfidfVectorizer` with sublinear TF scaling, smooth IDF, and L2-normalized cosine similarity ranking.
- **Grounded RAG Generation**: Ranks candidate sentences using IDF-weighted query recall, phrase bigram bonuses, and question intent cues (`definition`, `procedure`, `list`, `reason`, `comparison`), deduplicates near-identical sentences with Jaccard filtering, and appends inline numeric citations (`[1]`, `[2]`).
- **Hallucination Prevention / Abstention**: Rejects low-similarity or low-coverage questions instead of inventing unsupported answers.
- **Interactive AI Dashboard**: Modern React.js 3-pane workspace with Document Library (search, scope filter, chunk inspector, delete), Chat Interface (dynamic suggestions, Top-K selector, inline citation chips), and live Source References panel (similarity bars, matched-term highlights, full-chunk toggle).
- **Persistent Storage**: Uploaded files and JSON metadata/chunk indexes persist on disk and automatically rebuild the TF-IDF matrix on startup, upload, or delete.

---

## Tech Stack

| Layer | Technologies |
| --- | --- |
| Backend | Python, FastAPI, Uvicorn, Pydantic, pypdf |
| NLP / Retrieval / RAG | Custom Python NLP (no NLTK/spaCy), scikit-learn TF-IDF, NumPy/SciPy cosine similarity, Grounded Extractive RAG |
| Frontend | React.js (Vite), HTML5, CSS3, JavaScript (ES Modules) |

---

## Project Structure

```text
DOCRAG PROJECT/
├── backend/
│   ├── app/
│   │   ├── main.py              # FastAPI app, CORS, route registration
│   │   ├── config.py            # Paths, chunking, TF-IDF & RAG thresholds
│   │   ├── schemas.py           # Pydantic request/response models
│   │   ├── core/
│   │   │   ├── nlp.py           # Pure-Python NLP (no NLTK/spaCy)
│   │   │   ├── extractor.py     # PDF & TXT extraction with page tracking
│   │   │   ├── chunker.py       # Sentence-aware overlapping chunker
│   │   │   ├── retriever.py     # TF-IDF indexing & cosine similarity search
│   │   │   └── rag.py           # Grounded RAG synthesis & abstention logic
│   │   ├── services/
│   │   │   └── store.py         # Persistent storage & live index manager
│   │   └── routes/
│   │       ├── health.py        # /api/health, /api/stats
│   │       ├── documents.py     # Upload, load samples, list, inspect, delete
│   │       └── chat.py          # /api/chat, /api/chat/suggestions
│   ├── sample_docs/             # Ready-to-index technical TXT documents
│   ├── data/                    # Runtime uploads & JSON index persistence
│   ├── tests/
│   │   └── test_pipeline.py     # Unit + FastAPI integration tests
│   └── requirements.txt
├── frontend/
│   ├── index.html
│   ├── package.json
│   ├── vite.config.js           # Dev proxy (/api -> localhost:8000)
│   └── src/
│       ├── main.jsx
│       ├── App.jsx
│       ├── api/client.js
│       ├── utils/format.js
│       ├── styles/
│       │   ├── variables.css
│       │   └── global.css
│       └── components/
│           ├── Icons.jsx
│           ├── Sidebar.jsx
│           ├── UploadModal.jsx
│           ├── DocumentPreview.jsx
│           ├── ChatPanel.jsx
│           ├── MessageBubble.jsx
│           └── ReferencesPanel.jsx
├── requirements.txt
└── README.md
```

---

## Setup & Run

### 1. Backend (FastAPI)

```bash
cd backend
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

- API Root: `http://127.0.0.1:8000`
- Interactive Swagger Docs: `http://127.0.0.1:8000/docs`

### 2. Frontend (React + Vite)

Open a second terminal:

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173` in your browser. Vite proxies `/api` requests directly to `http://127.0.0.1:8000`.

### 3. Production Build (Frontend)

```bash
cd frontend
npm run build
```

---

## API Overview

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/api/health` | Backend health check |
| `GET` | `/api/stats` | Document, chunk, word, and TF-IDF vocabulary counts |
| `POST` | `/api/documents/upload` | Upload PDF/TXT (`chunk_size`, `chunk_overlap` query params) |
| `POST` | `/api/documents/load-samples` | Index bundled sample TXT documentation |
| `GET` | `/api/documents` | List all indexed documents |
| `GET` | `/api/documents/{doc_id}` | Get document metadata and extracted chunks |
| `GET` | `/api/documents/{doc_id}/chunks` | Get only the chunks for a document |
| `DELETE` | `/api/documents/{doc_id}` | Delete a document and rebuild the TF-IDF index |
| `POST` | `/api/chat` | Ask a question (`question`, `top_k`, optional `doc_ids`) |
| `GET` | `/api/chat/suggestions` | Generate prompt suggestions from indexed documents |

---

## Running Tests

From the `backend/` directory:

```bash
python -m unittest discover -s tests -v
```
