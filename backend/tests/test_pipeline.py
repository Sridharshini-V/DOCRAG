"""Automated unit and API integration tests for DOCARG."""

import io
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.chunker import chunk_pages
from app.core.extractor import ExtractedPage, extract_text_from_txt
from app.core.nlp import (
    clean_text,
    detect_query_intent,
    extract_key_terms,
    light_stem,
    split_sentences,
    tokenize,
)
from app.core.rag import RAGEngine
from app.core.retriever import TfidfRetriever
from app.main import create_app
from app.services import store as store_module


class TestCustomNLP(unittest.TestCase):
    def test_clean_text_fixes_hyphen_breaks_and_whitespace(self):
        raw = "Documen-\ntation   is\u00a0very\tuseful.\n\n\n\nNew   paragraph."
        self.assertEqual(clean_text(raw), "Documentation is very useful.\n\nNew paragraph.")

    def test_split_sentences_protects_abbreviations(self):
        text = "Dr. Smith tested e.g. TF-IDF models. The results were accurate."
        sentences = split_sentences(text)
        self.assertEqual(len(sentences), 2)
        self.assertTrue(sentences[0].startswith("Dr. Smith"))
        self.assertTrue(sentences[1].startswith("The results"))

    def test_stemming_and_stopwords(self):
        self.assertEqual(light_stem("documents"), "document")
        self.assertEqual(light_stem("access"), "access")
        self.assertEqual(light_stem("process"), "process")
        self.assertEqual(light_stem("queries"), "query")
        tokens = tokenize("What are the fastest algorithms for indexing documents?")
        self.assertNotIn("what", tokens)
        self.assertNotIn("the", tokens)
        self.assertNotIn("document", tokens)
        self.assertIn("algorithm", tokens)
        self.assertIn("index", tokens)

    def test_detect_query_intent(self):
        self.assertEqual(detect_query_intent("What is TF-IDF?"), "definition")
        self.assertEqual(detect_query_intent("How to upload PDF files?"), "procedure")
        self.assertEqual(detect_query_intent("List the security features"), "list")
        self.assertEqual(detect_query_intent("Why does DOCARG abstain?"), "reason")

    def test_extract_key_terms(self):
        terms = extract_key_terms("TF-IDF retrieval uses retrieval vectors and cosine similarity.", top_n=3)
        self.assertIn("retrieval", terms)


class TestChunkingAndRAG(unittest.TestCase):
    def test_chunk_pages_with_overlap_and_rag_answers(self):
        pages = [
            ExtractedPage(
                page_number=1,
                text=(
                    "DOCARG uses TF-IDF vectorization with unigrams and bigrams to retrieve "
                    "the most relevant chunks from uploaded PDF and TXT documentation. "
                    "The default chunk size is 600 characters with 120 characters of overlap. "
                    "Overlap ensures that facts spanning chunk boundaries are not lost during indexing."
                ),
            ),
            ExtractedPage(
                page_number=2,
                text=(
                    "To prevent hallucinations, DOCARG applies a minimum cosine similarity threshold "
                    "of 0.12 and verifies query term coverage. When documents do not contain strong "
                    "evidence for a question, the system abstains and tells the user clearly."
                ),
            ),
        ]

        chunks = chunk_pages("doc1", "guide.txt", pages, chunk_size=220, chunk_overlap=50)
        self.assertGreaterEqual(len(chunks), 2)
        self.assertEqual(chunks[0].page_number, 1)

        retriever = TfidfRetriever()
        retriever.build_index(chunks)
        rag = RAGEngine(retriever)

        # Grounded question should succeed with inline citation
        supported = rag.answer("What is the default chunk size and overlap in DOCARG?")
        self.assertTrue(supported.supported)
        self.assertIn("600", supported.answer)
        self.assertIn("[1]", supported.answer)
        self.assertGreaterEqual(len(supported.references), 1)

        # Unsupported out-of-domain question should abstain
        unsupported = rag.answer("Who won the FIFA World Cup championship in 2022?")
        self.assertFalse(unsupported.supported)
        self.assertEqual(unsupported.reason, "no_matches")

        # Weak partial match (single accidental word "system" or "default") should abstain
        partial = rag.answer("What is the default planetary orbit of Jupiter?")
        self.assertFalse(partial.supported)

    def test_extract_txt_rejects_empty_file(self):
        with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            with self.assertRaises(ValueError):
                extract_text_from_txt(tmp_path)
        finally:
            tmp_path.unlink(missing_ok=True)


class TestFastAPIEndpoints(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="docarg_test_"))
        self.orig_uploads = store_module.UPLOADS_DIR
        self.orig_meta = store_module.METADATA_FILE
        self.orig_chunks = store_module.CHUNKS_FILE

        # Redirect store persistence to isolated temp directory
        store_module.UPLOADS_DIR = self.tmp_dir / "uploads"
        store_module.UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
        store_module.METADATA_FILE = self.tmp_dir / "documents.json"
        store_module.CHUNKS_FILE = self.tmp_dir / "chunks.json"

        # Reset in-memory store state
        store_module.document_store.documents = {}
        store_module.document_store.chunks = []
        store_module.document_store.retriever.build_index([])

        self.client = TestClient(create_app())

    def tearDown(self):
        store_module.UPLOADS_DIR = self.orig_uploads
        store_module.METADATA_FILE = self.orig_meta
        store_module.CHUNKS_FILE = self.orig_chunks
        store_module.document_store.documents = {}
        store_module.document_store.chunks = []
        store_module.document_store.retriever.build_index([])
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_health_and_empty_chat(self):
        res = self.client.get("/api/health")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json()["status"], "ok")

        chat_res = self.client.post("/api/chat", json={"question": "What is DOCARG?"})
        self.assertEqual(chat_res.status_code, 200)
        self.assertFalse(chat_res.json()["supported"])
        self.assertEqual(chat_res.json()["reason"], "empty_knowledge_base")

    def test_upload_txt_inspect_chat_and_delete(self):
        content = (
            b"API Security Guidelines\n\n"
            b"Access tokens must expire after 15 to 60 minutes. "
            b"Refresh tokens should be rotated on every use and stored in HTTP-only Secure cookies. "
            b"Rate limiting enforces 10 uploads per minute and 60 query requests per minute.\n"
        )
        upload_res = self.client.post(
            "/api/documents/upload",
            files={"file": ("security.txt", io.BytesIO(content), "text/plain")},
        )
        self.assertEqual(upload_res.status_code, 201)
        doc_id = upload_res.json()["document"]["id"]

        # List & stats
        list_res = self.client.get("/api/documents")
        self.assertEqual(len(list_res.json()), 1)
        stats_res = self.client.get("/api/stats")
        self.assertEqual(stats_res.json()["document_count"], 1)
        self.assertGreater(stats_res.json()["vocabulary_size"], 5)

        # Inspect chunks
        detail_res = self.client.get(f"/api/documents/{doc_id}")
        self.assertEqual(detail_res.status_code, 200)
        self.assertGreaterEqual(len(detail_res.json()["chunks"]), 1)

        # Grounded chat
        chat_res = self.client.post(
            "/api/chat",
            json={"question": "How long before access tokens expire?"},
        )
        self.assertEqual(chat_res.status_code, 200)
        body = chat_res.json()
        self.assertTrue(body["supported"])
        self.assertIn("15 to 60 minutes", body["answer"])
        self.assertEqual(body["references"][0]["filename"], "security.txt")

        # Unsupported chat
        bad_res = self.client.post(
            "/api/chat",
            json={"question": "What is the recipe for chocolate lava cake?"},
        )
        self.assertFalse(bad_res.json()["supported"])

        # Delete
        del_res = self.client.delete(f"/api/documents/{doc_id}")
        self.assertEqual(del_res.status_code, 200)
        self.assertEqual(self.client.get("/api/documents").json(), [])

    def test_upload_rejects_unsupported_extension(self):
        res = self.client.post(
            "/api/documents/upload",
            files={"file": ("notes.docx", io.BytesIO(b"hello"), "application/octet-stream")},
        )
        self.assertEqual(res.status_code, 400)

    def test_upload_real_pdf_and_chat(self):
        # Construct a minimal valid single-page PDF with real extractable text
        stream = (
            b"BT /F1 12 Tf 72 720 Td "
            b"(DOCARG supports PDF document extraction using pypdf with page numbers.) Tj ET"
        )
        objects = [
            b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
            b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
            (
                b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>\nendobj\n"
            ),
            (
                f"4 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode("ascii")
                + stream
                + b"\nendstream\nendobj\n"
            ),
            b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
        ]
        pdf = bytearray(b"%PDF-1.4\n")
        offsets = [0]
        for obj in objects:
            offsets.append(len(pdf))
            pdf.extend(obj)
        xref_pos = len(pdf)
        pdf.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
        pdf.extend(b"0000000000 65535 f \n")
        for off in offsets[1:]:
            pdf.extend(f"{off:010d} 00000 n \n".encode("ascii"))
        pdf.extend(
            f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode(
                "ascii"
            )
        )

        upload_res = self.client.post(
            "/api/documents/upload",
            files={"file": ("manual.pdf", io.BytesIO(bytes(pdf)), "application/pdf")},
        )
        self.assertEqual(upload_res.status_code, 201)
        self.assertEqual(upload_res.json()["document"]["file_type"], "PDF")
        self.assertEqual(upload_res.json()["document"]["page_count"], 1)

        chat_res = self.client.post(
            "/api/chat",
            json={"question": "How does DOCARG extract PDF documents?"},
        )
        self.assertEqual(chat_res.status_code, 200)
        body = chat_res.json()
        self.assertTrue(body["supported"])
        self.assertIn("pypdf", body["answer"])
        self.assertEqual(body["references"][0]["page_number"], 1)

    def test_load_samples_and_suggestions(self):
        res = self.client.post("/api/documents/load-samples")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(len(res.json()), 2)

        sugg = self.client.get("/api/chat/suggestions")
        self.assertEqual(sugg.status_code, 200)
        self.assertGreaterEqual(len(sugg.json()["suggestions"]), 2)

        # Cross-document query with doc filter
        docs = self.client.get("/api/documents").json()
        sec_doc = next(d for d in docs if "security" in d["filename"])
        chat_res = self.client.post(
            "/api/chat",
            json={
                "question": "What are the rate limiting rules?",
                "doc_ids": [sec_doc["id"]],
            },
        )
        body = chat_res.json()
        self.assertTrue(body["supported"])
        self.assertIn("10 uploads", body["answer"])
        self.assertTrue(all(r["doc_id"] == sec_doc["id"] for r in body["references"]))


if __name__ == "__main__":
    unittest.main()
