import React, { useMemo, useState } from "react";
import { formatFileSize } from "../utils/format.js";
import {
  IconBrand,
  IconEye,
  IconFile,
  IconSearch,
  IconSpark,
  IconTrash,
  IconUpload,
} from "./Icons.jsx";

export default function Sidebar({
  apiOnline,
  stats,
  documents,
  selectedDocIds,
  onToggleDoc,
  onClearSelection,
  onOpenUpload,
  onLoadSamples,
  loadingSamples,
  onInspectDoc,
  onDeleteDoc,
  mobileOpen,
}) {
  const [searchQuery, setSearchQuery] = useState("");

  const filteredDocs = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    if (!q) return documents;
    return documents.filter(
      (doc) =>
        doc.filename.toLowerCase().includes(q) ||
        doc.file_type.toLowerCase().includes(q) ||
        (doc.key_terms || []).some((term) => term.toLowerCase().includes(q))
    );
  }, [documents, searchQuery]);

  return (
    <aside className={`sidebar ${mobileOpen ? "mobile-open" : ""}`}>
      <div className="sidebar-brand">
        <div className="brand-mark">
          <IconBrand size={19} />
        </div>
        <div className="brand-text">
          <h1>DOCARG</h1>
          <p>Doc-Oriented RAG</p>
        </div>
        <span
          className={`status-dot ${
            apiOnline === null ? "" : apiOnline ? "online" : "offline"
          }`}
          title={
            apiOnline === null
              ? "Checking backend connection..."
              : apiOnline
                ? "Backend API connected"
                : "Backend API offline"
          }
        />
      </div>

      <div className="stats-strip">
        <div className="stat-card">
          <span className="stat-value">{stats.document_count}</span>
          <span className="stat-label">Docs</span>
        </div>
        <div className="stat-card">
          <span className="stat-value">{stats.chunk_count}</span>
          <span className="stat-label">Chunks</span>
        </div>
        <div className="stat-card">
          <span className="stat-value">{stats.vocabulary_size}</span>
          <span className="stat-label">Vocab</span>
        </div>
      </div>

      <div className="sidebar-actions">
        <button className="btn btn-primary" onClick={onOpenUpload}>
          <IconUpload size={15} />
          <span>Upload PDF / TXT</span>
        </button>
        <button
          className="btn btn-secondary"
          onClick={onLoadSamples}
          disabled={loadingSamples || !apiOnline}
        >
          <IconSpark size={14} />
          <span>{loadingSamples ? "Indexing samples..." : "Load Sample Docs"}</span>
        </button>
      </div>

      <div className="library-header">
        <span className="library-title">
          Document Library ({documents.length})
        </span>
        {selectedDocIds.length > 0 && (
          <button className="scope-clear-btn" onClick={onClearSelection}>
            Clear ({selectedDocIds.length})
          </button>
        )}
      </div>

      {documents.length > 0 && (
        <div className="library-search">
          <IconSearch size={14} />
          <input
            type="text"
            placeholder="Filter documents or terms..."
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            aria-label="Filter documents"
          />
        </div>
      )}

      <div className="document-list">
        {documents.length === 0 ? (
          <div className="library-empty">
            <IconFile size={24} />
            <p>
              No documents indexed yet. Upload PDF or TXT files, or load the
              sample technical docs to begin.
            </p>
          </div>
        ) : filteredDocs.length === 0 ? (
          <div className="library-empty">
            <p>No documents match "{searchQuery}".</p>
          </div>
        ) : (
          filteredDocs.map((doc) => {
            const isSelected = selectedDocIds.includes(doc.id);
            const badgeClass = doc.file_type.toLowerCase() === "pdf" ? "pdf" : "txt";

            return (
              <div
                key={doc.id}
                className={`doc-card ${isSelected ? "selected" : ""}`}
              >
                <div className="doc-card-top">
                  <input
                    type="checkbox"
                    className="doc-checkbox"
                    checked={isSelected}
                    onChange={() => onToggleDoc(doc.id)}
                    title="Filter chat retrieval to selected documents"
                    aria-label={`Select ${doc.filename}`}
                  />
                  <div className="doc-info">
                    <div className="doc-name" title={doc.filename}>
                      {doc.filename}
                    </div>
                    <div className="doc-meta">
                      <span className={`type-badge ${badgeClass}`}>
                        {doc.file_type}
                      </span>
                      <span>{doc.page_count}p</span>
                      <span>·</span>
                      <span>{doc.chunk_count} chunks</span>
                      <span>·</span>
                      <span>{formatFileSize(doc.size_bytes)}</span>
                    </div>
                  </div>
                </div>

                {doc.key_terms && doc.key_terms.length > 0 && (
                  <div className="doc-terms">
                    {doc.key_terms.slice(0, 4).map((term) => (
                      <span key={term} className="term-chip">
                        {term}
                      </span>
                    ))}
                  </div>
                )}

                <div className="doc-card-actions">
                  <button
                    className="doc-action-btn"
                    onClick={() => onInspectDoc(doc.id)}
                    title="Inspect extracted text chunks"
                  >
                    <IconEye size={13} />
                    <span>Inspect</span>
                  </button>
                  <button
                    className="doc-action-btn delete"
                    onClick={() => onDeleteDoc(doc)}
                    title="Delete document and rebuild TF-IDF index"
                  >
                    <IconTrash size={13} />
                    <span>Delete</span>
                  </button>
                </div>
              </div>
            );
          })
        )}
      </div>
    </aside>
  );
}
