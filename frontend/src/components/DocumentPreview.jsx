import React, { useMemo, useState } from "react";
import { formatFileSize } from "../utils/format.js";
import { IconClose, IconSearch } from "./Icons.jsx";

export default function DocumentPreview({ documentDetail, loading, onClose }) {
  const [filterText, setFilterText] = useState("");

  const filteredChunks = useMemo(() => {
    const chunks = documentDetail?.chunks || [];
    const q = filterText.trim().toLowerCase();
    if (!q) return chunks;
    return chunks.filter((c) => c.text.toLowerCase().includes(q));
  }, [documentDetail, filterText]);

  return (
    <div
      className="modal-backdrop"
      role="dialog"
      aria-modal="true"
      aria-label="Document chunk inspector"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="modal-card wide">
        <div className="modal-header">
          <div style={{ minWidth: 0 }}>
            <h2>{documentDetail ? documentDetail.filename : "Loading document..."}</h2>
            {documentDetail && (
              <p>
                {documentDetail.file_type} · {documentDetail.page_count} page(s) ·{" "}
                {documentDetail.chunk_count} chunk(s) ·{" "}
                {documentDetail.word_count.toLocaleString()} words ·{" "}
                {formatFileSize(documentDetail.size_bytes)}
              </p>
            )}
          </div>
          <button className="btn-icon" onClick={onClose} aria-label="Close inspector">
            <IconClose size={17} />
          </button>
        </div>

        <div className="modal-body">
          {loading ? (
            <div style={{ textAlign: "center", padding: "36px 0", color: "var(--text-muted)" }}>
              Loading extracted chunks...
            </div>
          ) : !documentDetail ? (
            <div style={{ textAlign: "center", padding: "36px 0", color: "var(--danger)" }}>
              Unable to load document details.
            </div>
          ) : (
            <>
              {documentDetail.key_terms?.length > 0 && (
                <div className="preview-stats">
                  {documentDetail.key_terms.map((term) => (
                    <span key={term} className="term-chip">
                      {term}
                    </span>
                  ))}
                </div>
              )}

              <div className="library-search" style={{ padding: 0 }}>
                <IconSearch size={14} />
                <input
                  type="text"
                  placeholder="Search inside extracted chunks..."
                  value={filterText}
                  onChange={(e) => setFilterText(e.target.value)}
                  style={{ paddingLeft: 32 }}
                />
              </div>

              {filteredChunks.length === 0 ? (
                <div style={{ textAlign: "center", padding: "24px 0", color: "var(--text-muted)" }}>
                  No chunks match "{filterText}".
                </div>
              ) : (
                filteredChunks.map((chunk) => (
                  <div key={chunk.chunk_id} className="preview-chunk">
                    <div className="preview-chunk-header">
                      <span>
                        Chunk #{chunk.chunk_index + 1} · Page {chunk.page_number}
                      </span>
                      <span>
                        {chunk.word_count} words · {chunk.char_count} chars
                      </span>
                    </div>
                    <p>{chunk.text}</p>
                  </div>
                ))
              )}
            </>
          )}
        </div>

        <div className="modal-footer">
          <button className="btn btn-secondary" onClick={onClose}>
            Close
          </button>
        </div>
      </div>
    </div>
  );
}
