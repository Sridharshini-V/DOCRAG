import React, { useRef, useState } from "react";
import { uploadDocument } from "../api/client.js";
import { formatFileSize } from "../utils/format.js";
import { IconClose, IconUpload } from "./Icons.jsx";

export default function UploadModal({ onClose, onUploaded }) {
  const inputRef = useRef(null);
  const [dragging, setDragging] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [chunkSize, setChunkSize] = useState(600);
  const [chunkOverlap, setChunkOverlap] = useState(120);
  const [results, setResults] = useState([]);

  async function processFiles(fileList) {
    const files = Array.from(fileList || []);
    if (files.length === 0) return;

    setUploading(true);
    const batchResults = [];
    let anySuccess = false;

    for (const file of files) {
      const ext = file.name.toLowerCase();
      if (!ext.endsWith(".pdf") && !ext.endsWith(".txt")) {
        batchResults.push({
          id: `${file.name}-${Date.now()}-${Math.random()}`,
          name: file.name,
          size: file.size,
          status: "error",
          message: "Only .pdf and .txt files are supported.",
        });
        continue;
      }

      try {
        const res = await uploadDocument(file, { chunkSize, chunkOverlap });
        anySuccess = true;
        batchResults.push({
          id: res.document.id,
          name: res.document.filename,
          size: res.document.size_bytes,
          status: "success",
          message: `Indexed ${res.document.page_count} page(s) into ${res.document.chunk_count} chunks.`,
        });
      } catch (err) {
        batchResults.push({
          id: `${file.name}-${Date.now()}-${Math.random()}`,
          name: file.name,
          size: file.size,
          status: "error",
          message: err.message || "Upload failed.",
        });
      }
    }

    setResults((prev) => [...batchResults, ...prev]);
    setUploading(false);

    if (anySuccess) {
      await onUploaded();
    }
  }

  function handleDrop(e) {
    e.preventDefault();
    setDragging(false);
    if (!uploading) {
      processFiles(e.dataTransfer.files);
    }
  }

  return (
    <div
      className="modal-backdrop"
      role="dialog"
      aria-modal="true"
      aria-label="Upload documents"
      onClick={(e) => {
        if (e.target === e.currentTarget && !uploading) onClose();
      }}
    >
      <div className="modal-card">
        <div className="modal-header">
          <div>
            <h2>Upload Documents</h2>
            <p>PDF and TXT files are extracted, chunked, and indexed with TF-IDF.</p>
          </div>
          <button
            className="btn-icon"
            onClick={onClose}
            disabled={uploading}
            aria-label="Close modal"
          >
            <IconClose size={17} />
          </button>
        </div>

        <div className="modal-body">
          <div
            className={`dropzone ${dragging ? "dragging" : ""}`}
            onClick={() => !uploading && inputRef.current?.click()}
            onDragOver={(e) => {
              e.preventDefault();
              setDragging(true);
            }}
            onDragLeave={() => setDragging(false)}
            onDrop={handleDrop}
          >
            <IconUpload size={28} />
            <h3>
              {uploading
                ? "Processing & indexing documents..."
                : "Drop PDF or TXT files here"}
            </h3>
            <p>or click to browse from your computer (max 20 MB per file)</p>
            <input
              ref={inputRef}
              type="file"
              accept=".pdf,.txt,application/pdf,text/plain"
              multiple
              hidden
              onChange={(e) => {
                processFiles(e.target.files);
                e.target.value = "";
              }}
            />
          </div>

          <div className="chunk-settings">
            <div style={{ fontSize: "12.5px", fontWeight: 600 }}>
              Chunking Parameters
            </div>
            <div className="chunk-settings-grid">
              <div className="slider-field">
                <label htmlFor="chunk-size">
                  <span>Chunk Size</span>
                  <strong>{chunkSize} chars</strong>
                </label>
                <input
                  id="chunk-size"
                  type="range"
                  min={250}
                  max={1400}
                  step={50}
                  value={chunkSize}
                  onChange={(e) => {
                    const next = Number(e.target.value);
                    setChunkSize(next);
                    if (chunkOverlap >= next / 2) {
                      setChunkOverlap(Math.max(0, Math.floor(next / 4)));
                    }
                  }}
                />
              </div>

              <div className="slider-field">
                <label htmlFor="chunk-overlap">
                  <span>Overlap</span>
                  <strong>{chunkOverlap} chars</strong>
                </label>
                <input
                  id="chunk-overlap"
                  type="range"
                  min={0}
                  max={Math.min(400, Math.floor(chunkSize / 2))}
                  step={20}
                  value={chunkOverlap}
                  onChange={(e) => setChunkOverlap(Number(e.target.value))}
                />
              </div>
            </div>
          </div>

          {results.length > 0 && (
            <div className="upload-results">
              {results.map((item) => (
                <div key={item.id} className={`upload-item ${item.status}`}>
                  <div style={{ minWidth: 0 }}>
                    <div
                      style={{
                        fontWeight: 600,
                        whiteSpace: "nowrap",
                        overflow: "hidden",
                        textOverflow: "ellipsis",
                      }}
                    >
                      {item.name}
                    </div>
                    <div className="upload-item-meta">{item.message}</div>
                  </div>
                  <span className="upload-item-meta">
                    {formatFileSize(item.size)}
                  </span>
                </div>
              ))}
            </div>
          )}
        </div>

        <div className="modal-footer">
          <button className="btn btn-secondary" onClick={onClose} disabled={uploading}>
            Done
          </button>
        </div>
      </div>
    </div>
  );
}
