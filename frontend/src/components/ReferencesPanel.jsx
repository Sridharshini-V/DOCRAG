import React, { useEffect, useRef, useState } from "react";
import { formatPercent, splitHighlightedSegments } from "../utils/format.js";
import { IconBook, IconClose } from "./Icons.jsx";

function HighlightedText({ text, terms }) {
  const segments = splitHighlightedSegments(text, terms);
  return (
    <>
      {segments.map((seg, idx) =>
        seg.highlight ? (
          <mark key={idx} className="term-highlight">
            {seg.text}
          </mark>
        ) : (
          <React.Fragment key={idx}>{seg.text}</React.Fragment>
        )
      )}
    </>
  );
}

export default function ReferencesPanel({
  activeMessage,
  highlightedRefId,
  mobileOpen,
  onCloseMobile,
}) {
  const [expandedChunks, setExpandedChunks] = useState({});
  const cardRefs = useRef({});

  const references = activeMessage?.references || [];

  useEffect(() => {
    if (highlightedRefId && cardRefs.current[highlightedRefId]) {
      setExpandedChunks((prev) => ({ ...prev, [highlightedRefId]: true }));
      cardRefs.current[highlightedRefId].scrollIntoView({
        behavior: "smooth",
        block: "center",
      });
    }
  }, [highlightedRefId, activeMessage?.id]);

  function toggleExpand(refId) {
    setExpandedChunks((prev) => ({ ...prev, [refId]: !prev[refId] }));
  }

  return (
    <aside className={`refs-panel ${mobileOpen ? "mobile-open" : ""}`}>
      <div className="refs-header">
        <div className="refs-title-group">
          <IconBook size={15} />
          <h2>Source References</h2>
          <span className="count-pill">{references.length}</span>
        </div>
        {mobileOpen && (
          <button
            className="btn-icon"
            onClick={onCloseMobile}
            aria-label="Close references panel"
          >
            <IconClose size={16} />
          </button>
        )}
      </div>

      <div className="refs-body">
        {!activeMessage || references.length === 0 ? (
          <div className="refs-empty">
            <IconBook size={24} />
            <p>
              Ask a question to inspect the retrieved document chunks, TF-IDF
              cosine similarity scores, page numbers, and highlighted matching
              terms.
            </p>
          </div>
        ) : (
          <>
            <div className="refs-context-note">
              Showing evidence for:{" "}
              <strong>"{activeMessage.question}"</strong>
            </div>

            {references.map((ref) => {
              const isHighlighted = highlightedRefId === ref.ref_id;
              const isExpanded = Boolean(expandedChunks[ref.ref_id]);
              const displayText = isExpanded ? ref.text : ref.excerpt;
              const barWidth = Math.max(4, Math.min(100, ref.score * 100));

              return (
                <article
                  key={ref.chunk_id}
                  ref={(el) => {
                    cardRefs.current[ref.ref_id] = el;
                  }}
                  className={`ref-card ${isHighlighted ? "highlighted" : ""}`}
                >
                  <div className="ref-card-header">
                    <span className="ref-index">{ref.ref_id}</span>
                    <div className="ref-meta">
                      <div className="ref-filename" title={ref.filename}>
                        {ref.filename}
                      </div>
                      <div className="ref-location">
                        Page {ref.page_number} · Chunk #{ref.chunk_index + 1}
                      </div>
                    </div>
                  </div>

                  <div className="ref-score-row" title="TF-IDF cosine similarity score">
                    <div className="score-bar-track">
                      <div
                        className="score-bar-fill"
                        style={{ width: `${barWidth}%` }}
                      />
                    </div>
                    <span className="score-value">{formatPercent(ref.score)}</span>
                  </div>

                  <div className="ref-excerpt">
                    <HighlightedText
                      text={displayText}
                      terms={ref.matched_terms}
                    />
                  </div>

                  <div className="ref-footer">
                    <div className="ref-matched">
                      {(ref.matched_terms || []).slice(0, 4).map((term) => (
                        <span key={term} className="term-chip">
                          {term}
                        </span>
                      ))}
                    </div>
                    {ref.text.length > ref.excerpt.length && (
                      <button
                        className="expand-btn"
                        onClick={() => toggleExpand(ref.ref_id)}
                      >
                        {isExpanded ? "Show excerpt" : "Full chunk"}
                      </button>
                    )}
                  </div>
                </article>
              );
            })}
          </>
        )}
      </div>
    </aside>
  );
}
