import React, { useEffect, useRef, useState } from "react";
import MessageBubble from "./MessageBubble.jsx";
import {
  IconBrand,
  IconMenu,
  IconPanelRight,
  IconRefresh,
  IconSend,
  IconSpark,
  IconUpload,
} from "./Icons.jsx";

export default function ChatPanel({
  messages,
  loading,
  documents,
  selectedDocIds,
  suggestions,
  topK,
  onChangeTopK,
  onSendMessage,
  onClearChat,
  onOpenUpload,
  onLoadSamples,
  loadingSamples,
  activeMessageId,
  onSelectMessage,
  onCitationClick,
  onOpenSidebar,
  onToggleRefs,
  apiOnline,
}) {
  const [input, setInput] = useState("");
  const scrollRef = useRef(null);
  const textareaRef = useRef(null);

  useEffect(() => {
    if (scrollRef.current) {
      scrollRef.current.scrollTop = scrollRef.current.scrollHeight;
    }
  }, [messages, loading]);

  function autoResize(el) {
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 140)}px`;
  }

  function submit(e) {
    e?.preventDefault();
    const trimmed = input.trim();
    if (!trimmed || loading) return;
    onSendMessage(trimmed);
    setInput("");
    if (textareaRef.current) {
      textareaRef.current.style.height = "auto";
    }
  }

  const scopeLabel =
    selectedDocIds.length > 0
      ? `Scoped to ${selectedDocIds.length} selected doc${selectedDocIds.length > 1 ? "s" : ""}`
      : documents.length > 0
        ? `Searching all ${documents.length} document${documents.length > 1 ? "s" : ""}`
        : "No documents indexed";

  return (
    <main className="chat-panel">
      <header className="chat-topbar">
        <div className="chat-topbar-left">
          <button
            className="btn-icon mobile-menu-btn"
            onClick={onOpenSidebar}
            aria-label="Open document library"
          >
            <IconMenu size={17} />
          </button>
          <span className={`scope-pill ${selectedDocIds.length > 0 ? "scoped" : ""}`}>
            {scopeLabel}
          </span>
        </div>

        <div className="chat-topbar-right">
          <label className="topk-control" title="Maximum chunks retrieved per query">
            <span>Top-K</span>
            <select
              value={topK}
              onChange={(e) => onChangeTopK(Number(e.target.value))}
            >
              <option value={3}>3</option>
              <option value={5}>5</option>
              <option value={8}>8</option>
            </select>
          </label>

          {messages.length > 0 && (
            <button
              className="btn-ghost"
              onClick={onClearChat}
              title="Clear conversation"
              style={{ display: "inline-flex", alignItems: "center", gap: 5, fontSize: 12 }}
            >
              <IconRefresh size={13} />
              <span>Clear</span>
            </button>
          )}

          <button
            className="btn-icon"
            onClick={onToggleRefs}
            title="Toggle source references panel"
            aria-label="Toggle source references panel"
          >
            <IconPanelRight size={16} />
          </button>
        </div>
      </header>

      <div className="chat-scroll" ref={scrollRef}>
        {messages.length === 0 ? (
          <div className="welcome-view">
            <div className="welcome-badge">
              <IconSpark size={13} />
              <span>Documentation-Oriented Augmentation & Retrieval Generation</span>
            </div>
            <h2>Ask questions backed by your documents</h2>
            <p className="welcome-subtitle">
              DOCARG extracts text from PDF and TXT files, retrieves the most
              relevant chunks with TF-IDF cosine similarity, and generates
              cited answers while abstaining on unsupported questions.
            </p>

            <div className="capability-row">
              <div className="capability-card">
                <h3>Custom NLP Pipeline</h3>
                <p>Pure-Python cleaning, sentence splitting, stopwords, and stemming.</p>
              </div>
              <div className="capability-card">
                <h3>TF-IDF Retrieval</h3>
                <p>Unigram & bigram vectors ranked by L2-normalized cosine similarity.</p>
              </div>
              <div className="capability-card">
                <h3>Strict Abstention</h3>
                <p>Threshold gating prevents guessing when documents lack evidence.</p>
              </div>
            </div>

            {documents.length === 0 ? (
              <div className="welcome-cta">
                <button className="btn btn-primary" onClick={onOpenUpload}>
                  <IconUpload size={15} />
                  <span>Upload Your First Document</span>
                </button>
                <button
                  className="btn btn-secondary"
                  onClick={onLoadSamples}
                  disabled={loadingSamples || !apiOnline}
                >
                  <IconSpark size={14} />
                  <span>
                    {loadingSamples ? "Loading..." : "Try Sample Documentation"}
                  </span>
                </button>
              </div>
            ) : suggestions.length > 0 ? (
              <div className="suggestions-box">
                <div className="suggestions-label">Try asking from your library</div>
                <div className="suggestions-grid">
                  {suggestions.map((prompt, idx) => (
                    <button
                      key={idx}
                      className="suggestion-btn"
                      onClick={() => onSendMessage(prompt)}
                    >
                      {prompt}
                    </button>
                  ))}
                </div>
              </div>
            ) : null}
          </div>
        ) : (
          <>
            {messages.map((msg) => (
              <MessageBubble
                key={msg.id}
                message={msg}
                isActive={msg.id === activeMessageId}
                onSelectMessage={onSelectMessage}
                onCitationClick={onCitationClick}
              />
            ))}

            {loading && (
              <div className="message-row assistant">
                <div className="avatar bot">
                  <IconBrand size={16} />
                </div>
                <div className="bubble assistant">
                  <div className="typing-indicator">
                    <span className="typing-dots">
                      <span />
                      <span />
                      <span />
                    </span>
                    <span>Retrieving chunks via TF-IDF & checking grounding...</span>
                  </div>
                </div>
              </div>
            )}
          </>
        )}
      </div>

      <div className="composer-area">
        <form className="composer-form" onSubmit={submit}>
          <textarea
            ref={textareaRef}
            className="composer-input"
            rows={1}
            placeholder={
              documents.length === 0
                ? "Upload a PDF or TXT document first, or ask a question..."
                : "Ask a question about your uploaded documentation..."
            }
            value={input}
            onChange={(e) => {
              setInput(e.target.value);
              autoResize(e.target);
            }}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                submit();
              }
            }}
          />
          <button
            type="submit"
            className="send-btn"
            disabled={!input.trim() || loading}
            aria-label="Send message"
          >
            <IconSend size={16} />
          </button>
        </form>
        <div className="composer-hint">
          <span>Answers are strictly grounded in retrieved document chunks.</span>
          <span>Enter to send · Shift+Enter for new line</span>
        </div>
      </div>
    </main>
  );
}
