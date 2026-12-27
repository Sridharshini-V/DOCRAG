import React, { useCallback, useEffect, useState } from "react";
import {
  checkHealth,
  deleteDocument,
  fetchDocumentDetail,
  fetchDocuments,
  fetchStats,
  fetchSuggestions,
  loadSampleDocuments,
  sendChatQuestion,
} from "./api/client.js";
import ChatPanel from "./components/ChatPanel.jsx";
import DocumentPreview from "./components/DocumentPreview.jsx";
import ReferencesPanel from "./components/ReferencesPanel.jsx";
import Sidebar from "./components/Sidebar.jsx";
import UploadModal from "./components/UploadModal.jsx";

const EMPTY_STATS = {
  document_count: 0,
  chunk_count: 0,
  total_words: 0,
  vocabulary_size: 0,
};

export default function App() {
  const [apiOnline, setApiOnline] = useState(null);
  const [stats, setStats] = useState(EMPTY_STATS);
  const [documents, setDocuments] = useState([]);
  const [suggestions, setSuggestions] = useState([]);
  const [selectedDocIds, setSelectedDocIds] = useState([]);

  const [messages, setMessages] = useState([]);
  const [chatLoading, setChatLoading] = useState(false);
  const [topK, setTopK] = useState(5);

  const [activeMessageId, setActiveMessageId] = useState(null);
  const [highlightedRefId, setHighlightedRefId] = useState(null);

  const [uploadOpen, setUploadOpen] = useState(false);
  const [loadingSamples, setLoadingSamples] = useState(false);

  const [previewDoc, setPreviewDoc] = useState(null);
  const [previewLoading, setPreviewLoading] = useState(false);
  const [previewOpen, setPreviewOpen] = useState(false);

  const [sidebarMobileOpen, setSidebarMobileOpen] = useState(false);
  const [refsOpenDesktop, setRefsOpenDesktop] = useState(true);
  const [refsMobileOpen, setRefsMobileOpen] = useState(false);

  const [toasts, setToasts] = useState([]);

  const pushToast = useCallback((message, type = "info") => {
    const id = `${Date.now()}-${Math.random()}`;
    setToasts((prev) => [...prev, { id, message, type }]);
    window.setTimeout(() => {
      setToasts((prev) => prev.filter((t) => t.id !== id));
    }, 3600);
  }, []);

  const refreshLibrary = useCallback(async () => {
    try {
      await checkHealth();
      setApiOnline(true);
      const [docsData, statsData, suggData] = await Promise.all([
        fetchDocuments(),
        fetchStats(),
        fetchSuggestions(),
      ]);
      setDocuments(docsData);
      setStats(statsData);
      setSuggestions(suggData.suggestions || []);

      // Drop selected IDs that no longer exist
      setSelectedDocIds((prev) =>
        prev.filter((id) => docsData.some((doc) => doc.id === id))
      );
    } catch {
      setApiOnline(false);
    }
  }, []);

  useEffect(() => {
    refreshLibrary();
  }, [refreshLibrary]);

  function handleToggleDoc(docId) {
    setSelectedDocIds((prev) =>
      prev.includes(docId) ? prev.filter((id) => id !== docId) : [...prev, docId]
    );
  }

  async function handleLoadSamples() {
    setLoadingSamples(true);
    try {
      const added = await loadSampleDocuments();
      await refreshLibrary();
      if (added.length > 0) {
        pushToast(`Indexed ${added.length} sample document(s).`, "success");
      } else {
        pushToast("Sample documents are already loaded.", "info");
      }
    } catch (err) {
      pushToast(err.message || "Failed to load sample docs.", "error");
    } finally {
      setLoadingSamples(false);
    }
  }

  async function handleInspectDoc(docId) {
    setPreviewOpen(true);
    setPreviewLoading(true);
    setPreviewDoc(null);
    setSidebarMobileOpen(false);
    try {
      const detail = await fetchDocumentDetail(docId);
      setPreviewDoc(detail);
    } catch (err) {
      pushToast(err.message || "Could not inspect document.", "error");
    } finally {
      setPreviewLoading(false);
    }
  }

  async function handleDeleteDoc(doc) {
    try {
      await deleteDocument(doc.id);
      await refreshLibrary();
      pushToast(`Deleted "${doc.filename}".`, "success");
    } catch (err) {
      pushToast(err.message || "Failed to delete document.", "error");
    }
  }

  async function handleSendMessage(questionText) {
    const userMsg = {
      id: `u-${Date.now()}`,
      role: "user",
      content: questionText,
      timestamp: new Date().toISOString(),
    };
    setMessages((prev) => [...prev, userMsg]);
    setChatLoading(true);
    setHighlightedRefId(null);

    try {
      const response = await sendChatQuestion({
        question: questionText,
        topK,
        docIds: selectedDocIds.length > 0 ? selectedDocIds : null,
      });

      const assistantMsg = {
        id: `a-${Date.now()}`,
        role: "assistant",
        question: response.question,
        content: response.answer,
        supported: response.supported,
        confidence: response.confidence,
        confidenceLevel: response.confidence_level,
        intent: response.intent,
        references: response.references || [],
        retrievedCount: response.retrieved_count || 0,
        usedChunkIds: response.used_chunk_ids || [],
        queryTerms: response.query_terms || [],
        timestamp: new Date().toISOString(),
      };

      setMessages((prev) => [...prev, assistantMsg]);
      setActiveMessageId(assistantMsg.id);
      setApiOnline(true);
    } catch (err) {
      const errMsg = {
        id: `e-${Date.now()}`,
        role: "assistant",
        question: questionText,
        content:
          err.message ||
          "Could not reach the DOCARG backend API. Make sure FastAPI is running on port 8000.",
        supported: false,
        confidence: 0,
        confidenceLevel: "none",
        isError: true,
        references: [],
        retrievedCount: 0,
        timestamp: new Date().toISOString(),
      };
      setMessages((prev) => [...prev, errMsg]);
      pushToast(err.message || "Request failed.", "error");
    } finally {
      setChatLoading(false);
    }
  }

  function handleSelectMessage(message) {
    setActiveMessageId(message.id);
    setHighlightedRefId(null);
    if (window.innerWidth <= 1180) {
      setRefsMobileOpen(true);
    } else {
      setRefsOpenDesktop(true);
    }
  }

  function handleCitationClick(message, refId) {
    setActiveMessageId(message.id);
    setHighlightedRefId(refId);
    if (window.innerWidth <= 1180) {
      setRefsMobileOpen(true);
    } else {
      setRefsOpenDesktop(true);
    }
  }

  function handleToggleRefs() {
    if (window.innerWidth <= 1180) {
      setRefsMobileOpen((prev) => !prev);
    } else {
      setRefsOpenDesktop((prev) => !prev);
    }
  }

  function handleClearChat() {
    setMessages([]);
    setActiveMessageId(null);
    setHighlightedRefId(null);
  }

  const activeMessage =
    messages.find((m) => m.id === activeMessageId) || null;

  return (
    <div
      className={`app-shell ${!refsOpenDesktop ? "refs-collapsed" : ""}`}
    >
      <div
        className={`sidebar-overlay ${
          sidebarMobileOpen || refsMobileOpen ? "open" : ""
        }`}
        onClick={() => {
          setSidebarMobileOpen(false);
          setRefsMobileOpen(false);
        }}
      />

      <Sidebar
        apiOnline={apiOnline}
        stats={stats}
        documents={documents}
        selectedDocIds={selectedDocIds}
        onToggleDoc={handleToggleDoc}
        onClearSelection={() => setSelectedDocIds([])}
        onOpenUpload={() => {
          setSidebarMobileOpen(false);
          setUploadOpen(true);
        }}
        onLoadSamples={handleLoadSamples}
        loadingSamples={loadingSamples}
        onInspectDoc={handleInspectDoc}
        onDeleteDoc={handleDeleteDoc}
        mobileOpen={sidebarMobileOpen}
      />

      <ChatPanel
        messages={messages}
        loading={chatLoading}
        documents={documents}
        selectedDocIds={selectedDocIds}
        suggestions={suggestions}
        topK={topK}
        onChangeTopK={setTopK}
        onSendMessage={handleSendMessage}
        onClearChat={handleClearChat}
        onOpenUpload={() => setUploadOpen(true)}
        onLoadSamples={handleLoadSamples}
        loadingSamples={loadingSamples}
        activeMessageId={activeMessageId}
        onSelectMessage={handleSelectMessage}
        onCitationClick={handleCitationClick}
        onOpenSidebar={() => setSidebarMobileOpen(true)}
        onToggleRefs={handleToggleRefs}
        apiOnline={apiOnline}
      />

      {(refsOpenDesktop || refsMobileOpen) && (
        <ReferencesPanel
          activeMessage={activeMessage}
          highlightedRefId={highlightedRefId}
          mobileOpen={refsMobileOpen}
          onCloseMobile={() => setRefsMobileOpen(false)}
        />
      )}

      {uploadOpen && (
        <UploadModal
          onClose={() => setUploadOpen(false)}
          onUploaded={refreshLibrary}
        />
      )}

      {previewOpen && (
        <DocumentPreview
          documentDetail={previewDoc}
          loading={previewLoading}
          onClose={() => setPreviewOpen(false)}
        />
      )}

      <div className="toast-container" aria-live="polite">
        {toasts.map((toast) => (
          <div key={toast.id} className={`toast ${toast.type}`}>
            <span>{toast.message}</span>
          </div>
        ))}
      </div>
    </div>
  );
}
