const API_BASE = "/api";

async function parseResponse(response) {
  const contentType = response.headers.get("content-type") || "";
  const isJson = contentType.includes("application/json");
  const data = isJson ? await response.json() : null;

  if (!response.ok) {
    const detail = data?.detail || data?.message || `Request failed (${response.status})`;
    throw new Error(detail);
  }
  return data;
}

export async function checkHealth() {
  const response = await fetch(`${API_BASE}/health`);
  return parseResponse(response);
}

export async function fetchStats() {
  const response = await fetch(`${API_BASE}/stats`);
  return parseResponse(response);
}

export async function fetchDocuments() {
  const response = await fetch(`${API_BASE}/documents`);
  return parseResponse(response);
}

export async function fetchDocumentDetail(docId) {
  const response = await fetch(`${API_BASE}/documents/${encodeURIComponent(docId)}`);
  return parseResponse(response);
}

export async function uploadDocument(file, { chunkSize = 600, chunkOverlap = 120 } = {}) {
  const formData = new FormData();
  formData.append("file", file);

  const params = new URLSearchParams({
    chunk_size: String(chunkSize),
    chunk_overlap: String(chunkOverlap),
  });

  const response = await fetch(`${API_BASE}/documents/upload?${params.toString()}`, {
    method: "POST",
    body: formData,
  });
  return parseResponse(response);
}

export async function loadSampleDocuments() {
  const response = await fetch(`${API_BASE}/documents/load-samples`, {
    method: "POST",
  });
  return parseResponse(response);
}

export async function deleteDocument(docId) {
  const response = await fetch(`${API_BASE}/documents/${encodeURIComponent(docId)}`, {
    method: "DELETE",
  });
  return parseResponse(response);
}

export async function fetchSuggestions() {
  const response = await fetch(`${API_BASE}/chat/suggestions`);
  return parseResponse(response);
}

export async function sendChatQuestion({ question, topK = 5, docIds = null }) {
  const payload = {
    question,
    top_k: topK,
  };
  if (Array.isArray(docIds) && docIds.length > 0) {
    payload.doc_ids = docIds;
  }

  const response = await fetch(`${API_BASE}/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  return parseResponse(response);
}
