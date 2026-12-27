export function formatFileSize(bytes) {
  if (!bytes || bytes < 0) return "0 B";
  if (bytes < 1024) return `${bytes} B`;
  const kb = bytes / 1024;
  if (kb < 1024) return `${kb.toFixed(1)} KB`;
  return `${(kb / 1024).toFixed(2)} MB`;
}

export function formatPercent(score) {
  const value = Math.max(0, Math.min(1, Number(score) || 0));
  return `${(value * 100).toFixed(1)}%`;
}

export function formatTime(isoString) {
  if (!isoString) return "";
  try {
    const date = new Date(isoString);
    return date.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  } catch {
    return "";
  }
}

export function escapeRegex(text) {
  return text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

/**
 * Splits text into plain and highlighted segments for matched query terms.
 */
export function splitHighlightedSegments(text, terms) {
  if (!text || !Array.isArray(terms) || terms.length === 0) {
    return [{ text, highlight: false }];
  }

  const unique = [...new Set(terms.map((t) => t.trim()).filter((t) => t.length >= 2))];
  if (unique.length === 0) {
    return [{ text, highlight: false }];
  }

  // Sort longer terms first so phrases/longer stems match cleanly
  unique.sort((a, b) => b.length - a.length);
  const pattern = new RegExp(`(\\b(?:${unique.map(escapeRegex).join("|")})\\b)`, "gi");
  const lowerSet = new Set(unique.map((t) => t.toLowerCase()));

  return text
    .split(pattern)
    .filter((part) => part.length > 0)
    .map((part) => ({
      text: part,
      highlight: lowerSet.has(part.toLowerCase()),
    }));
}
