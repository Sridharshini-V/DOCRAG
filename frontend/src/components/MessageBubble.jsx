import React from "react";
import { formatPercent, formatTime } from "../utils/format.js";
import {
  IconAlert,
  IconBook,
  IconBrand,
  IconShieldCheck,
  IconUser,
} from "./Icons.jsx";

function renderWithCitations(text, onCitationClick) {
  const parts = text.split(/(\[\d+\])/g);
  return parts.map((part, idx) => {
    const match = part.match(/^\[(\d+)\]$/);
    if (match) {
      const refNum = Number(match[1]);
      return (
        <button
          key={idx}
          type="button"
          className="cite-chip"
          onClick={() => onCitationClick(refNum)}
          title={`Inspect source reference [${refNum}]`}
        >
          {refNum}
        </button>
      );
    }
    return <React.Fragment key={idx}>{part}</React.Fragment>;
  });
}

function AnswerContent({ text, onCitationClick }) {
  const blocks = (text || "").split(/\n\n+/);
  return (
    <>
      {blocks.map((block, bIdx) => {
        const lines = block
          .split("\n")
          .map((line) => line.trim())
          .filter(Boolean);

        const isBulletList =
          lines.length > 0 && lines.every((line) => /^[-*]\s+/.test(line));

        if (isBulletList) {
          return (
            <ul key={bIdx} className="answer-list">
              {lines.map((line, lIdx) => (
                <li key={lIdx}>
                  {renderWithCitations(line.replace(/^[-*]\s+/, ""), onCitationClick)}
                </li>
              ))}
            </ul>
          );
        }

        return (
          <p key={bIdx} className="answer-paragraph">
            {renderWithCitations(block, onCitationClick)}
          </p>
        );
      })}
    </>
  );
}

export default function MessageBubble({
  message,
  isActive,
  onSelectMessage,
  onCitationClick,
}) {
  if (message.role === "user") {
    return (
      <div className="message-row user">
        <div className="bubble-wrapper">
          <div className="bubble user">{message.content}</div>
          <div className="bubble-footer" style={{ justifyContent: "flex-end" }}>
            <span>{formatTime(message.timestamp)}</span>
          </div>
        </div>
        <div className="avatar user">
          <IconUser size={15} />
        </div>
      </div>
    );
  }

  const level = message.confidenceLevel || "none";
  const supported = Boolean(message.supported);
  const refsCount = message.references?.length || 0;

  return (
    <div className="message-row assistant">
      <div className="avatar bot">
        <IconBrand size={16} />
      </div>
      <div className={`bubble-wrapper ${isActive ? "active" : ""}`}>
        <div className={`bubble assistant ${supported ? "" : "unsupported"}`}>
          {message.isError ? (
            <div className="bubble-badges">
              <span className="status-badge none">
                <IconAlert size={12} />
                Error
              </span>
            </div>
          ) : (
            <div className="bubble-badges">
              <span className={`status-badge ${supported ? level : "low"}`}>
                {supported ? (
                  <>
                    <IconShieldCheck size={12} />
                    Grounded · {level.charAt(0).toUpperCase() + level.slice(1)} (
                    {formatPercent(message.confidence)})
                  </>
                ) : (
                  <>
                    <IconAlert size={12} />
                    Unsupported · Abstained
                  </>
                )}
              </span>
              {message.intent && (
                <span className="intent-badge">{message.intent}</span>
              )}
            </div>
          )}

          <AnswerContent
            text={message.content}
            onCitationClick={(refNum) => onCitationClick(message, refNum)}
          />
        </div>

        <div className="bubble-footer">
          <span>
            {formatTime(message.timestamp)}
            {message.retrievedCount > 0 &&
              ` · Retrieved ${message.retrievedCount} chunk(s)`}
          </span>
          {refsCount > 0 && (
            <button
              className="sources-link-btn"
              onClick={() => onSelectMessage(message)}
            >
              <IconBook size={13} />
              <span>View {refsCount} source{refsCount > 1 ? "s" : ""}</span>
            </button>
          )}
        </div>
      </div>
    </div>
  );
}
