import React from "react";
import { AlertCircle, CheckCircle2, RotateCcw, X } from "lucide-react";

export interface StudioNotice {
  id: string;
  tone: "error" | "warn" | "info";
  message: string;
  actionLabel?: string;
  onAction?: () => void;
}

interface Props {
  notices: StudioNotice[];
  onDismiss: (id: string) => void;
}

export const NotificationStack: React.FC<Props> = ({ notices, onDismiss }) => {
  if (notices.length === 0) return null;

  return (
    <div className="om-notice-stack" role="region" aria-label="Studio notifications" aria-live="polite">
      {notices.map((n) => (
        <div key={n.id} className={`om-notice is-${n.tone}`} role="alert">
          <span className="om-notice-icon" aria-hidden="true">
            {n.tone === "info" ? <CheckCircle2 size={15} /> : <AlertCircle size={15} />}
          </span>
          <span className="om-notice-msg">{n.message}</span>
          {n.actionLabel && n.onAction && (
            <button type="button" className="om-notice-action" onClick={n.onAction}>
              <RotateCcw size={13} aria-hidden="true" />
              <span>{n.actionLabel}</span>
            </button>
          )}
          <button
            type="button"
            className="om-icon-btn"
            aria-label="Dismiss notification"
            onClick={() => onDismiss(n.id)}
          >
            <X size={14} aria-hidden="true" />
          </button>
        </div>
      ))}
    </div>
  );
};
