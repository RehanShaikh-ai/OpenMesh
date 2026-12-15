import React, { useEffect } from "react";
import { ArrowLeft, X } from "lucide-react";

interface Props {
  open: boolean;
  title: string;
  subtitle?: string;
  headerRight?: React.ReactNode;
  onClose: () => void;
  children: React.ReactNode;
}

export const WorkspaceOverlay: React.FC<Props> = ({
  open,
  title,
  subtitle,
  headerRight,
  onClose,
  children,
}) => {
  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        onClose();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, onClose]);

  if (!open) return null;

  return (
    <section className="workspace-overlay" role="region" aria-label={`${title} workspace`}>
      <header className="workspace-overlay-head">
        <div className="workspace-overlay-title-group">
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            onClick={onClose}
            title="Return to 3D Stage (Esc)"
          >
            <ArrowLeft size={15} aria-hidden="true" />
            <span>Stage</span>
          </button>
          <div>
            <h2 className="workspace-overlay-title">{title}</h2>
            {subtitle && <p className="workspace-overlay-subtitle">{subtitle}</p>}
          </div>
        </div>
        <div className="workspace-overlay-actions">
          {headerRight}
          <button
            type="button"
            className="om-icon-btn"
            onClick={onClose}
            aria-label={`Close ${title}`}
            title="Close workspace (Esc)"
          >
            <X size={16} aria-hidden="true" />
          </button>
        </div>
      </header>
      <div className="workspace-overlay-body">{children}</div>
    </section>
  );
};
