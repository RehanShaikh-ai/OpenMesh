import React, { useEffect } from "react";
import { X } from "lucide-react";

interface Props {
  open: boolean;
  title: string;
  subtitle?: string;
  onClose: () => void;
  children: React.ReactNode;
}

export const ExportDialog: React.FC<Props> = ({
  open,
  title,
  subtitle,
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
    <div
      className="modal-backdrop"
      role="presentation"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div
        className="om-dialog"
        role="dialog"
        aria-modal="true"
        aria-labelledby="export-dialog-title"
      >
        <header className="om-dialog-head">
          <div>
            <h2 id="export-dialog-title" className="om-dialog-title">{title}</h2>
            {subtitle && <p className="om-dialog-subtitle">{subtitle}</p>}
          </div>
          <button
            type="button"
            className="om-icon-btn"
            onClick={onClose}
            aria-label="Close Export dialog"
            title="Close (Esc)"
          >
            <X size={16} aria-hidden="true" />
          </button>
        </header>
        <div className="om-dialog-body">{children}</div>
      </div>
    </div>
  );
};
