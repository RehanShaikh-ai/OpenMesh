import React from "react";
import { X } from "lucide-react";
import { useEscapeKey } from "../../hooks/useEscapeKey";
import { useExitPresence } from "../../hooks/useExitPresence";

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
  useEscapeKey(open, onClose);

  const { present, exitClass, exitProps } = useExitPresence(open);
  if (!present) return null;

  return (
    <div
      className={`modal-backdrop${exitClass}`}
      {...exitProps}
      role="presentation"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div
        className="om-dialog"
        role="dialog"
        aria-modal={open || undefined}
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
