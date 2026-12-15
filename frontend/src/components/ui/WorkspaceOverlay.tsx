import React from "react";
import { ArrowLeft, X } from "lucide-react";
import { useEscapeKey } from "../../hooks/useEscapeKey";
import { useExitPresence } from "../../hooks/useExitPresence";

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
  useEscapeKey(open, onClose, true);

  const { present, exitClass, exitProps } = useExitPresence(open);
  if (!present) return null;

  return (
    <section className={`workspace-overlay${exitClass}`} {...exitProps} role="region" aria-label={`${title} workspace`}>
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
