import React from "react";

interface Props {
  icon: React.ReactNode;
  title: string;
  description: string;
  actionLabel?: string;
  onAction?: () => void;
}

export const EmptyState: React.FC<Props> = ({
  icon,
  title,
  description,
  actionLabel,
  onAction,
}) => (
  <div className="om-empty-state">
    <div className="om-empty-icon" aria-hidden="true">
      {icon}
    </div>
    <h3 className="om-empty-title">{title}</h3>
    <p className="om-empty-desc">{description}</p>
    {actionLabel && onAction && (
      <button type="button" className="btn btn-primary btn-sm" onClick={onAction}>
        {actionLabel}
      </button>
    )}
  </div>
);
