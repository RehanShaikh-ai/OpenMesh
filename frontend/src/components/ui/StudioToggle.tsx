import React, { useId } from "react";

interface Props {
  label: string;
  checked: boolean;
  onChange: (next: boolean) => void;
  disabled?: boolean;
  title?: string;
  compact?: boolean;
}

export const StudioToggle: React.FC<Props> = ({
  label,
  checked,
  onChange,
  disabled = false,
  title,
  compact = false,
}) => {
  const id = useId();
  return (
    <button
      id={id}
      type="button"
      role="switch"
      aria-checked={checked}
      disabled={disabled}
      title={title}
      className={`om-toggle ${checked ? "is-on" : ""} ${compact ? "is-compact" : ""}`}
      onClick={() => onChange(!checked)}
    >
      <span className="om-toggle-label">{label}</span>
      <span className="om-toggle-track" aria-hidden="true">
        <span className="om-toggle-thumb" />
      </span>
    </button>
  );
};
