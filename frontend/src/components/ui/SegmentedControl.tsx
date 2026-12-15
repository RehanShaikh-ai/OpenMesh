import React from "react";

export interface SegmentOption<T extends string> {
  value: T;
  label: string;
  title?: string;
  disabled?: boolean;
}

interface Props<T extends string> {
  value: T;
  options: Array<SegmentOption<T>>;
  onChange: (next: T) => void;
  ariaLabel: string;
  compact?: boolean;
}

export function SegmentedControl<T extends string>({
  value,
  options,
  onChange,
  ariaLabel,
  compact = false,
}: Props<T>): React.ReactElement {
  return (
    <div
      className={`om-segmented ${compact ? "is-compact" : ""}`}
      role="tablist"
      aria-label={ariaLabel}
    >
      {options.map((opt) => {
        const active = opt.value === value;
        return (
          <button
            key={opt.value}
            type="button"
            role="tab"
            aria-selected={active}
            className={`om-segment-btn ${active ? "is-active" : ""}`}
            onClick={() => onChange(opt.value)}
            disabled={opt.disabled}
            title={opt.title}
          >
            {opt.label}
          </button>
        );
      })}
    </div>
  );
}
