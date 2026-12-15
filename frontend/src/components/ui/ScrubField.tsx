import React, { useId, useRef, useState } from "react";

interface Props {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  defaultValue?: number;
  bipolar?: boolean;
  unit?: string;
  precision?: number;
  disabled?: boolean;
  title?: string;
  onChange: (next: number) => void;
}

export const ScrubField: React.FC<Props> = ({
  label,
  value,
  min,
  max,
  step,
  defaultValue,
  bipolar = false,
  unit = "",
  precision = 2,
  disabled = false,
  title,
  onChange,
}) => {
  const id = useId();
  const wellRef = useRef<HTMLDivElement | null>(null);
  const [dragging, setDragging] = useState(false);

  const span = max - min || 1;
  const clamped = Math.max(min, Math.min(max, Number.isFinite(value) ? value : min));
  const pct = ((clamped - min) / span) * 100;
  const zeroPct = bipolar ? ((0 - min) / span) * 100 : 0;
  const fillLeft = bipolar ? Math.min(zeroPct, pct) : 0;
  const fillWidth = bipolar ? Math.abs(pct - zeroPct) : pct;

  const snapValue = (raw: number): number => {
    const stepped = Math.round((raw - min) / step) * step + min;
    const bounded = Math.max(min, Math.min(max, stepped));
    return Number(bounded.toFixed(Math.max(precision, 4)));
  };

  const applyClientX = (clientX: number) => {
    const el = wellRef.current;
    if (!el || disabled) return;
    const rect = el.getBoundingClientRect();
    const ratio = Math.max(0, Math.min(1, (clientX - rect.left) / Math.max(1, rect.width)));
    onChange(snapValue(min + ratio * span));
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (disabled || e.button !== 0) return;
    e.preventDefault();
    e.currentTarget.setPointerCapture(e.pointerId);
    setDragging(true);
    applyClientX(e.clientX);
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!dragging || disabled) return;
    applyClientX(e.clientX);
  };

  const handlePointerEnd = () => {
    if (dragging) setDragging(false);
  };

  const handleDoubleClick = () => {
    if (disabled) return;
    const resetTarget = defaultValue !== undefined ? defaultValue : bipolar ? 0 : min;
    onChange(snapValue(resetTarget));
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLDivElement>) => {
    if (disabled) return;
    const mult = e.shiftKey ? 5 : 1;
    if (e.key === "ArrowRight" || e.key === "ArrowUp") {
      e.preventDefault();
      onChange(snapValue(clamped + step * mult));
    } else if (e.key === "ArrowLeft" || e.key === "ArrowDown") {
      e.preventDefault();
      onChange(snapValue(clamped - step * mult));
    } else if (e.key === "Home") {
      e.preventDefault();
      onChange(snapValue(min));
    } else if (e.key === "End") {
      e.preventDefault();
      onChange(snapValue(max));
    }
  };

  const formatted = `${bipolar && clamped > 0 ? "+" : ""}${clamped.toFixed(precision)}${unit}`;

  return (
    <div
      ref={wellRef}
      id={id}
      role="slider"
      tabIndex={disabled ? -1 : 0}
      aria-label={label}
      aria-valuemin={min}
      aria-valuemax={max}
      aria-valuenow={clamped}
      aria-valuetext={formatted}
      aria-disabled={disabled}
      title={title ? `${title} · Drag to scrub · Double-click to reset` : "Drag horizontally to scrub · Double-click to reset"}
      className={`om-scrub-well ${dragging ? "is-dragging" : ""} ${disabled ? "is-disabled" : ""}`}
      onPointerDown={handlePointerDown}
      onPointerMove={handlePointerMove}
      onPointerUp={handlePointerEnd}
      onPointerCancel={handlePointerEnd}
      onDoubleClick={handleDoubleClick}
      onKeyDown={handleKeyDown}
    >
      <div
        className="om-scrub-fill"
        style={{ left: `${fillLeft}%`, width: `${fillWidth}%` }}
        aria-hidden="true"
      />
      {bipolar && (
        <div
          className="om-scrub-zero"
          style={{ left: `${zeroPct}%` }}
          aria-hidden="true"
        />
      )}
      <span className="om-scrub-label">{label}</span>
      <span className="om-scrub-value">{formatted}</span>
    </div>
  );
};
