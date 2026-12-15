import React, { useEffect, useRef, useState } from "react";
import { X } from "lucide-react";
import { useExitPresence } from "../../hooks/useExitPresence";

interface Props {
  open: boolean;
  width: number;
  onChangeWidth: (next: number) => void;
  onResetWidth: () => void;
  onClose: () => void;
  title: string;
  subtitle?: string;
  children: React.ReactNode;
}

const MIN_WIDTH = 320;
const MAX_WIDTH = 520;

export const RightInspector: React.FC<Props> = ({
  open,
  width,
  onChangeWidth,
  onResetWidth,
  onClose,
  title,
  subtitle,
  children,
}) => {
  const { present, exitClass, exitProps } = useExitPresence(open);
  const [dragging, setDragging] = useState(false);
  const startXRef = useRef(0);
  const startWidthRef = useRef(width);

  useEffect(() => {
    if (!dragging) return;
    const onMove = (e: PointerEvent) => {
      const delta = startXRef.current - e.clientX;
      const next = Math.max(MIN_WIDTH, Math.min(MAX_WIDTH, startWidthRef.current + delta));
      onChangeWidth(next);
    };
    const onUp = () => setDragging(false);
    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onUp);
    window.addEventListener("pointercancel", onUp);
    window.addEventListener("blur", onUp);
    document.body.style.userSelect = "none";
    document.body.style.cursor = "col-resize";
    return () => {
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
      window.removeEventListener("pointercancel", onUp);
      window.removeEventListener("blur", onUp);
      document.body.style.userSelect = "";
      document.body.style.cursor = "";
    };
  }, [dragging, onChangeWidth]);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape" && window.innerWidth <= 960) {
        onClose();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, onClose]);

  if (!present) return null;

  return (
    <>
      {open && <div className="drawer-mobile-backdrop" onClick={onClose} aria-hidden="true" />}
      <aside
        id="right-refine-panel"
        className={`right-inspector${dragging ? " is-resizing" : ""}${exitClass}`}
        {...exitProps}
        style={{ width: `${width}px` }}
        aria-label={`${title} inspector`}
      >
        <div
          className="inspector-resize-handle"
          role="separator"
          aria-orientation="vertical"
          aria-label="Resize Refine inspector"
          aria-valuemin={MIN_WIDTH}
          aria-valuemax={MAX_WIDTH}
          aria-valuenow={width}
          tabIndex={0}
          title="Drag to resize · Double-click to reset width"
          onPointerDown={(e) => {
            e.preventDefault();
            startXRef.current = e.clientX;
            startWidthRef.current = width;
            setDragging(true);
          }}
          onDoubleClick={onResetWidth}
          onKeyDown={(e) => {
            if (e.key === "ArrowLeft") {
              e.preventDefault();
              onChangeWidth(Math.min(MAX_WIDTH, width + 16));
            } else if (e.key === "ArrowRight") {
              e.preventDefault();
              onChangeWidth(Math.max(MIN_WIDTH, width - 16));
            } else if (e.key === "Home") {
              e.preventDefault();
              onResetWidth();
            }
          }}
        />

        <div className="panel-head">
          <div className="panel-head-text">
            <h2 className="panel-title">{title}</h2>
            {subtitle && <span className="panel-subtitle">{subtitle}</span>}
          </div>
          <div className="panel-head-meta">
            <span className="mono-xs muted-text desktop-only-dim">{width} px</span>
            <button
              type="button"
              className="om-icon-btn"
              onClick={onClose}
              aria-label={`Collapse ${title} inspector`}
              title={`Collapse ${title} inspector`}
            >
              <X size={15} aria-hidden="true" />
            </button>
          </div>
        </div>

        <div className="panel-body">{children}</div>
      </aside>
    </>
  );
};
