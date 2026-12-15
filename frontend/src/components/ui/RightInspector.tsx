import React, { useEffect, useRef, useState } from "react";
import { X } from "lucide-react";
import type { InspectorTab } from "../../types";

interface Props {
  open: boolean;
  activeTab: InspectorTab;
  width: number;
  onChangeWidth: (next: number) => void;
  onResetWidth: () => void;
  onClose: () => void;
  title: string;
  subtitle?: string;
  children: React.ReactNode;
}

const MIN_WIDTH = 300;
const MAX_WIDTH = 540;

export const RightInspector: React.FC<Props> = ({
  open,
  activeTab,
  width,
  onChangeWidth,
  onResetWidth,
  onClose,
  title,
  subtitle,
  children,
}) => {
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
    document.body.style.userSelect = "none";
    document.body.style.cursor = "col-resize";
    return () => {
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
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

  if (!open) return null;

  return (
    <>
      <div
        className="inspector-mobile-backdrop"
        onClick={onClose}
        aria-hidden="true"
      />
      <aside
        className={`right-inspector ${dragging ? "is-resizing" : ""}`}
        style={{ width: `${width}px` }}
        aria-label={`${title} inspector`}
        data-active-tab={activeTab}
      >
        <div
          className="inspector-resize-handle"
          role="separator"
          aria-orientation="vertical"
          aria-label="Resize inspector panel"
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

        <div className="inspector-header">
          <div className="inspector-header-text">
            <h2 className="inspector-title">{title}</h2>
            {subtitle && <span className="inspector-subtitle">{subtitle}</span>}
          </div>
          <button
            type="button"
            className="icon-btn-sm"
            onClick={onClose}
            aria-label="Collapse inspector"
            title="Collapse inspector"
          >
            <X size={15} aria-hidden="true" />
          </button>
        </div>

        <div
          id="workspace-inspector-panel"
          className="inspector-scroll"
          role="tabpanel"
          aria-labelledby={`workspace-tab-${activeTab}`}
        >
          {children}
        </div>
      </aside>
    </>
  );
};
