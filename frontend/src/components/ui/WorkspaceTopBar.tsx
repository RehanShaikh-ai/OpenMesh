import React, { useEffect, useRef, useState } from "react";
import { HelpCircle, Terminal } from "lucide-react";
import type { JobRecord, RuntimeState } from "../../types";
import { formatAssetTitle } from "../../utils/assetTitle";

export type TopNavId = "create" | "refine" | "library" | "export" | "compute" | "settings";

interface Props {
  leftCreateOpen: boolean;
  rightRefineOpen: boolean;
  activeWorkspace: "stage" | "library" | "compute" | "settings";
  exportOpen: boolean;
  consoleOpen: boolean;
  selectedJob: JobRecord | null;
  activeRunningJob: JobRecord | null;
  activeVariant: string;
  runtime: RuntimeState;
  activeWorkersCount: number;
  onSelectNav: (nav: TopNavId) => void;
  onToggleConsole: () => void;
  onSelectVariant: (variant: string) => void;
}

const NAV_ITEMS: Array<{ id: TopNavId; label: string; shortcut: string }> = [
  { id: "create", label: "Create", shortcut: "1" },
  { id: "refine", label: "Refine", shortcut: "2" },
  { id: "library", label: "Library", shortcut: "3" },
  { id: "export", label: "Export", shortcut: "4" },
  { id: "compute", label: "Compute", shortcut: "5" },
  { id: "settings", label: "Settings", shortcut: "6" },
];

export const WorkspaceTopBar: React.FC<Props> = ({
  leftCreateOpen,
  rightRefineOpen,
  activeWorkspace,
  exportOpen,
  consoleOpen,
  selectedJob,
  activeRunningJob,
  activeVariant,
  runtime,
  activeWorkersCount,
  onSelectNav,
  onToggleConsole,
  onSelectVariant,
}) => {
  const [helpOpen, setHelpOpen] = useState(false);
  const helpRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (!helpOpen) return;
    const onDown = (e: PointerEvent) => {
      if (helpRef.current && !helpRef.current.contains(e.target as Node)) {
        setHelpOpen(false);
      }
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setHelpOpen(false);
    };
    window.addEventListener("pointerdown", onDown);
    window.addEventListener("keydown", onKey);
    return () => {
      window.removeEventListener("pointerdown", onDown);
      window.removeEventListener("keydown", onKey);
    };
  }, [helpOpen]);

  const isTransitioning =
    runtime.status === "ALLOCATING" ||
    runtime.status === "BOOTSTRAPPING" ||
    runtime.status === "DISCONNECTING" ||
    runtime.status === "RECONNECTING";

  const statusTone =
    runtime.status === "ACTIVE_IDLE"
      ? "is-ok"
      : runtime.status === "ACTIVE_BUSY" || isTransitioning
      ? "is-busy"
      : runtime.status === "FAILED" || runtime.status === "ALLOCATION_LIMITED"
      ? "is-err"
      : "is-off";

  const gpuSummary =
    activeWorkersCount > 1
      ? `${activeWorkersCount} GPUs ${runtime.status === "ACTIVE_BUSY" ? "busy" : "ready"}`
      : runtime.status === "ACTIVE_IDLE"
      ? `${runtime.gpu_type} ready`
      : runtime.status === "ACTIVE_BUSY"
      ? `${runtime.gpu_type} running`
      : isTransitioning
      ? "Connecting"
      : runtime.status === "FAILED"
      ? "GPU error"
      : "Offline";

  const derivativeEntries = selectedJob ? Object.entries(selectedJob.derivatives || {}) : [];
  const assetName = selectedJob ? formatAssetTitle(selectedJob) : null;

  let runningPct: number | null = null;
  if (activeRunningJob) {
    if (
      activeRunningJob.sampler_step !== null &&
      activeRunningJob.sampler_total_steps !== null &&
      activeRunningJob.sampler_total_steps > 0
    ) {
      runningPct = Math.min(100, (activeRunningJob.sampler_step / activeRunningJob.sampler_total_steps) * 100);
    } else if (
      activeRunningJob.transfer_bytes_done !== null &&
      activeRunningJob.transfer_bytes_total !== null &&
      activeRunningJob.transfer_bytes_total > 0
    ) {
      runningPct = Math.min(100, (activeRunningJob.transfer_bytes_done / activeRunningJob.transfer_bytes_total) * 100);
    }
  }

  const isNavActive = (id: TopNavId): boolean => {
    if (exportOpen) return id === "export";
    if (activeWorkspace !== "stage") return activeWorkspace === id;
    if (id === "create") return leftCreateOpen;
    if (id === "refine") return rightRefineOpen;
    return false;
  };

  const handleTabKeyDown = (e: React.KeyboardEvent, idx: number) => {
    let targetIdx: number | null = null;
    if (e.key === "ArrowRight") targetIdx = (idx + 1) % NAV_ITEMS.length;
    else if (e.key === "ArrowLeft") targetIdx = (idx - 1 + NAV_ITEMS.length) % NAV_ITEMS.length;
    else if (e.key === "Home") targetIdx = 0;
    else if (e.key === "End") targetIdx = NAV_ITEMS.length - 1;
    if (targetIdx !== null) {
      e.preventDefault();
      const target = NAV_ITEMS[targetIdx];
      onSelectNav(target.id);
      document.getElementById(`workspace-nav-${target.id}`)?.focus();
    }
  };

  return (
    <header className="studio-topbar" role="banner">
      <div className="topbar-left">
        <div className="topbar-brand">
          <svg width="16" height="16" viewBox="0 0 16 16" fill="none" aria-hidden="true">
            <rect x="1" y="1" width="14" height="14" stroke="#73C7B2" strokeWidth="1.5" />
            <rect x="5" y="5" width="6" height="6" fill="#73C7B2" />
          </svg>
          <h1 className="brand-name">OpenMesh Studio</h1>
        </div>

        {assetName && (
          <div className="topbar-crumb" title={assetName}>
            <span className="crumb-sep" aria-hidden="true">/</span>
            <span className="asset-crumb">{assetName}</span>
            {derivativeEntries.length > 0 && (
              <select
                className="select-inline"
                aria-label="Active mesh variant"
                value={activeVariant}
                onChange={(e) => onSelectVariant(e.target.value)}
              >
                <option value="master">Master</option>
                {derivativeEntries.map(([k]) => (
                  <option key={k} value={k}>
                    {k}
                  </option>
                ))}
              </select>
            )}
          </div>
        )}
      </div>

      <nav className="topbar-nav" aria-label="Workspace panels and views">
        {NAV_ITEMS.map((item, idx) => {
          const active = isNavActive(item.id);
          return (
            <button
              key={item.id}
              id={`workspace-nav-${item.id}`}
              type="button"
              aria-pressed={active}
              className={`topbar-nav-btn ${active ? "is-active" : ""}`}
              onClick={() => onSelectNav(item.id)}
              onKeyDown={(e) => handleTabKeyDown(e, idx)}
              title={`${item.label} (${item.shortcut})`}
            >
              <span>{item.label}</span>
            </button>
          );
        })}
      </nav>

      <div className="topbar-right">
        <button
          type="button"
          className={`topbar-compute-chip ${statusTone}`}
          onClick={() => onSelectNav("compute")}
          title={runtime.status_detail || "Open Compute workspace (5)"}
        >
          <span className={`topbar-dot ${statusTone}`} aria-hidden="true" />
          <span className="topbar-compute-label">{gpuSummary}</span>
        </button>

        <button
          type="button"
          className={`topbar-action-btn ${consoleOpen ? "is-active" : ""}`}
          onClick={onToggleConsole}
          aria-expanded={consoleOpen}
          aria-controls="diagnostics-console"
          title="Toggle Diagnostics Console (`)"
        >
          <Terminal size={15} aria-hidden="true" />
          <span className="desktop-only-label">Console</span>
        </button>

        <div className="help-anchor" ref={helpRef}>
          <button
            type="button"
            className="om-icon-btn"
            aria-haspopup="dialog"
            aria-expanded={helpOpen}
            aria-label="Keyboard shortcuts"
            title="Keyboard shortcuts (?)"
            onClick={() => setHelpOpen((v) => !v)}
          >
            <HelpCircle size={15} aria-hidden="true" />
          </button>
          {helpOpen && (
            <div className="shortcuts-popover" role="dialog" aria-label="Keyboard shortcuts">
              <div className="shortcuts-title">Studio Shortcuts</div>
              <div className="shortcut-row"><span>Toggle Create / Refine</span><kbd>1</kbd> <kbd>2</kbd></div>
              <div className="shortcut-row"><span>Library / Export / Compute / Settings</span><kbd>3</kbd>–<kbd>6</kbd></div>
              <div className="shortcut-row"><span>Toggle Diagnostics Console</span><kbd>`</kbd></div>
              <div className="shortcut-row"><span>Move / Rotate / Scale Gizmo</span><kbd>W</kbd> <kbd>E</kbd> <kbd>R</kbd></div>
              <div className="shortcut-row"><span>Turntable / Reset View</span><kbd>Space</kbd> <kbd>F</kbd></div>
              <div className="shortcut-row"><span>Undo / Redo (Refine)</span><kbd>Ctrl+Z</kbd></div>
            </div>
          )}
        </div>
      </div>

      {activeRunningJob && (
        <div
          className="topbar-progress-track"
          role="progressbar"
          aria-label="Active job progress"
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuenow={runningPct !== null ? Math.round(runningPct) : undefined}
        >
          <div
            className={runningPct !== null ? "topbar-progress-fill" : "topbar-progress-indeterminate"}
            style={runningPct !== null ? { transform: `scaleX(${Math.max(0.04, runningPct / 100)})` } : undefined}
          />
        </div>
      )}
    </header>
  );
};
