import React, { useEffect, useRef, useState } from "react";
import { HelpCircle } from "lucide-react";
import type { JobRecord, RuntimeState } from "../../types";
import { formatAssetTitle } from "../../utils/assetTitle";

export type TopNavId = "create" | "library" | "export" | "compute" | "settings";

interface Props {
  leftCreateOpen: boolean;
  activeWorkspace: "stage" | "library" | "compute" | "settings";
  exportOpen: boolean;
  selectedJob: JobRecord | null;
  activeRunningJob: JobRecord | null;
  activeVariant: string;
  runtime: RuntimeState;
  activeWorkersCount: number;
  onSelectNav: (nav: TopNavId) => void;
  onSelectVariant: (variant: string) => void;
}

const NAV_ITEMS: Array<{ id: TopNavId; label: string; shortcut: string }> = [
  { id: "create", label: "Create", shortcut: "1" },
  { id: "library", label: "Library", shortcut: "3" },
  { id: "export", label: "Export", shortcut: "4" },
  { id: "compute", label: "Compute", shortcut: "5" },
  { id: "settings", label: "Settings", shortcut: "6" },
];

export const WorkspaceTopBar: React.FC<Props> = ({
  leftCreateOpen,
  activeWorkspace,
  exportOpen,
  selectedJob,
  activeRunningJob,
  activeVariant,
  runtime,
  activeWorkersCount,
  onSelectNav,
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
          <svg
            width="20"
            height="20"
            viewBox="0 0 1024 1024"
            fill="none"
            className="brand-mark"
            aria-hidden="true"
          >
            <rect width="1024" height="1024" rx="180" fill="#101112" />
            <path d="M212.0 248.0 L764.0 196.0 L452.0 544.0 Z" fill="#2C4C44" />
            <path d="M764.0 196.0 L814.0 756.0 L452.0 544.0 Z" fill="#73C7B2" />
            <path d="M173.4 253.4 L253.4 821.4 A39.0 39.0 0 0 0 330.6 810.6 L250.6 242.6 A39.0 39.0 0 0 0 173.4 253.4 Z" fill="#73C7B2" />
            <path d="M296.5 854.7 L818.5 794.7 A39.0 39.0 0 0 0 809.5 717.3 L287.5 777.3 A39.0 39.0 0 0 0 296.5 854.7 Z" fill="#73C7B2" />
            <path d="M215.1 280.9 L767.1 228.9 A33.0 33.0 0 0 0 760.9 163.1 L208.9 215.1 A33.0 33.0 0 0 0 215.1 280.9 Z" fill="#73C7B2" />
            <path d="M320.4 832.7 L480.4 560.7 A33.0 33.0 0 0 0 423.6 527.3 L263.6 799.3 A33.0 33.0 0 0 0 320.4 832.7 Z" fill="#ADCFC6" />
            <path d="M737.2 172.0 L425.2 520.0 A36.0 36.0 0 0 0 478.8 568.0 L790.8 220.0 A36.0 36.0 0 0 0 737.2 172.0 Z" fill="#ADCFC6" />
            <circle cx="212" cy="248" r="66" fill="#101112" />
            <circle cx="212" cy="248" r="44" fill="#E8E9E6" />
            <circle cx="764" cy="196" r="74" fill="#101112" />
            <circle cx="764" cy="196" r="50" fill="#E8E9E6" />
            <circle cx="452" cy="544" r="80" fill="#101112" />
            <circle cx="452" cy="544" r="54" fill="#E8E9E6" />
            <circle cx="292" cy="816" r="66" fill="#101112" />
            <circle cx="292" cy="816" r="44" fill="#E8E9E6" />
            <circle cx="814" cy="756" r="70" fill="#101112" />
            <circle cx="814" cy="756" r="48" fill="#E8E9E6" />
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
