import React from "react";
import {
  Box,
  Cpu,
  Download,
  FolderKanban,
  Loader2,
  PanelRightClose,
  PanelRightOpen,
  PlusCircle,
  Settings,
  SlidersHorizontal,
} from "lucide-react";
import type { InspectorTab, JobRecord, RuntimeState } from "../../types";

interface Props {
  activeTab: InspectorTab;
  inspectorOpen: boolean;
  selectedJob: JobRecord | null;
  activeRunningJob: JobRecord | null;
  activeVariant: string;
  runtime: RuntimeState;
  activeWorkersCount: number;
  onSelectTab: (tab: InspectorTab) => void;
  onToggleInspector: () => void;
  onSelectVariant: (variant: string) => void;
}

const NAV_ITEMS: Array<{ id: InspectorTab; label: string; icon: React.ReactNode }> = [
  { id: "create", label: "Create", icon: <PlusCircle size={15} aria-hidden="true" /> },
  { id: "library", label: "Library", icon: <FolderKanban size={15} aria-hidden="true" /> },
  { id: "refine", label: "Refine", icon: <SlidersHorizontal size={15} aria-hidden="true" /> },
  { id: "export", label: "Export", icon: <Download size={15} aria-hidden="true" /> },
  { id: "compute", label: "Compute", icon: <Cpu size={15} aria-hidden="true" /> },
  { id: "settings", label: "Settings", icon: <Settings size={15} aria-hidden="true" /> },
];

export const WorkspaceTopBar: React.FC<Props> = ({
  activeTab,
  inspectorOpen,
  selectedJob,
  activeRunningJob,
  activeVariant,
  runtime,
  activeWorkersCount,
  onSelectTab,
  onToggleInspector,
  onSelectVariant,
}) => {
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
      ? "Connecting…"
      : runtime.status === "FAILED"
      ? "GPU error"
      : "GPU offline";

  const derivativeEntries = selectedJob ? Object.entries(selectedJob.derivatives || {}) : [];
  const assetName = selectedJob ? (selectedJob.display_name || "").trim() || selectedJob.source_filename : null;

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

  const handleTabKeyDown = (e: React.KeyboardEvent, idx: number) => {
    let targetIdx: number | null = null;
    if (e.key === "ArrowRight") targetIdx = (idx + 1) % NAV_ITEMS.length;
    else if (e.key === "ArrowLeft") targetIdx = (idx - 1 + NAV_ITEMS.length) % NAV_ITEMS.length;
    else if (e.key === "Home") targetIdx = 0;
    else if (e.key === "End") targetIdx = NAV_ITEMS.length - 1;
    if (targetIdx !== null) {
      e.preventDefault();
      const target = NAV_ITEMS[targetIdx];
      onSelectTab(target.id);
      document.getElementById(`workspace-tab-${target.id}`)?.focus();
    }
  };

  return (
    <header className="studio-topbar" role="banner">
      <div className="topbar-left">
        <div className="topbar-brand">
          <span className="brand-mark" aria-hidden="true">
            <Box size={15} strokeWidth={2} />
          </span>
          <h1 className="brand-name">OpenMesh Studio</h1>
        </div>

        {assetName && (
          <div className="topbar-asset-context">
            <span className="topbar-sep" aria-hidden="true">
              /
            </span>
            <span className="asset-crumb" title={assetName}>
              {assetName}
            </span>
            {selectedJob?.status === "COMPLETED" && derivativeEntries.length > 0 && (
              <select
                className="topbar-variant-select"
                aria-label="Active mesh variant"
                value={activeVariant}
                onChange={(e) => onSelectVariant(e.target.value)}
              >
                <option value="master">Master</option>
                {derivativeEntries.map(([key, info]) => (
                  <option key={key} value={key}>
                    {info.label || key}
                  </option>
                ))}
              </select>
            )}
          </div>
        )}
      </div>

      <nav className="topbar-nav" role="tablist" aria-label="Workspace sections">
        {NAV_ITEMS.map((item, idx) => {
          const isCurrent = inspectorOpen && activeTab === item.id;
          return (
            <button
              key={item.id}
              id={`workspace-tab-${item.id}`}
              type="button"
              role="tab"
              aria-selected={isCurrent}
              aria-controls="workspace-inspector-panel"
              className={`topbar-nav-btn ${isCurrent ? "is-active" : ""}`}
              onClick={() => onSelectTab(item.id)}
              onKeyDown={(e) => handleTabKeyDown(e, idx)}
            >
              {item.icon}
              <span>{item.label}</span>
              {item.id === "compute" && (
                <span className={`topbar-status-dot ${statusTone}`} aria-hidden="true" />
              )}
            </button>
          );
        })}
      </nav>

      <div className="topbar-right">
        <button
          type="button"
          className="topbar-compute-chip"
          onClick={() => onSelectTab("compute")}
          aria-label={`Compute status: ${gpuSummary}`}
          title="Open Compute & Queue Diagnostics"
        >
          {isTransitioning ? (
            <Loader2 size={13} className="spin" aria-hidden="true" />
          ) : (
            <span className={`topbar-status-dot ${statusTone}`} aria-hidden="true" />
          )}
          <span className="topbar-compute-label">{gpuSummary}</span>
        </button>

        <button
          type="button"
          className="topbar-inspector-toggle"
          onClick={onToggleInspector}
          aria-expanded={inspectorOpen}
          aria-label={inspectorOpen ? "Collapse inspector" : "Expand inspector"}
          title={inspectorOpen ? "Collapse right inspector" : "Expand right inspector"}
        >
          {inspectorOpen ? (
            <PanelRightClose size={16} aria-hidden="true" />
          ) : (
            <PanelRightOpen size={16} aria-hidden="true" />
          )}
        </button>
      </div>

      {activeRunningJob && (
        <div
          className="topbar-progress-track"
          role="progressbar"
          aria-label={activeRunningJob.stage}
          aria-valuenow={runningPct !== null ? Math.round(runningPct) : undefined}
          aria-valuemin={0}
          aria-valuemax={100}
        >
          {runningPct !== null ? (
            <div className="topbar-progress-fill" style={{ width: `${Math.round(runningPct)}%` }} />
          ) : (
            <div className="topbar-progress-indeterminate" />
          )}
        </div>
      )}
    </header>
  );
};
