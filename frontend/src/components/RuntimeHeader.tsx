import React, { useEffect, useRef, useState } from "react";
import {
  Activity,
  ChevronDown,
  Clock,
  Cpu,
  FolderKanban,
  Loader2,
  PlusSquare,
  Power,
  RefreshCw,
  Settings,
  SlidersHorizontal,
  Terminal,
  Zap,
} from "lucide-react";
import { studioApi } from "../api";
import { ExportMenu } from "./ExportMenu";
import type { ExportPresetOption, GpuType, JobRecord, RuntimeState, SimplificationBackend, StudioSettings } from "../types";

interface Props {
  runtime: RuntimeState;
  settings: StudioSettings;
  googleAuthenticated: boolean;
  selectedJob: JobRecord | null;
  activeRunningJob: JobRecord | null;
  activeVariant: string;
  exportPresets: ExportPresetOption[];
  simplificationBackends?: SimplificationBackend[];
  defaultSimplificationBackend?: SimplificationBackend;
  defaultMeshoptTargetError?: number;
  createOpen: boolean;
  lookDevOpen: boolean;
  historyOpen: boolean;
  diagnosticsOpen: boolean;
  onToggleCreate: () => void;
  onToggleLookDev: () => void;
  onToggleHistory: () => void;
  onToggleDiagnostics: () => void;
  onSelectVariant: (variant: string) => void;
  onOpenSetup: () => void;
  onRefresh: () => Promise<void>;
  onError: (msg: string) => void;
}

function formatCountdown(deadlineSec: number | null, nowSec: number): string | null {
  if (!deadlineSec) return null;
  const rem = Math.max(0, Math.floor(deadlineSec - nowSec));
  const m = Math.floor(rem / 60);
  const s = rem % 60;
  return `${m}:${s.toString().padStart(2, "0")}`;
}

export const RuntimeHeader: React.FC<Props> = ({
  runtime,
  settings,
  googleAuthenticated,
  selectedJob,
  activeRunningJob,
  activeVariant,
  exportPresets,
  simplificationBackends,
  defaultSimplificationBackend,
  defaultMeshoptTargetError,
  createOpen,
  lookDevOpen,
  historyOpen,
  diagnosticsOpen,
  onToggleCreate,
  onToggleLookDev,
  onToggleHistory,
  onToggleDiagnostics,
  onSelectVariant,
  onOpenSetup,
  onRefresh,
  onError,
}) => {
  const [selectedGpu, setSelectedGpu] = useState<GpuType>(settings.preferred_gpu || "L4");
  const [busy, setBusy] = useState(false);
  const [runtimeOpen, setRuntimeOpen] = useState(false);
  const [nowSec, setNowSec] = useState(() => Date.now() / 1000);
  const popoverRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    setSelectedGpu(settings.preferred_gpu || "L4");
  }, [settings.preferred_gpu]);

  useEffect(() => {
    if (!runtimeOpen && runtime.status !== "ACTIVE_IDLE") return;
    const id = window.setInterval(() => setNowSec(Date.now() / 1000), 1000);
    return () => window.clearInterval(id);
  }, [runtimeOpen, runtime.status]);

  useEffect(() => {
    if (!runtimeOpen) return;
    const onDown = (e: MouseEvent) => {
      if (popoverRef.current && !popoverRef.current.contains(e.target as Node)) {
        setRuntimeOpen(false);
      }
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setRuntimeOpen(false);
    };
    window.addEventListener("mousedown", onDown);
    window.addEventListener("keydown", onKey);
    return () => {
      window.removeEventListener("mousedown", onDown);
      window.removeEventListener("keydown", onKey);
    };
  }, [runtimeOpen]);

  const isConnected =
    runtime.status === "ACTIVE_IDLE" ||
    runtime.status === "ACTIVE_BUSY" ||
    runtime.status === "RECONNECTING";
  const isTransitioning =
    runtime.status === "ALLOCATING" ||
    runtime.status === "BOOTSTRAPPING" ||
    runtime.status === "DISCONNECTING";

  const countdown =
    runtime.status === "ACTIVE_IDLE" && !settings.keep_gpu_warm
      ? formatCountdown(runtime.idle_deadline_at, nowSec)
      : null;

  const statusLabel: Record<string, string> = {
    DISCONNECTED: "Offline",
    ALLOCATING: `Allocating ${runtime.gpu_type}`,
    BOOTSTRAPPING: "Bootstrapping",
    ACTIVE_IDLE: `${runtime.gpu_name_reported || runtime.gpu_type} Ready`,
    ACTIVE_BUSY: `${runtime.gpu_type} Busy`,
    RECONNECTING: "Reconnecting",
    DISCONNECTING: "Stopping",
    FAILED: "Runtime Error",
  };

  const dotClass =
    runtime.status === "ACTIVE_IDLE"
      ? "dot-ok"
      : runtime.status === "ACTIVE_BUSY" || isTransitioning
      ? "dot-active"
      : runtime.status === "RECONNECTING" || runtime.worker_health === "DEGRADED"
      ? "dot-warn"
      : runtime.status === "FAILED"
      ? "dot-err"
      : "dot-off";

  const handleConnect = async () => {
    if (!googleAuthenticated) {
      onOpenSetup();
      return;
    }
    setBusy(true);
    try {
      await studioApi.connectRuntime(selectedGpu);
      await onRefresh();
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const handleDisconnect = async () => {
    setBusy(true);
    try {
      await studioApi.disconnectRuntime();
      await onRefresh();
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const handleExtend = async () => {
    try {
      await studioApi.extendRuntime(settings.idle_timeout_seconds);
      await onRefresh();
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    }
  };

  const toggleSetting = async (patch: Partial<StudioSettings>) => {
    try {
      await studioApi.updateSettings(patch);
      await onRefresh();
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    }
  };

  const budgetRemaining = Math.max(0, settings.ccu_budget_cap - settings.ccu_consumed_tracked);
  const hasDiagnosticAlert = Boolean(
    runtime.last_error ||
      (selectedJob && (selectedJob.status === "FAILED" || selectedJob.status === "FAILED_OOM"))
  );

  // Compute subtle top-bar progress when a job is actively running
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

  return (
    <header className="studio-topbar">
      <div className="topbar-left">
        <button
          type="button"
          className={`bar-btn ${createOpen ? "is-open" : ""}`}
          onClick={onToggleCreate}
          title="Toggle Create & Queue drawer"
        >
          <PlusSquare size={14} />
          <span>Create</span>
        </button>

        <div className="topbar-brand">
          <span className="brand-name">OpenMesh</span>
          {selectedJob && (
            <>
              <span className="topbar-sep">/</span>
              <span className="asset-crumb" title={selectedJob.source_filename}>
                {selectedJob.source_filename}
              </span>
            </>
          )}
        </div>
      </div>

      <div className="topbar-right">
        {/* Runtime Trigger + Collapsible Telemetry/Controls Popover */}
        <div className="popover-anchor" ref={popoverRef}>
          <button
            type="button"
            className={`bar-btn runtime-trigger ${runtimeOpen ? "is-open" : ""}`}
            onClick={() => setRuntimeOpen((v) => !v)}
            title="Colab GPU runtime, telemetry & idle guard"
          >
            {isTransitioning || runtime.status === "RECONNECTING" ? (
              <Loader2 size={12} className="spin" />
            ) : (
              <span className={`status-dot ${dotClass}`} />
            )}
            <span>{statusLabel[runtime.status] || runtime.status}</span>
            {countdown && <span className="mono-xs muted-text">{countdown}</span>}
            <ChevronDown size={12} className="muted-text" />
          </button>

          {runtimeOpen && (
            <div className="popover-menu runtime-popover" role="dialog" aria-label="Runtime & Telemetry">
              <div className="popover-header">
                <span className="popover-title">Colab Runtime</span>
                {isConnected && (
                  <span className={`health-tag ${runtime.worker_health === "HEALTHY" ? "ok" : "warn"}`}>
                    <Activity size={11} /> Worker {runtime.worker_health}
                  </span>
                )}
              </div>

              {runtime.status_detail && (
                <div className="popover-detail">{runtime.status_detail}</div>
              )}

              <div className="runtime-action-row">
                <select
                  className="select-sm"
                  value={selectedGpu}
                  disabled={isConnected || isTransitioning || busy}
                  onChange={(e) => {
                    const g = e.target.value as GpuType;
                    setSelectedGpu(g);
                    void toggleSetting({ preferred_gpu: g });
                  }}
                  aria-label="Target Colab GPU"
                >
                  <option value="L4">NVIDIA L4 (24 GB)</option>
                  <option value="A100">NVIDIA A100 (40/80 GB)</option>
                  <option value="H100">NVIDIA H100 (80 GB)</option>
                  <option value="T4">NVIDIA T4 (16 GB)</option>
                </select>

                {!isConnected ? (
                  <button
                    type="button"
                    className="btn btn-primary btn-sm"
                    onClick={handleConnect}
                    disabled={busy || isTransitioning}
                  >
                    {busy || isTransitioning ? <Loader2 size={13} className="spin" /> : <Zap size={13} />}
                    Connect
                  </button>
                ) : (
                  <button
                    type="button"
                    className="btn btn-danger btn-sm"
                    onClick={handleDisconnect}
                    disabled={busy || isTransitioning}
                  >
                    {busy || isTransitioning ? <Loader2 size={13} className="spin" /> : <Power size={13} />}
                    Disconnect
                  </button>
                )}
              </div>

              <div className="popover-divider" />

              <div className="telemetry-kv-grid">
                {runtime.vram_total_mb ? (
                  <>
                    <div className="kv-row">
                      <span className="kv-label">
                        <Cpu size={12} /> GPU / VRAM
                      </span>
                      <span className="mono-xs">
                        {runtime.gpu_util_pct ?? 0}% · {((runtime.vram_used_mb ?? 0) / 1024).toFixed(1)}/
                        {(runtime.vram_total_mb / 1024).toFixed(1)} GB
                      </span>
                    </div>
                    {runtime.ram_total_mb ? (
                      <div className="kv-row">
                        <span className="kv-label">System RAM</span>
                        <span className="mono-xs">
                          {((runtime.ram_used_mb ?? 0) / 1024).toFixed(1)}/
                          {(runtime.ram_total_mb / 1024).toFixed(0)} GB
                        </span>
                      </div>
                    ) : null}
                  </>
                ) : null}

                <div className="kv-row">
                  <span className="kv-label">Colab Balance</span>
                  <span className="mono-xs">
                    {runtime.ccu_balance !== null ? `${runtime.ccu_balance.toFixed(2)} CU` : "--"}
                    {runtime.ccu_burn_rate_per_hour !== null
                      ? ` (${runtime.ccu_burn_rate_per_hour.toFixed(2)}/hr)`
                      : ""}
                  </span>
                </div>
                <div className="kv-row">
                  <span className="kv-label">Session Cap</span>
                  <span className={`mono-xs ${budgetRemaining <= 1.5 ? "text-warn" : ""}`}>
                    {settings.ccu_consumed_tracked.toFixed(2)} / {settings.ccu_budget_cap.toFixed(1)} CU
                  </span>
                </div>
              </div>

              <div className="popover-divider" />

              <div className="runtime-guards">
                {countdown !== null && (
                  <div className="kv-row">
                    <span className="kv-label">
                      <Clock size={12} /> Idle Stop
                    </span>
                    <div className="inline-actions">
                      <span className="mono-xs">{countdown}</span>
                      <button type="button" className="btn btn-ghost btn-xs" onClick={handleExtend}>
                        <RefreshCw size={11} /> Extend
                      </button>
                    </div>
                  </div>
                )}

                <div className="kv-row">
                  <span className="kv-label">Idle Timeout</span>
                  <select
                    className="select-xs"
                    value={settings.idle_timeout_seconds}
                    onChange={(e) => void toggleSetting({ idle_timeout_seconds: Number(e.target.value) })}
                  >
                    <option value={600}>10 min</option>
                    <option value={900}>15 min</option>
                    <option value={1800}>30 min</option>
                    <option value={3600}>60 min</option>
                  </select>
                </div>

                <label className="checkbox-row">
                  <input
                    type="checkbox"
                    checked={settings.keep_gpu_warm}
                    onChange={(e) => void toggleSetting({ keep_gpu_warm: e.target.checked })}
                  />
                  <span>Keep GPU warm (pause idle stop)</span>
                </label>

                <label className="checkbox-row">
                  <input
                    type="checkbox"
                    checked={settings.disconnect_on_queue_complete}
                    onChange={(e) =>
                      void toggleSetting({ disconnect_on_queue_complete: e.target.checked })
                    }
                  />
                  <span>Stop GPU when queue completes</span>
                </label>
              </div>
            </div>
          )}
        </div>

        <ExportMenu
          job={selectedJob}
          activeVariant={activeVariant}
          exportPresets={exportPresets}
          simplificationBackends={simplificationBackends}
          defaultBackend={defaultSimplificationBackend}
          defaultTargetError={defaultMeshoptTargetError}
          onSelectVariant={onSelectVariant}
          onRefresh={onRefresh}
          onError={onError}
        />

        <button
          type="button"
          className={`bar-btn ${lookDevOpen ? "is-open" : ""}`}
          onClick={onToggleLookDev}
          title="Toggle non-destructive Look Development studio"
        >
          <SlidersHorizontal size={14} />
          <span>Look Dev</span>
        </button>

        <button
          type="button"
          className={`bar-btn ${historyOpen ? "is-open" : ""}`}
          onClick={onToggleHistory}
          title="Toggle Asset Library drawer"
        >
          <FolderKanban size={14} />
          <span>Library</span>
        </button>

        <button
          type="button"
          className={`bar-btn ${diagnosticsOpen ? "is-open" : ""}`}
          onClick={onToggleDiagnostics}
          title="Toggle Runtime Diagnostics & Logs drawer"
        >
          <Terminal size={14} />
          <span>Diagnostics</span>
          {(activeRunningJob || hasDiagnosticAlert) && (
            <span className={`mini-dot ${hasDiagnosticAlert ? "dot-err" : "dot-active"}`} />
          )}
        </button>

        <button
          type="button"
          className="bar-icon-btn"
          onClick={onOpenSetup}
          title="Google Auth, HF Token & Local Cache"
          aria-label="Setup"
        >
          <Settings size={15} />
        </button>
      </div>

      {activeRunningJob && (
        <div className="topbar-progress-track" title={`${activeRunningJob.stage}`}>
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
