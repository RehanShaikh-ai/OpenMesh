import React, { useEffect, useRef, useState } from "react";
import {
  Activity,
  AlertTriangle,
  ChevronDown,
  ChevronRight,
  Clock,
  Cpu,
  FolderKanban,
  HardDrive,
  Loader2,
  PlusSquare,
  Power,
  RefreshCw,
  RotateCcw,
  Settings,
  SlidersHorizontal,
  Terminal,
  Trash2,
  Zap,
} from "lucide-react";
import { studioApi } from "../api";
import { ExportMenu } from "./ExportMenu";
import type {
  BudgetScope,
  ExecutionMode,
  ExportPresetOption,
  GpuType,
  IntermediateCacheSummary,
  JobRecord,
  RuntimeState,
  SimplificationBackend,
  StudioSettings,
  WorkerState,
} from "../types";

interface Props {
  runtime: RuntimeState;
  workers: WorkerState[];
  intermediateCache?: IntermediateCacheSummary;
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
  workers,
  intermediateCache,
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
  const [workerBusyId, setWorkerBusyId] = useState<string | null>(null);
  const [expandedWorkers, setExpandedWorkers] = useState<Record<string, boolean>>({});
  const [runtimeOpen, setRuntimeOpen] = useState(false);
  const [nowSec, setNowSec] = useState(() => Date.now() / 1000);
  const [warnDraft, setWarnDraft] = useState<string>(() =>
    settings.ccu_warn_threshold != null ? String(settings.ccu_warn_threshold) : "5"
  );
  const [capDraft, setCapDraft] = useState<string>(() =>
    settings.ccu_budget_cap != null ? String(settings.ccu_budget_cap) : "20"
  );
  const popoverRef = useRef<HTMLDivElement | null>(null);

  const execMode: ExecutionMode = (settings.execution_mode || runtime.execution_mode || "standard") as ExecutionMode;
  const targetWorkers = Math.max(1, Math.min(3, settings.target_workers || runtime.target_workers || 1));
  const activeWorkersCount =
    workers.length > 0
      ? workers.filter((w) =>
          ["ALLOCATING", "BOOTSTRAPPING", "ACTIVE_IDLE", "ACTIVE_BUSY", "RECONNECTING"].includes(w.status)
        ).length
      : runtime.active_workers_count || 0;

  useEffect(() => {
    setSelectedGpu(settings.preferred_gpu || "L4");
  }, [settings.preferred_gpu]);

  useEffect(() => {
    if (settings.ccu_warn_threshold != null) {
      setWarnDraft(String(settings.ccu_warn_threshold));
    }
  }, [settings.ccu_warn_threshold]);

  useEffect(() => {
    if (settings.ccu_budget_cap != null) {
      setCapDraft(String(settings.ccu_budget_cap));
    }
  }, [settings.ccu_budget_cap]);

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
      await studioApi.connectPool({
        mode: execMode,
        target_workers: execMode === "standard" ? 1 : targetWorkers,
        gpu_type: selectedGpu,
      });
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
      await studioApi.disconnectAllWorkers();
      await onRefresh();
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const handleWorkerAction = async (workerId: string, action: "connect" | "disconnect" | "reconnect") => {
    if (action === "connect" && !googleAuthenticated) {
      onOpenSetup();
      return;
    }
    setWorkerBusyId(workerId);
    try {
      if (action === "connect") await studioApi.connectWorker(workerId, selectedGpu);
      else if (action === "disconnect") await studioApi.disconnectWorker(workerId);
      else await studioApi.reconnectWorker(workerId);
      await onRefresh();
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      setWorkerBusyId(null);
    }
  };

  const handleCleanupCache = async (mode: "expired" | "all") => {
    setBusy(true);
    try {
      await studioApi.cleanupIntermediateCache({ mode });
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

  const handleResetCu = async () => {
    try {
      await studioApi.resetCuTracking();
      await onRefresh();
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    }
  };

  const parsePositiveNumber = (raw: string, min: number): number | null => {
    const val = Number(raw);
    if (!Number.isFinite(val) || val < min) return null;
    return Math.round(val * 100) / 100;
  };

  const commitWarnThreshold = () => {
    const val = parsePositiveNumber(warnDraft, 0.1);
    if (val === null) {
      setWarnDraft(settings.ccu_warn_threshold != null ? String(settings.ccu_warn_threshold) : "5");
      return;
    }
    if (val !== settings.ccu_warn_threshold) {
      void toggleSetting({ ccu_warn_threshold: val });
    }
  };

  const commitCapValue = () => {
    const val = parsePositiveNumber(capDraft, 0.5);
    if (val === null) {
      setCapDraft(settings.ccu_budget_cap != null ? String(settings.ccu_budget_cap) : "20");
      return;
    }
    if (val !== settings.ccu_budget_cap) {
      void toggleSetting({ ccu_budget_cap: val });
    }
  };

  const sessionCu = runtime.session_ccu_consumed ?? 0;
  const cumulativeCu = settings.ccu_consumed_tracked ?? 0;
  const isAgentVerification = runtime.budget_mode === "agent_verification";
  const hasBudgetWarning = Boolean(runtime.budget_warning_active && runtime.budget_warning_message);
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
            <span className="mode-pill-xs">
              {execMode === "parallel" ? "Par" : execMode === "adaptive" ? "Adp" : "Std"}
            </span>
            <span>
              {activeWorkersCount > 1
                ? `${activeWorkersCount} GPUs ${runtime.status === "ACTIVE_BUSY" ? "Busy" : "Ready"}`
                : statusLabel[runtime.status] || runtime.status}
            </span>
            {countdown && <span className="mono-xs muted-text">{countdown}</span>}
            {hasBudgetWarning && (
              <AlertTriangle size={12} className="text-warn" aria-label="Soft CU warning active" />
            )}
            <ChevronDown size={12} className="muted-text" />
          </button>

          {runtimeOpen && (
            <div className="popover-menu runtime-popover" role="dialog" aria-label="Runtime & Telemetry">
              <div className="popover-header">
                <span className="popover-title">GPU Pool ({activeWorkersCount}/{execMode === "standard" ? 1 : targetWorkers})</span>
                {isConnected && (
                  <span className={`health-tag ${runtime.worker_health === "HEALTHY" ? "ok" : "warn"}`}>
                    <Activity size={11} /> {runtime.worker_health}
                  </span>
                )}
              </div>

              {(runtime.pool_notice || runtime.status_detail) && (
                <div className="popover-detail">{runtime.pool_notice || runtime.status_detail}</div>
              )}

              <div className="pool-mode-row">
                <div className="segmented-sm" role="group" aria-label="Execution Mode">
                  {(["standard", "parallel", "adaptive"] as ExecutionMode[]).map((m) => (
                    <button
                      key={m}
                      type="button"
                      className={`seg-btn-sm ${execMode === m ? "is-active" : ""}`}
                      onClick={() =>
                        void toggleSetting({
                          execution_mode: m,
                          target_workers: m === "standard" ? 1 : Math.max(2, targetWorkers),
                        })
                      }
                    >
                      {m === "standard" ? "Standard" : m === "parallel" ? "Parallel" : "Adaptive"}
                    </button>
                  ))}
                </div>
                {execMode !== "standard" && (
                  <select
                    className="select-xs"
                    value={targetWorkers}
                    onChange={(e) => void toggleSetting({ target_workers: Number(e.target.value) })}
                    aria-label="Target GPUs"
                  >
                    <option value={2}>2 GPUs</option>
                    <option value={3}>3 GPUs</option>
                  </select>
                )}
              </div>

              <div className="runtime-action-row">
                <select
                  className="select-sm"
                  value={selectedGpu}
                  disabled={isTransitioning || busy}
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
                    Connect{execMode === "parallel" ? ` (${targetWorkers})` : ""}
                  </button>
                ) : (
                  <button
                    type="button"
                    className="btn btn-danger btn-sm"
                    onClick={handleDisconnect}
                    disabled={busy || isTransitioning}
                  >
                    {busy || isTransitioning ? <Loader2 size={13} className="spin" /> : <Power size={13} />}
                    Stop All
                  </button>
                )}
              </div>

              {workers.length > 0 && (
                <div className="worker-list-compact">
                  {workers.map((w) => {
                    const wActive = ["ALLOCATING", "BOOTSTRAPPING", "ACTIVE_IDLE", "ACTIVE_BUSY", "RECONNECTING"].includes(
                      w.status
                    );
                    const wExpanded = Boolean(expandedWorkers[w.worker_id]);
                    const wBusy = workerBusyId === w.worker_id;
                    const wDot =
                      w.status === "ACTIVE_IDLE"
                        ? "dot-ok"
                        : w.status === "ACTIVE_BUSY" || w.status === "ALLOCATING" || w.status === "BOOTSTRAPPING"
                        ? "dot-active"
                        : w.status === "ALLOCATION_LIMITED" || w.status === "RECONNECTING" || w.worker_health === "DEGRADED"
                        ? "dot-warn"
                        : w.status === "FAILED"
                        ? "dot-err"
                        : "dot-off";
                    return (
                      <div key={w.worker_id} className="worker-card-mini">
                        <div className="worker-card-row">
                          <button
                            type="button"
                            className="worker-expand-btn"
                            onClick={() =>
                              setExpandedWorkers((prev) => ({ ...prev, [w.worker_id]: !prev[w.worker_id] }))
                            }
                            aria-label={`Toggle diagnostics for ${w.worker_id}`}
                          >
                            {wExpanded ? <ChevronDown size={12} /> : <ChevronRight size={12} />}
                            <span className={`status-dot ${wDot}`} />
                            <span className="mono-xs">{w.worker_id.replace("worker-", "W")}</span>
                            <span className="muted-xs">{w.gpu_type}</span>
                          </button>

                          <div className="worker-meta-inline">
                            {w.loaded_models.length > 0 && (
                              <span className="warm-pill" title={`Warm model(s): ${w.loaded_models.join(", ")}`}>
                                {w.loaded_models[0]}
                              </span>
                            )}
                            {w.active_job_id && (
                              <span className="mono-xs text-accent">{w.active_job_id.slice(0, 6)}</span>
                            )}
                            {w.status === "ALLOCATION_LIMITED" && (
                              <span className="mono-xs text-warn">Limit</span>
                            )}
                            {wActive ? (
                              <button
                                type="button"
                                className="btn btn-ghost btn-xs"
                                disabled={wBusy}
                                onClick={() => void handleWorkerAction(w.worker_id, "disconnect")}
                                title={`Disconnect ${w.worker_id}`}
                              >
                                {wBusy ? <Loader2 size={10} className="spin" /> : "Stop"}
                              </button>
                            ) : (
                              <button
                                type="button"
                                className="btn btn-ghost btn-xs"
                                disabled={wBusy}
                                onClick={() => void handleWorkerAction(w.worker_id, "connect")}
                                title={`Connect ${w.worker_id}`}
                              >
                                {wBusy ? <Loader2 size={10} className="spin" /> : "Start"}
                              </button>
                            )}
                          </div>
                        </div>

                        {wExpanded && (
                          <div className="worker-diag-drawer">
                            <div className="kv-row">
                              <span className="kv-label">Session</span>
                              <span className="mono-xs">{w.session_name} · {w.status}</span>
                            </div>
                            <div className="kv-row">
                              <span className="kv-label">Attributed CU</span>
                              <span className="mono-xs">{(w.session_ccu_attributed || 0).toFixed(3)} CU</span>
                            </div>
                            {w.vram_total_mb ? (
                              <div className="kv-row">
                                <span className="kv-label">VRAM / Util</span>
                                <span className="mono-xs">
                                  {w.gpu_util_pct ?? 0}% · {((w.vram_used_mb ?? 0) / 1024).toFixed(1)}/
                                  {(w.vram_total_mb / 1024).toFixed(1)} GB
                                </span>
                              </div>
                            ) : null}
                            {w.status_detail && <div className="muted-xs">{w.status_detail}</div>}
                            {w.last_error && <div className="text-err-xs">{w.last_error}</div>}
                            {wActive && (
                              <div className="worker-diag-actions">
                                <button
                                  type="button"
                                  className="btn btn-ghost btn-xs"
                                  disabled={wBusy}
                                  onClick={() => void handleWorkerAction(w.worker_id, "reconnect")}
                                >
                                  <RefreshCw size={10} /> Reconnect
                                </button>
                              </div>
                            )}
                          </div>
                        )}
                      </div>
                    );
                  })}
                </div>
              )}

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
                  <span className="kv-label">
                    Session CU
                    {runtime.session_ccu_source === "estimated" && isConnected ? " (est.)" : ""}
                  </span>
                  <span className={`mono-xs ${hasBudgetWarning ? "text-warn" : ""}`}>
                    {sessionCu.toFixed(2)} CU
                    {isAgentVerification && runtime.agent_budget_cap
                      ? ` / ${runtime.agent_budget_cap.toFixed(1)} CU`
                      : settings.ccu_cap_enabled &&
                        settings.ccu_cap_scope === "session" &&
                        settings.ccu_budget_cap != null
                      ? ` / ${settings.ccu_budget_cap.toFixed(1)} CU`
                      : ""}
                  </span>
                </div>
                <div className="kv-row">
                  <span className="kv-label">Cumulative CU</span>
                  <div className="inline-actions">
                    <span className="mono-xs">
                      {cumulativeCu.toFixed(2)} CU
                      {!isAgentVerification &&
                      settings.ccu_cap_enabled &&
                      settings.ccu_cap_scope === "cumulative" &&
                      settings.ccu_budget_cap != null
                        ? ` / ${settings.ccu_budget_cap.toFixed(1)} CU`
                        : ""}
                    </span>
                    <button
                      type="button"
                      className="icon-btn-xs"
                      onClick={() => void handleResetCu()}
                      title="Reset personal cumulative CU counter"
                      aria-label="Reset cumulative CU"
                    >
                      <RotateCcw size={11} />
                    </button>
                  </div>
                </div>
              </div>

              {isAgentVerification && (
                <div className="cu-mode-banner">
                  Agent verification budget active ({runtime.agent_budget_cap?.toFixed(1)} CU cap). Personal
                  cumulative CU is isolated.
                </div>
              )}

              {hasBudgetWarning && (
                <div className="cu-warn-banner" role="status">
                  <AlertTriangle size={12} />
                  <span>{runtime.budget_warning_message}</span>
                </div>
              )}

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

                <div className="popover-divider" />

                <div className="popover-sublabel">Compute Guard (Optional)</div>

                <div className="kv-row">
                  <span className="kv-label">Guard Scope</span>
                  <select
                    className="select-xs"
                    value={settings.ccu_cap_scope || "session"}
                    disabled={isAgentVerification}
                    onChange={(e) =>
                      void toggleSetting({ ccu_cap_scope: e.target.value as BudgetScope })
                    }
                  >
                    <option value="session">Per session</option>
                    <option value="cumulative">Cumulative</option>
                  </select>
                </div>

                <div className="guard-input-row">
                  <label className="checkbox-row">
                    <input
                      type="checkbox"
                      checked={Boolean(settings.ccu_warn_enabled)}
                      disabled={isAgentVerification}
                      onChange={(e) => {
                        const checked = e.target.checked;
                        const val = parsePositiveNumber(warnDraft, 0.1) ?? 5;
                        void toggleSetting(
                          checked
                            ? { ccu_warn_enabled: true, ccu_warn_threshold: settings.ccu_warn_threshold ?? val }
                            : { ccu_warn_enabled: false }
                        );
                      }}
                    />
                    <span>Soft warning (never stops)</span>
                  </label>
                  <div className="guard-num-wrap">
                    <input
                      type="number"
                      min={0.1}
                      step={0.5}
                      className="input-xs"
                      value={warnDraft}
                      disabled={isAgentVerification || !settings.ccu_warn_enabled}
                      onChange={(e) => setWarnDraft(e.target.value)}
                      onBlur={commitWarnThreshold}
                      onKeyDown={(e) => {
                        if (e.key === "Enter") commitWarnThreshold();
                      }}
                      aria-label="Soft CU warning threshold"
                    />
                    <span className="mono-xs muted-text">CU</span>
                  </div>
                </div>

                <div className="guard-input-row">
                  <label className="checkbox-row">
                    <input
                      type="checkbox"
                      checked={Boolean(settings.ccu_cap_enabled)}
                      disabled={isAgentVerification}
                      onChange={(e) => {
                        const checked = e.target.checked;
                        const val = parsePositiveNumber(capDraft, 0.5) ?? 20;
                        void toggleSetting(
                          checked
                            ? { ccu_cap_enabled: true, ccu_budget_cap: settings.ccu_budget_cap ?? val }
                            : { ccu_cap_enabled: false }
                        );
                      }}
                    />
                    <span>Optional strict cap</span>
                  </label>
                  <div className="guard-num-wrap">
                    <input
                      type="number"
                      min={0.5}
                      step={1}
                      className="input-xs"
                      value={capDraft}
                      disabled={isAgentVerification || !settings.ccu_cap_enabled}
                      onChange={(e) => setCapDraft(e.target.value)}
                      onBlur={commitCapValue}
                      onKeyDown={(e) => {
                        if (e.key === "Enter") commitCapValue();
                      }}
                      aria-label="Optional strict CU cap"
                    />
                    <span className="mono-xs muted-text">CU</span>
                  </div>
                </div>

                <div className="popover-divider" />

                <div className="popover-sublabel">
                  <HardDrive size={11} /> Local Stage Checkpoints & Cache
                </div>
                <label className="checkbox-row">
                  <input
                    type="checkbox"
                    checked={settings.intermediate_sync_enabled !== false}
                    onChange={(e) => void toggleSetting({ intermediate_sync_enabled: e.target.checked })}
                  />
                  <span>Sync resumable stage checkpoints (zstd)</span>
                </label>
                {intermediateCache && (
                  <div className="kv-row">
                    <span className="kv-label">
                      {intermediateCache.stage_count} stages · {intermediateCache.compression_ratio}x
                    </span>
                    <div className="inline-actions">
                      <span className="mono-xs">
                        {(intermediateCache.total_bytes / 1_000_000).toFixed(1)} MB
                      </span>
                      <button
                        type="button"
                        className="btn btn-ghost btn-xs"
                        disabled={busy || intermediateCache.total_bytes === 0}
                        onClick={() => void handleCleanupCache("expired")}
                        title="Enforce retention & cache budget"
                      >
                        Trim
                      </button>
                      <button
                        type="button"
                        className="icon-btn-xs"
                        disabled={busy || intermediateCache.total_bytes === 0}
                        onClick={() => void handleCleanupCache("all")}
                        title="Clear all inactive local checkpoints"
                      >
                        <Trash2 size={11} />
                      </button>
                    </div>
                  </div>
                )}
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
