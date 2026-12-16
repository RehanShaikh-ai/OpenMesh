import React, { useEffect, useState } from "react";
import {
  Activity,
  AlertTriangle,
  ChevronDown,
  ChevronRight,
  Clock,
  Cpu,
  Loader2,
  Power,
  RefreshCw,
  RotateCcw,
  Zap,
} from "lucide-react";
import { studioApi } from "../api";
import type {
  BudgetScope,
  ExecutionMode,
  GpuType,
  IntermediateCacheSummary,
  JobRecord,
  RuntimeState,
  StudioSettings,
  WorkerState,
} from "../types";
import { DisclosureSection } from "./ui/DisclosureSection";
import { SegmentedControl } from "./ui/SegmentedControl";
import { StudioToggle } from "./ui/StudioToggle";

interface Props {
  runtime: RuntimeState;
  workers: WorkerState[];
  settings: StudioSettings;
  googleAuthenticated: boolean;
  selectedJob: JobRecord | null;
  activeRunningJob: JobRecord | null;
  jobs: JobRecord[];
  intermediateCache?: IntermediateCacheSummary;
  stoppingAll: boolean;
  onStoppingAllChange: (pending: boolean) => void;
  onOpenSettings: () => void;
  onRetryJob: (job: JobRecord) => void;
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

export const ComputePanel: React.FC<Props> = ({
  runtime,
  workers,
  settings,
  googleAuthenticated,
  selectedJob,
  activeRunningJob,
  jobs,
  intermediateCache,
  stoppingAll,
  onStoppingAllChange,
  onOpenSettings,
  onRetryJob,
  onRefresh,
  onError,
}) => {
  const [selectedGpu, setSelectedGpu] = useState<GpuType>(settings.preferred_gpu || "L4");
  const [busy, setBusy] = useState(false);
  const [stoppingWorkers, setStoppingWorkers] = useState<Record<string, boolean>>({});
  const [workerBusyId, setWorkerBusyId] = useState<string | null>(null);
  const [expandedWorkers, setExpandedWorkers] = useState<Record<string, boolean>>({});
  const [nowSec, setNowSec] = useState(() => Date.now() / 1000);
  const [warnDraft, setWarnDraft] = useState<string>(() =>
    settings.ccu_warn_threshold != null ? String(settings.ccu_warn_threshold) : "5"
  );
  const [capDraft, setCapDraft] = useState<string>(() =>
    settings.ccu_budget_cap != null ? String(settings.ccu_budget_cap) : "20"
  );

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
    if (settings.ccu_warn_threshold != null) setWarnDraft(String(settings.ccu_warn_threshold));
  }, [settings.ccu_warn_threshold]);

  useEffect(() => {
    if (settings.ccu_budget_cap != null) setCapDraft(String(settings.ccu_budget_cap));
  }, [settings.ccu_budget_cap]);

  useEffect(() => {
    if (runtime.status !== "ACTIVE_IDLE") return;
    const id = window.setInterval(() => setNowSec(Date.now() / 1000), 1000);
    return () => window.clearInterval(id);
  }, [runtime.status]);

  const isConnected =
    runtime.status === "ACTIVE_IDLE" ||
    runtime.status === "ACTIVE_BUSY" ||
    runtime.status === "RECONNECTING";
  const isTransitioning =
    runtime.status === "ALLOCATING" ||
    runtime.status === "BOOTSTRAPPING" ||
    runtime.status === "DISCONNECTING";
  const poolStopping = stoppingAll || runtime.status === "DISCONNECTING";
  const canStopPool = isConnected || isTransitioning ||
    workers.some((w) => w.status === "FAILED" || w.status === "ALLOCATION_LIMITED");
  const countdown =
    runtime.status === "ACTIVE_IDLE" && !settings.keep_gpu_warm
      ? formatCountdown(runtime.idle_deadline_at, nowSec)
      : null;

  const toggleSetting = async (patch: Partial<StudioSettings>) => {
    try {
      await studioApi.updateSettings(patch);
      await onRefresh();
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    }
  };

  const handleConnect = async () => {
    if (!googleAuthenticated) {
      onOpenSettings();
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
      await reportConnectionError(e);
    } finally {
      setBusy(false);
    }
  };

  const reportConnectionError = async (error: unknown) => {
    const message = error instanceof Error ? error.message : String(error);
    const snapshot = await studioApi.listWorkers().catch(() => null);
    if (snapshot?.workers.some((w) => w.last_error === message && ["ALLOCATION_LIMITED", "FAILED"].includes(w.status))) {
      await onRefresh();
    } else {
      onError(message);
    }
  };

  const handleDisconnect = async () => {
    onStoppingAllChange(true);
    try {
      await studioApi.disconnectAllWorkers();
      await onRefresh();
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      onStoppingAllChange(false);
    }
  };

  const handleWorkerAction = async (workerId: string, action: "connect" | "disconnect" | "reconnect") => {
    if (action === "connect" && !googleAuthenticated) {
      onOpenSettings();
      return;
    }
    if (action === "disconnect") setStoppingWorkers((previous) => ({ ...previous, [workerId]: true }));
    else setWorkerBusyId(workerId);
    try {
      if (action === "connect") await studioApi.connectWorker(workerId, selectedGpu);
      else if (action === "disconnect") await studioApi.disconnectWorker(workerId);
      else await studioApi.reconnectWorker(workerId);
      await onRefresh();
    } catch (e) {
      if (action === "connect") await reportConnectionError(e);
      else onError(e instanceof Error ? e.message : String(e));
    } finally {
      if (action === "disconnect") setStoppingWorkers((previous) => ({ ...previous, [workerId]: false }));
      else setWorkerBusyId(null);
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
    if (val !== settings.ccu_warn_threshold) void toggleSetting({ ccu_warn_threshold: val });
  };

  const commitCapValue = () => {
    const val = parsePositiveNumber(capDraft, 0.5);
    if (val === null) {
      setCapDraft(settings.ccu_budget_cap != null ? String(settings.ccu_budget_cap) : "20");
      return;
    }
    if (val !== settings.ccu_budget_cap) void toggleSetting({ ccu_budget_cap: val });
  };

  const sessionCu = runtime.session_ccu_consumed ?? 0;
  const cumulativeCu = settings.ccu_consumed_tracked ?? 0;
  const isAgentVerification = runtime.budget_mode === "agent_verification";
  const hasBudgetWarning = Boolean(runtime.budget_warning_active && runtime.budget_warning_message);

  const activeJobRef = activeRunningJob || selectedJob;
  void onRetryJob;
  void jobs;

  return (
    <div className="workspace-grid-2">
      <div className="workspace-col">
        <section className="inspector-section">
          <div className="section-header-row">
            <div className="section-heading">
              <Cpu size={15} aria-hidden="true" />
              <span>Colab GPU Pool ({activeWorkersCount}/{execMode === "standard" ? 1 : targetWorkers})</span>
            </div>
            {isConnected && (
              <span className={`health-tag ${runtime.worker_health === "HEALTHY" ? "ok" : "warn"}`}>
                <Activity size={12} aria-hidden="true" /> {runtime.worker_health}
              </span>
            )}
          </div>

          {poolStopping ? <p className="field-hint" role="status">Stopping GPU…</p> : (runtime.pool_notice || runtime.status_detail) && (
            <p className="field-hint">{runtime.pool_notice || runtime.status_detail}</p>
          )}

          <div className="pool-mode-row">
            <SegmentedControl<ExecutionMode>
              compact
              ariaLabel="Execution mode"
              value={execMode}
              onChange={(m) =>
                void toggleSetting({
                  execution_mode: m,
                  target_workers: m === "standard" ? 1 : Math.max(2, targetWorkers),
                })
              }
              options={[
                { value: "standard", label: "Standard" },
                { value: "parallel", label: "Parallel" },
                { value: "adaptive", label: "Adaptive" },
              ]}
            />
            {execMode !== "standard" && (
              <select
                className="select-xs"
                value={targetWorkers}
                onChange={(e) => void toggleSetting({ target_workers: Number(e.target.value) })}
                aria-label="Target GPU workers"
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
              disabled={isTransitioning || busy || stoppingAll}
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

            {!canStopPool ? (
              <button
                type="button"
                className="btn btn-primary btn-sm"
                onClick={() => void handleConnect()}
                disabled={busy || isTransitioning || stoppingAll}
              >
                {busy || isTransitioning ? <Loader2 size={14} className="spin" /> : <Zap size={14} />}
                <span>{googleAuthenticated ? `Connect${execMode === "parallel" ? ` (${targetWorkers})` : ""}` : "Sign In"}</span>
              </button>
            ) : (
              <button
                type="button"
                className="btn btn-danger btn-sm"
                onClick={() => void handleDisconnect()}
                disabled={poolStopping}
              >
                {poolStopping ? <Loader2 size={14} className="spin" /> : <Power size={14} />}
                <span>{poolStopping ? "Stopping…" : "Stop All"}</span>
              </button>
            )}
          </div>

          {workers.length > 0 && (
            <div className="worker-list-compact">
              {workers.map((w, idx) => {
                const wActive = ["ALLOCATING", "BOOTSTRAPPING", "ACTIVE_IDLE", "ACTIVE_BUSY", "RECONNECTING"].includes(
                  w.status
                );
                const lockedByStandard = execMode === "standard" && idx > 0 && !wActive;
                const wExpanded = Boolean(expandedWorkers[w.worker_id]);
                const wBusy = workerBusyId === w.worker_id;
                const wStopping = stoppingWorkers[w.worker_id] || w.status === "DISCONNECTING" || (stoppingAll && wActive);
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
                  <div key={w.worker_id} className={`worker-card-mini ${lockedByStandard ? "is-muted" : ""}`}>
                    <div className="worker-card-row">
                      <button
                        type="button"
                        className="worker-expand-btn"
                        onClick={() =>
                          setExpandedWorkers((prev) => ({ ...prev, [w.worker_id]: !prev[w.worker_id] }))
                        }
                        aria-expanded={wExpanded}
                        aria-label={`Toggle details for ${w.worker_id}`}
                      >
                        {wExpanded ? <ChevronDown size={14} /> : <ChevronRight size={14} />}
                        <span className={`status-dot ${wDot}`} />
                        <span className="mono-xs">{w.worker_id.replace("worker-", "Worker ")}</span>
                        <span className="muted-xs">{w.gpu_type}</span>
                      </button>

                      <div className="worker-meta-inline">
                        {w.loaded_models.length > 0 && (
                          <span className="warm-pill" title={`Warm model(s): ${w.loaded_models.join(", ")}`}>
                            {w.loaded_models[0]}
                          </span>
                        )}
                        {wActive || wStopping ? (
                          <button
                            type="button"
                            className="btn btn-ghost btn-xs"
                            disabled={wStopping}
                            onClick={() => void handleWorkerAction(w.worker_id, "disconnect")}
                          >
                            {wStopping ? "Stopping…" : "Stop"}
                          </button>
                        ) : (
                          <button
                            type="button"
                            className="btn btn-ghost btn-xs"
                            disabled={wBusy || lockedByStandard || poolStopping}
                            title={lockedByStandard ? "Switch to Parallel or Adaptive to start extra workers" : "Start worker"}
                            onClick={() => void handleWorkerAction(w.worker_id, "connect")}
                          >
                            {wBusy ? <Loader2 size={12} className="spin" /> : lockedByStandard ? "Standard (1 GPU)" : "Start"}
                          </button>
                        )}
                      </div>
                    </div>

                    {wExpanded && (
                      <div className="worker-diag-drawer">
                        <div className="kv-row">
                          <span className="kv-label">Session</span>
                          <span className="mono-xs">
                            {w.session_name} · {w.status}
                          </span>
                        </div>
                        <div className="kv-row">
                          <span className="kv-label">Attributed CU</span>
                          <span className="mono-xs mono-num">{(w.session_ccu_attributed || 0).toFixed(3)} CU</span>
                        </div>
                        <div className="kv-row">
                          <span className="kv-label">VRAM / Util</span>
                          <span className="mono-xs mono-num">
                            {wActive && w.vram_total_mb
                              ? `${w.gpu_util_pct ?? 0}% · ${((w.vram_used_mb ?? 0) / 1024).toFixed(1)}/${(w.vram_total_mb / 1024).toFixed(1)} GB`
                              : "Offline"}
                          </span>
                        </div>
                        {w.status_detail && <div className="muted-xs">{w.status_detail}</div>}
                        {w.last_error && <div className="text-err-xs">{w.last_error}</div>}
                        {wActive && !wStopping && !["ALLOCATING", "BOOTSTRAPPING"].includes(w.status) && (
                          <div className="worker-diag-actions">
                            <button
                              type="button"
                              className="btn btn-ghost btn-xs"
                              disabled={wBusy}
                              onClick={() => void handleWorkerAction(w.worker_id, "reconnect")}
                            >
                              <RefreshCw size={12} /> Reconnect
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
        </section>
      </div>

      <div className="workspace-col">
        <section className="inspector-section">
          <div className="section-heading">Compute Balance &amp; Guardrails</div>
          <div className="kv-list">
            <div className="kv-row">
              <span className="kv-label">Active GPU / VRAM</span>
              <span className="mono-xs mono-num">
                {isConnected && runtime.vram_total_mb
                  ? `${runtime.gpu_util_pct ?? 0}% · ${((runtime.vram_used_mb ?? 0) / 1024).toFixed(1)}/${(runtime.vram_total_mb / 1024).toFixed(1)} GB`
                  : "Offline"}
              </span>
            </div>
            <div className="kv-row">
              <span className="kv-label">Colab Balance</span>
              <span className="mono-xs mono-num">
                {runtime.ccu_balance !== null ? `${runtime.ccu_balance.toFixed(2)} CU` : "--"}
                {runtime.ccu_burn_rate_per_hour !== null ? ` (${runtime.ccu_burn_rate_per_hour.toFixed(2)}/hr)` : ""}
              </span>
            </div>
            <div className="kv-row">
              <span className="kv-label">
                Session Usage{runtime.session_ccu_source === "estimated" && isConnected ? " (est.)" : ""}
              </span>
              <span className={`mono-xs mono-num ${hasBudgetWarning ? "text-warn" : ""}`}>
                {sessionCu.toFixed(2)} CU
              </span>
            </div>
            <div className="kv-row">
              <span className="kv-label">Cumulative Tracked</span>
              <div className="inline-actions">
                <span className="mono-xs mono-num">{cumulativeCu.toFixed(2)} CU</span>
                <button
                  type="button"
                  className="om-icon-btn"
                  onClick={() => void handleResetCu()}
                  title="Reset cumulative CU counter"
                  aria-label="Reset cumulative CU counter"
                >
                  <RotateCcw size={13} aria-hidden="true" />
                </button>
              </div>
            </div>
          </div>

          {hasBudgetWarning && (
            <div className="inline-notice is-warn" role="status">
              <AlertTriangle size={14} aria-hidden="true" />
              <span>{runtime.budget_warning_message}</span>
            </div>
          )}

          <DisclosureSection title="Idle shutdown & CU cap" defaultOpen>
            {countdown !== null && (
              <div className="kv-row">
                <span className="kv-label">
                  <Clock size={12} aria-hidden="true" /> Idle stop countdown
                </span>
                <div className="inline-actions">
                  <span className="mono-xs mono-num">{countdown}</span>
                  <button type="button" className="btn btn-ghost btn-xs" onClick={() => void handleExtend()}>
                    Extend
                  </button>
                </div>
              </div>
            )}

            <div className="field-row">
              <label htmlFor="compute-idle-timeout" className="field-label">
                Idle timeout
              </label>
              <select
                id="compute-idle-timeout"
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

            <StudioToggle
              label="Keep GPU warm (pause idle stop)"
              checked={settings.keep_gpu_warm}
              onChange={(v) => void toggleSetting({ keep_gpu_warm: v })}
            />

            <StudioToggle
              label="Stop GPU when queue finishes"
              checked={settings.disconnect_on_queue_complete}
              onChange={(v) => void toggleSetting({ disconnect_on_queue_complete: v })}
            />

            <div className="field-row">
              <label htmlFor="compute-guard-scope" className="field-label">
                Budget guard scope
              </label>
              <select
                id="compute-guard-scope"
                className="select-xs"
                value={settings.ccu_cap_scope || "session"}
                disabled={isAgentVerification}
                onChange={(e) => void toggleSetting({ ccu_cap_scope: e.target.value as BudgetScope })}
              >
                <option value="session">Per session</option>
                <option value="cumulative">Cumulative</option>
              </select>
            </div>

            <div className="guard-input-row">
              <StudioToggle
                compact
                label="Soft warning"
                checked={Boolean(settings.ccu_warn_enabled)}
                disabled={isAgentVerification}
                onChange={(checked) => {
                  const val = parsePositiveNumber(warnDraft, 0.1) ?? 5;
                  void toggleSetting(
                    checked
                      ? { ccu_warn_enabled: true, ccu_warn_threshold: settings.ccu_warn_threshold ?? val }
                      : { ccu_warn_enabled: false }
                  );
                }}
              />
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
              <StudioToggle
                compact
                label="Strict CU cap"
                checked={Boolean(settings.ccu_cap_enabled)}
                disabled={isAgentVerification}
                onChange={(checked) => {
                  const val = parsePositiveNumber(capDraft, 0.5) ?? 20;
                  void toggleSetting(
                    checked
                      ? { ccu_cap_enabled: true, ccu_budget_cap: settings.ccu_budget_cap ?? val }
                      : { ccu_cap_enabled: false }
                  );
                }}
              />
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
          </DisclosureSection>
        </section>

        <section className="inspector-section">
          <div className="section-heading">Transfer &amp; Sync Telemetry</div>
          <div className="kv-list">
            <div className="kv-row">
              <span className="kv-label">Upload Speed</span>
              <span className="mono-xs mono-num">
                {settings.measured_upload_mbps !== null ? `${settings.measured_upload_mbps.toFixed(2)} MB/s` : "--"}
              </span>
            </div>
            <div className="kv-row">
              <span className="kv-label">HF Ingress</span>
              <span className="mono-xs mono-num">
                {settings.measured_hf_download_mbps !== null ? `${settings.measured_hf_download_mbps.toFixed(2)} MB/s` : "--"}
              </span>
            </div>
            <div className="kv-row">
              <span className="kv-label">Checkpoint Sync</span>
              <span className="mono-xs mono-num">
                {intermediateCache && intermediateCache.stage_count > 0
                  ? `${intermediateCache.stage_count} stages · ${intermediateCache.compression_ratio}x`
                  : "Idle"}
              </span>
            </div>
            <div className="kv-row">
              <span className="kv-label">Active Job</span>
              <span className="mono-xs">
                {activeJobRef ? activeJobRef.stage : "None"}
              </span>
            </div>
          </div>
          <p className="field-hint">
            Open the bottom Console (`) for full execution logs, worker filters, and checkpoint recovery.
          </p>
        </section>
      </div>
    </div>
  );
};
