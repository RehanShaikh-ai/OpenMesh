import React, { useEffect, useState } from "react";
import {
  Activity,
  AlertTriangle,
  Clock,
  Cpu,
  Flame,
  Loader2,
  Power,
  RefreshCw,
  Settings,
  Zap,
} from "lucide-react";
import { studioApi } from "../api";
import type { GpuType, RuntimeState, StudioSettings } from "../types";

interface Props {
  runtime: RuntimeState;
  settings: StudioSettings;
  googleAuthenticated: boolean;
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
  onOpenSetup,
  onRefresh,
  onError,
}) => {
  const [selectedGpu, setSelectedGpu] = useState<GpuType>(settings.preferred_gpu || "L4");
  const [busy, setBusy] = useState(false);
  const [nowSec, setNowSec] = useState(() => Date.now() / 1000);

  useEffect(() => {
    setSelectedGpu(settings.preferred_gpu || "L4");
  }, [settings.preferred_gpu]);

  useEffect(() => {
    const id = window.setInterval(() => setNowSec(Date.now() / 1000), 1000);
    return () => window.clearInterval(id);
  }, []);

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

  const statusMeta: Record<string, { label: string; cls: string }> = {
    DISCONNECTED: { label: "Disconnected", cls: "badge-offline" },
    ALLOCATING: { label: `Allocating ${runtime.gpu_type}...`, cls: "badge-busy" },
    BOOTSTRAPPING: { label: "Bootstrapping ComfyUI...", cls: "badge-busy" },
    ACTIVE_IDLE: { label: `${runtime.gpu_name_reported || runtime.gpu_type} Ready`, cls: "badge-ok" },
    ACTIVE_BUSY: { label: `${runtime.gpu_type} Generating`, cls: "badge-active" },
    RECONNECTING: { label: "Reconnecting CLI...", cls: "badge-warn" },
    DISCONNECTING: { label: "Confirming Stop...", cls: "badge-warn" },
    FAILED: { label: "Runtime Attention", cls: "badge-err" },
  };
  const badge = statusMeta[runtime.status] || { label: runtime.status, cls: "badge-offline" };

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

  return (
    <header className="studio-header">
      <div className="brand-block">
        <div className="brand-mark">OM</div>
        <div>
          <div className="brand-title">OpenMesh Studio</div>
          <div className="brand-sub">Colab Headless ComfyUI 3D</div>
        </div>
      </div>

      <div className="runtime-controls-strip">
        <span className={`status-badge ${badge.cls}`}>
          {isTransitioning || runtime.status === "RECONNECTING" ? (
            <Loader2 size={13} className="spin" />
          ) : runtime.status === "FAILED" ? (
            <AlertTriangle size={13} />
          ) : (
            <span className="status-dot" />
          )}
          {badge.label}
        </span>

        {isConnected && (
          <span
            className={`health-pill ${
              runtime.worker_health === "HEALTHY"
                ? "health-ok"
                : runtime.worker_health === "DEGRADED"
                ? "health-warn"
                : "health-off"
            }`}
            title="Independent ComfyUI worker health"
          >
            <Activity size={12} /> Worker {runtime.worker_health}
          </span>
        )}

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
            className="btn btn-primary btn-sm"
            onClick={handleConnect}
            disabled={busy || isTransitioning}
          >
            {busy || isTransitioning ? <Loader2 size={14} className="spin" /> : <Zap size={14} />}
            Connect
          </button>
        ) : (
          <button
            className="btn btn-danger btn-sm"
            onClick={handleDisconnect}
            disabled={busy || isTransitioning}
          >
            {busy || isTransitioning ? <Loader2 size={14} className="spin" /> : <Power size={14} />}
            Disconnect
          </button>
        )}
      </div>

      <div className="telemetry-strip">
        {runtime.vram_total_mb ? (
          <div className="metric-chip" title="Remote GPU Utilization & VRAM">
            <Cpu size={13} />
            <span>
              GPU {runtime.gpu_util_pct ?? 0}% • VRAM {((runtime.vram_used_mb ?? 0) / 1024).toFixed(1)}/
              {(runtime.vram_total_mb / 1024).toFixed(1)} GB
            </span>
            {runtime.ram_total_mb ? (
              <span className="muted-xs">
                • RAM {((runtime.ram_used_mb ?? 0) / 1024).toFixed(1)}/{(runtime.ram_total_mb / 1024).toFixed(0)} GB
              </span>
            ) : null}
          </div>
        ) : null}

        <div className="metric-chip" title="Colab Compute Unit Balance, Burn Rate & Session Safety Cap">
          <Flame size={13} />
          <span>
            {runtime.ccu_balance !== null ? `${runtime.ccu_balance.toFixed(2)} CU` : "CCU --"}
            {runtime.ccu_burn_rate_per_hour !== null ? ` (${runtime.ccu_burn_rate_per_hour.toFixed(2)}/hr)` : ""}
          </span>
          <span className={`muted-xs ${budgetRemaining <= 1.5 ? "text-warn" : ""}`}>
            • Used {settings.ccu_consumed_tracked.toFixed(2)}/{settings.ccu_budget_cap.toFixed(1)} CU
          </span>
        </div>

        <div className="idle-guard-group">
          {countdown !== null && (
            <div className="idle-countdown" title="Auto-disconnect idle countdown (runs in backend even if tab closes)">
              <Clock size={13} />
              <span>Idle stop {countdown}</span>
              <button className="btn-link-xs" onClick={handleExtend}>
                <RefreshCw size={11} /> Extend
              </button>
            </div>
          )}

          <select
            className="select-xs"
            value={settings.idle_timeout_seconds}
            onChange={(e) => void toggleSetting({ idle_timeout_seconds: Number(e.target.value) })}
            title="Idle auto-disconnect timeout"
          >
            <option value={600}>Idle: 10m</option>
            <option value={900}>Idle: 15m</option>
            <option value={1800}>Idle: 30m</option>
            <option value={3600}>Idle: 60m</option>
          </select>

          <label className="toggle-pill" title="Pause idle auto-disconnect while keeping budget cap active">
            <input
              type="checkbox"
              checked={settings.keep_gpu_warm}
              onChange={(e) => void toggleSetting({ keep_gpu_warm: e.target.checked })}
            />
            <span>Keep warm</span>
          </label>

          <label className="toggle-pill" title="Automatically disconnect GPU as soon as the FIFO queue finishes">
            <input
              type="checkbox"
              checked={settings.disconnect_on_queue_complete}
              onChange={(e) => void toggleSetting({ disconnect_on_queue_complete: e.target.checked })}
            />
            <span>Stop on queue end</span>
          </label>
        </div>

        <button className="btn btn-ghost btn-sm" onClick={onOpenSetup} title="Google Auth, HF Token & Local Cache">
          <Settings size={15} />
          Setup
        </button>
      </div>
    </header>
  );
};
