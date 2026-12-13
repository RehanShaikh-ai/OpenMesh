import React, { useEffect, useRef, useState } from "react";
import { AlertCircle, ChevronDown, ChevronUp, Database, Gauge, Terminal } from "lucide-react";
import { studioApi } from "../api";
import type { JobEventLog, JobRecord, RuntimeState, StudioSettings } from "../types";

interface Props {
  job: JobRecord | null;
  runtime: RuntimeState;
  settings: StudioSettings;
  onRetryJob: (job: JobRecord) => void;
}

function formatDuration(seconds: number): string {
  const s = Math.max(0, Math.floor(seconds));
  const m = Math.floor(s / 60);
  const rem = s % 60;
  return m > 0 ? `${m}m ${rem}s` : `${rem}s`;
}

function formatBytes(bytes: number | null): string {
  if (!bytes || bytes <= 0) return "0 MB";
  if (bytes >= 1_000_000_000) return `${(bytes / 1_000_000_000).toFixed(2)} GB`;
  return `${(bytes / 1_000_000).toFixed(1)} MB`;
}

export const ProgressAndDiagnostics: React.FC<Props> = ({ job, runtime, settings, onRetryJob }) => {
  const [expanded, setExpanded] = useState(false);
  const [logs, setLogs] = useState<JobEventLog[]>([]);
  const [nowSec, setNowSec] = useState(() => Date.now() / 1000);
  const stepTimingRef = useRef<{ stage: string; firstStep: number; firstTs: number } | null>(null);

  const isRunning =
    job !== null &&
    ["PREPARING_MODELS", "RUNNING", "TRANSFERRING_GLB", "VALIDATING"].includes(job.status);

  useEffect(() => {
    if (!isRunning) return;
    const id = window.setInterval(() => setNowSec(Date.now() / 1000), 1000);
    return () => window.clearInterval(id);
  }, [isRunning]);

  // Track real measured sampler step velocity within the current ComfyUI sampling stage only
  useEffect(() => {
    if (!job || job.sampler_step === null || !job.sampler_total_steps) {
      stepTimingRef.current = null;
      return;
    }
    const cur = stepTimingRef.current;
    if (!cur || cur.stage !== job.stage || job.sampler_step < cur.firstStep) {
      stepTimingRef.current = {
        stage: job.stage,
        firstStep: job.sampler_step,
        firstTs: Date.now() / 1000,
      };
    }
  }, [job?.stage, job?.sampler_step, job?.sampler_total_steps]);

  useEffect(() => {
    if (!expanded || !job) return;
    let active = true;
    const load = async () => {
      try {
        const res = await studioApi.getJobLogs(job.id);
        if (active) setLogs(res.events);
      } catch {
        // ignore transient poll error
      }
    };
    void load();
    const id = window.setInterval(() => void load(), 2500);
    return () => {
      active = false;
      window.clearInterval(id);
    };
  }, [expanded, job?.id, job?.updated_at]);

  // Authentic progress fraction ONLY when measurable (sampler steps or byte transfer)
  let measuredRatio: number | null = null;
  let measuredEtaSec: number | null = null;

  if (job) {
    if (
      job.sampler_step !== null &&
      job.sampler_total_steps !== null &&
      job.sampler_total_steps > 0
    ) {
      measuredRatio = Math.min(1, job.sampler_step / job.sampler_total_steps);
      const st = stepTimingRef.current;
      if (st && st.stage === job.stage && job.sampler_step - st.firstStep >= 2) {
        const dt = Date.now() / 1000 - st.firstTs;
        const secPerStep = dt / (job.sampler_step - st.firstStep);
        const remSteps = Math.max(0, job.sampler_total_steps - job.sampler_step);
        if (secPerStep > 0 && isFinite(secPerStep)) {
          measuredEtaSec = remSteps * secPerStep;
        }
      }
    } else if (
      job.transfer_bytes_done !== null &&
      job.transfer_bytes_total !== null &&
      job.transfer_bytes_total > 0 &&
      ["PREPARING_MODELS", "TRANSFERRING_GLB"].includes(job.status)
    ) {
      measuredRatio = Math.min(1, job.transfer_bytes_done / job.transfer_bytes_total);
      if (job.transfer_speed_mbps && job.transfer_speed_mbps > 0.05) {
        const remBytes = Math.max(0, job.transfer_bytes_total - job.transfer_bytes_done);
        measuredEtaSec = remBytes / 1_000_000 / job.transfer_speed_mbps;
      }
    }
  }

  const elapsedSec =
    job && job.started_at
      ? (job.completed_at || nowSec) - job.started_at
      : null;

  return (
    <section className="bottom-diagnostics">
      <div className="progress-summary-bar">
        <div className="stage-info">
          <span className="stage-primary">
            {job ? `${job.model.toUpperCase()} — ${job.stage}` : runtime.status_detail || "Ready"}
          </span>
          {job?.stage_detail && <span className="muted-xs">• {job.stage_detail}</span>}
        </div>

        <div className="stage-metrics">
          {job?.cache_status && (
            <span className="pill pill-neutral" title="Checkpoint cache status">
              <Database size={11} /> Cache: {job.cache_status}
            </span>
          )}

          {job?.sampler_step !== null && job?.sampler_total_steps ? (
            <span className="pill pill-active">
              Step {job.sampler_step} / {job.sampler_total_steps}
            </span>
          ) : null}

          {job?.transfer_bytes_total &&
          ["PREPARING_MODELS", "TRANSFERRING_GLB"].includes(job.status) ? (
            <span className="pill pill-neutral">
              {formatBytes(job.transfer_bytes_done)} / {formatBytes(job.transfer_bytes_total)}
              {job.transfer_speed_mbps ? ` (${job.transfer_speed_mbps.toFixed(1)} MB/s)` : ""}
            </span>
          ) : null}

          {elapsedSec !== null && elapsedSec >= 0 && (
            <span className="muted-xs">
              Elapsed: <strong>{formatDuration(elapsedSec)}</strong>
              {isRunning && measuredEtaSec !== null
                ? ` • Stage ETA: ~${formatDuration(measuredEtaSec)}`
                : ""}
            </span>
          )}

          <button
            className="btn btn-ghost btn-xs"
            onClick={() => setExpanded((e) => !e)}
          >
            <Terminal size={13} />
            Diagnostics
            {expanded ? <ChevronDown size={13} /> : <ChevronUp size={13} />}
          </button>
        </div>
      </div>

      {/* Honest progress bar: determinate only when steps/bytes are genuinely measured; indeterminate pulse otherwise */}
      {isRunning && (
        <div className="progress-track">
          {measuredRatio !== null ? (
            <div className="progress-fill" style={{ width: `${Math.round(measuredRatio * 100)}%` }} />
          ) : (
            <div className="progress-indeterminate" />
          )}
        </div>
      )}

      {/* Actionable Failure & Recovery Banner */}
      {(runtime.last_error || (job && (job.status === "FAILED" || job.status === "FAILED_OOM"))) && (
        <div className="recovery-banner">
          <div className="row-gap">
            <AlertCircle size={16} />
            <div>
              <strong>
                {job?.status === "FAILED_OOM"
                  ? "GPU VRAM Limit Reached (Quality Never Silently Reduced)"
                  : "Execution Issue"}
              </strong>
              <div className="muted-xs">
                {job?.error_message || runtime.last_error}
              </div>
            </div>
          </div>
          {job && (job.status === "FAILED" || job.status === "FAILED_OOM") && (
            <button className="btn btn-secondary btn-xs" onClick={() => onRetryJob(job)}>
              Re-queue Job
            </button>
          )}
        </div>
      )}

      {expanded && (
        <div className="diagnostics-drawer">
          <div className="diag-stats-row">
            <span>
              <Gauge size={12} /> Measured Upload:{" "}
              <strong>
                {settings.measured_upload_mbps !== null
                  ? `${settings.measured_upload_mbps.toFixed(2)} MB/s`
                  : "Unmeasured"}
              </strong>
            </span>
            <span>
              Measured Colab HF Ingress:{" "}
              <strong>
                {settings.measured_hf_download_mbps !== null
                  ? `${settings.measured_hf_download_mbps.toFixed(2)} MB/s`
                  : "Unmeasured"}
              </strong>
            </span>
            <span>
              Active Restoration Path:{" "}
              <strong>{settings.preferred_restore_method || "Pending first connect"}</strong>
            </span>
            <span>
              Runtime Detail: <strong>{runtime.status_detail || "--"}</strong>
            </span>
          </div>

          <div className="log-console">
            {logs.length === 0 ? (
              <div className="muted-xs">Select a job to inspect detailed ComfyUI & Colab CLI execution events.</div>
            ) : (
              logs.map((ev) => (
                <div key={ev.id} className={`log-line level-${ev.level.toLowerCase()}`}>
                  <span className="log-ts">
                    {new Date(ev.created_at * 1000).toLocaleTimeString()}
                  </span>
                  <span className="log-type">[{ev.event_type}]</span>
                  <span className="log-msg">{ev.message}</span>
                </div>
              ))
            )}
          </div>
        </div>
      )}
    </section>
  );
};
