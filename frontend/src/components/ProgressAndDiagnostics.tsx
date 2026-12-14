import React, { useEffect, useRef, useState } from "react";
import { AlertCircle, X } from "lucide-react";
import { studioApi } from "../api";
import type { JobEventLog, JobRecord, RuntimeState, StudioSettings } from "../types";

interface Props {
  open: boolean;
  onClose: () => void;
  job: JobRecord | null;
  runtime: RuntimeState;
  settings: StudioSettings;
  onRetryJob: (job: JobRecord) => void;
}

function formatDuration(seconds: number): string {
  const total = Math.max(0, Math.floor(seconds));
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const s = total % 60;
  if (h > 0) return `${h}h ${m}m ${s}s`;
  if (m > 0) return `${m}m ${s}s`;
  return `${s}s`;
}

function formatBytes(bytes: number | null): string {
  if (!bytes || bytes <= 0) return "0 MB";
  if (bytes >= 1_000_000_000) return `${(bytes / 1_000_000_000).toFixed(2)} GB`;
  return `${(bytes / 1_000_000).toFixed(1)} MB`;
}

export const ProgressAndDiagnostics: React.FC<Props> = ({
  open,
  onClose,
  job,
  runtime,
  settings,
  onRetryJob,
}) => {
  const [logs, setLogs] = useState<JobEventLog[]>([]);
  const [nowSec, setNowSec] = useState(() => Date.now() / 1000);
  const [dismissedBannerKey, setDismissedBannerKey] = useState<string | null>(null);
  const stepTimingRef = useRef<{ stage: string; firstStep: number; firstTs: number } | null>(null);

  const isRunning =
    job !== null &&
    ["PREPARING_MODELS", "RUNNING", "TRANSFERRING_GLB", "VALIDATING"].includes(job.status);

  useEffect(() => {
    if (!isRunning) return;
    const id = window.setInterval(() => setNowSec(Date.now() / 1000), 1000);
    return () => window.clearInterval(id);
  }, [isRunning]);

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
    if (!open || !job) return;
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
  }, [open, job?.id, job?.updated_at]);

  if (!open) return null;

  let measuredEtaSec: number | null = null;
  if (job) {
    if (
      job.sampler_step !== null &&
      job.sampler_total_steps !== null &&
      job.sampler_total_steps > 0
    ) {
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
      ["PREPARING_MODELS", "TRANSFERRING_GLB"].includes(job.status) &&
      job.transfer_speed_mbps &&
      job.transfer_speed_mbps > 0.05
    ) {
      const remBytes = Math.max(0, job.transfer_bytes_total - job.transfer_bytes_done);
      measuredEtaSec = remBytes / 1_000_000 / job.transfer_speed_mbps;
    }
  }

  const elapsedSec =
    job && !isRunning && typeof job.metrics?.total_elapsed_seconds === "number"
      ? job.metrics.total_elapsed_seconds
      : job && job.started_at
      ? (job.completed_at || nowSec) - job.started_at
      : null;

  const issueText =
    job && (job.status === "FAILED" || job.status === "FAILED_OOM")
      ? job.error_message || runtime.last_error
      : runtime.last_error;
  const issueKey = issueText ? `${job?.id || "rt"}:${issueText}` : null;

  return (
    <section className="bottom-drawer" aria-label="Runtime Diagnostics">
      <div className="drawer-header">
        <div className="row-gap">
          <span className="drawer-title">
            {job ? `${job.model.toUpperCase()} · ${job.stage}` : runtime.status_detail || "Diagnostics"}
          </span>
          {job?.stage_detail && <span className="muted-xs">{job.stage_detail}</span>}
        </div>

        <div className="row-gap">
          {job?.cache_status && <span className="mono-xs muted-text">Cache: {job.cache_status}</span>}
          {job?.sampler_step !== null && job?.sampler_total_steps ? (
            <span className="mono-xs">
              Step {job.sampler_step}/{job.sampler_total_steps}
            </span>
          ) : null}
          {job?.transfer_bytes_total &&
          ["PREPARING_MODELS", "TRANSFERRING_GLB"].includes(job.status) ? (
            <span className="mono-xs">
              {formatBytes(job.transfer_bytes_done)} / {formatBytes(job.transfer_bytes_total)}
              {job.transfer_speed_mbps ? ` (${job.transfer_speed_mbps.toFixed(1)} MB/s)` : ""}
            </span>
          ) : null}
          {elapsedSec !== null && elapsedSec >= 0 && (
            <span className="mono-xs muted-text">
              Elapsed {formatDuration(elapsedSec)}
              {isRunning && measuredEtaSec !== null ? ` · ETA ~${formatDuration(measuredEtaSec)}` : ""}
            </span>
          )}
          <button type="button" className="icon-btn-xs" onClick={onClose} aria-label="Close Diagnostics">
            <X size={15} />
          </button>
        </div>
      </div>

      {issueText && issueKey !== dismissedBannerKey && (
        <div className="diag-issue-bar">
          <div className="row-gap">
            <AlertCircle size={14} className="text-err" />
            <span>
              {job?.status === "FAILED_OOM" ? "VRAM limit reached: " : ""}
              {issueText}
            </span>
          </div>
          <div className="row-gap">
            {job && (job.status === "FAILED" || job.status === "FAILED_OOM") && (
              <button type="button" className="btn btn-secondary btn-xs" onClick={() => onRetryJob(job)}>
                Re-queue Job
              </button>
            )}
            <button
              type="button"
              className="icon-btn-xs"
              onClick={() => setDismissedBannerKey(issueKey)}
              aria-label="Dismiss error"
            >
              <X size={13} />
            </button>
          </div>
        </div>
      )}

      <div className="diag-stats-row">
        <span>
          Upload:{" "}
          <strong className="mono-xs">
            {settings.measured_upload_mbps !== null
              ? `${settings.measured_upload_mbps.toFixed(2)} MB/s`
              : "--"}
          </strong>
        </span>
        <span>
          HF Ingress:{" "}
          <strong className="mono-xs">
            {settings.measured_hf_download_mbps !== null
              ? `${settings.measured_hf_download_mbps.toFixed(2)} MB/s`
              : "--"}
          </strong>
        </span>
        <span>
          Restore Path:{" "}
          <strong className="mono-xs">{settings.preferred_restore_method || "pending"}</strong>
        </span>
        <span>
          Runtime: <strong className="mono-xs">{runtime.status_detail || "--"}</strong>
        </span>
      </div>

      <div className="log-console">
        {logs.length === 0 ? (
          <div className="muted-xs">No execution events recorded for the active job yet.</div>
        ) : (
          logs.map((ev) => (
            <div key={ev.id} className={`log-line level-${ev.level.toLowerCase()}`}>
              <span className="log-ts">{new Date(ev.created_at * 1000).toLocaleTimeString()}</span>
              <span className="log-type">[{ev.event_type}]</span>
              <span className="log-msg">{ev.message}</span>
            </div>
          ))
        )}
      </div>
    </section>
  );
};
