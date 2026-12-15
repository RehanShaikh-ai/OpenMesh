import React, { useEffect, useRef, useState } from "react";
import { AlertCircle, Play, X } from "lucide-react";
import { studioApi } from "../api";
import type {
  IntermediateCacheSummary,
  JobEventLog,
  JobRecord,
  RuntimeState,
  StudioSettings,
  WorkerState,
} from "../types";

interface Props {
  open: boolean;
  embedded?: boolean;
  onClose: () => void;
  job: JobRecord | null;
  jobs?: JobRecord[];
  runtime: RuntimeState;
  workers?: WorkerState[];
  intermediateCache?: IntermediateCacheSummary;
  settings: StudioSettings;
  onRetryJob: (job: JobRecord) => void;
  onRefresh?: () => Promise<void>;
}

function formatJobModel(model: string): string {
  if (model === "pixal3d") return "Pixal3D";
  if (model === "pixal3d_multiview") return "Pixal3D Multi-View";
  if (model === "trellis2") return "TRELLIS.2";
  return model;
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
  embedded = false,
  onClose,
  job,
  jobs = [],
  runtime,
  workers = [],
  intermediateCache,
  settings,
  onRetryJob,
  onRefresh,
}) => {
  const [logs, setLogs] = useState<JobEventLog[]>([]);
  const [nowSec, setNowSec] = useState(() => Date.now() / 1000);
  const [dismissedBannerKey, setDismissedBannerKey] = useState<string | null>(null);
  const [selectedWorkerTab, setSelectedWorkerTab] = useState<string>("all");
  const stepTimingRef = useRef<{ stage: string; firstStep: number; firstTs: number } | null>(null);

  const selectedWorker =
    selectedWorkerTab !== "all" ? workers.find((w) => w.worker_id === selectedWorkerTab) || null : null;
  const workerJob =
    selectedWorker?.active_job_id
      ? jobs.find((j) => j.id === selectedWorker.active_job_id) || job
      : job;
  const displayJob = selectedWorkerTab === "all" ? job : workerJob;

  const isRunning =
    displayJob !== null &&
    ["PREPARING_MODELS", "RUNNING", "TRANSFERRING_GLB", "VALIDATING"].includes(displayJob.status);

  useEffect(() => {
    if (!isRunning) return;
    const id = window.setInterval(() => setNowSec(Date.now() / 1000), 1000);
    return () => window.clearInterval(id);
  }, [isRunning]);

  useEffect(() => {
    if (!displayJob || displayJob.sampler_step === null || !displayJob.sampler_total_steps) {
      stepTimingRef.current = null;
      return;
    }
    const cur = stepTimingRef.current;
    if (!cur || cur.stage !== displayJob.stage || displayJob.sampler_step < cur.firstStep) {
      stepTimingRef.current = {
        stage: displayJob.stage,
        firstStep: displayJob.sampler_step,
        firstTs: Date.now() / 1000,
      };
    }
  }, [displayJob?.stage, displayJob?.sampler_step, displayJob?.sampler_total_steps]);

  useEffect(() => {
    if (!open || !displayJob) return;
    let active = true;
    const load = async () => {
      try {
        const res = await studioApi.getJobLogs(displayJob.id);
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
  }, [open, displayJob?.id, displayJob?.updated_at]);

  if (!open) return null;

  let measuredEtaSec: number | null = null;
  if (displayJob) {
    if (
      displayJob.sampler_step !== null &&
      displayJob.sampler_total_steps !== null &&
      displayJob.sampler_total_steps > 0
    ) {
      const st = stepTimingRef.current;
      if (st && st.stage === displayJob.stage && displayJob.sampler_step - st.firstStep >= 2) {
        const dt = Date.now() / 1000 - st.firstTs;
        const secPerStep = dt / (displayJob.sampler_step - st.firstStep);
        const remSteps = Math.max(0, displayJob.sampler_total_steps - displayJob.sampler_step);
        if (secPerStep > 0 && isFinite(secPerStep)) {
          measuredEtaSec = remSteps * secPerStep;
        }
      }
    } else if (
      displayJob.transfer_bytes_done !== null &&
      displayJob.transfer_bytes_total !== null &&
      displayJob.transfer_bytes_total > 0 &&
      ["PREPARING_MODELS", "TRANSFERRING_GLB"].includes(displayJob.status) &&
      displayJob.transfer_speed_mbps &&
      displayJob.transfer_speed_mbps > 0.05
    ) {
      const remBytes = Math.max(0, displayJob.transfer_bytes_total - displayJob.transfer_bytes_done);
      measuredEtaSec = remBytes / 1_000_000 / displayJob.transfer_speed_mbps;
    }
  }

  const elapsedSec =
    displayJob && !isRunning && typeof displayJob.metrics?.total_elapsed_seconds === "number"
      ? displayJob.metrics.total_elapsed_seconds
      : displayJob && displayJob.started_at
      ? (displayJob.completed_at || nowSec) - displayJob.started_at
      : null;

  const issueText =
    displayJob && (displayJob.status === "FAILED" || displayJob.status === "FAILED_OOM")
      ? displayJob.error_message || selectedWorker?.last_error || runtime.last_error
      : selectedWorker?.last_error || runtime.last_error;
  const issueKey = issueText ? `${displayJob?.id || "rt"}:${issueText}` : null;
  const hasCheckpoints = Boolean(displayJob && Object.keys(displayJob.checkpoint_manifest || {}).length > 0);

  return (
    <section className={embedded ? "inspector-section embedded-diagnostics" : "bottom-drawer"} aria-label="Runtime Diagnostics">
      <div className={embedded ? "section-header-row" : "drawer-header"}>
        <div className="row-gap">
          <span className={embedded ? "section-heading" : "drawer-title"}>
            {displayJob
              ? `${formatJobModel(displayJob.model)} · ${displayJob.stage}`
              : selectedWorker?.status_detail || runtime.status_detail || "Live Telemetry"}
          </span>
          {workers.length > 0 && (
            <div className="segmented-sm" role="tablist" aria-label="Worker Diagnostics Filter">
              <button
                type="button"
                className={`seg-btn-sm ${selectedWorkerTab === "all" ? "is-active" : ""}`}
                onClick={() => setSelectedWorkerTab("all")}
              >
                Pool
              </button>
              {workers.map((w) => (
                <button
                  key={w.worker_id}
                  type="button"
                  className={`seg-btn-sm ${selectedWorkerTab === w.worker_id ? "is-active" : ""}`}
                  onClick={() => setSelectedWorkerTab(w.worker_id)}
                >
                  {w.worker_id.replace("worker-", "W")}
                  {w.status === "ACTIVE_BUSY" ? "●" : ""}
                </button>
              ))}
            </div>
          )}
          {displayJob?.stage_detail && <span className="muted-xs">{displayJob.stage_detail}</span>}
        </div>

        <div className="row-gap">
          {displayJob?.assigned_worker_id && (
            <span className="worker-tag-xs">
              {displayJob.assigned_worker_id.replace("worker-", "Worker ")}
            </span>
          )}
          {displayJob?.cache_status && (
            <span className="mono-xs muted-text">
              Cache: {displayJob.cache_status.toLowerCase().replace(/_/g, " ")}
            </span>
          )}
          {displayJob?.sampler_step !== null && displayJob?.sampler_total_steps ? (
            <span className="mono-xs">
              Step {displayJob.sampler_step}/{displayJob.sampler_total_steps}
            </span>
          ) : null}
          {displayJob?.transfer_bytes_total &&
          ["PREPARING_MODELS", "TRANSFERRING_GLB"].includes(displayJob.status) ? (
            <span className="mono-xs">
              {formatBytes(displayJob.transfer_bytes_done)} / {formatBytes(displayJob.transfer_bytes_total)}
              {displayJob.transfer_speed_mbps ? ` (${displayJob.transfer_speed_mbps.toFixed(1)} MB/s)` : ""}
            </span>
          ) : null}
          {elapsedSec !== null && elapsedSec >= 0 && (
            <span className="mono-xs muted-text">
              Elapsed {formatDuration(elapsedSec)}
              {isRunning && measuredEtaSec !== null ? ` · ETA ~${formatDuration(measuredEtaSec)}` : ""}
            </span>
          )}
          {!embedded && (
            <button type="button" className="icon-btn-xs" onClick={onClose} aria-label="Close Diagnostics">
              <X size={15} />
            </button>
          )}
        </div>
      </div>

      {issueText && issueKey !== dismissedBannerKey && (
        <div className="diag-issue-bar">
          <div className="row-gap">
            <AlertCircle size={14} className="text-err" />
            <span>
              {displayJob?.status === "FAILED_OOM" ? "VRAM limit reached: " : ""}
              {issueText}
            </span>
          </div>
          <div className="row-gap">
            {displayJob && hasCheckpoints && (displayJob.status === "FAILED" || displayJob.status === "FAILED_OOM") && (
              <button
                type="button"
                className="btn btn-primary btn-xs"
                onClick={() => {
                  void studioApi.resumeJobCheckpoint(displayJob.id).then(() => onRefresh?.());
                }}
              >
                <Play size={11} /> Resume Checkpoint
              </button>
            )}
            {displayJob && (displayJob.status === "FAILED" || displayJob.status === "FAILED_OOM") && (
              <button type="button" className="btn btn-secondary btn-xs" onClick={() => onRetryJob(displayJob)}>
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
          Checkpoint Sync:{" "}
          <strong className="mono-xs">
            {intermediateCache && intermediateCache.stage_count > 0
              ? `${intermediateCache.stage_count} stages (${intermediateCache.compression_ratio}x, ${intermediateCache.avg_transfer_speed_mbps ?? "--"} MB/s)`
              : "idle"}
          </strong>
        </span>
        <span>
          {selectedWorker ? `${selectedWorker.worker_id}: ` : "Pool: "}
          <strong className="mono-xs">
            {selectedWorker
              ? `${selectedWorker.status} · ${(selectedWorker.session_ccu_attributed || 0).toFixed(3)} CU`
              : runtime.status_detail || "--"}
          </strong>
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
