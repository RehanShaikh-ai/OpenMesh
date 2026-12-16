import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  AlertCircle,
  Check,
  ChevronUp,
  Copy,
  Play,
  RotateCcw,
  Search,
  Terminal,
  X,
} from "lucide-react";
import { studioApi } from "../../api";
import type {
  IntermediateCacheSummary,
  JobEventLog,
  JobRecord,
  RuntimeState,
  StudioSettings,
  WorkerState,
} from "../../types";
import { formatAssetTitle } from "../../utils/assetTitle";
import { useExitPresence } from "../../hooks/useExitPresence";

interface Props {
  open: boolean;
  height: number;
  onToggleOpen: () => void;
  onChangeHeight: (next: number) => void;
  onResetHeight: () => void;
  job: JobRecord | null;
  jobs: JobRecord[];
  runtime: RuntimeState;
  workers: WorkerState[];
  intermediateCache?: IntermediateCacheSummary;
  settings: StudioSettings;
  onRetryJob: (job: JobRecord) => void;
  onRefresh: () => Promise<void>;
}

type LogFilter = "all" | "error" | "warn" | "info" | "comfyui" | "transfer";
const EMPTY_LOGS: JobEventLog[] = [];
const ALLOCATION_DISMISSALS = "openmesh.dismissedAllocationIssues";

function workerIssue(worker: WorkerState) {
  if (!worker.last_error || !["FAILED", "ALLOCATION_LIMITED"].includes(worker.status)) return null;
  const allocationId = worker.status === "ALLOCATION_LIMITED" && worker.allocation_cooldown_until != null
    ? `allocation:${worker.worker_id}:${worker.allocation_cooldown_until}`
    : null;
  return {
    key: allocationId ?? JSON.stringify([worker.worker_id, worker.status, worker.last_error]),
    text: worker.last_error,
  };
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

export const DiagnosticsConsole: React.FC<Props> = ({
  open,
  height,
  onToggleOpen,
  onChangeHeight,
  onResetHeight,
  job,
  jobs,
  runtime,
  workers,
  intermediateCache,
  settings,
  onRetryJob,
  onRefresh,
}) => {
  const { present, exitClass, exitProps } = useExitPresence(open);
  const [logResult, setLogResult] = useState<{
    jobId: string;
    events: JobEventLog[];
    error: string | null;
  } | null>(null);
  const [selectedWorkerTab, setSelectedWorkerTab] = useState<string>("all");
  const [searchQuery, setSearchQuery] = useState("");
  const [levelFilter, setLevelFilter] = useState<LogFilter>("all");
  const [autoScroll, setAutoScroll] = useState(true);
  const [copied, setCopied] = useState(false);
  const [dismissedIssues, setDismissedIssues] = useState<Set<string>>(() => {
    try {
      const keys: unknown = JSON.parse(sessionStorage.getItem(ALLOCATION_DISMISSALS) ?? "[]");
      if (Array.isArray(keys)) {
        return new Set(keys.filter((key): key is string => typeof key === "string" && key.startsWith("allocation:")));
      }
    } catch {
      // Dismissals still work when browser storage is unavailable.
    }
    return new Set();
  });
  const [nowSec, setNowSec] = useState(() => Date.now() / 1000);
  const [dragging, setDragging] = useState(false);

  const startYRef = useRef(0);
  const startHRef = useRef(height);
  const scrollRef = useRef<HTMLDivElement | null>(null);
  const stepTimingRef = useRef<{ stage: string; firstStep: number; firstTs: number } | null>(null);

  const selectedWorker =
    selectedWorkerTab !== "all" ? workers.find((w) => w.worker_id === selectedWorkerTab) || null : null;
  const workerJob =
    selectedWorker?.active_job_id
      ? jobs.find((j) => j.id === selectedWorker.active_job_id) || job
      : job;
  const displayJob = selectedWorkerTab === "all" ? job : workerJob;
  const workerIssues = useMemo(() => workers.flatMap((worker) => {
    const issue = workerIssue(worker);
    return issue ? [issue] : [];
  }), [workers]);
  const runtimeIssue = useMemo(() => (
    runtime.last_error && ["FAILED", "ALLOCATION_LIMITED"].includes(runtime.status) && !workerIssues.length
      ? { key: JSON.stringify(["runtime", runtime.last_error]), text: runtime.last_error }
      : null
  ), [runtime.last_error, runtime.status, workerIssues.length]);
  const jobIssues = useMemo(() => jobs.flatMap((item) => {
    if (!item.error_message || !["FAILED", "FAILED_OOM"].includes(item.status)) return [];
    return [{ key: JSON.stringify([item.id, item.status, item.started_at, item.error_message]), text: item.error_message, job: item }];
  }), [jobs]);
  const displayJobIssue = jobIssues.find((issue) => issue.job.id === displayJob?.id);
  const selectedIssue = selectedWorker ? workerIssue(selectedWorker) : null;
  const visibleIssue = [
    displayJobIssue,
    selectedIssue,
    ...workerIssues,
    runtimeIssue,
  ].find((issue) => issue && !dismissedIssues.has(issue.key));

  useEffect(() => {
    const activeKeys = new Set([...workerIssues, ...jobIssues].map((issue) => issue.key));
    if (runtimeIssue) activeKeys.add(runtimeIssue.key);
    setDismissedIssues((previous) => {
      const activeDismissals = new Set([...previous].filter((key) => activeKeys.has(key)));
      return activeDismissals.size === previous.size ? previous : activeDismissals;
    });
  }, [workerIssues, jobIssues, runtimeIssue]);

  useEffect(() => {
    try {
      sessionStorage.setItem(ALLOCATION_DISMISSALS, JSON.stringify(
        [...dismissedIssues].filter((key) => key.startsWith("allocation:")),
      ));
    } catch {
      // Dismissals still work when browser storage is unavailable.
    }
  }, [dismissedIssues]);
  const currentLogs = logResult?.jobId === displayJob?.id ? logResult : null;
  const logs = currentLogs?.events ?? EMPTY_LOGS;
  const logError = currentLogs?.error;
  const logsLoading = Boolean(displayJob && !currentLogs);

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
    const jobId = displayJob.id;
    let active = true;
    const load = async () => {
      try {
        const res = await studioApi.getJobLogs(jobId);
        if (active) {
          setLogResult({ jobId, events: res.events, error: null });
        }
      } catch (e) {
        if (active) {
          setLogResult((previous) => ({
            jobId,
            events: previous?.jobId === jobId ? previous.events : EMPTY_LOGS,
            error: e instanceof Error ? e.message : "Unable to load execution logs",
          }));
        }
      }
    };
    void load();
    const id = window.setInterval(() => void load(), 2500);
    return () => {
      active = false;
      window.clearInterval(id);
    };
  }, [open, displayJob?.id, displayJob?.updated_at]);

  useEffect(() => {
    if (!dragging) return;
    const onMove = (e: PointerEvent) => {
      const delta = startYRef.current - e.clientY;
      const next = Math.max(160, Math.min(480, startHRef.current + delta));
      onChangeHeight(next);
    };
    const onUp = () => setDragging(false);
    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onUp);
    window.addEventListener("pointercancel", onUp);
    window.addEventListener("blur", onUp);
    document.body.style.userSelect = "none";
    document.body.style.cursor = "row-resize";
    return () => {
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
      window.removeEventListener("pointercancel", onUp);
      window.removeEventListener("blur", onUp);
      document.body.style.userSelect = "";
      document.body.style.cursor = "";
    };
  }, [dragging, onChangeHeight]);

  const filteredLogs = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return logs.filter((ev) => {
      const lvl = ev.level.toLowerCase();
      const evt = ev.event_type.toLowerCase();
      const msg = ev.message.toLowerCase();

      if (levelFilter === "error" && lvl !== "error") return false;
      if (levelFilter === "warn" && lvl !== "warn" && lvl !== "warning") return false;
      if (levelFilter === "info" && lvl !== "info") return false;
      if (levelFilter === "comfyui" && !evt.includes("comfy") && !msg.includes("comfy")) return false;
      if (
        levelFilter === "transfer" &&
        !evt.includes("transfer") &&
        !evt.includes("upload") &&
        !evt.includes("download") &&
        !msg.includes("mb/s")
      ) {
        return false;
      }

      if (q && !msg.includes(q) && !evt.includes(q) && !lvl.includes(q)) return false;
      return true;
    });
  }, [logs, searchQuery, levelFilter]);

  useEffect(() => {
    if (!open || !autoScroll || !scrollRef.current) return;
    scrollRef.current.scrollTop = scrollRef.current.scrollHeight;
  }, [open, autoScroll, filteredLogs]);

  const handleCopyLogs = async () => {
    const text = filteredLogs
      .map(
        (ev) =>
          `${new Date(ev.created_at * 1000).toLocaleTimeString()} [${ev.level.toUpperCase()}] [${ev.event_type}] ${ev.message}`
      )
      .join("\n");
    try {
      await navigator.clipboard.writeText(text || "No events recorded.");
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      setLogResult((previous) =>
        previous && previous.jobId === displayJob?.id
          ? { ...previous, error: "Clipboard permission denied" }
          : previous
      );
    }
  };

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

  const issueText = visibleIssue?.text;
  const hasCheckpoints = Boolean(displayJob && Object.keys(displayJob.checkpoint_manifest || {}).length > 0);
  const activeJobLabel = displayJob ? formatAssetTitle(displayJob) : "No active job";

  return (
    <section
      id="diagnostics-console"
      className={`diagnostics-dock ${open ? "is-open" : "is-collapsed"} ${dragging ? "is-resizing" : ""}`}
      style={{ "--console-height": `${height}px` } as React.CSSProperties}
      aria-label="Diagnostics Console"
    >
      {open && (
        <div
          className="console-resize-handle"
          role="separator"
          aria-orientation="horizontal"
          aria-label="Resize Diagnostics Console"
          aria-valuemin={160}
          aria-valuemax={480}
          aria-valuenow={height}
          tabIndex={0}
          title="Drag to resize · Double-click to reset height"
          onPointerDown={(e) => {
            e.preventDefault();
            startYRef.current = e.clientY;
            startHRef.current = height;
            setDragging(true);
          }}
          onDoubleClick={onResetHeight}
          onKeyDown={(e) => {
            if (e.key === "ArrowUp") {
              e.preventDefault();
              onChangeHeight(Math.min(480, height + 24));
            } else if (e.key === "ArrowDown") {
              e.preventDefault();
              onChangeHeight(Math.max(160, height - 24));
            } else if (e.key === "Home") {
              e.preventDefault();
              onResetHeight();
            }
          }}
        />
      )}

      {/* Always-visible 28px Console Header / Status Rail */}
      <div className="console-rail">
        <div className="console-rail-left">
          <button
            type="button"
            className="console-toggle-btn"
            onClick={onToggleOpen}
            aria-expanded={open}
            aria-controls="diagnostics-console-body"
            title="Toggle Diagnostics Console (`)"
          >
            <Terminal size={14} aria-hidden="true" />
            <span>Console</span>
            <ChevronUp className="console-chevron" size={14} aria-hidden="true" />
          </button>

          <span className="console-sep" aria-hidden="true" />

          <span className="console-summary-text">
            {displayJob ? `${activeJobLabel} · ${displayJob.stage}` : runtime.status_detail || "Idle"}
          </span>

          {issueText && (
            <span className="console-alert-pill">
              <AlertCircle size={12} aria-hidden="true" />
              <span>Attention</span>
            </span>
          )}
        </div>

        <div className="console-rail-right">
          {displayJob?.sampler_step !== null && displayJob?.sampler_total_steps ? (
            <span className="mono-xs">
              Step {displayJob.sampler_step}/{displayJob.sampler_total_steps}
            </span>
          ) : null}
          {elapsedSec !== null && elapsedSec >= 0 && (
            <span className="mono-xs muted-text">
              {formatDuration(elapsedSec)}
              {isRunning && measuredEtaSec !== null ? ` · ETA ${formatDuration(measuredEtaSec)}` : ""}
            </span>
          )}
          <span className="mono-xs muted-text">
            Up {settings.measured_upload_mbps !== null ? `${settings.measured_upload_mbps.toFixed(1)} MB/s` : "--"}
          </span>
          <span className="mono-xs muted-text">
            HF {settings.measured_hf_download_mbps !== null ? `${settings.measured_hf_download_mbps.toFixed(1)} MB/s` : "--"}
          </span>
        </div>
      </div>

      {present && (
        <div id="diagnostics-console-body" className={`console-body${exitClass}`} {...exitProps}>
          {/* Toolbar: Worker tabs + Search + Filters + Auto-scroll + Copy */}
          <div className="console-toolbar">
            <div className="console-toolbar-group">
              <div className="om-segmented is-compact" role="tablist" aria-label="Worker log source">
                <button
                  type="button"
                  role="tab"
                  aria-selected={selectedWorkerTab === "all"}
                  className={`om-segment-btn ${selectedWorkerTab === "all" ? "is-active" : ""}`}
                  onClick={() => setSelectedWorkerTab("all")}
                >
                  All
                </button>
                {(workers.length > 0
                  ? workers
                  : [
                      { worker_id: "worker-1", status: runtime.status },
                      { worker_id: "worker-2", status: "DISCONNECTED" },
                      { worker_id: "worker-3", status: "DISCONNECTED" },
                    ]
                ).map((w) => (
                  <button
                    key={w.worker_id}
                    type="button"
                    role="tab"
                    aria-selected={selectedWorkerTab === w.worker_id}
                    className={`om-segment-btn ${selectedWorkerTab === w.worker_id ? "is-active" : ""}`}
                    onClick={() => setSelectedWorkerTab(w.worker_id)}
                  >
                    {w.worker_id.replace("worker-", "Worker ")}
                    {w.status === "ACTIVE_BUSY" ? " ●" : ""}
                  </button>
                ))}
              </div>

              <div className="console-filter-pills" role="group" aria-label="Log level filter">
                {(
                  [
                    ["all", "All"],
                    ["error", "Errors"],
                    ["warn", "Warnings"],
                    ["info", "Info"],
                    ["comfyui", "ComfyUI"],
                    ["transfer", "Transfer"],
                  ] as Array<[LogFilter, string]>
                ).map(([k, lbl]) => (
                  <button
                    key={k}
                    type="button"
                    aria-pressed={levelFilter === k}
                    className={`console-filter-btn ${levelFilter === k ? "is-active" : ""}`}
                    onClick={() => setLevelFilter(k)}
                  >
                    {lbl}
                  </button>
                ))}
              </div>
            </div>

            <div className="console-toolbar-group">
              <label className="console-search-wrap">
                <Search size={13} className="muted-text" aria-hidden="true" />
                <input
                  type="search"
                  className="console-search-input"
                  value={searchQuery}
                  onChange={(e) => setSearchQuery(e.target.value)}
                  placeholder="Search logs"
                  aria-label="Search logs"
                />
                {searchQuery && (
                  <button
                    type="button"
                    className="om-icon-btn"
                    onClick={() => setSearchQuery("")}
                    aria-label="Clear log search"
                  >
                    <X size={12} aria-hidden="true" />
                  </button>
                )}
              </label>

              <button
                type="button"
                className={`console-filter-btn ${autoScroll ? "is-active" : ""}`}
                aria-pressed={autoScroll}
                onClick={() => setAutoScroll((v) => !v)}
                title="Auto-scroll to newest events"
              >
                Auto-scroll
              </button>

              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={() => void handleCopyLogs()}
                title="Copy visible log lines"
              >
                {copied ? <Check size={13} aria-hidden="true" /> : <Copy size={13} aria-hidden="true" />}
                <span>{copied ? "Copied" : "Copy"}</span>
              </button>
            </div>
          </div>

          {visibleIssue && (
            <div className="diag-issue-bar">
              <div className="row-gap">
                <AlertCircle size={14} className="text-err" aria-hidden="true" />
                <span>
                  {visibleIssue === displayJobIssue && displayJob?.status === "FAILED_OOM" ? "VRAM limit reached: " : ""}
                  {visibleIssue.text}
                </span>
              </div>
              <div className="row-gap">
                {visibleIssue === displayJobIssue && displayJob && hasCheckpoints && (
                  <button
                    type="button"
                    className="btn btn-primary btn-sm"
                    onClick={() => {
                      void studioApi.resumeJobCheckpoint(displayJob.id).then(() => onRefresh());
                    }}
                  >
                    <Play size={13} aria-hidden="true" />
                    <span>Resume Checkpoint</span>
                  </button>
                )}
                {visibleIssue === displayJobIssue && displayJob && (
                  <button type="button" className="btn btn-secondary btn-sm" onClick={() => onRetryJob(displayJob)}>
                    <RotateCcw size={13} aria-hidden="true" />
                    <span>Re-queue</span>
                  </button>
                )}
                <button
                  type="button"
                  className="om-icon-btn"
                  onClick={() => setDismissedIssues((previous) => new Set(previous).add(visibleIssue.key))}
                  aria-label="Dismiss error"
                >
                  <X size={14} aria-hidden="true" />
                </button>
              </div>
            </div>
          )}

          {logError && (
            <div className="diag-issue-bar">
              <span>{logError}</span>
            </div>
          )}

          <div ref={scrollRef} className="log-console">
            {!displayJob ? (
              <div className="console-empty">
                Select or start a job to inspect live ComfyUI execution, model cache downloads, and transfer events.
              </div>
            ) : logsLoading ? (
              <div className="console-empty" role="status">Loading execution logs…</div>
            ) : filteredLogs.length === 0 && !logError ? (
              <div className="console-empty">
                {logs.length === 0
                  ? `No execution events recorded yet for ${activeJobLabel}.`
                  : "No log lines match the active filter."}
              </div>
            ) : (
              filteredLogs.map((ev) => (
                <div key={ev.id} className={`log-line level-${ev.level.toLowerCase()}`}>
                  <span className="log-ts">{new Date(ev.created_at * 1000).toLocaleTimeString()}</span>
                  <span className="log-lvl">{ev.level.toUpperCase()}</span>
                  <span className="log-type">{ev.event_type}</span>
                  <span className="log-msg">{ev.message}</span>
                </div>
              ))
            )}
          </div>

          <div className="console-foot">
            <span className="mono-xs muted-text">
              {currentLogs && (!logError || logs.length > 0) ? `${filteredLogs.length} / ${logs.length} events` : "—"}
            </span>
            {displayJob?.transfer_bytes_total &&
            ["PREPARING_MODELS", "TRANSFERRING_GLB"].includes(displayJob.status) ? (
              <span className="mono-xs">
                Transfer {formatBytes(displayJob.transfer_bytes_done)} / {formatBytes(displayJob.transfer_bytes_total)}
                {displayJob.transfer_speed_mbps ? ` (${displayJob.transfer_speed_mbps.toFixed(1)} MB/s)` : ""}
              </span>
            ) : null}
            <span className="mono-xs muted-text">
              Checkpoints:{" "}
              {intermediateCache && intermediateCache.stage_count > 0
                ? `${intermediateCache.stage_count} stages (${intermediateCache.compression_ratio}x)`
                : "none"}
            </span>
          </div>
        </div>
      )}
    </section>
  );
};
