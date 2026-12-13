import React, { useState } from "react";
import { AlertTriangle, CheckCircle2, Download, FileBox, History, Loader2, Package } from "lucide-react";
import { studioApi } from "../api";
import type { ExportPresetOption, JobRecord } from "../types";

interface Props {
  jobs: JobRecord[];
  selectedJobId: string | null;
  activeVariant: string;
  exportPresets: ExportPresetOption[];
  onSelectJob: (jobId: string) => void;
  onSelectVariant: (variant: string) => void;
  onRefresh: () => Promise<void>;
  onError: (msg: string) => void;
}

function formatSize(bytes?: number): string {
  if (!bytes) return "";
  return `${(bytes / 1_000_000).toFixed(1)} MB`;
}

export const AssetHistoryDrawer: React.FC<Props> = ({
  jobs,
  selectedJobId,
  activeVariant,
  exportPresets,
  onSelectJob,
  onSelectVariant,
  onRefresh,
  onError,
}) => {
  const [exportingKey, setExportingKey] = useState<string | null>(null);

  const completedOrPast = jobs.filter((j) =>
    ["COMPLETED", "FAILED", "FAILED_OOM", "CANCELLED"].includes(j.status)
  );
  const selected = jobs.find((j) => j.id === selectedJobId) || null;

  const handleCreatePreset = async (jobId: string, presetKey: string) => {
    setExportingKey(`${jobId}:${presetKey}`);
    try {
      await studioApi.exportPreset(jobId, presetKey);
      await onRefresh();
      onSelectVariant(presetKey);
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      setExportingKey(null);
    }
  };

  return (
    <aside className="right-rail">
      {/* Active Asset Export Box */}
      {selected && selected.status === "COMPLETED" && selected.master_glb_path && (
        <div className="panel-section export-box">
          <div className="section-label">
            <Package size={13} /> Verified GLB Downloads
          </div>
          <div className="export-master-row">
            <button
              className={`variant-chip ${activeVariant === "master" ? "active" : ""}`}
              onClick={() => onSelectVariant("master")}
            >
              Master ({selected.quality_report?.final_glb_faces.toLocaleString()} faces)
            </button>
            <a
              className="btn btn-primary btn-sm"
              href={`/api/jobs/${selected.id}/glb?variant=master&download=true`}
              download
            >
              <Download size={14} /> Download Master GLB (
              {formatSize(selected.metrics.glb_report?.file_size_bytes)})
            </a>
          </div>

          <div className="muted-xs" style={{ margin: "10px 0 6px" }}>
            Optional Local Presets ($0 GPU cost — Master untouched):
          </div>
          <div className="preset-list">
            {exportPresets.map((p) => {
              const existing = selected.derivatives?.[p.key];
              const isBusy = exportingKey === `${selected.id}:${p.key}`;
              return (
                <div key={p.key} className="preset-row">
                  <div className="preset-info">
                    <div className="preset-title">{p.label}</div>
                    {existing && (
                      <div className="muted-xs">
                        {existing.face_count.toLocaleString()} faces • {formatSize(existing.size_bytes)}
                      </div>
                    )}
                  </div>
                  {existing ? (
                    <div className="inline-actions">
                      <button
                        className={`btn btn-ghost btn-xs ${activeVariant === p.key ? "chip-active" : ""}`}
                        onClick={() => onSelectVariant(p.key)}
                      >
                        View
                      </button>
                      <a
                        className="btn btn-secondary btn-xs"
                        href={`/api/jobs/${selected.id}/glb?variant=${p.key}&download=true`}
                        download
                      >
                        <Download size={12} /> GLB
                      </a>
                    </div>
                  ) : (
                    <button
                      className="btn btn-ghost btn-xs"
                      disabled={isBusy}
                      onClick={() => void handleCreatePreset(selected.id, p.key)}
                    >
                      {isBusy ? <Loader2 size={12} className="spin" /> : "Build"}
                    </button>
                  )}
                </div>
              );
            })}
          </div>
        </div>
      )}

      {/* Persistent Generation History */}
      <div className="panel-section history-section">
        <div className="section-label">
          <History size={13} /> Asset History ({completedOrPast.length})
        </div>

        {completedOrPast.length === 0 ? (
          <div className="empty-queue muted-xs">
            Generated 3D assets and job history persist across Docker restarts.
          </div>
        ) : (
          <div className="history-list">
            {completedOrPast.map((j) => {
              const hasWarn = (j.quality_report?.quality_warnings.length ?? 0) > 0;
              return (
                <div
                  key={j.id}
                  className={`history-card ${selectedJobId === j.id ? "selected" : ""}`}
                  onClick={() => {
                    onSelectJob(j.id);
                    onSelectVariant("master");
                  }}
                >
                  <img
                    src={`/api/jobs/${j.id}/${j.cutout_image_path ? "cutout-image" : "source-image"}`}
                    alt={j.source_filename}
                    className="history-thumb checkerboard"
                  />
                  <div className="history-meta">
                    <div className="row-between">
                      <span className="history-name">{j.source_filename}</span>
                      {j.status === "COMPLETED" ? (
                        hasWarn ? (
                          <AlertTriangle size={13} className="text-warn" />
                        ) : (
                          <CheckCircle2 size={13} className="text-ok" />
                        )
                      ) : (
                        <FileBox size={13} className="text-err" />
                      )}
                    </div>
                    <div className="muted-xs">
                      {j.model.toUpperCase()} •{" "}
                      {j.status === "COMPLETED" && j.quality_report
                        ? `${(j.quality_report.final_glb_faces / 1000).toFixed(0)}k faces • ${
                            j.quality_report.effective_resolution ?? j.quality_report.requested_resolution
                          } grid`
                        : j.status}
                    </div>
                    <div className="muted-xs">
                      {new Date(j.created_at * 1000).toLocaleString([], {
                        month: "short",
                        day: "numeric",
                        hour: "2-digit",
                        minute: "2-digit",
                      })}
                    </div>
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>
    </aside>
  );
};
