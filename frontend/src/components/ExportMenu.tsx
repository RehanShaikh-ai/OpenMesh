import React, { useEffect, useRef, useState } from "react";
import { Check, Download, Loader2, Package, RefreshCw, RotateCcw } from "lucide-react";
import { studioApi } from "../api";
import type { ExportPresetOption, JobRecord, SimplificationBackend } from "../types";

interface Props {
  job: JobRecord | null;
  activeVariant: string;
  exportPresets: ExportPresetOption[];
  simplificationBackends?: SimplificationBackend[];
  defaultBackend?: SimplificationBackend;
  defaultTargetError?: number;
  onSelectVariant: (variant: string) => void;
  onRefresh: () => Promise<void>;
  onError: (msg: string) => void;
}

function formatSize(bytes?: number): string {
  if (!bytes) return "";
  return `${(bytes / 1_000_000).toFixed(1)} MB`;
}

export const ExportMenu: React.FC<Props> = ({
  job,
  activeVariant,
  exportPresets,
  simplificationBackends = ["meshoptimizer", "pyfqmr"],
  defaultBackend = "meshoptimizer",
  defaultTargetError = 0.01,
  onSelectVariant,
  onRefresh,
  onError,
}) => {
  const [open, setOpen] = useState(false);
  const [exportingKey, setExportingKey] = useState<string | null>(null);
  const [applyTransform, setApplyTransform] = useState(true);
  const [applyLookDev, setApplyLookDev] = useState(false);
  const [backend, setBackend] = useState<SimplificationBackend>(defaultBackend);
  const [backendTouched, setBackendTouched] = useState(false);
  const [targetError, setTargetError] = useState<number>(defaultTargetError);
  const rootRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (!backendTouched) {
      setBackend(defaultBackend);
    }
  }, [defaultBackend, backendTouched]);

  useEffect(() => {
    if (!open) return;
    const onDown = (e: MouseEvent) => {
      if (rootRef.current && !rootRef.current.contains(e.target as Node)) {
        setOpen(false);
      }
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setOpen(false);
    };
    window.addEventListener("mousedown", onDown);
    window.addEventListener("keydown", onKey);
    return () => {
      window.removeEventListener("mousedown", onDown);
      window.removeEventListener("keydown", onKey);
    };
  }, [open]);

  const canExport = Boolean(job && job.status === "COMPLETED" && job.master_glb_path);

  const buildGlbHref = (jobId: string, variant: string) =>
    `/api/jobs/${jobId}/glb?variant=${encodeURIComponent(variant)}&download=true&apply_transform=${
      applyTransform ? "true" : "false"
    }&apply_lookdev=${applyLookDev ? "true" : "false"}`;

  const handleCreatePreset = async (jobId: string, presetKey: string) => {
    setExportingKey(`${jobId}:${presetKey}`);
    try {
      await studioApi.exportPreset(jobId, presetKey, {
        apply_transform: applyTransform,
        apply_lookdev: applyLookDev,
        backend,
        ...(backend === "meshoptimizer" ? { target_error: targetError } : {}),
      });
      await onRefresh();
      onSelectVariant(presetKey);
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      setExportingKey(null);
    }
  };

  return (
    <div className="popover-anchor" ref={rootRef}>
      <button
        type="button"
        className={`bar-btn ${open ? "is-open" : ""}`}
        disabled={!canExport}
        onClick={() => setOpen((v) => !v)}
        title={canExport ? "Export GLB & presets" : "Select a completed asset to export"}
      >
        <Download size={14} />
        <span>Export</span>
      </button>

      {open && job && canExport && (
        <div className="popover-menu export-popover" role="dialog" aria-label="Export GLB">
          <div className="popover-header">
            <span className="popover-title">Export Asset</span>
            <span className="mono-xs muted-text">{job.source_filename}</span>
          </div>

          <div className="export-options-bar">
            <label className="checkbox-row-sm">
              <input
                type="checkbox"
                checked={applyTransform}
                onChange={(e) => setApplyTransform(e.target.checked)}
              />
              <span>Persist Orientation & Transforms</span>
            </label>
            <label className="checkbox-row-sm">
              <input
                type="checkbox"
                checked={applyLookDev}
                onChange={(e) => setApplyLookDev(e.target.checked)}
              />
              <span>Bake LookDev Materials</span>
            </label>
            <div className="export-select-row">
              <span className="muted-text">Simplifier</span>
              <select
                className="export-select"
                aria-label="Simplification backend"
                value={backend}
                onChange={(e) => {
                  setBackendTouched(true);
                  setBackend(e.target.value as SimplificationBackend);
                }}
              >
                {simplificationBackends.map((b) => (
                  <option key={b} value={b}>
                    {b === "meshoptimizer" ? "Meshoptimizer (attr)" : "PyFQMR (QEM)"}
                  </option>
                ))}
              </select>
            </div>
            {backend === "meshoptimizer" && (
              <div className="export-select-row">
                <span className="muted-text">Error Limit</span>
                <select
                  className="export-select"
                  aria-label="Meshoptimizer target error limit"
                  value={String(targetError)}
                  onChange={(e) => setTargetError(Number(e.target.value))}
                >
                  <option value="0.005">0.005 (High fidelity)</option>
                  <option value="0.01">0.01 (Balanced)</option>
                  <option value="0.02">0.02 (Aggressive)</option>
                  <option value="0.05">0.05 (Strong decimation)</option>
                </select>
              </div>
            )}
          </div>

          <div className="export-row master-row">
            <button
              type="button"
              className={`preset-select-btn ${activeVariant === "master" ? "active" : ""}`}
              onClick={() => {
                onSelectVariant("master");
                setOpen(false);
              }}
            >
              <span className="preset-name">
                {activeVariant === "master" ? <Check size={12} /> : <RotateCcw size={11} />}{" "}
                {activeVariant === "master" ? "Master GLB (Neutral)" : "Return to Master GLB"}
              </span>
              <span className="mono-xs muted-text">
                {job.quality_report?.final_glb_faces.toLocaleString() ?? "--"} faces ·{" "}
                {formatSize(job.metrics.glb_report?.file_size_bytes)}
              </span>
            </button>
            <a
              className="btn btn-primary btn-xs"
              href={buildGlbHref(job.id, "master")}
              download
            >
              <Download size={12} /> Download
            </a>
          </div>

          {(job.derivatives?.refined_materials || job.derivatives?.refined_hard_surface) && (
            <>
              <div className="popover-divider" />
              <div className="popover-sublabel">
                <Package size={12} /> Local Refined Derivatives ($0 GPU)
              </div>
              <div className="export-preset-list">
                {(["refined_materials", "refined_hard_surface"] as const).map((dKey) => {
                  const deriv = job.derivatives?.[dKey];
                  if (!deriv) return null;
                  return (
                    <div key={dKey} className="export-row">
                      <div className="export-row-info">
                        <div className="export-row-title">{deriv.label}</div>
                        <div className="mono-xs muted-text">
                          {deriv.face_count.toLocaleString()} faces · {formatSize(deriv.size_bytes)}
                        </div>
                      </div>
                      <div className="inline-actions">
                        <button
                          type="button"
                          className={`btn btn-ghost btn-xs ${activeVariant === dKey ? "is-active" : ""}`}
                          onClick={() => {
                            onSelectVariant(dKey);
                            setOpen(false);
                          }}
                        >
                          View
                        </button>
                        <a
                          className="btn btn-secondary btn-xs"
                          href={buildGlbHref(job.id, dKey)}
                          download
                        >
                          GLB
                        </a>
                      </div>
                    </div>
                  );
                })}
              </div>
            </>
          )}

          <div className="popover-divider" />
          <div className="popover-sublabel">
            <Package size={12} /> Local Decimation Presets ($0 GPU)
          </div>

          <div className="export-preset-list">
            {exportPresets.map((p) => {
              const existing = job.derivatives?.[p.key];
              const isBusy = exportingKey === `${job.id}:${p.key}`;
              return (
                <div key={p.key} className="export-row">
                  <div className="export-row-info">
                    <div className="export-row-title">{p.label}</div>
                    {existing && (
                      <div className="mono-xs muted-text">
                        {existing.face_count.toLocaleString()} faces · {formatSize(existing.size_bytes)}
                        {existing.simplification_backend ? ` · ${existing.simplification_backend === "meshoptimizer" ? "meshopt" : "pyfqmr"}` : ""}
                        {existing.includes_transform ? " · T" : ""}
                        {existing.includes_lookdev ? " · L" : ""}
                      </div>
                    )}
                    {existing?.decimation_limitation && (
                      <div className="mono-xs text-warn" title={existing.decimation_limitation}>
                        Target note: {existing.decimation_limitation}
                      </div>
                    )}
                  </div>
                  {existing ? (
                    <div className="inline-actions">
                      <button
                        type="button"
                        className={`btn btn-ghost btn-xs ${activeVariant === p.key ? "is-active" : ""}`}
                        disabled={isBusy}
                        onClick={() => {
                          onSelectVariant(p.key);
                          setOpen(false);
                        }}
                      >
                        View
                      </button>
                      <button
                        type="button"
                        className="btn btn-ghost btn-xs"
                        disabled={isBusy}
                        title="Rebuild derivative with current options"
                        onClick={() => void handleCreatePreset(job.id, p.key)}
                      >
                        {isBusy ? <Loader2 size={12} className="spin" /> : <RefreshCw size={11} />}
                      </button>
                      <a
                        className="btn btn-secondary btn-xs"
                        href={buildGlbHref(job.id, p.key)}
                        download
                      >
                        GLB
                      </a>
                    </div>
                  ) : (
                    <button
                      type="button"
                      className="btn btn-ghost btn-xs"
                      disabled={isBusy}
                      onClick={() => void handleCreatePreset(job.id, p.key)}
                    >
                      {isBusy ? (
                        <>
                          <Loader2 size={12} className="spin" /> Building…
                        </>
                      ) : (
                        "Build"
                      )}
                    </button>
                  )}
                </div>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
};
