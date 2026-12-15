import React, { useEffect, useState } from "react";
import { Check, Download, Loader2, Package, RefreshCw, RotateCcw } from "lucide-react";
import { studioApi } from "../api";
import { DisclosureSection } from "./ui/DisclosureSection";
import { EmptyState } from "./ui/EmptyState";
import type { ExportPresetOption, JobRecord, SimplificationBackend } from "../types";

interface Props {
  job: JobRecord | null;
  activeVariant: string;
  exportPresets: ExportPresetOption[];
  simplificationBackends?: SimplificationBackend[];
  defaultBackend?: SimplificationBackend;
  defaultTargetError?: number;
  onSelectVariant: (variant: string) => void;
  onOpenLibrary: () => void;
  onRefresh: () => Promise<void>;
  onError: (msg: string) => void;
}

function formatSize(bytes?: number): string {
  if (!bytes) return "--";
  return `${(bytes / 1_000_000).toFixed(1)}\u00A0MB`;
}

export const ExportPanel: React.FC<Props> = ({
  job,
  activeVariant,
  exportPresets,
  simplificationBackends = ["meshoptimizer", "pyfqmr"],
  defaultBackend = "meshoptimizer",
  defaultTargetError = 0.01,
  onSelectVariant,
  onOpenLibrary,
  onRefresh,
  onError,
}) => {
  const [exportingKey, setExportingKey] = useState<string | null>(null);
  const [applyTransform, setApplyTransform] = useState(true);
  const [applyLookDev, setApplyLookDev] = useState(false);
  const [backend, setBackend] = useState<SimplificationBackend>(defaultBackend);
  const [backendTouched, setBackendTouched] = useState(false);
  const [targetError, setTargetError] = useState<number>(defaultTargetError);

  useEffect(() => {
    if (!backendTouched) {
      setBackend(defaultBackend);
    }
  }, [defaultBackend, backendTouched]);

  const canExport = Boolean(job && job.status === "COMPLETED" && job.master_glb_path);

  if (!job || !canExport) {
    return (
      <EmptyState
        icon={<Package size={24} />}
        title="No completed 3D asset selected"
        description={
          job
            ? `Current job "${job.source_filename}" is ${job.stage.toLowerCase()}. Export unlocks once generation completes.`
            : "Select a completed 3D asset from the Library to export master or game-ready GLB files."
        }
        actionLabel="Browse Library"
        onAction={onOpenLibrary}
      />
    );
  }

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
    <div className="inspector-stack">
      <section className="inspector-section">
        <div className="section-heading">Export Options</div>
        <label className="checkbox-row">
          <input
            type="checkbox"
            checked={applyTransform}
            onChange={(e) => setApplyTransform(e.target.checked)}
          />
          <span>Include orientation &amp; scale adjustments</span>
        </label>
        <label className="checkbox-row">
          <input
            type="checkbox"
            checked={applyLookDev}
            onChange={(e) => setApplyLookDev(e.target.checked)}
          />
          <span>Bake LookDev color &amp; material adjustments</span>
        </label>

        <DisclosureSection
          title="Simplification settings"
          summary={backend === "meshoptimizer" ? `Meshoptimizer · ${targetError}` : "PyFQMR"}
        >
          <div className="field-row">
            <label htmlFor="export-backend-select" className="field-label">
              Simplifier engine
            </label>
            <select
              id="export-backend-select"
              className="select-sm"
              value={backend}
              onChange={(e) => {
                setBackendTouched(true);
                setBackend(e.target.value as SimplificationBackend);
              }}
            >
              {simplificationBackends.map((b) => (
                <option key={b} value={b}>
                  {b === "meshoptimizer" ? "Meshoptimizer (attribute-aware)" : "PyFQMR (quadric)"}
                </option>
              ))}
            </select>
          </div>
          {backend === "meshoptimizer" && (
            <div className="field-row">
              <label htmlFor="export-error-select" className="field-label">
                Error tolerance
              </label>
              <select
                id="export-error-select"
                className="select-sm"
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
        </DisclosureSection>
      </section>

      <section className="inspector-section">
        <div className="section-heading">Master GLB (Full Quality)</div>
        <div className="export-item-row">
          <div className="export-item-meta">
            <button
              type="button"
              className={`export-select-link ${activeVariant === "master" ? "is-active" : ""}`}
              onClick={() => onSelectVariant("master")}
            >
              {activeVariant === "master" ? (
                <Check size={14} aria-hidden="true" />
              ) : (
                <RotateCcw size={13} aria-hidden="true" />
              )}
              <span>Master GLB</span>
            </button>
            <span className="mono-xs muted-text">
              {job.quality_report?.final_glb_faces.toLocaleString() ?? "--"} faces ·{" "}
              {formatSize(job.metrics.glb_report?.file_size_bytes)}
            </span>
          </div>
          <a
            className="btn btn-primary btn-sm"
            href={buildGlbHref(job.id, "master")}
            download
          >
            <Download size={14} aria-hidden="true" />
            <span>Download</span>
          </a>
        </div>
      </section>

      {(job.derivatives?.refined_materials || job.derivatives?.refined_hard_surface) && (
        <section className="inspector-section">
          <div className="section-heading">Refined Variants</div>
          <div className="export-list">
            {(["refined_materials", "refined_hard_surface"] as const).map((dKey) => {
              const deriv = job.derivatives?.[dKey];
              if (!deriv) return null;
              return (
                <div key={dKey} className="export-item-row">
                  <div className="export-item-meta">
                    <span className="export-item-title">{deriv.label}</span>
                    <span className="mono-xs muted-text">
                      {deriv.face_count.toLocaleString()} faces · {formatSize(deriv.size_bytes)}
                    </span>
                  </div>
                  <div className="inline-actions">
                    <button
                      type="button"
                      className={`btn btn-ghost btn-xs ${activeVariant === dKey ? "is-active" : ""}`}
                      onClick={() => onSelectVariant(dKey)}
                    >
                      View
                    </button>
                    <a
                      className="btn btn-secondary btn-xs"
                      href={buildGlbHref(job.id, dKey)}
                      download
                    >
                      Download
                    </a>
                  </div>
                </div>
              );
            })}
          </div>
        </section>
      )}

      <section className="inspector-section">
        <div className="section-heading">Optimized Presets (Local CPU)</div>
        <p className="field-hint">
          Create lighter variants for game engines or web viewers without touching your master asset.
        </p>
        <div className="export-list">
          {exportPresets.map((p) => {
            const existing = job.derivatives?.[p.key];
            const isBusy = exportingKey === `${job.id}:${p.key}`;
            return (
              <div key={p.key} className="export-item-row">
                <div className="export-item-meta">
                  <span className="export-item-title">{p.label}</span>
                  {existing ? (
                    <span className="mono-xs muted-text">
                      {existing.face_count.toLocaleString()} faces · {formatSize(existing.size_bytes)}
                      {existing.simplification_backend
                        ? ` · ${existing.simplification_backend === "meshoptimizer" ? "meshopt" : "pyfqmr"}`
                        : ""}
                    </span>
                  ) : (
                    <span className="mono-xs muted-text">
                      Target {(p.target_faces / 1000).toFixed(0)}k faces · {p.max_texture_size}px textures
                    </span>
                  )}
                  {existing?.decimation_limitation && (
                    <span className="mono-xs text-warn" title={existing.decimation_limitation}>
                      {existing.decimation_limitation}
                    </span>
                  )}
                </div>

                {existing ? (
                  <div className="inline-actions">
                    <button
                      type="button"
                      className={`btn btn-ghost btn-xs ${activeVariant === p.key ? "is-active" : ""}`}
                      disabled={isBusy}
                      onClick={() => onSelectVariant(p.key)}
                    >
                      View
                    </button>
                    <button
                      type="button"
                      className="icon-btn-sm"
                      disabled={isBusy}
                      title="Rebuild variant with current options"
                      aria-label={`Rebuild ${p.label}`}
                      onClick={() => void handleCreatePreset(job.id, p.key)}
                    >
                      {isBusy ? <Loader2 size={13} className="spin" /> : <RefreshCw size={13} />}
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
                    className="btn btn-secondary btn-xs"
                    disabled={isBusy}
                    onClick={() => void handleCreatePreset(job.id, p.key)}
                  >
                    {isBusy ? (
                      <>
                        <Loader2 size={13} className="spin" /> Building…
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
      </section>
    </div>
  );
};
