import React, { useState } from "react";
import { Box, Loader2, Sparkles } from "lucide-react";
import { studioApi } from "../api";
import type { RenderMatchDriver } from "../lookdev/referenceMatch";
import type {
  AssetLookProfile,
  CompareMode,
  LookConfig,
  LookPresetRecord,
  PickedSurfaceSample,
  SurfaceKey,
} from "../lookdev/types";
import type {
  GeometryProfile,
  JobRecord,
  RefineSubTab,
  TransformConfig,
  TransformGizmoMode,
} from "../types";
import { LookDevPanel } from "./LookDevPanel";
import { TransformPanel } from "./TransformPanel";
import { DisclosureSection } from "./ui/DisclosureSection";
import { EmptyState } from "./ui/EmptyState";
import { SegmentedControl } from "./ui/SegmentedControl";

interface Props {
  subTab: RefineSubTab;
  onChangeSubTab: (next: RefineSubTab) => void;
  job: JobRecord | null;
  activeVariant: string;
  lookConfig: LookConfig;
  activePresetId: string | null;
  customPresets: LookPresetRecord[];
  compareMode: CompareMode;
  assetProfile: AssetLookProfile | null;
  lookDevDriver: RenderMatchDriver | null;
  previewMaskSurface: SurfaceKey | null;
  pickSurfaceActive: boolean;
  lastPickedSurface: PickedSurfaceSample | null;
  canUndoLook: boolean;
  canRedoLook: boolean;
  onTogglePickSurface: (active: boolean) => void;
  onPreviewMaskSurface: (skey: SurfaceKey | null) => void;
  onCompareModeChange: (mode: CompareMode) => void;
  onChangeLook: (next: LookConfig, presetId: string | null) => void;
  onSelectPreset: (preset: LookPresetRecord) => void;
  onUndoLook: () => void;
  onRedoLook: () => void;
  onResetLook: () => void;
  onCustomPresetsChanged: () => Promise<void>;
  onCaptureRender: () => void;
  transformConfig: TransformConfig;
  rawDimensions: [number, number, number] | null;
  gizmoMode: TransformGizmoMode;
  canUndoTransform: boolean;
  canRedoTransform: boolean;
  onChangeGizmoMode: (mode: TransformGizmoMode) => void;
  onCommitTransform: (next: TransformConfig) => void;
  onUndoTransform: () => void;
  onRedoTransform: () => void;
  onResetTransform: () => void;
  onSelectVariant: (variant: string) => void;
  onOpenLibrary: () => void;
  onRefresh: () => Promise<void>;
  onError: (msg: string) => void;
}

export const RefinePanel: React.FC<Props> = ({
  subTab,
  onChangeSubTab,
  job,
  activeVariant,
  lookConfig,
  activePresetId,
  customPresets,
  compareMode,
  assetProfile,
  lookDevDriver,
  previewMaskSurface,
  pickSurfaceActive,
  lastPickedSurface,
  canUndoLook,
  canRedoLook,
  onTogglePickSurface,
  onPreviewMaskSurface,
  onCompareModeChange,
  onChangeLook,
  onSelectPreset,
  onUndoLook,
  onRedoLook,
  onResetLook,
  onCustomPresetsChanged,
  onCaptureRender,
  transformConfig,
  rawDimensions,
  gizmoMode,
  canUndoTransform,
  canRedoTransform,
  onChangeGizmoMode,
  onCommitTransform,
  onUndoTransform,
  onRedoTransform,
  onResetTransform,
  onSelectVariant,
  onOpenLibrary,
  onRefresh,
  onError,
}) => {
  const [refiningHardSurface, setRefiningHardSurface] = useState(false);
  const [reprocessingProfile, setReprocessingProfile] = useState<GeometryProfile | null>(null);
  const [fitPlanes, setFitPlanes] = useState(true);
  const [fitCylinders, setFitCylinders] = useState(true);
  const [straightenEdges, setStraightenEdges] = useState(true);
  const [maxDeviation, setMaxDeviation] = useState(0.004);
  const [creaseAngle, setCreaseAngle] = useState(40);

  if (!job) {
    return (
      <EmptyState
        icon={<Box size={24} />}
        title="Select a 3D asset to refine"
        description="Appearance, orientation, and mesh cleanup controls apply to the active asset in the viewport."
        actionLabel="Open Library"
        onAction={onOpenLibrary}
      />
    );
  }

  const qr = job.quality_report;
  const hardDeriv = job.derivatives?.refined_hard_surface;
  const canRefineMesh = job.status === "COMPLETED" && Boolean(job.master_glb_path);

  const handleRunHardSurface = async () => {
    setRefiningHardSurface(true);
    try {
      await studioApi.refineLocal(job.id, {
        fit_planes: fitPlanes,
        fit_cylinders: fitCylinders,
        straighten_edges: straightenEdges,
        max_deviation_ratio: maxDeviation,
        crease_angle_deg: creaseAngle,
      });
      await onRefresh();
      onSelectVariant("refined_hard_surface");
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      setRefiningHardSurface(false);
    }
  };

  const handleReprocessProfile = async (profile: GeometryProfile) => {
    setReprocessingProfile(profile);
    try {
      await studioApi.reprocessJob(job.id, { geometry_profile: profile });
      await onRefresh();
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      setReprocessingProfile(null);
    }
  };

  return (
    <div className="inspector-subtab-shell">
      <div className="inspector-subtab-bar">
        <SegmentedControl<RefineSubTab>
          value={subTab}
          onChange={onChangeSubTab}
          ariaLabel="Refinement tools"
          options={[
            { value: "appearance", label: "Appearance" },
            { value: "transform", label: "Orientation" },
            { value: "mesh", label: "Mesh Cleanup" },
          ]}
        />
      </div>

      {subTab === "appearance" && (
        <LookDevPanel
          open
          embedded
          onClose={() => {}}
          job={job}
          activeVariant={activeVariant}
          lookConfig={lookConfig}
          activePresetId={activePresetId}
          customPresets={customPresets}
          compareMode={compareMode}
          assetProfile={assetProfile}
          lookDevDriver={lookDevDriver}
          previewMaskSurface={previewMaskSurface}
          pickSurfaceActive={pickSurfaceActive}
          lastPickedSurface={lastPickedSurface}
          canUndo={canUndoLook}
          canRedo={canRedoLook}
          onTogglePickSurface={onTogglePickSurface}
          onPreviewMaskSurface={onPreviewMaskSurface}
          onCompareModeChange={onCompareModeChange}
          onChangeLook={onChangeLook}
          onSelectPreset={onSelectPreset}
          onUndo={onUndoLook}
          onRedo={onRedoLook}
          onResetLook={onResetLook}
          onCustomPresetsChanged={onCustomPresetsChanged}
          onSelectVariant={onSelectVariant}
          onRefresh={onRefresh}
          onCaptureRender={onCaptureRender}
          onError={onError}
        />
      )}

      {subTab === "transform" && (
        <TransformPanel
          open
          embedded
          onClose={() => {}}
          job={job}
          transformConfig={transformConfig}
          rawDimensions={rawDimensions}
          gizmoMode={gizmoMode}
          canUndo={canUndoTransform}
          canRedo={canRedoTransform}
          onChangeGizmoMode={onChangeGizmoMode}
          onCommitTransform={onCommitTransform}
          onUndo={onUndoTransform}
          onRedo={onRedoTransform}
          onReset={onResetTransform}
          onError={onError}
        />
      )}

      {subTab === "mesh" && (
        <div className="inspector-stack">
          <section className="inspector-section">
            <div className="section-heading">Hard-Surface Cleanup (Local CPU)</div>
            <p className="field-hint">
              Flattens planar panels, smooths cylindrical curves, and straightens sharp edges on
              architecture, props, or mechanical parts without using GPU credits.
            </p>

            <button
              type="button"
              className="btn btn-primary btn-sm full-width"
              disabled={!canRefineMesh || refiningHardSurface}
              onClick={() => void handleRunHardSurface()}
            >
              {refiningHardSurface ? (
                <>
                  <Loader2 size={14} className="spin" /> Refining Geometry…
                </>
              ) : (
                <>
                  <Sparkles size={14} /> Run Hard-Surface Cleanup
                </>
              )}
            </button>

            {hardDeriv && (
              <div className="compare-bar-row">
                <span className="muted-xs">Compare variant</span>
                <div className="seg-group">
                  <button
                    type="button"
                    className={`seg-btn ${activeVariant === "master" ? "active" : ""}`}
                    onClick={() => onSelectVariant("master")}
                  >
                    Original
                  </button>
                  <button
                    type="button"
                    className={`seg-btn ${activeVariant === "refined_hard_surface" ? "active" : ""}`}
                    onClick={() => onSelectVariant("refined_hard_surface")}
                  >
                    Cleaned
                  </button>
                </div>
              </div>
            )}

            {hardDeriv?.comparison && (
              <div className="kv-list">
                <div className="kv-row">
                  <span className="kv-label">Primitives fitted</span>
                  <span className="mono-xs mono-num">
                    {hardDeriv.stats?.planes_fitted ?? 0} planes · {hardDeriv.stats?.cylinders_fitted ?? 0} cylinders ·{" "}
                    {hardDeriv.stats?.edge_chains_aligned ?? 0} edges
                  </span>
                </div>
                <div className="kv-row">
                  <span className="kv-label">Flatness gain / p95 drift</span>
                  <span className="mono-xs mono-num">
                    {hardDeriv.comparison.deltas.flatness_improvement_deg >= 0 ? "+" : ""}
                    {hardDeriv.comparison.deltas.flatness_improvement_deg.toFixed(3)}° ·{" "}
                    {(hardDeriv.comparison.deltas.p95_surface_distance_ratio * 100).toFixed(3)}%
                  </span>
                </div>
              </div>
            )}

            <DisclosureSection title="Cleanup parameters" summary={`Crease ${creaseAngle}°`}>
              <label className="checkbox-row">
                <input
                  type="checkbox"
                  checked={fitPlanes}
                  onChange={(e) => setFitPlanes(e.target.checked)}
                />
                <span>Fit planar surfaces</span>
              </label>
              <label className="checkbox-row">
                <input
                  type="checkbox"
                  checked={fitCylinders}
                  onChange={(e) => setFitCylinders(e.target.checked)}
                />
                <span>Fit cylindrical arcs</span>
              </label>
              <label className="checkbox-row">
                <input
                  type="checkbox"
                  checked={straightenEdges}
                  onChange={(e) => setStraightenEdges(e.target.checked)}
                />
                <span>Align sharp edge chains</span>
              </label>
              <div className="field-row">
                <label htmlFor="mesh-max-dev" className="field-label">
                  Max deviation
                </label>
                <input
                  id="mesh-max-dev"
                  type="number"
                  className="input-sm"
                  step={0.001}
                  min={0.001}
                  max={0.02}
                  value={maxDeviation}
                  onChange={(e) => setMaxDeviation(Number(e.target.value))}
                />
              </div>
              <div className="field-row">
                <label htmlFor="mesh-crease" className="field-label">
                  Crease angle (deg)
                </label>
                <input
                  id="mesh-crease"
                  type="number"
                  className="input-sm"
                  step={5}
                  min={15}
                  max={80}
                  value={creaseAngle}
                  onChange={(e) => setCreaseAngle(Number(e.target.value))}
                />
              </div>
            </DisclosureSection>
          </section>

          <section className="inspector-section">
            <div className="section-heading">Re-bake from Stage Cache</div>
            <p className="field-hint">
              Re-extract the mesh with a different surface profile if cached stage intermediates exist.
            </p>
            <div className="seg-group">
              {(["default", "hard_surface", "organic"] as GeometryProfile[]).map((prof) => (
                <button
                  key={prof}
                  type="button"
                  className={`seg-btn ${qr?.geometry_profile === prof ? "active" : ""}`}
                  disabled={!canRefineMesh || reprocessingProfile !== null}
                  onClick={() => void handleReprocessProfile(prof)}
                >
                  {reprocessingProfile === prof
                    ? "Queuing…"
                    : prof === "hard_surface"
                    ? "Hard-Surface"
                    : prof === "organic"
                    ? "Organic"
                    : "Balanced"}
                </button>
              ))}
            </div>
          </section>

          {qr && (
            <section className="inspector-section">
              <div className="section-heading">Verified Mesh Telemetry</div>
              <div className="kv-list">
                <div className="kv-row">
                  <span className="kv-label">Checkpoint</span>
                  <span className="mono-xs">
                    {qr.checkpoint || "--"} ({qr.precision.toUpperCase()})
                  </span>
                </div>
                <div className="kv-row">
                  <span className="kv-label">Geometry Grid</span>
                  <span className="mono-xs mono-num">
                    {qr.effective_resolution ?? qr.requested_resolution}
                  </span>
                </div>
                <div className="kv-row">
                  <span className="kv-label">Mesh Density</span>
                  <span className="mono-xs mono-num">
                    {qr.final_glb_faces.toLocaleString()} faces · {qr.final_glb_vertices.toLocaleString()} verts
                  </span>
                </div>
                <div className="kv-row">
                  <span className="kv-label">PBR Maps</span>
                  <span className="mono-xs">
                    {qr.verified_textures[0]?.width ?? "--"}px · {qr.verified_pbr_maps.join(", ")}
                  </span>
                </div>
                {qr.mesh_metrics && (
                  <>
                    <div className="kv-row">
                      <span className="kv-label">Flatness / Sharp</span>
                      <span className="mono-xs mono-num">
                        {qr.mesh_metrics.planar_patch_normal_std_deg.toFixed(2)}° ·{" "}
                        {(qr.mesh_metrics.sharp_edge_ratio_30deg * 100).toFixed(1)}% sharp
                      </span>
                    </div>
                    <div className="kv-row">
                      <span className="kv-label">Manifold / UV</span>
                      <span className="mono-xs mono-num">
                        {(qr.mesh_metrics.manifold_edge_ratio * 100).toFixed(1)}% manifold ·{" "}
                        {qr.mesh_metrics.uv_utilization_pct.toFixed(1)}% UV
                      </span>
                    </div>
                  </>
                )}
              </div>
            </section>
          )}
        </div>
      )}
    </div>
  );
};
