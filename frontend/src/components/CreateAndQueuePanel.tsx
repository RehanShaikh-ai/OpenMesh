import React, { useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  BookmarkPlus,
  Check,
  Copy,
  Download,
  Edit3,
  FolderUp,
  ImagePlus,
  Loader2,
  Play,
  RotateCcw,
  Save,
  SlidersHorizontal,
  Star,
  Trash2,
  Upload,
  X,
  XCircle,
} from "lucide-react";
import { studioApi } from "../api";
import {
  ALL_MODELS,
  BUILTIN_GENERATION_PRESETS,
  HARD_SURFACE_STATUS,
  HARD_SURFACE_WARNING,
  isGenerationPresetModified,
  profileDefaultsFor,
  sanitizeGenerationParams,
  validateGenerationPresetForModel,
} from "../generation/presets";
import { formatAssetTitle } from "../utils/assetTitle";
import { MultiviewSetupPanel, type StagedMvFiles } from "./MultiviewSetupPanel";
import { DisclosureSection } from "./ui/DisclosureSection";
import { SegmentedControl } from "./ui/SegmentedControl";
import { StudioToggle } from "./ui/StudioToggle";
import {
  type AlphaMode,
  type AutoPostprocessConfig,
  type BgMode,
  type CollectionRecord,
  type ExportPresetOption,
  type GenerationParams,
  type GenerationPresetRecord,
  type GeometryProfile,
  type JobRecord,
  type ModelId,
  type RuntimeState,
} from "../types";

interface Props {
  open: boolean;
  embedded?: boolean;
  onClose: () => void;
  jobs: JobRecord[];
  runtime: RuntimeState;
  collections?: CollectionRecord[];
  exportPresets?: ExportPresetOption[];
  activeReviewJob: JobRecord | null;
  model: ModelId;
  params: GenerationParams;
  randomSeed: boolean;
  activeGenPresetId: string | null;
  customGenPresets: GenerationPresetRecord[];
  defaultGenPresetId: string | null;
  onChangeModel: (model: ModelId) => void;
  onChangeParams: (next: GenerationParams) => void;
  onChangeRandomSeed: (val: boolean) => void;
  onSelectGenPreset: (preset: GenerationPresetRecord) => void;
  onPresetsChanged: () => Promise<void>;
  onSetDefaultGenPreset: (presetId: string | null) => Promise<void>;
  onSelectJob: (jobId: string) => void;
  onOpenCompute?: () => void;
  onRefresh: () => Promise<void>;
  onError: (msg: string) => void;
}

const TOKEN_PRESETS = [49152, 65536, 98304, 131072, 196608, 262144];

export const CreateAndQueuePanel: React.FC<Props> = ({
  open,
  embedded = false,
  onClose,
  jobs,
  runtime,
  collections = [],
  exportPresets = [],
  activeReviewJob,
  model,
  params,
  randomSeed,
  activeGenPresetId,
  customGenPresets,
  defaultGenPresetId,
  onChangeModel,
  onChangeParams,
  onChangeRandomSeed,
  onSelectGenPreset,
  onPresetsChanged,
  onSetDefaultGenPreset,
  onSelectJob,
  onOpenCompute,
  onRefresh,
  onError,
}) => {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const folderInputRef = useRef<HTMLInputElement | null>(null);
  const importPresetRef = useRef<HTMLInputElement | null>(null);
  const [bgMode, setBgMode] = useState<BgMode>("auto");
  const [cutoutViewMode, setCutoutViewMode] = useState<"cutout" | "source" | "split">("split");
  const [uploading, setUploading] = useState(false);
  const [busyJobId, setBusyJobId] = useState<string | null>(null);
  const [mvFiles, setMvFiles] = useState<StagedMvFiles>({});

  // Batch & Pipeline Overlap Options
  const [autoApproveBatch, setAutoApproveBatch] = useState(false);
  const [autoRefineHardSurface, setAutoRefineHardSurface] = useState(false);
  const [autoExportKeys, setAutoExportKeys] = useState<string[]>([]);
  const [batchCollectionId, setBatchCollectionId] = useState<string>("");
  const [expandedOverrideJobId, setExpandedOverrideJobId] = useState<string | null>(null);

  const [presetActionMode, setPresetActionMode] = useState<"save_as" | "rename" | null>(null);
  const [presetNameDraft, setPresetNameDraft] = useState("");
  const [presetDescDraft, setPresetDescDraft] = useState("");
  const [presetAsDefaultDraft, setPresetAsDefaultDraft] = useState(false);
  const [presetBusy, setPresetBusy] = useState(false);

  const allPresets = useMemo(
    () => [...BUILTIN_GENERATION_PRESETS, ...customGenPresets],
    [customGenPresets]
  );
  const activePreset = useMemo(
    () => allPresets.find((p) => p.id === activeGenPresetId) || null,
    [allPresets, activeGenPresetId]
  );
  const hardSurfaceSelected = params.geometry_profile === "hard_surface";
  const unavailableReviewOverride = activeReviewJob?.params._geometry_profile_override === "hard_surface";

  const isModified = useMemo(
    () => isGenerationPresetModified(params, activePreset, randomSeed),
    [params, activePreset, randomSeed]
  );

  const compatibility = useMemo(
    () => validateGenerationPresetForModel(model, params, activePreset),
    [model, params, activePreset]
  );

  if (!open) return null;

  const setModel = (m: ModelId) => onChangeModel(m);
  const setParams = (next: GenerationParams) => onChangeParams(next);
  const setRandomSeed = (val: boolean) => onChangeRandomSeed(val);

  const effectiveParams = (): GenerationParams & Record<string, unknown> => ({
    ...params,
    seed: randomSeed ? Math.floor(Math.random() * 2_147_483_647) : params.seed,
    _preset_id: activePreset?.id ?? null,
    _preset_name: activePreset?.name ?? "Custom",
    _preset_modified: isModified,
  });

  const handleSaveAsOrRename = async (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = presetNameDraft.trim();
    if (!trimmed) return;
    setPresetBusy(true);
    try {
      const cleanParams = sanitizeGenerationParams(params);
      if (presetActionMode === "rename" && activePreset && !activePreset.builtin) {
        const updated = await studioApi.updateGenerationPreset(activePreset.id, {
          name: trimmed,
          description: presetDescDraft.trim(),
          compatible_models: activePreset.compatible_models || ALL_MODELS,
          params: cleanParams,
          set_as_default: presetAsDefaultDraft,
        });
        await onPresetsChanged();
        onSelectGenPreset(updated);
      } else {
        const created = await studioApi.createGenerationPreset({
          name: trimmed,
          description: presetDescDraft.trim(),
          compatible_models: ALL_MODELS,
          params: cleanParams,
          set_as_default: presetAsDefaultDraft,
        });
        await onPresetsChanged();
        onSelectGenPreset(created);
      }
      setPresetActionMode(null);
      setPresetNameDraft("");
      setPresetDescDraft("");
      setPresetAsDefaultDraft(false);
    } catch (err) {
      onError(err instanceof Error ? err.message : String(err));
    } finally {
      setPresetBusy(false);
    }
  };

  const handleUpdateCustomPreset = async () => {
    if (!activePreset || activePreset.builtin) return;
    setPresetBusy(true);
    try {
      const updated = await studioApi.updateGenerationPreset(activePreset.id, {
        name: activePreset.name,
        description: activePreset.description,
        compatible_models: activePreset.compatible_models || ALL_MODELS,
        params: sanitizeGenerationParams(params),
      });
      await onPresetsChanged();
      onSelectGenPreset(updated);
    } catch (err) {
      onError(err instanceof Error ? err.message : String(err));
    } finally {
      setPresetBusy(false);
    }
  };

  const handleDuplicatePreset = async () => {
    const baseName = activePreset ? `${activePreset.name} Copy` : "Custom Preset";
    setPresetBusy(true);
    try {
      const created = await studioApi.createGenerationPreset({
        name: baseName,
        description: activePreset?.description || "",
        compatible_models: activePreset?.compatible_models || ALL_MODELS,
        params: sanitizeGenerationParams(params),
      });
      await onPresetsChanged();
      onSelectGenPreset(created);
    } catch (err) {
      onError(err instanceof Error ? err.message : String(err));
    } finally {
      setPresetBusy(false);
    }
  };

  const handleDeletePreset = async () => {
    if (!activePreset || activePreset.builtin) return;
    setPresetBusy(true);
    try {
      await studioApi.deleteGenerationPreset(activePreset.id);
      await onPresetsChanged();
      const fallback = BUILTIN_GENERATION_PRESETS.find((p) => p.id === "maximum_quality") || BUILTIN_GENERATION_PRESETS[0];
      onSelectGenPreset(fallback);
    } catch (err) {
      onError(err instanceof Error ? err.message : String(err));
    } finally {
      setPresetBusy(false);
    }
  };

  const handleExportPresetsJson = () => {
    const payload = activePreset && !activePreset.builtin ? [activePreset] : customGenPresets.length ? customGenPresets : [activePreset || BUILTIN_GENERATION_PRESETS[2]];
    const blob = new Blob([JSON.stringify({ presets: payload }, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "openmesh_generation_presets.json";
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleImportPresetsJson = async (file: File | undefined) => {
    if (!file) return;
    setPresetBusy(true);
    try {
      const text = await file.text();
      const parsed = JSON.parse(text);
      const list: unknown[] = Array.isArray(parsed) ? parsed : Array.isArray(parsed.presets) ? parsed.presets : [parsed];
      const normalized = list
        .filter((item): item is Record<string, unknown> => Boolean(item) && typeof item === "object")
        .map((item) => ({
          name: String(item.name || "Imported Preset").slice(0, 80),
          description: String(item.description || "").slice(0, 240),
          compatible_models: Array.isArray(item.compatible_models)
            ? (item.compatible_models as ModelId[])
            : ALL_MODELS,
          params: sanitizeGenerationParams((item.params || item) as Record<string, unknown>),
          set_as_default: Boolean(item.set_as_default),
        }));
      if (normalized.length === 0) throw new Error("No valid presets found in JSON file.");
      const imported = await studioApi.importGenerationPresets(normalized);
      await onPresetsChanged();
      if (imported[0]) onSelectGenPreset(imported[0]);
      const unavailable = normalized.filter((preset) => preset.params.geometry_profile === "hard_surface");
      if (unavailable.length) {
        onError(`Saved ${unavailable.map((preset) => preset.name).join(", ")}. ${HARD_SURFACE_WARNING}`);
      }
    } catch (err) {
      onError(err instanceof Error ? err.message : String(err));
    } finally {
      setPresetBusy(false);
      if (importPresetRef.current) importPresetRef.current.value = "";
    }
  };

  const buildAutoPostprocess = (): AutoPostprocessConfig => ({
    refine_hard_surface: autoRefineHardSurface,
    export_presets: autoExportKeys,
  });

  const handleFiles = async (files: FileList | null) => {
    if (!files || files.length === 0) return;
    if (hardSurfaceSelected) {
      onError(HARD_SURFACE_WARNING);
      if (fileInputRef.current) fileInputRef.current.value = "";
      if (folderInputRef.current) folderInputRef.current.value = "";
      return;
    }
    if (model === "pixal3d_multiview") {
      setMvFiles((prev) => ({ ...prev, front: files[0] }));
      if (fileInputRef.current) fileInputRef.current.value = "";
      return;
    }
    const imageFiles = Array.from(files).filter((f) =>
      /\.(png|jpe?g|webp)$/i.test(f.name) || f.type.startsWith("image/")
    );
    if (imageFiles.length === 0) {
      onError("No supported PNG/JPEG/WEBP images found in selection.");
      return;
    }
    setUploading(true);
    try {
      const pp = buildAutoPostprocess();
      if (imageFiles.length > 1 || autoApproveBatch || autoRefineHardSurface || autoExportKeys.length > 0 || batchCollectionId) {
        const res = await studioApi.batchUploadImages(imageFiles, {
          model,
          bgMode,
          params: effectiveParams(),
          autoPostprocess: pp,
          collectionId: batchCollectionId || null,
          autoApprove: autoApproveBatch,
        });
        if (res.jobs[0]) onSelectJob(res.jobs[0].id);
      } else {
        const created = await studioApi.uploadImage(imageFiles[0], model, bgMode, effectiveParams());
        onSelectJob(created.id);
      }
      await onRefresh();
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      setUploading(false);
      if (fileInputRef.current) fileInputRef.current.value = "";
      if (folderInputRef.current) folderInputRef.current.value = "";
    }
  };

  const handleUploadMultiview = async () => {
    if (!mvFiles.front) return;
    if (hardSurfaceSelected) {
      onError(HARD_SURFACE_WARNING);
      return;
    }
    setUploading(true);
    try {
      const created = await studioApi.uploadMultiview(
        mvFiles.front,
        { left: mvFiles.left, back: mvFiles.back, right: mvFiles.right },
        bgMode,
        effectiveParams()
      );
      setMvFiles({});
      onSelectJob(created.id);
      await onRefresh();
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      setUploading(false);
    }
  };

  const handleReprocessCutout = async (job: JobRecord, nextMode: BgMode) => {
    setBgMode(nextMode);
    setBusyJobId(job.id);
    try {
      await studioApi.reprocessCutout(job.id, nextMode);
      await onRefresh();
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusyJobId(null);
    }
  };

  const handleApproveAndQueue = async (job: JobRecord, alsoConnectL4 = false) => {
    setBusyJobId(job.id);
    try {
      const nextP = effectiveParams();
      const override = job.params?._geometry_profile_override;
      if (override === "hard_surface" || hardSurfaceSelected) throw new Error(HARD_SURFACE_WARNING);
      if (override === "default" || override === "organic") {
        Object.assign(nextP, profileDefaultsFor(override), {
          geometry_profile: override,
          _preset_modified: true,
        });
      }
      const effModel = job.model || model;
      const pp = buildAutoPostprocess();
      const mergedPp = { ...pp, ...(job.auto_postprocess || {}) };
      await studioApi.enqueueJob(job.id, effModel, nextP, mergedPp);
      if (alsoConnectL4 && runtime.status === "DISCONNECTED") {
        await studioApi.connectPool({ gpu_type: "L4" });
      }
      await onRefresh();
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusyJobId(null);
    }
  };

  const handleBulkApproveAll = async () => {
    const waitingIds = jobs
      .filter((j) => j.status === "AWAITING_CUTOUT_APPROVAL")
      .map((j) => j.id);
    if (waitingIds.length === 0) return;
    setUploading(true);
    try {
      const result = await studioApi.batchApproveJobs({
        job_ids: waitingIds,
        shared_params: effectiveParams(),
        shared_auto_postprocess: buildAutoPostprocess(),
      });
      if (result.skipped.length) {
        onError(`Skipped ${result.skipped.length} job(s). ${[...new Set(result.skipped.map((job) => job.reason))].join(" ")}`);
      }
      await onRefresh();
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      setUploading(false);
    }
  };

  const handleResumeCheckpoint = async (jobId: string) => {
    setBusyJobId(jobId);
    try {
      await studioApi.resumeJobCheckpoint(jobId);
      await onRefresh();
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusyJobId(null);
    }
  };

  const handleOverrideChange = async (
    jobId: string,
    patch: { model?: ModelId; params?: Partial<GenerationParams>; auto_postprocess?: AutoPostprocessConfig }
  ) => {
    try {
      await studioApi.updateJobOverrides(jobId, patch);
      await onRefresh();
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    }
  };

  const handleCancel = async (jobId: string) => {
    setBusyJobId(jobId);
    try {
      await studioApi.cancelJob(jobId);
      await onRefresh();
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusyJobId(null);
    }
  };

  const pendingOrActiveQueue = jobs.filter((j) =>
    [
      "CUTOUT_PROCESSING",
      "AWAITING_CUTOUT_APPROVAL",
      "QUEUED",
      "PREPARING_MODELS",
      "RUNNING",
      "TRANSFERRING_GLB",
      "VALIDATING",
    ].includes(j.status)
  );

  return (
    <div className={embedded ? "embedded-panel-body" : "side-drawer drawer-left"} aria-label="Create and Queue">
      {!embedded && (
        <div className="drawer-header">
          <span className="drawer-title">Create &amp; Queue</span>
          <button type="button" className="icon-btn-xs" onClick={onClose} aria-label="Close Create drawer">
            <X size={15} />
          </button>
        </div>
      )}

      <div className="drawer-scroll">
        {/* Reference Upload & Cutout Mode */}
        <section className="drawer-section">
          <div className="section-heading">Reference Input</div>
          <button
            type="button"
            className="dropzone"
            onClick={() => fileInputRef.current?.click()}
            onDragOver={(e) => e.preventDefault()}
            onDrop={(e) => {
              e.preventDefault();
              void handleFiles(e.dataTransfer.files);
            }}
          >
            {uploading ? (
              <Loader2 size={18} className="spin" aria-hidden="true" />
            ) : (
              <ImagePlus size={18} className="muted-icon" aria-hidden="true" />
            )}
            <div className="dropzone-title">
              {uploading
                ? "Processing cutout…"
                : model === "pixal3d_multiview"
                ? mvFiles.front
                  ? `Front: ${mvFiles.front.name}`
                  : "Select Front view (then optional Left/Back/Right)"
                : "Drop reference image or browse"}
            </div>
            <div className="muted-xs">Local CPU cutout · transparent PNGs preserved</div>
          </button>
          <input
            ref={fileInputRef}
            type="file"
            accept="image/png,image/jpeg,image/webp"
            multiple
            hidden
            aria-label="Upload reference images"
            onChange={(e) => void handleFiles(e.target.files)}
          />

          {model !== "pixal3d_multiview" && (
            <DisclosureSection
              title="Batch & Automation"
              summary={autoApproveBatch || autoExportKeys.length > 0 ? "Active" : "Optional"}
            >
              <input
                ref={folderInputRef}
                type="file"
                // @ts-expect-error non-standard folder selection attribute
                webkitdirectory=""
                multiple
                hidden
                aria-label="Import reference folder"
                onChange={(e) => void handleFiles(e.target.files)}
              />
              <div className="batch-btn-row">
                <button
                  type="button"
                  className="btn btn-secondary btn-xs"
                  disabled={uploading}
                  onClick={() => folderInputRef.current?.click()}
                >
                  <FolderUp size={13} aria-hidden="true" />
                  <span>Import Folder</span>
                </button>
                {collections.length > 0 && (
                  <select
                    className="select-xs"
                    value={batchCollectionId}
                    onChange={(e) => setBatchCollectionId(e.target.value)}
                    aria-label="Target batch collection"
                  >
                    <option value="">No Collection</option>
                    {collections.map((c) => (
                      <option key={c.id} value={c.id}>
                        {c.name}
                      </option>
                    ))}
                  </select>
                )}
              </div>

              <StudioToggle
                label="Auto-queue after cutout"
                checked={autoApproveBatch}
                onChange={setAutoApproveBatch}
                title="Automatically queue jobs after local CPU background removal"
              />

              <StudioToggle
                label="Auto-fit primitives locally"
                checked={autoRefineHardSurface}
                onChange={setAutoRefineHardSurface}
                title="Run local planar cleanup when 3D generation completes"
              />

              {exportPresets.length > 0 && (
                <div className="auto-export-chips">
                  <span className="muted-xs">Auto-export</span>
                  {exportPresets.map((ep) => {
                    const active = autoExportKeys.includes(ep.key);
                    return (
                      <button
                        key={ep.key}
                        type="button"
                        aria-pressed={active}
                        className={`chip-xs ${active ? "is-active" : ""}`}
                        onClick={() =>
                          setAutoExportKeys((prev) =>
                            prev.includes(ep.key) ? prev.filter((k) => k !== ep.key) : [...prev, ep.key]
                          )
                        }
                      >
                        {ep.label.split(" ")[0]}
                      </button>
                    );
                  })}
                </div>
              )}
            </DisclosureSection>
          )}

          {model === "pixal3d_multiview" && (
            <MultiviewSetupPanel
              stagedFiles={mvFiles}
              onChangeStagedFiles={setMvFiles}
              uploading={uploading}
              onUploadMultiview={handleUploadMultiview}
              activeReviewJob={activeReviewJob}
              onRefresh={onRefresh}
              onError={onError}
            />
          )}

          <div className="inline-field-row">
            <span className="muted-xs">Background</span>
            <SegmentedControl<BgMode>
              compact
              ariaLabel="Background removal mode"
              value={activeReviewJob ? activeReviewJob.bg_mode : bgMode}
              onChange={(m) => {
                if (
                  activeReviewJob &&
                  ["AWAITING_CUTOUT_APPROVAL", "FAILED"].includes(activeReviewJob.status)
                ) {
                  void handleReprocessCutout(activeReviewJob, m);
                } else {
                  setBgMode(m);
                }
              }}
              options={[
                { value: "auto", label: "Auto" },
                { value: "force", label: "BiRefNet" },
                { value: "skip", label: "Skip" },
              ]}
            />
          </div>
        </section>

        {/* Cutout Review before GPU Inference */}
        {activeReviewJob &&
          ["CUTOUT_PROCESSING", "AWAITING_CUTOUT_APPROVAL", "FAILED", "FAILED_OOM"].includes(
            activeReviewJob.status
          ) && (
            <section className="drawer-section">
              <div className="row-between">
                <span className="section-heading">Cutout Review</span>
                <div className="seg-group">
                  {(["split", "cutout", "source"] as const).map((v) => (
                    <button
                      key={v}
                      type="button"
                      className={`seg-btn ${cutoutViewMode === v ? "active" : ""}`}
                      onClick={() => setCutoutViewMode(v)}
                    >
                      {v}
                    </button>
                  ))}
                </div>
              </div>

              {activeReviewJob.status === "CUTOUT_PROCESSING" ? (
                <div className="cutout-loading">
                  <Loader2 size={16} className="spin" />
                  <span>{activeReviewJob.stage_detail || "Running local BiRefNet…"}</span>
                </div>
              ) : (
                <>
                  <div className={`cutout-compare-grid mode-${cutoutViewMode}`}>
                    {(cutoutViewMode === "source" || cutoutViewMode === "split") && (
                      <div className="img-frame">
                        <img
                          src={`/api/jobs/${activeReviewJob.id}/source-image?t=${activeReviewJob.updated_at}`}
                          alt="Original"
                        />
                        <span className="img-tag">Original</span>
                      </div>
                    )}
                    {(cutoutViewMode === "cutout" || cutoutViewMode === "split") &&
                      activeReviewJob.cutout_image_path && (
                        <div className="img-frame checkerboard">
                          <img
                            src={`/api/jobs/${activeReviewJob.id}/cutout-image?t=${activeReviewJob.updated_at}`}
                            alt="Cutout"
                          />
                          <span className="img-tag">Cutout</span>
                        </div>
                      )}
                  </div>

                  {activeReviewJob.stage_detail && (
                    <div className="muted-xs">{activeReviewJob.stage_detail}</div>
                  )}

                  {activeReviewJob.error_message && (
                    <div className="alert-error-sm">{activeReviewJob.error_message}</div>
                  )}
                  {unavailableReviewOverride && (
                    <p className="field-hint text-warn" role="alert">
                      This job has a saved Hard Surface override. Choose Default or Organic in its Queue settings.
                    </p>
                  )}

                  <div className="approve-actions">
                    <button
                      type="button"
                      className="btn btn-primary btn-block"
                      disabled={!activeReviewJob.cutout_image_path || busyJobId === activeReviewJob.id || hardSurfaceSelected || unavailableReviewOverride}
                      onClick={() => void handleApproveAndQueue(activeReviewJob, false)}
                    >
                      {busyJobId === activeReviewJob.id ? (
                        <Loader2 size={14} className="spin" />
                      ) : (
                        <Check size={14} />
                      )}
                      {runtime.status === "ACTIVE_IDLE" || runtime.status === "ACTIVE_BUSY"
                        ? "Approve & Generate 3D"
                        : "Approve & Queue"}
                    </button>

                    {runtime.status === "DISCONNECTED" && activeReviewJob.cutout_image_path && (
                      <button
                        type="button"
                        className="btn btn-secondary btn-block"
                        disabled={busyJobId === activeReviewJob.id || hardSurfaceSelected || unavailableReviewOverride}
                        onClick={() => void handleApproveAndQueue(activeReviewJob, true)}
                      >
                        <Play size={13} /> Approve, Connect L4 &amp; Run
                      </button>
                    )}
                  </div>
                </>
              )}
            </section>
          )}

        {/* Model & Geometry Profile */}
        <section className="drawer-section">
          <div className="section-heading">Model &amp; Profile</div>
          <div className="model-switch model-switch-3">
            <button
              type="button"
              className={`model-opt ${model === "pixal3d" ? "selected" : ""}`}
              onClick={() => setModel("pixal3d")}
            >
              <strong>Pixal3D</strong>
              <span>Single photo</span>
            </button>
            <button
              type="button"
              className={`model-opt ${model === "pixal3d_multiview" ? "selected" : ""}`}
              onClick={() => setModel("pixal3d_multiview")}
            >
              <strong>Pixal3D Multi-View</strong>
              <span>2–4 views</span>
            </button>
            <button
              type="button"
              className={`model-opt ${model === "trellis2" ? "selected" : ""}`}
              onClick={() => setModel("trellis2")}
            >
              <strong>TRELLIS.2</strong>
              <span>Organic detail</span>
            </button>
          </div>

          <div className="inline-field-row">
            <span className="muted-xs">Surface Profile</span>
            <SegmentedControl<GeometryProfile>
              compact
              ariaLabel="Surface profile"
              value={(params.geometry_profile ?? "default") as GeometryProfile}
              onChange={(prof) => {
                if (prof !== params.geometry_profile) {
                  setParams({ ...params, geometry_profile: prof, ...profileDefaultsFor(prof) });
                }
              }}
              options={[
                { value: "default", label: "Default" },
                { value: "hard_surface", label: "Hard Surface", disabled: true, title: HARD_SURFACE_STATUS },
                { value: "organic", label: "Organic" },
              ]}
            />
          </div>
          {hardSurfaceSelected ? (
            <p className="field-hint text-warn" role="alert">
              {activePreset ? `“${activePreset.name}” uses Hard Surface. ` : "These saved settings use Hard Surface. "}
              {HARD_SURFACE_STATUS}. Choose Default or Organic.
            </p>
          ) : (
            <p className="field-hint">Hard Surface · {HARD_SURFACE_STATUS}</p>
          )}

          {runtime.status === "DISCONNECTED" && (
            <div className="offline-queue-notice">
              <span>GPU offline — queued jobs wait until Compute is connected.</span>
              {onOpenCompute && (
                <button type="button" className="link-inline-btn" onClick={onOpenCompute}>
                  Open Compute
                </button>
              )}
            </div>
          )}
        </section>

        {/* Collapsible Advanced Settings */}
        <section className="drawer-section">
          <DisclosureSection
            title="Generation Parameters"
            summary={`${activePreset ? activePreset.name : "Custom"}${isModified ? " · Modified" : ""}`}
            defaultOpen={false}
          >
            <div className="advanced-drawer">
              {/* Compact Generation Preset Selector (Separate from LookDev) */}
              <div className="gen-preset-box">
                <div className="row-between">
                  <span className="gen-preset-label">Generation Preset</span>
                  {isModified && <span className="badge-modified">Modified</span>}
                </div>
                <div className="gen-preset-select-row">
                  <select
                    className="select-sm"
                    aria-label="Generation Preset"
                    value={activeGenPresetId || ""}
                    onChange={(e) => {
                      const found = allPresets.find((p) => p.id === e.target.value);
                      if (found) onSelectGenPreset(found);
                    }}
                  >
                    <optgroup label="Built-in Presets">
                      {BUILTIN_GENERATION_PRESETS.map((p) => (
                        <option key={p.id} value={p.id} disabled={p.params.geometry_profile === "hard_surface"}>
                          {defaultGenPresetId === p.id ? `★ ${p.name}` : p.name}
                          {p.params.geometry_profile === "hard_surface" && ` — ${HARD_SURFACE_STATUS}`}
                        </option>
                      ))}
                    </optgroup>
                    {customGenPresets.length > 0 && (
                      <optgroup label="Custom Presets">
                        {customGenPresets.map((p) => (
                          <option key={p.id} value={p.id} disabled={p.params.geometry_profile === "hard_surface"}>
                            {defaultGenPresetId === p.id ? `★ ${p.name}` : p.name}
                            {p.params.geometry_profile === "hard_surface" && ` — ${HARD_SURFACE_STATUS}`}
                          </option>
                        ))}
                      </optgroup>
                    )}
                  </select>
                  <button
                    type="button"
                    className={`icon-btn-xs ${activePreset && defaultGenPresetId === activePreset.id ? "is-fav-active" : ""}`}
                    disabled={!activePreset || presetBusy || (activePreset.params.geometry_profile === "hard_surface" && defaultGenPresetId !== activePreset.id)}
                    title={
                      activePreset && defaultGenPresetId === activePreset.id
                        ? "Clear preferred default preset"
                        : "Set selected preset as preferred default"
                    }
                    onClick={() => {
                      if (!activePreset) return;
                      const nextDef = defaultGenPresetId === activePreset.id ? null : activePreset.id;
                      void onSetDefaultGenPreset(nextDef);
                    }}
                  >
                    <Star size={13} fill={activePreset && defaultGenPresetId === activePreset.id ? "currentColor" : "none"} />
                  </button>
                </div>

                <div className="gen-preset-actions">
                  {activePreset && !activePreset.builtin && isModified && (
                    <button
                      type="button"
                      className="btn btn-primary btn-xxs"
                      disabled={presetBusy}
                      onClick={() => void handleUpdateCustomPreset()}
                      title="Update selected custom preset with current parameters"
                    >
                      <Save size={11} /> Update
                    </button>
                  )}
                  <button
                    type="button"
                    className="btn btn-secondary btn-xxs"
                    disabled={presetBusy}
                    onClick={() => {
                      setPresetActionMode("save_as");
                      setPresetNameDraft("");
                      setPresetDescDraft("");
                      setPresetAsDefaultDraft(false);
                    }}
                    title="Save current settings as a new custom preset"
                  >
                    <BookmarkPlus size={11} /> Save As
                  </button>
                  <button
                    type="button"
                    className="btn btn-ghost btn-xxs"
                    disabled={presetBusy}
                    onClick={() => void handleDuplicatePreset()}
                    title="Duplicate preset"
                  >
                    <Copy size={11} /> Dup
                  </button>
                  {activePreset && !activePreset.builtin && (
                    <>
                      <button
                        type="button"
                        className="btn btn-ghost btn-xxs"
                        disabled={presetBusy}
                        onClick={() => {
                          setPresetActionMode("rename");
                          setPresetNameDraft(activePreset.name);
                          setPresetDescDraft(activePreset.description);
                          setPresetAsDefaultDraft(defaultGenPresetId === activePreset.id);
                        }}
                        title="Rename custom preset"
                      >
                        <Edit3 size={11} />
                      </button>
                      <button
                        type="button"
                        className="btn btn-ghost btn-xxs"
                        disabled={presetBusy}
                        onClick={() => void handleDeletePreset()}
                        title="Delete custom preset"
                      >
                        <Trash2 size={11} />
                      </button>
                    </>
                  )}
                  <button
                    type="button"
                    className="btn btn-ghost btn-xxs"
                    onClick={handleExportPresetsJson}
                    title="Export generation presets JSON"
                  >
                    <Download size={11} />
                  </button>
                  <button
                    type="button"
                    className="btn btn-ghost btn-xxs"
                    onClick={() => importPresetRef.current?.click()}
                    title="Import generation presets JSON"
                  >
                    <Upload size={11} />
                  </button>
                  <input
                    ref={importPresetRef}
                    type="file"
                    accept="application/json,.json"
                    hidden
                    onChange={(e) => void handleImportPresetsJson(e.target.files?.[0])}
                  />
                  {isModified && activePreset && activePreset.params.geometry_profile !== "hard_surface" && (
                    <button
                      type="button"
                      className="btn btn-ghost btn-xxs"
                      onClick={() => onSelectGenPreset(activePreset)}
                      title="Revert settings to selected preset"
                    >
                      <RotateCcw size={11} /> Revert
                    </button>
                  )}
                </div>

                {presetActionMode && (
                  <form className="gen-preset-form" onSubmit={(e) => void handleSaveAsOrRename(e)}>
                    <input
                      type="text"
                      className="input-sm"
                      placeholder="Preset name (e.g. Amanah)"
                      value={presetNameDraft}
                      onChange={(e) => setPresetNameDraft(e.target.value)}
                      maxLength={64}
                      autoFocus
                    />
                    <input
                      type="text"
                      className="input-sm"
                      placeholder="Optional description"
                      value={presetDescDraft}
                      onChange={(e) => setPresetDescDraft(e.target.value)}
                      maxLength={160}
                    />
                    <label className="checkbox-row-sm">
                      <input
                        type="checkbox"
                        checked={presetAsDefaultDraft}
                        onChange={(e) => setPresetAsDefaultDraft(e.target.checked)}
                      />
                      <span>Set as preferred default</span>
                    </label>
                    <div className="inline-actions">
                      <button type="submit" className="btn btn-primary btn-xxs" disabled={!presetNameDraft.trim() || presetBusy}>
                        {presetActionMode === "rename" ? "Save Name" : "Save Preset"}
                      </button>
                      <button type="button" className="btn btn-ghost btn-xxs" onClick={() => setPresetActionMode(null)}>
                        Cancel
                      </button>
                    </div>
                  </form>
                )}

                {compatibility.warnings.length > 0 && (
                  <div className="compat-warning-box" role="status">
                    <AlertTriangle size={12} />
                    <span>{compatibility.warnings.join(" ")}</span>
                  </div>
                )}
              </div>
              <div className="form-grid-2">
                <label>
                  <span>Geometry Grid</span>
                  <select
                    className="select-sm"
                    value={params.resolution}
                    onChange={(e) => setParams({ ...params, resolution: Number(e.target.value) })}
                  >
                    <option value={1536}>1536 (Maximum)</option>
                    <option value={1280}>1280</option>
                    <option value={1024}>1024</option>
                  </select>
                </label>

                <label>
                  <span>PBR Texture Size</span>
                  <select
                    className="select-sm"
                    value={params.texture_size}
                    onChange={(e) => setParams({ ...params, texture_size: Number(e.target.value) })}
                  >
                    <option value={4096}>4096 (4K)</option>
                    <option value={2048}>2048 (2K)</option>
                    <option value={1024}>1024 (1K)</option>
                  </select>
                </label>

                <label>
                  <span>Mesh Detail Budget</span>
                  <input
                    type="number"
                    className="input-sm"
                    step={1024}
                    min={8192}
                    max={262144}
                    value={params.max_num_tokens}
                    onChange={(e) => setParams({ ...params, max_num_tokens: Number(e.target.value) })}
                  />
                </label>

                <label>
                  <span>Target Faces</span>
                  <input
                    type="number"
                    className="input-sm"
                    step={50000}
                    min={50000}
                    max={5000000}
                    value={params.target_faces}
                    onChange={(e) => setParams({ ...params, target_faces: Number(e.target.value) })}
                  />
                </label>
              </div>

              <div className="token-presets-row" aria-label="Mesh Detail Budget Presets">
                {TOKEN_PRESETS.map((tok) => (
                  <button
                    key={tok}
                    type="button"
                    className={`seg-btn ${params.max_num_tokens === tok ? "active" : ""}`}
                    onClick={() => setParams({ ...params, max_num_tokens: tok })}
                  >
                    {Math.round(tok / 1024)}k
                  </button>
                ))}
              </div>

              <StudioToggle
                label="Strict resolution (no step-down)"
                checked={params.strict_resolution}
                onChange={(v) => setParams({ ...params, strict_resolution: v })}
              />

              <div className="inline-field-row">
                <StudioToggle
                  compact
                  label="Preserve Alpha"
                  checked={params.preserve_alpha}
                  onChange={(v) => setParams({ ...params, preserve_alpha: v })}
                />
                <select
                  className="select-xs"
                  aria-label="Alpha transparency mode"
                  disabled={!params.preserve_alpha}
                  value={params.alpha_mode}
                  onChange={(e) => setParams({ ...params, alpha_mode: e.target.value as AlphaMode })}
                >
                  <option value="AUTO">Auto</option>
                  <option value="BLEND">Blend</option>
                  <option value="MASK">Mask</option>
                  <option value="OPAQUE">Opaque</option>
                </select>
              </div>

              <div className="form-grid-2">
                <label>
                  <span>Structure Steps / Guidance</span>
                  <div className="split-inputs">
                    <input
                      type="number"
                      className="input-sm"
                      aria-label="Structure steps"
                      min={4}
                      max={50}
                      value={params.structure_steps}
                      onChange={(e) =>
                        setParams({ ...params, structure_steps: Number(e.target.value) })
                      }
                    />
                    <input
                      type="number"
                      className="input-sm"
                      aria-label="Structure guidance scale"
                      step={0.5}
                      value={params.structure_cfg}
                      onChange={(e) =>
                        setParams({ ...params, structure_cfg: Number(e.target.value) })
                      }
                    />
                  </div>
                </label>

                <label>
                  <span>512 Shape Steps / Guidance</span>
                  <div className="split-inputs">
                    <input
                      type="number"
                      className="input-sm"
                      aria-label="512 shape steps"
                      min={4}
                      max={50}
                      value={params.shape_512_steps}
                      onChange={(e) =>
                        setParams({ ...params, shape_512_steps: Number(e.target.value) })
                      }
                    />
                    <input
                      type="number"
                      className="input-sm"
                      aria-label="512 shape guidance scale"
                      step={0.5}
                      value={params.shape_512_cfg}
                      onChange={(e) =>
                        setParams({ ...params, shape_512_cfg: Number(e.target.value) })
                      }
                    />
                  </div>
                </label>

                <label>
                  <span>Hi-Res Steps / Guidance</span>
                  <div className="split-inputs">
                    <input
                      type="number"
                      className="input-sm"
                      aria-label="High-res shape steps"
                      min={4}
                      max={50}
                      value={params.shape_hr_steps}
                      onChange={(e) =>
                        setParams({ ...params, shape_hr_steps: Number(e.target.value) })
                      }
                    />
                    <input
                      type="number"
                      className="input-sm"
                      aria-label="High-res shape guidance scale"
                      step={0.5}
                      value={params.shape_hr_cfg}
                      onChange={(e) =>
                        setParams({ ...params, shape_hr_cfg: Number(e.target.value) })
                      }
                    />
                  </div>
                </label>

                <label>
                  <span>Texture Steps / Guidance</span>
                  <div className="split-inputs">
                    <input
                      type="number"
                      className="input-sm"
                      min={4}
                      max={50}
                      value={params.texture_steps}
                      onChange={(e) =>
                        setParams({ ...params, texture_steps: Number(e.target.value) })
                      }
                    />
                    <input
                      type="number"
                      className="input-sm"
                      step={0.5}
                      value={params.texture_cfg}
                      onChange={(e) =>
                        setParams({ ...params, texture_cfg: Number(e.target.value) })
                      }
                    />
                  </div>
                </label>

                <label>
                  <span>Remesh Res / AO Samples</span>
                  <div className="split-inputs">
                    <input
                      type="number"
                      className="input-sm"
                      step={64}
                      min={256}
                      max={1024}
                      value={params.remesh_resolution}
                      onChange={(e) =>
                        setParams({ ...params, remesh_resolution: Number(e.target.value) })
                      }
                    />
                    <input
                      type="number"
                      className="input-sm"
                      step={16}
                      min={16}
                      max={128}
                      value={params.ao_samples}
                      onChange={(e) =>
                        setParams({ ...params, ao_samples: Number(e.target.value) })
                      }
                    />
                  </div>
                </label>
              </div>

              <div className="seed-row">
                <StudioToggle
                  compact
                  label="Random Seed"
                  checked={randomSeed}
                  onChange={setRandomSeed}
                />
                {!randomSeed && (
                  <input
                    type="number"
                    className="input-sm"
                    aria-label="Generation seed"
                    value={params.seed}
                    onChange={(e) => setParams({ ...params, seed: Number(e.target.value) })}
                  />
                )}
              </div>

              <div className="row-between">
                <StudioToggle
                  compact
                  label="Normal Map"
                  checked={params.bake_normal_map}
                  onChange={(v) => setParams({ ...params, bake_normal_map: v })}
                />
                <StudioToggle
                  compact
                  label="AO Map"
                  checked={params.bake_ao_map}
                  onChange={(v) => setParams({ ...params, bake_ao_map: v })}
                />
              </div>

              <div className="form-grid-2">
                <label>
                  <span>UV Segmenter / Pad</span>
                  <div className="split-inputs">
                    <select
                      className="select-sm"
                      value={params.uv_segmenter ?? "pec"}
                      onChange={(e) =>
                        setParams({ ...params, uv_segmenter: e.target.value as "pec" | "adaptive" })
                      }
                    >
                      <option value="pec">PEC (GPU)</option>
                      <option value="adaptive">Adaptive</option>
                    </select>
                    <input
                      type="number"
                      className="input-sm"
                      min={1}
                      max={16}
                      value={params.uv_padding ?? (params.geometry_profile === "hard_surface" ? 4 : 1)}
                      onChange={(e) => setParams({ ...params, uv_padding: Number(e.target.value) })}
                    />
                  </div>
                </label>

                <label>
                  <span>{model === "pixal3d_multiview" ? "MV FoV (°) / Crease" : "Crease Angle (°)"}</span>
                  <div className="split-inputs">
                    {model === "pixal3d_multiview" && (
                      <input
                        type="number"
                        className="input-sm"
                        min={0}
                        max={120}
                        step={1}
                        value={params.multiview_fov ?? 20}
                        onChange={(e) =>
                          setParams({ ...params, multiview_fov: Number(e.target.value) })
                        }
                      />
                    )}
                    <input
                      type="number"
                      className="input-sm"
                      min={0}
                      max={180}
                      step={5}
                      value={params.crease_angle ?? (params.geometry_profile === "hard_surface" ? 40 : 180)}
                      onChange={(e) => setParams({ ...params, crease_angle: Number(e.target.value) })}
                    />
                  </div>
                </label>
              </div>

              <StudioToggle
                label="Cache stage checkpoints for re-baking"
                checked={params.cache_intermediates ?? true}
                onChange={(v) => setParams({ ...params, cache_intermediates: v })}
              />

              {isModified && activePreset && activePreset.params.geometry_profile !== "hard_surface" && (
                <button
                  type="button"
                  className="btn btn-ghost btn-xs"
                  onClick={() => onSelectGenPreset(activePreset)}
                >
                  <RotateCcw size={12} aria-hidden="true" />
                  <span>Revert to {activePreset.name}</span>
                </button>
              )}
            </div>
          </DisclosureSection>
        </section>

        {/* FIFO Queue */}
        <section className="drawer-section">
          <div className="row-between">
            <span className="section-heading">Queue ({pendingOrActiveQueue.length})</span>
            <div className="inline-actions">
              {jobs.filter((j) => j.status === "AWAITING_CUTOUT_APPROVAL").length > 1 && (
                <button
                  type="button"
                  className="btn btn-primary btn-xs"
                  disabled={uploading || hardSurfaceSelected}
                  onClick={() => void handleBulkApproveAll()}
                >
                  <Play size={11} /> Approve All ({jobs.filter((j) => j.status === "AWAITING_CUTOUT_APPROVAL").length})
                </button>
              )}
              {runtime.loaded_models.length > 0 && (
                <span className="mono-xs muted-text">Warm: {runtime.loaded_models.join(", ")}</span>
              )}
            </div>
          </div>

          {pendingOrActiveQueue.length === 0 ? (
            <div className="muted-xs">No active or queued jobs.</div>
          ) : (
            <div className="flat-list">
              {pendingOrActiveQueue.map((j) => {
                const cpStages = Object.keys(j.checkpoint_manifest || {});
                const isOverrideOpen = expandedOverrideJobId === j.id;
                const canOverride = ["AWAITING_CUTOUT_APPROVAL", "QUEUED"].includes(j.status);
                return (
                  <div key={j.id} className="queue-item-wrap">
                    <div className={`flat-row ${activeReviewJob?.id === j.id ? "selected" : ""}`}>
                      <button
                        type="button"
                        className="flat-row-trigger"
                        onClick={() => onSelectJob(j.id)}
                      >
                        <img
                          src={`/api/jobs/${j.id}/${j.cutout_image_path ? "cutout-image" : "source-image"}`}
                          alt={formatAssetTitle(j)}
                          className="row-thumb checkerboard"
                        />
                        <div className="row-meta">
                          <div className="row-title">
                            <span>{formatAssetTitle(j)}</span>
                            {j.assigned_worker_id && (
                              <span className="worker-tag-xs">
                                {j.assigned_worker_id.replace("worker-", "W")}
                              </span>
                            )}
                            {cpStages.length > 0 && (
                              <span className="cp-tag-xs" title={`Synced checkpoints: ${cpStages.join(", ")}`}>
                                CP {cpStages.length}
                              </span>
                            )}
                          </div>
                          <div className="muted-xs">
                            {j.model === "pixal3d_multiview" ? "Pixal3D Multi-View" : j.model === "trellis2" ? "TRELLIS.2" : "Pixal3D"} · {j.stage}
                          </div>
                        </div>
                      </button>
                      {canOverride && (
                        <button
                          type="button"
                          className="icon-btn-xs"
                          title="Per-job overrides"
                          aria-label={`Overrides for ${formatAssetTitle(j)}`}
                          onClick={() => setExpandedOverrideJobId(isOverrideOpen ? null : j.id)}
                        >
                          <SlidersHorizontal size={13} aria-hidden="true" />
                        </button>
                      )}
                      {["AWAITING_CUTOUT_APPROVAL", "QUEUED", "PREPARING_MODELS", "RUNNING"].includes(
                        j.status
                      ) && (
                        <button
                          type="button"
                          className="icon-btn-xs"
                          title="Cancel job"
                          aria-label={`Cancel ${formatAssetTitle(j)}`}
                          onClick={() => void handleCancel(j.id)}
                        >
                          <XCircle size={14} aria-hidden="true" />
                        </button>
                      )}
                    </div>
                    {isOverrideOpen && canOverride && (
                      <div className="job-override-box">
                        <div className="form-grid-2">
                          <label>
                            <span>Model</span>
                            <select
                              className="select-xs"
                              value={j.model}
                              onChange={(e) =>
                                void handleOverrideChange(j.id, { model: e.target.value as ModelId })
                              }
                            >
                              <option value="pixal3d">Pixal3D</option>
                              <option value="trellis2">TRELLIS.2</option>
                            </select>
                          </label>
                          <label>
                            <span>Profile</span>
                            <select
                              className="select-xs"
                              value={(j.params?.geometry_profile as GeometryProfile) || "default"}
                              onChange={(e) =>
                                void handleOverrideChange(j.id, {
                                  params: {
                                    geometry_profile: e.target.value as GeometryProfile,
                                    ...profileDefaultsFor(e.target.value as GeometryProfile),
                                  },
                                })
                              }
                            >
                              <option value="default">Default</option>
                              <option value="hard_surface" disabled>Hard Surface — {HARD_SURFACE_STATUS}</option>
                              <option value="organic">Organic</option>
                            </select>
                          </label>
                        </div>
                        <label className="checkbox-row">
                          <input
                            type="checkbox"
                            checked={Boolean(j.auto_postprocess?.refine_hard_surface)}
                            onChange={(e) =>
                              void handleOverrideChange(j.id, {
                                auto_postprocess: { refine_hard_surface: e.target.checked },
                              })
                            }
                          />
                          <span>Auto-fit primitives locally</span>
                        </label>
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          )}

          {jobs.some(
            (j) =>
              ["FAILED", "FAILED_OOM", "CANCELLED"].includes(j.status) &&
              Object.keys(j.checkpoint_manifest || {}).length > 0
          ) && (
            <div className="resumable-jobs-box">
              <div className="popover-sublabel">Resumable Interrupted Jobs</div>
              {jobs
                .filter(
                  (j) =>
                    ["FAILED", "FAILED_OOM", "CANCELLED"].includes(j.status) &&
                    Object.keys(j.checkpoint_manifest || {}).length > 0
                )
                .slice(0, 5)
                .map((j) => {
                  const stages = Object.keys(j.checkpoint_manifest || {});
                  return (
                    <div key={j.id} className="kv-row">
                      <span className="muted-xs">
                        {j.source_filename} ({stages[stages.length - 1]})
                      </span>
                      <button
                        type="button"
                        className="btn btn-ghost btn-xs"
                        disabled={busyJobId === j.id}
                        onClick={() => void handleResumeCheckpoint(j.id)}
                      >
                        <Play size={11} /> Resume
                      </button>
                    </div>
                  );
                })}
            </div>
          )}
        </section>
      </div>
    </div>
  );
};
