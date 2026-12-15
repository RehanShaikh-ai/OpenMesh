import React, { useMemo, useRef, useState } from "react";
import {
  BookmarkPlus,
  Camera,
  Check,
  Crosshair,
  Eye,
  Loader2,
  Redo2,
  RotateCcw,
  Sparkles,
  SplitSquareHorizontal,
  Trash2,
  Undo2,
  Wand2,
  X,
} from "lucide-react";
import { studioApi } from "../api";
import { adaptPresetToAsset, interpolateLookConfig } from "../lookdev/assetProfiler";
import { BUILTIN_LOOK_PRESETS, NEUTRAL_LOOK_CONFIG, cloneLookConfig, lookConfigToMaterialRefinePayload } from "../lookdev/presets";
import {
  analyzeReferenceImage,
  blendLookConfigs,
  buildReferenceMatchLook,
  runIterativeRenderMatch,
  type CameraMatchMode,
  type RenderMatchDriver,
} from "../lookdev/referenceMatch";
import { applySimpleControlChange, extractSimpleControls } from "../lookdev/simpleControls";
import { SURFACE_KEYS, SURFACE_LABELS } from "../lookdev/surfaceMasks";
import type {
  AssetLookProfile,
  CompareMode,
  IterativeMatchProgress,
  LookConfig,
  LookPresetRecord,
  LookUiMode,
  PickedSurfaceSample,
  ReferenceMatchAnalysis,
  SimpleLookControls,
  SurfaceKey,
  SurfaceOverrideConfig,
  ToneMappingMode,
  TransparencyMode,
  WindowDetectionMode,
} from "../lookdev/types";
import type { JobRecord } from "../types";

type LookTab = "presets" | "lighting" | "materials" | "surfaces" | "post";

interface Props {
  open: boolean;
  embedded?: boolean;
  onClose: () => void;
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
  canUndo: boolean;
  canRedo: boolean;
  onTogglePickSurface: (active: boolean) => void;
  onPreviewMaskSurface: (skey: SurfaceKey | null) => void;
  onCompareModeChange: (mode: CompareMode) => void;
  onChangeLook: (next: LookConfig, presetId: string | null) => void;
  onSelectPreset: (preset: LookPresetRecord) => void;
  onUndo: () => void;
  onRedo: () => void;
  onResetLook: () => void;
  onCustomPresetsChanged: () => Promise<void>;
  onSelectVariant: (variant: string) => void;
  onRefresh: () => Promise<void>;
  onCaptureRender: () => void;
  onError: (msg: string) => void;
}

interface SliderFieldProps {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  unit?: string;
  decimals?: number;
  onChange: (val: number) => void;
}

const SliderField: React.FC<SliderFieldProps> = ({
  label,
  value,
  min,
  max,
  step,
  unit = "",
  decimals = 2,
  onChange,
}) => (
  <label className="slider-row look-slider-row">
    <span className="look-slider-label">{label}</span>
    <input
      type="range"
      min={min}
      max={max}
      step={step}
      value={value}
      onChange={(e) => onChange(Number(e.target.value))}
    />
    <span className="mono-xs look-slider-val">
      {value.toFixed(decimals)}
      {unit}
    </span>
  </label>
);

export const LookDevPanel: React.FC<Props> = ({
  open,
  embedded = false,
  onClose,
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
  canUndo,
  canRedo,
  onTogglePickSurface,
  onPreviewMaskSurface,
  onCompareModeChange,
  onChangeLook,
  onSelectPreset,
  onUndo,
  onRedo,
  onResetLook,
  onCustomPresetsChanged,
  onSelectVariant,
  onRefresh,
  onCaptureRender,
  onError,
}) => {
  const [tab, setTab] = useState<LookTab>("presets");
  const [activeSurfaceKey, setActiveSurfaceKey] = useState<SurfaceKey>("windows");
  const [presetName, setPresetName] = useState("");
  const [presetDesc, setPresetDesc] = useState("");
  const [savingPreset, setSavingPreset] = useState(false);
  const [deletingPresetId, setDeletingPresetId] = useState<string | null>(null);

  const [refAnalysis, setRefAnalysis] = useState<ReferenceMatchAnalysis | null>(null);
  const [refStrength, setRefStrength] = useState(0.85);
  const [cameraMatchMode, setCameraMatchMode] = useState<CameraMatchMode>("auto");
  const [analyzingRef, setAnalyzingRef] = useState(false);
  const [matchProgress, setMatchProgress] = useState<IterativeMatchProgress | null>(null);
  const matchAbortRef = useRef<{ aborted: boolean }>({ aborted: false });
  const matchedFullLookRef = useRef<LookConfig | null>(null);
  const matchedBaseLookRef = useRef<LookConfig | null>(null);
  const [bakingMaterials, setBakingMaterials] = useState(false);

  const uiMode: LookUiMode = lookConfig.uiMode || "simple";
  const simpleVals = useMemo(() => extractSimpleControls(lookConfig), [lookConfig]);

  const activeJobRefUrl = useMemo(() => {
    if (!job) return null;
    return `/api/jobs/${job.id}/${job.cutout_image_path ? "cutout-image" : "source-image"}?t=${job.updated_at}`;
  }, [job]);

  const allPresets = useMemo(
    () => [...BUILTIN_LOOK_PRESETS, ...customPresets],
    [customPresets]
  );

  if (!open) return null;

  const updateSection = <K extends keyof Pick<
    LookConfig,
    "lighting" | "contactShadow" | "windowEmissive" | "glassMaterial" | "materialRefinement" | "postProcessing"
  >>(
    section: K,
    patch: Partial<LookConfig[K]>
  ) => {
    const next = cloneLookConfig(lookConfig);
    next[section] = { ...next[section], ...patch } as LookConfig[K];
    onChangeLook(next, null);
  };

  const updateSurface = (skey: SurfaceKey, patch: Partial<SurfaceOverrideConfig>) => {
    const next = cloneLookConfig(lookConfig);
    next.surfaceOverrides[skey] = { ...next.surfaceOverrides[skey], ...patch };
    onChangeLook(next, null);
  };

  const handleSetUiMode = (mode: LookUiMode) => {
    const next = cloneLookConfig(lookConfig);
    next.uiMode = mode;
    onChangeLook(next, activePresetId);
  };

  const handleSimpleChange = (key: keyof SimpleLookControls, val: number) => {
    const next = applySimpleControlChange(lookConfig, key, val);
    onChangeLook(next, null);
  };

  const handleStrengthChange = (strength: number) => {
    const preset = allPresets.find((p) => p.id === activePresetId);
    if (preset) {
      const adapted = lookConfig.adaptivePreset
        ? adaptPresetToAsset({ ...cloneLookConfig(preset.config), adaptivePreset: true }, assetProfile)
        : cloneLookConfig(preset.config);
      adapted.uiMode = uiMode;
      adapted.adaptivePreset = lookConfig.adaptivePreset;
      const blended = interpolateLookConfig(NEUTRAL_LOOK_CONFIG, adapted, strength);
      onChangeLook(blended, preset.id);
    } else {
      const blended = interpolateLookConfig(NEUTRAL_LOOK_CONFIG, lookConfig, strength);
      onChangeLook(blended, null);
    }
  };

  const handleToggleAdaptive = (adaptive: boolean) => {
    const preset = allPresets.find((p) => p.id === activePresetId);
    if (preset) {
      const base = cloneLookConfig(preset.config);
      base.uiMode = uiMode;
      base.adaptivePreset = adaptive;
      const adapted = adaptive ? adaptPresetToAsset(base, assetProfile) : base;
      const blended = interpolateLookConfig(NEUTRAL_LOOK_CONFIG, adapted, lookConfig.presetStrength);
      onChangeLook(blended, preset.id);
    } else {
      const next = cloneLookConfig(lookConfig);
      next.adaptivePreset = adaptive;
      onChangeLook(next, activePresetId);
    }
  };

  const handleAnalyzeReference = async (customUrl?: string, overrideCameraMode?: CameraMatchMode) => {
    const targetUrl = customUrl || activeJobRefUrl;
    if (!targetUrl) {
      onError("Select a job with a reference image first.");
      return;
    }
    const mode = overrideCameraMode ?? cameraMatchMode;
    matchAbortRef.current = { aborted: false };
    setAnalyzingRef(true);
    setMatchProgress(null);
    const startLook = cloneLookConfig(lookConfig);
    try {
      if (lookDevDriver && job?.status === "COMPLETED") {
        const { analysis, matchedLook } = await runIterativeRenderMatch(
          targetUrl,
          startLook,
          refStrength,
          lookDevDriver,
          (p) => setMatchProgress(p),
          matchAbortRef.current,
          { cameraMode: mode }
        );
        matchedLook.uiMode = uiMode;
        matchedBaseLookRef.current = startLook;
        matchedFullLookRef.current = matchedLook;
        setRefAnalysis(analysis);
        setMatchProgress(null);
        if (!analysis.rejectedRegression) {
          onChangeLook(matchedLook, "reference_match");
        }
      } else {
        const analysis = await analyzeReferenceImage(targetUrl);
        setRefAnalysis(analysis);
        const matched = buildReferenceMatchLook(analysis, refStrength, NEUTRAL_LOOK_CONFIG);
        matched.uiMode = uiMode;
        matchedBaseLookRef.current = cloneLookConfig(NEUTRAL_LOOK_CONFIG);
        matchedFullLookRef.current = matched;
        onChangeLook(matched, "reference_match");
      }
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      setAnalyzingRef(false);
    }
  };

  const handleRefStrengthChange = (strength: number) => {
    setRefStrength(strength);
    if (matchedFullLookRef.current && matchedBaseLookRef.current) {
      const blended = blendLookConfigs(matchedBaseLookRef.current, matchedFullLookRef.current, strength);
      blended.uiMode = uiMode;
      onChangeLook(blended, "reference_match");
    } else if (refAnalysis) {
      const matched = buildReferenceMatchLook(refAnalysis, strength, NEUTRAL_LOOK_CONFIG);
      matched.uiMode = uiMode;
      onChangeLook(matched, "reference_match");
    }
  };

  const handleSaveCustomPreset = async (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = presetName.trim();
    if (!trimmed) return;
    setSavingPreset(true);
    try {
      const created = await studioApi.saveLookPreset({
        name: trimmed,
        description: presetDesc.trim(),
        config: lookConfig,
      });
      setPresetName("");
      setPresetDesc("");
      await onCustomPresetsChanged();
      onSelectPreset(created);
    } catch (err) {
      onError(err instanceof Error ? err.message : String(err));
    } finally {
      setSavingPreset(false);
    }
  };

  const handleDeleteCustomPreset = async (id: string) => {
    setDeletingPresetId(id);
    try {
      await studioApi.deleteLookPreset(id);
      await onCustomPresetsChanged();
    } catch (err) {
      onError(err instanceof Error ? err.message : String(err));
    } finally {
      setDeletingPresetId(null);
    }
  };

  const handleBakeMaterials = async () => {
    if (!job || job.status !== "COMPLETED") {
      onError("Select a completed asset before baking material refinements.");
      return;
    }
    setBakingMaterials(true);
    try {
      await studioApi.refineMaterials(job.id, lookConfigToMaterialRefinePayload(lookConfig));
      await onRefresh();
      onSelectVariant("refined_materials");
    } catch (err) {
      onError(err instanceof Error ? err.message : String(err));
    } finally {
      setBakingMaterials(false);
    }
  };

  const canModifyGlb = Boolean(job && job.status === "COMPLETED" && job.master_glb_path);
  const activeSurf = lookConfig.surfaceOverrides?.[activeSurfaceKey];

  const renderPresetGridAndMatch = () => (
    <>
      <div className="drawer-section">
        <div className="row-between">
          <div className="section-heading">Look Presets</div>
          <label className="checkbox-row-sm" title="Adapt preset exposure, contrast, and window thresholds to this asset">
            <input
              type="checkbox"
              checked={lookConfig.adaptivePreset}
              onChange={(e) => handleToggleAdaptive(e.target.checked)}
            />
            <span>Adaptive</span>
          </label>
        </div>

        <SliderField
          label="Effect Strength"
          value={lookConfig.presetStrength}
          min={0.0}
          max={1.0}
          step={0.05}
          onChange={handleStrengthChange}
        />

        <div className="look-preset-grid">
          {BUILTIN_LOOK_PRESETS.map((p) => (
            <button
              key={p.id}
              type="button"
              className={`look-preset-card ${activePresetId === p.id ? "active" : ""}`}
              onClick={() => onSelectPreset(p)}
            >
              <div className="look-preset-top">
                <span className="look-preset-name">{p.name}</span>
                {activePresetId === p.id && <Check size={12} className="text-accent" />}
              </div>
              <span className="look-preset-desc">{p.description}</span>
            </button>
          ))}
        </div>
      </div>

      <div className="drawer-section">
        <div className="row-between">
          <div className="section-heading">Iterative Render Match</div>
          <span className="mono-xs muted-text">Local Coarse-to-Fine</span>
        </div>
        <p className="muted-xs">
          Masks foreground, aligns camera silhouette (auto or current manual view), and matches regional colors, shadows, highlights, and contrast without altering material identity.
        </p>

        <div className="inline-field-row">
          <span className="muted-xs">Camera Alignment</span>
          <div className="seg-group">
            <button
              type="button"
              className={`seg-btn ${cameraMatchMode === "auto" ? "active" : ""}`}
              disabled={analyzingRef}
              onClick={() => setCameraMatchMode("auto")}
            >
              Auto Align
            </button>
            <button
              type="button"
              className={`seg-btn ${cameraMatchMode === "manual" ? "active" : ""}`}
              disabled={analyzingRef}
              onClick={() => setCameraMatchMode("manual")}
              title="Keep your current viewport camera angle and skip automatic camera sweep"
            >
              Manual View
            </button>
          </div>
        </div>

        <div className="inline-actions">
          <button
            type="button"
            className="btn btn-primary btn-xs"
            disabled={!activeJobRefUrl || analyzingRef}
            onClick={() => void handleAnalyzeReference()}
          >
            {analyzingRef ? <Loader2 size={12} className="spin" /> : <Wand2 size={12} />}
            {analyzingRef ? "Matching…" : "Match Reference"}
          </button>
          {analyzingRef && (
            <button
              type="button"
              className="btn btn-ghost btn-xs"
              onClick={() => {
                matchAbortRef.current.aborted = true;
              }}
            >
              Stop
            </button>
          )}
          {refAnalysis && !analyzingRef && (
            <button
              type="button"
              className={`btn btn-secondary btn-xs ${compareMode === "split" ? "is-active" : ""}`}
              onClick={() => onCompareModeChange(compareMode === "split" ? "off" : "split")}
            >
              <SplitSquareHorizontal size={12} />
              {compareMode === "split" ? "Hide Split" : "Before / After"}
            </button>
          )}
        </div>

        {matchProgress && (
          <div className="ref-analysis-card">
            <div className="kv-row">
              <span className="kv-label">Stage</span>
              <span className="mono-xs">
                {matchProgress.stage} ({matchProgress.iteration}/{matchProgress.maxIterations})
              </span>
            </div>
            {matchProgress.silhouetteIoU !== undefined && (
              <div className="kv-row">
                <span className="kv-label">Silhouette IoU</span>
                <span className="mono-xs">{(matchProgress.silhouetteIoU * 100).toFixed(0)}%</span>
              </div>
            )}
            {matchProgress.initialLoss > 0 && (
              <div className="kv-row">
                <span className="kv-label">Regional Loss</span>
                <span className="mono-xs">
                  {matchProgress.initialLoss.toFixed(3)} → {matchProgress.currentLoss.toFixed(3)}
                </span>
              </div>
            )}
          </div>
        )}

        <SliderField
          label="Match Strength"
          value={refStrength}
          min={0.1}
          max={1.0}
          step={0.05}
          onChange={handleRefStrengthChange}
        />

        {refAnalysis && !matchProgress && (
          <div className="ref-analysis-card">
            {refAnalysis.rejectedRegression && (
              <div className="info-note-box text-warn">
                No lower-loss match found; retained baseline look (rejected regression).
              </div>
            )}
            {refAnalysis.cameraAlignmentUncertain && (
              <div className="info-note-box text-warn">
                Auto camera IoU was low ({((refAnalysis.silhouetteIoU ?? 0) * 100).toFixed(0)}%). Orbit manually to match the reference angle, then click{" "}
                <button
                  type="button"
                  className="link-inline-btn"
                  onClick={() => {
                    setCameraMatchMode("manual");
                    void handleAnalyzeReference(undefined, "manual");
                  }}
                >
                  Re-match Current View
                </button>
                .
              </div>
            )}
            <div className="kv-row">
              <span className="kv-label">Regional Loss</span>
              <span className="mono-xs">
                {refAnalysis.initialLoss?.toFixed(3) ?? "--"} → {refAnalysis.finalLoss?.toFixed(3) ?? "--"}
                {refAnalysis.improvementPct !== undefined
                  ? ` (${refAnalysis.improvementPct >= 0 ? "-" : "+"}${Math.abs(refAnalysis.improvementPct)}%)`
                  : ""}
              </span>
            </div>
            <div className="kv-row">
              <span className="kv-label">Silhouette IoU / Key</span>
              <span className="mono-xs">
                {refAnalysis.silhouetteIoU !== undefined ? `${(refAnalysis.silhouetteIoU * 100).toFixed(0)}%` : "--"} ·{" "}
                {refAnalysis.keyAzimuthDeg}° / {refAnalysis.keyElevationDeg}°
              </span>
            </div>
            {refAnalysis.regionalColorError !== undefined && (
              <div className="kv-row">
                <span className="kv-label">Color / Shadow / Hi</span>
                <span className="mono-xs">
                  {refAnalysis.regionalColorError.toFixed(3)} · {refAnalysis.shadowError?.toFixed(3)} ·{" "}
                  {refAnalysis.highlightError?.toFixed(3)}
                </span>
              </div>
            )}
            {refAnalysis.beforePreviewUrl && refAnalysis.afterPreviewUrl && (
              <div className="match-compare-thumbs">
                <div className="match-thumb-cell">
                  <img src={refAnalysis.beforePreviewUrl} alt="Before Reference Match" />
                  <span>Before</span>
                </div>
                <div className="match-thumb-cell">
                  <img src={refAnalysis.afterPreviewUrl} alt="After Reference Match" />
                  <span>After</span>
                </div>
                {refAnalysis.referencePreviewUrl && (
                  <div className="match-thumb-cell">
                    <img src={refAnalysis.referencePreviewUrl} alt="Target Reference" />
                    <span>Reference</span>
                  </div>
                )}
              </div>
            )}
          </div>
        )}
      </div>

      <div className="drawer-section">
        <div className="section-heading">Custom Saved Looks</div>
        {customPresets.length > 0 && (
          <div className="custom-preset-list">
            {customPresets.map((cp) => (
              <div
                key={cp.id}
                className={`custom-preset-row ${activePresetId === cp.id ? "active" : ""}`}
              >
                <button
                  type="button"
                  className="custom-preset-select"
                  onClick={() => onSelectPreset(cp)}
                >
                  <span className="look-preset-name">{cp.name}</span>
                  {cp.description && <span className="muted-xs">{cp.description}</span>}
                </button>
                <button
                  type="button"
                  className="icon-btn-xs"
                  disabled={deletingPresetId === cp.id}
                  onClick={() => void handleDeleteCustomPreset(cp.id)}
                  title="Delete custom look preset"
                >
                  {deletingPresetId === cp.id ? <Loader2 size={12} className="spin" /> : <Trash2 size={12} />}
                </button>
              </div>
            ))}
          </div>
        )}

        <form className="save-preset-form" onSubmit={(e) => void handleSaveCustomPreset(e)}>
          <input
            type="text"
            className="input-sm"
            placeholder="Preset name (e.g. Dusk Courtyard)"
            value={presetName}
            onChange={(e) => setPresetName(e.target.value)}
            maxLength={64}
          />
          <input
            type="text"
            className="input-sm"
            placeholder="Optional description"
            value={presetDesc}
            onChange={(e) => setPresetDesc(e.target.value)}
            maxLength={160}
          />
          <button
            type="submit"
            className="btn btn-secondary btn-xs"
            disabled={!presetName.trim() || savingPreset}
          >
            {savingPreset ? <Loader2 size={12} className="spin" /> : <BookmarkPlus size={12} />}
            Save Current Look
          </button>
        </form>
      </div>
    </>
  );

  return (
    <div className={embedded ? "embedded-panel-body" : "side-drawer drawer-right lookdev-drawer"} aria-label="Appearance and Look Development">
      <div className={embedded ? "embedded-subtoolbar" : "drawer-header"}>
        <div className="seg-group" aria-label="LookDev Mode">
          <button
            type="button"
            className={`seg-btn ${uiMode === "simple" ? "active" : ""}`}
            onClick={() => handleSetUiMode("simple")}
          >
            Simple
          </button>
          <button
            type="button"
            className={`seg-btn ${uiMode === "advanced" ? "active" : ""}`}
            onClick={() => handleSetUiMode("advanced")}
          >
            Advanced
          </button>
        </div>
        <div className="drawer-header-actions">
          <button
            type="button"
            className="icon-btn"
            onClick={onUndo}
            disabled={!canUndo}
            title="Undo look edit"
            aria-label="Undo look edit"
          >
            <Undo2 size={14} />
          </button>
          <button
            type="button"
            className="icon-btn"
            onClick={onRedo}
            disabled={!canRedo}
            title="Redo look edit"
            aria-label="Redo look edit"
          >
            <Redo2 size={14} />
          </button>
          <button
            type="button"
            className={`icon-btn ${compareMode !== "off" ? "is-active" : ""}`}
            onClick={() => onCompareModeChange(compareMode === "split" ? "off" : "split")}
            title="Toggle Before / After Split Compare"
            aria-label="Toggle split comparison"
          >
            <SplitSquareHorizontal size={14} />
          </button>
          <button
            type="button"
            className="icon-btn"
            onClick={onResetLook}
            title="Reset Look to Neutral Studio"
            aria-label="Reset look"
          >
            <RotateCcw size={14} />
          </button>
          {!embedded && (
            <button type="button" className="icon-btn" onClick={onClose} title="Close" aria-label="Close Look Dev">
              <X size={15} />
            </button>
          )}
        </div>
      </div>

      {uiMode === "advanced" && (
        <div className="lookdev-tabs" role="tablist">
          {(
            [
              ["presets", "Presets"],
              ["lighting", "Light"],
              ["materials", "Materials"],
              ["surfaces", "Surfaces"],
              ["post", "Post"],
            ] as Array<[LookTab, string]>
          ).map(([k, label]) => (
            <button
              key={k}
              type="button"
              role="tab"
              aria-selected={tab === k}
              className={`look-tab-btn ${tab === k ? "active" : ""}`}
              onClick={() => setTab(k)}
            >
              {label}
            </button>
          ))}
        </div>
      )}

      <div className="drawer-scroll lookdev-body">
        {uiMode === "simple" && (
          <>
            <div className="drawer-section">
              <div className="section-heading">Intuitive Controls</div>
              <SliderField
                label="Warmth"
                value={simpleVals.warmth}
                min={-1.0}
                max={1.0}
                step={0.05}
                onChange={(v) => handleSimpleChange("warmth", v)}
              />
              <SliderField
                label="Brightness"
                value={simpleVals.brightness}
                min={-1.0}
                max={1.0}
                step={0.05}
                onChange={(v) => handleSimpleChange("brightness", v)}
              />
              <SliderField
                label="Shadow Softness"
                value={simpleVals.shadowSoftness}
                min={0.0}
                max={1.0}
                step={0.05}
                onChange={(v) => handleSimpleChange("shadowSoftness", v)}
              />
              <SliderField
                label="Glossiness"
                value={simpleVals.glossiness}
                min={-1.0}
                max={1.0}
                step={0.05}
                onChange={(v) => handleSimpleChange("glossiness", v)}
              />
              <SliderField
                label="Visual Depth"
                value={simpleVals.visualDepth}
                min={0.0}
                max={1.0}
                step={0.05}
                onChange={(v) => handleSimpleChange("visualDepth", v)}
              />
              <SliderField
                label="Interior Glow"
                value={simpleVals.interiorGlow}
                min={0.0}
                max={1.0}
                step={0.05}
                onChange={(v) => handleSimpleChange("interiorGlow", v)}
              />
            </div>

            {renderPresetGridAndMatch()}

            <div className="drawer-section">
              <div className="inline-actions">
                <button
                  type="button"
                  className="btn btn-primary btn-xs"
                  disabled={!canModifyGlb || bakingMaterials}
                  onClick={() => void handleBakeMaterials()}
                >
                  {bakingMaterials ? <Loader2 size={12} className="spin" /> : <Sparkles size={12} />}
                  Bake Material Refinement
                </button>
                <button
                  type="button"
                  className="btn btn-secondary btn-xs"
                  disabled={!canModifyGlb}
                  onClick={onCaptureRender}
                >
                  <Camera size={12} /> Capture PNG
                </button>
              </div>
            </div>
          </>
        )}

        {uiMode === "advanced" && tab === "presets" && renderPresetGridAndMatch()}

        {uiMode === "advanced" && tab === "lighting" && (
          <>
            <div className="drawer-section">
              <div className="section-heading">Key Light</div>
              <div className="color-field-row">
                <span>Key Color</span>
                <input
                  type="color"
                  value={lookConfig.lighting.keyColor}
                  onChange={(e) => updateSection("lighting", { keyColor: e.target.value })}
                />
              </div>
              <SliderField
                label="Key Intensity"
                value={lookConfig.lighting.keyIntensity}
                min={0}
                max={4.5}
                step={0.05}
                onChange={(v) => updateSection("lighting", { keyIntensity: v })}
              />
              <SliderField
                label="Key Azimuth"
                value={lookConfig.lighting.keyAzimuthDeg}
                min={-180}
                max={180}
                step={1}
                decimals={0}
                unit="°"
                onChange={(v) => updateSection("lighting", { keyAzimuthDeg: v })}
              />
              <SliderField
                label="Key Elevation"
                value={lookConfig.lighting.keyElevationDeg}
                min={5}
                max={85}
                step={1}
                decimals={0}
                unit="°"
                onChange={(v) => updateSection("lighting", { keyElevationDeg: v })}
              />
            </div>

            <div className="drawer-section">
              <div className="section-heading">Fill, Rim & Environment</div>
              <div className="color-field-row">
                <span>Fill Color</span>
                <input
                  type="color"
                  value={lookConfig.lighting.fillColor}
                  onChange={(e) => updateSection("lighting", { fillColor: e.target.value })}
                />
              </div>
              <SliderField
                label="Fill Intensity"
                value={lookConfig.lighting.fillIntensity}
                min={0}
                max={2.0}
                step={0.05}
                onChange={(v) => updateSection("lighting", { fillIntensity: v })}
              />
              <div className="color-field-row">
                <span>Rim Color</span>
                <input
                  type="color"
                  value={lookConfig.lighting.rimColor}
                  onChange={(e) => updateSection("lighting", { rimColor: e.target.value })}
                />
              </div>
              <SliderField
                label="Rim Intensity"
                value={lookConfig.lighting.rimIntensity}
                min={0}
                max={2.5}
                step={0.05}
                onChange={(v) => updateSection("lighting", { rimIntensity: v })}
              />
              <SliderField
                label="Hemi Ambient"
                value={lookConfig.lighting.hemiIntensity}
                min={0}
                max={1.8}
                step={0.05}
                onChange={(v) => updateSection("lighting", { hemiIntensity: v })}
              />
              <SliderField
                label="IBL Env Intensity"
                value={lookConfig.lighting.envIntensity}
                min={0}
                max={2.2}
                step={0.05}
                onChange={(v) => updateSection("lighting", { envIntensity: v })}
              />
              <SliderField
                label="Env Rotation"
                value={lookConfig.lighting.envRotationDeg}
                min={-180}
                max={180}
                step={2}
                decimals={0}
                unit="°"
                onChange={(v) => updateSection("lighting", { envRotationDeg: v })}
              />
              <div className="color-field-row">
                <span>Viewport Backdrop</span>
                <input
                  type="color"
                  value={lookConfig.lighting.backgroundColor}
                  onChange={(e) => updateSection("lighting", { backgroundColor: e.target.value })}
                />
              </div>
              <label className="checkbox-row">
                <input
                  type="checkbox"
                  checked={lookConfig.lighting.showGrid}
                  onChange={(e) => updateSection("lighting", { showGrid: e.target.checked })}
                />
                <span>Show Floor Grid</span>
              </label>
            </div>

            <div className="drawer-section">
              <div className="section-heading">Contact Shadows & Grounding</div>
              <label className="checkbox-row">
                <input
                  type="checkbox"
                  checked={lookConfig.contactShadow.enabled}
                  onChange={(e) => updateSection("contactShadow", { enabled: e.target.checked })}
                />
                <span>Enable Contact Shadow & AO Lift</span>
              </label>
              <SliderField
                label="Shadow Opacity"
                value={lookConfig.contactShadow.opacity}
                min={0}
                max={0.95}
                step={0.02}
                onChange={(v) => updateSection("contactShadow", { opacity: v })}
              />
              <SliderField
                label="Shadow Blur"
                value={lookConfig.contactShadow.blur}
                min={0.1}
                max={0.95}
                step={0.02}
                onChange={(v) => updateSection("contactShadow", { blur: v })}
              />
              <SliderField
                label="Shadow Spread"
                value={lookConfig.contactShadow.spread}
                min={0.6}
                max={1.6}
                step={0.05}
                onChange={(v) => updateSection("contactShadow", { spread: v })}
              />
              <SliderField
                label="Mesh AO Enhance"
                value={lookConfig.contactShadow.aoEnhance}
                min={0.5}
                max={2.2}
                step={0.05}
                onChange={(v) => updateSection("contactShadow", { aoEnhance: v })}
              />
              <label className="checkbox-row">
                <input
                  type="checkbox"
                  checked={lookConfig.contactShadow.castDirectionalShadows}
                  onChange={(e) =>
                    updateSection("contactShadow", { castDirectionalShadows: e.target.checked })
                  }
                />
                <span>Cast Directional Floor Shadow</span>
              </label>
              <SliderField
                label="Shadow Softness"
                value={lookConfig.contactShadow.shadowSoftness}
                min={0.5}
                max={6.0}
                step={0.1}
                onChange={(v) => updateSection("contactShadow", { shadowSoftness: v })}
              />
            </div>
          </>
        )}

        {uiMode === "advanced" && tab === "materials" && (
          <>
            <div className="drawer-section">
              <div className="section-heading">Global PBR Surface Tuning</div>
              <SliderField
                label="Roughness Scale"
                value={lookConfig.materialRefinement.roughnessScale}
                min={0.25}
                max={2.2}
                step={0.02}
                onChange={(v) => updateSection("materialRefinement", { roughnessScale: v })}
              />
              <SliderField
                label="Roughness Offset"
                value={lookConfig.materialRefinement.roughnessOffset}
                min={-0.6}
                max={0.6}
                step={0.02}
                onChange={(v) => updateSection("materialRefinement", { roughnessOffset: v })}
              />
              <SliderField
                label="Metalness Scale"
                value={lookConfig.materialRefinement.metalnessScale}
                min={0.0}
                max={2.5}
                step={0.05}
                onChange={(v) => updateSection("materialRefinement", { metalnessScale: v })}
              />
              <SliderField
                label="Metalness Offset"
                value={lookConfig.materialRefinement.metalnessOffset}
                min={-0.6}
                max={0.6}
                step={0.02}
                onChange={(v) => updateSection("materialRefinement", { metalnessOffset: v })}
              />
              <SliderField
                label="Normal Strength"
                value={lookConfig.materialRefinement.normalStrength}
                min={0.0}
                max={2.5}
                step={0.05}
                onChange={(v) => updateSection("materialRefinement", { normalStrength: v })}
              />
              <SliderField
                label="AO Map Intensity"
                value={lookConfig.materialRefinement.aoMapIntensity}
                min={0.0}
                max={2.5}
                step={0.05}
                onChange={(v) => updateSection("materialRefinement", { aoMapIntensity: v })}
              />
              <SliderField
                label="Specular"
                value={lookConfig.materialRefinement.specularIntensity}
                min={0.0}
                max={2.0}
                step={0.05}
                onChange={(v) => updateSection("materialRefinement", { specularIntensity: v })}
              />
              <SliderField
                label="Clearcoat"
                value={lookConfig.materialRefinement.clearcoat}
                min={0.0}
                max={1.0}
                step={0.02}
                onChange={(v) => updateSection("materialRefinement", { clearcoat: v })}
              />
              <SliderField
                label="IOR"
                value={lookConfig.materialRefinement.ior}
                min={1.0}
                max={2.4}
                step={0.02}
                onChange={(v) => updateSection("materialRefinement", { ior: v })}
              />
              <SliderField
                label="Sheen"
                value={lookConfig.materialRefinement.sheen}
                min={0.0}
                max={1.0}
                step={0.02}
                onChange={(v) => updateSection("materialRefinement", { sheen: v })}
              />
            </div>

            <div className="drawer-section">
              <div className="section-heading">Base Color (Linear Space)</div>
              <SliderField
                label="Albedo Brightness"
                value={lookConfig.materialRefinement.albedoBrightness}
                min={0.5}
                max={1.6}
                step={0.02}
                onChange={(v) => updateSection("materialRefinement", { albedoBrightness: v })}
              />
              <SliderField
                label="Albedo Contrast"
                value={lookConfig.materialRefinement.albedoContrast}
                min={0.6}
                max={1.6}
                step={0.02}
                onChange={(v) => updateSection("materialRefinement", { albedoContrast: v })}
              />
              <SliderField
                label="Albedo Saturation"
                value={lookConfig.materialRefinement.albedoSaturation}
                min={0.0}
                max={1.8}
                step={0.02}
                onChange={(v) => updateSection("materialRefinement", { albedoSaturation: v })}
              />
              <SliderField
                label="Albedo Warmth"
                value={lookConfig.materialRefinement.albedoWarmth}
                min={-0.4}
                max={0.4}
                step={0.02}
                onChange={(v) => updateSection("materialRefinement", { albedoWarmth: v })}
              />
            </div>

            <div className="drawer-section">
              <div className="section-heading">Glass & Transparent Materials</div>
              <div className="inline-field-row">
                <span>Transparency</span>
                <select
                  value={lookConfig.materialRefinement.transparencyMode ?? "auto"}
                  onChange={(e) =>
                    updateSection("materialRefinement", {
                      transparencyMode: e.target.value as TransparencyMode,
                    })
                  }
                >
                  <option value="auto">Auto (Smart Separate)</option>
                  <option value="opaque">Force Opaque</option>
                  <option value="mask">Alpha Mask</option>
                  <option value="blend">Alpha Blend</option>
                </select>
              </div>
              {(lookConfig.materialRefinement.transparencyMode ?? "auto") === "mask" && (
                <SliderField
                  label="Alpha Cutoff"
                  value={lookConfig.materialRefinement.alphaCutoff ?? 0.5}
                  min={0.05}
                  max={0.95}
                  step={0.05}
                  onChange={(v) => updateSection("materialRefinement", { alphaCutoff: v })}
                />
              )}
              <label className="checkbox-row">
                <input
                  type="checkbox"
                  checked={lookConfig.glassMaterial.enabled}
                  onChange={(e) => updateSection("glassMaterial", { enabled: e.target.checked })}
                />
                <span>Enhance Glass / Glazing Regions</span>
              </label>
              <SliderField
                label="Glass Opacity"
                value={lookConfig.glassMaterial.opacity}
                min={0.08}
                max={0.95}
                step={0.02}
                onChange={(v) => updateSection("glassMaterial", { opacity: v })}
              />
              <SliderField
                label="Glass Roughness"
                value={lookConfig.glassMaterial.roughness}
                min={0.01}
                max={0.6}
                step={0.01}
                onChange={(v) => updateSection("glassMaterial", { roughness: v })}
              />
              <SliderField
                label="Transmission"
                value={lookConfig.glassMaterial.transmission}
                min={0.0}
                max={0.95}
                step={0.02}
                onChange={(v) => updateSection("glassMaterial", { transmission: v })}
              />
              <SliderField
                label="Glass IOR"
                value={lookConfig.glassMaterial.ior}
                min={1.1}
                max={2.2}
                step={0.02}
                onChange={(v) => updateSection("glassMaterial", { ior: v })}
              />
              <div className="color-field-row">
                <span>Glass Tint</span>
                <input
                  type="color"
                  value={lookConfig.glassMaterial.tintColor}
                  onChange={(e) => updateSection("glassMaterial", { tintColor: e.target.value })}
                />
              </div>
              <SliderField
                label="Tint Strength"
                value={lookConfig.glassMaterial.tintStrength}
                min={0}
                max={1}
                step={0.05}
                onChange={(v) => updateSection("glassMaterial", { tintStrength: v })}
              />
            </div>

            <div className="drawer-section">
              <div className="section-heading">Window Emissive & Baking</div>
              <label className="checkbox-row">
                <input
                  type="checkbox"
                  checked={lookConfig.windowEmissive.enabled}
                  onChange={(e) => updateSection("windowEmissive", { enabled: e.target.checked })}
                />
                <span>Enable Window Emissive Glow</span>
              </label>
              <div className="color-field-row">
                <span>Glow Color</span>
                <input
                  type="color"
                  value={lookConfig.windowEmissive.color}
                  onChange={(e) => updateSection("windowEmissive", { color: e.target.value })}
                />
              </div>
              <SliderField
                label="Glow Intensity"
                value={lookConfig.windowEmissive.intensity}
                min={0.0}
                max={5.0}
                step={0.1}
                onChange={(v) => updateSection("windowEmissive", { intensity: v })}
              />
              <div className="inline-field-row">
                <span className="muted-xs">Window Mask</span>
                <select
                  className="select-xs"
                  value={lookConfig.windowEmissive.detectionMode}
                  onChange={(e) =>
                    updateSection("windowEmissive", {
                      detectionMode: e.target.value as WindowDetectionMode,
                    })
                  }
                >
                  <option value="auto">Auto (Alpha or Dark Recess)</option>
                  <option value="alpha_glass">Alpha / Translucent Glass</option>
                  <option value="dark_recess">Dark Window Recess</option>
                  <option value="all">Full Material</option>
                </select>
              </div>
              <SliderField
                label="Dark Threshold"
                value={lookConfig.windowEmissive.darkThreshold}
                min={0.04}
                max={0.65}
                step={0.02}
                onChange={(v) => updateSection("windowEmissive", { darkThreshold: v })}
              />

              <button
                type="button"
                className="btn btn-primary btn-xs"
                disabled={!canModifyGlb || bakingMaterials}
                onClick={() => void handleBakeMaterials()}
              >
                {bakingMaterials ? <Loader2 size={12} className="spin" /> : <Sparkles size={12} />}
                Bake Material Refinement ($0 GPU)
              </button>
              {activeVariant === "refined_materials" && (
                <button
                  type="button"
                  className="btn btn-ghost btn-xs"
                  onClick={() => onSelectVariant("master")}
                >
                  Switch Back to Neutral Master
                </button>
              )}
            </div>
          </>
        )}

        {uiMode === "advanced" && tab === "surfaces" && (
          <>
            <div className="drawer-section">
              <div className="row-between">
                <div className="section-heading">Localized Surface Masks</div>
                <button
                  type="button"
                  className={`btn btn-xs ${pickSurfaceActive ? "btn-primary" : "btn-secondary"}`}
                  disabled={!canModifyGlb}
                  onClick={() => onTogglePickSurface(!pickSurfaceActive)}
                  title="Click any point on the 3D mesh to sample its material & color seed"
                >
                  <Crosshair size={12} />
                  {pickSurfaceActive ? "Picking…" : "Pick 3D Surface"}
                </button>
              </div>
              <p className="muted-xs">
                Target glass, stone, metal, foliage, or selective windows using texture-space masks without altering unrelated materials.
              </p>

              {lastPickedSurface && (
                <div className="ref-analysis-card">
                  <div className="kv-row">
                    <span className="kv-label">Picked Surface</span>
                    <span className="mono-xs">
                      {SURFACE_LABELS[lastPickedSurface.suggestedSurface]} · R={lastPickedSurface.roughness.toFixed(2)} M={lastPickedSurface.metalness.toFixed(2)}
                    </span>
                  </div>
                </div>
              )}

              <div className="surface-pill-grid">
                {SURFACE_KEYS.map((skey) => {
                  const cfg = lookConfig.surfaceOverrides?.[skey];
                  return (
                    <button
                      key={skey}
                      type="button"
                      className={`seg-btn ${activeSurfaceKey === skey ? "active" : ""}`}
                      onClick={() => {
                        setActiveSurfaceKey(skey);
                        if (previewMaskSurface !== null) onPreviewMaskSurface(skey);
                      }}
                    >
                      {skey.charAt(0).toUpperCase() + skey.slice(1)}
                      {cfg?.enabled ? " ●" : ""}
                    </button>
                  );
                })}
              </div>
            </div>

            {activeSurf && (
              <div className="drawer-section">
                <div className="row-between">
                  <label className="checkbox-row">
                    <input
                      type="checkbox"
                      checked={activeSurf.enabled}
                      onChange={(e) => updateSurface(activeSurfaceKey, { enabled: e.target.checked })}
                    />
                    <span>Enable {SURFACE_LABELS[activeSurfaceKey]}</span>
                  </label>
                  <button
                    type="button"
                    className={`btn btn-xs ${previewMaskSurface === activeSurfaceKey ? "btn-primary" : "btn-ghost"}`}
                    onClick={() =>
                      onPreviewMaskSurface(previewMaskSurface === activeSurfaceKey ? null : activeSurfaceKey)
                    }
                    title="Highlight active texture mask on 3D mesh"
                  >
                    <Eye size={12} />
                    {previewMaskSurface === activeSurfaceKey ? "Mask On" : "Mask"}
                  </button>
                </div>

                <SliderField
                  label="Mask Threshold"
                  value={activeSurf.threshold}
                  min={0.1}
                  max={0.9}
                  step={0.02}
                  onChange={(v) => updateSurface(activeSurfaceKey, { threshold: v })}
                />
                <SliderField
                  label="Mask Softness"
                  value={activeSurf.softness}
                  min={0.04}
                  max={0.55}
                  step={0.02}
                  onChange={(v) => updateSurface(activeSurfaceKey, { softness: v })}
                />
                {activeSurf.seedColor && (
                  <div className="row-between">
                    <span className="muted-xs">3D Color Seed Active</span>
                    <button
                      type="button"
                      className="btn btn-ghost btn-xxs"
                      onClick={() => updateSurface(activeSurfaceKey, { seedColor: null })}
                    >
                      Clear Seed
                    </button>
                  </div>
                )}

                <SliderField
                  label="Surface Brightness"
                  value={activeSurf.brightness}
                  min={0.4}
                  max={1.8}
                  step={0.02}
                  onChange={(v) => updateSurface(activeSurfaceKey, { brightness: v })}
                />
                <div className="color-field-row">
                  <span>Surface Tint</span>
                  <input
                    type="color"
                    value={activeSurf.albedoTint}
                    onChange={(e) => updateSurface(activeSurfaceKey, { albedoTint: e.target.value })}
                  />
                </div>
                <SliderField
                  label="Tint Strength"
                  value={activeSurf.albedoStrength}
                  min={0}
                  max={1}
                  step={0.05}
                  onChange={(v) => updateSurface(activeSurfaceKey, { albedoStrength: v })}
                />
                <SliderField
                  label="Roughness Δ"
                  value={activeSurf.roughnessOffset}
                  min={-0.7}
                  max={0.7}
                  step={0.02}
                  onChange={(v) => updateSurface(activeSurfaceKey, { roughnessOffset: v })}
                />
                <SliderField
                  label="Metalness Δ"
                  value={activeSurf.metalnessOffset}
                  min={-0.7}
                  max={0.7}
                  step={0.02}
                  onChange={(v) => updateSurface(activeSurfaceKey, { metalnessOffset: v })}
                />

                {activeSurfaceKey === "windows" && (
                  <>
                    <div className="color-field-row">
                      <span>Window Glow Color</span>
                      <input
                        type="color"
                        value={activeSurf.emissiveColor || "#ffcf87"}
                        onChange={(e) =>
                          updateSurface("windows", { emissiveColor: e.target.value })
                        }
                      />
                    </div>
                    <SliderField
                      label="Window Glow"
                      value={activeSurf.emissiveIntensity ?? 1.5}
                      min={0}
                      max={6.0}
                      step={0.1}
                      onChange={(v) => updateSurface("windows", { emissiveIntensity: v })}
                    />
                  </>
                )}

                <button
                  type="button"
                  className="btn btn-primary btn-xs"
                  disabled={!canModifyGlb || bakingMaterials}
                  onClick={() => void handleBakeMaterials()}
                >
                  {bakingMaterials ? <Loader2 size={12} className="spin" /> : <Sparkles size={12} />}
                  Bake Surface Masks into GLB
                </button>
              </div>
            )}
          </>
        )}

        {uiMode === "advanced" && tab === "post" && (
          <>
            <div className="drawer-section">
              <div className="section-heading">Tone Mapping & Linear Grading</div>
              <div className="inline-field-row">
                <span className="muted-xs">Tone Mapping</span>
                <select
                  className="select-xs"
                  value={lookConfig.postProcessing.toneMapping}
                  onChange={(e) =>
                    updateSection("postProcessing", {
                      toneMapping: e.target.value as ToneMappingMode,
                    })
                  }
                >
                  <option value="aces">ACES Filmic</option>
                  <option value="agx">AgX (Natural Highlights)</option>
                  <option value="neutral">Khronos PBR Neutral</option>
                  <option value="reinhard">Reinhard</option>
                  <option value="linear">Linear</option>
                </select>
              </div>
              <SliderField
                label="Exposure"
                value={lookConfig.postProcessing.exposure}
                min={0.3}
                max={2.6}
                step={0.05}
                onChange={(v) => updateSection("postProcessing", { exposure: v })}
              />
              <SliderField
                label="Contrast"
                value={lookConfig.postProcessing.contrast}
                min={0.6}
                max={1.6}
                step={0.02}
                onChange={(v) => updateSection("postProcessing", { contrast: v })}
              />
              <SliderField
                label="Saturation"
                value={lookConfig.postProcessing.saturation}
                min={0.0}
                max={1.8}
                step={0.02}
                onChange={(v) => updateSection("postProcessing", { saturation: v })}
              />
              <SliderField
                label="White Balance (Temp)"
                value={lookConfig.postProcessing.whiteBalanceTemp}
                min={-0.6}
                max={0.6}
                step={0.02}
                onChange={(v) => updateSection("postProcessing", { whiteBalanceTemp: v })}
              />
              <SliderField
                label="White Balance (Tint)"
                value={lookConfig.postProcessing.whiteBalanceTint}
                min={-0.5}
                max={0.5}
                step={0.02}
                onChange={(v) => updateSection("postProcessing", { whiteBalanceTint: v })}
              />
            </div>

            <div className="drawer-section">
              <div className="section-heading">Bloom</div>
              <label className="checkbox-row">
                <input
                  type="checkbox"
                  checked={lookConfig.postProcessing.bloomEnabled}
                  onChange={(e) =>
                    updateSection("postProcessing", { bloomEnabled: e.target.checked })
                  }
                />
                <span>Enable HDR Bloom</span>
              </label>
              <SliderField
                label="Bloom Strength"
                value={lookConfig.postProcessing.bloomStrength}
                min={0.0}
                max={1.5}
                step={0.02}
                onChange={(v) => updateSection("postProcessing", { bloomStrength: v })}
              />
              <SliderField
                label="Bloom Threshold"
                value={lookConfig.postProcessing.bloomThreshold}
                min={0.5}
                max={1.6}
                step={0.02}
                onChange={(v) => updateSection("postProcessing", { bloomThreshold: v })}
              />
              <SliderField
                label="Bloom Radius"
                value={lookConfig.postProcessing.bloomRadius}
                min={0.0}
                max={1.0}
                step={0.02}
                onChange={(v) => updateSection("postProcessing", { bloomRadius: v })}
              />
            </div>

            <div className="drawer-section">
              <div className="section-heading">Vignette & Render Output</div>
              <label className="checkbox-row">
                <input
                  type="checkbox"
                  checked={lookConfig.postProcessing.vignetteEnabled}
                  onChange={(e) =>
                    updateSection("postProcessing", { vignetteEnabled: e.target.checked })
                  }
                />
                <span>Enable Vignette</span>
              </label>
              <SliderField
                label="Vignette Intensity"
                value={lookConfig.postProcessing.vignetteIntensity}
                min={0.0}
                max={0.85}
                step={0.02}
                onChange={(v) => updateSection("postProcessing", { vignetteIntensity: v })}
              />
              <SliderField
                label="Vignette Smoothness"
                value={lookConfig.postProcessing.vignetteSmoothness}
                min={0.1}
                max={0.95}
                step={0.02}
                onChange={(v) => updateSection("postProcessing", { vignetteSmoothness: v })}
              />
              <button
                type="button"
                className="btn btn-secondary btn-xs"
                disabled={!canModifyGlb}
                onClick={onCaptureRender}
              >
                <Camera size={12} /> Capture Styled PNG Render
              </button>
            </div>
          </>
        )}
      </div>
    </div>
  );
};
