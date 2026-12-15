import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { X } from "lucide-react";
import { studioApi } from "./api";
import { AssetLibraryDrawer } from "./components/AssetLibraryDrawer";
import { ComputePanel } from "./components/ComputePanel";
import { CreateAndQueuePanel } from "./components/CreateAndQueuePanel";
import { ExportPanel } from "./components/ExportPanel";
import { RefinePanel } from "./components/RefinePanel";
import { SettingsPanel } from "./components/SettingsPanel";
import { SetupWizardModal } from "./components/SetupWizardModal";
import { DEFAULT_TRANSFORM_CONFIG } from "./components/TransformPanel";
import { RightInspector } from "./components/ui/RightInspector";
import { WorkspaceTopBar } from "./components/ui/WorkspaceTopBar";
import { Viewport3D } from "./components/Viewport3D";
import {
  BUILTIN_GENERATION_PRESETS,
  sanitizeGenerationParams,
} from "./generation/presets";
import { adaptPresetToAsset, interpolateLookConfig } from "./lookdev/assetProfiler";
import {
  BUILTIN_LOOK_PRESETS,
  NEUTRAL_LOOK_CONFIG,
  cloneLookConfig,
  mergeLookConfig,
} from "./lookdev/presets";
import type { RenderMatchDriver } from "./lookdev/referenceMatch";
import type {
  AssetLookProfile,
  CompareMode,
  LookConfig,
  LookPresetRecord,
  PickedSurfaceSample,
  SurfaceKey,
} from "./lookdev/types";
import {
  MAX_QUALITY_DEFAULTS,
  type BootstrapPayload,
  type GenerationParams,
  type GenerationPresetRecord,
  type InspectorTab,
  type JobRecord,
  type ModelId,
  type RefineSubTab,
  type TransformConfig,
  type TransformGizmoMode,
} from "./types";

const INSPECTOR_WIDTH_STORAGE_KEY = "openmesh.inspectorWidth";
const DEFAULT_INSPECTOR_WIDTH = 376;

function loadStoredInspectorWidth(): number {
  try {
    const raw = window.localStorage.getItem(INSPECTOR_WIDTH_STORAGE_KEY);
    if (!raw) return DEFAULT_INSPECTOR_WIDTH;
    const parsed = Number(raw);
    if (Number.isFinite(parsed) && parsed >= 300 && parsed <= 540) return parsed;
  } catch {
    // ignore storage errors
  }
  return DEFAULT_INSPECTOR_WIDTH;
}

function cloneTransform(t: TransformConfig): TransformConfig {
  return {
    ...t,
    rotation_deg: [...t.rotation_deg] as [number, number, number],
    translation: [...t.translation] as [number, number, number],
    scale: [...t.scale] as [number, number, number],
  };
}

const TAB_META: Record<InspectorTab, { title: string; subtitle: string }> = {
  create: { title: "Create", subtitle: "Upload references and queue 3D jobs" },
  library: { title: "Library", subtitle: "Browse assets, collections, and versions" },
  refine: { title: "Refine", subtitle: "Appearance, orientation, and mesh cleanup" },
  export: { title: "Export", subtitle: "Download master and optimized GLB variants" },
  compute: { title: "Compute", subtitle: "GPU pool, usage guardrails, and telemetry" },
  settings: { title: "Settings", subtitle: "Accounts, local cache, and storage health" },
};

export const App: React.FC = () => {
  const [data, setData] = useState<BootstrapPayload | null>(null);
  const [selectedJobId, setSelectedJobId] = useState<string | null>(null);
  const [activeVariant, setActiveVariant] = useState<string>("master");
  const [setupOpen, setSetupOpen] = useState(false);

  // Unified Direction A Inspector State
  const [inspectorTab, setInspectorTab] = useState<InspectorTab>("create");
  const [refineSubTab, setRefineSubTab] = useState<RefineSubTab>("appearance");
  const [inspectorOpen, setInspectorOpen] = useState<boolean>(true);
  const [inspectorWidth, setInspectorWidth] = useState<number>(() => loadStoredInspectorWidth());

  const [toastError, setToastError] = useState<string | null>(null);
  const [didInitialBootstrap, setDidInitialBootstrap] = useState(false);

  // Look Development State + Undo/Redo + Surface Picking
  const [lookConfig, setLookConfig] = useState<LookConfig>(() => cloneLookConfig(NEUTRAL_LOOK_CONFIG));
  const [activePresetId, setActivePresetId] = useState<string | null>("neutral_studio");
  const [compareMode, setCompareMode] = useState<CompareMode>("off");
  const [customPresets, setCustomPresets] = useState<LookPresetRecord[]>([]);
  const [lookUndo, setLookUndo] = useState<LookConfig[]>([]);
  const [lookRedo, setLookRedo] = useState<LookConfig[]>([]);
  const [assetProfile, setAssetProfile] = useState<AssetLookProfile | null>(null);
  const [lookDevDriver, setLookDevDriver] = useState<RenderMatchDriver | null>(null);
  const [previewMaskSurface, setPreviewMaskSurface] = useState<SurfaceKey | null>(null);
  const [pickSurfaceActive, setPickSurfaceActive] = useState(false);
  const [lastPickedSurface, setLastPickedSurface] = useState<PickedSurfaceSample | null>(null);

  // Orientation & Transform State + Undo/Redo
  const [transformConfig, setTransformConfig] = useState<TransformConfig>(() =>
    cloneTransform(DEFAULT_TRANSFORM_CONFIG)
  );
  const [transformUndo, setTransformUndo] = useState<TransformConfig[]>([]);
  const [transformRedo, setTransformRedo] = useState<TransformConfig[]>([]);
  const [gizmoMode, setGizmoMode] = useState<TransformGizmoMode>("off");
  const [rawDimensions, setRawDimensions] = useState<[number, number, number] | null>(null);

  // Generation Presets & Create State
  const [genModel, setGenModel] = useState<ModelId>("pixal3d");
  const [genParams, setGenParams] = useState<GenerationParams>(() => ({ ...MAX_QUALITY_DEFAULTS }));
  const [genRandomSeed, setGenRandomSeed] = useState<boolean>(true);
  const [activeGenPresetId, setActiveGenPresetId] = useState<string | null>("maximum_quality");
  const [customGenPresets, setCustomGenPresets] = useState<GenerationPresetRecord[]>([]);

  const captureRenderRef = useRef<(() => void) | null>(null);
  const saveLookTimerRef = useRef<number | null>(null);
  const saveTransformTimerRef = useRef<number | null>(null);
  const hydratingJobLookRef = useRef<boolean>(false);
  const hydratingJobTransformRef = useRef<boolean>(false);

  const handleInspectorWidthChange = useCallback((next: number) => {
    const clamped = Math.max(300, Math.min(540, Math.round(next)));
    setInspectorWidth(clamped);
    try {
      window.localStorage.setItem(INSPECTOR_WIDTH_STORAGE_KEY, String(clamped));
    } catch {
      // ignore
    }
  }, []);

  const handleResetInspectorWidth = useCallback(() => {
    handleInspectorWidthChange(DEFAULT_INSPECTOR_WIDTH);
  }, [handleInspectorWidthChange]);

  const refresh = useCallback(async () => {
    try {
      const boot = await studioApi.bootstrap();
      setData(boot);
      setCustomPresets(
        (boot.custom_look_presets || []).map((p) => ({
          ...p,
          config: mergeLookConfig(p.config),
        }))
      );
      const loadedGenPresets = (boot.custom_generation_presets || []).map((gp) => ({
        ...gp,
        params: sanitizeGenerationParams(gp.params),
      }));
      setCustomGenPresets(loadedGenPresets);

      if (!didInitialBootstrap) {
        setDidInitialBootstrap(true);
        const hasCompleted = boot.jobs.some((j) => j.status === "COMPLETED");
        const hasActive = boot.jobs.some((j) =>
          ["PREPARING_MODELS", "RUNNING", "TRANSFERRING_GLB", "VALIDATING"].includes(j.status)
        );
        if (hasActive) {
          setInspectorTab("compute");
        } else if (hasCompleted) {
          setInspectorTab("refine");
        } else if (!boot.auth.google.authenticated || !boot.preparation.cache.birefnet_cached) {
          setInspectorTab("settings");
        } else {
          setInspectorTab("create");
        }

        const defId = boot.settings.default_generation_preset_id || "maximum_quality";
        const allGen = [...BUILTIN_GENERATION_PRESETS, ...loadedGenPresets];
        const foundDef =
          allGen.find((p) => p.id === defId) ||
          BUILTIN_GENERATION_PRESETS.find((p) => p.id === "maximum_quality")!;
        setActiveGenPresetId(foundDef.id);
        setGenParams(sanitizeGenerationParams(foundDef.params));
      }

      setSelectedJobId((prev) => {
        if (prev && boot.jobs.some((j) => j.id === prev)) return prev;
        const completed = boot.jobs.find((j) => j.status === "COMPLETED");
        return completed?.id ?? boot.jobs[0]?.id ?? null;
      });
    } catch (e) {
      setToastError(e instanceof Error ? e.message : String(e));
    }
  }, [didInitialBootstrap]);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  useEffect(() => {
    const es = new EventSource("/api/events");
    es.onmessage = (evt) => {
      try {
        const msg = JSON.parse(evt.data);
        if (msg.type === "snapshot") {
          setData((prev) =>
            prev
              ? {
                  ...prev,
                  runtime: msg.data.runtime ?? prev.runtime,
                  workers: msg.data.workers ?? prev.workers,
                  intermediate_cache: msg.data.intermediate_cache ?? prev.intermediate_cache,
                  settings: msg.data.settings ?? prev.settings,
                  preparation: msg.data.preparation?.cache
                    ? msg.data.preparation
                    : { ...prev.preparation, ...msg.data.preparation },
                }
              : prev
          );
        } else if (msg.type === "job_updated" && msg.data?.job) {
          const updatedJob: JobRecord = msg.data.job;
          setData((prev) => {
            if (!prev) return prev;
            const exists = prev.jobs.some((j) => j.id === updatedJob.id);
            const nextJobs = exists
              ? prev.jobs.map((j) => (j.id === updatedJob.id ? updatedJob : j))
              : [updatedJob, ...prev.jobs];
            return { ...prev, jobs: nextJobs };
          });
        }
      } catch {
        // ignore malformed SSE comment
      }
    };
    return () => es.close();
  }, []);

  const activeRunningJob = data
    ? data.jobs.find((j) => j.id === data.runtime.active_job_id) ||
      data.jobs.find((j) =>
        ["PREPARING_MODELS", "RUNNING", "TRANSFERRING_GLB", "VALIDATING"].includes(j.status)
      ) ||
      null
    : null;

  const selectedJob = data
    ? data.jobs.find((j) => j.id === selectedJobId) || activeRunningJob || null
    : null;

  // Hydrate saved LookDev & Transform states per selected job
  useEffect(() => {
    if (!selectedJob?.id) return;
    let cancelled = false;
    hydratingJobLookRef.current = true;
    hydratingJobTransformRef.current = true;
    setLookUndo([]);
    setLookRedo([]);
    setTransformUndo([]);
    setTransformRedo([]);
    setPreviewMaskSurface(null);
    setPickSurfaceActive(false);

    void studioApi
      .getJobLook(selectedJob.id)
      .then((res) => {
        if (cancelled) return;
        if (res.config) {
          setLookConfig(mergeLookConfig(res.config));
          setActivePresetId(res.preset_id ?? null);
        } else {
          setLookConfig(cloneLookConfig(NEUTRAL_LOOK_CONFIG));
          setActivePresetId("neutral_studio");
        }
      })
      .catch(() => {
        if (!cancelled) {
          setLookConfig(cloneLookConfig(NEUTRAL_LOOK_CONFIG));
          setActivePresetId("neutral_studio");
        }
      })
      .finally(() => {
        if (!cancelled) hydratingJobLookRef.current = false;
      });

    void studioApi
      .getJobTransform(selectedJob.id)
      .then((res) => {
        if (cancelled) return;
        if (res.raw_dimensions) setRawDimensions(res.raw_dimensions);
        if (res.config) {
          setTransformConfig(cloneTransform({ ...DEFAULT_TRANSFORM_CONFIG, ...res.config }));
        } else {
          setTransformConfig(cloneTransform(DEFAULT_TRANSFORM_CONFIG));
        }
      })
      .catch(() => {
        if (!cancelled) setTransformConfig(cloneTransform(DEFAULT_TRANSFORM_CONFIG));
      })
      .finally(() => {
        if (!cancelled) hydratingJobTransformRef.current = false;
      });

    return () => {
      cancelled = true;
    };
  }, [selectedJob?.id]);

  // Automatically return to master if active derivative was invalidated/removed
  useEffect(() => {
    if (!selectedJob || activeVariant === "master") return;
    if (!selectedJob.derivatives || !selectedJob.derivatives[activeVariant]) {
      setActiveVariant("master");
    }
  }, [selectedJob, activeVariant]);

  const persistJobLook = useCallback(
    (jobId: string | undefined, nextConfig: LookConfig, nextPresetId: string | null) => {
      if (!jobId || hydratingJobLookRef.current) return;
      if (saveLookTimerRef.current !== null) window.clearTimeout(saveLookTimerRef.current);
      saveLookTimerRef.current = window.setTimeout(() => {
        void studioApi
          .saveJobLook(jobId, { preset_id: nextPresetId, config: nextConfig })
          .then(() => refresh())
          .catch(() => {});
      }, 350);
    },
    [refresh]
  );

  const persistJobTransform = useCallback(
    (jobId: string | undefined, nextConfig: TransformConfig) => {
      if (!jobId || hydratingJobTransformRef.current) return;
      if (saveTransformTimerRef.current !== null) window.clearTimeout(saveTransformTimerRef.current);
      saveTransformTimerRef.current = window.setTimeout(() => {
        void studioApi
          .saveJobTransform(jobId, nextConfig)
          .then(() => refresh())
          .catch(() => {});
      }, 300);
    },
    [refresh]
  );

  const activePresetName = useMemo(() => {
    if (activePresetId === "reference_match") return "Reference Match";
    if (activePresetId) {
      const found =
        BUILTIN_LOOK_PRESETS.find((p) => p.id === activePresetId) ||
        customPresets.find((p) => p.id === activePresetId);
      if (found) return found.name;
    }
    return "Custom Look";
  }, [activePresetId, customPresets]);

  const handleChangeLook = useCallback(
    (next: LookConfig, presetId: string | null) => {
      setLookUndo((prev) => [...prev.slice(-24), cloneLookConfig(lookConfig)]);
      setLookRedo([]);
      setLookConfig(next);
      setActivePresetId(presetId);
      persistJobLook(selectedJob?.id, next, presetId);
    },
    [lookConfig, persistJobLook, selectedJob?.id]
  );

  const handleSelectPreset = useCallback(
    (preset: LookPresetRecord) => {
      const base = mergeLookConfig(preset.config);
      base.uiMode = lookConfig.uiMode || "simple";
      base.adaptivePreset = lookConfig.adaptivePreset;
      const adapted = base.adaptivePreset ? adaptPresetToAsset(base, assetProfile) : base;
      const strength = lookConfig.presetStrength ?? 1.0;
      const finalCfg =
        preset.id === "neutral_studio"
          ? adapted
          : interpolateLookConfig(NEUTRAL_LOOK_CONFIG, adapted, strength);
      setLookUndo((prev) => [...prev.slice(-24), cloneLookConfig(lookConfig)]);
      setLookRedo([]);
      setLookConfig(finalCfg);
      setActivePresetId(preset.id);
      persistJobLook(selectedJob?.id, finalCfg, preset.id);
    },
    [assetProfile, lookConfig, persistJobLook, selectedJob?.id]
  );

  const handleUndoLook = useCallback(() => {
    setLookUndo((prev) => {
      if (prev.length === 0) return prev;
      const previous = prev[prev.length - 1];
      setLookRedo((r) => [...r, cloneLookConfig(lookConfig)]);
      setLookConfig(previous);
      persistJobLook(selectedJob?.id, previous, null);
      return prev.slice(0, -1);
    });
  }, [lookConfig, persistJobLook, selectedJob?.id]);

  const handleRedoLook = useCallback(() => {
    setLookRedo((prev) => {
      if (prev.length === 0) return prev;
      const next = prev[prev.length - 1];
      setLookUndo((u) => [...u, cloneLookConfig(lookConfig)]);
      setLookConfig(next);
      persistJobLook(selectedJob?.id, next, null);
      return prev.slice(0, -1);
    });
  }, [lookConfig, persistJobLook, selectedJob?.id]);

  const handleResetLook = useCallback(() => {
    setLookUndo((prev) => [...prev.slice(-24), cloneLookConfig(lookConfig)]);
    setLookRedo([]);
    const neutral = cloneLookConfig(NEUTRAL_LOOK_CONFIG);
    neutral.uiMode = lookConfig.uiMode || "simple";
    setLookConfig(neutral);
    setActivePresetId("neutral_studio");
    setCompareMode("off");
    setPreviewMaskSurface(null);
    if (selectedJob?.id) {
      void studioApi.resetJobLook(selectedJob.id).then(() => refresh()).catch(() => {});
    }
  }, [lookConfig, refresh, selectedJob?.id]);

  const handlePickedSurface = useCallback(
    (sample: PickedSurfaceSample) => {
      setLastPickedSurface(sample);
      setPickSurfaceActive(false);
      const skey = sample.suggestedSurface;
      const next = cloneLookConfig(lookConfig);
      next.surfaceOverrides[skey] = {
        ...next.surfaceOverrides[skey],
        enabled: true,
        seedColor: sample.colorSrgb,
        seedRoughness: sample.roughness,
        seedMetalness: sample.metalness,
      };
      setPreviewMaskSurface(skey);
      handleChangeLook(next, null);
    },
    [handleChangeLook, lookConfig]
  );

  const handleCommitTransform = useCallback(
    (next: TransformConfig) => {
      setTransformUndo((prev) => [...prev.slice(-24), cloneTransform(transformConfig)]);
      setTransformRedo([]);
      const cloned = cloneTransform(next);
      setTransformConfig(cloned);
      persistJobTransform(selectedJob?.id, cloned);
    },
    [persistJobTransform, selectedJob?.id, transformConfig]
  );

  const handleUndoTransform = useCallback(() => {
    setTransformUndo((prev) => {
      if (prev.length === 0) return prev;
      const previous = prev[prev.length - 1];
      setTransformRedo((r) => [...r, cloneTransform(transformConfig)]);
      setTransformConfig(previous);
      persistJobTransform(selectedJob?.id, previous);
      return prev.slice(0, -1);
    });
  }, [persistJobTransform, selectedJob?.id, transformConfig]);

  const handleRedoTransform = useCallback(() => {
    setTransformRedo((prev) => {
      if (prev.length === 0) return prev;
      const next = prev[prev.length - 1];
      setTransformUndo((u) => [...u, cloneTransform(transformConfig)]);
      setTransformConfig(next);
      persistJobTransform(selectedJob?.id, next);
      return prev.slice(0, -1);
    });
  }, [persistJobTransform, selectedJob?.id, transformConfig]);

  const handleResetTransform = useCallback(() => {
    setTransformUndo((prev) => [...prev.slice(-24), cloneTransform(transformConfig)]);
    setTransformRedo([]);
    const ident = cloneTransform(DEFAULT_TRANSFORM_CONFIG);
    setTransformConfig(ident);
    setGizmoMode("off");
    if (selectedJob?.id) {
      void studioApi.resetJobTransform(selectedJob.id).then(() => refresh()).catch(() => {});
    }
  }, [refresh, selectedJob?.id, transformConfig]);

  const reloadCustomPresets = useCallback(async () => {
    try {
      const list = await studioApi.listLookPresets();
      setCustomPresets(list.map((p) => ({ ...p, config: mergeLookConfig(p.config) })));
    } catch (e) {
      setToastError(e instanceof Error ? e.message : String(e));
    }
  }, []);

  const reloadCustomGenPresets = useCallback(async () => {
    try {
      const list = await studioApi.listGenerationPresets();
      setCustomGenPresets(list.map((p) => ({ ...p, params: sanitizeGenerationParams(p.params) })));
    } catch (e) {
      setToastError(e instanceof Error ? e.message : String(e));
    }
  }, []);

  const handleSelectGenPreset = useCallback((preset: GenerationPresetRecord) => {
    setActiveGenPresetId(preset.id);
    setGenParams(sanitizeGenerationParams(preset.params));
  }, []);

  const handleSetDefaultGenPreset = useCallback(
    async (presetId: string | null) => {
      try {
        await studioApi.updateSettings({ default_generation_preset_id: presetId });
        await refresh();
      } catch (e) {
        setToastError(e instanceof Error ? e.message : String(e));
      }
    },
    [refresh]
  );

  const handleReuseJobSettings = useCallback((job: JobRecord) => {
    const raw = (job.params || {}) as Record<string, unknown>;
    const clean = sanitizeGenerationParams(raw);
    setGenModel(job.model);
    setGenParams(clean);
    if (typeof raw.seed === "number") {
      setGenRandomSeed(false);
    }
    setActiveGenPresetId(typeof raw._preset_id === "string" ? raw._preset_id : null);
    setInspectorTab("create");
    setInspectorOpen(true);
  }, []);

  const handleSelectTopTab = useCallback(
    (tab: InspectorTab) => {
      if (inspectorOpen && inspectorTab === tab) {
        setInspectorOpen(false);
      } else {
        setInspectorTab(tab);
        setInspectorOpen(true);
      }
    },
    [inspectorOpen, inspectorTab]
  );

  const openRefineSubTab = useCallback(
    (sub: RefineSubTab) => {
      if (inspectorOpen && inspectorTab === "refine" && refineSubTab === sub) {
        setInspectorOpen(false);
      } else {
        setInspectorTab("refine");
        setRefineSubTab(sub);
        setInspectorOpen(true);
      }
    },
    [inspectorOpen, inspectorTab, refineSubTab]
  );

  if (!data) {
    return (
      <div className="loading-screen">
        <span>Loading OpenMesh Studio…</span>
      </div>
    );
  }

  const workers = data.workers || [];
  const activeWorkersCount =
    workers.length > 0
      ? workers.filter((w) =>
          ["ALLOCATING", "BOOTSTRAPPING", "ACTIVE_IDLE", "ACTIVE_BUSY", "RECONNECTING"].includes(w.status)
        ).length
      : data.runtime.active_workers_count || 0;

  const handleRetryJob = async (job: JobRecord) => {
    try {
      const merged = { ...MAX_QUALITY_DEFAULTS, ...(job.params || {}) };
      await studioApi.enqueueJob(job.id, job.model, merged);
      await refresh();
    } catch (e) {
      setToastError(e instanceof Error ? e.message : String(e));
    }
  };

  const lookDevActive = inspectorOpen && inspectorTab === "refine" && refineSubTab === "appearance";
  const transformActive = inspectorOpen && inspectorTab === "refine" && refineSubTab === "transform";
  const meta = TAB_META[inspectorTab];

  return (
    <div className="studio-shell">
      <a href="#main-viewport" className="skip-link">
        Skip to 3D viewport
      </a>
      <WorkspaceTopBar
        activeTab={inspectorTab}
        inspectorOpen={inspectorOpen}
        selectedJob={selectedJob}
        activeRunningJob={activeRunningJob}
        activeVariant={activeVariant}
        runtime={data.runtime}
        activeWorkersCount={activeWorkersCount}
        onSelectTab={handleSelectTopTab}
        onToggleInspector={() => setInspectorOpen((v) => !v)}
        onSelectVariant={setActiveVariant}
      />

      {toastError && (
        <div className="top-toast-error" role="alert" aria-live="polite">
          <span>{toastError}</span>
          <button
            type="button"
            className="icon-btn-sm"
            onClick={() => setToastError(null)}
            aria-label="Dismiss error"
          >
            <X size={14} />
          </button>
        </div>
      )}

      <div className="workspace-stage">
        <Viewport3D
          job={selectedJob}
          activeVariant={activeVariant}
          lookConfig={lookConfig}
          activePresetName={activePresetName}
          compareMode={compareMode}
          lookDevOpen={lookDevActive}
          transformConfig={transformConfig}
          gizmoMode={transformActive ? gizmoMode : "off"}
          transformOpen={transformActive}
          previewMaskSurface={lookDevActive ? previewMaskSurface : null}
          pickSurfaceActive={lookDevActive && pickSurfaceActive}
          onToggleLookDev={() => openRefineSubTab("appearance")}
          onToggleTransform={() => openRefineSubTab("transform")}
          onCompareModeChange={setCompareMode}
          onChangeTransparencyMode={(mode) =>
            handleChangeLook(
              {
                ...lookConfig,
                materialRefinement: { ...lookConfig.materialRefinement, transparencyMode: mode },
              },
              null
            )
          }
          onCommitTransform={handleCommitTransform}
          onRawBoundsLoaded={setRawDimensions}
          onPickedSurface={handlePickedSurface}
          onAssetProfiled={setAssetProfile}
          onRegisterLookDevDriver={setLookDevDriver}
          onRegisterCaptureRender={(fn) => {
            captureRenderRef.current = fn;
          }}
          onOpenCreate={() => {
            setInspectorTab("create");
            setInspectorOpen(true);
          }}
          onSelectVariant={setActiveVariant}
          onRefresh={refresh}
          onError={setToastError}
        />

        <RightInspector
          open={inspectorOpen}
          activeTab={inspectorTab}
          width={inspectorWidth}
          onChangeWidth={handleInspectorWidthChange}
          onResetWidth={handleResetInspectorWidth}
          onClose={() => setInspectorOpen(false)}
          title={meta.title}
          subtitle={meta.subtitle}
        >
          {inspectorTab === "create" && (
            <CreateAndQueuePanel
              open
              embedded
              onClose={() => setInspectorOpen(false)}
              jobs={data.jobs}
              runtime={data.runtime}
              collections={data.collections || []}
              exportPresets={data.export_presets}
              activeReviewJob={selectedJob}
              model={genModel}
              params={genParams}
              randomSeed={genRandomSeed}
              activeGenPresetId={activeGenPresetId}
              customGenPresets={customGenPresets}
              defaultGenPresetId={data.settings.default_generation_preset_id ?? null}
              onChangeModel={setGenModel}
              onChangeParams={setGenParams}
              onChangeRandomSeed={setGenRandomSeed}
              onSelectGenPreset={handleSelectGenPreset}
              onPresetsChanged={reloadCustomGenPresets}
              onSetDefaultGenPreset={handleSetDefaultGenPreset}
              onSelectJob={(id) => {
                setSelectedJobId(id);
                setActiveVariant("master");
              }}
              onRefresh={refresh}
              onError={setToastError}
            />
          )}

          {inspectorTab === "library" && (
            <AssetLibraryDrawer
              open
              embedded
              onClose={() => setInspectorOpen(false)}
              jobs={data.jobs}
              collections={data.collections || []}
              selectedJobId={selectedJob?.id ?? null}
              onSelectJob={(id) => {
                setSelectedJobId(id);
                setActiveVariant("master");
              }}
              onSelectVariant={setActiveVariant}
              onReuseJobSettings={handleReuseJobSettings}
              onRefresh={refresh}
              onError={setToastError}
            />
          )}

          {inspectorTab === "refine" && (
            <RefinePanel
              subTab={refineSubTab}
              onChangeSubTab={setRefineSubTab}
              job={selectedJob}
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
              canUndoLook={lookUndo.length > 0}
              canRedoLook={lookRedo.length > 0}
              onTogglePickSurface={setPickSurfaceActive}
              onPreviewMaskSurface={setPreviewMaskSurface}
              onCompareModeChange={setCompareMode}
              onChangeLook={handleChangeLook}
              onSelectPreset={handleSelectPreset}
              onUndoLook={handleUndoLook}
              onRedoLook={handleRedoLook}
              onResetLook={handleResetLook}
              onCustomPresetsChanged={reloadCustomPresets}
              onCaptureRender={() => captureRenderRef.current?.()}
              transformConfig={transformConfig}
              rawDimensions={rawDimensions}
              gizmoMode={gizmoMode}
              canUndoTransform={transformUndo.length > 0}
              canRedoTransform={transformRedo.length > 0}
              onChangeGizmoMode={setGizmoMode}
              onCommitTransform={handleCommitTransform}
              onUndoTransform={handleUndoTransform}
              onRedoTransform={handleRedoTransform}
              onResetTransform={handleResetTransform}
              onSelectVariant={setActiveVariant}
              onOpenLibrary={() => setInspectorTab("library")}
              onRefresh={refresh}
              onError={setToastError}
            />
          )}

          {inspectorTab === "export" && (
            <ExportPanel
              job={selectedJob}
              activeVariant={activeVariant}
              exportPresets={data.export_presets}
              simplificationBackends={data.simplification_backends}
              defaultBackend={data.default_simplification_backend}
              defaultTargetError={data.default_meshopt_target_error}
              onSelectVariant={setActiveVariant}
              onOpenLibrary={() => setInspectorTab("library")}
              onRefresh={refresh}
              onError={setToastError}
            />
          )}

          {inspectorTab === "compute" && (
            <ComputePanel
              runtime={data.runtime}
              workers={workers}
              settings={data.settings}
              googleAuthenticated={data.auth.google.authenticated}
              selectedJob={selectedJob}
              activeRunningJob={activeRunningJob}
              jobs={data.jobs}
              intermediateCache={data.intermediate_cache}
              onOpenSettings={() => setInspectorTab("settings")}
              onRetryJob={(j) => void handleRetryJob(j)}
              onRefresh={refresh}
              onError={setToastError}
            />
          )}

          {inspectorTab === "settings" && (
            <SettingsPanel
              google={data.auth.google}
              hfConfigured={data.auth.hf_token_configured}
              preparation={data.preparation}
              settings={data.settings}
              comfyVersion={`${data.comfyui.version_tag} (${data.comfyui.commit_sha.slice(0, 8)})`}
              intermediateCache={data.intermediate_cache}
              generationPresets={[...BUILTIN_GENERATION_PRESETS, ...customGenPresets]}
              onRefresh={refresh}
              onError={setToastError}
            />
          )}
        </RightInspector>
      </div>

      <SetupWizardModal
        open={setupOpen}
        onClose={() => setSetupOpen(false)}
        google={data.auth.google}
        hfConfigured={data.auth.hf_token_configured}
        preparation={data.preparation}
        settings={data.settings}
        comfyVersion={`${data.comfyui.version_tag} (${data.comfyui.commit_sha.slice(0, 8)})`}
        onRefresh={refresh}
      />
    </div>
  );
};
