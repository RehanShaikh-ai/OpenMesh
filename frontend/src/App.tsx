import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { X } from "lucide-react";
import { studioApi } from "./api";
import { AssetLibraryDrawer } from "./components/AssetLibraryDrawer";
import { CreateAndQueuePanel } from "./components/CreateAndQueuePanel";
import { LookDevPanel } from "./components/LookDevPanel";
import { ProgressAndDiagnostics } from "./components/ProgressAndDiagnostics";
import { RuntimeHeader } from "./components/RuntimeHeader";
import { SetupWizardModal } from "./components/SetupWizardModal";
import { DEFAULT_TRANSFORM_CONFIG, TransformPanel } from "./components/TransformPanel";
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
  type JobRecord,
  type ModelId,
  type TransformConfig,
  type TransformGizmoMode,
} from "./types";

function cloneTransform(t: TransformConfig): TransformConfig {
  return {
    ...t,
    rotation_deg: [...t.rotation_deg] as [number, number, number],
    translation: [...t.translation] as [number, number, number],
    scale: [...t.scale] as [number, number, number],
  };
}

export const App: React.FC = () => {
  const [data, setData] = useState<BootstrapPayload | null>(null);
  const [selectedJobId, setSelectedJobId] = useState<string | null>(null);
  const [activeVariant, setActiveVariant] = useState<string>("master");
  const [setupOpen, setSetupOpen] = useState(false);
  const [createOpen, setCreateOpen] = useState(false);
  const [lookDevOpen, setLookDevOpen] = useState(false);
  const [transformOpen, setTransformOpen] = useState(false);
  const [historyOpen, setHistoryOpen] = useState(false);
  const [diagnosticsOpen, setDiagnosticsOpen] = useState(false);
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

  // Generation Presets & Create State (strictly separate from LookDev)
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
        if (!boot.auth.google.authenticated || !boot.preparation.cache.birefnet_cached) {
          setSetupOpen(true);
        }
        const hasCompletedOrActive = boot.jobs.some((j) =>
          ["COMPLETED", "PREPARING_MODELS", "RUNNING", "TRANSFERRING_GLB", "VALIDATING"].includes(
            j.status
          )
        );
        if (!hasCompletedOrActive) {
          setCreateOpen(true);
        }

        // Apply preferred default generation preset from studio settings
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
    setCreateOpen(true);
    setHistoryOpen(false);
  }, []);

  if (!data) {
    return (
      <div className="loading-screen">
        <span>Loading OpenMesh Studio…</span>
      </div>
    );
  }

  const handleRetryJob = async (job: JobRecord) => {
    try {
      const merged = { ...MAX_QUALITY_DEFAULTS, ...(job.params || {}) };
      await studioApi.enqueueJob(job.id, job.model, merged);
      await refresh();
    } catch (e) {
      setToastError(e instanceof Error ? e.message : String(e));
    }
  };

  const openRightDrawer = (which: "lookdev" | "transform" | "history") => {
    if (which === "lookdev") {
      setLookDevOpen((v) => {
        const next = !v;
        if (next) {
          setTransformOpen(false);
          setHistoryOpen(false);
        }
        return next;
      });
    } else if (which === "transform") {
      setTransformOpen((v) => {
        const next = !v;
        if (next) {
          setLookDevOpen(false);
          setHistoryOpen(false);
        }
        return next;
      });
    } else {
      setHistoryOpen((v) => {
        const next = !v;
        if (next) {
          setLookDevOpen(false);
          setTransformOpen(false);
        }
        return next;
      });
    }
  };

  return (
    <div className="studio-shell">
      <RuntimeHeader
        runtime={data.runtime}
        workers={data.workers || []}
        intermediateCache={data.intermediate_cache}
        settings={data.settings}
        googleAuthenticated={data.auth.google.authenticated}
        selectedJob={selectedJob}
        activeRunningJob={activeRunningJob}
        activeVariant={activeVariant}
        exportPresets={data.export_presets}
        simplificationBackends={data.simplification_backends}
        defaultSimplificationBackend={data.default_simplification_backend}
        defaultMeshoptTargetError={data.default_meshopt_target_error}
        createOpen={createOpen}
        lookDevOpen={lookDevOpen}
        historyOpen={historyOpen}
        diagnosticsOpen={diagnosticsOpen}
        onToggleCreate={() => setCreateOpen((v) => !v)}
        onToggleLookDev={() => openRightDrawer("lookdev")}
        onToggleHistory={() => openRightDrawer("history")}
        onToggleDiagnostics={() => setDiagnosticsOpen((v) => !v)}
        onSelectVariant={setActiveVariant}
        onOpenSetup={() => setSetupOpen(true)}
        onRefresh={refresh}
        onError={setToastError}
      />

      {toastError && (
        <div className="top-toast-error" role="alert">
          <span>{toastError}</span>
          <button
            type="button"
            className="icon-btn-xs"
            onClick={() => setToastError(null)}
            aria-label="Dismiss error"
          >
            <X size={13} />
          </button>
        </div>
      )}

      <div className="viewport-stage-shell">
        <Viewport3D
          job={selectedJob}
          activeVariant={activeVariant}
          lookConfig={lookConfig}
          activePresetName={activePresetName}
          compareMode={compareMode}
          lookDevOpen={lookDevOpen}
          transformConfig={transformConfig}
          gizmoMode={transformOpen ? gizmoMode : "off"}
          transformOpen={transformOpen}
          previewMaskSurface={lookDevOpen ? previewMaskSurface : null}
          pickSurfaceActive={lookDevOpen && pickSurfaceActive}
          onToggleLookDev={() => openRightDrawer("lookdev")}
          onToggleTransform={() => openRightDrawer("transform")}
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
          onOpenCreate={() => setCreateOpen(true)}
          onSelectVariant={setActiveVariant}
          onRefresh={refresh}
          onError={setToastError}
        />

        <CreateAndQueuePanel
          open={createOpen}
          onClose={() => setCreateOpen(false)}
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

        <LookDevPanel
          open={lookDevOpen}
          onClose={() => setLookDevOpen(false)}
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
          canUndo={lookUndo.length > 0}
          canRedo={lookRedo.length > 0}
          onTogglePickSurface={setPickSurfaceActive}
          onPreviewMaskSurface={setPreviewMaskSurface}
          onCompareModeChange={setCompareMode}
          onChangeLook={handleChangeLook}
          onSelectPreset={handleSelectPreset}
          onUndo={handleUndoLook}
          onRedo={handleRedoLook}
          onResetLook={handleResetLook}
          onCustomPresetsChanged={reloadCustomPresets}
          onSelectVariant={setActiveVariant}
          onRefresh={refresh}
          onCaptureRender={() => captureRenderRef.current?.()}
          onError={setToastError}
        />

        <TransformPanel
          open={transformOpen}
          onClose={() => setTransformOpen(false)}
          job={selectedJob}
          transformConfig={transformConfig}
          rawDimensions={rawDimensions}
          gizmoMode={gizmoMode}
          canUndo={transformUndo.length > 0}
          canRedo={transformRedo.length > 0}
          onChangeGizmoMode={setGizmoMode}
          onCommitTransform={handleCommitTransform}
          onUndo={handleUndoTransform}
          onRedo={handleRedoTransform}
          onReset={handleResetTransform}
          onError={setToastError}
        />

        <AssetLibraryDrawer
          open={historyOpen}
          onClose={() => setHistoryOpen(false)}
          jobs={data.jobs}
          collections={data.collections || []}
          selectedJobId={selectedJob?.id ?? null}
          onSelectJob={setSelectedJobId}
          onSelectVariant={setActiveVariant}
          onReuseJobSettings={handleReuseJobSettings}
          onRefresh={refresh}
          onError={setToastError}
        />

        <ProgressAndDiagnostics
          open={diagnosticsOpen}
          onClose={() => setDiagnosticsOpen(false)}
          job={activeRunningJob || selectedJob}
          jobs={data.jobs}
          runtime={data.runtime}
          workers={data.workers || []}
          intermediateCache={data.intermediate_cache}
          settings={data.settings}
          onRetryJob={(j) => void handleRetryJob(j)}
          onRefresh={refresh}
        />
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
