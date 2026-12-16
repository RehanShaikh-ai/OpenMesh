import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { studioApi } from "./api";
import { AssetLibraryDrawer } from "./components/AssetLibraryDrawer";
import { ComputePanel } from "./components/ComputePanel";
import { CreateAndQueuePanel } from "./components/CreateAndQueuePanel";
import { ExportPanel } from "./components/ExportPanel";
import { RefinePanel } from "./components/RefinePanel";
import { SettingsPanel } from "./components/SettingsPanel";
import { SetupWizardModal } from "./components/SetupWizardModal";
import { DEFAULT_TRANSFORM_CONFIG } from "./components/TransformPanel";
import { DiagnosticsConsole } from "./components/ui/DiagnosticsConsole";
import { ExportDialog } from "./components/ui/ExportDialog";
import { LeftWorkbench } from "./components/ui/LeftWorkbench";
import { NotificationStack, type StudioNotice } from "./components/ui/NotificationStack";
import { RightInspector } from "./components/ui/RightInspector";
import { WorkspaceOverlay } from "./components/ui/WorkspaceOverlay";
import { WorkspaceTopBar, type TopNavId } from "./components/ui/WorkspaceTopBar";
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
  type RefineSubTab,
  type TransformConfig,
  type TransformGizmoMode,
} from "./types";

const LEFT_WIDTH_KEY = "openmesh.leftWorkbenchWidth";
const RIGHT_WIDTH_KEY = "openmesh.rightInspectorWidth";
const CONSOLE_HEIGHT_KEY = "openmesh.consoleHeight";

const DEFAULT_LEFT_WIDTH = 352;
const DEFAULT_RIGHT_WIDTH = 384;
const DEFAULT_CONSOLE_HEIGHT = 240;

function loadStoredNum(key: string, fallback: number, min: number, max: number): number {
  try {
    const raw = window.localStorage.getItem(key);
    if (!raw) return fallback;
    const parsed = Number(raw);
    if (Number.isFinite(parsed) && parsed >= min && parsed <= max) return parsed;
  } catch {
    // ignore storage errors
  }
  return fallback;
}

function storeNum(key: string, val: number): void {
  try {
    window.localStorage.setItem(key, String(val));
  } catch {
    // ignore storage errors
  }
}

function cloneTransform(t: TransformConfig): TransformConfig {
  return {
    ...t,
    rotation_deg: [...t.rotation_deg] as [number, number, number],
    translation: [...t.translation] as [number, number, number],
    scale: [...t.scale] as [number, number, number],
  };
}

export type SaveStatus = "idle" | "saving" | "saved" | "error";

export const App: React.FC = () => {
  const [data, setData] = useState<BootstrapPayload | null>(null);
  const [selectedJobId, setSelectedJobId] = useState<string | null>(null);
  const [activeVariant, setActiveVariant] = useState<string>("master");
  const [setupOpen, setSetupOpen] = useState(false);

  // Multi-Zone Spatial Architecture State
  const [leftCreateOpen, setLeftCreateOpen] = useState<boolean>(() =>
    typeof window !== "undefined" ? window.innerWidth > 1180 : true
  );
  const [rightRefineOpen, setRightRefineOpen] = useState<boolean>(() =>
    typeof window !== "undefined" ? window.innerWidth > 960 : true
  );
  const [leftWidth, setLeftWidth] = useState<number>(() =>
    loadStoredNum(LEFT_WIDTH_KEY, DEFAULT_LEFT_WIDTH, 300, 480)
  );
  const [rightWidth, setRightWidth] = useState<number>(() =>
    loadStoredNum(RIGHT_WIDTH_KEY, DEFAULT_RIGHT_WIDTH, 320, 520)
  );
  const [activeWorkspace, setActiveWorkspace] = useState<"stage" | "library" | "compute" | "settings">("stage");
  const [exportOpen, setExportOpen] = useState(false);
  const [consoleOpen, setConsoleOpen] = useState(false);
  const [consoleHeight, setConsoleHeight] = useState<number>(() =>
    loadStoredNum(CONSOLE_HEIGHT_KEY, DEFAULT_CONSOLE_HEIGHT, 160, 480)
  );
  const [refineSubTab, setRefineSubTab] = useState<RefineSubTab>("appearance");

  const [notices, setNotices] = useState<StudioNotice[]>([]);
  const [saveStatus, setSaveStatus] = useState<SaveStatus>("idle");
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
  const [poolStopPending, setPoolStopPending] = useState(false);
  const saveLookTimerRef = useRef<number | null>(null);
  const saveTransformTimerRef = useRef<number | null>(null);
  const hydratingJobLookRef = useRef<boolean>(false);
  const hydratingJobTransformRef = useRef<boolean>(false);

  const pushNotice = useCallback(
    (message: string, tone: StudioNotice["tone"] = "error", actionLabel?: string, onAction?: () => void) => {
      const id = `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
      setNotices((prev) => [...prev.slice(-2), { id, tone, message, actionLabel, onAction }]);
      if (tone === "info") {
        window.setTimeout(() => {
          setNotices((prev) => prev.filter((n) => n.id !== id));
        }, 4000);
      }
    },
    []
  );

  const setToastError = useCallback(
    (msg: string | null) => {
      if (!msg) return;
      pushNotice(msg, "error");
    },
    [pushNotice]
  );

  const handleLeftWidthChange = useCallback((next: number) => {
    const clamped = Math.max(300, Math.min(480, Math.round(next)));
    setLeftWidth(clamped);
    storeNum(LEFT_WIDTH_KEY, clamped);
  }, []);

  const handleRightWidthChange = useCallback((next: number) => {
    const clamped = Math.max(320, Math.min(520, Math.round(next)));
    setRightWidth(clamped);
    storeNum(RIGHT_WIDTH_KEY, clamped);
  }, []);

  const handleConsoleHeightChange = useCallback((next: number) => {
    const clamped = Math.max(160, Math.min(480, Math.round(next)));
    setConsoleHeight(clamped);
    storeNum(CONSOLE_HEIGHT_KEY, clamped);
  }, []);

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
        const isDesktopWide = typeof window !== "undefined" ? window.innerWidth > 1180 : true;
        const isDesktop = typeof window !== "undefined" ? window.innerWidth > 960 : true;
        const hasCompleted = boot.jobs.some((j) => j.status === "COMPLETED");
        const hasActive = boot.jobs.some((j) =>
          ["PREPARING_MODELS", "RUNNING", "TRANSFERRING_GLB", "VALIDATING"].includes(j.status)
        );
        if (!boot.auth.google.authenticated || !boot.preparation.cache.birefnet_cached) {
          setActiveWorkspace("settings");
        } else if (hasActive) {
          setConsoleOpen(true);
          setLeftCreateOpen(isDesktopWide);
          setRightRefineOpen(false);
        } else if (hasCompleted) {
          setRightRefineOpen(isDesktop);
          setLeftCreateOpen(isDesktopWide);
        } else {
          setLeftCreateOpen(isDesktop);
          setRightRefineOpen(false);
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
  }, [didInitialBootstrap, setToastError]);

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
        // ignore malformed SSE heartbeat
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
    setSaveStatus("idle");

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
      setSaveStatus("saving");
      saveLookTimerRef.current = window.setTimeout(() => {
        void studioApi
          .saveJobLook(jobId, { preset_id: nextPresetId, config: nextConfig })
          .then(() => {
            setSaveStatus("saved");
            return refresh();
          })
          .catch((e) => {
            setSaveStatus("error");
            pushNotice(
              e instanceof Error ? `Appearance save failed: ${e.message}` : "Appearance save failed",
              "error",
              "Retry Save",
              () => persistJobLook(jobId, nextConfig, nextPresetId)
            );
          });
      }, 350);
    },
    [pushNotice, refresh]
  );

  const persistJobTransform = useCallback(
    (jobId: string | undefined, nextConfig: TransformConfig) => {
      if (!jobId || hydratingJobTransformRef.current) return;
      if (saveTransformTimerRef.current !== null) window.clearTimeout(saveTransformTimerRef.current);
      setSaveStatus("saving");
      saveTransformTimerRef.current = window.setTimeout(() => {
        void studioApi
          .saveJobTransform(jobId, nextConfig)
          .then(() => {
            setSaveStatus("saved");
            return refresh();
          })
          .catch((e) => {
            setSaveStatus("error");
            pushNotice(
              e instanceof Error ? `Orientation save failed: ${e.message}` : "Orientation save failed",
              "error",
              "Retry Save",
              () => persistJobTransform(jobId, nextConfig)
            );
          });
      }, 300);
    },
    [pushNotice, refresh]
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
      setSaveStatus("saving");
      void studioApi
        .resetJobLook(selectedJob.id)
        .then(() => {
          setSaveStatus("saved");
          return refresh();
        })
        .catch((e) => {
          setSaveStatus("error");
          setToastError(e instanceof Error ? e.message : "Failed to reset appearance");
        });
    }
  }, [lookConfig, refresh, selectedJob?.id, setToastError]);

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
      setSaveStatus("saving");
      void studioApi
        .resetJobTransform(selectedJob.id)
        .then(() => {
          setSaveStatus("saved");
          return refresh();
        })
        .catch((e) => {
          setSaveStatus("error");
          setToastError(e instanceof Error ? e.message : "Failed to reset orientation");
        });
    }
  }, [refresh, selectedJob?.id, setToastError, transformConfig]);

  const reloadCustomPresets = useCallback(async () => {
    try {
      const list = await studioApi.listLookPresets();
      setCustomPresets(list.map((p) => ({ ...p, config: mergeLookConfig(p.config) })));
    } catch (e) {
      setToastError(e instanceof Error ? e.message : String(e));
    }
  }, [setToastError]);

  const reloadCustomGenPresets = useCallback(async () => {
    try {
      const list = await studioApi.listGenerationPresets();
      setCustomGenPresets(list.map((p) => ({ ...p, params: sanitizeGenerationParams(p.params) })));
    } catch (e) {
      setToastError(e instanceof Error ? e.message : String(e));
    }
  }, [setToastError]);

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
    [refresh, setToastError]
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
    setActiveWorkspace("stage");
    setExportOpen(false);
    setLeftCreateOpen(true);
  }, []);

  const toggleRightRefine = useCallback(() => {
    const narrow = typeof window !== "undefined" && window.innerWidth <= 960;
    setActiveWorkspace("stage");
    setExportOpen(false);
    setRightRefineOpen((prev) => {
      const next = !prev;
      if (narrow && next) setLeftCreateOpen(false);
      return next;
    });
  }, []);

  const handleSelectNav = useCallback((nav: TopNavId) => {
    const narrow = typeof window !== "undefined" && window.innerWidth <= 960;
    if (nav === "create") {
      setActiveWorkspace("stage");
      setExportOpen(false);
      setLeftCreateOpen((prev) => {
        const next = !prev;
        if (narrow && next) setRightRefineOpen(false);
        return next;
      });
    } else if (nav === "export") {
      setExportOpen((v) => !v);
    } else {
      setExportOpen(false);
      setActiveWorkspace((prev) => (prev === nav ? "stage" : nav));
    }
  }, []);

  // Keep desktop left/right panel widths balanced so the 3D viewport never collapses
  useEffect(() => {
    const onResize = () => {
      if (window.innerWidth <= 960) return;
      const minStage = 280;
      const maxCombined = Math.max(620, window.innerWidth - minStage);
      if (leftCreateOpen && rightRefineOpen && leftWidth + rightWidth > maxCombined) {
        const ratio = maxCombined / (leftWidth + rightWidth);
        setLeftWidth(Math.max(300, Math.floor(leftWidth * ratio)));
        setRightWidth(Math.max(320, Math.floor(rightWidth * ratio)));
      }
    };
    window.addEventListener("resize", onResize);
    return () => window.removeEventListener("resize", onResize);
  }, [leftCreateOpen, rightRefineOpen, leftWidth, rightWidth]);

  const openRefineSubTab = useCallback(
    (sub: RefineSubTab) => {
      setActiveWorkspace("stage");
      setExportOpen(false);
      if (rightRefineOpen && refineSubTab === sub) {
        setRightRefineOpen(false);
      } else {
        setRefineSubTab(sub);
        setRightRefineOpen(true);
      }
    },
    [rightRefineOpen, refineSubTab]
  );

  // Global Studio Keyboard Shortcuts (guarded against form inputs)
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      const inInput =
        target &&
        (target.tagName === "INPUT" ||
          target.tagName === "TEXTAREA" ||
          target.tagName === "SELECT" ||
          target.isContentEditable);

      if (e.key === "Escape") {
        if (pickSurfaceActive) {
          setPickSurfaceActive(false);
          return;
        }
        if (exportOpen) {
          setExportOpen(false);
          return;
        }
        if (activeWorkspace !== "stage") {
          setActiveWorkspace("stage");
          return;
        }
      }

      if (inInput) return;

      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") {
        if (rightRefineOpen && refineSubTab === "appearance") {
          e.preventDefault();
          if (e.shiftKey) handleRedoLook();
          else handleUndoLook();
          return;
        }
        if (rightRefineOpen && refineSubTab === "transform") {
          e.preventDefault();
          if (e.shiftKey) handleRedoTransform();
          else handleUndoTransform();
          return;
        }
      }

      if (e.metaKey || e.ctrlKey || e.altKey) return;

      switch (e.key) {
        case "1":
          e.preventDefault();
          handleSelectNav("create");
          break;
        case "2":
          e.preventDefault();
          toggleRightRefine();
          break;
        case "3":
          e.preventDefault();
          handleSelectNav("library");
          break;
        case "4":
          e.preventDefault();
          handleSelectNav("export");
          break;
        case "5":
          e.preventDefault();
          handleSelectNav("compute");
          break;
        case "6":
          e.preventDefault();
          handleSelectNav("settings");
          break;
        case "`":
          e.preventDefault();
          setConsoleOpen((v) => !v);
          break;
        case "w":
        case "W":
          if (rightRefineOpen && refineSubTab === "transform") {
            setGizmoMode((m) => (m === "translate" ? "off" : "translate"));
          }
          break;
        case "e":
        case "E":
          if (rightRefineOpen && refineSubTab === "transform") {
            setGizmoMode((m) => (m === "rotate" ? "off" : "rotate"));
          }
          break;
        case "r":
        case "R":
          if (rightRefineOpen && refineSubTab === "transform") {
            setGizmoMode((m) => (m === "scale" ? "off" : "scale"));
          }
          break;
      }
    };

    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [
    activeWorkspace,
    exportOpen,
    handleRedoLook,
    handleRedoTransform,
    handleSelectNav,
    handleUndoLook,
    handleUndoTransform,
    pickSurfaceActive,
    refineSubTab,
    rightRefineOpen,
    toggleRightRefine,
  ]);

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

  const lookDevActive = activeWorkspace === "stage" && rightRefineOpen && refineSubTab === "appearance";
  const transformActive = activeWorkspace === "stage" && rightRefineOpen && refineSubTab === "transform";

  return (
    <div className="studio-shell">
      <a href="#main-viewport" className="skip-link">
        Skip to 3D viewport
      </a>

      <WorkspaceTopBar
        leftCreateOpen={leftCreateOpen}
        activeWorkspace={activeWorkspace}
        exportOpen={exportOpen}
        selectedJob={selectedJob}
        activeRunningJob={activeRunningJob}
        activeVariant={activeVariant}
        runtime={data.runtime}
        poolStopPending={poolStopPending}
        activeWorkersCount={activeWorkersCount}
        onSelectNav={handleSelectNav}
        onSelectVariant={setActiveVariant}
      />

      <NotificationStack
        notices={notices}
        onDismiss={(id) => setNotices((prev) => prev.filter((n) => n.id !== id))}
      />

      <div className="workspace-main-area">
        <div className="workspace-stage">
          <LeftWorkbench
            open={leftCreateOpen && activeWorkspace === "stage"}
            width={leftWidth}
            onChangeWidth={handleLeftWidthChange}
            onResetWidth={() => handleLeftWidthChange(DEFAULT_LEFT_WIDTH)}
            onClose={() => setLeftCreateOpen(false)}
            title="Create"
            subtitle="Reference & queue"
          >
            <CreateAndQueuePanel
              open
              embedded
              onClose={() => setLeftCreateOpen(false)}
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
              onOpenCompute={() => setActiveWorkspace("compute")}
              onRefresh={refresh}
              onError={setToastError}
            />
          </LeftWorkbench>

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
            onOpenMeshCleanup={() => openRefineSubTab("mesh")}
            refineOpen={rightRefineOpen && activeWorkspace === "stage"}
            onToggleRefine={toggleRightRefine}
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
              setActiveWorkspace("stage");
              setLeftCreateOpen(true);
            }}
            onSelectVariant={setActiveVariant}
            onRefresh={refresh}
            onError={setToastError}
          />

          <RightInspector
            open={rightRefineOpen && activeWorkspace === "stage"}
            width={rightWidth}
            onChangeWidth={handleRightWidthChange}
            onResetWidth={() => handleRightWidthChange(DEFAULT_RIGHT_WIDTH)}
            onClose={() => setRightRefineOpen(false)}
            title="Refine"
            subtitle={saveStatus === "saving" ? "Saving…" : saveStatus === "saved" ? "Saved" : saveStatus === "error" ? "Save failed" : "Look, orientation & mesh"}
          >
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
              onOpenLibrary={() => setActiveWorkspace("library")}
              onRefresh={refresh}
              onError={setToastError}
            />
          </RightInspector>

          {/* Dedicated Stage-Preserving Workspaces (Viewport3D remains mounted underneath) */}
          <WorkspaceOverlay
            open={activeWorkspace === "library"}
            title="Library"
            subtitle="Generated 3D assets, collections, and derivatives"
            onClose={() => setActiveWorkspace("stage")}
          >
            <AssetLibraryDrawer
              open={activeWorkspace === "library"}
              embedded
              galleryMode
              onClose={() => setActiveWorkspace("stage")}
              jobs={data.jobs}
              collections={data.collections || []}
              selectedJobId={selectedJob?.id ?? null}
              onSelectJob={(id) => {
                setSelectedJobId(id);
                setActiveVariant("master");
                setActiveWorkspace("stage");
              }}
              onSelectVariant={setActiveVariant}
              onReuseJobSettings={handleReuseJobSettings}
              onOpenExport={(id) => {
                setSelectedJobId(id);
                setActiveVariant("master");
                setActiveWorkspace("stage");
                setExportOpen(true);
              }}
              onRefresh={refresh}
              onError={setToastError}
            />
          </WorkspaceOverlay>

          <WorkspaceOverlay
            open={activeWorkspace === "compute"}
            title="Compute"
            subtitle="Colab GPU runtime, worker pool, and CU budget guardrails"
            onClose={() => setActiveWorkspace("stage")}
          >
            <ComputePanel
              runtime={data.runtime}
              workers={workers}
              settings={data.settings}
              googleAuthenticated={data.auth.google.authenticated}
              selectedJob={selectedJob}
              activeRunningJob={activeRunningJob}
              jobs={data.jobs}
              intermediateCache={data.intermediate_cache}
              stoppingAll={poolStopPending}
              onStoppingAllChange={setPoolStopPending}
              onOpenSettings={() => setActiveWorkspace("settings")}
              onRetryJob={(j) => void handleRetryJob(j)}
              onRefresh={refresh}
              onError={setToastError}
            />
          </WorkspaceOverlay>

          <WorkspaceOverlay
            open={activeWorkspace === "settings"}
            title="Settings"
            subtitle="Accounts, studio setup, local cache, and storage health"
            onClose={() => setActiveWorkspace("stage")}
          >
            <SettingsPanel
              google={data.auth.google}
              hfConfigured={data.auth.hf_token_configured}
              preparation={data.preparation}
              settings={data.settings}
              comfyVersion={`${data.comfyui.version_tag} (${data.comfyui.commit_sha.slice(0, 8)})`}
              intermediateCache={data.intermediate_cache}
              generationPresets={[...BUILTIN_GENERATION_PRESETS, ...customGenPresets]}
              onOpenSetupWizard={() => setSetupOpen(true)}
              onContinueToCreate={() => {
                setActiveWorkspace("stage");
                setLeftCreateOpen(true);
              }}
              onRefresh={refresh}
              onError={setToastError}
            />
          </WorkspaceOverlay>
        </div>

        <DiagnosticsConsole
          open={consoleOpen}
          height={consoleHeight}
          onToggleOpen={() => setConsoleOpen((v) => !v)}
          onChangeHeight={handleConsoleHeightChange}
          onResetHeight={() => handleConsoleHeightChange(DEFAULT_CONSOLE_HEIGHT)}
          job={selectedJob}
          jobs={data.jobs}
          runtime={data.runtime}
          workers={workers}
          intermediateCache={data.intermediate_cache}
          settings={data.settings}
          onRetryJob={(j) => void handleRetryJob(j)}
          onRefresh={refresh}
        />
      </div>

      <ExportDialog
        open={exportOpen}
        title="Export GLB"
        subtitle="Download master geometry or optimize for game and web targets"
        onClose={() => setExportOpen(false)}
      >
        <ExportPanel
          job={selectedJob}
          activeVariant={activeVariant}
          exportPresets={data.export_presets}
          simplificationBackends={data.simplification_backends}
          defaultBackend={data.default_simplification_backend}
          defaultTargetError={data.default_meshopt_target_error}
          onSelectVariant={setActiveVariant}
          onOpenLibrary={() => {
            setExportOpen(false);
            setActiveWorkspace("library");
          }}
          onRefresh={refresh}
          onError={setToastError}
        />
      </ExportDialog>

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
