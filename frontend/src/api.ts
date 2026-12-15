import type { LookConfig, LookPresetRecord, MaterialRefinePayload } from "./lookdev/types";
import type {
  AutoPostprocessConfig,
  BgMode,
  BootstrapPayload,
  CanonicalViewSlot,
  CollectionRecord,
  CompareReport,
  ExecutionMode,
  GenerationParams,
  GenerationPresetRecord,
  GoogleAuthStatus,
  GpuType,
  IntermediateCacheSummary,
  JobEventLog,
  JobRecord,
  JobTransformState,
  LibraryStorageSummary,
  ModelId,
  PivotMode,
  PreparationState,
  RuntimeState,
  StorageBreakdown,
  StorageCleanupAction,
  StorageCleanupResult,
  StudioSettings,
  TransformConfig,
  TurnaroundLayout,
  WorkerState,
} from "./types";

async function apiJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    ...init,
    headers: {
      ...(init?.body instanceof FormData ? {} : { "Content-Type": "application/json" }),
      ...(init?.headers || {}),
    },
  });
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const errBody = await res.json();
      detail = errBody.detail || JSON.stringify(errBody);
    } catch {
      detail = await res.text();
    }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export const studioApi = {
  bootstrap: () => apiJson<BootstrapPayload>("/api/bootstrap"),
  googleStatus: () => apiJson<GoogleAuthStatus>("/api/auth/google"),
  googleStartLogin: () => apiJson<GoogleAuthStatus>("/api/auth/google/start", { method: "POST" }),
  googleVerifyCode: (code: string) =>
    apiJson<GoogleAuthStatus>("/api/auth/google/verify", {
      method: "POST",
      body: JSON.stringify({ code }),
    }),
  googleLogout: () => apiJson<GoogleAuthStatus>("/api/auth/google/logout", { method: "POST" }),

  saveHfToken: (token: string) =>
    apiJson<{ ok: boolean; token_configured: boolean }>("/api/auth/hf", {
      method: "POST",
      body: JSON.stringify({ token }),
    }),
  clearHfToken: () => apiJson<{ ok: boolean }>("/api/auth/hf", { method: "DELETE" }),

  runPreparation: (mirror3dWeights: boolean) =>
    apiJson<PreparationState>("/api/preparation/run", {
      method: "POST",
      body: JSON.stringify({ mirror_3d_weights: mirror3dWeights }),
    }),

  connectRuntime: (gpuType: GpuType) =>
    apiJson<RuntimeState>("/api/runtime/connect", {
      method: "POST",
      body: JSON.stringify({ gpu_type: gpuType }),
    }),
  disconnectRuntime: () =>
    apiJson<RuntimeState>("/api/runtime/disconnect", { method: "POST" }),
  extendRuntime: (extraSeconds = 900) =>
    apiJson<RuntimeState>("/api/runtime/extend", {
      method: "POST",
      body: JSON.stringify({ extra_seconds: extraSeconds }),
    }),
  updateSettings: (patch: Partial<StudioSettings>) =>
    apiJson<StudioSettings>("/api/settings", {
      method: "PATCH",
      body: JSON.stringify(patch),
    }),
  resetCuTracking: () =>
    apiJson<StudioSettings>("/api/settings/reset-cu-tracking", {
      method: "POST",
    }),

  listWorkers: () =>
    apiJson<{ workers: WorkerState[]; runtime: RuntimeState }>("/api/workers"),
  connectPool: (payload: { mode?: ExecutionMode; target_workers?: number; gpu_type?: GpuType }) =>
    apiJson<{ runtime: RuntimeState; workers: WorkerState[] }>("/api/workers/connect-pool", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  disconnectAllWorkers: () =>
    apiJson<{ runtime: RuntimeState; workers: WorkerState[] }>("/api/workers/disconnect-all", {
      method: "POST",
    }),
  connectWorker: (workerId: string, gpuType?: GpuType) =>
    apiJson<{ worker: WorkerState; runtime: RuntimeState }>(`/api/workers/${workerId}/connect`, {
      method: "POST",
      body: JSON.stringify(gpuType ? { gpu_type: gpuType } : {}),
    }),
  disconnectWorker: (workerId: string) =>
    apiJson<{ worker: WorkerState; runtime: RuntimeState }>(`/api/workers/${workerId}/disconnect`, {
      method: "POST",
    }),
  reconnectWorker: (workerId: string) =>
    apiJson<{ worker: WorkerState; runtime: RuntimeState }>(`/api/workers/${workerId}/reconnect`, {
      method: "POST",
    }),

  uploadImage: (file: File, model: ModelId, bgMode: BgMode, params: GenerationParams) => {
    const fd = new FormData();
    fd.append("file", file);
    fd.append("model", model);
    fd.append("bg_mode", bgMode);
    fd.append("params_json", JSON.stringify(params));
    return apiJson<JobRecord>("/api/jobs/upload", { method: "POST", body: fd });
  },

  uploadMultiview: (
    front: File,
    extraViews: { left?: File; back?: File; right?: File },
    bgMode: BgMode,
    params: GenerationParams
  ) => {
    const fd = new FormData();
    fd.append("front", front);
    if (extraViews.left) fd.append("left", extraViews.left);
    if (extraViews.back) fd.append("back", extraViews.back);
    if (extraViews.right) fd.append("right", extraViews.right);
    fd.append("bg_mode", bgMode);
    fd.append("params_json", JSON.stringify(params));
    return apiJson<JobRecord>("/api/jobs/upload-multiview", { method: "POST", body: fd });
  },

  sliceTurnaround: (file: File, layout: TurnaroundLayout = "auto") => {
    const fd = new FormData();
    fd.append("file", file);
    fd.append("layout", layout);
    return apiJson<{ layout: TurnaroundLayout; slots: Partial<Record<CanonicalViewSlot, string>> }>(
      "/api/multiview/slice-turnaround",
      { method: "POST", body: fd }
    );
  },

  updateMultiview: (
    jobId: string,
    payload: {
      excluded_views?: Array<"left" | "back" | "right">;
      flipped_views?: CanonicalViewSlot[];
      swap_slots?: [CanonicalViewSlot, CanonicalViewSlot];
    }
  ) =>
    apiJson<JobRecord>(`/api/jobs/${jobId}/multiview`, {
      method: "PATCH",
      body: JSON.stringify(payload),
    }),

  reprocessCutout: (jobId: string, bgMode: BgMode) =>
    apiJson<JobRecord>(`/api/jobs/${jobId}/reprocess-cutout`, {
      method: "POST",
      body: JSON.stringify({ bg_mode: bgMode }),
    }),

  enqueueJob: (
    jobId: string,
    model: ModelId,
    params: GenerationParams,
    autoPostprocess?: AutoPostprocessConfig
  ) =>
    apiJson<JobRecord>(`/api/jobs/${jobId}/enqueue`, {
      method: "POST",
      body: JSON.stringify({ model, params, auto_postprocess: autoPostprocess }),
    }),

  batchUploadImages: (
    files: File[],
    options: {
      model: ModelId;
      bgMode: BgMode;
      params: GenerationParams;
      autoPostprocess?: AutoPostprocessConfig;
      batchName?: string;
      collectionId?: string | null;
      autoApprove?: boolean;
    }
  ) => {
    const fd = new FormData();
    for (const f of files) {
      fd.append("files", f);
    }
    fd.append("model", options.model);
    fd.append("bg_mode", options.bgMode);
    fd.append("params_json", JSON.stringify(options.params));
    fd.append("auto_postprocess_json", JSON.stringify(options.autoPostprocess || {}));
    if (options.batchName) fd.append("batch_name", options.batchName);
    if (options.collectionId) fd.append("collection_id", options.collectionId);
    fd.append("auto_approve", options.autoApprove ? "true" : "false");
    return apiJson<{ batch_id: string; batch_name: string; count: number; auto_approve: boolean; jobs: JobRecord[] }>(
      "/api/jobs/batch-upload",
      { method: "POST", body: fd }
    );
  },

  batchApproveJobs: (payload: {
    job_ids: string[];
    shared_model?: ModelId;
    shared_params?: Partial<GenerationParams>;
    shared_auto_postprocess?: AutoPostprocessConfig;
    per_job_overrides?: Record<string, { model?: ModelId; params?: Partial<GenerationParams>; auto_postprocess?: AutoPostprocessConfig }>;
  }) =>
    apiJson<{ enqueued: JobRecord[]; skipped: Array<{ job_id: string; reason: string }>; count: number }>(
      "/api/jobs/batch-approve",
      { method: "POST", body: JSON.stringify(payload) }
    ),

  updateJobOverrides: (
    jobId: string,
    payload: { model?: ModelId; params?: Partial<GenerationParams>; auto_postprocess?: AutoPostprocessConfig }
  ) =>
    apiJson<JobRecord>(`/api/jobs/${jobId}/overrides`, {
      method: "PATCH",
      body: JSON.stringify(payload),
    }),

  resumeJobCheckpoint: (jobId: string, forceStage?: string) =>
    apiJson<JobRecord>(`/api/jobs/${jobId}/resume`, {
      method: "POST",
      body: JSON.stringify(forceStage ? { force_stage: forceStage } : {}),
    }),

  getIntermediateCache: () => apiJson<IntermediateCacheSummary>("/api/cache/intermediates"),

  cleanupIntermediateCache: (payload?: {
    mode?: "expired" | "lru_to_budget" | "all" | "job";
    retention_days?: number;
    max_cache_gb?: number;
    job_id?: string;
    keep_stage4_only?: boolean;
  }) =>
    apiJson<{
      mode: string;
      reclaimed_bytes: number;
      deleted_files: number;
      deleted_jobs: string[];
      summary: IntermediateCacheSummary;
    }>("/api/cache/intermediates/cleanup", {
      method: "POST",
      body: JSON.stringify(payload || { mode: "expired" }),
    }),

  cancelJob: (jobId: string) =>
    apiJson<JobRecord>(`/api/jobs/${jobId}/cancel`, { method: "POST" }),

  getJobLogs: (jobId: string) =>
    apiJson<{ job_id: string; events: JobEventLog[] }>(`/api/jobs/${jobId}/events`),

  exportPreset: (
    jobId: string,
    presetKey: string,
    options?: {
      apply_transform?: boolean;
      apply_lookdev?: boolean;
      backend?: "meshoptimizer" | "pyfqmr";
      target_error?: number;
      lock_border?: boolean;
      preserve_uv_seams?: boolean;
    }
  ) =>
    apiJson<JobRecord>(`/api/jobs/${jobId}/export/${presetKey}`, {
      method: "POST",
      body: JSON.stringify(options || { apply_transform: true, apply_lookdev: false }),
    }),

  refineLocal: (
    jobId: string,
    options?: {
      fit_planes?: boolean;
      fit_cylinders?: boolean;
      straighten_edges?: boolean;
      max_deviation_ratio?: number;
      crease_angle_deg?: number;
    }
  ) =>
    apiJson<JobRecord>(`/api/jobs/${jobId}/refine-local`, {
      method: "POST",
      body: JSON.stringify(options || {}),
    }),

  reprocessJob: (jobId: string, params: Partial<GenerationParams>) =>
    apiJson<JobRecord>(`/api/jobs/${jobId}/reprocess`, {
      method: "POST",
      body: JSON.stringify({ params }),
    }),

  compareJobs: (
    jobId: string,
    options?: { other_job_id?: string | null; variant_a?: string; variant_b?: string }
  ) =>
    apiJson<CompareReport>(`/api/jobs/${jobId}/compare`, {
      method: "POST",
      body: JSON.stringify(options || {}),
    }),

  listLookPresets: () => apiJson<LookPresetRecord[]>("/api/look-presets"),

  saveLookPreset: (payload: { name: string; description?: string; config: LookConfig }) =>
    apiJson<LookPresetRecord>("/api/look-presets", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  updateLookPreset: (
    presetId: string,
    payload: { name: string; description?: string; config: LookConfig }
  ) =>
    apiJson<LookPresetRecord>(`/api/look-presets/${presetId}`, {
      method: "PUT",
      body: JSON.stringify(payload),
    }),

  deleteLookPreset: (presetId: string) =>
    apiJson<{ ok: boolean; id: string }>(`/api/look-presets/${presetId}`, {
      method: "DELETE",
    }),

  getJobLook: (jobId: string) =>
    apiJson<{ job_id: string; preset_id: string | null; config: LookConfig | null; updated_at: number | null }>(
      `/api/jobs/${jobId}/look`
    ),

  saveJobLook: (jobId: string, payload: { preset_id: string | null; config: LookConfig }) =>
    apiJson<{ job_id: string; preset_id: string | null; config: LookConfig; updated_at: number }>(
      `/api/jobs/${jobId}/look`,
      {
        method: "PUT",
        body: JSON.stringify(payload),
      }
    ),

  resetJobLook: (jobId: string) =>
    apiJson<{ ok: boolean; job_id: string }>(`/api/jobs/${jobId}/look`, {
      method: "DELETE",
    }),

  refineMaterials: (jobId: string, payload: MaterialRefinePayload) =>
    apiJson<JobRecord>(`/api/jobs/${jobId}/refine-materials`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  getJobTransform: (jobId: string) =>
    apiJson<JobTransformState>(`/api/jobs/${jobId}/transform`),

  saveJobTransform: (jobId: string, payload: TransformConfig) =>
    apiJson<{ job_id: string; config: TransformConfig; updated_at: number }>(
      `/api/jobs/${jobId}/transform`,
      {
        method: "PUT",
        body: JSON.stringify(payload),
      }
    ),

  resetJobTransform: (jobId: string) =>
    apiJson<{ ok: boolean; job_id: string }>(`/api/jobs/${jobId}/transform`, {
      method: "DELETE",
    }),

  autoOrientJob: (
    jobId: string,
    options?: { pivot_mode?: PivotMode; normalize_scale?: boolean }
  ) =>
    apiJson<{
      job_id: string;
      config: TransformConfig;
      updated_at: number;
      orientation: {
        origin_source: string;
        tilt_deg: number;
        diagnosis: string;
        raw_dimensions: [number, number, number];
        aligned_dimensions: [number, number, number];
      };
    }>(`/api/jobs/${jobId}/transform/auto-orient`, {
      method: "POST",
      body: JSON.stringify(options || {}),
    }),

  listGenerationPresets: () =>
    apiJson<GenerationPresetRecord[]>("/api/generation-presets"),

  createGenerationPreset: (payload: {
    name: string;
    description?: string;
    compatible_models?: ModelId[];
    params: GenerationParams;
    set_as_default?: boolean;
  }) =>
    apiJson<GenerationPresetRecord>("/api/generation-presets", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  updateGenerationPreset: (
    presetId: string,
    payload: {
      name: string;
      description?: string;
      compatible_models?: ModelId[];
      params: GenerationParams;
      set_as_default?: boolean;
    }
  ) =>
    apiJson<GenerationPresetRecord>(`/api/generation-presets/${presetId}`, {
      method: "PUT",
      body: JSON.stringify(payload),
    }),

  deleteGenerationPreset: (presetId: string) =>
    apiJson<{ ok: boolean; id: string }>(`/api/generation-presets/${presetId}`, {
      method: "DELETE",
    }),

  importGenerationPresets: (
    presets: Array<{
      name: string;
      description?: string;
      compatible_models?: ModelId[];
      params: GenerationParams;
      set_as_default?: boolean;
    }>
  ) =>
    apiJson<GenerationPresetRecord[]>("/api/generation-presets/import", {
      method: "POST",
      body: JSON.stringify({ presets }),
    }),

  updateJobMetadata: (
    jobId: string,
    payload: {
      display_name?: string;
      clear_display_name?: boolean;
      is_favorite?: boolean;
      is_archived?: boolean;
      collection_id?: string | null;
      clear_collection?: boolean;
      asset_group_id?: string;
    }
  ) =>
    apiJson<JobRecord>(`/api/jobs/${jobId}`, {
      method: "PATCH",
      body: JSON.stringify(payload),
    }),

  deleteJob: (jobId: string) =>
    apiJson<{ ok: boolean; deleted_id: string; freed_bytes: number }>(`/api/jobs/${jobId}`, {
      method: "DELETE",
    }),

  bulkJobAction: (
    jobIds: string[],
    action: "favorite" | "unfavorite" | "archive" | "unarchive" | "set_collection" | "delete",
    collectionId?: string | null
  ) =>
    apiJson<{
      ok: boolean;
      action: string;
      updated_ids: string[];
      deleted_ids: string[];
      skipped_active: string[];
      freed_bytes: number;
    }>("/api/jobs/bulk", {
      method: "POST",
      body: JSON.stringify({
        job_ids: jobIds,
        action,
        collection_id: collectionId ?? null,
      }),
    }),

  retryJob: (jobId: string, enqueue = true) =>
    apiJson<JobRecord>(`/api/jobs/${jobId}/retry`, {
      method: "POST",
      body: JSON.stringify({ enqueue }),
    }),

  getLibraryStorage: () => apiJson<LibraryStorageSummary>("/api/library/storage"),

  cleanupFailedCancelled: () =>
    apiJson<{
      ok: boolean;
      deleted_count: number;
      deleted_ids: string[];
      skipped_active: string[];
      freed_bytes: number;
    }>("/api/library/cleanup", { method: "POST" }),

  listCollections: () => apiJson<CollectionRecord[]>("/api/collections"),

  createCollection: (name: string, color = "#38bdf8") =>
    apiJson<CollectionRecord>("/api/collections", {
      method: "POST",
      body: JSON.stringify({ name, color }),
    }),

  updateCollection: (collectionId: string, payload: { name?: string; color?: string }) =>
    apiJson<CollectionRecord>(`/api/collections/${collectionId}`, {
      method: "PATCH",
      body: JSON.stringify(payload),
    }),

  deleteCollection: (collectionId: string) =>
    apiJson<{ ok: boolean; id: string }>(`/api/collections/${collectionId}`, {
      method: "DELETE",
    }),

  getStorageBreakdown: () => apiJson<StorageBreakdown>("/api/storage/breakdown"),

  cleanupStorage: (actions: StorageCleanupAction[]) =>
    apiJson<StorageCleanupResult>("/api/storage/cleanup", {
      method: "POST",
      body: JSON.stringify({ actions }),
    }),
};
