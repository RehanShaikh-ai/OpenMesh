import type {
  BgMode,
  BootstrapPayload,
  GenerationParams,
  GoogleAuthStatus,
  GpuType,
  JobEventLog,
  JobRecord,
  ModelId,
  PreparationState,
  RuntimeState,
  StudioSettings,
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

  uploadImage: (file: File, model: ModelId, bgMode: BgMode, params: GenerationParams) => {
    const fd = new FormData();
    fd.append("file", file);
    fd.append("model", model);
    fd.append("bg_mode", bgMode);
    fd.append("params_json", JSON.stringify(params));
    return apiJson<JobRecord>("/api/jobs/upload", { method: "POST", body: fd });
  },

  reprocessCutout: (jobId: string, bgMode: BgMode) =>
    apiJson<JobRecord>(`/api/jobs/${jobId}/reprocess-cutout`, {
      method: "POST",
      body: JSON.stringify({ bg_mode: bgMode }),
    }),

  enqueueJob: (jobId: string, model: ModelId, params: GenerationParams) =>
    apiJson<JobRecord>(`/api/jobs/${jobId}/enqueue`, {
      method: "POST",
      body: JSON.stringify({ model, params }),
    }),

  cancelJob: (jobId: string) =>
    apiJson<JobRecord>(`/api/jobs/${jobId}/cancel`, { method: "POST" }),

  getJobLogs: (jobId: string) =>
    apiJson<{ job_id: string; events: JobEventLog[] }>(`/api/jobs/${jobId}/events`),

  exportPreset: (jobId: string, presetKey: string) =>
    apiJson<JobRecord>(`/api/jobs/${jobId}/export/${presetKey}`, { method: "POST" }),
};
