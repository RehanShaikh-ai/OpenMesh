export type ModelId = "pixal3d" | "trellis2";
export type BgMode = "auto" | "force" | "skip";
export type GpuType = "L4" | "A100" | "H100" | "T4";

export type RuntimeStatus =
  | "DISCONNECTED"
  | "ALLOCATING"
  | "BOOTSTRAPPING"
  | "ACTIVE_IDLE"
  | "ACTIVE_BUSY"
  | "RECONNECTING"
  | "DISCONNECTING"
  | "FAILED";

export type JobStatus =
  | "CUTOUT_PROCESSING"
  | "AWAITING_CUTOUT_APPROVAL"
  | "QUEUED"
  | "PREPARING_MODELS"
  | "RUNNING"
  | "TRANSFERRING_GLB"
  | "VALIDATING"
  | "COMPLETED"
  | "CANCELLED"
  | "FAILED"
  | "FAILED_OOM";

export interface GenerationParams {
  resolution: number;
  texture_size: number;
  max_num_tokens: number;
  target_faces: number;
  seed: number;
  structure_steps: number;
  structure_cfg: number;
  shape_512_steps: number;
  shape_512_cfg: number;
  shape_hr_steps: number;
  shape_hr_cfg: number;
  texture_steps: number;
  texture_cfg: number;
  remesh_resolution: number;
  bake_normal_map: boolean;
  bake_ao_map: boolean;
  ao_samples: number;
}

export const MAX_QUALITY_DEFAULTS: GenerationParams = {
  resolution: 1536,
  texture_size: 4096,
  max_num_tokens: 49152,
  target_faces: 1_000_000,
  seed: 42,
  structure_steps: 12,
  structure_cfg: 7.5,
  shape_512_steps: 20,
  shape_512_cfg: 7.5,
  shape_hr_steps: 12,
  shape_hr_cfg: 7.5,
  texture_steps: 12,
  texture_cfg: 1.0,
  remesh_resolution: 768,
  bake_normal_map: true,
  bake_ao_map: true,
  ao_samples: 64,
};

export interface GoogleAuthStatus {
  cli_installed: boolean;
  authenticated: boolean;
  awaiting_code: boolean;
  auth_url: string | null;
  ccu_balance: number | null;
  ccu_burn_rate_per_hour: number | null;
  detail: string;
}

export interface CacheSummary {
  token_configured: boolean;
  birefnet_cached: boolean;
  birefnet_size_bytes: number;
  worker_bundle_cached: boolean;
  worker_bundle_size_bytes: number;
  mirrored_bytes: number;
  total_remote_3d_bytes: number;
  preflight: {
    ok: boolean;
    authenticated_user: string | null;
    checked_at: number;
    errors: string[];
  } | null;
}

export interface PreparationState {
  running: boolean;
  stage: string;
  bytes_done: number;
  bytes_total: number;
  speed_mbps: number;
  error: string | null;
  cache: CacheSummary;
}

export interface RuntimeState {
  status: RuntimeStatus;
  session_name: string;
  gpu_type: GpuType;
  gpu_name_reported: string | null;
  vram_used_mb: number | null;
  vram_total_mb: number | null;
  gpu_util_pct: number | null;
  ram_used_mb: number | null;
  ram_total_mb: number | null;
  worker_health: "HEALTHY" | "DEGRADED" | "OFFLINE";
  loaded_models: string[];
  active_job_id: string | null;
  connected_at: number | null;
  last_active_at: number | null;
  idle_deadline_at: number | null;
  last_heartbeat_at: number | null;
  ccu_balance: number | null;
  ccu_burn_rate_per_hour: number | null;
  status_detail: string | null;
  last_error: string | null;
}

export interface StudioSettings {
  idle_timeout_seconds: number;
  keep_gpu_warm: boolean;
  disconnect_on_queue_complete: boolean;
  local_mirror_enabled: boolean;
  preferred_gpu: GpuType;
  ccu_budget_cap: number;
  ccu_consumed_tracked: number;
  ccu_baseline_balance: number | null;
  measured_upload_mbps: number | null;
  measured_hf_download_mbps: number | null;
  preferred_restore_method: string | null;
}

export interface QualityReport {
  checkpoint: string;
  precision: string;
  requested_resolution: number;
  effective_resolution: number | null;
  resolution_reduced: boolean;
  token_budget: number;
  stage1_512_tokens: number | null;
  raw_tokens_at_target: number | null;
  effective_highres_tokens: number | null;
  texture_tokens: number | null;
  requested_target_faces: number;
  raw_extracted_faces: number | null;
  remeshed_faces: number | null;
  final_glb_faces: number;
  final_glb_vertices: number;
  requested_texture_size: number;
  verified_pbr_maps: string[];
  verified_textures: Array<{
    slot: string;
    width: number;
    height: number;
    mime_type: string;
    byte_length: number;
  }>;
  quality_warnings: string[];
}

export interface DerivativeInfo {
  preset: string;
  label: string;
  size_bytes: number;
  face_count: number;
  vertex_count: number;
  max_texture_width: number;
  pbr_maps: string[];
}

export interface JobRecord {
  id: string;
  queue_position: number;
  status: JobStatus;
  model: ModelId;
  bg_mode: BgMode;
  cutout_reason: string | null;
  params: Partial<GenerationParams>;
  source_filename: string;
  cutout_image_path: string | null;
  master_glb_path: string | null;
  derivatives: Record<string, DerivativeInfo>;
  stage: string;
  stage_detail: string | null;
  sampler_step: number | null;
  sampler_total_steps: number | null;
  transfer_bytes_done: number | null;
  transfer_bytes_total: number | null;
  transfer_speed_mbps: number | null;
  cache_status: string | null;
  quality_report: QualityReport | null;
  metrics: {
    total_elapsed_seconds?: number;
    glb_download_mbps?: number;
    glb_report?: {
      file_size_bytes: number;
      sha256: string;
      face_count: number;
      vertex_count: number;
      max_texture_width: number;
      pbr_maps: string[];
    };
  };
  error_code: string | null;
  error_message: string | null;
  recovery_actions: Array<{ action: string; label: string }>;
  created_at: number;
  approved_at: number | null;
  started_at: number | null;
  completed_at: number | null;
  updated_at: number;
}

export interface JobEventLog {
  id: number;
  job_id: string;
  seq: number | null;
  level: string;
  event_type: string;
  message: string;
  created_at: number;
}

export interface ExportPresetOption {
  key: string;
  label: string;
  target_faces: number;
  max_texture_size: number;
}

export interface BootstrapPayload {
  comfyui: { version_tag: string; commit_sha: string };
  auth: { google: GoogleAuthStatus; hf_token_configured: boolean };
  preparation: PreparationState;
  runtime: RuntimeState;
  settings: StudioSettings;
  jobs: JobRecord[];
  export_presets: ExportPresetOption[];
}
