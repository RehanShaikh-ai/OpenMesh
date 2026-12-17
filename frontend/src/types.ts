import type { LookPresetRecord } from "./lookdev/types";

export type ModelId = "pixal3d" | "pixal3d_multiview" | "trellis2";
export type GeometryProfile = "default" | "hard_surface" | "organic";
export type BgMode = "auto" | "force" | "skip";
export type GpuType = "L4" | "A100" | "H100" | "T4";
export type ExecutionMode = "standard" | "parallel" | "adaptive";
export type BudgetScope = "session" | "cumulative";
export type BudgetMode = "personal" | "agent_verification";

export type RuntimeStatus =
  | "DISCONNECTED"
  | "ALLOCATING"
  | "BOOTSTRAPPING"
  | "ACTIVE_IDLE"
  | "ACTIVE_BUSY"
  | "RECONNECTING"
  | "DISCONNECTING"
  | "ALLOCATION_LIMITED"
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

export type AlphaMode = "AUTO" | "BLEND" | "MASK" | "OPAQUE";
export type PivotMode = "bottom_center" | "center" | "origin";
export type TransformGizmoMode = "off" | "translate" | "rotate" | "scale";
export type CanonicalViewSlot = "front" | "left" | "back" | "right";
export type TurnaroundLayout = "auto" | "4x1" | "2x2" | "3x1" | "2x1";

export interface MultiviewSlotDiagnostic {
  status: "ok" | "warning" | "error";
  warnings: string[];
  recommended_exclude: boolean;
  coverage: number;
  raw_bbox_size: [number, number];
  border_clipped: boolean;
}

export interface TransformConfig {
  pivot_mode: PivotMode;
  rotation_deg: [number, number, number];
  translation: [number, number, number];
  scale: [number, number, number];
  uniform_scale: boolean;
  auto_upright_applied?: boolean;
  origin_source?: string | null;
  tilt_deg?: number | null;
  diagnosis?: string | null;
}

export interface JobTransformState {
  job_id: string;
  config: TransformConfig | null;
  updated_at: number | null;
  raw_dimensions: [number, number, number] | null;
  raw_min?: [number, number, number] | null;
  raw_max?: [number, number, number] | null;
}

export interface GenerationPresetRecord {
  id: string;
  name: string;
  description: string;
  builtin?: boolean;
  compatible_models: ModelId[];
  params: GenerationParams;
  created_at?: number;
  updated_at?: number;
}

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
  strict_resolution: boolean;
  preserve_alpha: boolean;
  alpha_mode: AlphaMode;
  geometry_profile?: GeometryProfile;
  crease_angle?: number | null;
  remesh_project_back?: number | null;
  remesh_smooth_iters?: number | null;
  uv_segmenter?: "pec" | "adaptive" | null;
  uv_padding?: number | null;
  cache_intermediates?: boolean;
  multiview_fov?: number;
  _multiview_paths?: Partial<Record<CanonicalViewSlot, string>>;
  _multiview_normalized?: boolean;
  _multiview_diagnostics?: Partial<Record<CanonicalViewSlot, MultiviewSlotDiagnostic>>;
  _multiview_excluded?: CanonicalViewSlot[];
  _multiview_flipped?: CanonicalViewSlot[];
  _multiview_fallback_single_view?: boolean;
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
  strict_resolution: false,
  preserve_alpha: true,
  alpha_mode: "AUTO",
  geometry_profile: "default",
  cache_intermediates: true,
  multiview_fov: 20.0,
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
  session_ccu_consumed: number;
  session_ccu_baseline_balance?: number | null;
  session_ccu_source?: "colab_balance" | "estimated";
  budget_mode?: BudgetMode;
  agent_budget_cap?: number | null;
  budget_warning_active?: boolean;
  budget_warning_message?: string | null;
  execution_mode?: ExecutionMode;
  target_workers?: number;
  active_workers_count?: number;
  pool_notice?: string | null;
  status_detail: string | null;
  last_error: string | null;
}

export interface WorkerState {
  worker_id: string;
  session_name: string;
  status: RuntimeStatus;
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
  session_ccu_wall_estimate: number;
  session_ccu_attributed: number;
  allocation_cooldown_until: number | null;
  status_detail: string | null;
  last_error: string | null;
  updated_at: number;
}

export interface IntermediateCacheSummary {
  total_bytes: number;
  total_raw_bytes: number;
  compression_ratio: number;
  job_count: number;
  stage_count: number;
  avg_transfer_speed_mbps: number | null;
  avg_transfer_overhead_seconds: number | null;
  jobs: Array<{
    job_id: string;
    stages: string[];
    bytes: number;
    raw_bytes: number;
    last_synced_at: number;
  }>;
}

export interface AutoPostprocessConfig {
  refine_hard_surface?: boolean;
  crease_angle_deg?: number;
  export_presets?: string[];
  look_preset_id?: string | null;
}

export interface CheckpointStageEntry {
  stage: string;
  filename: string;
  local_path: string;
  compression: string;
  raw_bytes: number;
  compressed_bytes: number;
  compression_ratio: number;
  sha256: string;
  transfer_seconds: number;
  transfer_speed_mbps: number;
  worker_id?: string | null;
  synced_at: number;
}

export interface StudioSettings {
  idle_timeout_seconds: number;
  keep_gpu_warm: boolean;
  disconnect_on_queue_complete: boolean;
  local_mirror_enabled: boolean;
  preferred_gpu: GpuType;
  ccu_cap_enabled: boolean;
  ccu_cap_scope: BudgetScope;
  ccu_budget_cap: number | null;
  ccu_warn_enabled: boolean;
  ccu_warn_threshold: number | null;
  ccu_consumed_tracked: number;
  agent_ccu_consumed?: number;
  ccu_baseline_balance: number | null;
  measured_upload_mbps: number | null;
  measured_hf_download_mbps: number | null;
  preferred_restore_method: string | null;
  default_generation_preset_id?: string | null;
  auto_orient_on_generate?: boolean;
  auto_normalize_on_generate?: boolean;
  execution_mode?: ExecutionMode;
  target_workers?: number;
  intermediate_sync_enabled?: boolean;
  intermediate_compression?: "zstd" | "none";
  intermediate_retention_days?: number;
  intermediate_max_cache_gb?: number;
}

export interface MeshQualityMetrics {
  face_count: number;
  vertex_count: number;
  welded_vertex_count: number;
  bounding_box_diagonal: number;
  watertight: boolean;
  manifold_edge_ratio: number;
  boundary_edges: number;
  boundary_components?: number;
  boundary_edge_ratio?: number;
  boundary_length_to_diagonal?: number;
  severely_perforated?: boolean;
  connected_components?: number;
  inconsistent_winding_edges?: number;
  non_manifold_edges: number;
  degenerate_faces: number;
  mean_triangle_aspect_quality: number;
  sharp_edge_ratio_30deg: number;
  dihedral_p50_deg: number;
  dihedral_p90_deg: number;
  dihedral_p95_deg: number;
  planar_patch_normal_std_deg: number;
  uv_utilization_pct: number;
  uv_out_of_bounds_ratio: number;
  uv_seam_vertex_overhead_pct: number;
}

export interface CompareReport {
  before: MeshQualityMetrics;
  after: MeshQualityMetrics;
  deltas: {
    face_count_delta: number;
    flatness_improvement_deg: number;
    sharp_edge_delta: number;
    uv_utilization_delta_pct: number;
    mean_surface_distance_ratio: number;
    p95_surface_distance_ratio: number;
    hausdorff_ratio: number;
  };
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
    mode?: string;
    has_alpha?: boolean;
  }>;
  strict_resolution?: boolean;
  alpha_mode?: string;
  has_alpha_texture?: boolean;
  geometry_profile?: string;
  mesh_metrics?: MeshQualityMetrics | null;
  quality_warnings: string[];
}

export type SimplificationBackend = "meshoptimizer" | "pyfqmr";

export interface DerivativeInfo {
  preset: string;
  label: string;
  size_bytes: number;
  face_count: number;
  vertex_count: number;
  max_texture_width: number;
  pbr_maps: string[];
  target_faces?: number;
  target_met?: boolean;
  decimation_limitation?: string | null;
  has_normals?: boolean;
  has_tangents?: boolean;
  includes_transform?: boolean;
  includes_lookdev?: boolean;
  simplification_backend?: SimplificationBackend;
  target_error?: number | null;
  result_error?: number | null;
  accepted?: boolean;
  rejection_reason?: string | null;
  stats?: {
    planes_fitted: number;
    cylinders_fitted: number;
    edge_chains_aligned: number;
  };
  comparison?: CompareReport;
}

export interface CollectionRecord {
  id: string;
  name: string;
  color: string;
  created_at: number;
  updated_at: number;
}

export interface LibraryStorageSummary {
  total_bytes: number;
  assets_bytes: number;
  uploads_bytes: number;
  checkpoint_bytes: number;
  job_count: number;
  active_count: number;
  failed_cancelled_count: number;
  failed_cancelled_bytes: number;
  per_job_bytes: Record<string, number>;
  per_job_checkpoint_bytes: Record<string, number>;
}

export interface JobRecord {
  can_reprocess_from_cache?: boolean;
  id: string;
  queue_position: number;
  status: JobStatus;
  model: ModelId;
  bg_mode: BgMode;
  cutout_reason: string | null;
  params: Partial<GenerationParams> & { _geometry_profile_override?: GeometryProfile };
  source_filename: string;
  display_name?: string | null;
  is_favorite?: boolean;
  is_archived?: boolean;
  collection_id?: string | null;
  asset_group_id?: string | null;
  parent_job_id?: string | null;
  assigned_worker_id?: string | null;
  worker_session_name?: string | null;
  batch_id?: string | null;
  batch_name?: string | null;
  auto_postprocess?: AutoPostprocessConfig;
  postprocess_status?: string | null;
  resume_stage?: string | null;
  checkpoint_manifest?: Record<string, CheckpointStageEntry>;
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
  workers?: WorkerState[];
  intermediate_cache?: IntermediateCacheSummary;
  settings: StudioSettings;
  jobs: JobRecord[];
  collections?: CollectionRecord[];
  custom_look_presets: LookPresetRecord[];
  custom_generation_presets: GenerationPresetRecord[];
  export_presets: ExportPresetOption[];
  simplification_backends?: SimplificationBackend[];
  default_simplification_backend?: SimplificationBackend;
  default_meshopt_target_error?: number;
}

export type InspectorTab = "create" | "library" | "refine" | "export" | "compute" | "settings";
export type RefineSubTab = "appearance" | "transform" | "mesh";

export type StorageCleanupAction =
  | "temp_exports"
  | "duplicate_hf_cache"
  | "hf_logs"
  | "deduplicate_intermediates"
  | "expired_intermediates";

export interface StorageCategory {
  key: string;
  label: string;
  bytes: number;
  count: number;
  protected: boolean;
  reclaimable?: boolean;
  description: string;
}

export interface StorageBreakdown {
  total_bytes: number;
  reclaimable_bytes: number;
  reclaimable_breakdown: {
    temp_exports: number;
    duplicate_hf_cache: number;
    hf_logs: number;
    duplicate_intermediates: number;
  };
  counts: {
    master_assets: number;
    derivative_exports: number;
    temp_exports: number;
    uploads: number;
    birefnet_files: number;
    mirrored_checkpoints: number;
    intermediate_files: number;
    hf_hub_files: number;
    duplicate_hf_files: number;
    duplicate_intermediate_files: number;
    hf_log_files: number;
    db_files: number;
  };
  categories: StorageCategory[];
}

export interface StorageCleanupResult {
  actions: StorageCleanupAction[];
  reclaimed_bytes: number;
  reclaimed_by_action: Record<string, number>;
  files_affected: Record<string, number>;
  breakdown: StorageBreakdown;
}
