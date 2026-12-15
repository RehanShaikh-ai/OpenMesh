from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class GoogleVerifyRequest(BaseModel):
    code: str = Field(..., min_length=2)


class HFTokenRequest(BaseModel):
    token: str = Field(default="")


class PrepareRequest(BaseModel):
    mirror_3d_weights: bool = False


class RuntimeConnectRequest(BaseModel):
    gpu_type: Literal["L4", "A100", "H100", "T4"] = "L4"


class RuntimeExtendRequest(BaseModel):
    extra_seconds: int = Field(default=900, ge=60, le=14400)


class SettingsUpdateRequest(BaseModel):
    idle_timeout_seconds: int | None = Field(default=None, ge=120, le=14400)
    keep_gpu_warm: bool | None = None
    disconnect_on_queue_complete: bool | None = None
    local_mirror_enabled: bool | None = None
    preferred_gpu: Literal["L4", "A100", "H100", "T4"] | None = None
    ccu_cap_enabled: bool | None = None
    ccu_cap_scope: Literal["session", "cumulative"] | None = None
    ccu_budget_cap: float | None = Field(default=None, ge=0.5, le=10000.0)
    ccu_warn_enabled: bool | None = None
    ccu_warn_threshold: float | None = Field(default=None, ge=0.1, le=10000.0)
    default_generation_preset_id: str | None = Field(default=None, max_length=80)
    auto_orient_on_generate: bool | None = None
    auto_normalize_on_generate: bool | None = None
    execution_mode: Literal["standard", "parallel", "adaptive"] | None = None
    target_workers: int | None = Field(default=None, ge=1, le=3)
    intermediate_sync_enabled: bool | None = None
    intermediate_compression: Literal["zstd", "none"] | None = None
    intermediate_retention_days: int | None = Field(default=None, ge=1, le=365)
    intermediate_max_cache_gb: float | None = Field(default=None, ge=0.1, le=500.0)


class PoolConnectRequest(BaseModel):
    mode: Literal["standard", "parallel", "adaptive"] | None = None
    target_workers: int | None = Field(default=None, ge=1, le=3)
    gpu_type: Literal["L4", "A100", "H100", "T4"] | None = None


class WorkerConnectRequest(BaseModel):
    gpu_type: Literal["L4", "A100", "H100", "T4"] | None = None


class ReprocessCutoutRequest(BaseModel):
    bg_mode: Literal["auto", "force", "skip"]


class EnqueueJobRequest(BaseModel):
    model: Literal["pixal3d", "pixal3d_multiview", "trellis2"] | None = None
    params: dict[str, Any] | None = None
    auto_postprocess: dict[str, Any] | None = None


class BatchApproveRequest(BaseModel):
    job_ids: list[str] = Field(..., min_length=1, max_length=500)
    shared_model: Literal["pixal3d", "pixal3d_multiview", "trellis2"] | None = None
    shared_params: dict[str, Any] | None = None
    shared_auto_postprocess: dict[str, Any] | None = None
    per_job_overrides: dict[str, dict[str, Any]] | None = None


class JobOverridesUpdateRequest(BaseModel):
    model: Literal["pixal3d", "pixal3d_multiview", "trellis2"] | None = None
    params: dict[str, Any] | None = None
    auto_postprocess: dict[str, Any] | None = None


class ResumeCheckpointRequest(BaseModel):
    force_stage: Literal["stage1_structure", "stage2_shape_512", "stage3_shape_hr", "stage4_intermediates"] | None = None


class IntermediateCacheCleanupRequest(BaseModel):
    mode: Literal["expired", "lru_to_budget", "all", "job"] = "expired"
    retention_days: int | None = Field(default=None, ge=1, le=365)
    max_cache_gb: float | None = Field(default=None, ge=0.05, le=500.0)
    job_id: str | None = None
    keep_stage4_only: bool = False


class MultiviewUpdateRequest(BaseModel):
    excluded_views: list[Literal["left", "back", "right"]] | None = None
    flipped_views: list[Literal["front", "left", "back", "right"]] | None = None
    swap_slots: list[Literal["front", "left", "back", "right"]] | None = Field(default=None, min_length=2, max_length=2)


class LocalRefineRequest(BaseModel):
    fit_planes: bool = True
    fit_cylinders: bool = True
    straighten_edges: bool = True
    max_deviation_ratio: float = Field(default=0.004, ge=0.0005, le=0.02)
    crease_angle_deg: float = Field(default=40.0, ge=15.0, le=90.0)


class ReprocessJobRequest(BaseModel):
    params: dict[str, Any] = Field(default_factory=dict)


class CompareJobsRequest(BaseModel):
    other_job_id: str | None = None
    variant_a: str = "master"
    variant_b: str = "refined_hard_surface"


class LookPresetSaveRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=80)
    description: str = Field(default="", max_length=240)
    config: dict[str, Any] = Field(default_factory=dict)


class JobLookSaveRequest(BaseModel):
    preset_id: str | None = None
    config: dict[str, Any] = Field(default_factory=dict)


class MaterialRefineRequest(BaseModel):
    roughness_scale: float = Field(default=1.0, ge=0.1, le=3.0)
    roughness_offset: float = Field(default=0.0, ge=-1.0, le=1.0)
    metalness_scale: float = Field(default=1.0, ge=0.0, le=3.0)
    metalness_offset: float = Field(default=0.0, ge=-1.0, le=1.0)
    normal_strength: float = Field(default=1.0, ge=0.0, le=3.0)
    ao_map_intensity: float = Field(default=1.0, ge=0.0, le=2.5)
    specular_intensity: float = Field(default=1.0, ge=0.0, le=2.0)
    clearcoat: float = Field(default=0.0, ge=0.0, le=1.0)
    clearcoat_roughness: float = Field(default=0.15, ge=0.0, le=1.0)
    ior: float = Field(default=1.5, ge=1.0, le=2.5)
    sheen: float = Field(default=0.0, ge=0.0, le=1.0)

    albedo_brightness: float = Field(default=1.0, ge=0.4, le=1.8)
    albedo_contrast: float = Field(default=1.0, ge=0.5, le=1.8)
    albedo_saturation: float = Field(default=1.0, ge=0.0, le=2.0)
    albedo_warmth: float = Field(default=0.0, ge=-0.6, le=0.6)

    glass_enabled: bool = False
    glass_opacity: float = Field(default=0.35, ge=0.05, le=1.0)
    glass_roughness: float = Field(default=0.08, ge=0.0, le=1.0)
    glass_ior: float = Field(default=1.52, ge=1.0, le=2.5)
    glass_transmission: float = Field(default=0.65, ge=0.0, le=1.0)
    glass_tint_color: str = Field(default="#cbe7ff", max_length=16)
    glass_tint_strength: float = Field(default=0.35, ge=0.0, le=1.0)

    window_emissive_enabled: bool = False
    window_emissive_color: str = Field(default="#ffcf87", max_length=16)
    window_emissive_intensity: float = Field(default=1.2, ge=0.0, le=8.0)
    window_emissive_mode: Literal["auto", "alpha_glass", "dark_recess", "all"] = "auto"
    window_emissive_threshold: float = Field(default=0.24, ge=0.02, le=0.85)
    transparency_mode: Literal["auto", "opaque", "mask", "blend"] = "auto"
    alpha_cutoff: float = Field(default=0.5, ge=0.05, le=0.95)
    surface_overrides: dict[str, Any] = Field(default_factory=dict)


class TransparencyRepairRequest(BaseModel):
    transparency_mode: Literal["auto", "opaque", "mask", "blend"] = "auto"
    include_derivatives: bool = True


class ExportPresetRequest(BaseModel):
    apply_transform: bool = True
    apply_lookdev: bool = False
    backend: Literal["pyfqmr", "meshoptimizer"] | None = None
    target_error: float | None = Field(default=None, ge=0.0001, le=1.0)
    lock_border: bool = True
    preserve_uv_seams: bool = True


class JobTransformSaveRequest(BaseModel):
    pivot_mode: Literal["bottom_center", "center", "origin"] = "bottom_center"
    rotation_deg: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0], min_length=3, max_length=3)
    translation: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0], min_length=3, max_length=3)
    scale: list[float] = Field(default_factory=lambda: [1.0, 1.0, 1.0], min_length=3, max_length=3)
    uniform_scale: bool = True
    auto_upright_applied: bool = False
    origin_source: str | None = None
    tilt_deg: float | None = None
    diagnosis: str | None = None


class AutoOrientRequest(BaseModel):
    pivot_mode: Literal["bottom_center", "center", "origin"] = "bottom_center"
    normalize_scale: bool = False


class GenerationPresetSaveRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=80)
    description: str = Field(default="", max_length=240)
    compatible_models: list[Literal["pixal3d", "pixal3d_multiview", "trellis2"]] = Field(
        default_factory=lambda: ["pixal3d", "pixal3d_multiview", "trellis2"]
    )
    params: dict[str, Any] = Field(default_factory=dict)
    set_as_default: bool = False


class GenerationPresetImportRequest(BaseModel):
    presets: list[GenerationPresetSaveRequest] = Field(..., min_length=1, max_length=50)


class JobMetadataUpdateRequest(BaseModel):
    display_name: str | None = Field(default=None, max_length=120)
    clear_display_name: bool = False
    is_favorite: bool | None = None
    is_archived: bool | None = None
    collection_id: str | None = Field(default=None, max_length=80)
    clear_collection: bool = False
    asset_group_id: str | None = Field(default=None, max_length=80)


class BulkJobActionRequest(BaseModel):
    job_ids: list[str] = Field(..., min_length=1, max_length=500)
    action: Literal["favorite", "unfavorite", "archive", "unarchive", "set_collection", "delete"]
    collection_id: str | None = Field(default=None, max_length=80)


class RetryJobRequest(BaseModel):
    enqueue: bool = True


class CollectionSaveRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=80)
    color: str = Field(default="#64748b", max_length=24)


class CollectionUpdateRequest(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=80)
    color: str | None = Field(default=None, max_length=24)


class StorageCleanupRequest(BaseModel):
    actions: list[
        Literal[
            "temp_exports",
            "duplicate_hf_cache",
            "hf_logs",
            "deduplicate_intermediates",
            "expired_intermediates",
        ]
    ] = Field(
        default_factory=lambda: [
            "temp_exports",
            "duplicate_hf_cache",
            "hf_logs",
            "deduplicate_intermediates",
        ],
        min_length=1,
    )
