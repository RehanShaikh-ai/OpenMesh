from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

# Exact verified ComfyUI release with native Pixal3D & TRELLIS.2 workflows.
# Model and engine licenses remain component-specific; see docs/model-licenses.md.
COMFYUI_VERSION_TAG = "v0.48.0"
COMFYUI_COMMIT_SHA = "96489a738aa2b10cf8505d63348543d5d9e0595a"

COLAB_SESSION_NAME = "openmesh"
LEGACY_COLAB_SESSION_NAME = COLAB_SESSION_NAME
DEFAULT_GPU_TYPE = "L4"
SUPPORTED_GPUS = ("L4", "A100", "H100", "T4")

# Multi-worker Colab pool configuration (1-3 independent named sessions)
MAX_WORKERS = 3
WORKER_IDS = ("worker-1", "worker-2", "worker-3")
WORKER_SESSION_NAMES: dict[str, str] = {
    "worker-1": "openmesh-1",
    "worker-2": "openmesh-2",
    "worker-3": "openmesh-3",
}
ExecutionMode = Literal["standard", "parallel", "adaptive"]
DEFAULT_EXECUTION_MODE: ExecutionMode = "standard"
DEFAULT_TARGET_WORKERS = 1
DEFAULT_ALLOCATION_COOLDOWN_SECONDS = 120
DEFAULT_ADAPTIVE_SCALE_DOWN_SECONDS = 180
DEFAULT_MAX_CPU_CUTOUT_CONCURRENCY = 2
DEFAULT_MAX_LOCAL_POSTPROCESS_CONCURRENCY = 2

# Persistent local intermediate synchronization & resumable stage checkpoints
DEFAULT_INTERMEDIATE_SYNC_ENABLED = True
DEFAULT_INTERMEDIATE_COMPRESSION: Literal["zstd", "none"] = "zstd"
DEFAULT_INTERMEDIATE_RETENTION_DAYS = 14
DEFAULT_INTERMEDIATE_MAX_CACHE_GB = 20.0
CHECKPOINT_STAGES = (
    "stage1_structure",
    "stage2_shape_512",
    "stage3_shape_hr",
    "stage4_intermediates",
)

# Optional compute-unit budget guard (disabled by default for normal user operation)
DEFAULT_CCU_CAP_ENABLED = False
DEFAULT_CCU_CAP_SCOPE: Literal["session", "cumulative"] = "session"
DEFAULT_CCU_BUDGET_CAP: float | None = None
DEFAULT_CCU_WARN_ENABLED = False
DEFAULT_CCU_WARN_THRESHOLD: float | None = None
CCU_SHUTDOWN_RESERVE = 0.40  # Used only when an optional strict cap or agent verification budget is active

# Separate environment-configured compute ceiling for automated agent verification sessions
AGENT_VERIFICATION_BUDGET_ENV = "OPENMESH_AGENT_VERIFICATION_BUDGET_CU"


def get_agent_verification_budget_cu() -> float | None:
    raw = os.environ.get(AGENT_VERIFICATION_BUDGET_ENV, "").strip()
    if not raw:
        return None
    try:
        val = float(raw)
    except ValueError:
        return None
    return val if val > 0 else None

# Approximate Colab hourly burn rates used only when live burn rate is not reported by `colab usage`
ESTIMATED_BURN_RATE_PER_HOUR: dict[str, float] = {
    "T4": 1.96,
    "L4": 4.82,
    "A100": 11.77,
    "H100": 25.50,
}

ModelId = Literal["pixal3d", "pixal3d_multiview", "trellis2"]


@dataclass(frozen=True)
class CheckpointSpec:
    key: str
    repo_id: str
    repo_filename: str
    comfy_subdir: str
    local_filename: str
    size_bytes: int
    sha256: str
    license_name: str
    required_for: tuple[str, ...]  # ("local_birefnet",) or ("pixal3d",) or ("trellis2",) or ("pixal3d", "trellis2")


# Verified exact byte sizes & Git-LFS SHA256 digests from Comfy-Org official repositories.
# Quantized int8_convrot files are intentionally excluded so quality is never degraded.
CHECKPOINT_MANIFEST: tuple[CheckpointSpec, ...] = (
    CheckpointSpec(
        key="birefnet",
        repo_id="Comfy-Org/BiRefNet",
        repo_filename="background_removal/birefnet.safetensors",
        comfy_subdir="background_removal",
        local_filename="birefnet.safetensors",
        size_bytes=444_473_596,
        sha256="9ab37426bf4de0567af6b5d21b16151357149139362e6e8992021b8ce356a154",
        license_name="MIT",
        required_for=("local_birefnet",),
    ),
    CheckpointSpec(
        key="shape_vae_bf16",
        repo_id="Comfy-Org/Pixal3D",
        repo_filename="vae/trellis_2_shape_vae_bf16.safetensors",
        comfy_subdir="vae",
        local_filename="trellis_2_shape_vae_bf16.safetensors",
        size_bytes=1_095_844_024,
        sha256="de0cb4949a76c59ee5c091a995a69bcc8c51d5aeda939f0c641a50d2a72341f4",
        license_name="MIT",
        required_for=("pixal3d", "pixal3d_multiview", "trellis2"),
    ),
    CheckpointSpec(
        key="texture_vae_bf16",
        repo_id="Comfy-Org/Pixal3D",
        repo_filename="vae/trellis_2_texture_vae_bf16.safetensors",
        comfy_subdir="vae",
        local_filename="trellis_2_texture_vae_bf16.safetensors",
        size_bytes=948_461_364,
        sha256="714e5ebf094a610e12a8e3b5175c18a62f37f6ea4218acb6073644456b73ab0e",
        license_name="MIT",
        required_for=("pixal3d", "pixal3d_multiview", "trellis2"),
    ),
    CheckpointSpec(
        key="pixal3d_bf16",
        repo_id="Comfy-Org/Pixal3D",
        repo_filename="diffusion_models/pixal3d_bf16.safetensors",
        comfy_subdir="diffusion_models",
        local_filename="pixal3d_bf16.safetensors",
        size_bytes=10_999_317_704,
        sha256="5f3cd67b7ff9104d810754bcd89e47a6c2393e41f8c0a808d0dead37802d85fe",
        license_name="MIT",
        required_for=("pixal3d", "pixal3d_multiview"),
    ),
    CheckpointSpec(
        key="pixal3d_multiview_bf16",
        repo_id="Comfy-Org/Pixal3D",
        repo_filename="diffusion_models/pixal3d_multiview_bf16.safetensors",
        comfy_subdir="diffusion_models",
        local_filename="pixal3d_multiview_bf16.safetensors",
        size_bytes=10_999_317_704,
        sha256="302d00adb453f089c87ea083ebde2c9087bc259170d17910136ad1d8231f49a3",
        license_name="MIT",
        required_for=("pixal3d_multiview",),
    ),
    CheckpointSpec(
        key="dino_v3_L_naf_fp32",
        repo_id="Comfy-Org/Pixal3D",
        repo_filename="clip_vision/dino_v3_L_naf_fp32.safetensors",
        comfy_subdir="clip_vision",
        local_filename="dino_v3_L_naf_fp32.safetensors",
        size_bytes=1_215_214_176,
        sha256="4ad2ec4e0879a5b5b04cd97325cc37da954a7b6edca5170b86510f17f2b2290f",
        license_name="DINOv3 License + Apache-2.0 (NAF)",
        required_for=("pixal3d", "pixal3d_multiview"),
    ),
    CheckpointSpec(
        key="moge_2_vitl_normal_fp16",
        repo_id="Comfy-Org/MoGe",
        repo_filename="geometry_estimation/moge_2_vitl_normal_fp16.safetensors",
        comfy_subdir="geometry_estimation",
        local_filename="moge_2_vitl_normal_fp16.safetensors",
        size_bytes=661_859_924,
        sha256="cb1a692d03235671e959e81360d7b4d9f44aefadb1f852d6ca6aa17799d5e31f",
        license_name="MIT",
        required_for=("pixal3d", "pixal3d_multiview"),
    ),
    CheckpointSpec(
        key="trellis_2_bf16",
        repo_id="Comfy-Org/TRELLIS.2",
        repo_filename="diffusion_models/trellis_2_bf16.safetensors",
        comfy_subdir="diffusion_models",
        local_filename="trellis_2_bf16.safetensors",
        size_bytes=10_338_297_616,
        sha256="bf8ebe29f2d73722ca8a17b7aa65ef07650eb26d04799ae600482058f96921b5",
        license_name="MIT",
        required_for=("trellis2",),
    ),
    CheckpointSpec(
        key="dino_v3_vit_h_bf16",
        repo_id="Comfy-Org/Direct3D-v3",
        repo_filename="clip_vision/dino_v3_vit_h_bf16.safetensors",
        comfy_subdir="clip_vision",
        local_filename="dino_v3_vit_h_bf16.safetensors",
        size_bytes=1_681_247_696,
        sha256="a29ef35101a16966972a0d50732a6f3a608ff7cfffb2afa9bbe9007cb842cc53",
        license_name="DINOv3 License",
        required_for=("direct3d_v3_refine",),
    ),
    CheckpointSpec(
        key="direct3d_v3_1_1_512_bf16",
        repo_id="Comfy-Org/Direct3D-v3",
        repo_filename="diffusion_models/direct3d_v3_1.1_512_bf16.safetensors",
        comfy_subdir="diffusion_models",
        local_filename="direct3d_v3_1.1_512_bf16.safetensors",
        size_bytes=3_041_896_250,
        sha256="3a68b77e940f4a682e91f7ae588cfd82e51d9fcd9311c81bac0a5dffe4f185d4",
        license_name="MIT",
        required_for=("direct3d_v3_refine",),
    ),
    CheckpointSpec(
        key="direct3d_v3_1_1_1024_bf16",
        repo_id="Comfy-Org/Direct3D-v3",
        repo_filename="diffusion_models/direct3d_v3_1.1_1024_bf16.safetensors",
        comfy_subdir="diffusion_models",
        local_filename="direct3d_v3_1.1_1024_bf16.safetensors",
        size_bytes=3_041_896_250,
        sha256="be7c985be1f7634f482ed81cc832bc8cba8efd734e5c450b5804cbfe835c142f",
        license_name="MIT",
        required_for=("direct3d_v3_refine",),
    ),
    CheckpointSpec(
        key="direct3d_v3_1_1_1536_bf16",
        repo_id="Comfy-Org/Direct3D-v3",
        repo_filename="diffusion_models/direct3d_v3_1.1_1536_bf16.safetensors",
        comfy_subdir="diffusion_models",
        local_filename="direct3d_v3_1.1_1536_bf16.safetensors",
        size_bytes=3_041_896_250,
        sha256="5219c9d9f03b9212246c7683da1ea77cb679d340fc9f152329c42b698baae094",
        license_name="MIT",
        required_for=("direct3d_v3_refine",),
    ),
    CheckpointSpec(
        key="dino_v3_vit_l",
        repo_id="Comfy-Org/TRELLIS.2",
        repo_filename="clip_vision/dino_v3_vit_l.safetensors",
        comfy_subdir="clip_vision",
        local_filename="dino_v3_vit_l.safetensors",
        size_bytes=1_212_559_776,
        sha256="5cb785e458de7c460579082418af81f5c62380c181599344bdc60898c63468ee",
        license_name="DINOv3 License",
        required_for=("trellis2",),
    ),
    CheckpointSpec(
        key="dino_v3_vit_h_bf16",
        repo_id="Comfy-Org/Direct3D-v3",
        repo_filename="clip_vision/dino_v3_vit_h_bf16.safetensors",
        comfy_subdir="clip_vision",
        local_filename="dino_v3_vit_h_bf16.safetensors",
        size_bytes=1_681_247_696,
        sha256="a29ef35101a16966972a0d50732a6f3a608ff7cfffb2afa9bbe9007cb842cc53",
        license_name="DINOv3 License",
        required_for=("direct3d_v3_refine",),
    ),
    CheckpointSpec(
        key="direct3d_v3_1_1_512_bf16",
        repo_id="Comfy-Org/Direct3D-v3",
        repo_filename="diffusion_models/direct3d_v3_1.1_512_bf16.safetensors",
        comfy_subdir="diffusion_models",
        local_filename="direct3d_v3_1.1_512_bf16.safetensors",
        size_bytes=3_041_896_250,
        sha256="3a68b77e940f4a682e91f7ae588cfd82e51d9fcd9311c81bac0a5dffe4f185d4",
        license_name="MIT",
        required_for=("direct3d_v3_refine",),
    ),
    CheckpointSpec(
        key="direct3d_v3_1_1_1024_bf16",
        repo_id="Comfy-Org/Direct3D-v3",
        repo_filename="diffusion_models/direct3d_v3_1.1_1024_bf16.safetensors",
        comfy_subdir="diffusion_models",
        local_filename="direct3d_v3_1.1_1024_bf16.safetensors",
        size_bytes=3_041_896_250,
        sha256="be7c985be1f7634f482ed81cc832bc8cba8efd734e5c450b5804cbfe835c142f",
        license_name="MIT",
        required_for=("direct3d_v3_refine",),
    ),
    CheckpointSpec(
        key="direct3d_v3_1_1_1536_bf16",
        repo_id="Comfy-Org/Direct3D-v3",
        repo_filename="diffusion_models/direct3d_v3_1.1_1536_bf16.safetensors",
        comfy_subdir="diffusion_models",
        local_filename="direct3d_v3_1.1_1536_bf16.safetensors",
        size_bytes=3_041_896_250,
        sha256="5219c9d9f03b9212246c7683da1ea77cb679d340fc9f152329c42b698baae094",
        license_name="MIT",
        required_for=("direct3d_v3_refine",),
    ),
)

FORBIDDEN_QUANTIZED_PATTERNS = ("int8", "fp8", "nf4", "gguf", "awq", "gptq")


@dataclass(frozen=True)
class StudioPaths:
    root: Path
    db_dir: Path
    db_file: Path
    auth_dir: Path
    hf_token_file: Path
    cache_dir: Path
    birefnet_dir: Path
    checkpoints_mirror_dir: Path
    intermediates_cache_dir: Path
    worker_bundle_file: Path
    manifest_cache_file: Path
    uploads_dir: Path
    assets_dir: Path
    comfyui_src_dir: Path
    frontend_dist_dir: Path

    @classmethod
    def from_env(cls, root_override: Path | None = None) -> "StudioPaths":
        root = root_override or Path(os.environ.get("STUDIO_DATA_DIR", "./data")).resolve()
        comfy_src = Path(os.environ.get("COMFYUI_SRC_DIR", "/opt/comfyui_src"))
        frontend_dist = Path(os.environ.get("FRONTEND_DIST_DIR", "/app/frontend_dist"))
        paths = cls(
            root=root,
            db_dir=root / "db",
            db_file=root / "db" / "studio.sqlite3",
            auth_dir=root / "auth",
            hf_token_file=root / "auth" / "hf_token",
            cache_dir=root / "cache",
            birefnet_dir=root / "cache" / "birefnet",
            checkpoints_mirror_dir=root / "cache" / "checkpoints",
            intermediates_cache_dir=root / "cache" / "intermediates",
            worker_bundle_file=root / "cache" / "worker_bundle.tar.zst",
            manifest_cache_file=root / "cache" / "hf_preflight.json",
            uploads_dir=root / "uploads",
            assets_dir=root / "assets",
            comfyui_src_dir=comfy_src,
            frontend_dist_dir=frontend_dist,
        )
        for d in (
            paths.root,
            paths.db_dir,
            paths.auth_dir,
            paths.auth_dir / "xdg_config",
            paths.auth_dir / "xdg_data",
            paths.root / "home",
            paths.cache_dir,
            paths.birefnet_dir,
            paths.checkpoints_mirror_dir,
            paths.intermediates_cache_dir,
            paths.uploads_dir,
            paths.assets_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)
        return paths


def checkpoints_for_model(model: ModelId, *, include_direct3d_refine: bool = False) -> list[CheckpointSpec]:
    specs = [s for s in CHECKPOINT_MANIFEST if model in s.required_for]
    if include_direct3d_refine:
        seen = {s.key for s in specs}
        for s in CHECKPOINT_MANIFEST:
            if "direct3d_v3_refine" in s.required_for and s.key not in seen:
                specs.append(s)
                seen.add(s.key)
    for s in specs:
        low = s.local_filename.lower()
        if any(pat in low for pat in FORBIDDEN_QUANTIZED_PATTERNS):
            raise ValueError(f"Forbidden quantized checkpoint detected in manifest: {s.local_filename}")
    return specs
