import {
  MAX_QUALITY_DEFAULTS,
  type GenerationParams,
  type GenerationPresetRecord,
  type GeometryProfile,
  type ModelId,
} from "../types";

export const ALL_MODELS: ModelId[] = ["pixal3d", "pixal3d_multiview", "trellis2"];

export const BUILTIN_GENERATION_PRESETS: GenerationPresetRecord[] = [
  {
    id: "draft",
    name: "Draft",
    description: "Fast 1024 grid & 1K PBR pass for quick silhouette checks",
    builtin: true,
    compatible_models: [...ALL_MODELS],
    params: {
      ...MAX_QUALITY_DEFAULTS,
      resolution: 1024,
      texture_size: 1024,
      max_num_tokens: 49152,
      target_faces: 250_000,
      structure_steps: 8,
      structure_cfg: 7.0,
      shape_512_steps: 12,
      shape_512_cfg: 7.0,
      shape_hr_steps: 8,
      shape_hr_cfg: 7.0,
      texture_steps: 8,
      texture_cfg: 1.0,
      remesh_resolution: 512,
      bake_normal_map: true,
      bake_ao_map: false,
      ao_samples: 32,
      strict_resolution: false,
      preserve_alpha: true,
      alpha_mode: "AUTO",
      geometry_profile: "default",
      crease_angle: 180,
      uv_segmenter: "pec",
      uv_padding: 1,
      cache_intermediates: true,
      multiview_fov: 20.0,
    },
  },
  {
    id: "balanced",
    name: "Balanced",
    description: "Balanced 1280 grid, 2K PBR maps, and 500k faces",
    builtin: true,
    compatible_models: [...ALL_MODELS],
    params: {
      ...MAX_QUALITY_DEFAULTS,
      resolution: 1280,
      texture_size: 2048,
      max_num_tokens: 65536,
      target_faces: 500_000,
      structure_steps: 10,
      structure_cfg: 7.5,
      shape_512_steps: 16,
      shape_512_cfg: 7.5,
      shape_hr_steps: 10,
      shape_hr_cfg: 7.5,
      texture_steps: 10,
      texture_cfg: 1.0,
      remesh_resolution: 640,
      bake_normal_map: true,
      bake_ao_map: true,
      ao_samples: 48,
      strict_resolution: false,
      preserve_alpha: true,
      alpha_mode: "AUTO",
      geometry_profile: "default",
      crease_angle: 180,
      uv_segmenter: "pec",
      uv_padding: 1,
      cache_intermediates: true,
      multiview_fov: 20.0,
    },
  },
  {
    id: "maximum_quality",
    name: "Maximum Quality",
    description: "Full 1536 grid, 4K PBR textures, 1M faces, full AO & normals",
    builtin: true,
    compatible_models: [...ALL_MODELS],
    params: {
      ...MAX_QUALITY_DEFAULTS,
      resolution: 1536,
      texture_size: 4096,
      max_num_tokens: 65536,
      target_faces: 1_000_000,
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
      crease_angle: 180,
      uv_segmenter: "pec",
      uv_padding: 1,
      cache_intermediates: true,
      multiview_fov: 20.0,
    },
  },
  {
    id: "architectural",
    name: "Architectural",
    description: "Hard-surface profile, 40° creases, 96k token budget, crisp edges",
    builtin: true,
    compatible_models: [...ALL_MODELS],
    params: {
      ...MAX_QUALITY_DEFAULTS,
      resolution: 1536,
      texture_size: 4096,
      max_num_tokens: 98304,
      target_faces: 1_000_000,
      structure_steps: 12,
      structure_cfg: 7.5,
      shape_512_steps: 20,
      shape_512_cfg: 7.5,
      shape_hr_steps: 16,
      shape_hr_cfg: 7.5,
      texture_steps: 16,
      texture_cfg: 1.0,
      remesh_resolution: 896,
      bake_normal_map: true,
      bake_ao_map: true,
      ao_samples: 64,
      strict_resolution: false,
      preserve_alpha: true,
      alpha_mode: "AUTO",
      geometry_profile: "hard_surface",
      crease_angle: 40,
      uv_segmenter: "pec",
      uv_padding: 4,
      cache_intermediates: true,
      multiview_fov: 20.0,
    },
  },
  {
    id: "organic",
    name: "Organic",
    description: "Smooth 180° normals, adaptive UV charts, balanced 800k topology",
    builtin: true,
    compatible_models: [...ALL_MODELS],
    params: {
      ...MAX_QUALITY_DEFAULTS,
      resolution: 1536,
      texture_size: 4096,
      max_num_tokens: 65536,
      target_faces: 800_000,
      structure_steps: 12,
      structure_cfg: 7.5,
      shape_512_steps: 20,
      shape_512_cfg: 7.5,
      shape_hr_steps: 14,
      shape_hr_cfg: 7.5,
      texture_steps: 14,
      texture_cfg: 1.0,
      remesh_resolution: 768,
      bake_normal_map: true,
      bake_ao_map: true,
      ao_samples: 64,
      strict_resolution: false,
      preserve_alpha: true,
      alpha_mode: "AUTO",
      geometry_profile: "organic",
      crease_angle: 180,
      uv_segmenter: "adaptive",
      uv_padding: 2,
      cache_intermediates: true,
      multiview_fov: 20.0,
    },
  },
];

export const HARD_SURFACE_STATUS = "Under refinement — known topology issues";
export const HARD_SURFACE_WARNING = `Hard Surface is under refinement due to known topology issues. Choose Default or Organic.`;

export function profileDefaultsFor(profile: GeometryProfile = "default"): {
  crease_angle: number;
  uv_segmenter: "pec" | "adaptive";
  uv_padding: number;
} {
  if (profile === "hard_surface") {
    return { crease_angle: 40, uv_segmenter: "pec", uv_padding: 4 };
  }
  if (profile === "organic") {
    return { crease_angle: 180, uv_segmenter: "pec", uv_padding: 2 };
  }
  return { crease_angle: 180, uv_segmenter: "pec", uv_padding: 1 };
}

/**
 * Extract a clean, complete GenerationParams object from arbitrary job/preset params (stripping internal `_` keys).
 */
export function sanitizeGenerationParams(raw?: Partial<GenerationParams> | Record<string, unknown> | null): GenerationParams {
  const src = (raw || {}) as Record<string, unknown>;
  const profile = (
    src.geometry_profile === "hard_surface" || src.geometry_profile === "organic"
      ? src.geometry_profile
      : "default"
  ) as GeometryProfile;
  const pDef = profileDefaultsFor(profile);

  const num = (k: keyof GenerationParams, fallback: number): number => {
    const v = src[k];
    return typeof v === "number" && Number.isFinite(v) ? v : fallback;
  };
  const bool = (k: keyof GenerationParams, fallback: boolean): boolean => {
    const v = src[k];
    return typeof v === "boolean" ? v : fallback;
  };

  return {
    resolution: num("resolution", MAX_QUALITY_DEFAULTS.resolution),
    texture_size: num("texture_size", MAX_QUALITY_DEFAULTS.texture_size),
    max_num_tokens: num("max_num_tokens", MAX_QUALITY_DEFAULTS.max_num_tokens),
    target_faces: num("target_faces", MAX_QUALITY_DEFAULTS.target_faces),
    seed: num("seed", MAX_QUALITY_DEFAULTS.seed),
    structure_steps: num("structure_steps", MAX_QUALITY_DEFAULTS.structure_steps),
    structure_cfg: num("structure_cfg", MAX_QUALITY_DEFAULTS.structure_cfg),
    shape_512_steps: num("shape_512_steps", MAX_QUALITY_DEFAULTS.shape_512_steps),
    shape_512_cfg: num("shape_512_cfg", MAX_QUALITY_DEFAULTS.shape_512_cfg),
    shape_hr_steps: num("shape_hr_steps", MAX_QUALITY_DEFAULTS.shape_hr_steps),
    shape_hr_cfg: num("shape_hr_cfg", MAX_QUALITY_DEFAULTS.shape_hr_cfg),
    texture_steps: num("texture_steps", MAX_QUALITY_DEFAULTS.texture_steps),
    texture_cfg: num("texture_cfg", MAX_QUALITY_DEFAULTS.texture_cfg),
    remesh_resolution: num("remesh_resolution", MAX_QUALITY_DEFAULTS.remesh_resolution),
    bake_normal_map: bool("bake_normal_map", MAX_QUALITY_DEFAULTS.bake_normal_map),
    bake_ao_map: bool("bake_ao_map", MAX_QUALITY_DEFAULTS.bake_ao_map),
    ao_samples: num("ao_samples", MAX_QUALITY_DEFAULTS.ao_samples),
    strict_resolution: bool("strict_resolution", MAX_QUALITY_DEFAULTS.strict_resolution),
    preserve_alpha: bool("preserve_alpha", MAX_QUALITY_DEFAULTS.preserve_alpha),
    alpha_mode:
      src.alpha_mode === "BLEND" || src.alpha_mode === "MASK" || src.alpha_mode === "OPAQUE"
        ? src.alpha_mode
        : "AUTO",
    geometry_profile: profile,
    crease_angle: src.crease_angle === null || src.crease_angle === undefined ? pDef.crease_angle : Number(src.crease_angle),
    uv_segmenter:
      src.uv_segmenter === "adaptive" || src.uv_segmenter === "pec"
        ? src.uv_segmenter
        : pDef.uv_segmenter,
    uv_padding: src.uv_padding === null || src.uv_padding === undefined ? pDef.uv_padding : Number(src.uv_padding),
    cache_intermediates: bool("cache_intermediates", true),
    multiview_fov: num("multiview_fov", 20.0),
  };
}

const COMPARED_KEYS: Array<keyof GenerationParams> = [
  "resolution",
  "texture_size",
  "max_num_tokens",
  "target_faces",
  "structure_steps",
  "structure_cfg",
  "shape_512_steps",
  "shape_512_cfg",
  "shape_hr_steps",
  "shape_hr_cfg",
  "texture_steps",
  "texture_cfg",
  "remesh_resolution",
  "bake_normal_map",
  "bake_ao_map",
  "ao_samples",
  "strict_resolution",
  "preserve_alpha",
  "alpha_mode",
  "geometry_profile",
  "crease_angle",
  "uv_segmenter",
  "uv_padding",
  "cache_intermediates",
  "multiview_fov",
];

export function isGenerationPresetModified(
  current: GenerationParams,
  preset: GenerationPresetRecord | null | undefined,
  randomSeed: boolean
): boolean {
  if (!preset) return true;
  const a = sanitizeGenerationParams(current);
  const b = sanitizeGenerationParams(preset.params);
  for (const k of COMPARED_KEYS) {
    const va = a[k];
    const vb = b[k];
    if (typeof va === "number" && typeof vb === "number") {
      if (Math.abs(va - vb) > 1e-4) return true;
    } else if (va !== vb) {
      return true;
    }
  }
  if (!randomSeed && a.seed !== b.seed) {
    return true;
  }
  return false;
}

export interface ModelCompatibilityResult {
  compatible: boolean;
  warnings: string[];
}

/**
 * Validate preset/params against the active model WITHOUT mutating or silently overriding user settings.
 */
export function validateGenerationPresetForModel(
  model: ModelId,
  params: GenerationParams,
  preset?: GenerationPresetRecord | null
): ModelCompatibilityResult {
  const warnings: string[] = [];
  let compatible = true;

  if (preset && preset.compatible_models?.length && !preset.compatible_models.includes(model)) {
    compatible = false;
    warnings.push(
      `Preset "${preset.name}" is marked for ${preset.compatible_models.join(", ")} (current model: ${model}). Settings preserved without override.`
    );
  }

  if (model !== "pixal3d_multiview" && params.multiview_fov !== undefined && Math.abs(params.multiview_fov - 20.0) > 1e-3) {
    warnings.push(
      `Multiview FoV (${params.multiview_fov}°) applies only to Pixal3D Multiview and will be ignored by ${model}.`
    );
  }

  if (params.strict_resolution && params.resolution >= 1536 && params.max_num_tokens < 65536) {
    warnings.push(
      `Strict resolution at ${params.resolution} with ${params.max_num_tokens.toLocaleString()} token budget may fail if the sparse grid exceeds budget.`
    );
  }

  return { compatible, warnings };
}
