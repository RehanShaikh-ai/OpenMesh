export type ToneMappingMode = "aces" | "agx" | "neutral" | "reinhard" | "linear";
export type WindowDetectionMode = "auto" | "alpha_glass" | "dark_recess" | "all";
export type TransparencyMode = "auto" | "opaque" | "mask" | "blend";
export type CompareMode = "off" | "split" | "before";
export type LookUiMode = "simple" | "advanced";
export type SurfaceKey = "glass" | "stone" | "metal" | "foliage" | "windows";

export interface SurfaceOverrideConfig {
  enabled: boolean;
  threshold: number;
  softness: number;
  brightness: number;
  albedoTint: string;
  albedoStrength: number;
  roughnessOffset: number;
  metalnessOffset: number;
  glassRoughness?: number;
  emissiveColor?: string;
  emissiveIntensity?: number;
  seedColor?: [number, number, number] | null;
  seedRoughness?: number | null;
  seedMetalness?: number | null;
}

export type SurfaceOverridesMap = Record<SurfaceKey, SurfaceOverrideConfig>;

export interface LookLightingConfig {
  keyColor: string;
  keyIntensity: number;
  keyAzimuthDeg: number;
  keyElevationDeg: number;
  fillColor: string;
  fillIntensity: number;
  rimColor: string;
  rimIntensity: number;
  rimAzimuthDeg: number;
  rimElevationDeg: number;
  hemiSkyColor: string;
  hemiGroundColor: string;
  hemiIntensity: number;
  envIntensity: number;
  envRotationDeg: number;
  backgroundColor: string;
  showGrid: boolean;
}

export interface LookContactShadowConfig {
  enabled: boolean;
  opacity: number;
  blur: number;
  spread: number;
  aoEnhance: number;
  castDirectionalShadows: boolean;
  shadowSoftness: number;
}

export interface LookWindowEmissiveConfig {
  enabled: boolean;
  color: string;
  intensity: number;
  detectionMode: WindowDetectionMode;
  darkThreshold: number;
}

export interface LookGlassMaterialConfig {
  enabled: boolean;
  opacity: number;
  roughness: number;
  ior: number;
  transmission: number;
  tintColor: string;
  tintStrength: number;
}

export interface LookMaterialRefinementConfig {
  roughnessScale: number;
  roughnessOffset: number;
  metalnessScale: number;
  metalnessOffset: number;
  normalStrength: number;
  aoMapIntensity: number;
  specularIntensity: number;
  clearcoat: number;
  clearcoatRoughness: number;
  ior: number;
  sheen: number;
  albedoBrightness: number;
  albedoContrast: number;
  albedoSaturation: number;
  albedoWarmth: number;
  transparencyMode?: TransparencyMode;
  alphaCutoff?: number;
}

export interface LookPostProcessingConfig {
  toneMapping: ToneMappingMode;
  exposure: number;
  contrast: number;
  saturation: number;
  whiteBalanceTemp: number;
  whiteBalanceTint: number;
  bloomEnabled: boolean;
  bloomStrength: number;
  bloomThreshold: number;
  bloomRadius: number;
  vignetteEnabled: boolean;
  vignetteIntensity: number;
  vignetteSmoothness: number;
}

export interface LookConfig {
  uiMode?: LookUiMode;
  presetStrength: number;
  adaptivePreset: boolean;
  lighting: LookLightingConfig;
  contactShadow: LookContactShadowConfig;
  windowEmissive: LookWindowEmissiveConfig;
  glassMaterial: LookGlassMaterialConfig;
  materialRefinement: LookMaterialRefinementConfig;
  postProcessing: LookPostProcessingConfig;
  surfaceOverrides: SurfaceOverridesMap;
}

export interface SimpleLookControls {
  warmth: number; // -1..1
  brightness: number; // -1..1
  shadowSoftness: number; // 0..1
  glossiness: number; // -1..1
  visualDepth: number; // 0..1
  interiorGlow: number; // 0..1
}

export interface AssetLookProfile {
  meanLuminance: number;
  p10Luminance: number;
  p90Luminance: number;
  contrastSpan: number;
  meanSaturation: number;
  medianRoughness: number;
  medianMetalness: number;
  semiTransparentRatio: number;
  darkRecessRatio: number;
  foliageRatio: number;
  aspectRatio: number;
  geometryProfile?: string;
}

export interface PickedSurfaceSample {
  materialName: string;
  uv: [number, number] | null;
  colorSrgb: [number, number, number];
  roughness: number;
  metalness: number;
  suggestedSurface: SurfaceKey;
}

export interface IterativeMatchProgress {
  stage: "reference" | "camera" | "optimize" | "done" | "cancelled";
  iteration: number;
  maxIterations: number;
  initialLoss: number;
  currentLoss: number;
  alignedCamera?: { azimuthDeg: number; elevationDeg: number };
  silhouetteIoU?: number;
  cameraMode?: "auto" | "manual";
  cameraAlignmentUncertain?: boolean;
}

export interface LookPresetRecord {
  id: string;
  name: string;
  description: string;
  builtin?: boolean;
  config: LookConfig;
  created_at?: number;
  updated_at?: number;
}

export interface ReferenceMatchAnalysis {
  brightness: number;
  contrast: number;
  warmth: number;
  saturation: number;
  keyAzimuthDeg: number;
  keyElevationDeg: number;
  highlightHex: string;
  shadowHex: string;
  suggestedTemp: number;
  suggestedExposure: number;
  suggestedContrast: number;
  suggestedSaturation: number;
  suggestedKeyColor: string;
  suggestedFillColor: string;
  suggestedBgColor: string;
  initialLoss?: number;
  finalLoss?: number;
  improvementPct?: number;
  regionalColorError?: number;
  shadowError?: number;
  highlightError?: number;
  contrastError?: number;
  silhouetteIoU?: number;
  iterationsRun?: number;
  alignedCamera?: { azimuthDeg: number; elevationDeg: number };
  cameraMode?: "auto" | "manual";
  cameraAlignmentUncertain?: boolean;
  rejectedRegression?: boolean;
  convergedReason?: string;
  beforePreviewUrl?: string;
  afterPreviewUrl?: string;
  referencePreviewUrl?: string;
}

export interface MaterialRefinePayload {
  roughness_scale: number;
  roughness_offset: number;
  metalness_scale: number;
  metalness_offset: number;
  normal_strength: number;
  ao_map_intensity: number;
  specular_intensity: number;
  clearcoat: number;
  clearcoat_roughness: number;
  ior: number;
  sheen: number;
  albedo_brightness: number;
  albedo_contrast: number;
  albedo_saturation: number;
  albedo_warmth: number;
  glass_enabled: boolean;
  glass_opacity: number;
  glass_roughness: number;
  glass_ior: number;
  glass_transmission: number;
  glass_tint_color: string;
  glass_tint_strength: number;
  window_emissive_enabled: boolean;
  window_emissive_color: string;
  window_emissive_intensity: number;
  window_emissive_mode: WindowDetectionMode;
  window_emissive_threshold: number;
  transparency_mode?: TransparencyMode;
  alpha_cutoff?: number;
  surface_overrides?: SurfaceOverridesMap;
}
