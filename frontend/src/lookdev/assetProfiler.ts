import * as THREE from "three";
import { cloneLookConfig } from "./presets";
import { srgbToLinearChannel } from "./surfaceMasks";
import type { AssetLookProfile, LookConfig } from "./types";

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

function hexToRgb(hex: string): [number, number, number] {
  const clean = hex.replace("#", "");
  if (clean.length !== 6) return [1, 1, 1];
  return [
    parseInt(clean.slice(0, 2), 16) / 255,
    parseInt(clean.slice(2, 4), 16) / 255,
    parseInt(clean.slice(4, 6), 16) / 255,
  ];
}

function lerpHex(a: string, b: string, t: number): string {
  const [ar, ag, ab] = hexToRgb(a);
  const [br, bg, bb] = hexToRgb(b);
  const toByte = (v: number) => Math.round(clamp(v, 0, 1) * 255).toString(16).padStart(2, "0");
  return `#${toByte(lerp(ar, br, t))}${toByte(lerp(ag, bg, t))}${toByte(lerp(ab, bb, t))}`;
}

export const DEFAULT_ASSET_PROFILE: AssetLookProfile = {
  meanLuminance: 0.24,
  p10Luminance: 0.04,
  p90Luminance: 0.58,
  contrastSpan: 0.54,
  meanSaturation: 0.22,
  medianRoughness: 0.72,
  medianMetalness: 0.08,
  semiTransparentRatio: 0,
  darkRecessRatio: 0.14,
  foliageRatio: 0.02,
  aspectRatio: 1.0,
};

/**
 * Sample loaded Three.js scene textures and bounding proportions to characterize an asset.
 */
export function profileAssetFromScene(
  root: THREE.Object3D,
  geometryProfile?: string
): AssetLookProfile {
  const box = new THREE.Box3().setFromObject(root);
  const size = box.getSize(new THREE.Vector3());
  const aspectRatio = size.y / Math.max(1e-4, Math.max(size.x, size.z));

  const lumas: number[] = [];
  const roughs: number[] = [];
  const metals: number[] = [];
  let satSum = 0;
  let semiCount = 0;
  let darkRecessCount = 0;
  let foliageCount = 0;
  let sampleCount = 0;

  const seenMaps = new Set<string>();
  root.traverse((obj) => {
    if (!(obj as THREE.Mesh).isMesh) return;
    const mesh = obj as THREE.Mesh;
    const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
    for (const m of mats) {
      const std = m as THREE.MeshStandardMaterial;
      if (!std) continue;
      if (std.map?.image && !seenMaps.has(std.map.uuid)) {
        seenMaps.add(std.map.uuid);
        const canvas = document.createElement("canvas");
        const sz = 96;
        canvas.width = sz;
        canvas.height = sz;
        const ctx = canvas.getContext("2d");
        if (ctx) {
          ctx.drawImage(std.map.image as CanvasImageSource, 0, 0, sz, sz);
          const data = ctx.getImageData(0, 0, sz, sz).data;
          let mrData: Uint8ClampedArray | null = null;
          if (std.roughnessMap?.image) {
            const mCanvas = document.createElement("canvas");
            mCanvas.width = sz;
            mCanvas.height = sz;
            const mCtx = mCanvas.getContext("2d");
            if (mCtx) {
              mCtx.drawImage(std.roughnessMap.image as CanvasImageSource, 0, 0, sz, sz);
              mrData = mCtx.getImageData(0, 0, sz, sz).data;
            }
          }
          for (let i = 0; i < data.length; i += 4) {
            const a = data[i + 3] / 255;
            if (a < 0.04) continue;
            if (a < 0.96) semiCount++;
            const r = data[i] / 255;
            const g = data[i + 1] / 255;
            const b = data[i + 2] / 255;
            const lr = srgbToLinearChannel(r);
            const lg = srgbToLinearChannel(g);
            const lb = srgbToLinearChannel(b);
            const luma = 0.2126 * lr + 0.7152 * lg + 0.0722 * lb;
            const maxC = Math.max(r, g, b);
            const minC = Math.min(r, g, b);
            const sat = maxC > 1e-4 ? (maxC - minC) / maxC : 0;

            lumas.push(luma);
            satSum += sat;
            if (luma < 0.07 && sat < 0.45) darkRecessCount++;
            if (g - Math.max(r, b) > 0.06 && sat > 0.16) foliageCount++;
            if (mrData) {
              roughs.push((mrData[i + 1] / 255) * (std.roughness ?? 1));
              metals.push((mrData[i + 2] / 255) * (std.metalness ?? 1));
            } else {
              roughs.push(std.roughness ?? 0.7);
              metals.push(std.metalness ?? 0.0);
            }
            sampleCount++;
          }
        }
      } else if (!std.map) {
        const luma = 0.2126 * std.color.r + 0.7152 * std.color.g + 0.0722 * std.color.b;
        lumas.push(luma);
        roughs.push(std.roughness ?? 0.7);
        metals.push(std.metalness ?? 0.0);
        sampleCount++;
      }
    }
  });

  if (sampleCount < 8) {
    return { ...DEFAULT_ASSET_PROFILE, aspectRatio, geometryProfile };
  }

  lumas.sort((a, b) => a - b);
  roughs.sort((a, b) => a - b);
  metals.sort((a, b) => a - b);
  const meanLuminance = lumas.reduce((s, v) => s + v, 0) / lumas.length;
  const p10Luminance = lumas[Math.floor(lumas.length * 0.1)];
  const p90Luminance = lumas[Math.floor(lumas.length * 0.9)];

  return {
    meanLuminance,
    p10Luminance,
    p90Luminance,
    contrastSpan: clamp(p90Luminance - p10Luminance, 0.05, 0.95),
    meanSaturation: satSum / sampleCount,
    medianRoughness: roughs[Math.floor(roughs.length * 0.5)] ?? 0.7,
    medianMetalness: metals[Math.floor(metals.length * 0.5)] ?? 0.08,
    semiTransparentRatio: semiCount / sampleCount,
    darkRecessRatio: darkRecessCount / sampleCount,
    foliageRatio: foliageCount / sampleCount,
    aspectRatio,
    geometryProfile,
  };
}

/**
 * Adapt any preset to the asset's measured albedo brightness, roughness, metalness, and glass/window ratios.
 */
export function adaptPresetToAsset(
  presetCfg: LookConfig,
  profile: AssetLookProfile | null | undefined
): LookConfig {
  const out = cloneLookConfig(presetCfg);
  if (!profile || !out.adaptivePreset) return out;

  // 1. Compensate exposure gently for unusually dark or bright assets (target linear mean ~0.24)
  const lumRatio = clamp(0.24 / Math.max(0.08, profile.meanLuminance), 0.78, 1.32);
  out.postProcessing.exposure = clamp(out.postProcessing.exposure * lerp(1.0, lumRatio, 0.55), 0.7, 1.65);

  // 2. Contrast balancing: boost gently on low-contrast scans, tame on harsh-contrast scans
  const contrastAdj = clamp(0.46 / Math.max(0.18, profile.contrastSpan), 0.88, 1.15);
  out.postProcessing.contrast = clamp(out.postProcessing.contrast * lerp(1.0, contrastAdj, 0.45), 0.78, 1.35);

  // 3. Tame IBL / key light when median roughness is already very glossy or asset is high-metalness
  if (profile.medianRoughness < 0.42) {
    out.lighting.envIntensity = clamp(out.lighting.envIntensity * 0.86, 0.55, 1.35);
    out.materialRefinement.roughnessOffset = clamp(out.materialRefinement.roughnessOffset + 0.04, -0.5, 0.5);
  } else if (profile.medianRoughness > 0.84 && profile.geometryProfile !== "organic") {
    out.materialRefinement.roughnessScale = clamp(out.materialRefinement.roughnessScale * 0.94, 0.5, 1.8);
  }

  if (profile.medianMetalness > 0.35) {
    out.lighting.envIntensity = clamp(out.lighting.envIntensity * 1.08, 0.6, 1.4);
  }

  // 4. Adaptive window threshold from dark recess quantile so night/interior glow hits windows, not walls
  if (profile.semiTransparentRatio > 0.005) {
    out.windowEmissive.detectionMode = "alpha_glass";
  } else {
    out.windowEmissive.darkThreshold = clamp(profile.p10Luminance * 1.5 + 0.09, 0.10, 0.34);
  }

  return out;
}

/**
 * Smoothly blend between Neutral Studio baseline and a target preset by `strength` [0..1].
 */
export function interpolateLookConfig(
  neutral: LookConfig,
  target: LookConfig,
  strength: number
): LookConfig {
  const t = clamp(strength, 0, 1);
  const out = cloneLookConfig(target);
  out.presetStrength = t;
  if (t >= 0.999) return out;
  if (t <= 0.001) {
    const base = cloneLookConfig(neutral);
    base.uiMode = target.uiMode;
    base.adaptivePreset = target.adaptivePreset;
    base.presetStrength = 0;
    return base;
  }

  const l = out.lighting;
  const nl = neutral.lighting;
  l.keyColor = lerpHex(nl.keyColor, l.keyColor, t);
  l.keyIntensity = lerp(nl.keyIntensity, l.keyIntensity, t);
  l.keyAzimuthDeg = Math.round(lerp(nl.keyAzimuthDeg, l.keyAzimuthDeg, t));
  l.keyElevationDeg = Math.round(lerp(nl.keyElevationDeg, l.keyElevationDeg, t));
  l.fillColor = lerpHex(nl.fillColor, l.fillColor, t);
  l.fillIntensity = lerp(nl.fillIntensity, l.fillIntensity, t);
  l.rimColor = lerpHex(nl.rimColor, l.rimColor, t);
  l.rimIntensity = lerp(nl.rimIntensity, l.rimIntensity, t);
  l.hemiSkyColor = lerpHex(nl.hemiSkyColor, l.hemiSkyColor, t);
  l.hemiGroundColor = lerpHex(nl.hemiGroundColor, l.hemiGroundColor, t);
  l.hemiIntensity = lerp(nl.hemiIntensity, l.hemiIntensity, t);
  l.envIntensity = lerp(nl.envIntensity, l.envIntensity, t);
  l.backgroundColor = lerpHex(nl.backgroundColor, l.backgroundColor, t);

  const cs = out.contactShadow;
  const ncs = neutral.contactShadow;
  cs.enabled = t > 0.1 ? cs.enabled : ncs.enabled;
  cs.opacity = lerp(ncs.opacity, cs.opacity, t);
  cs.aoEnhance = lerp(ncs.aoEnhance, cs.aoEnhance, t);
  cs.shadowSoftness = lerp(ncs.shadowSoftness, cs.shadowSoftness, t);

  const we = out.windowEmissive;
  const nwe = neutral.windowEmissive;
  we.enabled = t > 0.08 ? we.enabled : nwe.enabled;
  we.intensity = lerp(0, we.intensity, t);

  const gl = out.glassMaterial;
  const ngl = neutral.glassMaterial;
  gl.enabled = t > 0.15 ? gl.enabled : ngl.enabled;
  gl.tintStrength = lerp(0, gl.tintStrength, t);

  const mr = out.materialRefinement;
  const nmr = neutral.materialRefinement;
  mr.roughnessScale = lerp(nmr.roughnessScale, mr.roughnessScale, t);
  mr.roughnessOffset = lerp(nmr.roughnessOffset, mr.roughnessOffset, t);
  mr.metalnessScale = lerp(nmr.metalnessScale, mr.metalnessScale, t);
  mr.metalnessOffset = lerp(nmr.metalnessOffset, mr.metalnessOffset, t);
  mr.normalStrength = lerp(nmr.normalStrength, mr.normalStrength, t);
  mr.aoMapIntensity = lerp(nmr.aoMapIntensity, mr.aoMapIntensity, t);
  mr.specularIntensity = lerp(nmr.specularIntensity, mr.specularIntensity, t);
  mr.clearcoat = lerp(nmr.clearcoat, mr.clearcoat, t);
  mr.sheen = lerp(nmr.sheen, mr.sheen, t);
  mr.albedoBrightness = lerp(nmr.albedoBrightness, mr.albedoBrightness, t);
  mr.albedoContrast = lerp(nmr.albedoContrast, mr.albedoContrast, t);
  mr.albedoSaturation = lerp(nmr.albedoSaturation, mr.albedoSaturation, t);
  mr.albedoWarmth = lerp(nmr.albedoWarmth, mr.albedoWarmth, t);

  const pp = out.postProcessing;
  const npp = neutral.postProcessing;
  pp.exposure = lerp(npp.exposure, pp.exposure, t);
  pp.contrast = lerp(npp.contrast, pp.contrast, t);
  pp.saturation = lerp(npp.saturation, pp.saturation, t);
  pp.whiteBalanceTemp = lerp(npp.whiteBalanceTemp, pp.whiteBalanceTemp, t);
  pp.whiteBalanceTint = lerp(npp.whiteBalanceTint, pp.whiteBalanceTint, t);
  pp.bloomEnabled = t > 0.25 ? pp.bloomEnabled : npp.bloomEnabled;
  pp.bloomStrength = lerp(0, pp.bloomStrength, t);
  pp.vignetteEnabled = t > 0.2 ? pp.vignetteEnabled : npp.vignetteEnabled;
  pp.vignetteIntensity = lerp(0, pp.vignetteIntensity, t);

  return out;
}
