import * as THREE from "three";
import type { SurfaceKey, SurfaceOverrideConfig, SurfaceOverridesMap } from "./types";

export const SURFACE_KEYS: SurfaceKey[] = ["glass", "stone", "metal", "foliage", "windows"];

export const SURFACE_LABELS: Record<SurfaceKey, string> = {
  glass: "Glass & Glazing",
  stone: "Stone & Concrete",
  metal: "Metal & Trim",
  foliage: "Foliage & Greenery",
  windows: "Selective Windows",
};

export function createDefaultSurfaceOverrides(): SurfaceOverridesMap {
  return {
    glass: {
      enabled: false,
      threshold: 0.55,
      softness: 0.2,
      brightness: 1.0,
      albedoTint: "#cfe6ff",
      albedoStrength: 0.28,
      roughnessOffset: -0.35,
      metalnessOffset: 0.0,
      glassRoughness: 0.07,
      seedColor: null,
      seedRoughness: null,
      seedMetalness: null,
    },
    stone: {
      enabled: false,
      threshold: 0.52,
      softness: 0.22,
      brightness: 1.0,
      albedoTint: "#e8dfd2",
      albedoStrength: 0.0,
      roughnessOffset: 0.08,
      metalnessOffset: -0.05,
      seedColor: null,
      seedRoughness: null,
      seedMetalness: null,
    },
    metal: {
      enabled: false,
      threshold: 0.55,
      softness: 0.18,
      brightness: 1.0,
      albedoTint: "#e5ecf5",
      albedoStrength: 0.0,
      roughnessOffset: -0.18,
      metalnessOffset: 0.22,
      seedColor: null,
      seedRoughness: null,
      seedMetalness: null,
    },
    foliage: {
      enabled: false,
      threshold: 0.5,
      softness: 0.2,
      brightness: 1.0,
      albedoTint: "#6da85b",
      albedoStrength: 0.0,
      roughnessOffset: 0.1,
      metalnessOffset: -0.1,
      seedColor: null,
      seedRoughness: null,
      seedMetalness: null,
    },
    windows: {
      enabled: false,
      threshold: 0.48,
      softness: 0.2,
      brightness: 1.0,
      albedoTint: "#ffcf87",
      albedoStrength: 0.0,
      roughnessOffset: -0.25,
      metalnessOffset: 0.0,
      emissiveColor: "#ffcf87",
      emissiveIntensity: 1.5,
      seedColor: null,
      seedRoughness: null,
      seedMetalness: null,
    },
  };
}

export function srgbToLinearChannel(c: number): number {
  const x = Math.max(0, Math.min(1, c));
  return x <= 0.04045 ? x / 12.92 : Math.pow((x + 0.055) / 1.055, 2.4);
}

export function linearToSrgbChannel(c: number): number {
  const x = Math.max(0, Math.min(1, c));
  return x <= 0.0031308 ? x * 12.92 : 1.055 * Math.pow(x, 1 / 2.4) - 0.055;
}

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

export function readTexturePixelsDownsampled(
  tex: THREE.Texture | null | undefined,
  w: number,
  h: number
): Uint8ClampedArray | null {
  if (!tex || !tex.image) return null;
  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d");
  if (!ctx) return null;
  ctx.drawImage(tex.image as CanvasImageSource, 0, 0, w, h);
  return ctx.getImageData(0, 0, w, h).data;
}

/**
 * Compute soft [0..1] per-pixel surface mask matching backend `_compute_surface_mask`.
 */
export function computeSurfaceMaskBuffer(
  surfaceKey: SurfaceKey,
  bcPixels: Uint8ClampedArray,
  mrPixels: Uint8ClampedArray | null,
  cfg: SurfaceOverrideConfig,
  pixelCount: number
): Float32Array {
  const mask = new Float32Array(pixelCount);
  const threshold = clamp(cfg.threshold ?? 0.5, 0.05, 0.95);
  const softness = clamp(cfg.softness ?? 0.2, 0.02, 0.6);
  const seed = cfg.seedColor;
  const hasSeed = Array.isArray(seed) && seed.length >= 3;
  const sr = hasSeed ? seed[0] : 0;
  const sg = hasSeed ? seed[1] : 0;
  const sb = hasSeed ? seed[2] : 0;
  const tol = 0.12 + threshold * 0.35;

  for (let p = 0; p < pixelCount; p++) {
    const i = p * 4;
    const r = bcPixels[i] / 255;
    const g = bcPixels[i + 1] / 255;
    const b = bcPixels[i + 2] / 255;
    const a = bcPixels[i + 3] / 255;
    if (a <= 0.04) {
      mask[p] = 0;
      continue;
    }

    const lr = srgbToLinearChannel(r);
    const lg = srgbToLinearChannel(g);
    const lb = srgbToLinearChannel(b);
    const luma = 0.2126 * lr + 0.7152 * lg + 0.0722 * lb;
    const maxC = Math.max(r, g, b);
    const minC = Math.min(r, g, b);
    const sat = maxC > 1e-4 ? (maxC - minC) / maxC : 0;

    const rough = mrPixels ? mrPixels[i + 1] / 255 : 0.7;
    const metal = mrPixels ? mrPixels[i + 2] / 255 : 0.0;

    let heur = 0;
    if (surfaceKey === "glass") {
      const semi = a > 0.03 && a < 0.96 ? 1.0 : 0.0;
      const coolBias = clamp((b - r + 0.15) * 2.0, 0, 1);
      const smoothDark =
        clamp(1.0 - rough / Math.max(0.15, threshold * 0.75), 0, 1) *
        clamp((0.45 - luma) / 0.28, 0, 1);
      heur = Math.max(semi, smoothDark * (0.55 + 0.45 * coolBias));
    } else if (surfaceKey === "windows") {
      const semi = a > 0.03 && a < 0.96 ? 1.0 : 0.0;
      const darkCut = threshold * 0.24;
      const darkBand = clamp((darkCut - luma) / Math.max(0.025, softness * 0.2), 0, 1);
      const satGuard = clamp(1.0 - Math.max(0, sat - 0.35) * 2.2, 0, 1);
      const notFoliage =
        g > r * 1.06 && g > b * 1.06 || g - Math.max(r, b) > 0.025 ? 0.0 : 1.0;
      // Suppress matte stone, asphalt, and shingle/slate/terracotta roofs (rough > 0.50..0.68)
      const glossyWindowGuard = clamp((0.68 - rough) / 0.18, 0, 1);
      const notWarmRoof = r > b * 1.25 && r > g * 1.04 && rough > 0.45 ? 0.0 : 1.0;
      heur = Math.max(semi, darkBand * satGuard * notFoliage * glossyWindowGuard * notWarmRoof);
    } else if (surfaceKey === "metal") {
      heur = clamp((metal - (0.7 - threshold * 0.6)) / Math.max(0.05, softness), 0, 1);
    } else if (surfaceKey === "foliage") {
      const greenDom = g - Math.max(r, b);
      heur =
        clamp((greenDom - (0.08 - threshold * 0.06)) / Math.max(0.03, softness * 0.25), 0, 1) *
        clamp((sat - 0.15) / 0.2, 0, 1) *
        clamp(1.0 - metal * 1.5, 0, 1);
    } else if (surfaceKey === "stone") {
      const matte = clamp((rough - (0.8 - threshold * 0.45)) / Math.max(0.05, softness), 0, 1);
      const lowSat = clamp((0.38 - sat) / 0.2, 0, 1);
      const nonMetal = clamp(1.0 - metal * 2.0, 0, 1);
      const midVal = clamp((luma - 0.06) / 0.12, 0, 1);
      heur = matte * lowSat * nonMetal * midVal;
    }

    if (hasSeed) {
      const dist = Math.hypot(r - sr, g - sg, b - sb);
      const seedMask = clamp(1.0 - (dist - tol * 0.45) / Math.max(0.05, softness + tol * 0.55), 0, 1);
      mask[p] = clamp(0.65 * seedMask + 0.35 * heur, 0, 1);
    } else {
      mask[p] = clamp(heur, 0, 1);
    }
  }

  return mask;
}

export function classifyPickedSurface(
  colorSrgb: [number, number, number],
  roughness: number,
  metalness: number,
  materialName = ""
): SurfaceKey {
  const [r, g, b] = colorSrgb;
  if (/(window|glass|pane|glaz)/i.test(materialName)) return "glass";
  if (metalness > 0.48) return "metal";
  const greenDom = g - Math.max(r, b);
  if (greenDom > 0.06 && metalness < 0.25) return "foliage";
  const luma = 0.2126 * srgbToLinearChannel(r) + 0.7152 * srgbToLinearChannel(g) + 0.0722 * srgbToLinearChannel(b);
  if (luma < 0.09 && roughness < 0.55) return "windows";
  if (roughness < 0.32 && b >= r) return "glass";
  return "stone";
}
