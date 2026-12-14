import * as THREE from "three";
import {
  computeSurfaceMaskBuffer,
  linearToSrgbChannel,
  readTexturePixelsDownsampled,
  srgbToLinearChannel,
  SURFACE_KEYS,
} from "./surfaceMasks";
import type { LookConfig, SurfaceKey, SurfaceOverrideConfig, TransparencyMode, WindowDetectionMode } from "./types";

const GLASS_NAME_RE = /(window|glass|pane|glaz)/i;
const OPAQUE_SUFFIX_RE = /_Opaque$/i;
const GLASS_SUFFIX_RE = /_Glass$/i;

export type MaterialSurfaceRole = "opaque" | "glass" | "unknown";

export function detectMaterialSurfaceRole(mat: THREE.Material | null | undefined): MaterialSurfaceRole {
  if (!mat) return "unknown";
  const role = String((mat.userData?.openmesh_surface_role as string) || "").toLowerCase();
  if (role === "opaque") return "opaque";
  if (role === "glass") return "glass";
  const name = mat.name || "";
  if (OPAQUE_SUFFIX_RE.test(name)) return "opaque";
  if (GLASS_SUFFIX_RE.test(name)) return "glass";
  return "unknown";
}

export interface MaterialBaseline {
  color: THREE.Color;
  roughness: number;
  metalness: number;
  opacity: number;
  transparent: boolean;
  alphaTest: number;
  depthWrite: boolean;
  aoMapIntensity: number;
  normalScale: THREE.Vector2;
  emissive: THREE.Color;
  emissiveIntensity: number;
  envMapIntensity: number;
  ior: number;
  specularIntensity: number;
  clearcoat: number;
  clearcoatRoughness: number;
  sheen: number;
  transmission: number;
  map: THREE.Texture | null;
  roughnessMap: THREE.Texture | null;
  metalnessMap: THREE.Texture | null;
  emissiveMap: THREE.Texture | null;
  side: THREE.Side;
  surfaceRole: MaterialSurfaceRole;
  isGlassCandidate: boolean;
}

export interface TextureAlphaStats {
  opaqueRatio: number;
  translucentRatio: number;
  cutoutRatio: number;
  midAlphaRatio: number;
}

export interface StyledMaterialCache {
  styledMaterials: Map<string, THREE.MeshPhysicalMaterial | THREE.MeshPhysicalMaterial[]>;
  baselines: WeakMap<THREE.MeshPhysicalMaterial, MaterialBaseline>;
  emissiveCache: Map<string, THREE.CanvasTexture>;
  albedoCache: Map<string, THREE.CanvasTexture>;
  mrCache: Map<string, THREE.CanvasTexture>;
  maskPreviewCache: Map<string, THREE.CanvasTexture>;
  alphaStatsCache: WeakMap<THREE.Texture, TextureAlphaStats>;
}

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function hexToLinearRgb(hex: string): [number, number, number] {
  const clean = (hex || "#ffffff").replace("#", "");
  if (clean.length !== 6) return [1, 1, 1];
  return [
    srgbToLinearChannel(parseInt(clean.slice(0, 2), 16) / 255),
    srgbToLinearChannel(parseInt(clean.slice(2, 4), 16) / 255),
    srgbToLinearChannel(parseInt(clean.slice(4, 6), 16) / 255),
  ];
}

function gradeLinearRgbTuple(
  lr: number,
  lg: number,
  lb: number,
  brightness: number,
  contrast: number,
  saturation: number,
  warmth: number
): [number, number, number] {
  let r = lr * brightness;
  let g = lg * brightness;
  let b = lb * brightness;

  if (Math.abs(contrast - 1.0) > 1e-4) {
    const pivot = 0.214;
    r = (r - pivot) * contrast + pivot;
    g = (g - pivot) * contrast + pivot;
    b = (b - pivot) * contrast + pivot;
  }

  if (Math.abs(saturation - 1.0) > 1e-4) {
    const luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    r = luma + (r - luma) * saturation;
    g = luma + (g - luma) * saturation;
    b = luma + (b - luma) * saturation;
  }

  if (Math.abs(warmth) > 1e-4) {
    r *= 1.0 + warmth * 0.24;
    g *= 1.0 + warmth * 0.04;
    b *= 1.0 - warmth * 0.24;
  }

  return [clamp(r, 0, 1), clamp(g, 0, 1), clamp(b, 0, 1)];
}

function toPhysicalClone(src: THREE.Material): {
  mat: THREE.MeshPhysicalMaterial;
  baseline: MaterialBaseline;
} {
  const std = src as THREE.MeshStandardMaterial;
  const phys = src as THREE.MeshPhysicalMaterial;
  const clone = new THREE.MeshPhysicalMaterial({
    name: src.name,
    color: std.color ? std.color.clone() : new THREE.Color(0xffffff),
    map: std.map ?? null,
    roughness: std.roughness ?? 1.0,
    metalness: std.metalness ?? 0.0,
    roughnessMap: std.roughnessMap ?? null,
    metalnessMap: std.metalnessMap ?? null,
    normalMap: std.normalMap ?? null,
    normalScale: std.normalScale ? std.normalScale.clone() : new THREE.Vector2(1, 1),
    aoMap: std.aoMap ?? null,
    aoMapIntensity: std.aoMapIntensity ?? 1.0,
    emissive: std.emissive ? std.emissive.clone() : new THREE.Color(0x000000),
    emissiveMap: std.emissiveMap ?? null,
    emissiveIntensity: std.emissiveIntensity ?? 1.0,
    transparent: Boolean(std.transparent),
    opacity: std.opacity ?? 1.0,
    alphaTest: std.alphaTest ?? 0,
    depthWrite: std.depthWrite ?? true,
    side: std.side ?? THREE.FrontSide,
    vertexColors: Boolean(std.vertexColors),
    flatShading: Boolean(std.flatShading),
    envMapIntensity: std.envMapIntensity ?? 1.0,
    ior: phys.ior ?? 1.5,
    specularIntensity: phys.specularIntensity ?? 1.0,
    clearcoat: phys.clearcoat ?? 0.0,
    clearcoatRoughness: phys.clearcoatRoughness ?? 0.15,
    sheen: phys.sheen ?? 0.0,
    transmission: phys.transmission ?? 0.0,
  });

  const surfaceRole = detectMaterialSurfaceRole(src);
  const isGlassCandidate =
    surfaceRole === "glass" ||
    (surfaceRole !== "opaque" &&
      (Boolean(std.transparent) || std.alphaTest > 0 || GLASS_NAME_RE.test(src.name || "")));

  const baseline: MaterialBaseline = {
    color: clone.color.clone(),
    roughness: clone.roughness,
    metalness: clone.metalness,
    opacity: clone.opacity,
    transparent: clone.transparent,
    alphaTest: clone.alphaTest,
    depthWrite: clone.depthWrite,
    aoMapIntensity: clone.aoMapIntensity,
    normalScale: clone.normalScale.clone(),
    emissive: clone.emissive.clone(),
    emissiveIntensity: clone.emissiveIntensity,
    envMapIntensity: clone.envMapIntensity,
    ior: clone.ior,
    specularIntensity: clone.specularIntensity,
    clearcoat: clone.clearcoat,
    clearcoatRoughness: clone.clearcoatRoughness,
    sheen: clone.sheen,
    transmission: clone.transmission,
    map: clone.map,
    roughnessMap: clone.roughnessMap,
    metalnessMap: clone.metalnessMap,
    emissiveMap: clone.emissiveMap,
    side: clone.side,
    surfaceRole,
    isGlassCandidate,
  };

  return { mat: clone, baseline };
}

export function createStyledMaterialCache(
  origMaterials: Map<string, THREE.Material | THREE.Material[]>
): StyledMaterialCache {
  const styledMaterials = new Map<string, THREE.MeshPhysicalMaterial | THREE.MeshPhysicalMaterial[]>();
  const baselines = new WeakMap<THREE.MeshPhysicalMaterial, MaterialBaseline>();

  for (const [uuid, matOrArr] of origMaterials.entries()) {
    if (Array.isArray(matOrArr)) {
      const clonedArr: THREE.MeshPhysicalMaterial[] = [];
      for (const m of matOrArr) {
        const { mat, baseline } = toPhysicalClone(m);
        baselines.set(mat, baseline);
        clonedArr.push(mat);
      }
      styledMaterials.set(uuid, clonedArr);
    } else {
      const { mat, baseline } = toPhysicalClone(matOrArr);
      baselines.set(mat, baseline);
      styledMaterials.set(uuid, mat);
    }
  }

  return {
    styledMaterials,
    baselines,
    emissiveCache: new Map(),
    albedoCache: new Map(),
    mrCache: new Map(),
    maskPreviewCache: new Map(),
    alphaStatsCache: new WeakMap(),
  };
}

export function getTextureAlphaStats(
  cache: StyledMaterialCache | null,
  tex: THREE.Texture | null
): TextureAlphaStats | null {
  if (!tex) return null;
  const cached = cache?.alphaStatsCache.get(tex);
  if (cached) return cached;
  const data = readTexturePixelsDownsampled(tex, 192, 192);
  if (!data) return null;
  const total = Math.max(1, data.length / 4);
  let opaque = 0;
  let translucent = 0;
  let cutout = 0;
  let mid = 0;
  for (let i = 3; i < data.length; i += 4) {
    const a = data[i];
    if (a >= 240) opaque++;
    else translucent++;
    if (a < 20) cutout++;
    else if (a < 230) mid++;
  }
  const stats: TextureAlphaStats = {
    opaqueRatio: opaque / total,
    translucentRatio: translucent / total,
    cutoutRatio: cutout / total,
    midAlphaRatio: mid / total,
  };
  cache?.alphaStatsCache.set(tex, stats);
  return stats;
}

export function resolveEffectiveTransparency(
  baseTransparent: boolean,
  baseOpacity: number,
  baseAlphaTest: number,
  baseDepthWrite: boolean,
  baseTransmission: number,
  map: THREE.Texture | null,
  mode: TransparencyMode,
  alphaCutoff: number,
  cache: StyledMaterialCache | null = null,
  surfaceRole: MaterialSurfaceRole = "unknown"
): { transparent: boolean; opacity: number; alphaTest: number; depthWrite: boolean; transmission: number } {
  if (mode === "opaque") {
    return { transparent: false, opacity: 1.0, alphaTest: 0, depthWrite: true, transmission: 0 };
  }
  if (mode === "mask") {
    if (surfaceRole === "opaque") {
      return { transparent: false, opacity: 1.0, alphaTest: 0, depthWrite: true, transmission: 0 };
    }
    return { transparent: false, opacity: 1.0, alphaTest: clamp(alphaCutoff, 0.05, 0.95), depthWrite: true, transmission: 0 };
  }
  if (mode === "blend") {
    return { transparent: true, opacity: baseOpacity, alphaTest: 0, depthWrite: false, transmission: baseTransmission };
  }
  // Auto: separated Opaque materials stay strictly opaque; separated Glass stays translucent without depthWrite
  if (surfaceRole === "opaque") {
    return { transparent: false, opacity: 1.0, alphaTest: 0, depthWrite: true, transmission: 0 };
  }
  if (surfaceRole === "glass") {
    return {
      transparent: baseTransparent || true,
      opacity: baseOpacity,
      alphaTest: 0,
      depthWrite: false,
      transmission: baseTransmission,
    };
  }
  // Auto (unseparated single material): prevent accidental global BLEND when < 1.5% of texels are actually translucent
  if (baseTransparent && map) {
    const stats = getTextureAlphaStats(cache, map);
    if (stats && stats.translucentRatio < 0.015) {
      return { transparent: false, opacity: 1.0, alphaTest: 0, depthWrite: true, transmission: 0 };
    }
    if (stats && stats.cutoutRatio >= 0.015 && stats.midAlphaRatio < 0.015) {
      return { transparent: false, opacity: 1.0, alphaTest: clamp(alphaCutoff, 0.05, 0.95), depthWrite: true, transmission: 0 };
    }
  }
  return {
    transparent: baseTransparent,
    opacity: baseOpacity,
    alphaTest: baseAlphaTest,
    depthWrite: baseDepthWrite,
    transmission: baseTransmission,
  };
}

export function disposeStyledMaterialCache(cache: StyledMaterialCache | null): void {
  if (!cache) return;
  for (const tex of cache.emissiveCache.values()) tex.dispose();
  cache.emissiveCache.clear();
  for (const tex of cache.albedoCache.values()) tex.dispose();
  cache.albedoCache.clear();
  for (const tex of cache.mrCache.values()) tex.dispose();
  cache.mrCache.clear();
  for (const tex of cache.maskPreviewCache.values()) tex.dispose();
  cache.maskPreviewCache.clear();
  for (const matOrArr of cache.styledMaterials.values()) {
    const mats = Array.isArray(matOrArr) ? matOrArr : [matOrArr];
    for (const m of mats) m.dispose();
  }
  cache.styledMaterials.clear();
}

function lruSet(map: Map<string, THREE.CanvasTexture>, key: string, tex: THREE.CanvasTexture, limit: number): void {
  if (map.size >= limit) {
    const firstKey = map.keys().next().value;
    if (firstKey) {
      map.get(firstKey)?.dispose();
      map.delete(firstKey);
    }
  }
  map.set(key, tex);
}

function buildSurfaceMasksForTexture(
  bcPixels: Uint8ClampedArray,
  mrTex: THREE.Texture | null,
  w: number,
  h: number,
  activeSurfaces: Array<[SurfaceKey, SurfaceOverrideConfig]>
): Array<[SurfaceKey, Float32Array, SurfaceOverrideConfig]> {
  if (!activeSurfaces.length) return [];
  const mrPixels = readTexturePixelsDownsampled(mrTex, w, h);
  const pixelCount = w * h;
  return activeSurfaces.map(([skey, cfg]) => [
    skey,
    computeSurfaceMaskBuffer(skey, bcPixels, mrPixels, cfg, pixelCount),
    cfg,
  ]);
}

function getOrBuildWindowEmissiveMask(
  cache: StyledMaterialCache,
  srcTex: THREE.Texture,
  mrTex: THREE.Texture | null,
  mode: WindowDetectionMode,
  threshold: number,
  windowSurfaceCfg?: SurfaceOverrideConfig | null
): THREE.CanvasTexture | null {
  if (!srcTex.image) return null;
  if (!windowSurfaceCfg?.enabled && mode === "all") return null;

  const surfKey = windowSurfaceCfg?.enabled ? JSON.stringify(windowSurfaceCfg) : "";
  const key = `${srcTex.uuid}:${mode}:${threshold.toFixed(2)}:${surfKey}`;
  const existing = cache.emissiveCache.get(key);
  if (existing) return existing;

  const img = srcTex.image as HTMLImageElement | HTMLCanvasElement | ImageBitmap;
  const rawW = (img as HTMLImageElement).naturalWidth || img.width || 512;
  const rawH = (img as HTMLImageElement).naturalHeight || img.height || 512;
  const w = Math.min(512, Math.max(64, rawW));
  const h = Math.min(512, Math.max(64, rawH));

  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d");
  if (!ctx) return null;
  ctx.drawImage(img as CanvasImageSource, 0, 0, w, h);
  const imgData = ctx.getImageData(0, 0, w, h);
  const d = imgData.data;

  if (windowSurfaceCfg?.enabled) {
    const mrPixels = readTexturePixelsDownsampled(mrTex, w, h);
    const maskBuf = computeSurfaceMaskBuffer("windows", d, mrPixels, windowSurfaceCfg, w * h);
    for (let p = 0; p < w * h; p++) {
      const i = p * 4;
      const v = Math.round(clamp(maskBuf[p], 0, 1) * 255);
      d[i] = v;
      d[i + 1] = v;
      d[i + 2] = v;
      d[i + 3] = 255;
    }
  } else {
    let effectiveMode = mode;
    if (effectiveMode === "auto") {
      let semiCount = 0;
      const total = w * h;
      for (let i = 0; i < d.length; i += 4) {
        const a = d[i + 3];
        if (a > 10 && a < 245) semiCount++;
      }
      effectiveMode = semiCount / Math.max(1, total) > 0.004 ? "alpha_glass" : "dark_recess";
    }

    const mrPixels = readTexturePixelsDownsampled(mrTex, w, h);
    for (let p = 0; p < w * h; p++) {
      const i = p * 4;
      const r = d[i] / 255;
      const g = d[i + 1] / 255;
      const b = d[i + 2] / 255;
      const a = d[i + 3] / 255;

      let mask = 0;
      if (effectiveMode === "alpha_glass") {
        mask = a > 0.03 && a < 0.96 ? 1.0 : 0.0;
      } else {
        const lr = srgbToLinearChannel(r);
        const lg = srgbToLinearChannel(g);
        const lb = srgbToLinearChannel(b);
        const luma = 0.2126 * lr + 0.7152 * lg + 0.0722 * lb;
        const maxC = Math.max(r, g, b);
        const minC = Math.min(r, g, b);
        const sat = maxC > 1e-4 ? (maxC - minC) / maxC : 0;
        const rough = mrPixels ? mrPixels[i + 1] / 255 : 0.7;
        const band = clamp((threshold - luma) / Math.max(0.04, threshold * 0.45), 0, 1);
        const satGuard = clamp(1.0 - Math.max(0, sat - 0.38) * 2.0, 0, 1);
        const notFoliage =
          (g > r * 1.06 && g > b * 1.06) || g - Math.max(r, b) > 0.025 ? 0.0 : 1.0;
        const glossyGuard = mrPixels ? clamp((0.68 - rough) / 0.18, 0, 1) : 1.0;
        const notWarmRoof = r > b * 1.25 && r > g * 1.04 && rough > 0.45 ? 0.0 : 1.0;
        mask = a > 0.05 ? band * satGuard * notFoliage * glossyGuard * notWarmRoof : 0;
      }

      const v = Math.round(clamp(mask, 0, 1) * 255);
      d[i] = v;
      d[i + 1] = v;
      d[i + 2] = v;
      d[i + 3] = 255;
    }
  }

  ctx.putImageData(imgData, 0, 0);
  const tex = new THREE.CanvasTexture(canvas);
  tex.flipY = srcTex.flipY;
  tex.wrapS = srcTex.wrapS;
  tex.wrapT = srcTex.wrapT;
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.needsUpdate = true;

  lruSet(cache.emissiveCache, key, tex, 10);
  return tex;
}

function getOrBuildMaskPreviewTexture(
  cache: StyledMaterialCache,
  bcTex: THREE.Texture,
  mrTex: THREE.Texture | null,
  skey: SurfaceKey,
  cfg: SurfaceOverrideConfig
): THREE.CanvasTexture | null {
  if (!bcTex.image) return null;
  const key = `preview:${bcTex.uuid}:${skey}:${JSON.stringify(cfg)}`;
  const existing = cache.maskPreviewCache.get(key);
  if (existing) return existing;

  const img = bcTex.image as HTMLImageElement | HTMLCanvasElement | ImageBitmap;
  const rawW = (img as HTMLImageElement).naturalWidth || img.width || 512;
  const rawH = (img as HTMLImageElement).naturalHeight || img.height || 512;
  const w = Math.min(512, Math.max(64, rawW));
  const h = Math.min(512, Math.max(64, rawH));

  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d");
  if (!ctx) return null;
  ctx.drawImage(img as CanvasImageSource, 0, 0, w, h);
  const imgData = ctx.getImageData(0, 0, w, h);
  const d = imgData.data;
  const mrPixels = readTexturePixelsDownsampled(mrTex, w, h);
  const mask = computeSurfaceMaskBuffer(skey, d, mrPixels, cfg, w * h);

  for (let p = 0; p < w * h; p++) {
    const i = p * 4;
    const v = Math.round(clamp(mask[p], 0, 1) * 255);
    d[i] = v;
    d[i + 1] = v;
    d[i + 2] = v;
    d[i + 3] = 255;
  }
  ctx.putImageData(imgData, 0, 0);
  const tex = new THREE.CanvasTexture(canvas);
  tex.flipY = bcTex.flipY;
  tex.wrapS = bcTex.wrapS;
  tex.wrapT = bcTex.wrapT;
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.needsUpdate = true;

  lruSet(cache.maskPreviewCache, key, tex, 8);
  return tex;
}

function getOrBuildGradedAlbedoTexture(
  cache: StyledMaterialCache,
  srcTex: THREE.Texture,
  mrTex: THREE.Texture | null,
  brightness: number,
  contrast: number,
  saturation: number,
  warmth: number,
  activeSurfaces: Array<[SurfaceKey, SurfaceOverrideConfig]>
): THREE.CanvasTexture | null {
  if (!srcTex.image) return null;
  const surfSig = activeSurfaces.length ? JSON.stringify(activeSurfaces) : "";
  const key = `${srcTex.uuid}:${brightness.toFixed(2)}:${contrast.toFixed(2)}:${saturation.toFixed(2)}:${warmth.toFixed(2)}:${surfSig}`;
  const existing = cache.albedoCache.get(key);
  if (existing) return existing;

  const img = srcTex.image as HTMLImageElement | HTMLCanvasElement | ImageBitmap;
  const rawW = (img as HTMLImageElement).naturalWidth || img.width || 1024;
  const rawH = (img as HTMLImageElement).naturalHeight || img.height || 1024;
  const scale = Math.min(1, 1024 / Math.max(rawW, rawH));
  const w = Math.max(32, Math.round(rawW * scale));
  const h = Math.max(32, Math.round(rawH * scale));

  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d");
  if (!ctx) return null;
  ctx.drawImage(img as CanvasImageSource, 0, 0, w, h);
  const imgData = ctx.getImageData(0, 0, w, h);
  const d = imgData.data;

  const masks = buildSurfaceMasksForTexture(d, mrTex, w, h, activeSurfaces);
  const maskTints = masks.map(([, , cfg]) => hexToLinearRgb(cfg.albedoTint));

  for (let p = 0; p < w * h; p++) {
    const i = p * 4;
    const lr = srgbToLinearChannel(d[i] / 255);
    const lg = srgbToLinearChannel(d[i + 1] / 255);
    const lb = srgbToLinearChannel(d[i + 2] / 255);

    let [r, g, b] = gradeLinearRgbTuple(lr, lg, lb, brightness, contrast, saturation, warmth);

    for (let mi = 0; mi < masks.length; mi++) {
      const m = masks[mi][1][p];
      if (m <= 1e-3) continue;
      const cfg = masks[mi][2];
      const [tr, tg, tb] = maskTints[mi];
      const sb = clamp(cfg.brightness ?? 1.0, 0.3, 2.0);
      const ts = clamp(cfg.albedoStrength ?? 0.0, 0, 1);
      let sr = r * sb;
      let sg = g * sb;
      let sbl = b * sb;
      if (ts > 1e-3) {
        sr = sr * (1 - ts) + sr * tr * 1.45 * ts;
        sg = sg * (1 - ts) + sg * tg * 1.45 * ts;
        sbl = sbl * (1 - ts) + sbl * tb * 1.45 * ts;
      }
      r = r * (1 - m) + clamp(sr, 0, 1) * m;
      g = g * (1 - m) + clamp(sg, 0, 1) * m;
      b = b * (1 - m) + clamp(sbl, 0, 1) * m;
    }

    d[i] = Math.round(linearToSrgbChannel(r) * 255);
    d[i + 1] = Math.round(linearToSrgbChannel(g) * 255);
    d[i + 2] = Math.round(linearToSrgbChannel(b) * 255);
  }

  ctx.putImageData(imgData, 0, 0);
  const tex = new THREE.CanvasTexture(canvas);
  tex.flipY = srcTex.flipY;
  tex.wrapS = srcTex.wrapS;
  tex.wrapT = srcTex.wrapT;
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.needsUpdate = true;

  lruSet(cache.albedoCache, key, tex, 6);
  return tex;
}

function getOrBuildGradedMRTexture(
  cache: StyledMaterialCache,
  mrTex: THREE.Texture,
  bcTex: THREE.Texture | null,
  roughScale: number,
  roughOffset: number,
  metalScale: number,
  metalOffset: number,
  baseRough: number,
  baseMetal: number,
  overrideRoughness: number | null,
  activeSurfaces: Array<[SurfaceKey, SurfaceOverrideConfig]>
): THREE.CanvasTexture | null {
  if (!mrTex.image) return null;
  const surfSig = activeSurfaces.length ? JSON.stringify(activeSurfaces) : "";
  const key = `${mrTex.uuid}:${roughScale.toFixed(2)}:${roughOffset.toFixed(2)}:${metalScale.toFixed(2)}:${metalOffset.toFixed(2)}:${baseRough.toFixed(2)}:${baseMetal.toFixed(2)}:${overrideRoughness ?? "n"}:${surfSig}`;
  const existing = cache.mrCache.get(key);
  if (existing) return existing;

  const img = mrTex.image as HTMLImageElement | HTMLCanvasElement | ImageBitmap;
  const rawW = (img as HTMLImageElement).naturalWidth || img.width || 1024;
  const rawH = (img as HTMLImageElement).naturalHeight || img.height || 1024;
  const scale = Math.min(1, 1024 / Math.max(rawW, rawH));
  const w = Math.max(32, Math.round(rawW * scale));
  const h = Math.max(32, Math.round(rawH * scale));

  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d");
  if (!ctx) return null;
  ctx.drawImage(img as CanvasImageSource, 0, 0, w, h);
  const imgData = ctx.getImageData(0, 0, w, h);
  const d = imgData.data;

  let masks: Array<[SurfaceKey, Float32Array, SurfaceOverrideConfig]> = [];
  if (activeSurfaces.length && bcTex) {
    const bcPixels = readTexturePixelsDownsampled(bcTex, w, h);
    if (bcPixels) {
      masks = activeSurfaces.map(([skey, cfg]) => [
        skey,
        computeSurfaceMaskBuffer(skey, bcPixels, d, cfg, w * h),
        cfg,
      ]);
    }
  }

  for (let p = 0; p < w * h; p++) {
    const i = p * 4;
    // R = occlusion (untouched!), G = roughness, B = metalness
    let rVal =
      overrideRoughness !== null
        ? clamp(overrideRoughness, 0.02, 1.0)
        : clamp((d[i + 1] / 255) * baseRough * roughScale + roughOffset, 0.02, 1.0);
    let mVal = clamp((d[i + 2] / 255) * baseMetal * metalScale + metalOffset, 0.0, 1.0);

    for (let mi = 0; mi < masks.length; mi++) {
      const m = masks[mi][1][p];
      if (m <= 1e-3) continue;
      const [skey, , cfg] = masks[mi];
      rVal = clamp(rVal + m * (cfg.roughnessOffset ?? 0), 0.02, 1.0);
      mVal = clamp(mVal + m * (cfg.metalnessOffset ?? 0), 0.0, 1.0);
      if (skey === "glass" && cfg.glassRoughness !== undefined) {
        rVal = rVal * (1 - m) + clamp(cfg.glassRoughness, 0.02, 1.0) * m;
      }
    }

    d[i + 1] = Math.round(rVal * 255);
    d[i + 2] = Math.round(mVal * 255);
  }

  ctx.putImageData(imgData, 0, 0);
  const tex = new THREE.CanvasTexture(canvas);
  tex.flipY = mrTex.flipY;
  tex.wrapS = mrTex.wrapS;
  tex.wrapT = mrTex.wrapT;
  tex.colorSpace = THREE.NoColorSpace;
  tex.needsUpdate = true;

  lruSet(cache.mrCache, key, tex, 6);
  return tex;
}

export function applyLookToStyledMaterials(
  cache: StyledMaterialCache,
  look: LookConfig,
  previewMaskSurface: SurfaceKey | null = null
): void {
  const mr = look.materialRefinement;
  const gl = look.glassMaterial;
  const we = look.windowEmissive;
  const cs = look.contactShadow;

  const activeSurfaces: Array<[SurfaceKey, SurfaceOverrideConfig]> = [];
  if (look.surfaceOverrides) {
    for (const skey of SURFACE_KEYS) {
      const scfg = look.surfaceOverrides[skey];
      if (scfg?.enabled) activeSurfaces.push([skey, scfg]);
    }
  }

  const albedoChanged =
    Math.abs(mr.albedoBrightness - 1.0) > 1e-3 ||
    Math.abs(mr.albedoContrast - 1.0) > 1e-3 ||
    Math.abs(mr.albedoSaturation - 1.0) > 1e-3 ||
    Math.abs(mr.albedoWarmth) > 1e-3 ||
    activeSurfaces.some(([k]) => k !== "windows");

  const mrChanged =
    Math.abs(mr.roughnessScale - 1.0) > 1e-3 ||
    Math.abs(mr.roughnessOffset) > 1e-3 ||
    Math.abs(mr.metalnessScale - 1.0) > 1e-3 ||
    Math.abs(mr.metalnessOffset) > 1e-3 ||
    activeSurfaces.some(([, c]) => Math.abs(c.roughnessOffset || 0) > 1e-3 || Math.abs(c.metalnessOffset || 0) > 1e-3);

  for (const matOrArr of cache.styledMaterials.values()) {
    const mats = Array.isArray(matOrArr) ? matOrArr : [matOrArr];
    for (const mat of mats) {
      const base = cache.baselines.get(mat);
      if (!base) continue;

      const prevHasEmissiveMap = Boolean(mat.emissiveMap);
      const prevTransparent = mat.transparent;
      const prevAlphaTest = mat.alphaTest;
      const prevDepthWrite = mat.depthWrite;
      const prevTransmission = mat.transmission;

      // Preserve baseline envMapIntensity (scene.environmentIntensity controls global IBL without quadratic scaling)
      mat.envMapIntensity = base.envMapIntensity;
      mat.normalScale.set(base.normalScale.x * mr.normalStrength, base.normalScale.y * mr.normalStrength);
      mat.aoMapIntensity = clamp(base.aoMapIntensity * mr.aoMapIntensity * (cs.enabled ? cs.aoEnhance : 1.0), 0.0, 3.0);
      mat.specularIntensity = mr.specularIntensity;
      mat.clearcoat = mr.clearcoat;
      mat.clearcoatRoughness = mr.clearcoatRoughness;
      mat.ior = mr.ior;
      mat.sheen = mr.sheen;
      if (mr.sheen > 0) {
        mat.sheenColor.setRGB(1, 1, 1);
      }

      // Non-destructive linear-space BaseColor grading (textured OR untextured)
      const mrTex = base.roughnessMap || base.metalnessMap;
      if (base.map) {
        if (albedoChanged) {
          const graded = getOrBuildGradedAlbedoTexture(
            cache,
            base.map,
            mrTex,
            mr.albedoBrightness,
            mr.albedoContrast,
            mr.albedoSaturation,
            mr.albedoWarmth,
            activeSurfaces
          );
          mat.map = graded || base.map;
        } else {
          mat.map = base.map;
        }
        mat.color.copy(base.color);
      } else if (albedoChanged) {
        const [gr, gg, gb] = gradeLinearRgbTuple(
          base.color.r,
          base.color.g,
          base.color.b,
          mr.albedoBrightness,
          mr.albedoContrast,
          mr.albedoSaturation,
          mr.albedoWarmth
        );
        mat.color.setRGB(gr, gg, gb);
      } else {
        mat.color.copy(base.color);
      }

      const tMode: TransparencyMode = mr.transparencyMode || "auto";
      const aCutoff = clamp(mr.alphaCutoff ?? 0.5, 0.05, 0.95);
      const alphaStats = base.transparent && base.map ? getTextureAlphaStats(cache, base.map) : null;
      const isNoisyOpaque = Boolean(
        base.surfaceRole === "opaque" ||
          (tMode === "auto" && base.surfaceRole !== "glass" && alphaStats && alphaStats.translucentRatio < 0.015)
      );
      const effectiveGlassCandidate = base.isGlassCandidate && !isNoisyOpaque;

      // Roughness & Metalness (1:1 parity with backend material_refiner.py when maps exist)
      const glassRoughOverride = gl.enabled && effectiveGlassCandidate ? gl.roughness : null;
      if (mrTex && (mrChanged || glassRoughOverride !== null)) {
        const gradedMr = getOrBuildGradedMRTexture(
          cache,
          mrTex,
          base.map,
          mr.roughnessScale,
          mr.roughnessOffset,
          mr.metalnessScale,
          mr.metalnessOffset,
          base.roughness,
          base.metalness,
          glassRoughOverride,
          activeSurfaces
        );
        if (gradedMr) {
          mat.roughnessMap = base.roughnessMap ? gradedMr : null;
          mat.metalnessMap = base.metalnessMap ? gradedMr : null;
          mat.roughness = 1.0;
          mat.metalness = 1.0;
        }
      } else {
        mat.roughnessMap = base.roughnessMap;
        mat.metalnessMap = base.metalnessMap;
        mat.roughness = clamp(base.roughness * mr.roughnessScale + mr.roughnessOffset, 0.02, 1.0);
        mat.metalness = clamp(base.metalness * mr.metalnessScale + mr.metalnessOffset, 0.0, 1.0);
      }

      // Glass material controls & Transparency override (avoid BLEND + transmission conflict)
      if (tMode === "opaque" || tMode === "mask") {
        const resolved = resolveEffectiveTransparency(
          base.transparent,
          base.opacity,
          base.alphaTest,
          base.depthWrite,
          base.transmission,
          base.map,
          tMode,
          aCutoff,
          cache,
          base.surfaceRole
        );
        mat.transparent = resolved.transparent;
        mat.opacity = resolved.opacity;
        mat.alphaTest = resolved.alphaTest;
        mat.depthWrite = resolved.depthWrite;
        mat.transmission = resolved.transmission;
        mat.side = tMode === "opaque" ? base.side : base.side;
      } else if (gl.enabled && effectiveGlassCandidate && tMode !== "blend") {
        mat.ior = gl.ior;
        const tint = new THREE.Color(gl.tintColor);
        mat.color.copy(base.color).lerp(tint, gl.tintStrength);
        if (gl.transmission > 0.02) {
          mat.transparent = false;
          mat.opacity = 1.0;
          mat.alphaTest = 0;
          mat.depthWrite = true;
          mat.transmission = gl.transmission;
        } else {
          mat.transparent = true;
          mat.opacity = gl.opacity;
          mat.alphaTest = 0;
          mat.depthWrite = false;
          mat.transmission = 0;
        }
        mat.side = base.surfaceRole === "glass" ? THREE.FrontSide : base.side;
        if (!mrTex) {
          mat.roughness = gl.roughness;
        }
      } else {
        const resolved = resolveEffectiveTransparency(
          base.transparent,
          base.opacity,
          base.alphaTest,
          base.depthWrite,
          base.transmission,
          base.map,
          tMode,
          aCutoff,
          cache,
          base.surfaceRole
        );
        mat.transparent = resolved.transparent;
        mat.opacity = resolved.opacity;
        mat.alphaTest = resolved.alphaTest;
        mat.depthWrite = resolved.depthWrite;
        mat.transmission = resolved.transmission;
        mat.side =
          tMode === "blend"
            ? THREE.DoubleSide
            : base.surfaceRole === "glass"
            ? THREE.FrontSide
            : base.side;
      }

      // Surface mask preview overlay OR Window emissive
      const winSurf = look.surfaceOverrides?.windows;
      const useWinSurf = Boolean(winSurf?.enabled && (winSurf.emissiveIntensity ?? 0) > 0.001);
      if (previewMaskSurface && base.map) {
        const previewTex = getOrBuildMaskPreviewTexture(
          cache,
          base.map,
          mrTex,
          previewMaskSurface,
          look.surfaceOverrides[previewMaskSurface]
        );
        mat.emissive.set("#38bdf8");
        mat.emissiveIntensity = 1.35;
        mat.emissiveMap = previewTex;
      } else if ((we.enabled && we.intensity > 0.001) || useWinSurf) {
        const effColor = useWinSurf ? winSurf.emissiveColor || we.color : we.color;
        const effIntensity = useWinSurf ? winSurf.emissiveIntensity ?? we.intensity : we.intensity;
        mat.emissive.set(effColor);
        mat.emissiveIntensity = effIntensity;
        if ((useWinSurf || we.detectionMode !== "all") && base.map) {
          mat.emissiveMap = getOrBuildWindowEmissiveMask(
            cache,
            base.map,
            mrTex,
            we.detectionMode,
            we.darkThreshold,
            useWinSurf ? winSurf : null
          );
        } else {
          mat.emissiveMap = base.emissiveMap;
        }
      } else {
        mat.emissive.copy(base.emissive);
        mat.emissiveIntensity = base.emissiveIntensity;
        mat.emissiveMap = base.emissiveMap;
      }

      const nextHasEmissiveMap = Boolean(mat.emissiveMap);
      if (
        prevHasEmissiveMap !== nextHasEmissiveMap ||
        prevTransparent !== mat.transparent ||
        prevAlphaTest !== mat.alphaTest ||
        prevDepthWrite !== mat.depthWrite ||
        (prevTransmission > 0) !== (mat.transmission > 0)
      ) {
        mat.needsUpdate = true;
      }
    }
  }
}

export function createContactShadowTexture(spread: number, blur: number): THREE.CanvasTexture {
  const size = 256;
  const canvas = document.createElement("canvas");
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext("2d");
  if (ctx) {
    const cx = size / 2;
    const cy = size / 2;
    const outerR = (size * 0.48) * clamp(spread, 0.5, 1.6);
    const innerR = Math.max(4, outerR * (1 - clamp(blur, 0.1, 0.95)) * 0.45);
    const grad = ctx.createRadialGradient(cx, cy, innerR, cx, cy, Math.min(size * 0.5, outerR));
    grad.addColorStop(0, "rgba(0, 0, 0, 0.92)");
    grad.addColorStop(0.5, "rgba(0, 0, 0, 0.48)");
    grad.addColorStop(0.82, "rgba(0, 0, 0, 0.12)");
    grad.addColorStop(1, "rgba(0, 0, 0, 0.0)");
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, size, size);
  }
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.needsUpdate = true;
  return tex;
}
