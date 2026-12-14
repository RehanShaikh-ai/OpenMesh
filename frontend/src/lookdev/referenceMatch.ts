import { NEUTRAL_LOOK_CONFIG, cloneLookConfig } from "./presets";
import { srgbToLinearChannel } from "./surfaceMasks";
import type { IterativeMatchProgress, LookConfig, ReferenceMatchAnalysis } from "./types";

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

function rgbToHex(r: number, g: number, b: number): string {
  const toByte = (v: number) => Math.round(clamp(v, 0, 1) * 255).toString(16).padStart(2, "0");
  return `#${toByte(r)}${toByte(g)}${toByte(b)}`;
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
  return rgbToHex(lerp(ar, br, t), lerp(ag, bg, t), lerp(ab, bb, t));
}

export type CameraMatchMode = "auto" | "manual";

export interface RunReferenceMatchOptions {
  cameraMode?: CameraMatchMode;
  maxIterations?: number;
}

interface MaskedFrameStats {
  count: number;
  meanLuma: number;
  p10Luma: number;
  p25Luma: number;
  p50Luma: number;
  p75Luma: number;
  p90Luma: number;
  contrast: number;
  warmth: number;
  greenTint: number;
  saturation: number;
  gradX: number;
  gradY: number;
  minX: number;
  maxX: number;
  minY: number;
  maxY: number;
  fillRatio: number;
  mask: Uint8Array;
  lumaGrid: Float32Array;
  rgGrid: Float32Array;
  ybGrid: Float32Array;
  width: number;
  height: number;
}

interface LossBreakdown {
  totalLoss: number;
  regionalColorError: number;
  shadowError: number;
  highlightError: number;
  contrastError: number;
}

/**
 * Extract foreground mask & regional perceptual grids.
 * For opaque reference images without alpha cutout, runs a 4-border perimeter flood-fill background key
 * so gradient or off-white studio backdrops are cleanly removed without punching holes inside the subject.
 */
function extractMaskedStats(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  autoBorderBg = false
): MaskedFrameStats {
  const total = width * height;
  const mask = new Uint8Array(total);
  const lumaGrid = new Float32Array(total);
  const rgGrid = new Float32Array(total);
  const ybGrid = new Float32Array(total);

  let hasAlphaBg = false;
  if (autoBorderBg) {
    let transparentCount = 0;
    for (let i = 0; i < total; i++) {
      if (rgba[i * 4 + 3] < 24) transparentCount++;
    }
    hasAlphaBg = transparentCount / Math.max(1, total) > 0.03;
  }

  // Border-connected flood fill when reference image has no alpha channel
  const isBg = new Uint8Array(total);
  if (autoBorderBg && !hasAlphaBg) {
    const borderSamplesR: number[] = [];
    const borderSamplesG: number[] = [];
    const borderSamplesB: number[] = [];
    for (let x = 0; x < width; x++) {
      for (const y of [0, height - 1]) {
        const idx = (y * width + x) * 4;
        borderSamplesR.push(rgba[idx] / 255);
        borderSamplesG.push(rgba[idx + 1] / 255);
        borderSamplesB.push(rgba[idx + 2] / 255);
      }
    }
    for (let y = 1; y < height - 1; y++) {
      for (const x of [0, width - 1]) {
        const idx = (y * width + x) * 4;
        borderSamplesR.push(rgba[idx] / 255);
        borderSamplesG.push(rgba[idx + 1] / 255);
        borderSamplesB.push(rgba[idx + 2] / 255);
      }
    }
    const sortedR = [...borderSamplesR].sort((a, b) => a - b);
    const sortedG = [...borderSamplesG].sort((a, b) => a - b);
    const sortedB = [...borderSamplesB].sort((a, b) => a - b);
    const mid = Math.floor(sortedR.length / 2);
    const bgR = sortedR[mid] ?? 0;
    const bgG = sortedG[mid] ?? 0;
    const bgB = sortedB[mid] ?? 0;

    const borderDists = borderSamplesR.map((r, idx) =>
      Math.hypot(r - bgR, borderSamplesG[idx] - bgG, borderSamplesB[idx] - bgB)
    );
    borderDists.sort((a, b) => a - b);
    const p80Border = borderDists[Math.floor(borderDists.length * 0.8)] ?? 0.05;
    const globalTol = clamp(Math.max(0.11, p80Border * 2.2 + 0.04), 0.11, 0.28);
    const edgeStepTol = 0.085;

    const queue = new Int32Array(total);
    let qHead = 0;
    let qTail = 0;

    const trySeed = (p: number) => {
      if (isBg[p]) return;
      const i = p * 4;
      const d = Math.hypot(rgba[i] / 255 - bgR, rgba[i + 1] / 255 - bgG, rgba[i + 2] / 255 - bgB);
      if (d <= globalTol) {
        isBg[p] = 1;
        queue[qTail++] = p;
      }
    };

    for (let x = 0; x < width; x++) {
      trySeed(x);
      trySeed((height - 1) * width + x);
    }
    for (let y = 1; y < height - 1; y++) {
      trySeed(y * width);
      trySeed(y * width + (width - 1));
    }

    while (qHead < qTail) {
      const p = queue[qHead++];
      const x = p % width;
      const y = (p - x) / width;
      const pi = p * 4;
      const pr = rgba[pi] / 255;
      const pg = rgba[pi + 1] / 255;
      const pb = rgba[pi + 2] / 255;

      const neighbors: number[] = [];
      if (x > 0) neighbors.push(p - 1);
      if (x + 1 < width) neighbors.push(p + 1);
      if (y > 0) neighbors.push(p - width);
      if (y + 1 < height) neighbors.push(p + width);

      for (const np of neighbors) {
        if (isBg[np]) continue;
        const ni = np * 4;
        const nr = rgba[ni] / 255;
        const ng = rgba[ni + 1] / 255;
        const nb = rgba[ni + 2] / 255;
        const dGlobal = Math.hypot(nr - bgR, ng - bgG, nb - bgB);
        const dStep = Math.hypot(nr - pr, ng - pg, nb - pb);
        if (dGlobal <= globalTol && dStep <= edgeStepTol) {
          isBg[np] = 1;
          queue[qTail++] = np;
        }
      }
    }
  }

  const lumas: number[] = [];
  const fgXs: number[] = [];
  const fgYs: number[] = [];
  let sumLuma = 0;
  let sumWarm = 0;
  let sumGreen = 0;
  let sumSat = 0;

  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const p = y * width + x;
      const i = p * 4;
      const r = rgba[i] / 255;
      const g = rgba[i + 1] / 255;
      const b = rgba[i + 2] / 255;
      const a = rgba[i + 3] / 255;

      const fg = hasAlphaBg ? a >= 0.14 : a >= 0.1 && !isBg[p];

      const lr = srgbToLinearChannel(r);
      const lg = srgbToLinearChannel(g);
      const lb = srgbToLinearChannel(b);
      const luma = 0.2126 * lr + 0.7152 * lg + 0.0722 * lb;
      lumaGrid[p] = luma;
      rgGrid[p] = lr - lg;
      ybGrid[p] = 0.5 * (lr + lg) - lb;

      if (!fg) continue;
      mask[p] = 1;
      lumas.push(luma);
      fgXs.push(x);
      fgYs.push(y);
      sumLuma += luma;
      sumWarm += lr - lb;
      sumGreen += lg - 0.5 * (lr + lb);
      const maxC = Math.max(r, g, b);
      const minC = Math.min(r, g, b);
      sumSat += maxC > 1e-4 ? (maxC - minC) / maxC : 0;
    }
  }

  const count = lumas.length;
  // Quantile bounding box ignores isolated 1-2px alpha specks (e.g. corner cutout noise)
  fgXs.sort((a, b) => a - b);
  fgYs.sort((a, b) => a - b);
  const qLo = Math.floor(count * 0.004);
  const qHi = Math.max(qLo, Math.min(count - 1, Math.floor(count * 0.996)));
  const minX = count > 0 ? fgXs[qLo] : 0;
  const maxX = count > 0 ? fgXs[qHi] : width - 1;
  const minY = count > 0 ? fgYs[qLo] : 0;
  const maxY = count > 0 ? fgYs[qHi] : height - 1;

  if (count < 16) {
    return {
      count: 0,
      meanLuma: 0.25,
      p10Luma: 0.05,
      p25Luma: 0.12,
      p50Luma: 0.24,
      p75Luma: 0.42,
      p90Luma: 0.6,
      contrast: 0.55,
      warmth: 0,
      greenTint: 0,
      saturation: 0.2,
      gradX: 0,
      gradY: 0,
      minX: 0,
      maxX: width - 1,
      minY: 0,
      maxY: height - 1,
      fillRatio: 0,
      mask,
      lumaGrid,
      rgGrid,
      ybGrid,
      width,
      height,
    };
  }

  lumas.sort((a, b) => a - b);
  const p10Luma = lumas[Math.floor(count * 0.1)];
  const p25Luma = lumas[Math.floor(count * 0.25)];
  const p50Luma = lumas[Math.floor(count * 0.5)];
  const p75Luma = lumas[Math.floor(count * 0.75)];
  const p90Luma = lumas[Math.floor(count * 0.9)];
  const meanLuma = sumLuma / count;

  // Foreground luminance centroid offset (shading direction proxy)
  const cx = (minX + maxX) * 0.5;
  const cy = (minY + maxY) * 0.5;
  const hw = Math.max(4, (maxX - minX) * 0.5);
  const hh = Math.max(4, (maxY - minY) * 0.5);
  let gxSum = 0;
  let gySum = 0;
  let wSum = 0;
  for (let y = minY; y <= maxY; y++) {
    for (let x = minX; x <= maxX; x++) {
      const p = y * width + x;
      if (!mask[p]) continue;
      const w = Math.max(0.01, lumaGrid[p] - p10Luma);
      gxSum += ((x - cx) / hw) * w;
      gySum += ((cy - y) / hh) * w;
      wSum += w;
    }
  }

  const bboxSpan = Math.max(maxX - minX + 1, maxY - minY + 1) / Math.max(1, Math.max(width, height));

  return {
    count,
    meanLuma,
    p10Luma,
    p25Luma,
    p50Luma,
    p75Luma,
    p90Luma,
    contrast: clamp(p90Luma - p10Luma, 0.04, 0.95),
    warmth: sumWarm / count,
    greenTint: sumGreen / count,
    saturation: sumSat / count,
    gradX: wSum > 0 ? gxSum / wSum : 0,
    gradY: wSum > 0 ? gySum / wSum : 0,
    minX,
    maxX,
    minY,
    maxY,
    fillRatio: bboxSpan,
    mask,
    lumaGrid,
    rgGrid,
    ybGrid,
    width,
    height,
  };
}

function computeNormalizedSilhouetteScore(
  ref: MaskedFrameStats,
  ren: MaskedFrameStats
): { score: number; rawIoU: number } {
  if (ref.count < 16 || ren.count < 16) return { score: -1, rawIoU: 0 };
  const grid = 32;
  const refW = Math.max(1, ref.maxX - ref.minX);
  const refH = Math.max(1, ref.maxY - ref.minY);
  const renW = Math.max(1, ren.maxX - ren.minX);
  const renH = Math.max(1, ren.maxY - ren.minY);

  let inter = 0;
  let union = 0;
  let lumaErr = 0;
  let colorErr = 0;
  let overlapCount = 0;
  let edgeAgree = 0;
  let edgeTotal = 0;

  const refMaskG = new Uint8Array(grid * grid);
  const renMaskG = new Uint8Array(grid * grid);

  for (let gy = 0; gy < grid; gy++) {
    const ny = (gy + 0.5) / grid;
    const ry = Math.min(ref.height - 1, Math.round(ref.minY + ny * refH));
    const my = Math.min(ren.height - 1, Math.round(ren.minY + ny * renH));
    for (let gx = 0; gx < grid; gx++) {
      const nx = (gx + 0.5) / grid;
      const rx = Math.min(ref.width - 1, Math.round(ref.minX + nx * refW));
      const mx = Math.min(ren.width - 1, Math.round(ren.minX + nx * renW));

      const rp = ry * ref.width + rx;
      const mp = my * ren.width + mx;
      const rFg = ref.mask[rp] > 0;
      const mFg = ren.mask[mp] > 0;
      const gIdx = gy * grid + gx;
      refMaskG[gIdx] = rFg ? 1 : 0;
      renMaskG[gIdx] = mFg ? 1 : 0;

      if (rFg && mFg) {
        inter++;
        union++;
        lumaErr += Math.abs(ref.lumaGrid[rp] - ren.lumaGrid[mp]);
        colorErr +=
          Math.abs(ref.rgGrid[rp] - ren.rgGrid[mp]) + Math.abs(ref.ybGrid[rp] - ren.ybGrid[mp]);
        overlapCount++;
      } else if (rFg || mFg) {
        union++;
      }
    }
  }

  // Contour boundary consistency
  for (let gy = 1; gy < grid - 1; gy++) {
    for (let gx = 1; gx < grid - 1; gx++) {
      const idx = gy * grid + gx;
      const rEdge =
        refMaskG[idx] === 1 &&
        (refMaskG[idx - 1] === 0 ||
          refMaskG[idx + 1] === 0 ||
          refMaskG[idx - grid] === 0 ||
          refMaskG[idx + grid] === 0);
      const mEdge =
        renMaskG[idx] === 1 &&
        (renMaskG[idx - 1] === 0 ||
          renMaskG[idx + 1] === 0 ||
          renMaskG[idx - grid] === 0 ||
          renMaskG[idx + grid] === 0);
      if (rEdge || mEdge) {
        edgeTotal++;
        if (rEdge && mEdge) edgeAgree++;
      }
    }
  }

  const iou = union > 0 ? inter / union : 0;
  const aspectRef = refW / refH;
  const aspectRen = renW / renH;
  const aspectDiff = Math.abs(Math.log(Math.max(0.15, aspectRef) / Math.max(0.15, aspectRen)));
  const lumaSim = overlapCount > 0 ? Math.max(0, 1 - lumaErr / overlapCount) : 0;
  const colorSim = overlapCount > 0 ? Math.max(0, 1 - (0.5 * colorErr) / overlapCount) : 0;
  const edgeSim = edgeTotal > 0 ? edgeAgree / edgeTotal : 0;

  const score =
    iou * 0.56 +
    edgeSim * 0.14 +
    lumaSim * 0.14 +
    colorSim * 0.16 -
    aspectDiff * 0.28;
  return { score, rawIoU: iou };
}

/**
 * Compute regional color, shadow/midtone/highlight, local contrast, and shading gradient loss
 * across a 4x4 normalized foreground grid instead of relying primarily on global averages.
 */
function computeRegionalLoss(
  ref: MaskedFrameStats,
  ren: MaskedFrameStats,
  candidateLook?: LookConfig,
  baseLook?: LookConfig
): LossBreakdown {
  if (ref.count < 16 || ren.count < 16) {
    return {
      totalLoss: 9.9,
      regionalColorError: 9.9,
      shadowError: 9.9,
      highlightError: 9.9,
      contrastError: 9.9,
    };
  }

  const regGrid = 4;
  const sampleGrid = 28;
  const refW = Math.max(1, ref.maxX - ref.minX);
  const refH = Math.max(1, ref.maxY - ref.minY);
  const renW = Math.max(1, ren.maxX - ren.minX);
  const renH = Math.max(1, ren.maxY - ren.minY);

  const cellCount = regGrid * regGrid;
  const cN = new Int32Array(cellCount);
  const refSumL = new Float64Array(cellCount);
  const renSumL = new Float64Array(cellCount);
  const refSumL2 = new Float64Array(cellCount);
  const renSumL2 = new Float64Array(cellCount);
  const refSumRG = new Float64Array(cellCount);
  const renSumRG = new Float64Array(cellCount);
  const refSumYB = new Float64Array(cellCount);
  const renSumYB = new Float64Array(cellCount);

  for (let sy = 0; sy < sampleGrid; sy++) {
    const ny = (sy + 0.5) / sampleGrid;
    const ry = Math.min(ref.height - 1, Math.round(ref.minY + ny * refH));
    const my = Math.min(ren.height - 1, Math.round(ren.minY + ny * renH));
    const cy = Math.min(regGrid - 1, Math.floor(ny * regGrid));
    for (let sx = 0; sx < sampleGrid; sx++) {
      const nx = (sx + 0.5) / sampleGrid;
      const rx = Math.min(ref.width - 1, Math.round(ref.minX + nx * refW));
      const mx = Math.min(ren.width - 1, Math.round(ren.minX + nx * renW));
      const cx = Math.min(regGrid - 1, Math.floor(nx * regGrid));

      const rp = ry * ref.width + rx;
      const mp = my * ren.width + mx;
      if (ref.mask[rp] > 0 && ren.mask[mp] > 0) {
        const ci = cy * regGrid + cx;
        const rL = ref.lumaGrid[rp];
        const mL = ren.lumaGrid[mp];
        cN[ci]++;
        refSumL[ci] += rL;
        renSumL[ci] += mL;
        refSumL2[ci] += rL * rL;
        renSumL2[ci] += mL * mL;
        refSumRG[ci] += ref.rgGrid[rp];
        renSumRG[ci] += ren.rgGrid[mp];
        refSumYB[ci] += ref.ybGrid[rp];
        renSumYB[ci] += ren.ybGrid[mp];
      }
    }
  }

  let regLumaErr = 0;
  let regColorErr = 0;
  let regContrastErr = 0;
  let weightTotal = 0;

  for (let ci = 0; ci < cellCount; ci++) {
    const n = cN[ci];
    if (n < 3) continue;
    const rMeanL = refSumL[ci] / n;
    const mMeanL = renSumL[ci] / n;
    const rVarL = Math.max(0, refSumL2[ci] / n - rMeanL * rMeanL);
    const mVarL = Math.max(0, renSumL2[ci] / n - mMeanL * mMeanL);
    const rStdL = Math.sqrt(rVarL);
    const mStdL = Math.sqrt(mVarL);
    const rMeanRG = refSumRG[ci] / n;
    const mMeanRG = renSumRG[ci] / n;
    const rMeanYB = refSumYB[ci] / n;
    const mMeanYB = renSumYB[ci] / n;

    regLumaErr += n * Math.abs(mMeanL - rMeanL);
    regColorErr += n * (Math.abs(mMeanRG - rMeanRG) + Math.abs(mMeanYB - rMeanYB));
    regContrastErr += n * Math.abs(mStdL - rStdL);
    weightTotal += n;
  }

  const regionalLuma =
    weightTotal > 0 ? regLumaErr / weightTotal : Math.abs(ren.meanLuma - ref.meanLuma);
  const regionalColorError =
    weightTotal > 0
      ? regColorErr / weightTotal
      : Math.abs(ren.warmth - ref.warmth) + Math.abs(ren.greenTint - ref.greenTint);
  const regionalLocalContrast =
    weightTotal > 0 ? regContrastErr / weightTotal : Math.abs(ren.contrast - ref.contrast);

  const shadowError = 0.55 * Math.abs(ren.p10Luma - ref.p10Luma) + 0.45 * Math.abs(ren.p25Luma - ref.p25Luma);
  const midtoneError = Math.abs(ren.p50Luma - ref.p50Luma);
  const highlightError =
    0.45 * Math.abs(ren.p75Luma - ref.p75Luma) + 0.55 * Math.abs(ren.p90Luma - ref.p90Luma);
  const contrastError =
    0.55 * Math.abs(ren.contrast - ref.contrast) + 0.45 * regionalLocalContrast;

  const dSat = Math.abs(ren.saturation - ref.saturation);
  const dGrad = Math.hypot(ren.gradX - ref.gradX, ren.gradY - ref.gradY);

  // Gentle parameter regularization to preserve original material identities
  let regPenalty = 0;
  if (candidateLook && baseLook) {
    const rDelta = Math.abs(
      candidateLook.materialRefinement.roughnessScale - baseLook.materialRefinement.roughnessScale
    );
    const albSatDelta = Math.abs(
      candidateLook.materialRefinement.albedoSaturation - baseLook.materialRefinement.albedoSaturation
    );
    const albBrDelta = Math.abs(
      candidateLook.materialRefinement.albedoBrightness - baseLook.materialRefinement.albedoBrightness
    );
    regPenalty = 0.12 * rDelta + 0.16 * albSatDelta + 0.14 * albBrDelta;
  }

  const totalLoss =
    1.85 * regionalLuma +
    2.15 * regionalColorError +
    1.45 * shadowError +
    1.25 * midtoneError +
    1.45 * highlightError +
    1.55 * contrastError +
    1.15 * dSat +
    0.85 * dGrad +
    regPenalty;

  return {
    totalLoss,
    regionalColorError: Number(regionalColorError.toFixed(4)),
    shadowError: Number(shadowError.toFixed(4)),
    highlightError: Number(highlightError.toFixed(4)),
    contrastError: Number(contrastError.toFixed(4)),
  };
}

function rgbaToDataUrl(rgba: Uint8ClampedArray, width: number, height: number): string {
  try {
    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext("2d");
    if (!ctx) return "";
    const imgData = new ImageData(new Uint8ClampedArray(rgba), width, height);
    ctx.putImageData(imgData, 0, 0);
    return canvas.toDataURL("image/png");
  } catch {
    return "";
  }
}

async function decodeImageToRgba(imageUrl: string, size = 96): Promise<Uint8ClampedArray> {
  const img = await new Promise<HTMLImageElement>((resolve, reject) => {
    const el = new Image();
    el.crossOrigin = "anonymous";
    el.onload = () => resolve(el);
    el.onerror = () => reject(new Error("Could not decode reference image for Look Match."));
    el.src = imageUrl;
  });

  const canvas = document.createElement("canvas");
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext("2d");
  if (!ctx) throw new Error("2D canvas context unavailable.");
  ctx.drawImage(img, 0, 0, size, size);
  return ctx.getImageData(0, 0, size, size).data;
}

function preserveMaterialIdentities(out: LookConfig, base: LookConfig): LookConfig {
  // Never invent or enable window emission, glass overrides, or surface masks during reference match
  out.windowEmissive = { ...base.windowEmissive };
  out.glassMaterial = { ...base.glassMaterial };
  out.surfaceOverrides = cloneLookConfig(base).surfaceOverrides;
  return out;
}

export async function analyzeReferenceImage(imageUrl: string): Promise<ReferenceMatchAnalysis> {
  const size = 128;
  const data = await decodeImageToRgba(imageUrl, size);
  const stats = extractMaskedStats(data, size, size, true);

  if (stats.count < 16) {
    return {
      brightness: 0.5,
      contrast: 0.45,
      warmth: 0,
      saturation: 0.25,
      keyAzimuthDeg: 38,
      keyElevationDeg: 48,
      highlightHex: "#ffffff",
      shadowHex: "#20242c",
      suggestedTemp: 0,
      suggestedExposure: 1.05,
      suggestedContrast: 1.0,
      suggestedSaturation: 1.0,
      suggestedKeyColor: "#ffffff",
      suggestedFillColor: "#dce8ff",
      suggestedBgColor: "#0d0e10",
    };
  }

  const keyAzimuthDeg = Math.round(clamp(stats.gradX * 68, -75, 75));
  const keyElevationDeg = Math.round(clamp(38 + stats.gradY * 28, 16, 72));
  const warmthNorm = clamp(stats.warmth * 2.2, -1, 1);
  const suggestedTemp = clamp(warmthNorm * 0.4, -0.4, 0.4);
  const suggestedExposure = clamp(0.84 + stats.meanLuma * 0.88, 0.72, 1.45);
  const suggestedContrast = clamp(0.9 + stats.contrast * 0.34, 0.85, 1.32);
  const suggestedSaturation = clamp(0.88 + stats.saturation * 0.44, 0.82, 1.3);

  const keyColor =
    warmthNorm >= 0
      ? lerpHex("#ffffff", "#ffd9a8", warmthNorm * 0.52)
      : lerpHex("#ffffff", "#cbe0ff", -warmthNorm * 0.52);
  const fillColor = warmthNorm >= 0 ? "#b8d0f2" : "#f5dec4";

  return {
    brightness: stats.meanLuma,
    contrast: stats.contrast,
    warmth: warmthNorm,
    saturation: stats.saturation,
    keyAzimuthDeg,
    keyElevationDeg,
    highlightHex: keyColor,
    shadowHex: "#1c2028",
    suggestedTemp,
    suggestedExposure,
    suggestedContrast,
    suggestedSaturation,
    suggestedKeyColor: keyColor,
    suggestedFillColor: fillColor,
    suggestedBgColor: "#0d0e10",
  };
}

export function buildReferenceMatchLook(
  analysis: ReferenceMatchAnalysis,
  strength: number,
  base: LookConfig = NEUTRAL_LOOK_CONFIG
): LookConfig {
  const t = clamp(strength, 0, 1);
  const out = cloneLookConfig(base);

  out.lighting.keyColor = lerpHex(base.lighting.keyColor, analysis.suggestedKeyColor, t);
  out.lighting.keyIntensity = lerp(
    base.lighting.keyIntensity,
    clamp(1.25 + analysis.contrast * 1.15, 1.05, 2.3),
    t
  );
  out.lighting.keyAzimuthDeg = Math.round(
    lerp(base.lighting.keyAzimuthDeg, analysis.keyAzimuthDeg, t)
  );
  out.lighting.keyElevationDeg = Math.round(
    lerp(base.lighting.keyElevationDeg, analysis.keyElevationDeg, t)
  );
  out.lighting.fillColor = lerpHex(base.lighting.fillColor, analysis.suggestedFillColor, t);
  out.lighting.fillIntensity = lerp(
    base.lighting.fillIntensity,
    clamp(0.32 + (1 - analysis.contrast) * 0.45, 0.25, 0.78),
    t
  );
  out.lighting.hemiIntensity = lerp(
    base.lighting.hemiIntensity,
    clamp(0.26 + analysis.brightness * 0.42, 0.2, 0.6),
    t
  );
  out.lighting.envIntensity = lerp(
    base.lighting.envIntensity,
    clamp(0.78 + analysis.brightness * 0.38, 0.65, 1.15),
    t
  );

  out.contactShadow.enabled = t > 0.1 ? true : base.contactShadow.enabled;
  out.contactShadow.castDirectionalShadows =
    t > 0.15 ? true : base.contactShadow.castDirectionalShadows;

  out.postProcessing.toneMapping = t > 0.2 ? "agx" : base.postProcessing.toneMapping;
  out.postProcessing.exposure = lerp(base.postProcessing.exposure, analysis.suggestedExposure, t);
  out.postProcessing.contrast = lerp(base.postProcessing.contrast, analysis.suggestedContrast, t);
  out.postProcessing.saturation = lerp(
    base.postProcessing.saturation,
    analysis.suggestedSaturation,
    t
  );
  out.postProcessing.whiteBalanceTemp = lerp(
    base.postProcessing.whiteBalanceTemp,
    analysis.suggestedTemp,
    t
  );
  out.postProcessing.vignetteEnabled = t > 0.25 ? true : base.postProcessing.vignetteEnabled;
  out.postProcessing.vignetteIntensity = lerp(base.postProcessing.vignetteIntensity, 0.2, t);

  return preserveMaterialIdentities(out, base);
}

export function blendLookConfigs(
  base: LookConfig,
  target: LookConfig,
  strength: number
): LookConfig {
  const t = clamp(strength, 0, 1);
  if (t <= 0.01) return cloneLookConfig(base);
  if (t >= 0.999) return preserveMaterialIdentities(cloneLookConfig(target), base);

  const out = cloneLookConfig(base);
  out.lighting.keyColor = lerpHex(base.lighting.keyColor, target.lighting.keyColor, t);
  out.lighting.keyIntensity = lerp(base.lighting.keyIntensity, target.lighting.keyIntensity, t);
  out.lighting.keyAzimuthDeg = Math.round(
    lerp(base.lighting.keyAzimuthDeg, target.lighting.keyAzimuthDeg, t)
  );
  out.lighting.keyElevationDeg = Math.round(
    lerp(base.lighting.keyElevationDeg, target.lighting.keyElevationDeg, t)
  );
  out.lighting.fillColor = lerpHex(base.lighting.fillColor, target.lighting.fillColor, t);
  out.lighting.fillIntensity = lerp(base.lighting.fillIntensity, target.lighting.fillIntensity, t);
  out.lighting.hemiIntensity = lerp(base.lighting.hemiIntensity, target.lighting.hemiIntensity, t);
  out.lighting.envIntensity = lerp(base.lighting.envIntensity, target.lighting.envIntensity, t);
  out.materialRefinement.roughnessScale = lerp(
    base.materialRefinement.roughnessScale,
    target.materialRefinement.roughnessScale,
    t
  );
  out.materialRefinement.albedoBrightness = lerp(
    base.materialRefinement.albedoBrightness,
    target.materialRefinement.albedoBrightness,
    t
  );
  out.materialRefinement.albedoWarmth = lerp(
    base.materialRefinement.albedoWarmth,
    target.materialRefinement.albedoWarmth,
    t
  );
  out.postProcessing.exposure = lerp(base.postProcessing.exposure, target.postProcessing.exposure, t);
  out.postProcessing.contrast = lerp(base.postProcessing.contrast, target.postProcessing.contrast, t);
  out.postProcessing.saturation = lerp(
    base.postProcessing.saturation,
    target.postProcessing.saturation,
    t
  );
  out.postProcessing.whiteBalanceTemp = lerp(
    base.postProcessing.whiteBalanceTemp,
    target.postProcessing.whiteBalanceTemp,
    t
  );
  out.postProcessing.whiteBalanceTint = lerp(
    base.postProcessing.whiteBalanceTint,
    target.postProcessing.whiteBalanceTint,
    t
  );
  out.postProcessing.toneMapping = t > 0.2 ? target.postProcessing.toneMapping : base.postProcessing.toneMapping;
  out.contactShadow.enabled = target.contactShadow.enabled;
  out.contactShadow.castDirectionalShadows = target.contactShadow.castDirectionalShadows;
  return preserveMaterialIdentities(out, base);
}

export interface RenderMatchDriver {
  getCameraSpherical: () => { azimuthDeg: number; elevationDeg: number; distance: number };
  setCameraSpherical: (azimuthDeg: number, elevationDeg: number, distance: number) => void;
  captureMatchFrame: (
    lookOverride?: LookConfig,
    size?: number
  ) => { rgba: Uint8ClampedArray; width: number; height: number } | null;
}

const nextFrame = () => new Promise<void>((resolve) => requestAnimationFrame(() => resolve()));

/**
 * Coarse-to-Fine Iterative Render Matching:
 * 1) Extracts perimeter-flood-masked foreground & regional 4x4 perceptual targets.
 * 2) Optionally aligns camera perspective (auto 360 coarse-to-fine OR manual current camera) via silhouette + edge + shading IoU.
 * 3) Runs multi-stage coarse-to-fine optimization with adaptive budgets, convergence detection, cancellation,
 *    material-identity preservation (no unintended emission), and strict regression rejection.
 */
export async function runIterativeRenderMatch(
  imageUrl: string,
  baseLook: LookConfig,
  matchStrength: number,
  driver: RenderMatchDriver,
  onProgress?: (progress: IterativeMatchProgress) => void,
  abortSignal?: { aborted: boolean },
  options?: RunReferenceMatchOptions
): Promise<{
  analysis: ReferenceMatchAnalysis;
  matchedLook: LookConfig;
}> {
  const cameraMode: CameraMatchMode = options?.cameraMode ?? "auto";
  const maxCameraEvals = cameraMode === "manual" ? 1 : 18;
  const maxOptEvals = clamp(options?.maxIterations ?? 36, 16, 60);
  const totalBudget = maxCameraEvals + maxOptEvals;

  onProgress?.({
    stage: "reference",
    iteration: 0,
    maxIterations: totalBudget,
    initialLoss: 0,
    currentLoss: 0,
    cameraMode,
  });

  const coarseSize = 96;
  const fineSize = 128;
  const refRgbaCoarse = await decodeImageToRgba(imageUrl, coarseSize);
  const refRgbaFine = await decodeImageToRgba(imageUrl, fineSize);
  const refStatsCoarse = extractMaskedStats(refRgbaCoarse, coarseSize, coarseSize, true);
  const refStatsFine = extractMaskedStats(refRgbaFine, fineSize, fineSize, true);
  const analysis = await analyzeReferenceImage(imageUrl);
  const refPreviewUrl = rgbaToDataUrl(refRgbaCoarse, coarseSize, coarseSize);

  const origCam = driver.getCameraSpherical();
  let bestCam = { ...origCam };
  let bestCamScore = -Infinity;
  let bestCamIoU = 0;
  let evalIndex = 0;

  if (cameraMode === "manual") {
    const frame = driver.captureMatchFrame(baseLook, coarseSize);
    evalIndex = 1;
    if (frame) {
      const renStats = extractMaskedStats(frame.rgba, frame.width, frame.height, false);
      const { score, rawIoU } = computeNormalizedSilhouetteScore(refStatsCoarse, renStats);
      bestCamScore = score;
      bestCamIoU = rawIoU;
    }
    onProgress?.({
      stage: "camera",
      iteration: evalIndex,
      maxIterations: totalBudget,
      initialLoss: 0,
      currentLoss: 0,
      alignedCamera: bestCam,
      silhouetteIoU: clamp(bestCamIoU, 0, 1),
      cameraMode,
      cameraAlignmentUncertain: bestCamIoU < 0.5,
    });
  } else {
    // Coarse 360-degree azimuth sweep (starting from current camera with hysteresis so good angles aren't lost to ties)
    const coarseAzimuths = [
      origCam.azimuthDeg,
      0,
      32,
      -32,
      65,
      -65,
      105,
      -105,
      145,
      -145,
      180,
    ];
    const topCandidates: Array<{ az: number; el: number; score: number; iou: number }> = [];

    for (let idx = 0; idx < coarseAzimuths.length; idx++) {
      const az = coarseAzimuths[idx];
      if (abortSignal?.aborted || evalIndex >= maxCameraEvals) break;
      const elev = clamp(origCam.elevationDeg, 8, 62);
      driver.setCameraSpherical(az, elev, origCam.distance);
      const frame = driver.captureMatchFrame(baseLook, coarseSize);
      evalIndex++;
      if (frame) {
        const renStats = extractMaskedStats(frame.rgba, frame.width, frame.height, false);
        const { score, rawIoU } = computeNormalizedSilhouetteScore(refStatsCoarse, renStats);
        topCandidates.push({ az, el: elev, score, iou: rawIoU });
        const margin = idx === 0 ? -1 : 0.025;
        if (score > bestCamScore + margin) {
          bestCamScore = score;
          bestCamIoU = rawIoU;
          bestCam = { azimuthDeg: az, elevationDeg: elev, distance: origCam.distance };
        }
      }
      onProgress?.({
        stage: "camera",
        iteration: evalIndex,
        maxIterations: totalBudget,
        initialLoss: 0,
        currentLoss: 0,
        alignedCamera: bestCam,
        silhouetteIoU: clamp(bestCamIoU, 0, 1),
        cameraMode,
      });
      await nextFrame();
    }

    topCandidates.sort((a, b) => b.score - a.score);
    const seedCenter = topCandidates[0] ?? {
      az: bestCam.azimuthDeg,
      el: bestCam.elevationDeg,
      score: bestCamScore,
      iou: bestCamIoU,
    };

    // Fine camera refinement around winner (azimuth, elevation, and gentle distance framing)
    const fineOffsets: Array<[number, number, number]> = [
      [-14, 0, 1.0],
      [14, 0, 1.0],
      [0, -10, 1.0],
      [0, 10, 1.0],
      [-5, 0, 1.0],
      [5, 0, 1.0],
      [0, 0, 0.9],
    ];
    for (const [dAz, dEl, dScale] of fineOffsets) {
      if (abortSignal?.aborted || evalIndex >= maxCameraEvals) break;
      const az = bestCam.azimuthDeg + dAz;
      const el = clamp(bestCam.elevationDeg + dEl, 6, 68);
      const dist = clamp(bestCam.distance * dScale, 1.1, 4.5);
      driver.setCameraSpherical(az, el, dist);
      const frame = driver.captureMatchFrame(baseLook, coarseSize);
      evalIndex++;
      if (frame) {
        const renStats = extractMaskedStats(frame.rgba, frame.width, frame.height, false);
        const { score, rawIoU } = computeNormalizedSilhouetteScore(refStatsCoarse, renStats);
        if (score > bestCamScore) {
          bestCamScore = score;
          bestCamIoU = rawIoU;
          bestCam = { azimuthDeg: az, elevationDeg: el, distance: dist };
        }
      }
      onProgress?.({
        stage: "camera",
        iteration: evalIndex,
        maxIterations: totalBudget,
        initialLoss: 0,
        currentLoss: 0,
        alignedCamera: bestCam,
        silhouetteIoU: clamp(bestCamIoU, 0, 1),
        cameraMode,
      });
      await nextFrame();
    }

    // If coarse search found a slightly better initial seed, keep bestCam (already tracked)
    void seedCenter;
  }

  const cameraAlignmentUncertain = bestCamIoU < 0.5;
  driver.setCameraSpherical(bestCam.azimuthDeg, bestCam.elevationDeg, bestCam.distance);

  const evalLook = (
    cfg: LookConfig,
    sz: number,
    refTarget: MaskedFrameStats
  ): { breakdown: LossBreakdown; frameRgba?: Uint8ClampedArray } => {
    const frame = driver.captureMatchFrame(cfg, sz);
    if (!frame) {
      return {
        breakdown: {
          totalLoss: 9.9,
          regionalColorError: 9.9,
          shadowError: 9.9,
          highlightError: 9.9,
          contrastError: 9.9,
        },
      };
    }
    const renStats = extractMaskedStats(frame.rgba, frame.width, frame.height, false);
    return {
      breakdown: computeRegionalLoss(refTarget, renStats, cfg, baseLook),
      frameRgba: frame.rgba,
    };
  };

  // Measure baseline on baseLook FIRST so we only accept improvements
  const baseEvalCoarse = evalLook(baseLook, coarseSize, refStatsCoarse);
  const initialLossCoarse = baseEvalCoarse.breakdown.totalLoss;
  const beforePreviewUrl = baseEvalCoarse.frameRgba
    ? rgbaToDataUrl(baseEvalCoarse.frameRgba, coarseSize, coarseSize)
    : undefined;

  let bestLook = preserveMaterialIdentities(cloneLookConfig(baseLook), baseLook);
  let bestBreakdown = baseEvalCoarse.breakdown;
  let optCount = 0;

  // Test analytical seed; adopt only if strictly better than baseLook
  const seededLook = buildReferenceMatchLook(analysis, 1.0, baseLook);
  const seedEval = evalLook(seededLook, coarseSize, refStatsCoarse);
  optCount++;
  if (seedEval.breakdown.totalLoss < bestBreakdown.totalLoss) {
    bestLook = seededLook;
    bestBreakdown = seedEval.breakdown;
  }

  onProgress?.({
    stage: "optimize",
    iteration: evalIndex + optCount,
    maxIterations: totalBudget,
    initialLoss: initialLossCoarse,
    currentLoss: bestBreakdown.totalLoss,
    alignedCamera: bestCam,
    silhouetteIoU: clamp(bestCamIoU, 0, 1),
    cameraMode,
    cameraAlignmentUncertain,
  });

  type ParamMove = {
    get: (c: LookConfig) => number;
    set: (c: LookConfig, v: number) => void;
    step: number;
    min: number;
    max: number;
  };

  const baseMoves: ParamMove[] = [
    {
      get: (c) => c.postProcessing.exposure,
      set: (c, v) => { c.postProcessing.exposure = v; },
      step: 0.18,
      min: 0.65,
      max: 1.75,
    },
    {
      get: (c) => c.lighting.keyIntensity,
      set: (c, v) => { c.lighting.keyIntensity = v; },
      step: 0.32,
      min: 0.55,
      max: 2.75,
    },
    {
      get: (c) => c.lighting.envIntensity,
      set: (c, v) => { c.lighting.envIntensity = v; },
      step: 0.2,
      min: 0.4,
      max: 1.4,
    },
    {
      get: (c) => c.postProcessing.whiteBalanceTemp,
      set: (c, v) => { c.postProcessing.whiteBalanceTemp = v; },
      step: 0.16,
      min: -0.55,
      max: 0.55,
    },
    {
      get: (c) => c.postProcessing.contrast,
      set: (c, v) => { c.postProcessing.contrast = v; },
      step: 0.12,
      min: 0.78,
      max: 1.45,
    },
    {
      get: (c) => c.postProcessing.saturation,
      set: (c, v) => { c.postProcessing.saturation = v; },
      step: 0.12,
      min: 0.68,
      max: 1.45,
    },
    {
      get: (c) => c.lighting.keyAzimuthDeg,
      set: (c, v) => { c.lighting.keyAzimuthDeg = Math.round(v); },
      step: 32,
      min: -180,
      max: 180,
    },
    {
      get: (c) => c.lighting.keyElevationDeg,
      set: (c, v) => { c.lighting.keyElevationDeg = Math.round(v); },
      step: 14,
      min: 14,
      max: 76,
    },
    {
      get: (c) => c.lighting.fillIntensity,
      set: (c, v) => { c.lighting.fillIntensity = v; },
      step: 0.16,
      min: 0.12,
      max: 0.95,
    },
    {
      get: (c) => c.lighting.hemiIntensity,
      set: (c, v) => { c.lighting.hemiIntensity = v; },
      step: 0.12,
      min: 0.1,
      max: 0.75,
    },
    {
      get: (c) => c.postProcessing.whiteBalanceTint,
      set: (c, v) => { c.postProcessing.whiteBalanceTint = v; },
      step: 0.1,
      min: -0.35,
      max: 0.35,
    },
    {
      get: (c) => c.materialRefinement.roughnessScale,
      set: (c, v) => { c.materialRefinement.roughnessScale = v; },
      step: 0.12,
      min: 0.65,
      max: 1.4,
    },
    {
      get: (c) => c.materialRefinement.albedoWarmth,
      set: (c, v) => { c.materialRefinement.albedoWarmth = v; },
      step: 0.08,
      min: -0.25,
      max: 0.25,
    },
    {
      get: (c) => c.materialRefinement.albedoBrightness,
      set: (c, v) => { c.materialRefinement.albedoBrightness = v; },
      step: 0.08,
      min: 0.82,
      max: 1.22,
    },
  ];

  const stageConfigs: Array<{ scale: number; size: number; refStats: MaskedFrameStats }> = [
    { scale: 1.0, size: coarseSize, refStats: refStatsCoarse },
    { scale: 0.45, size: coarseSize, refStats: refStatsCoarse },
    { scale: 0.2, size: fineSize, refStats: refStatsFine },
  ];

  let convergedReason = "budget_complete";
  let activeInitialLoss = initialLossCoarse;
  let activeRefSize = coarseSize;

  for (let sIdx = 0; sIdx < stageConfigs.length; sIdx++) {
    if (abortSignal?.aborted || optCount >= maxOptEvals || bestBreakdown.totalLoss < 0.03) {
      if (abortSignal?.aborted) convergedReason = "cancelled";
      else if (bestBreakdown.totalLoss < 0.03) convergedReason = "target_reached";
      break;
    }

    const stageCfg = stageConfigs[sIdx];
    if (stageCfg.size !== activeRefSize) {
      // Re-baseline initial & best loss at fine resolution for consistent comparison
      activeRefSize = stageCfg.size;
      activeInitialLoss = evalLook(baseLook, activeRefSize, stageCfg.refStats).breakdown.totalLoss;
      bestBreakdown = evalLook(bestLook, activeRefSize, stageCfg.refStats).breakdown;
    }

    const stageStartLoss = bestBreakdown.totalLoss;
    for (const move of baseMoves) {
      if (abortSignal?.aborted || optCount >= maxOptEvals || bestBreakdown.totalLoss < 0.03) break;
      const curVal = move.get(bestLook);
      const step = move.step * stageCfg.scale;
      for (const dir of [1, -1]) {
        if (abortSignal?.aborted || optCount >= maxOptEvals) break;
        const candVal = clamp(curVal + dir * step, move.min, move.max);
        if (Math.abs(candVal - curVal) < 1e-4) continue;
        const candLook = preserveMaterialIdentities(cloneLookConfig(bestLook), baseLook);
        move.set(candLook, candVal);
        const candEval = evalLook(candLook, stageCfg.size, stageCfg.refStats);
        optCount++;
        if (candEval.breakdown.totalLoss < bestBreakdown.totalLoss - 1e-4) {
          bestBreakdown = candEval.breakdown;
          bestLook = candLook;
          onProgress?.({
            stage: "optimize",
            iteration: evalIndex + optCount,
            maxIterations: totalBudget,
            initialLoss: activeInitialLoss,
            currentLoss: bestBreakdown.totalLoss,
            alignedCamera: bestCam,
            silhouetteIoU: clamp(bestCamIoU, 0, 1),
            cameraMode,
            cameraAlignmentUncertain,
          });
          await nextFrame();
          break;
        }
        onProgress?.({
          stage: "optimize",
          iteration: evalIndex + optCount,
          maxIterations: totalBudget,
          initialLoss: activeInitialLoss,
          currentLoss: bestBreakdown.totalLoss,
          alignedCamera: bestCam,
          silhouetteIoU: clamp(bestCamIoU, 0, 1),
          cameraMode,
          cameraAlignmentUncertain,
        });
        await nextFrame();
      }
    }

    const relGain = (stageStartLoss - bestBreakdown.totalLoss) / Math.max(1e-4, stageStartLoss);
    if (sIdx >= 1 && relGain < 0.005) {
      convergedReason = "converged";
      break;
    }
  }

  if (abortSignal?.aborted) {
    convergedReason = "cancelled";
  }

  // Blend according to requested matchStrength and strictly verify against regression
  let finalLook = blendLookConfigs(baseLook, bestLook, matchStrength);
  const finalCheckSize = fineSize;
  const finalInitialBreakdown = evalLook(baseLook, finalCheckSize, refStatsFine).breakdown;
  const finalEval = evalLook(finalLook, finalCheckSize, refStatsFine);

  let rejectedRegression = false;
  let finalBreakdown = finalEval.breakdown;
  let afterPreviewUrl = finalEval.frameRgba
    ? rgbaToDataUrl(finalEval.frameRgba, finalCheckSize, finalCheckSize)
    : undefined;

  if (finalBreakdown.totalLoss >= finalInitialBreakdown.totalLoss - 1e-4) {
    // Reject regression (or zero-gain blend) and retain best valid result or baseLook
    if (bestBreakdown.totalLoss < finalInitialBreakdown.totalLoss - 1e-4 && matchStrength > 0.5) {
      const recheckBest = evalLook(bestLook, finalCheckSize, refStatsFine);
      if (recheckBest.breakdown.totalLoss < finalInitialBreakdown.totalLoss - 1e-4) {
        finalLook = preserveMaterialIdentities(cloneLookConfig(bestLook), baseLook);
        finalBreakdown = recheckBest.breakdown;
        afterPreviewUrl = recheckBest.frameRgba
          ? rgbaToDataUrl(recheckBest.frameRgba, finalCheckSize, finalCheckSize)
          : afterPreviewUrl;
      } else {
        rejectedRegression = true;
      }
    } else {
      rejectedRegression = true;
    }
  }

  if (rejectedRegression) {
    finalLook = preserveMaterialIdentities(cloneLookConfig(baseLook), baseLook);
    finalBreakdown = finalInitialBreakdown;
    afterPreviewUrl = beforePreviewUrl;
    convergedReason = "rejected_regression";
  }

  const improvementPct =
    finalInitialBreakdown.totalLoss > 1e-4
      ? Number(
          (
            ((finalInitialBreakdown.totalLoss - finalBreakdown.totalLoss) /
              finalInitialBreakdown.totalLoss) *
            100
          ).toFixed(1)
        )
      : 0;

  onProgress?.({
    stage: abortSignal?.aborted ? "cancelled" : "done",
    iteration: evalIndex + optCount,
    maxIterations: totalBudget,
    initialLoss: finalInitialBreakdown.totalLoss,
    currentLoss: finalBreakdown.totalLoss,
    alignedCamera: bestCam,
    silhouetteIoU: clamp(bestCamIoU, 0, 1),
    cameraMode,
    cameraAlignmentUncertain,
  });

  return {
    analysis: {
      ...analysis,
      suggestedExposure: finalLook.postProcessing.exposure,
      suggestedContrast: finalLook.postProcessing.contrast,
      suggestedSaturation: finalLook.postProcessing.saturation,
      suggestedTemp: finalLook.postProcessing.whiteBalanceTemp,
      keyAzimuthDeg: finalLook.lighting.keyAzimuthDeg,
      keyElevationDeg: finalLook.lighting.keyElevationDeg,
      initialLoss: Number(finalInitialBreakdown.totalLoss.toFixed(3)),
      finalLoss: Number(finalBreakdown.totalLoss.toFixed(3)),
      improvementPct,
      regionalColorError: finalBreakdown.regionalColorError,
      shadowError: finalBreakdown.shadowError,
      highlightError: finalBreakdown.highlightError,
      contrastError: finalBreakdown.contrastError,
      silhouetteIoU: Number(clamp(bestCamIoU, 0, 1).toFixed(3)),
      iterationsRun: evalIndex + optCount,
      alignedCamera: bestCam,
      cameraMode,
      cameraAlignmentUncertain,
      rejectedRegression,
      convergedReason,
      beforePreviewUrl,
      afterPreviewUrl,
      referencePreviewUrl: refPreviewUrl,
    },
    matchedLook: finalLook,
  };
}
