import { cloneLookConfig } from "./presets";
import type { LookConfig, SimpleLookControls } from "./types";

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

/**
 * Derive the 6 intuitive Simple Mode values from an underlying LookConfig.
 */
export function extractSimpleControls(cfg: LookConfig): SimpleLookControls {
  const warmth = clamp(
    cfg.postProcessing.whiteBalanceTemp * 1.4 + cfg.materialRefinement.albedoWarmth * 0.8,
    -1,
    1
  );
  const brightness = clamp((cfg.postProcessing.exposure - 1.05) / 0.45, -1, 1);
  const shadowSoftness = clamp((cfg.contactShadow.shadowSoftness - 0.6) / 3.8, 0, 1);
  const glossiness = clamp((1.0 - cfg.materialRefinement.roughnessScale) / 0.45 - cfg.materialRefinement.roughnessOffset * 1.5, -1, 1);
  const visualDepth = clamp(
    ((cfg.postProcessing.contrast - 0.92) / 0.35 + (cfg.materialRefinement.aoMapIntensity - 0.85) / 0.75) * 0.5,
    0,
    1
  );
  const winGlow = cfg.windowEmissive.enabled ? cfg.windowEmissive.intensity : 0;
  const surfWinGlow = cfg.surfaceOverrides?.windows?.enabled
    ? cfg.surfaceOverrides.windows.emissiveIntensity ?? 0
    : 0;
  const interiorGlow = clamp(Math.max(winGlow, surfWinGlow) / 3.0, 0, 1);

  return {
    warmth: Number(warmth.toFixed(2)),
    brightness: Number(brightness.toFixed(2)),
    shadowSoftness: Number(shadowSoftness.toFixed(2)),
    glossiness: Number(glossiness.toFixed(2)),
    visualDepth: Number(visualDepth.toFixed(2)),
    interiorGlow: Number(interiorGlow.toFixed(2)),
  };
}

/**
 * Apply a single intuitive Simple Mode slider onto a LookConfig cleanly and non-destructively.
 */
export function applySimpleControlChange(
  cfg: LookConfig,
  key: keyof SimpleLookControls,
  value: number
): LookConfig {
  const next = cloneLookConfig(cfg);
  if (key === "warmth") {
    const v = clamp(value, -1, 1);
    next.postProcessing.whiteBalanceTemp = Number((v * 0.48).toFixed(3));
    next.materialRefinement.albedoWarmth = Number((v * 0.14).toFixed(3));
    if (v >= 0) {
      next.lighting.keyColor = v > 0.25 ? "#ffe7c8" : "#fff7eb";
    } else {
      next.lighting.keyColor = v < -0.25 ? "#dbeaff" : "#f2f7ff";
    }
  } else if (key === "brightness") {
    const v = clamp(value, -1, 1);
    next.postProcessing.exposure = Number((1.05 + v * 0.45).toFixed(3));
    next.lighting.keyIntensity = Number(clamp(1.45 + v * 0.55, 0.7, 2.6).toFixed(3));
    next.lighting.hemiIntensity = Number(clamp(0.32 + v * 0.14, 0.12, 0.75).toFixed(3));
  } else if (key === "shadowSoftness") {
    const v = clamp(value, 0, 1);
    next.contactShadow.enabled = true;
    next.contactShadow.castDirectionalShadows = true;
    next.contactShadow.shadowSoftness = Number((0.6 + v * 3.8).toFixed(2));
    next.contactShadow.blur = Number((0.3 + v * 0.58).toFixed(2));
    next.contactShadow.opacity = Number(clamp(0.55 - v * 0.18, 0.2, 0.75).toFixed(2));
  } else if (key === "glossiness") {
    const v = clamp(value, -1, 1);
    next.materialRefinement.roughnessScale = Number(clamp(1.0 - v * 0.35, 0.45, 1.55).toFixed(3));
    next.materialRefinement.roughnessOffset = Number(clamp(-v * 0.14, -0.3, 0.3).toFixed(3));
    next.materialRefinement.specularIntensity = Number(clamp(1.0 + v * 0.25, 0.6, 1.45).toFixed(3));
    next.materialRefinement.clearcoat = Number(clamp(Math.max(0, v - 0.35) * 0.35, 0, 0.35).toFixed(3));
  } else if (key === "visualDepth") {
    const v = clamp(value, 0, 1);
    next.postProcessing.contrast = Number((0.94 + v * 0.28).toFixed(3));
    next.materialRefinement.aoMapIntensity = Number((0.85 + v * 0.75).toFixed(3));
    next.materialRefinement.normalStrength = Number((0.92 + v * 0.36).toFixed(3));
    next.contactShadow.enabled = v > 0.08;
    next.contactShadow.aoEnhance = Number((1.0 + v * 0.5).toFixed(2));
    next.postProcessing.vignetteEnabled = v > 0.2;
    next.postProcessing.vignetteIntensity = Number((v * 0.28).toFixed(2));
  } else if (key === "interiorGlow") {
    const v = clamp(value, 0, 1);
    next.windowEmissive.enabled = v > 0.02;
    next.windowEmissive.intensity = Number((v * 3.0).toFixed(2));
    if (v > 0.02 && next.postProcessing.bloomEnabled) {
      next.postProcessing.bloomThreshold = 1.05;
      next.postProcessing.bloomStrength = Number(clamp(0.18 + v * 0.22, 0.1, 0.45).toFixed(2));
    }
  }
  return next;
}
