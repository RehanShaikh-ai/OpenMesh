import React, { useCallback, useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { TransformControls } from "three/examples/jsm/controls/TransformControls.js";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";
import { EffectComposer } from "three/examples/jsm/postprocessing/EffectComposer.js";
import { RenderPass } from "three/examples/jsm/postprocessing/RenderPass.js";
import { UnrealBloomPass } from "three/examples/jsm/postprocessing/UnrealBloomPass.js";
import { OutputPass } from "three/examples/jsm/postprocessing/OutputPass.js";
import { ShaderPass } from "three/examples/jsm/postprocessing/ShaderPass.js";
import { FullScreenQuad } from "three/examples/jsm/postprocessing/Pass.js";
import {
  AlertTriangle,
  Box,
  ChevronUp,
  Columns2,
  Eye,
  Info,
  Loader2,
  Move3d,
  RefreshCcw,
  RotateCw,
  SlidersHorizontal,
  Sparkles,
  SplitSquareHorizontal,
  X,
} from "lucide-react";
import { studioApi } from "../api";
import { profileAssetFromScene } from "../lookdev/assetProfiler";
import { NEUTRAL_LOOK_CONFIG } from "../lookdev/presets";
import {
  applyLookToStyledMaterials,
  createContactShadowTexture,
  createStyledMaterialCache,
  detectMaterialSurfaceRole,
  disposeStyledMaterialCache,
  resolveEffectiveTransparency,
  type MaterialSurfaceRole,
  type StyledMaterialCache,
} from "../lookdev/materialProcessor";
import type { RenderMatchDriver } from "../lookdev/referenceMatch";
import { ColorGradeVignetteShader, SplitCompareShader } from "../lookdev/shaders";
import { classifyPickedSurface } from "../lookdev/surfaceMasks";
import type {
  AssetLookProfile,
  CompareMode,
  LookConfig,
  PickedSurfaceSample,
  SurfaceKey,
  ToneMappingMode,
  TransparencyMode,
} from "../lookdev/types";
import type { GeometryProfile, JobRecord, TransformConfig, TransformGizmoMode } from "../types";

type ShadingMode =
  | "pbr"
  | "clay"
  | "wireframe"
  | "albedo"
  | "normal"
  | "roughness"
  | "metallic"
  | "ao"
  | "alpha";

interface Props {
  job: JobRecord | null;
  activeVariant: string;
  lookConfig: LookConfig;
  activePresetName: string;
  compareMode: CompareMode;
  lookDevOpen: boolean;
  transformConfig: TransformConfig;
  gizmoMode: TransformGizmoMode;
  transformOpen: boolean;
  previewMaskSurface?: SurfaceKey | null;
  pickSurfaceActive?: boolean;
  onToggleLookDev: () => void;
  onToggleTransform: () => void;
  onCompareModeChange: (mode: CompareMode) => void;
  onChangeTransparencyMode?: (mode: TransparencyMode) => void;
  onCommitTransform: (next: TransformConfig) => void;
  onRawBoundsLoaded?: (rawDims: [number, number, number]) => void;
  onPickedSurface?: (sample: PickedSurfaceSample) => void;
  onAssetProfiled?: (profile: AssetLookProfile) => void;
  onRegisterLookDevDriver?: (driver: RenderMatchDriver | null) => void;
  onRegisterCaptureRender?: (fn: (() => void) | null) => void;
  onOpenCreate?: () => void;
  onSelectVariant?: (variant: string) => void;
  onRefresh?: () => Promise<void>;
  onError?: (msg: string) => void;
}

const CHANNEL_MODES: Array<{ key: ShadingMode; label: string }> = [
  { key: "albedo", label: "Base Color" },
  { key: "normal", label: "Normal" },
  { key: "roughness", label: "Roughness" },
  { key: "metallic", label: "Metallic" },
  { key: "ao", label: "Ambient Occlusion" },
  { key: "alpha", label: "Alpha Channel" },
];

const TONE_MAPPING_MAP: Record<ToneMappingMode, THREE.ToneMapping> = {
  aces: THREE.ACESFilmicToneMapping,
  agx: THREE.AgXToneMapping,
  neutral: THREE.NeutralToneMapping,
  reinhard: THREE.ReinhardToneMapping,
  linear: THREE.LinearToneMapping,
};

function sphericalToCartesian(radius: number, azimuthDeg: number, elevationDeg: number): THREE.Vector3 {
  const az = THREE.MathUtils.degToRad(azimuthDeg);
  const el = THREE.MathUtils.degToRad(elevationDeg);
  const cosEl = Math.cos(el);
  return new THREE.Vector3(
    radius * cosEl * Math.sin(az),
    radius * Math.sin(el),
    radius * cosEl * Math.cos(az)
  );
}

function extractChannelTexture(
  srcTex: THREE.Texture | null | undefined,
  channelIndex: 0 | 1 | 2 | 3
): THREE.Texture | null {
  if (!srcTex || !srcTex.image) return null;
  const img = srcTex.image as HTMLImageElement | HTMLCanvasElement | ImageBitmap;
  const w = Math.min(2048, img.width || 1024);
  const h = Math.min(2048, img.height || 1024);
  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d");
  if (!ctx) return null;
  ctx.drawImage(img as CanvasImageSource, 0, 0, w, h);
  const imgData = ctx.getImageData(0, 0, w, h);
  const d = imgData.data;
  for (let i = 0; i < d.length; i += 4) {
    const v = d[i + channelIndex];
    d[i] = v;
    d[i + 1] = v;
    d[i + 2] = v;
    d[i + 3] = 255;
  }
  ctx.putImageData(imgData, 0, 0);
  const out = new THREE.CanvasTexture(canvas);
  out.flipY = srcTex.flipY;
  // PBR scalar maps (roughness, metallic, AO, alpha) are linear data
  out.colorSpace = THREE.NoColorSpace;
  out.needsUpdate = true;
  return out;
}

function sampleTexturePixelAtUv(
  tex: THREE.Texture | null | undefined,
  uv: THREE.Vector2
): [number, number, number] | null {
  if (!tex || !tex.image) return null;
  const img = tex.image as HTMLImageElement | HTMLCanvasElement | ImageBitmap;
  const w = Math.min(512, (img as HTMLImageElement).naturalWidth || img.width || 256);
  const h = Math.min(512, (img as HTMLImageElement).naturalHeight || img.height || 256);
  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d");
  if (!ctx) return null;
  ctx.drawImage(img as CanvasImageSource, 0, 0, w, h);
  const u = ((uv.x % 1) + 1) % 1;
  const v = ((uv.y % 1) + 1) % 1;
  const px = Math.min(w - 1, Math.max(0, Math.floor(u * w)));
  const py = Math.min(h - 1, Math.max(0, Math.floor((tex.flipY ? 1 - v : v) * h)));
  const p = ctx.getImageData(px, py, 1, 1).data;
  return [p[0] / 255, p[1] / 255, p[2] / 255];
}

export const Viewport3D: React.FC<Props> = ({
  job,
  activeVariant,
  lookConfig,
  activePresetName,
  compareMode,
  lookDevOpen,
  transformConfig,
  gizmoMode,
  transformOpen,
  previewMaskSurface = null,
  pickSurfaceActive = false,
  onToggleLookDev,
  onToggleTransform,
  onCompareModeChange,
  onChangeTransparencyMode,
  onCommitTransform,
  onRawBoundsLoaded,
  onPickedSurface,
  onAssetProfiled,
  onRegisterLookDevDriver,
  onRegisterCaptureRender,
  onOpenCreate,
  onSelectVariant,
  onRefresh,
  onError,
}) => {
  const mountRef = useRef<HTMLDivElement | null>(null);
  const sceneRef = useRef<THREE.Scene | null>(null);
  const cameraRef = useRef<THREE.PerspectiveCamera | null>(null);
  const controlsRef = useRef<OrbitControls | null>(null);
  const transformControlsRef = useRef<TransformControls | null>(null);
  const transformHelperRef = useRef<THREE.Object3D | null>(null);
  const rendererRef = useRef<THREE.WebGLRenderer | null>(null);
  const composerRef = useRef<EffectComposer | null>(null);
  const beforeComposerRef = useRef<EffectComposer | null>(null);
  const bloomPassRef = useRef<UnrealBloomPass | null>(null);
  const colorGradePassRef = useRef<ShaderPass | null>(null);
  const splitQuadRef = useRef<FullScreenQuad | null>(null);
  const splitMatRef = useRef<THREE.ShaderMaterial | null>(null);

  const displayNormGroupRef = useRef<THREE.Group | null>(null);
  const userTransformGroupRef = useRef<THREE.Group | null>(null);
  const pivotOffsetGroupRef = useRef<THREE.Group | null>(null);
  const modelGroupRef = useRef<THREE.Group | null>(null);
  const rawBoundsRef = useRef<{
    min: THREE.Vector3;
    max: THREE.Vector3;
    center: THREE.Vector3;
    size: THREE.Vector3;
    displayScale: number;
  } | null>(null);

  const gridRef = useRef<THREE.GridHelper | null>(null);
  const keyLightRef = useRef<THREE.DirectionalLight | null>(null);
  const fillLightRef = useRef<THREE.DirectionalLight | null>(null);
  const rimLightRef = useRef<THREE.DirectionalLight | null>(null);
  const hemiLightRef = useRef<THREE.HemisphereLight | null>(null);
  const shadowPlaneRef = useRef<THREE.Mesh | null>(null);
  const contactShadowMeshRef = useRef<THREE.Mesh | null>(null);
  const contactShadowMatRef = useRef<THREE.MeshBasicMaterial | null>(null);
  const contactShadowTexRef = useRef<THREE.CanvasTexture | null>(null);
  const contactShadowParamsRef = useRef<{ spread: number; blur: number }>({ spread: 1.1, blur: 0.58 });
  const lastBgColorRef = useRef<string>("");
  const lastAssignedModeRef = useRef<string>("");

  const origMaterialsRef = useRef<Map<string, THREE.Material | THREE.Material[]>>(new Map());
  const origTransparencyRef = useRef<
    WeakMap<
      THREE.Material,
      {
        transparent: boolean;
        opacity: number;
        alphaTest: number;
        depthWrite: boolean;
        transmission: number;
        side: THREE.Side;
        surfaceRole: MaterialSurfaceRole;
      }
    >
  >(new WeakMap());
  const glassPrepassesRef = useRef<Array<{ prepass: THREE.Mesh; source: THREE.Mesh }>>([]);
  const styledCacheRef = useRef<StyledMaterialCache | null>(null);
  const generatedChannelTexRef = useRef<THREE.Texture[]>([]);
  const debugMaterialsRef = useRef<THREE.Material[]>([]);
  const toolbarRef = useRef<HTMLDivElement | null>(null);

  const lookConfigRef = useRef<LookConfig>(lookConfig);
  const compareModeRef = useRef<CompareMode>(compareMode);
  const shadingRef = useRef<ShadingMode>("pbr");
  const splitPosRef = useRef<number>(0.5);
  const activeVariantRef = useRef<string>(activeVariant);
  const jobRef = useRef<JobRecord | null>(job);
  const transformConfigRef = useRef<TransformConfig>(transformConfig);
  const onCommitTransformRef = useRef(onCommitTransform);
  const pickSurfaceActiveRef = useRef(pickSurfaceActive);
  const onPickedSurfaceRef = useRef(onPickedSurface);

  const [shading, setShading] = useState<ShadingMode>("pbr");
  const [bakedAlphaOverride, setBakedAlphaOverride] = useState<TransparencyMode | null>(null);
  const bakedAlphaOverrideRef = useRef<TransparencyMode | null>(null);
  const [turntable, setTurntable] = useState(false);
  const [splitRef, setSplitRef] = useState(false);
  const [splitPos, setSplitPos] = useState(0.5);
  const [draggingSplit, setDraggingSplit] = useState(false);
  const [loadingGlb, setLoadingGlb] = useState(false);
  const [loadProgressPct, setLoadProgressPct] = useState<number | null>(null);
  const [loadErr, setLoadErr] = useState<string | null>(null);
  const [reloadNonce, setReloadNonce] = useState(0);
  const [openMenu, setOpenMenu] = useState<"maps" | "alpha" | "inspector" | null>(null);
  const [dismissedWarnings, setDismissedWarnings] = useState<Record<string, boolean>>({});
  const [refiningLocal, setRefiningLocal] = useState(false);
  const [reprocessingProfile, setReprocessingProfile] = useState<string | null>(null);

  lookConfigRef.current = lookConfig;
  compareModeRef.current = compareMode;
  shadingRef.current = shading;
  bakedAlphaOverrideRef.current = bakedAlphaOverride;
  splitPosRef.current = splitPos;
  activeVariantRef.current = activeVariant;
  jobRef.current = job;
  transformConfigRef.current = transformConfig;
  onCommitTransformRef.current = onCommitTransform;
  pickSurfaceActiveRef.current = pickSurfaceActive;
  onPickedSurfaceRef.current = onPickedSurface;

  const activeDerivative =
    activeVariant !== "master" ? job?.derivatives?.[activeVariant] ?? null : null;
  const activeVariantLabel =
    activeVariant === "master"
      ? "Master GLB"
      : activeDerivative?.label || activeVariant;

  const isBakedLookVariant = useCallback(() => {
    const v = activeVariantRef.current;
    if (v === "refined_materials") return true;
    return Boolean(jobRef.current?.derivatives?.[v]?.includes_lookdev);
  }, []);

  const glbUrl =
    job && job.status === "COMPLETED" && job.master_glb_path
      ? activeVariant === "master" || activeDerivative
        ? `/api/jobs/${job.id}/glb?variant=${encodeURIComponent(activeVariant)}&v=${encodeURIComponent(
            activeDerivative
              ? `${activeDerivative.size_bytes}_${activeDerivative.face_count}_${job.updated_at}`
              : String(job.updated_at)
          )}&r=${reloadNonce}`
        : null
      : null;

  const syncTransformGroups = useCallback((cfg: TransformConfig) => {
    const normGrp = displayNormGroupRef.current;
    const userGrp = userTransformGroupRef.current;
    const pivotGrp = pivotOffsetGroupRef.current;
    const rb = rawBoundsRef.current;
    const keyLight = keyLightRef.current;
    const contactMesh = contactShadowMeshRef.current;
    if (!normGrp || !userGrp || !pivotGrp || !rb) return;

    const v = activeVariantRef.current;
    const activeDeriv = v !== "master" ? jobRef.current?.derivatives?.[v] ?? null : null;
    if (activeDeriv?.includes_transform) {
      // Derivative already has user transform baked into vertex buffers
      pivotGrp.position.set(0, 0, 0);
      userGrp.position.set(0, 0, 0);
      userGrp.rotation.set(0, 0, 0, "XYZ");
      userGrp.scale.set(1, 1, 1);
    } else {
      if (cfg.pivot_mode === "center") {
        pivotGrp.position.set(-rb.center.x, -rb.center.y, -rb.center.z);
      } else if (cfg.pivot_mode === "origin") {
        pivotGrp.position.set(0, 0, 0);
      } else {
        pivotGrp.position.set(-rb.center.x, -rb.min.y, -rb.center.z);
      }

      userGrp.position.set(cfg.translation[0], cfg.translation[1], cfg.translation[2]);
      userGrp.rotation.set(
        THREE.MathUtils.degToRad(cfg.rotation_deg[0]),
        THREE.MathUtils.degToRad(cfg.rotation_deg[1]),
        THREE.MathUtils.degToRad(cfg.rotation_deg[2]),
        "XYZ"
      );
      userGrp.scale.set(cfg.scale[0], cfg.scale[1], cfg.scale[2]);
    }
    normGrp.updateMatrixWorld(true);

    // Fit directional shadow frustum and contact shadow disc footprint to transformed world bounds
    const worldBox = new THREE.Box3().setFromObject(normGrp);
    const worldSize = worldBox.getSize(new THREE.Vector3());
    const worldCenter = worldBox.getCenter(new THREE.Vector3());
    if (keyLight) {
      const frustumHalf = Math.max(1.25, Math.max(worldSize.x, worldSize.y, worldSize.z) * 0.95);
      keyLight.shadow.camera.left = -frustumHalf;
      keyLight.shadow.camera.right = frustumHalf;
      keyLight.shadow.camera.top = frustumHalf;
      keyLight.shadow.camera.bottom = -frustumHalf;
      keyLight.shadow.camera.updateProjectionMatrix();
    }
    if (contactMesh) {
      const spread = Math.max(0.5, lookConfigRef.current.contactShadow.spread);
      const sx = Math.max(0.45, worldSize.x) * 1.15 * spread;
      const sz = Math.max(0.45, worldSize.z) * 1.15 * spread;
      contactMesh.position.set(worldCenter.x, -0.497, worldCenter.z);
      contactMesh.scale.set(sx, sz, 1);
    }
  }, []);

  const applySceneAndPostState = useCallback((cfg: LookConfig, allowPost: boolean, skipBg = false) => {
    const scene = sceneRef.current;
    const renderer = rendererRef.current;
    const keyLight = keyLightRef.current;
    const fillLight = fillLightRef.current;
    const rimLight = rimLightRef.current;
    const hemiLight = hemiLightRef.current;
    const grid = gridRef.current;
    const shadowPlane = shadowPlaneRef.current;
    const contactMesh = contactShadowMeshRef.current;
    const contactMat = contactShadowMatRef.current;
    const bloomPass = bloomPassRef.current;
    const gradePass = colorGradePassRef.current;
    if (!scene || !renderer) return;

    const l = cfg.lighting;
    if (!skipBg && lastBgColorRef.current !== l.backgroundColor) {
      if (scene.background instanceof THREE.Color) {
        scene.background.set(l.backgroundColor);
      } else {
        scene.background = new THREE.Color(l.backgroundColor);
      }
      lastBgColorRef.current = l.backgroundColor;
    }
    scene.environmentIntensity = l.envIntensity;
    scene.environmentRotation.set(0, THREE.MathUtils.degToRad(l.envRotationDeg), 0);

    if (grid) {
      grid.visible = l.showGrid;
    }

    if (keyLight) {
      keyLight.color.set(l.keyColor);
      keyLight.intensity = l.keyIntensity;
      keyLight.position.copy(sphericalToCartesian(6.5, l.keyAzimuthDeg, l.keyElevationDeg));
      keyLight.castShadow = cfg.contactShadow.enabled && cfg.contactShadow.castDirectionalShadows;
      keyLight.shadow.radius = cfg.contactShadow.shadowSoftness;
    }
    if (fillLight) {
      fillLight.color.set(l.fillColor);
      fillLight.intensity = l.fillIntensity;
      fillLight.position.copy(sphericalToCartesian(6.0, l.keyAzimuthDeg - 105, Math.max(12, l.keyElevationDeg - 10)));
    }
    if (rimLight) {
      rimLight.color.set(l.rimColor);
      rimLight.intensity = l.rimIntensity;
      rimLight.position.copy(sphericalToCartesian(6.0, l.rimAzimuthDeg, l.rimElevationDeg));
    }
    if (hemiLight) {
      hemiLight.color.set(l.hemiSkyColor);
      hemiLight.groundColor.set(l.hemiGroundColor);
      hemiLight.intensity = l.hemiIntensity;
    }

    if (shadowPlane) {
      shadowPlane.visible = cfg.contactShadow.enabled && cfg.contactShadow.castDirectionalShadows;
      const sMat = shadowPlane.material as THREE.ShadowMaterial;
      sMat.opacity = Math.min(0.75, cfg.contactShadow.opacity * 0.68);
    }

    if (contactMesh && contactMat) {
      contactMesh.visible = cfg.contactShadow.enabled;
      contactMat.opacity = cfg.contactShadow.opacity;
    }

    const p = cfg.postProcessing;
    renderer.toneMapping = allowPost ? TONE_MAPPING_MAP[p.toneMapping] : THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = allowPost ? p.exposure : NEUTRAL_LOOK_CONFIG.postProcessing.exposure;

    if (bloomPass) {
      bloomPass.enabled = allowPost && p.bloomEnabled;
      bloomPass.strength = p.bloomStrength;
      bloomPass.threshold = p.bloomThreshold;
      bloomPass.radius = p.bloomRadius;
    }
    if (gradePass) {
      gradePass.enabled = allowPost;
      gradePass.uniforms.uContrast.value = p.contrast;
      gradePass.uniforms.uSaturation.value = p.saturation;
      gradePass.uniforms.uWhiteBalanceTemp.value = p.whiteBalanceTemp;
      gradePass.uniforms.uWhiteBalanceTint.value = p.whiteBalanceTint;
      gradePass.uniforms.uVignetteEnabled.value = p.vignetteEnabled ? 1.0 : 0.0;
      gradePass.uniforms.uVignetteIntensity.value = p.vignetteIntensity;
      gradePass.uniforms.uVignetteSmoothness.value = p.vignetteSmoothness;
    }
  }, []);

  const syncGlassDepthPrepasses = useCallback((useStyledPass?: boolean) => {
    const pairs = glassPrepassesRef.current;
    if (!pairs.length) return;
    const curShading = shadingRef.current;
    const baked = isBakedLookVariant();
    const effMode: TransparencyMode = baked
      ? bakedAlphaOverrideRef.current ?? "auto"
      : useStyledPass === false
      ? "auto"
      : lookConfigRef.current.materialRefinement.transparencyMode || "auto";
    const allowPrepass = curShading === "pbr" && effMode === "auto";
    for (const { prepass, source } of pairs) {
      const mats = Array.isArray(source.material) ? source.material : [source.material];
      const mat0 = mats[0] as THREE.MeshPhysicalMaterial | undefined;
      const isAlphaGlass = Boolean(
        mat0 && mat0.transparent && !mat0.depthWrite && (mat0.transmission ?? 0) <= 0.02
      );
      prepass.visible = allowPrepass && isAlphaGlass;
    }
  }, [isBakedLookVariant]);

  const assignMeshMaterials = useCallback((useStyled: boolean, force = false) => {
    const root = modelGroupRef.current;
    if (!root) return;
    // Prevent double-application of LookDev material edits onto already-baked derivatives
    const effectiveStyled = useStyled && !isBakedLookVariant();
    const modeTag = `${effectiveStyled ? "styled" : "orig"}:${activeVariantRef.current}`;
    if (force || lastAssignedModeRef.current !== modeTag) {
      lastAssignedModeRef.current = modeTag;
      root.traverse((obj) => {
        if (!(obj as THREE.Mesh).isMesh || obj.userData?.__isGlassDepthPrepass) return;
        const mesh = obj as THREE.Mesh;
        const target = effectiveStyled
          ? styledCacheRef.current?.styledMaterials.get(mesh.uuid) || origMaterialsRef.current.get(mesh.uuid)
          : origMaterialsRef.current.get(mesh.uuid);
        if (target) {
          mesh.material = target;
        }
      });
    }
    syncGlassDepthPrepasses(useStyled);
  }, [isBakedLookVariant, syncGlassDepthPrepasses]);

  const renderFrameNow = useCallback(() => {
    const renderer = rendererRef.current;
    const composer = composerRef.current;
    const beforeComposer = beforeComposerRef.current;
    const splitQuad = splitQuadRef.current;
    const splitMat = splitMatRef.current;
    const container = mountRef.current;
    if (!renderer || !composer || !container) return;

    const currentShading = shadingRef.current;
    const currentCompare = compareModeRef.current;
    const currentLook = lookConfigRef.current;

    if (currentShading === "pbr" && currentCompare === "split" && beforeComposer && splitQuad && splitMat) {
      assignMeshMaterials(false, true);
      applySceneAndPostState(NEUTRAL_LOOK_CONFIG, false);
      beforeComposer.renderToScreen = false;
      beforeComposer.render();

      assignMeshMaterials(true, true);
      applySceneAndPostState(currentLook, true);
      composer.renderToScreen = false;
      composer.render();

      splitMat.uniforms.tBefore.value = beforeComposer.readBuffer.texture;
      splitMat.uniforms.tAfter.value = composer.readBuffer.texture;
      splitMat.uniforms.uSplitX.value = splitPosRef.current;
      splitMat.uniforms.uResolutionX.value = Math.max(1, container.clientWidth) * renderer.getPixelRatio();
      renderer.setRenderTarget(null);
      splitQuad.render(renderer);
      return;
    }

    if (currentShading === "pbr" && currentCompare === "before") {
      assignMeshMaterials(false);
      applySceneAndPostState(NEUTRAL_LOOK_CONFIG, false);
      composer.renderToScreen = true;
      composer.render();
      return;
    }

    if (currentShading === "pbr") {
      assignMeshMaterials(true);
      applySceneAndPostState(currentLook, true);
    } else {
      applySceneAndPostState(NEUTRAL_LOOK_CONFIG, false);
    }
    composer.renderToScreen = true;
    composer.render();
  }, [applySceneAndPostState, assignMeshMaterials]);

  useEffect(() => {
    if (!openMenu) return;
    const onDown = (e: MouseEvent) => {
      if (toolbarRef.current && !toolbarRef.current.contains(e.target as Node)) {
        setOpenMenu(null);
      }
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setOpenMenu(null);
    };
    window.addEventListener("mousedown", onDown);
    window.addEventListener("keydown", onKey);
    return () => {
      window.removeEventListener("mousedown", onDown);
      window.removeEventListener("keydown", onKey);
    };
  }, [openMenu]);

  // Register PNG capture handler (hides transform gizmo cleanly during snapshot)
  useEffect(() => {
    if (!onRegisterCaptureRender) return;
    onRegisterCaptureRender(() => {
      const renderer = rendererRef.current;
      const helper = transformHelperRef.current;
      if (!renderer) return;
      const prevHelperVis = helper ? helper.visible : false;
      if (helper) helper.visible = false;
      renderFrameNow();
      const dataUrl = renderer.domElement.toDataURL("image/png");
      if (helper) helper.visible = prevHelperVis;
      const a = document.createElement("a");
      const stem = job?.source_filename ? job.source_filename.replace(/\.[^.]+$/, "") : "openmesh_render";
      const slug = activePresetName.toLowerCase().replace(/[^a-z0-9]+/g, "_");
      a.href = dataUrl;
      a.download = `${stem}_${slug}.png`;
      a.click();
    });
    return () => onRegisterCaptureRender(null);
  }, [activePresetName, job?.source_filename, onRegisterCaptureRender, renderFrameNow]);

  // Register Iterative Render Match Driver
  useEffect(() => {
    if (!onRegisterLookDevDriver) return;
    const driver: RenderMatchDriver = {
      getCameraSpherical: () => {
        const cam = cameraRef.current;
        const ctrls = controlsRef.current;
        if (!cam || !ctrls) return { azimuthDeg: 38, elevationDeg: 24, distance: 2.3 };
        const offset = cam.position.clone().sub(ctrls.target);
        const distance = Math.max(0.4, offset.length());
        const elevationDeg = THREE.MathUtils.radToDeg(Math.asin(THREE.MathUtils.clamp(offset.y / distance, -0.99, 0.99)));
        const azimuthDeg = THREE.MathUtils.radToDeg(Math.atan2(offset.x, offset.z));
        return { azimuthDeg, elevationDeg, distance };
      },
      setCameraSpherical: (azimuthDeg, elevationDeg, distance) => {
        const cam = cameraRef.current;
        const ctrls = controlsRef.current;
        if (!cam || !ctrls) return;
        const pos = sphericalToCartesian(distance, azimuthDeg, elevationDeg).add(ctrls.target);
        cam.position.copy(pos);
        cam.lookAt(ctrls.target);
        ctrls.update();
      },
      captureMatchFrame: (lookOverride, size = 96) => {
        const renderer = rendererRef.current;
        const scene = sceneRef.current;
        const cam = cameraRef.current;
        const grid = gridRef.current;
        const shadowPlane = shadowPlaneRef.current;
        const contactMesh = contactShadowMeshRef.current;
        const helper = transformHelperRef.current;
        if (!renderer || !scene || !cam) return null;

        const prevBg = scene.background;
        const prevGrid = grid ? grid.visible : false;
        const prevShadow = shadowPlane ? shadowPlane.visible : false;
        const prevContact = contactMesh ? contactMesh.visible : false;
        const prevHelper = helper ? helper.visible : false;
        const prevAspect = cam.aspect;
        const prevClearAlpha = renderer.getClearAlpha();

        scene.background = null;
        if (grid) grid.visible = false;
        if (shadowPlane) shadowPlane.visible = false;
        if (contactMesh) contactMesh.visible = false;
        if (helper) helper.visible = false;

        if (lookOverride && styledCacheRef.current && !isBakedLookVariant()) {
          applyLookToStyledMaterials(styledCacheRef.current, lookOverride, null);
        }
        assignMeshMaterials(true, true);
        applySceneAndPostState(lookOverride || lookConfigRef.current, true, true);

        const rt = new THREE.WebGLRenderTarget(size, size, {
          type: THREE.UnsignedByteType,
          format: THREE.RGBAFormat,
        });
        const mComp = new EffectComposer(renderer, rt);
        mComp.renderToScreen = false;
        mComp.setPixelRatio(1);
        mComp.setSize(size, size);
        const rPass = new RenderPass(scene, cam);
        rPass.clear = true;
        rPass.clearColor = new THREE.Color(0x000000);
        rPass.clearAlpha = 0;
        const gPass = new ShaderPass(ColorGradeVignetteShader);
        const p = (lookOverride || lookConfigRef.current).postProcessing;
        gPass.uniforms.uContrast.value = p.contrast;
        gPass.uniforms.uSaturation.value = p.saturation;
        gPass.uniforms.uWhiteBalanceTemp.value = p.whiteBalanceTemp;
        gPass.uniforms.uWhiteBalanceTint.value = p.whiteBalanceTint;
        gPass.uniforms.uVignetteEnabled.value = 0.0;
        const outPass = new OutputPass();
        mComp.addPass(rPass);
        mComp.addPass(gPass);
        mComp.addPass(outPass);

        cam.aspect = 1.0;
        cam.updateProjectionMatrix();
        renderer.setClearColor(0x000000, 0);
        mComp.render();

        // Read back rendered sRGB RGBA8 pixels from mComp.readBuffer
        const rawPx = new Uint8Array(size * size * 4);
        renderer.readRenderTargetPixels(mComp.readBuffer, 0, 0, size, size, rawPx);
        renderer.setRenderTarget(null);

        // Flip Y from WebGL bottom-up to standard top-down RGBA
        const flipped = new Uint8ClampedArray(size * size * 4);
        const rowBytes = size * 4;
        for (let y = 0; y < size; y++) {
          const srcOff = (size - 1 - y) * rowBytes;
          const dstOff = y * rowBytes;
          flipped.set(rawPx.subarray(srcOff, srcOff + rowBytes), dstOff);
        }

        mComp.dispose();
        rt.dispose();

        cam.aspect = prevAspect;
        cam.updateProjectionMatrix();
        renderer.setClearAlpha(prevClearAlpha);
        scene.background = prevBg;
        lastBgColorRef.current = "";
        if (grid) grid.visible = prevGrid;
        if (shadowPlane) shadowPlane.visible = prevShadow;
        if (contactMesh) contactMesh.visible = prevContact;
        if (helper) helper.visible = prevHelper;
        if (lookOverride && styledCacheRef.current && !isBakedLookVariant()) {
          applyLookToStyledMaterials(styledCacheRef.current, lookConfigRef.current, null);
        }
        applySceneAndPostState(lookConfigRef.current, true);

        return { rgba: flipped, width: size, height: size };
      },
    };
    onRegisterLookDevDriver(driver);
    return () => onRegisterLookDevDriver(null);
  }, [applySceneAndPostState, assignMeshMaterials, onRegisterLookDevDriver]);

  // Initialize Three.js WebGL Viewport & Post-Processing Composer once
  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;

    const width = Math.max(1, container.clientWidth);
    const height = Math.max(1, container.clientHeight);

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x101112);

    const camera = new THREE.PerspectiveCamera(42, width / height, 0.01, 100);
    camera.position.set(1.35, 0.85, 1.65);

    const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "high-performance" });
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    renderer.setPixelRatio(dpr);
    renderer.setSize(width, height);
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.05;
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.shadowMap.enabled = true;
    // PCFShadowMap respects directional light shadow.radius for Shadow Softness control
    renderer.shadowMap.type = THREE.PCFShadowMap;
    container.appendChild(renderer.domElement);

    const pmrem = new THREE.PMREMGenerator(renderer);
    const envTex = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
    scene.environment = envTex;

    const grid = new THREE.GridHelper(4, 24, 0x2a2d30, 0x1a1c1e);
    grid.position.y = -0.5;
    scene.add(grid);

    const shadowPlane = new THREE.Mesh(
      new THREE.PlaneGeometry(6, 6),
      new THREE.ShadowMaterial({ opacity: 0.35 })
    );
    shadowPlane.rotation.x = -Math.PI / 2;
    shadowPlane.position.y = -0.499;
    shadowPlane.receiveShadow = true;
    shadowPlane.visible = false;
    scene.add(shadowPlane);

    const contactTex = createContactShadowTexture(1.1, 0.58);
    const contactMat = new THREE.MeshBasicMaterial({
      map: contactTex,
      transparent: true,
      opacity: 0.42,
      depthWrite: false,
    });
    const contactMesh = new THREE.Mesh(new THREE.PlaneGeometry(1.0, 1.0), contactMat);
    contactMesh.rotation.x = -Math.PI / 2;
    contactMesh.position.y = -0.497;
    contactMesh.visible = false;
    scene.add(contactMesh);

    const keyLight = new THREE.DirectionalLight(0xffffff, 1.35);
    keyLight.position.set(3, 5, 4);
    keyLight.shadow.mapSize.set(2048, 2048);
    keyLight.shadow.camera.near = 0.5;
    keyLight.shadow.camera.far = 16;
    const d = 1.6;
    keyLight.shadow.camera.left = -d;
    keyLight.shadow.camera.right = d;
    keyLight.shadow.camera.top = d;
    keyLight.shadow.camera.bottom = -d;
    keyLight.shadow.bias = -0.0002;
    keyLight.shadow.normalBias = 0.02;
    scene.add(keyLight);

    const fillLight = new THREE.DirectionalLight(0xdce8ff, 0.35);
    fillLight.position.set(-4, 2, 3);
    scene.add(fillLight);

    const rimLight = new THREE.DirectionalLight(0x9ec5ff, 0.55);
    rimLight.position.set(-4, 2, -3);
    scene.add(rimLight);

    const hemiLight = new THREE.HemisphereLight(0xeef4ff, 0x1e222a, 0.28);
    scene.add(hemiLight);

    // MSAA-enabled HDR Post-processing composer: Render -> Bloom -> Linear Color Grade -> OutputPass (ToneMap + sRGB)
    const composerTarget = new THREE.WebGLRenderTarget(
      Math.max(1, Math.floor(width * dpr)),
      Math.max(1, Math.floor(height * dpr)),
      { type: THREE.HalfFloatType, samples: 4 }
    );
    const composer = new EffectComposer(renderer, composerTarget);
    const renderPass = new RenderPass(scene, camera);
    const bloomPass = new UnrealBloomPass(new THREE.Vector2(width, height), 0.22, 0.38, 1.12);
    bloomPass.enabled = false;
    const colorGradePass = new ShaderPass(ColorGradeVignetteShader);
    const outputPass = new OutputPass();

    composer.addPass(renderPass);
    composer.addPass(bloomPass);
    composer.addPass(colorGradePass);
    composer.addPass(outputPass);

    const beforeTarget = new THREE.WebGLRenderTarget(
      Math.max(1, Math.floor(width * dpr)),
      Math.max(1, Math.floor(height * dpr)),
      { type: THREE.HalfFloatType, samples: 4 }
    );
    const beforeComposer = new EffectComposer(renderer, beforeTarget);
    beforeComposer.renderToScreen = false;
    beforeComposer.addPass(new RenderPass(scene, camera));
    beforeComposer.addPass(new OutputPass());

    const splitMat = new THREE.ShaderMaterial({
      uniforms: THREE.UniformsUtils.clone(SplitCompareShader.uniforms),
      vertexShader: SplitCompareShader.vertexShader,
      fragmentShader: SplitCompareShader.fragmentShader,
      depthTest: false,
      depthWrite: false,
    });
    const splitQuad = new FullScreenQuad(splitMat);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.06;
    controls.autoRotateSpeed = 1.6;

    const transformControls = new TransformControls(camera, renderer.domElement);
    const tHelper = transformControls.getHelper();
    tHelper.visible = false;
    scene.add(tHelper);

    transformControls.addEventListener("dragging-changed", (event) => {
      controls.enabled = !event.value;
    });
    transformControls.addEventListener("mouseUp", () => {
      const userGrp = userTransformGroupRef.current;
      if (!userGrp) return;
      const cur = transformConfigRef.current;
      const next: TransformConfig = {
        ...cur,
        translation: [
          Number(userGrp.position.x.toFixed(4)),
          Number(userGrp.position.y.toFixed(4)),
          Number(userGrp.position.z.toFixed(4)),
        ],
        rotation_deg: [
          Number(THREE.MathUtils.radToDeg(userGrp.rotation.x).toFixed(2)),
          Number(THREE.MathUtils.radToDeg(userGrp.rotation.y).toFixed(2)),
          Number(THREE.MathUtils.radToDeg(userGrp.rotation.z).toFixed(2)),
        ],
        scale: [
          Number(Math.max(0.05, userGrp.scale.x).toFixed(4)),
          Number(Math.max(0.05, userGrp.scale.y).toFixed(4)),
          Number(Math.max(0.05, userGrp.scale.z).toFixed(4)),
        ],
      };
      onCommitTransformRef.current(next);
    });

    // 3D surface raycast picker on pointer click when pickSurfaceActive is enabled
    const raycaster = new THREE.Raycaster();
    const pointerDownPos = new THREE.Vector2();
    const onCanvasPointerDown = (ev: PointerEvent) => {
      pointerDownPos.set(ev.clientX, ev.clientY);
    };
    const onCanvasPointerUp = (ev: PointerEvent) => {
      if (!pickSurfaceActiveRef.current || !modelGroupRef.current) return;
      if (Math.hypot(ev.clientX - pointerDownPos.x, ev.clientY - pointerDownPos.y) > 5) return;
      const rect = renderer.domElement.getBoundingClientRect();
      const ndc = new THREE.Vector2(
        ((ev.clientX - rect.left) / rect.width) * 2 - 1,
        -((ev.clientY - rect.top) / rect.height) * 2 + 1
      );
      raycaster.setFromCamera(ndc, camera);
      const hits = raycaster.intersectObject(modelGroupRef.current, true);
      const hit = hits.find(
        (h) => (h.object as THREE.Mesh).isMesh && !h.object.userData?.__isGlassDepthPrepass
      );
      if (!hit) return;
      const hitMesh = hit.object as THREE.Mesh;
      const orig = origMaterialsRef.current.get(hitMesh.uuid);
      const mat = (Array.isArray(orig) ? orig[0] : orig) as THREE.MeshStandardMaterial | undefined;
      if (!mat) return;

      let colorSrgb: [number, number, number] = [mat.color.r, mat.color.g, mat.color.b];
      let roughness = mat.roughness ?? 0.7;
      let metalness = mat.metalness ?? 0.0;
      const uv = hit.uv ? ([hit.uv.x, hit.uv.y] as [number, number]) : null;
      if (hit.uv) {
        const sampledBc = sampleTexturePixelAtUv(mat.map, hit.uv);
        if (sampledBc) colorSrgb = sampledBc;
        const sampledMr = sampleTexturePixelAtUv(mat.roughnessMap || mat.metalnessMap, hit.uv);
        if (sampledMr) {
          roughness = sampledMr[1] * (mat.roughness ?? 1);
          metalness = sampledMr[2] * (mat.metalness ?? 1);
        }
      }
      const suggestedSurface = classifyPickedSurface(colorSrgb, roughness, metalness, mat.name || "");
      onPickedSurfaceRef.current?.({
        materialName: mat.name || "Material",
        uv,
        colorSrgb,
        roughness,
        metalness,
        suggestedSurface,
      });
    };
    renderer.domElement.addEventListener("pointerdown", onCanvasPointerDown);
    renderer.domElement.addEventListener("pointerup", onCanvasPointerUp);

    sceneRef.current = scene;
    cameraRef.current = camera;
    controlsRef.current = controls;
    transformControlsRef.current = transformControls;
    transformHelperRef.current = tHelper;
    rendererRef.current = renderer;
    composerRef.current = composer;
    beforeComposerRef.current = beforeComposer;
    bloomPassRef.current = bloomPass;
    colorGradePassRef.current = colorGradePass;
    splitQuadRef.current = splitQuad;
    splitMatRef.current = splitMat;

    gridRef.current = grid;
    keyLightRef.current = keyLight;
    fillLightRef.current = fillLight;
    rimLightRef.current = rimLight;
    hemiLightRef.current = hemiLight;
    shadowPlaneRef.current = shadowPlane;
    contactShadowMeshRef.current = contactMesh;
    contactShadowMatRef.current = contactMat;
    contactShadowTexRef.current = contactTex;

    let animId = 0;
    const animate = () => {
      animId = requestAnimationFrame(animate);
      controls.update();
      renderFrameNow();
    };
    animate();

    const ro = new ResizeObserver(() => {
      if (!container || !rendererRef.current || !cameraRef.current) return;
      const w = Math.max(1, container.clientWidth);
      const h = Math.max(1, container.clientHeight);
      cameraRef.current.aspect = w / h;
      cameraRef.current.updateProjectionMatrix();
      rendererRef.current.setSize(w, h);
      composerRef.current?.setSize(w, h);
      beforeComposerRef.current?.setSize(w, h);
      bloomPassRef.current?.setSize(w, h);
      renderFrameNow();
    });
    ro.observe(container);

    return () => {
      cancelAnimationFrame(animId);
      ro.disconnect();
      renderer.domElement.removeEventListener("pointerdown", onCanvasPointerDown);
      renderer.domElement.removeEventListener("pointerup", onCanvasPointerUp);
      transformControls.dispose();
      controls.dispose();
      envTex.dispose();
      pmrem.dispose();
      contactTex.dispose();
      contactMat.dispose();
      contactMesh.geometry.dispose();
      (shadowPlane.material as THREE.Material).dispose();
      shadowPlane.geometry.dispose();
      splitQuad.dispose();
      splitMat.dispose();
      composer.dispose();
      beforeComposer.dispose();
      renderer.dispose();
      if (renderer.domElement.parentElement === container) {
        container.removeChild(renderer.domElement);
      }
    };
  }, [renderFrameNow]);

  useEffect(() => {
    if (controlsRef.current) {
      controlsRef.current.autoRotate = turntable;
    }
  }, [turntable]);

  // Sync TransformControls gizmo attachment and mode
  useEffect(() => {
    const tc = transformControlsRef.current;
    const helper = transformHelperRef.current;
    const userGrp = userTransformGroupRef.current;
    if (!tc || !helper) return;
    if (gizmoMode === "off" || !userGrp || !glbUrl) {
      tc.detach();
      helper.visible = false;
    } else {
      tc.attach(userGrp);
      tc.setMode(gizmoMode);
      helper.visible = true;
    }
  }, [gizmoMode, glbUrl, loadingGlb]);

  // Sync user transform configuration to scene graph
  useEffect(() => {
    syncTransformGroups(transformConfig);
  }, [transformConfig, syncTransformGroups]);

  const applyTransparencyToOrigMaterials = useCallback((cfg: LookConfig, overrideMode?: TransparencyMode | null) => {
    const tMode: TransparencyMode = overrideMode || cfg.materialRefinement.transparencyMode || "auto";
    const aCutoff = cfg.materialRefinement.alphaCutoff ?? 0.5;
    for (const matOrArr of origMaterialsRef.current.values()) {
      const mats = Array.isArray(matOrArr) ? matOrArr : [matOrArr];
      for (const mat of mats) {
        const std = mat as THREE.MeshPhysicalMaterial;
        const base = origTransparencyRef.current.get(mat);
        if (!std || !base) continue;
        const eff = resolveEffectiveTransparency(
          base.transparent,
          base.opacity,
          base.alphaTest,
          base.depthWrite,
          base.transmission,
          std.map ?? null,
          tMode,
          aCutoff,
          styledCacheRef.current,
          base.surfaceRole
        );
        const targetSide =
          tMode === "blend"
            ? THREE.DoubleSide
            : base.surfaceRole === "glass"
            ? THREE.FrontSide
            : base.side;
        const changed =
          std.transparent !== eff.transparent ||
          std.alphaTest !== eff.alphaTest ||
          std.depthWrite !== eff.depthWrite ||
          std.side !== targetSide ||
          (std.transmission ?? 0) !== eff.transmission;
        std.transparent = eff.transparent;
        std.opacity = eff.opacity;
        std.alphaTest = eff.alphaTest;
        std.depthWrite = eff.depthWrite;
        std.side = targetSide;
        if ("transmission" in std) std.transmission = eff.transmission;
        if (changed) std.needsUpdate = true;
      }
    }
    syncGlassDepthPrepasses();
  }, [syncGlassDepthPrepasses]);

  // Apply non-destructive material & contact shadow texture updates when lookConfig or mask preview changes
  useEffect(() => {
    if (styledCacheRef.current && !isBakedLookVariant()) {
      applyLookToStyledMaterials(styledCacheRef.current, lookConfig, previewMaskSurface);
      syncGlassDepthPrepasses(true);
    } else {
      applyTransparencyToOrigMaterials(lookConfig, bakedAlphaOverride);
    }
    const prev = contactShadowParamsRef.current;
    if (
      contactShadowMatRef.current &&
      (Math.abs(prev.spread - lookConfig.contactShadow.spread) > 1e-3 ||
        Math.abs(prev.blur - lookConfig.contactShadow.blur) > 1e-3)
    ) {
      contactShadowParamsRef.current = {
        spread: lookConfig.contactShadow.spread,
        blur: lookConfig.contactShadow.blur,
      };
      const nextTex = createContactShadowTexture(
        lookConfig.contactShadow.spread,
        lookConfig.contactShadow.blur
      );
      const oldTex = contactShadowTexRef.current;
      contactShadowMatRef.current.map = nextTex;
      contactShadowMatRef.current.needsUpdate = true;
      contactShadowTexRef.current = nextTex;
      oldTex?.dispose();
    }
    syncTransformGroups(transformConfigRef.current);
  }, [lookConfig, bakedAlphaOverride, previewMaskSurface, syncTransformGroups, applyTransparencyToOrigMaterials, syncGlassDepthPrepasses, isBakedLookVariant]);

  // Dispose previous mesh cleanly and load new GLB
  useEffect(() => {
    const scene = sceneRef.current;
    if (!scene) return;

    const cleanupCurrent = () => {
      transformControlsRef.current?.detach();
      if (transformHelperRef.current) transformHelperRef.current.visible = false;

      for (const tex of generatedChannelTexRef.current) tex.dispose();
      generatedChannelTexRef.current = [];
      for (const m of debugMaterialsRef.current) m.dispose();
      debugMaterialsRef.current = [];
      for (const { prepass } of glassPrepassesRef.current) {
        const pmat = prepass.material as THREE.Material;
        pmat?.dispose();
        prepass.parent?.remove(prepass);
      }
      glassPrepassesRef.current = [];
      disposeStyledMaterialCache(styledCacheRef.current);
      styledCacheRef.current = null;
      origMaterialsRef.current.clear();
      rawBoundsRef.current = null;
      lastAssignedModeRef.current = "";

      if (displayNormGroupRef.current) {
        scene.remove(displayNormGroupRef.current);
        displayNormGroupRef.current.traverse((obj) => {
          if ((obj as THREE.Mesh).isMesh) {
            const m = obj as THREE.Mesh;
            m.geometry?.dispose();
            const mats = Array.isArray(m.material) ? m.material : [m.material];
            for (const mat of mats) {
              if (!mat) continue;
              for (const val of Object.values(mat)) {
                if (val && (val as THREE.Texture).isTexture) {
                  (val as THREE.Texture).dispose();
                }
              }
              mat.dispose();
            }
          }
        });
        displayNormGroupRef.current = null;
        userTransformGroupRef.current = null;
        pivotOffsetGroupRef.current = null;
        modelGroupRef.current = null;
      }
    };

    cleanupCurrent();
    setLoadErr(null);
    setBakedAlphaOverride(null);

    if (!glbUrl) {
      setLoadingGlb(false);
      setLoadProgressPct(null);
      if (activeVariant !== "master" && job?.status === "COMPLETED" && !activeDerivative) {
        setLoadErr(`Derivative "${activeVariant}" is not built or was cleared after a transform/material update.`);
      }
      return;
    }

    let cancelled = false;
    setLoadingGlb(true);
    setLoadProgressPct(null);
    const loader = new GLTFLoader();
    loader.load(
      glbUrl,
      (gltf) => {
        if (cancelled) return;
        try {
          const root = gltf.scene;
          let meshCount = 0;
          let totalVerts = 0;
          root.traverse((obj) => {
            if ((obj as THREE.Mesh).isMesh) {
              const m = obj as THREE.Mesh;
              const posAttr = m.geometry?.getAttribute("position");
              if (posAttr && posAttr.count > 0) {
                meshCount++;
                totalVerts += posAttr.count;
                if (!m.geometry.getAttribute("normal")) {
                  m.geometry.computeVertexNormals();
                }
              }
            }
          });
          if (meshCount === 0 || totalVerts === 0) {
            throw new Error(`Loaded GLB (${activeVariantRef.current}) contains no renderable mesh geometry.`);
          }

          const rawBox = new THREE.Box3().setFromObject(root);
          if (rawBox.isEmpty()) {
            throw new Error(`Loaded GLB (${activeVariantRef.current}) has empty bounding box.`);
          }
          const rawSize = rawBox.getSize(new THREE.Vector3());
          const rawCenter = rawBox.getCenter(new THREE.Vector3());
          const rawMaxDim = Math.max(rawSize.x, rawSize.y, rawSize.z, 1e-4);
          const displayScale = 1.0 / rawMaxDim;

          const normGroup = new THREE.Group();
          normGroup.position.set(0, -0.5, 0);
          normGroup.scale.setScalar(displayScale);

          const userGroup = new THREE.Group();
          const pivotGroup = new THREE.Group();
          pivotGroup.add(root);
          userGroup.add(pivotGroup);
          normGroup.add(userGroup);

          rawBoundsRef.current = {
            min: rawBox.min.clone(),
            max: rawBox.max.clone(),
            center: rawCenter.clone(),
            size: rawSize.clone(),
            displayScale,
          };
          onRawBoundsLoaded?.([rawSize.x, rawSize.y, rawSize.z]);

          const glassCandidates: THREE.Mesh[] = [];
          root.traverse((obj) => {
            if ((obj as THREE.Mesh).isMesh) {
              const m = obj as THREE.Mesh;
              const mats = Array.isArray(m.material) ? m.material : [m.material];
              let meshHasGlass = false;
              let meshAllGlass = mats.length > 0;
              for (const mat of mats) {
                const std = mat as THREE.MeshPhysicalMaterial;
                const surfaceRole = detectMaterialSurfaceRole(mat);
                if (surfaceRole === "glass") {
                  meshHasGlass = true;
                } else {
                  meshAllGlass = false;
                }
                if (std) {
                  if (surfaceRole === "glass") {
                    std.transparent = true;
                    std.depthWrite = false;
                    std.side = THREE.FrontSide;
                    std.needsUpdate = true;
                  } else if (surfaceRole === "opaque") {
                    std.transparent = false;
                    std.alphaTest = 0;
                    std.depthWrite = true;
                    std.needsUpdate = true;
                  } else if (std.transparent || std.alphaTest > 0) {
                    std.depthWrite = std.alphaTest > 0 ? true : !std.transparent;
                    std.needsUpdate = true;
                  }
                  origTransparencyRef.current.set(mat, {
                    transparent: Boolean(std.transparent),
                    opacity: std.opacity ?? 1.0,
                    alphaTest: std.alphaTest ?? 0,
                    depthWrite: std.depthWrite ?? true,
                    transmission: std.transmission ?? 0,
                    side: std.side ?? THREE.FrontSide,
                    surfaceRole,
                  });
                }
              }
              m.castShadow = !meshAllGlass;
              m.receiveShadow = true;
              m.renderOrder = meshHasGlass ? 2 : 0;
              if (meshHasGlass) {
                glassCandidates.push(m);
              }
              origMaterialsRef.current.set(m.uuid, m.material);
            }
          });

          for (const gm of glassCandidates) {
            if (!gm.parent) continue;
            const prepassMat = new THREE.MeshBasicMaterial({
              colorWrite: false,
              depthWrite: true,
              side: THREE.FrontSide,
            });
            const prepassMesh = new THREE.Mesh(gm.geometry, prepassMat);
            prepassMesh.name = `${gm.name || "mesh"}_glass_depth_prepass`;
            prepassMesh.position.copy(gm.position);
            prepassMesh.rotation.copy(gm.rotation);
            prepassMesh.scale.copy(gm.scale);
            prepassMesh.renderOrder = 1;
            prepassMesh.castShadow = false;
            prepassMesh.receiveShadow = false;
            prepassMesh.userData.__isGlassDepthPrepass = true;
            gm.parent.add(prepassMesh);
            glassPrepassesRef.current.push({ prepass: prepassMesh, source: gm });
          }

          const styledCache = createStyledMaterialCache(origMaterialsRef.current);
          styledCacheRef.current = styledCache;
          if (!isBakedLookVariant()) {
            applyLookToStyledMaterials(styledCache, lookConfigRef.current, previewMaskSurface);
            syncGlassDepthPrepasses(true);
          } else {
            applyTransparencyToOrigMaterials(lookConfigRef.current, null);
          }

          scene.add(normGroup);
          displayNormGroupRef.current = normGroup;
          userTransformGroupRef.current = userGroup;
          pivotOffsetGroupRef.current = pivotGroup;
          modelGroupRef.current = root;

          syncTransformGroups(transformConfigRef.current);
          onAssetProfiled?.(profileAssetFromScene(root, job?.quality_report?.geometry_profile));

          setShading("pbr");
          resetCamera();
          setLoadErr(null);
        } catch (err) {
          setLoadErr(
            err instanceof Error
              ? err.message
              : `Failed initializing ${activeVariantRef.current} in 3D viewport.`
          );
        } finally {
          setLoadingGlb(false);
          setLoadProgressPct(null);
        }
      },
      (progressEvent) => {
        if (cancelled) return;
        if (progressEvent.lengthComputable && progressEvent.total > 0) {
          setLoadProgressPct(Math.min(100, Math.round((progressEvent.loaded / progressEvent.total) * 100)));
        }
      },
      (err) => {
        if (cancelled) return;
        setLoadingGlb(false);
        setLoadProgressPct(null);
        const rawMsg = err instanceof Error ? err.message : String(err || "Unknown error");
        setLoadErr(
          `Failed loading ${activeVariantRef.current} GLB (${rawMsg}). Check Export menu or return to Master.`
        );
      }
    );

    return () => {
      cancelled = true;
      cleanupCurrent();
    };
  }, [glbUrl]);

  // Apply Shading Mode overrides non-destructively & dispose old debug materials
  useEffect(() => {
    const root = modelGroupRef.current;
    if (!root) return;

    for (const tex of generatedChannelTexRef.current) tex.dispose();
    generatedChannelTexRef.current = [];
    for (const m of debugMaterialsRef.current) m.dispose();
    debugMaterialsRef.current = [];
    lastAssignedModeRef.current = "";

    root.traverse((obj) => {
      if (!(obj as THREE.Mesh).isMesh || obj.userData?.__isGlassDepthPrepass) return;
      const mesh = obj as THREE.Mesh;
      const orig = origMaterialsRef.current.get(mesh.uuid);
      if (!orig) return;
      const baseMat = (Array.isArray(orig) ? orig[0] : orig) as THREE.MeshStandardMaterial;

      if (shading === "pbr") {
        const useStyled = compareModeRef.current !== "before" && !isBakedLookVariant();
        mesh.material =
          (useStyled ? styledCacheRef.current?.styledMaterials.get(mesh.uuid) : orig) || orig;
        return;
      }

      let dbgMat: THREE.Material | null = null;
      if (shading === "clay") {
        dbgMat = new THREE.MeshStandardMaterial({
          color: 0xc2c8d4,
          roughness: 0.62,
          metalness: 0.06,
          transparent: false,
          opacity: 1.0,
          alphaTest: 0,
          depthWrite: true,
          side: THREE.FrontSide,
        });
      } else if (shading === "wireframe") {
        dbgMat = new THREE.MeshStandardMaterial({ color: 0x7dd3fc, roughness: 0.5, metalness: 0.1, wireframe: true });
      } else if (shading === "albedo") {
        const tMode: TransparencyMode = isBakedLookVariant()
          ? bakedAlphaOverride ?? "auto"
          : lookConfigRef.current.materialRefinement.transparencyMode || "auto";
        const aCutoff = lookConfigRef.current.materialRefinement.alphaCutoff ?? 0.5;
        const eff = resolveEffectiveTransparency(
          baseMat.transparent,
          baseMat.opacity,
          baseMat.alphaTest,
          baseMat.depthWrite,
          0,
          baseMat.map || null,
          tMode,
          aCutoff,
          styledCacheRef.current,
          detectMaterialSurfaceRole(baseMat)
        );
        dbgMat = new THREE.MeshBasicMaterial({
          map: baseMat.map || null,
          color: baseMat.map ? 0xffffff : baseMat.color,
          transparent: eff.transparent,
          alphaTest: eff.alphaTest,
          depthWrite: eff.depthWrite,
          side: baseMat.side,
        });
      } else if (shading === "normal") {
        dbgMat = baseMat.normalMap
          ? new THREE.MeshBasicMaterial({ map: baseMat.normalMap })
          : new THREE.MeshNormalMaterial();
      } else if (shading === "roughness") {
        const ch = extractChannelTexture(baseMat.roughnessMap, 1);
        if (ch) generatedChannelTexRef.current.push(ch);
        dbgMat = new THREE.MeshBasicMaterial({
          map: ch,
          color: ch ? 0xffffff : new THREE.Color().setScalar(baseMat.roughness ?? 0.5),
        });
      } else if (shading === "metallic") {
        const ch = extractChannelTexture(baseMat.metalnessMap, 2);
        if (ch) generatedChannelTexRef.current.push(ch);
        dbgMat = new THREE.MeshBasicMaterial({
          map: ch,
          color: ch ? 0xffffff : new THREE.Color().setScalar(baseMat.metalness ?? 0.0),
        });
      } else if (shading === "ao") {
        const ch = extractChannelTexture(baseMat.aoMap, 0);
        if (ch) generatedChannelTexRef.current.push(ch);
        dbgMat = new THREE.MeshBasicMaterial({ map: ch, color: ch ? 0xffffff : 0x888888 });
      } else if (shading === "alpha") {
        const ch = extractChannelTexture(baseMat.map, 3);
        if (ch) generatedChannelTexRef.current.push(ch);
        dbgMat = new THREE.MeshBasicMaterial({ map: ch, color: 0xffffff });
      }

      if (dbgMat) {
        debugMaterialsRef.current.push(dbgMat);
        mesh.material = dbgMat;
      }
    });
    syncGlassDepthPrepasses();
  }, [shading, bakedAlphaOverride, lookConfig.materialRefinement.transparencyMode, lookConfig.materialRefinement.alphaCutoff, isBakedLookVariant, syncGlassDepthPrepasses]);

  // Interactive split-wipe drag handler
  useEffect(() => {
    if (!draggingSplit) return;
    const updateFromClientX = (clientX: number) => {
      const el = mountRef.current;
      if (!el) return;
      const rect = el.getBoundingClientRect();
      const ratio = (clientX - rect.left) / Math.max(1, rect.width);
      setSplitPos(Math.max(0.05, Math.min(0.95, ratio)));
    };
    const onMove = (e: PointerEvent) => updateFromClientX(e.clientX);
    const onUp = () => setDraggingSplit(false);
    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onUp);
    return () => {
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
    };
  }, [draggingSplit]);

  const resetCamera = () => {
    if (!cameraRef.current || !controlsRef.current) return;
    cameraRef.current.position.set(1.35, 0.85, 1.65);
    controlsRef.current.target.set(0, 0, 0);
    controlsRef.current.update();
  };

  const cycleCompareMode = () => {
    if (compareMode === "off") onCompareModeChange("split");
    else if (compareMode === "split") onCompareModeChange("before");
    else onCompareModeChange("off");
  };

  const qr = job?.quality_report;
  const warningKey =
    job && qr && qr.quality_warnings.length > 0 ? `${job.id}:${qr.quality_warnings.join("|")}` : "";
  const showWarnings = Boolean(warningKey && !dismissedWarnings[warningKey]);
  const activeChannelMeta = CHANNEL_MODES.find((m) => m.key === shading);

  return (
    <main id="main-viewport" className="viewport-area" tabIndex={-1}>
      <div className={`viewport-stage ${splitRef && job ? "split-active" : ""}`}>
        {splitRef && job && (
          <div className="reference-pane checkerboard">
            <img
              src={`/api/jobs/${job.id}/${job.cutout_image_path ? "cutout-image" : "source-image"}`}
              alt="Reference Cutout"
            />
            <span className="pane-caption">
              <Eye size={12} /> Reference · {job.source_filename}
            </span>
          </div>
        )}

        <div
          className={`canvas-container ${pickSurfaceActive ? "cursor-crosshair" : ""}`}
          ref={mountRef}
        >
          {pickSurfaceActive && (
            <div className="compare-pill-left">
              Click any surface on the 3D model to sample & localize mask
            </div>
          )}

          {glbUrl && showWarnings && qr && (
            <div className="viewport-warning-strip" role="status">
              <AlertTriangle size={13} className="text-warn" />
              <div className="warning-strip-text">{qr.quality_warnings.join(" · ")}</div>
              <button
                type="button"
                className="icon-btn-xs"
                onClick={() => setDismissedWarnings((prev) => ({ ...prev, [warningKey]: true }))}
                aria-label="Dismiss warning"
                title="Dismiss warning"
              >
                <X size={13} />
              </button>
            </div>
          )}

          {glbUrl && shading === "pbr" && compareMode === "split" && (
            <>
              <div className="compare-pill-left">BEFORE · Neutral Master</div>
              <div className="compare-pill-right">AFTER · {activePresetName}</div>
              <div
                className="compare-split-handle"
                style={{ left: `${splitPos * 100}%` }}
                onPointerDown={(e) => {
                  e.preventDefault();
                  e.stopPropagation();
                  setDraggingSplit(true);
                }}
                role="slider"
                aria-label="Before and after look comparison divider"
                aria-valuemin={5}
                aria-valuemax={95}
                aria-valuenow={Math.round(splitPos * 100)}
                tabIndex={0}
              >
                <div className="compare-split-knob">
                  <SplitSquareHorizontal size={13} />
                </div>
              </div>
            </>
          )}

          {glbUrl && shading === "pbr" && compareMode === "before" && (
            <div className="compare-pill-left">PREVIEWING · Neutral Master Baseline</div>
          )}

          {!glbUrl && !loadingGlb && (
            <div className="viewport-placeholder">
              <Box size={32} className="muted-icon" aria-hidden="true" />
              <h2>{job ? job.source_filename : "3D Stage Ready"}</h2>
              <p className="muted-sm">
                {job
                  ? `${job.stage}${job.stage_detail ? ` · ${job.stage_detail}` : ""}`
                  : "Upload a reference photo in Create to generate your first 3D asset."}
              </p>
              {!job && onOpenCreate && (
                <button type="button" className="btn btn-primary btn-sm" onClick={onOpenCreate}>
                  Create 3D Asset
                </button>
              )}
            </div>
          )}

          {glbUrl && activeVariant !== "master" && compareMode !== "split" && (
            <div className="variant-hud-pill" role="status">
              <span className="mono-xs">
                Viewing: <strong>{activeVariantLabel}</strong>
                {activeDerivative ? ` (${activeDerivative.face_count.toLocaleString()} faces)` : ""}
              </span>
              {onSelectVariant && (
                <button
                  type="button"
                  className="btn btn-secondary btn-xs"
                  onClick={() => onSelectVariant("master")}
                >
                  Return to Master
                </button>
              )}
            </div>
          )}

          {loadingGlb && (
            <div className="viewport-overlay-center" role="status" aria-live="polite">
              <Loader2 size={24} className="spin" />
              <span>
                Loading {activeVariantLabel}
                {loadProgressPct !== null ? ` (${loadProgressPct}%)` : "…"}
              </span>
            </div>
          )}

          {loadErr && (
            <div className="viewport-warning-strip is-error" role="alert">
              <AlertTriangle size={13} />
              <div className="warning-strip-text">{loadErr}</div>
              {glbUrl && (
                <button
                  type="button"
                  className="btn btn-ghost btn-xs"
                  onClick={() => {
                    setLoadErr(null);
                    setReloadNonce((n) => n + 1);
                  }}
                >
                  Retry
                </button>
              )}
              {activeVariant !== "master" && onSelectVariant && (
                <button
                  type="button"
                  className="btn btn-primary btn-xs"
                  onClick={() => {
                    setLoadErr(null);
                    onSelectVariant("master");
                  }}
                >
                  Return to Master
                </button>
              )}
              <button
                type="button"
                className="icon-btn-xs"
                onClick={() => setLoadErr(null)}
                aria-label="Dismiss load error"
              >
                <X size={13} />
              </button>
            </div>
          )}

          <div className="viewport-dock" ref={toolbarRef}>
            {openMenu === "maps" && (
              <div className="dock-popover maps-popover">
                {CHANNEL_MODES.map((m) => (
                  <button
                    key={m.key}
                    type="button"
                    className={`menu-item ${shading === m.key ? "active" : ""}`}
                    onClick={() => {
                      setShading(m.key);
                      setOpenMenu(null);
                    }}
                  >
                    {m.label}
                  </button>
                ))}
              </div>
            )}

            {openMenu === "alpha" && onChangeTransparencyMode && (
              <div className="dock-popover maps-popover">
                {(
                  [
                    ["auto", "Auto (Smart Separate)"],
                    ["opaque", "Force Opaque"],
                    ["mask", "Alpha Mask"],
                    ["blend", "Alpha Blend"],
                  ] as Array<[TransparencyMode, string]>
                ).map(([modeKey, modeLabel]) => {
                  const curMode = isBakedLookVariant()
                    ? bakedAlphaOverride ?? "auto"
                    : lookConfig.materialRefinement.transparencyMode ?? "auto";
                  return (
                    <button
                      key={modeKey}
                      type="button"
                      className={`menu-item ${curMode === modeKey ? "active" : ""}`}
                      onClick={() => {
                        if (isBakedLookVariant()) {
                          setBakedAlphaOverride(modeKey);
                        } else {
                          onChangeTransparencyMode(modeKey);
                        }
                        setOpenMenu(null);
                      }}
                    >
                      {modeLabel}
                    </button>
                  );
                })}
              </div>
            )}

            {openMenu === "inspector" && qr && (
              <div className="dock-popover inspector-popover">
                <div className="popover-header">
                  <span className="popover-title">Asset Telemetry</span>
                  {activeVariant !== "master" && (
                    <span className="mono-xs text-warn">Variant: {activeVariant}</span>
                  )}
                </div>
                <div className="telemetry-kv-grid">
                  <div className="kv-row">
                    <span className="kv-label">Checkpoint</span>
                    <span className="mono-xs">
                      {qr.checkpoint || "--"} ({qr.precision.toUpperCase()})
                    </span>
                  </div>
                  <div className="kv-row">
                    <span className="kv-label">Geometry Grid</span>
                    <span className={`mono-xs ${qr.resolution_reduced ? "text-warn" : ""}`}>
                      {qr.effective_resolution ?? qr.requested_resolution}
                      {qr.resolution_reduced ? ` (req ${qr.requested_resolution})` : ""}
                      {qr.strict_resolution ? " · Strict" : ""}
                    </span>
                  </div>
                  {qr.effective_highres_tokens !== null && (
                    <div className="kv-row">
                      <span className="kv-label">Sparse Tokens</span>
                      <span className="mono-xs">
                        {qr.effective_highres_tokens.toLocaleString()} / {qr.token_budget.toLocaleString()}
                      </span>
                    </div>
                  )}
                  <div className="kv-row">
                    <span className="kv-label">Mesh</span>
                    <span className="mono-xs">
                      {qr.final_glb_faces.toLocaleString()} faces · {qr.final_glb_vertices.toLocaleString()} verts
                    </span>
                  </div>
                  <div className="kv-row">
                    <span className="kv-label">PBR Maps ({qr.verified_textures[0]?.width ?? "--"}px)</span>
                    <span className="mono-xs">{qr.verified_pbr_maps.join(", ")}</span>
                  </div>
                  <div className="kv-row">
                    <span className="kv-label">Alpha Mode</span>
                    <span className="mono-xs">
                      {qr.alpha_mode || "OPAQUE"}
                      {qr.has_alpha_texture ? " (RGBA)" : " (RGB)"}
                    </span>
                  </div>
                  <div className="kv-row">
                    <span className="kv-label">Surface Profile</span>
                    <span className="mono-xs">{qr.geometry_profile || "default"}</span>
                  </div>
                  {qr.mesh_metrics && (
                    <>
                      <div className="kv-row">
                        <span className="kv-label">Flatness / Sharp</span>
                        <span className="mono-xs">
                          {qr.mesh_metrics.planar_patch_normal_std_deg.toFixed(2)}° RMS ·{" "}
                          {(qr.mesh_metrics.sharp_edge_ratio_30deg * 100).toFixed(1)}% sharp
                        </span>
                      </div>
                      <div className="kv-row">
                        <span className="kv-label">Topology / UV</span>
                        <span className="mono-xs">
                          {(qr.mesh_metrics.manifold_edge_ratio * 100).toFixed(1)}% manifold ·{" "}
                          {qr.mesh_metrics.uv_utilization_pct.toFixed(1)}% UV
                        </span>
                      </div>
                    </>
                  )}
                </div>

                {job && job.status === "COMPLETED" && (
                  <div className="inspector-actions">
                    <div className="popover-divider" />
                    <div className="row-between">
                      <button
                        type="button"
                        className="btn btn-secondary btn-xs"
                        disabled={refiningLocal}
                        onClick={() => {
                          setRefiningLocal(true);
                          void studioApi
                            .refineLocal(job.id)
                            .then(async () => {
                              await onRefresh?.();
                              onSelectVariant?.("refined_hard_surface");
                            })
                            .catch((e) => onError?.(e instanceof Error ? e.message : String(e)))
                            .finally(() => setRefiningLocal(false));
                        }}
                      >
                        {refiningLocal ? <Loader2 size={12} className="spin" /> : <Sparkles size={12} />}
                        Refine Hard Surface ($0 GPU)
                      </button>

                      {job.derivatives?.refined_hard_surface && (
                        <div className="seg-group" aria-label="Before / After Comparison">
                          <button
                            type="button"
                            className={`seg-btn ${activeVariant === "master" ? "active" : ""}`}
                            onClick={() => onSelectVariant?.("master")}
                          >
                            Before
                          </button>
                          <button
                            type="button"
                            className={`seg-btn ${
                              activeVariant === "refined_hard_surface" ? "active" : ""
                            }`}
                            onClick={() => onSelectVariant?.("refined_hard_surface")}
                          >
                            After
                          </button>
                        </div>
                      )}
                    </div>

                    {job.derivatives?.refined_hard_surface?.comparison && (
                      <div className="compare-metrics-box">
                        <div className="kv-row">
                          <span className="kv-label">Primitives Fitted</span>
                          <span className="mono-xs">
                            {job.derivatives.refined_hard_surface.stats?.planes_fitted ?? 0}P ·{" "}
                            {job.derivatives.refined_hard_surface.stats?.cylinders_fitted ?? 0}C ·{" "}
                            {job.derivatives.refined_hard_surface.stats?.edge_chains_aligned ?? 0}E
                          </span>
                        </div>
                        <div className="kv-row">
                          <span className="kv-label">Flatness Δ / p95 Dev</span>
                          <span className="mono-xs">
                            {job.derivatives.refined_hard_surface.comparison.deltas.flatness_improvement_deg >= 0
                              ? "+"
                              : ""}
                            {job.derivatives.refined_hard_surface.comparison.deltas.flatness_improvement_deg.toFixed(
                              3
                            )}
                            ° ·{" "}
                            {(
                              job.derivatives.refined_hard_surface.comparison.deltas
                                .p95_surface_distance_ratio * 100
                            ).toFixed(3)}
                            %
                          </span>
                        </div>
                      </div>
                    )}

                    <div className="inline-field-row">
                      <span className="muted-xs">Re-bake (Cached)</span>
                      <div className="seg-group">
                        {(["default", "hard_surface", "organic"] as GeometryProfile[]).map((prof) => (
                          <button
                            key={prof}
                            type="button"
                            className="seg-btn"
                            disabled={reprocessingProfile !== null}
                            onClick={() => {
                              setReprocessingProfile(prof);
                              void studioApi
                                .reprocessJob(job.id, { geometry_profile: prof })
                                .then(async () => {
                                  await onRefresh?.();
                                  setOpenMenu(null);
                                })
                                .catch((e) => onError?.(e instanceof Error ? e.message : String(e)))
                                .finally(() => setReprocessingProfile(null));
                            }}
                          >
                            {reprocessingProfile === prof
                              ? "…"
                              : prof === "hard_surface"
                              ? "Hard"
                              : prof === "organic"
                              ? "Organic"
                              : "Default"}
                          </button>
                        ))}
                      </div>
                    </div>
                  </div>
                )}
              </div>
            )}

            <div className="inspection-toolbar" role="toolbar" aria-label="Viewport Inspection Controls">
              <div className="toolbar-segment" role="tablist" aria-label="Shading Modes">
                {(
                  [
                    ["pbr", "PBR"],
                    ["clay", "Clay"],
                    ["wireframe", "Wire"],
                  ] as Array<[ShadingMode, string]>
                ).map(([key, label]) => (
                  <button
                    key={key}
                    type="button"
                    className={`vp-btn ${shading === key ? "active" : ""}`}
                    onClick={() => {
                      setShading(key);
                      setOpenMenu(null);
                    }}
                    disabled={!glbUrl}
                  >
                    {label}
                  </button>
                ))}

                <button
                  type="button"
                  className={`vp-btn ${activeChannelMeta || openMenu === "maps" ? "active" : ""}`}
                  onClick={() => setOpenMenu((m) => (m === "maps" ? null : "maps"))}
                  disabled={!glbUrl}
                >
                  <span>{activeChannelMeta ? activeChannelMeta.label : "Maps"}</span>
                  <ChevronUp size={12} />
                </button>

                {onChangeTransparencyMode && (
                  <button
                    type="button"
                    className={`vp-btn ${
                      (isBakedLookVariant()
                        ? bakedAlphaOverride ?? "auto"
                        : lookConfig.materialRefinement.transparencyMode ?? "auto") !== "auto" ||
                      openMenu === "alpha"
                        ? "active"
                        : ""
                    }`}
                    onClick={() => setOpenMenu((m) => (m === "alpha" ? null : "alpha"))}
                    disabled={!glbUrl}
                    title="Override glTF transparency mode (Auto / Opaque / Mask / Blend)"
                  >
                    <span>
                      {(isBakedLookVariant()
                        ? bakedAlphaOverride ?? "auto"
                        : lookConfig.materialRefinement.transparencyMode ?? "auto") === "opaque"
                        ? "Opaque"
                        : (isBakedLookVariant()
                            ? bakedAlphaOverride ?? "auto"
                            : lookConfig.materialRefinement.transparencyMode ?? "auto") === "mask"
                        ? "Mask"
                        : (isBakedLookVariant()
                            ? bakedAlphaOverride ?? "auto"
                            : lookConfig.materialRefinement.transparencyMode ?? "auto") === "blend"
                        ? "Blend"
                        : "Alpha: Auto"}
                    </span>
                    <ChevronUp size={12} />
                  </button>
                )}
              </div>

              <span className="toolbar-divider" />

              <button
                type="button"
                className={`vp-btn ${transformOpen ? "active" : ""}`}
                onClick={onToggleTransform}
                disabled={!glbUrl}
                title="Orientation, ground alignment, and transform tools"
              >
                <Move3d size={14} aria-hidden="true" />
                <span>Orientation</span>
              </button>

              <button
                type="button"
                className={`vp-btn ${lookDevOpen ? "active" : ""}`}
                onClick={onToggleLookDev}
                title="Open Appearance & Look Development controls"
              >
                <SlidersHorizontal size={14} aria-hidden="true" />
                <span>Appearance</span>
              </button>

              <button
                type="button"
                className={`vp-btn ${compareMode !== "off" ? "active" : ""}`}
                onClick={cycleCompareMode}
                disabled={!glbUrl}
                title="Toggle Before / After Look Comparison (Off → Split → Neutral)"
              >
                <SplitSquareHorizontal size={14} aria-hidden="true" />
                <span>
                  {compareMode === "split"
                    ? "Split"
                    : compareMode === "before"
                    ? "Neutral"
                    : "Compare"}
                </span>
              </button>

              <button
                type="button"
                className={`vp-btn ${turntable ? "active" : ""}`}
                onClick={() => setTurntable((t) => !t)}
                disabled={!glbUrl}
                title="Auto-turntable"
                aria-label="Toggle auto-turntable"
              >
                <RotateCw size={14} aria-hidden="true" />
              </button>

              <button
                type="button"
                className={`vp-btn ${splitRef ? "active" : ""}`}
                onClick={() => setSplitRef((s) => !s)}
                disabled={!job}
                title="Side-by-side reference image"
                aria-label="Toggle side-by-side reference image"
              >
                <Columns2 size={14} aria-hidden="true" />
              </button>

              <button
                type="button"
                className="vp-btn"
                onClick={resetCamera}
                disabled={!glbUrl}
                title="Reset camera"
                aria-label="Reset camera"
              >
                <RefreshCcw size={14} aria-hidden="true" />
              </button>

              {qr && (
                <>
                  <span className="toolbar-divider" />
                  <button
                    type="button"
                    className={`vp-btn ${openMenu === "inspector" ? "active" : ""}`}
                    onClick={() => setOpenMenu((m) => (m === "inspector" ? null : "inspector"))}
                    title="Verified Asset Telemetry"
                  >
                    <Info size={13} />
                    <span className="mono-xs">{(qr.final_glb_faces / 1000).toFixed(0)}k</span>
                  </button>
                </>
              )}
            </div>
          </div>
        </div>
      </div>
    </main>
  );
};
