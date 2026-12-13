import React, { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";
import { AlertTriangle, Box, Columns2, Eye, Loader2, RefreshCcw, RotateCw, Sun } from "lucide-react";
import type { JobRecord } from "../types";

type ShadingMode = "pbr" | "clay" | "wireframe" | "albedo" | "normal" | "roughness" | "metallic" | "ao";
type LightingPreset = "studio" | "daylight" | "dramatic";

interface Props {
  job: JobRecord | null;
  activeVariant: string;
}

function extractChannelTexture(
  srcTex: THREE.Texture | null | undefined,
  channelIndex: 0 | 1 | 2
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
  out.colorSpace = THREE.SRGBColorSpace;
  out.needsUpdate = true;
  return out;
}

export const Viewport3D: React.FC<Props> = ({ job, activeVariant }) => {
  const mountRef = useRef<HTMLDivElement | null>(null);
  const sceneRef = useRef<THREE.Scene | null>(null);
  const cameraRef = useRef<THREE.PerspectiveCamera | null>(null);
  const controlsRef = useRef<OrbitControls | null>(null);
  const rendererRef = useRef<THREE.WebGLRenderer | null>(null);
  const modelGroupRef = useRef<THREE.Group | null>(null);
  const keyLightRef = useRef<THREE.DirectionalLight | null>(null);
  const rimLightRef = useRef<THREE.DirectionalLight | null>(null);
  const origMaterialsRef = useRef<Map<string, THREE.Material | THREE.Material[]>>(new Map());
  const generatedChannelTexRef = useRef<THREE.Texture[]>([]);

  const [shading, setShading] = useState<ShadingMode>("pbr");
  const [lighting, setLighting] = useState<LightingPreset>("studio");
  const [exposure, setExposure] = useState(1.1);
  const [turntable, setTurntable] = useState(false);
  const [splitRef, setSplitRef] = useState(false);
  const [loadingGlb, setLoadingGlb] = useState(false);
  const [loadErr, setLoadErr] = useState<string | null>(null);

  const glbUrl =
    job && job.status === "COMPLETED" && job.master_glb_path
      ? `/api/jobs/${job.id}/glb?variant=${encodeURIComponent(activeVariant)}&t=${job.updated_at}`
      : null;

  // Initialize Three.js WebGL Viewport once
  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x111318);

    const camera = new THREE.PerspectiveCamera(
      42,
      Math.max(1, container.clientWidth) / Math.max(1, container.clientHeight),
      0.01,
      100
    );
    camera.position.set(1.6, 1.1, 2.0);

    const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "high-performance" });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(container.clientWidth, container.clientHeight);
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.1;
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    container.appendChild(renderer.domElement);

    const pmrem = new THREE.PMREMGenerator(renderer);
    const envTex = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
    scene.environment = envTex;

    const grid = new THREE.GridHelper(4, 20, 0x2a2f3d, 0x1b1f2a);
    grid.position.y = -0.5;
    scene.add(grid);

    const keyLight = new THREE.DirectionalLight(0xffffff, 1.4);
    keyLight.position.set(3, 5, 4);
    scene.add(keyLight);

    const rimLight = new THREE.DirectionalLight(0x9ec5ff, 0.7);
    rimLight.position.set(-4, 2, -3);
    scene.add(rimLight);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.06;
    controls.autoRotateSpeed = 1.8;

    sceneRef.current = scene;
    cameraRef.current = camera;
    controlsRef.current = controls;
    rendererRef.current = renderer;
    keyLightRef.current = keyLight;
    rimLightRef.current = rimLight;

    let animId = 0;
    const animate = () => {
      animId = requestAnimationFrame(animate);
      controls.update();
      renderer.render(scene, camera);
    };
    animate();

    const ro = new ResizeObserver(() => {
      if (!container || !rendererRef.current || !cameraRef.current) return;
      const w = Math.max(1, container.clientWidth);
      const h = Math.max(1, container.clientHeight);
      cameraRef.current.aspect = w / h;
      cameraRef.current.updateProjectionMatrix();
      rendererRef.current.setSize(w, h);
    });
    ro.observe(container);

    return () => {
      cancelAnimationFrame(animId);
      ro.disconnect();
      controls.dispose();
      envTex.dispose();
      pmrem.dispose();
      renderer.dispose();
      if (renderer.domElement.parentElement === container) {
        container.removeChild(renderer.domElement);
      }
    };
  }, []);

  useEffect(() => {
    if (controlsRef.current) {
      controlsRef.current.autoRotate = turntable;
    }
  }, [turntable]);

  useEffect(() => {
    if (rendererRef.current) {
      rendererRef.current.toneMappingExposure = exposure;
    }
    if (keyLightRef.current && rimLightRef.current && sceneRef.current) {
      if (lighting === "studio") {
        keyLightRef.current.color.setHex(0xffffff);
        keyLightRef.current.intensity = 1.3;
        rimLightRef.current.color.setHex(0x9ec5ff);
        rimLightRef.current.intensity = 0.65;
        sceneRef.current.background = new THREE.Color(0x111318);
      } else if (lighting === "daylight") {
        keyLightRef.current.color.setHex(0xfff6e8);
        keyLightRef.current.intensity = 2.1;
        rimLightRef.current.color.setHex(0xd6ebff);
        rimLightRef.current.intensity = 1.0;
        sceneRef.current.background = new THREE.Color(0x1a1e26);
      } else {
        keyLightRef.current.color.setHex(0xffd7a8);
        keyLightRef.current.intensity = 2.6;
        rimLightRef.current.color.setHex(0x4c9aff);
        rimLightRef.current.intensity = 1.9;
        sceneRef.current.background = new THREE.Color(0x090a0d);
      }
    }
  }, [lighting, exposure]);

  // Dispose previous mesh cleanly and load new GLB
  useEffect(() => {
    const scene = sceneRef.current;
    if (!scene) return;

    const cleanupCurrent = () => {
      for (const tex of generatedChannelTexRef.current) tex.dispose();
      generatedChannelTexRef.current = [];
      origMaterialsRef.current.clear();

      if (modelGroupRef.current) {
        scene.remove(modelGroupRef.current);
        modelGroupRef.current.traverse((obj) => {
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
        modelGroupRef.current = null;
      }
    };

    cleanupCurrent();
    setLoadErr(null);

    if (!glbUrl) {
      setLoadingGlb(false);
      return;
    }

    let cancelled = false;
    setLoadingGlb(true);
    const loader = new GLTFLoader();
    loader.load(
      glbUrl,
      (gltf) => {
        if (cancelled) return;
        const root = gltf.scene;
        const box = new THREE.Box3().setFromObject(root);
        const size = box.getSize(new THREE.Vector3());
        const center = box.getCenter(new THREE.Vector3());
        const maxDim = Math.max(size.x, size.y, size.z, 1e-4);
        const scale = 1.0 / maxDim;

        root.scale.setScalar(scale);
        root.position.set(-center.x * scale, -box.min.y * scale - 0.5, -center.z * scale);

        root.traverse((obj) => {
          if ((obj as THREE.Mesh).isMesh) {
            const m = obj as THREE.Mesh;
            origMaterialsRef.current.set(m.uuid, m.material);
          }
        });

        scene.add(root);
        modelGroupRef.current = root;
        setShading("pbr");
        resetCamera();
        setLoadingGlb(false);
      },
      undefined,
      (err) => {
        if (cancelled) return;
        setLoadingGlb(false);
        setLoadErr(err instanceof Error ? err.message : "Failed loading GLB into Three.js");
      }
    );

    return () => {
      cancelled = true;
      cleanupCurrent();
    };
  }, [glbUrl]);

  // Apply Shading Mode overrides non-destructively
  useEffect(() => {
    const root = modelGroupRef.current;
    if (!root) return;

    for (const tex of generatedChannelTexRef.current) tex.dispose();
    generatedChannelTexRef.current = [];

    root.traverse((obj) => {
      if (!(obj as THREE.Mesh).isMesh) return;
      const mesh = obj as THREE.Mesh;
      const orig = origMaterialsRef.current.get(mesh.uuid);
      if (!orig) return;
      const baseMat = (Array.isArray(orig) ? orig[0] : orig) as THREE.MeshStandardMaterial;

      if (shading === "pbr") {
        mesh.material = orig;
        return;
      }
      if (shading === "clay") {
        mesh.material = new THREE.MeshStandardMaterial({
          color: 0xc2c8d4,
          roughness: 0.62,
          metalness: 0.06,
          flatShading: false,
        });
        return;
      }
      if (shading === "wireframe") {
        mesh.material = new THREE.MeshStandardMaterial({
          color: 0x7dd3fc,
          roughness: 0.5,
          metalness: 0.1,
          wireframe: true,
        });
        return;
      }
      if (shading === "albedo") {
        mesh.material = new THREE.MeshBasicMaterial({
          map: baseMat.map || null,
          color: baseMat.map ? 0xffffff : baseMat.color,
        });
        return;
      }
      if (shading === "normal") {
        if (baseMat.normalMap) {
          mesh.material = new THREE.MeshBasicMaterial({ map: baseMat.normalMap });
        } else {
          mesh.material = new THREE.MeshNormalMaterial();
        }
        return;
      }
      if (shading === "roughness") {
        const ch = extractChannelTexture(baseMat.roughnessMap, 1);
        if (ch) generatedChannelTexRef.current.push(ch);
        mesh.material = new THREE.MeshBasicMaterial({
          map: ch,
          color: ch ? 0xffffff : new THREE.Color().setScalar(baseMat.roughness ?? 0.5),
        });
        return;
      }
      if (shading === "metallic") {
        const ch = extractChannelTexture(baseMat.metalnessMap, 2);
        if (ch) generatedChannelTexRef.current.push(ch);
        mesh.material = new THREE.MeshBasicMaterial({
          map: ch,
          color: ch ? 0xffffff : new THREE.Color().setScalar(baseMat.metalness ?? 0.0),
        });
        return;
      }
      if (shading === "ao") {
        const ch = extractChannelTexture(baseMat.aoMap, 0);
        if (ch) generatedChannelTexRef.current.push(ch);
        mesh.material = new THREE.MeshBasicMaterial({
          map: ch,
          color: ch ? 0xffffff : 0x888888,
        });
      }
    });
  }, [shading]);

  const resetCamera = () => {
    if (!cameraRef.current || !controlsRef.current) return;
    cameraRef.current.position.set(1.35, 0.85, 1.65);
    controlsRef.current.target.set(0, 0, 0);
    controlsRef.current.update();
  };

  const qr = job?.quality_report;

  return (
    <main className="viewport-area">
      {/* Viewport Top Toolbar */}
      <div className="viewport-toolbar">
        <div className="shading-pills" role="tablist" aria-label="3D Shading Modes">
          {(
            [
              ["pbr", "PBR Lit"],
              ["clay", "Clay Geometry"],
              ["wireframe", "Wireframe"],
              ["albedo", "Base Color"],
              ["normal", "Normal"],
              ["roughness", "Roughness"],
              ["metallic", "Metallic"],
              ["ao", "AO"],
            ] as Array<[ShadingMode, string]>
          ).map(([key, label]) => (
            <button
              key={key}
              className={`vp-btn ${shading === key ? "active" : ""}`}
              onClick={() => setShading(key)}
              disabled={!glbUrl}
            >
              {label}
            </button>
          ))}
        </div>

        <div className="viewport-controls-right">
          <div className="lighting-group">
            <Sun size={13} />
            <select
              className="select-xs"
              value={lighting}
              onChange={(e) => setLighting(e.target.value as LightingPreset)}
            >
              <option value="studio">Neutral Studio</option>
              <option value="daylight">Bright Daylight</option>
              <option value="dramatic">Dramatic Rim</option>
            </select>
            <input
              type="range"
              min={0.4}
              max={2.4}
              step={0.1}
              value={exposure}
              onChange={(e) => setExposure(Number(e.target.value))}
              title={`Exposure ${exposure.toFixed(1)}`}
              style={{ width: 64 }}
            />
          </div>

          <button
            className={`vp-btn ${turntable ? "active" : ""}`}
            onClick={() => setTurntable((t) => !t)}
            disabled={!glbUrl}
            title="Auto-turntable"
          >
            <RotateCw size={13} /> Turntable
          </button>

          <button
            className={`vp-btn ${splitRef ? "active" : ""}`}
            onClick={() => setSplitRef((s) => !s)}
            disabled={!job}
            title="Side-by-side reference image comparison"
          >
            <Columns2 size={13} /> Reference
          </button>

          <button className="vp-btn" onClick={resetCamera} disabled={!glbUrl} title="Reset camera">
            <RefreshCcw size={13} />
          </button>
        </div>
      </div>

      {/* Main Split / 3D Canvas */}
      <div className={`viewport-stage ${splitRef && job ? "split-active" : ""}`}>
        {splitRef && job && (
          <div className="reference-pane checkerboard">
            <img
              src={`/api/jobs/${job.id}/${job.cutout_image_path ? "cutout-image" : "source-image"}`}
              alt="Reference Cutout"
            />
            <span className="pane-caption">
              <Eye size={12} /> Reference ({job.source_filename})
            </span>
          </div>
        )}

        <div className="canvas-container" ref={mountRef}>
          {!glbUrl && !loadingGlb && (
            <div className="viewport-placeholder">
              <Box size={40} className="muted-icon" />
              <h3>Interactive 3D PBR Studio</h3>
              <p className="muted-sm">
                {job
                  ? `${job.source_filename} — ${job.stage}`
                  : "Upload a reference image on the left to inspect its cutout and generate a 1M-face, 4K PBR 3D asset."}
              </p>
            </div>
          )}

          {loadingGlb && (
            <div className="viewport-overlay-center">
              <Loader2 size={26} className="spin" />
              <span>Loading 3D GLB mesh & 4K PBR textures...</span>
            </div>
          )}

          {loadErr && <div className="viewport-overlay-center alert-error">{loadErr}</div>}

          {/* Verified Quality Audit Badge (Never misrepresents reduced quality!) */}
          {glbUrl && qr && (
            <div className="quality-audit-overlay">
              {qr.quality_warnings.length > 0 && (
                <div className="quality-warning-banner">
                  <AlertTriangle size={14} />
                  <div>
                    {qr.quality_warnings.map((w, idx) => (
                      <div key={idx}>{w}</div>
                    ))}
                  </div>
                </div>
              )}
              <div className="audit-chips">
                <span className="audit-chip">
                  <strong>{qr.precision.toUpperCase()}</strong> ({qr.checkpoint})
                </span>
                <span className={`audit-chip ${qr.resolution_reduced ? "chip-warn" : ""}`}>
                  Eff. Geometry:{" "}
                  <strong>
                    {qr.effective_resolution ?? qr.requested_resolution}
                    {qr.resolution_reduced ? ` (req ${qr.requested_resolution})` : ""}
                  </strong>
                </span>
                {qr.effective_highres_tokens !== null && (
                  <span className="audit-chip">
                    Tokens: <strong>{qr.effective_highres_tokens.toLocaleString()}</strong> /{" "}
                    {qr.token_budget.toLocaleString()}
                  </span>
                )}
                <span className="audit-chip">
                  Mesh: <strong>{qr.final_glb_faces.toLocaleString()} faces</strong> (
                  {qr.final_glb_vertices.toLocaleString()} verts)
                </span>
                <span className="audit-chip">
                  PBR Maps ({qr.verified_textures[0]?.width ?? "--"}px):{" "}
                  <strong>{qr.verified_pbr_maps.join(", ")}</strong>
                </span>
                {activeVariant !== "master" && (
                  <span className="audit-chip chip-warn">Previewing Preset: {activeVariant}</span>
                )}
              </div>
            </div>
          )}
        </div>
      </div>
    </main>
  );
};
