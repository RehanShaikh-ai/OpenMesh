import { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { PackageOpen } from "lucide-react";

const WIDTH = 384;
const HEIGHT = 224;
const CACHE_NAME = "openmesh-library-thumbnails-v1";
let renderQueue = Promise.resolve();

async function renderThumbnail(url: string, signal: AbortSignal): Promise<Blob> {
  const response = await fetch(url, { signal });
  if (!response.ok) throw new Error("Could not load master GLB");
  const gltf = await new GLTFLoader().parseAsync(await response.arrayBuffer(), "");
  const model = gltf.scene;
  const geometries = new Set<THREE.BufferGeometry>();
  const materials = new Set<THREE.Material>();
  const textures = new Set<THREE.Texture>();
  model.traverse((object) => {
    if (!(object instanceof THREE.Mesh)) return;
    geometries.add(object.geometry);
    for (const material of [object.material].flat() as THREE.Material[]) {
      materials.add(material);
      for (const value of Object.values(material)) {
        if (value instanceof THREE.Texture) textures.add(value);
      }
    }
  });

  let renderer: THREE.WebGLRenderer | undefined;
  let environment: THREE.WebGLRenderTarget | undefined;
  try {
    signal.throwIfAborted();
    const bounds = new THREE.Box3().setFromObject(model);
    const { center, radius } = bounds.getBoundingSphere(new THREE.Sphere());
    if (!(radius > 0 && Number.isFinite(radius))) throw new Error("Empty master GLB");

    const scene = new THREE.Scene();
    scene.add(model);
    const aspect = WIDTH / HEIGHT;
    const camera = new THREE.OrthographicCamera(-1, 1, 1, -1, radius / 100, radius * 8);
    camera.position.copy(center).addScaledVector(new THREE.Vector3(0.65, 0.42, 1).normalize(), radius * 3);
    camera.lookAt(center);
    camera.updateMatrixWorld();
    const cameraBounds = bounds.clone().applyMatrix4(camera.matrixWorldInverse);
    const cameraCenter = cameraBounds.getCenter(new THREE.Vector3());
    const cameraSize = cameraBounds.getSize(new THREE.Vector3());
    const span = Math.max(cameraSize.x / aspect, cameraSize.y) * 0.56;
    camera.left = cameraCenter.x - span * aspect;
    camera.right = cameraCenter.x + span * aspect;
    camera.top = cameraCenter.y + span;
    camera.bottom = cameraCenter.y - span;
    camera.updateProjectionMatrix();

    renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: "low-power" });
    renderer.setSize(WIDTH, HEIGHT, false);
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    const pmrem = new THREE.PMREMGenerator(renderer);
    const room = new RoomEnvironment();
    try {
      environment = pmrem.fromScene(room, 0.04);
      scene.environment = environment.texture;
    } finally {
      room.dispose();
      pmrem.dispose();
    }
    const key = new THREE.DirectionalLight(0xffffff, 1.6);
    key.position.set(3, 5, 4);
    scene.add(key);
    renderer.render(scene, camera);
    const canvas = renderer.domElement;
    return await new Promise<Blob>((resolve, reject) => {
      canvas.toBlob((blob) => blob ? resolve(blob) : reject(new Error("Could not encode thumbnail")), "image/webp", 0.87);
    });
  } finally {
    for (const geometry of geometries) geometry.dispose();
    for (const material of materials) material.dispose();
    const bitmaps = new Set<ImageBitmap>();
    for (const texture of textures) {
      if (texture.image instanceof ImageBitmap) bitmaps.add(texture.image);
      texture.dispose();
    }
    for (const bitmap of bitmaps) bitmap.close();
    environment?.dispose();
    renderer?.dispose();
    renderer?.forceContextLoss();
  }
}

async function getThumbnail(url: string, signal: AbortSignal): Promise<Blob> {
  const cache = await window.caches?.open(CACHE_NAME).catch(() => undefined);
  const cached = await cache?.match(url).catch(() => undefined);
  if (cached) return cached.blob();

  const next = renderQueue.then(async () => {
    signal.throwIfAborted();
    const blob = await renderThumbnail(url, signal);
    await cache?.put(url, new Response(blob)).catch(() => undefined);
    return blob;
  });
  renderQueue = next.then(() => undefined, () => undefined);
  return next;
}

export function LibraryThumbnail({ masterUrl, referenceUrl }: { masterUrl?: string; referenceUrl: string }) {
  const target = useRef<HTMLSpanElement>(null);
  const [rendered, setRendered] = useState<string>();
  const [unavailable, setUnavailable] = useState(false);

  useEffect(() => {
    if (!masterUrl || !target.current) return;
    const abort = new AbortController();
    let imageUrl: string | undefined;
    const observer = new IntersectionObserver(([entry]) => {
      if (!entry.isIntersecting) return;
      observer.disconnect();
      void getThumbnail(masterUrl, abort.signal).then((blob) => {
        if (abort.signal.aborted) return;
        imageUrl = URL.createObjectURL(blob);
        setRendered(imageUrl);
      }).catch(() => {
        if (!abort.signal.aborted) setUnavailable(true);
      });
    });
    observer.observe(target.current);
    return () => {
      observer.disconnect();
      abort.abort();
      if (imageUrl) URL.revokeObjectURL(imageUrl);
    };
  }, [masterUrl]);

  const source = masterUrl && !unavailable ? rendered : referenceUrl;
  return (
    <span ref={target} className="lib-preview" data-preview={rendered ? "glb" : source ? "reference" : "pending"}>
      {source ? (
        <img
          className={rendered ? "lib-thumb is-ready" : "lib-thumb checkerboard is-ready"}
          src={source}
          alt={rendered ? "Rendered GLB" : "Reference image"}
          loading="lazy"
        />
      ) : (
        <PackageOpen size={24} aria-hidden="true" />
      )}
    </span>
  );
}
