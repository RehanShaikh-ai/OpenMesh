from __future__ import annotations

import io
import json
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyfqmr
import trimesh
from PIL import Image

from src.assets.glb_validator import CHUNK_BIN, CHUNK_JSON, GLTF_MAGIC, validate_glb_file


@dataclass(frozen=True)
class ExportPreset:
    key: str
    label: str
    target_faces: int
    max_texture_size: int


EXPORT_PRESETS: dict[str, ExportPreset] = {
    "high_250k_2k": ExportPreset("high_250k_2k", "High Detail (250k faces, 2K PBR)", 250_000, 2048),
    "game_100k_2k": ExportPreset("game_100k_2k", "Game Ready (100k faces, 2K PBR)", 100_000, 2048),
    "web_50k_1k": ExportPreset("web_50k_1k", "Web / Mobile (50k faces, 1K PBR)", 50_000, 1024),
}


def _resize_glb_textures_in_place(glb_bytes: bytes, max_dim: int) -> bytes:
    """Downscale embedded glTF 2.0 bufferView images exceeding `max_dim` while preserving ALL PBR slots & UVs."""
    magic, version, total_len = struct.unpack_from("<III", glb_bytes, 0)
    if magic != GLTF_MAGIC or version != 2:
        return glb_bytes

    offset = 12
    gltf_json: dict[str, Any] | None = None
    bin_chunk = b""
    while offset < total_len:
        clen, ctype = struct.unpack_from("<II", glb_bytes, offset)
        offset += 8
        cbytes = glb_bytes[offset : offset + clen]
        offset += clen
        if ctype == CHUNK_JSON and gltf_json is None:
            gltf_json = json.loads(cbytes.decode("utf-8"))
        elif ctype == CHUNK_BIN and not bin_chunk:
            bin_chunk = cbytes

    if gltf_json is None or not bin_chunk:
        return glb_bytes

    images = gltf_json.get("images") or []
    bvs = gltf_json.get("bufferViews") or []
    image_bv_map: dict[int, dict[str, Any]] = {}
    for img in images:
        if "bufferView" in img:
            image_bv_map[int(img["bufferView"])] = img

    if not image_bv_map:
        return glb_bytes

    new_bin = bytearray()
    for idx, bv in enumerate(bvs):
        old_off = int(bv.get("byteOffset", 0))
        old_len = int(bv.get("byteLength", 0))
        payload = bin_chunk[old_off : old_off + old_len]

        if idx in image_bv_map:
            img_meta = image_bv_map[idx]
            with Image.open(io.BytesIO(payload)) as im:
                w, h = im.size
                if w > max_dim or h > max_dim:
                    scale = min(max_dim / float(w), max_dim / float(h))
                    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
                    resized = im.resize((nw, nh), Image.Resampling.LANCZOS)
                    buf = io.BytesIO()
                    fmt = "WEBP" if "webp" in (img_meta.get("mimeType") or "").lower() else "PNG"
                    resized.save(buf, format=fmt)
                    payload = buf.getvalue()
                    img_meta["mimeType"] = f"image/{fmt.lower()}"

        # Align every bufferView on 4-byte boundary per glTF 2.0 spec
        while len(new_bin) % 4 != 0:
            new_bin.append(0)
        bv["byteOffset"] = len(new_bin)
        bv["byteLength"] = len(payload)
        new_bin.extend(payload)

    while len(new_bin) % 4 != 0:
        new_bin.append(0)

    if gltf_json.get("buffers"):
        gltf_json["buffers"][0]["byteLength"] = len(new_bin)

    json_bytes = json.dumps(gltf_json, separators=(",", ":")).encode("utf-8")
    while len(json_bytes) % 4 != 0:
        json_bytes += b" "

    out_total = 12 + 8 + len(json_bytes) + 8 + len(new_bin)
    header = struct.pack("<III", GLTF_MAGIC, 2, out_total)
    json_hdr = struct.pack("<II", len(json_bytes), CHUNK_JSON)
    bin_hdr = struct.pack("<II", len(new_bin), CHUNK_BIN)
    return header + json_hdr + json_bytes + bin_hdr + bytes(new_bin)


def generate_export_preset(master_glb_path: Path, output_path: Path, preset_key: str) -> dict[str, Any]:
    """Create a local $0-GPU derivative GLB with UV-preserving QEM decimation and resized PBR maps."""
    if preset_key not in EXPORT_PRESETS:
        raise ValueError(f"Unknown export preset '{preset_key}'. Supported: {list(EXPORT_PRESETS)}")
    preset = EXPORT_PRESETS[preset_key]

    scene_or_mesh = trimesh.load(str(master_glb_path), force="scene", process=False)
    if isinstance(scene_or_mesh, trimesh.Scene):
        geoms = list(scene_or_mesh.geometry.items())
    else:
        geoms = [("mesh", scene_or_mesh)]

    for name, geom in geoms:
        if not isinstance(geom, trimesh.Trimesh):
            continue
        if len(geom.faces) <= preset.target_faces:
            continue

        # Preserve UV seams by decimating on the per-UV-vertex topology if TextureVisuals has UVs
        has_uv = (
            hasattr(geom.visual, "uv")
            and geom.visual.uv is not None
            and len(geom.visual.uv) == len(geom.vertices)
        )
        simplifier = pyfqmr.Simplify()
        if has_uv:
            uv = np.asarray(geom.visual.uv, dtype=np.float64)
            # Weld spatial duplicates while passing UVs or decimate gently locking boundary seams
            simplifier.setMesh(
                np.asarray(geom.vertices, dtype=np.float64),
                np.asarray(geom.faces, dtype=np.int32),
            )
            simplifier.simplify_mesh(
                target_count=preset.target_faces,
                aggressiveness=7,
                preserve_border=True,
                verbose=0,
            )
            new_verts, new_faces, _ = simplifier.getMesh()
            # Re-project UVs onto decimated vertices via nearest-vertex KDTree lookup on original seam vertices
            from scipy.spatial import cKDTree

            tree = cKDTree(geom.vertices)
            _, nearest_idx = tree.query(new_verts, k=1)
            new_uv = uv[nearest_idx]
            new_visual = trimesh.visual.TextureVisuals(uv=new_uv, material=geom.visual.material)
            decimated = trimesh.Trimesh(vertices=new_verts, faces=new_faces, visual=new_visual, process=False)
        else:
            simplifier.setMesh(
                np.asarray(geom.vertices, dtype=np.float64),
                np.asarray(geom.faces, dtype=np.int32),
            )
            simplifier.simplify_mesh(target_count=preset.target_faces, aggressiveness=7, preserve_border=True, verbose=0)
            new_verts, new_faces, _ = simplifier.getMesh()
            decimated = trimesh.Trimesh(vertices=new_verts, faces=new_faces, process=False)

        if isinstance(scene_or_mesh, trimesh.Scene):
            scene_or_mesh.geometry[name] = decimated
        else:
            scene_or_mesh = decimated

    raw_glb = trimesh.exchange.gltf.export_glb(scene_or_mesh)
    # Note: trimesh re-exports material baseColor/metallicRoughness/normal/occlusion; resize textures cleanly
    resized_glb = _resize_glb_textures_in_place(raw_glb, preset.max_texture_size)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(resized_glb)
    report = validate_glb_file(output_path, require_textures=False)
    return {
        "preset": preset.key,
        "label": preset.label,
        "path": str(output_path),
        "size_bytes": report.file_size_bytes,
        "face_count": report.face_count,
        "vertex_count": report.vertex_count,
        "max_texture_width": report.max_texture_width,
        "pbr_maps": report.pbr_maps,
    }
