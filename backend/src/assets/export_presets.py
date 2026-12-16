from __future__ import annotations

import io
import json
import struct
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pyfqmr
import trimesh
from PIL import Image

from src.assets.glb_validator import CHUNK_BIN, CHUNK_JSON, GLTF_MAGIC, validate_glb_file
from src.assets.mesh_metrics import compute_mesh_quality_metrics, topology_regression, weld_spatial_mesh
from src.assets.meshopt_simplifier import (
    MeshoptSimplifyOptions,
    simplify_glb_with_meshoptimizer,
)

SimplificationBackend = Literal["pyfqmr", "meshoptimizer"]
SUPPORTED_SIMPLIFICATION_BACKENDS: tuple[SimplificationBackend, ...] = ("meshoptimizer", "pyfqmr")
DEFAULT_SIMPLIFICATION_BACKEND: SimplificationBackend = "meshoptimizer"
DEFAULT_MESHOPT_TARGET_ERROR = 0.01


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


def look_config_to_refine_options(cfg: dict[str, Any]) -> dict[str, Any]:
    """Translate a frontend LookConfig JSON object into backend refine_glb_materials options."""
    m = cfg.get("materialRefinement") or {}
    g = cfg.get("glassMaterial") or {}
    w = cfg.get("windowEmissive") or {}
    return {
        "roughness_scale": m.get("roughnessScale", 1.0),
        "roughness_offset": m.get("roughnessOffset", 0.0),
        "metalness_scale": m.get("metalnessScale", 1.0),
        "metalness_offset": m.get("metalnessOffset", 0.0),
        "normal_strength": m.get("normalStrength", 1.0),
        "ao_map_intensity": m.get("aoMapIntensity", 1.0),
        "specular_intensity": m.get("specularIntensity", 1.0),
        "clearcoat": m.get("clearcoat", 0.0),
        "clearcoat_roughness": m.get("clearcoatRoughness", 0.15),
        "ior": m.get("ior", 1.5),
        "sheen": m.get("sheen", 0.0),
        "albedo_brightness": m.get("albedoBrightness", 1.0),
        "albedo_contrast": m.get("albedoContrast", 1.0),
        "albedo_saturation": m.get("albedoSaturation", 1.0),
        "albedo_warmth": m.get("albedoWarmth", 0.0),
        "glass_enabled": bool(g.get("enabled", False)),
        "glass_opacity": g.get("opacity", 0.35),
        "glass_roughness": g.get("roughness", 0.08),
        "glass_ior": g.get("ior", 1.52),
        "glass_transmission": g.get("transmission", 0.65),
        "glass_tint_color": g.get("tintColor", "#cbe7ff"),
        "glass_tint_strength": g.get("tintStrength", 0.35),
        "window_emissive_enabled": bool(w.get("enabled", False)),
        "window_emissive_color": w.get("color", "#ffcf87"),
        "window_emissive_intensity": w.get("intensity", 1.2),
        "window_emissive_mode": w.get("detectionMode", "auto"),
        "window_emissive_threshold": w.get("darkThreshold", 0.24),
        "transparency_mode": m.get("transparencyMode", "auto"),
        "alpha_cutoff": m.get("alphaCutoff", 0.5),
        "surface_overrides": cfg.get("surfaceOverrides") or {},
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


def _run_pyfqmr(verts: np.ndarray, faces: np.ndarray, target_faces: int, *, preserve_border: bool, aggressiveness: int = 7) -> tuple[np.ndarray, np.ndarray]:
    simplifier = pyfqmr.Simplify()
    simplifier.setMesh(np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int32))
    simplifier.simplify_mesh(
        target_count=max(4, int(target_faces)),
        aggressiveness=aggressiveness,
        preserve_border=preserve_border,
        verbose=0,
    )
    new_verts, new_faces, _ = simplifier.getMesh()
    return np.asarray(new_verts, dtype=np.float64), np.asarray(new_faces, dtype=np.int32)


def _transfer_uvs_per_face_corner(
    orig_verts: np.ndarray,
    orig_faces: np.ndarray,
    orig_uv: np.ndarray,
    new_verts: np.ndarray,
    new_faces: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Transfer UVs from nearest original triangle per face-corner so UV chart seams never stretch across islands."""
    from scipy.spatial import cKDTree

    orig_tri_verts = orig_verts[orig_faces]  # (F0, 3, 3)
    orig_centroids = orig_tri_verts.mean(axis=1)  # (F0, 3)
    tree = cKDTree(orig_centroids)

    new_tri_verts = new_verts[new_faces]  # (F1, 3, 3)
    new_centroids = new_tri_verts.mean(axis=1)  # (F1, 3)
    _, nearest_tri = tree.query(new_centroids, k=1)  # (F1,)

    matched_tris = orig_tri_verts[nearest_tri]  # (F1, 3, 3)
    matched_uvs = orig_uv[orig_faces[nearest_tri]]  # (F1, 3, 2)

    A = matched_tris[:, 0:1, :]  # (F1, 1, 3)
    B = matched_tris[:, 1:2, :]
    C = matched_tris[:, 2:3, :]
    v0 = B - A
    v1 = C - A
    v2 = new_tri_verts - A  # (F1, 3, 3)

    d00 = np.sum(v0 * v0, axis=2)  # (F1, 1)
    d01 = np.sum(v0 * v1, axis=2)
    d11 = np.sum(v1 * v1, axis=2)
    d20 = np.sum(v2 * v0, axis=2)  # (F1, 3)
    d21 = np.sum(v2 * v1, axis=2)

    denom = d00 * d11 - d01 * d01
    safe_denom = np.where(np.abs(denom) > 1e-18, denom, 1.0)
    v = (d11 * d20 - d01 * d21) / safe_denom
    w = (d00 * d21 - d01 * d20) / safe_denom
    u = 1.0 - v - w

    # Clamp barycentric weights to triangle [0, 1] so corners stay strictly within the source UV triangle
    bary = np.stack([u, v, w], axis=-1)  # (F1, 3, 3)
    bary = np.clip(bary, 0.0, 1.0)
    bary_sum = bary.sum(axis=-1, keepdims=True)
    degenerate = (np.abs(denom) <= 1e-18)[..., None] | (bary_sum <= 1e-12)
    bary = np.where(degenerate, np.array([1.0, 0.0, 0.0]), bary / np.maximum(bary_sum, 1e-12))

    # Interpolated per-corner UV: (F1, 3, 2) -> (F1*3, 2)
    corner_uv = np.einsum("fck,fkd->fcd", bary, matched_uvs).reshape(-1, 2)
    corner_v_idx = new_faces.reshape(-1)

    # Deduplicate (vertex_id, quantized_uv) so interior vertices remain welded while UV seams split cleanly
    uv_quant = np.round(corner_uv * 4096.0).astype(np.int64)
    keys = np.column_stack([corner_v_idx.astype(np.int64), uv_quant])
    _, unique_first, inv = np.unique(keys, axis=0, return_index=True, return_inverse=True)

    out_verts = new_verts[corner_v_idx[unique_first]]
    out_uv = corner_uv[unique_first]
    out_faces = inv.reshape(-1, 3).astype(np.int32)
    return out_verts, out_faces, out_uv


def _decimate_geometry_to_target(geom: trimesh.Trimesh, target_faces: int) -> tuple[trimesh.Trimesh, str | None]:
    """Decimate a Trimesh toward `target_faces`, welding UV-split vertices first so seams don't lock borders."""
    orig_verts = np.asarray(geom.vertices, dtype=np.float64)
    orig_faces = np.asarray(geom.faces, dtype=np.int32)
    has_uv = (
        hasattr(geom.visual, "uv")
        and geom.visual.uv is not None
        and len(geom.visual.uv) == len(orig_verts)
    )

    if len(orig_faces) <= target_faces:
        _ = geom.vertex_normals
        return geom, None

    limitation: str | None = None
    tolerance_cap = int(target_faces * 1.05)

    # Spatially weld coincident UV-seam duplicates before QEM so UV chart boundaries aren't treated as open borders
    welded_v, welded_f, _ = weld_spatial_mesh(orig_verts, orig_faces)
    use_v = welded_v if len(welded_f) >= max(4, target_faces // 4) else orig_verts
    use_f = welded_f if len(welded_f) >= max(4, target_faces // 4) else orig_faces

    new_verts, new_faces = _run_pyfqmr(use_v, use_f, target_faces, preserve_border=True, aggressiveness=7)

    # Fallback passes if open boundaries / non-manifold islands prevented reaching target
    if len(new_faces) > tolerance_cap:
        new_verts, new_faces = _run_pyfqmr(use_v, use_f, target_faces, preserve_border=False, aggressiveness=7)
    if len(new_faces) > tolerance_cap:
        new_verts, new_faces = _run_pyfqmr(use_v, use_f, target_faces, preserve_border=False, aggressiveness=9)

    if len(new_faces) > tolerance_cap:
        limitation = (
            f"Decimation reached {len(new_faces):,} faces vs {target_faces:,} target due to disconnected/non-manifold mesh topology."
        )

    if has_uv:
        uv = np.asarray(geom.visual.uv, dtype=np.float64)
        out_verts, out_faces, out_uv = _transfer_uvs_per_face_corner(
            orig_verts, orig_faces, uv, new_verts, new_faces
        )
        new_visual = trimesh.visual.TextureVisuals(uv=out_uv, material=geom.visual.material)
        decimated = trimesh.Trimesh(vertices=out_verts, faces=out_faces, visual=new_visual, process=False)
    else:
        decimated = trimesh.Trimesh(vertices=new_verts, faces=new_faces, process=False)

    # Ensure vertex normals are computed so GLB export always embeds NORMAL attribute
    _ = decimated.vertex_normals
    return decimated, limitation


def generate_export_preset(
    master_glb_path: Path,
    output_path: Path,
    preset_key: str,
    *,
    transform_config: dict[str, Any] | None = None,
    look_config: dict[str, Any] | None = None,
    backend: SimplificationBackend | None = None,
    target_error: float | None = None,
    lock_border: bool = True,
    preserve_uv_seams: bool = True,
    regularize: bool = True,
    normal_weight: float = 0.5,
    uv_weight: float = 1.0,
    tangent_weight: float = 0.25,
) -> dict[str, Any]:
    """Create a local $0-GPU derivative GLB with UV-preserving decimation, resized PBR maps, and optional transform/LookDev."""
    if master_glb_path.resolve() == output_path.resolve():
        raise ValueError("A preset export requires a separate output GLB.")
    if preset_key not in EXPORT_PRESETS:
        raise ValueError(f"Unknown export preset '{preset_key}'. Supported: {list(EXPORT_PRESETS)}")
    preset = EXPORT_PRESETS[preset_key]

    resolved_backend: SimplificationBackend = backend or DEFAULT_SIMPLIFICATION_BACKEND
    if resolved_backend not in SUPPORTED_SIMPLIFICATION_BACKENDS:
        raise ValueError(
            f"Unknown simplification backend '{resolved_backend}'. Supported: {SUPPORTED_SIMPLIFICATION_BACKENDS}"
        )

    resolved_target_error = float(target_error) if target_error is not None else DEFAULT_MESHOPT_TARGET_ERROR
    result_error: float | None = None
    limitations: list[str] = []

    if resolved_backend == "meshoptimizer":
        meshopt_opts = MeshoptSimplifyOptions(
            target_error=resolved_target_error,
            lock_border=lock_border,
            preserve_uv_seams=preserve_uv_seams,
            regularize=regularize,
            normal_weight=normal_weight,
            uv_weight=uv_weight,
            tangent_weight=tangent_weight,
        )
        raw_glb, meshopt_stats = simplify_glb_with_meshoptimizer(
            master_glb_path,
            preset.target_faces,
            meshopt_opts,
        )
        result_error = float(meshopt_stats.get("result_error", 0.0))
        if meshopt_stats.get("limitation"):
            limitations.append(str(meshopt_stats["limitation"]))
    else:
        scene_or_mesh = trimesh.load(str(master_glb_path), force="scene", process=False)
        if isinstance(scene_or_mesh, trimesh.Scene):
            geoms = list(scene_or_mesh.geometry.items())
        else:
            geoms = [("mesh", scene_or_mesh)]

        total_orig_faces = sum(len(g.faces) for _, g in geoms if isinstance(g, trimesh.Trimesh))

        for name, geom in geoms:
            if not isinstance(geom, trimesh.Trimesh) or len(geom.faces) == 0:
                continue
            if total_orig_faces > preset.target_faces and len(geoms) > 1:
                share = len(geom.faces) / float(max(1, total_orig_faces))
                geom_target = max(4, int(round(preset.target_faces * share)))
            else:
                geom_target = preset.target_faces

            decimated, limitation = _decimate_geometry_to_target(geom, geom_target)
            if limitation:
                limitations.append(limitation)

            if isinstance(scene_or_mesh, trimesh.Scene):
                scene_or_mesh.geometry[name] = decimated
            else:
                scene_or_mesh = decimated

        raw_glb = trimesh.exchange.gltf.export_glb(scene_or_mesh, include_normals=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output_path.parent, prefix=".export-") as temp_dir:
        candidate = Path(temp_dir) / output_path.name
        candidate.write_bytes(raw_glb)
        source_topology = compute_mesh_quality_metrics(master_glb_path, include_uv=False)
        simplified_topology = compute_mesh_quality_metrics(candidate, include_uv=False)
        issue = topology_regression(source_topology, simplified_topology)
        if issue:
            limitations = [f"Kept the original geometry because simplification {issue}."]
            raw_glb = master_glb_path.read_bytes()
            result_error = None
        if source_topology["severely_perforated"]:
            limitations.append("The original mesh has widespread open boundaries.")

        candidate.write_bytes(_resize_glb_textures_in_place(raw_glb, preset.max_texture_size))

        # Apply binary-safe transform and LookDev after reducing textures.
        if transform_config is not None:
            from src.assets.transform_processor import apply_transform_to_glb

            apply_transform_to_glb(candidate, candidate, transform_config)

        if look_config is not None:
            from src.assets.material_refiner import refine_glb_materials

            refine_glb_materials(candidate, candidate, look_config_to_refine_options(look_config))

        report = validate_glb_file(candidate, require_textures=False)
        candidate.replace(output_path)
    target_met = report.face_count <= int(preset.target_faces * 1.05)
    return {
        "preset": preset.key,
        "label": preset.label,
        "path": str(output_path),
        "size_bytes": report.file_size_bytes,
        "face_count": report.face_count,
        "vertex_count": report.vertex_count,
        "target_faces": preset.target_faces,
        "target_met": target_met,
        "decimation_limitation": "; ".join(limitations) if limitations else None,
        "has_normals": report.has_normals,
        "has_tangents": report.has_tangents,
        "max_texture_width": report.max_texture_width,
        "pbr_maps": report.pbr_maps,
        "includes_transform": transform_config is not None,
        "includes_lookdev": look_config is not None,
        "simplification_backend": resolved_backend,
        "target_error": resolved_target_error if resolved_backend == "meshoptimizer" else None,
        "result_error": result_error,
        "topology": {"source": source_topology, "simplified_candidate": simplified_topology},
    }
