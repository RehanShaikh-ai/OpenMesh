from __future__ import annotations

import hashlib
import io
import json
import struct
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from PIL import Image

GLTF_MAGIC = 0x46546C67  # b"glTF"
CHUNK_JSON = 0x4E4F534A  # b"JSON"
CHUNK_BIN = 0x004E4942   # b"BIN\x00"

COMPONENT_SIZES = {
    5120: 1,  # BYTE
    5121: 1,  # UNSIGNED_BYTE
    5122: 2,  # SHORT
    5123: 2,  # UNSIGNED_SHORT
    5125: 4,  # UNSIGNED_INT
    5126: 4,  # FLOAT
}

TYPE_COUNTS = {
    "SCALAR": 1,
    "VEC2": 2,
    "VEC3": 3,
    "VEC4": 4,
    "MAT2": 4,
    "MAT3": 9,
    "MAT4": 16,
}


class GLBValidationError(ValueError):
    pass


@dataclass
class PBRTextureInfo:
    slot: str  # base_color | metallic_roughness | normal | occlusion | emissive
    width: int
    height: int
    mime_type: str
    byte_length: int
    mode: str = "RGB"
    has_alpha: bool = False


@dataclass
class ValidatedGLBReport:
    valid: bool
    file_size_bytes: int
    sha256: str
    gltf_version: int
    mesh_count: int
    primitive_count: int
    vertex_count: int
    face_count: int
    has_uvs: bool
    has_normals: bool
    pbr_maps: list[str]
    textures: list[dict[str, Any]]
    max_texture_width: int
    max_texture_height: int
    min_texture_width: int
    min_texture_height: int
    alpha_mode: str = "OPAQUE"
    has_alpha_texture: bool = False
    has_tangents: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def validate_glb_file(path: Path, *, require_textures: bool = True) -> ValidatedGLBReport:
    """Strictly validate a binary glTF 2.0 (.glb) file and extract exact geometry & PBR map telemetry."""
    if not path.exists():
        raise GLBValidationError(f"GLB file does not exist: {path}")

    data = path.read_bytes()
    file_size = len(data)
    if file_size < 28:
        raise GLBValidationError(f"GLB file is truncated ({file_size} bytes < 28-byte minimum header)")

    magic, version, declared_length = struct.unpack_from("<III", data, 0)
    if magic != GLTF_MAGIC:
        raise GLBValidationError(f"Invalid GLB magic header: 0x{magic:08X} (expected 0x{GLTF_MAGIC:08X} 'glTF')")
    if version != 2:
        raise GLBValidationError(f"Unsupported glTF version: {version} (expected 2)")
    if declared_length != file_size:
        raise GLBValidationError(
            f"Corrupt or incomplete GLB transfer: header declares {declared_length} bytes, file has {file_size} bytes"
        )

    offset = 12
    gltf_json: dict[str, Any] | None = None
    bin_chunk: bytes = b""

    while offset < file_size:
        if offset + 8 > file_size:
            raise GLBValidationError("Truncated GLB chunk header")
        chunk_len, chunk_type = struct.unpack_from("<II", data, offset)
        offset += 8
        if offset + chunk_len > file_size:
            raise GLBValidationError(
                f"Truncated GLB chunk payload (type=0x{chunk_type:08X}, expected {chunk_len} bytes)"
            )
        chunk_bytes = data[offset : offset + chunk_len]
        offset += chunk_len

        if chunk_type == CHUNK_JSON and gltf_json is None:
            try:
                gltf_json = json.loads(chunk_bytes.decode("utf-8"))
            except Exception as exc:
                raise GLBValidationError(f"Invalid glTF JSON chunk: {exc}") from exc
        elif chunk_type == CHUNK_BIN and not bin_chunk:
            bin_chunk = chunk_bytes

    if gltf_json is None:
        raise GLBValidationError("Missing JSON chunk in GLB")

    meshes = gltf_json.get("meshes") or []
    if not meshes:
        raise GLBValidationError("GLB contains zero meshes")

    accessors = gltf_json.get("accessors") or []
    buffer_views = gltf_json.get("bufferViews") or []

    # Validate buffer bounds
    for idx, bv in enumerate(buffer_views):
        bv_off = int(bv.get("byteOffset", 0))
        bv_len = int(bv.get("byteLength", 0))
        if bv.get("buffer", 0) == 0 and bin_chunk and (bv_off + bv_len > len(bin_chunk)):
            raise GLBValidationError(f"bufferView[{idx}] exceeds BIN chunk bounds ({bv_off + bv_len} > {len(bin_chunk)})")

    total_vertices = 0
    total_faces = 0
    primitive_count = 0
    has_uvs = False
    has_normals = False
    has_tangents = False
    seen_pos_accessors: set[int] = set()

    for mesh in meshes:
        for prim in mesh.get("primitives") or []:
            mode = int(prim.get("mode", 4))  # 4 == TRIANGLES
            if mode != 4:
                continue
            primitive_count += 1
            attrs = prim.get("attributes") or {}
            pos_idx = attrs.get("POSITION")
            if pos_idx is None or pos_idx >= len(accessors):
                raise GLBValidationError("Mesh primitive missing valid POSITION accessor")
            v_count = int(accessors[pos_idx].get("count", 0))
            if int(pos_idx) not in seen_pos_accessors:
                total_vertices += v_count
                seen_pos_accessors.add(int(pos_idx))

            if "TEXCOORD_0" in attrs:
                has_uvs = True
            if "NORMAL" in attrs:
                has_normals = True
            if "TANGENT" in attrs:
                has_tangents = True

            if "indices" in prim:
                idx_acc = accessors[int(prim["indices"])]
                idx_count = int(idx_acc.get("count", 0))
                total_faces += idx_count // 3
            else:
                total_faces += v_count // 3

    if total_vertices == 0 or total_faces == 0:
        raise GLBValidationError(f"GLB mesh geometry is empty (vertices={total_vertices}, faces={total_faces})")

    # Inspect embedded PBR textures and decode actual pixel dimensions
    gltf_textures = gltf_json.get("textures") or []
    gltf_images = gltf_json.get("images") or []
    materials = gltf_json.get("materials") or []

    def _inspect_texture(tex_ref: dict[str, Any] | None, slot: str) -> PBRTextureInfo | None:
        if not tex_ref or "index" not in tex_ref:
            return None
        t_idx = int(tex_ref["index"])
        if t_idx >= len(gltf_textures):
            return None
        tex_obj = gltf_textures[t_idx]
        # Support standard `source` and `KHR_texture_webp` extension
        img_idx = tex_obj.get("source")
        if img_idx is None:
            ext = (tex_obj.get("extensions") or {}).get("EXT_texture_webp") or {}
            img_idx = ext.get("source")
        if img_idx is None or int(img_idx) >= len(gltf_images):
            return None
        img_obj = gltf_images[int(img_idx)]
        bv_idx = img_obj.get("bufferView")
        if bv_idx is None or int(bv_idx) >= len(buffer_views) or not bin_chunk:
            return None
        bv = buffer_views[int(bv_idx)]
        off = int(bv.get("byteOffset", 0))
        ln = int(bv.get("byteLength", 0))
        img_bytes = bin_chunk[off : off + ln]
        try:
            with Image.open(io.BytesIO(img_bytes)) as pil_im:
                w, h = pil_im.size
                fmt = (pil_im.format or "").lower()
                mode = pil_im.mode or "RGB"
                has_alpha = mode in ("RGBA", "LA", "PA") or "transparency" in pil_im.info
        except Exception as exc:
            raise GLBValidationError(f"Corrupt embedded texture in slot '{slot}': {exc}") from exc
        mime = img_obj.get("mimeType") or (f"image/{fmt}" if fmt else "application/octet-stream")
        return PBRTextureInfo(
            slot=slot,
            width=w,
            height=h,
            mime_type=mime,
            byte_length=ln,
            mode=mode,
            has_alpha=has_alpha,
        )

    extracted_textures: list[PBRTextureInfo] = []
    seen_slots: list[str] = []
    alpha_mode = "OPAQUE"

    for mat in materials:
        mat_alpha_mode = str(mat.get("alphaMode") or "OPAQUE").upper()
        if mat_alpha_mode != "OPAQUE":
            alpha_mode = mat_alpha_mode
        pbr = mat.get("pbrMetallicRoughness") or {}
        slot_candidates = [
            ("base_color", pbr.get("baseColorTexture")),
            ("metallic_roughness", pbr.get("metallicRoughnessTexture")),
            ("normal", mat.get("normalTexture")),
            ("occlusion", mat.get("occlusionTexture")),
            ("emissive", mat.get("emissiveTexture")),
        ]
        for slot_name, ref in slot_candidates:
            info = _inspect_texture(ref, slot_name)
            if info is not None:
                extracted_textures.append(info)
                if slot_name not in seen_slots:
                    seen_slots.append(slot_name)

    if require_textures and not extracted_textures:
        raise GLBValidationError("GLB contains no embedded PBR textures")

    widths = [t.width for t in extracted_textures] or [0]
    heights = [t.height for t in extracted_textures] or [0]
    sha256 = hashlib.sha256(data).hexdigest()

    return ValidatedGLBReport(
        valid=True,
        file_size_bytes=file_size,
        sha256=sha256,
        gltf_version=version,
        mesh_count=len(meshes),
        primitive_count=primitive_count,
        vertex_count=total_vertices,
        face_count=total_faces,
        has_uvs=has_uvs,
        has_normals=has_normals,
        pbr_maps=seen_slots,
        textures=[asdict(t) for t in extracted_textures],
        max_texture_width=max(widths),
        max_texture_height=max(heights),
        min_texture_width=min(widths),
        min_texture_height=min(heights),
        alpha_mode=alpha_mode,
        has_alpha_texture=any(t.slot == "base_color" and t.has_alpha for t in extracted_textures),
        has_tangents=has_tangents,
    )


def build_quality_audit(
    *,
    requested_params: dict[str, Any],
    worker_telemetry: dict[str, Any],
    glb_report: ValidatedGLBReport,
    mesh_metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Combine requested settings, remote ComfyUI latent/token telemetry, and verified GLB maps without misrepresentation."""
    req_res = int(requested_params.get("resolution", 1536))
    eff_res = worker_telemetry.get("effective_resolution")
    if eff_res is not None:
        eff_res = int(eff_res)

    req_tokens = int(requested_params.get("max_num_tokens", 49152))
    req_tex = int(requested_params.get("texture_size", 4096))
    req_faces = int(requested_params.get("target_faces", 1_000_000))

    warnings: list[str] = []
    if mesh_metrics and mesh_metrics.get("severely_perforated"):
        warnings.append(
            f"Mesh geometry has widespread openings ({mesh_metrics['boundary_edges']:,} open edges). "
            "Inspect the master in Clay or Wire before using it."
        )
    if eff_res is not None and eff_res < req_res:
        raw_toks = worker_telemetry.get("raw_tokens_at_target")
        warnings.append(
            f"Effective geometry resolution stepped down from {req_res} to {eff_res} to fit token budget "
            f"{req_tokens:,} (raw {req_res} grid required {raw_toks:,} tokens)."
            if raw_toks
            else f"Effective geometry resolution was {eff_res} (requested {req_res})."
        )
    if glb_report.max_texture_width < req_tex or glb_report.min_texture_width < req_tex:
        warnings.append(
            f"Embedded PBR map sizes ({glb_report.min_texture_width}px–{glb_report.max_texture_width}px) "
            f"include maps below requested {req_tex}px."
        )

    checkpoint = worker_telemetry.get("diffusion_checkpoint") or ""
    cached_only = bool(worker_telemetry.get("loaded_from_intermediate_cache") and not checkpoint)
    if "int8" in checkpoint.lower():
        warnings.append(f"Quantized checkpoint detected ({checkpoint})!")

    return {
        "checkpoint": "Stage 4 intermediates" if cached_only else checkpoint,
        "precision": "cached" if cached_only else ("bf16" if "bf16" in checkpoint.lower() else "native"),
        "requested_resolution": req_res,
        "effective_resolution": eff_res,
        "resolution_reduced": bool(eff_res is not None and eff_res < req_res),
        "token_budget": req_tokens,
        "stage1_512_tokens": worker_telemetry.get("stage1_512_tokens"),
        "raw_tokens_at_target": worker_telemetry.get("raw_tokens_at_target"),
        "effective_highres_tokens": worker_telemetry.get("effective_highres_tokens"),
        "texture_tokens": worker_telemetry.get("texture_tokens"),
        "requested_target_faces": req_faces,
        "raw_extracted_faces": worker_telemetry.get("raw_extracted_faces"),
        "remeshed_faces": worker_telemetry.get("remeshed_faces"),
        "final_glb_faces": glb_report.face_count,
        "final_glb_vertices": glb_report.vertex_count,
        "requested_texture_size": req_tex,
        "verified_pbr_maps": glb_report.pbr_maps,
        "verified_textures": glb_report.textures,
        "strict_resolution": bool(
            worker_telemetry.get("strict_resolution", requested_params.get("strict_resolution", False))
        ),
        "alpha_mode": glb_report.alpha_mode,
        "has_alpha_texture": glb_report.has_alpha_texture,
        "requested_geometry_profile": str(requested_params.get("geometry_profile") or "default"),
        "geometry_profile": str(worker_telemetry.get("geometry_profile") or requested_params.get("geometry_profile") or "default"),
        "postprocess_settings": worker_telemetry.get("postprocess_settings"),
        "mesh_metrics": mesh_metrics,
        "quality_warnings": warnings,
    }
