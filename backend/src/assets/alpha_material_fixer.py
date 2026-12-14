from __future__ import annotations

import copy
import io
import json
import os
import struct
from pathlib import Path
from typing import Any, Literal

import numpy as np
from PIL import Image

from src.assets.glb_validator import (
    CHUNK_BIN,
    CHUNK_JSON,
    COMPONENT_SIZES,
    GLTF_MAGIC,
    GLBValidationError,
    TYPE_COUNTS,
    validate_glb_file,
)

TransparencyMode = Literal["auto", "opaque", "mask", "blend"]

DEFAULT_GLASS_ALPHA_THRESHOLD = 225
DEFAULT_MIN_GLASS_COMPONENT_TRIS = 12

_COMPONENT_DTYPES: dict[int, np.dtype[Any]] = {
    5120: np.dtype("<i1"),
    5121: np.dtype("<u1"),
    5122: np.dtype("<i2"),
    5123: np.dtype("<u2"),
    5125: np.dtype("<u4"),
    5126: np.dtype("<f4"),
}


def analyze_alpha_channel(alpha_u8: np.ndarray) -> dict[str, Any]:
    """Classify an image's uint8 alpha channel into opaque, cutout mask, localized glass separation, or full blend."""
    a = np.asarray(alpha_u8, dtype=np.uint8)
    if a.size == 0:
        return {
            "opaque_ratio": 1.0,
            "translucent_ratio": 0.0,
            "mid_alpha_ratio": 0.0,
            "cutout_ratio": 0.0,
            "min_alpha": 255,
            "recommended": "opaque",
        }

    opaque_ratio = float(np.mean(a >= 240))
    translucent_ratio = float(np.mean(a < 240))
    mid_alpha_ratio = float(np.mean((a >= 20) & (a < 230)))
    cutout_ratio = float(np.mean(a < 20))

    if translucent_ratio < 0.015:
        recommended = "opaque"
    elif cutout_ratio >= 0.015 and mid_alpha_ratio < 0.015:
        recommended = "mask"
    elif opaque_ratio >= 0.35 and translucent_ratio >= 0.015:
        recommended = "separate"
    else:
        recommended = "blend"

    return {
        "opaque_ratio": round(opaque_ratio, 4),
        "translucent_ratio": round(translucent_ratio, 4),
        "mid_alpha_ratio": round(mid_alpha_ratio, 4),
        "cutout_ratio": round(cutout_ratio, 4),
        "min_alpha": int(a.min()),
        "recommended": recommended,
    }


def _resolve_texture_image_index(gltf_json: dict[str, Any], tex_ref: dict[str, Any] | None) -> int | None:
    if not tex_ref or "index" not in tex_ref:
        return None
    textures = gltf_json.get("textures") or []
    images = gltf_json.get("images") or []
    t_idx = int(tex_ref["index"])
    if not (0 <= t_idx < len(textures)):
        return None
    tex_obj = textures[t_idx]
    img_idx = tex_obj.get("source")
    if img_idx is None:
        ext = (tex_obj.get("extensions") or {}).get("EXT_texture_webp") or {}
        img_idx = ext.get("source")
    if img_idx is None or not (0 <= int(img_idx) < len(images)):
        return None
    return int(img_idx)


def _read_accessor_from_bv_payloads(
    acc: dict[str, Any],
    bvs: list[dict[str, Any]],
    bv_payloads: list[bytes],
) -> np.ndarray:
    bv_idx = int(acc["bufferView"])
    bv = bvs[bv_idx]
    payload = bv_payloads[bv_idx]
    acc_off = int(acc.get("byteOffset", 0))
    count = int(acc["count"])
    comp_type = int(acc["componentType"])
    acc_type = str(acc["type"])
    comp_count = TYPE_COUNTS[acc_type]
    comp_size = COMPONENT_SIZES[comp_type]
    elem_bytes = comp_count * comp_size
    stride = int(bv.get("byteStride") or elem_bytes)
    dtype = _COMPONENT_DTYPES[comp_type]

    if count == 0:
        return np.zeros((0, comp_count), dtype=dtype)

    if stride == elem_bytes:
        raw = np.frombuffer(payload, dtype=np.uint8, count=count * elem_bytes, offset=acc_off)
        arr = np.ascontiguousarray(raw).view(dtype).reshape(count, comp_count)
    else:
        view = np.frombuffer(payload, dtype=np.uint8, count=(count - 1) * stride + elem_bytes, offset=acc_off)
        strided = np.lib.stride_tricks.as_strided(view, shape=(count, elem_bytes), strides=(stride, 1))
        arr = np.ascontiguousarray(strided).view(dtype).reshape(count, comp_count)

    if acc.get("normalized") and np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        out = arr.astype(np.float32)
        return np.maximum(out / float(info.max), -1.0) if np.issubdtype(dtype, np.signedinteger) else (out / float(info.max))
    return arr


def _extract_rgba_alpha(
    gltf_json: dict[str, Any],
    bv_payloads: list[bytes],
    mat: dict[str, Any],
) -> np.ndarray | None:
    pbr = mat.get("pbrMetallicRoughness") or {}
    img_idx = _resolve_texture_image_index(gltf_json, pbr.get("baseColorTexture"))
    if img_idx is None:
        return None
    images = gltf_json.get("images") or []
    bv_idx = images[img_idx].get("bufferView")
    if bv_idx is None or not (0 <= int(bv_idx) < len(bv_payloads)):
        return None
    with Image.open(io.BytesIO(bv_payloads[int(bv_idx)])) as im:
        if im.mode not in ("RGBA", "LA", "PA") and "transparency" not in im.info:
            return None
        rgba = im.convert("RGBA")
        return np.asarray(rgba, dtype=np.uint8)[..., 3]


def _write_index_accessor(
    gltf_json: dict[str, Any],
    bv_payloads: list[bytes],
    indices_u32: np.ndarray,
    max_vertex_idx: int,
    *,
    reuse_acc_idx: int | None = None,
) -> int:
    bvs = gltf_json.setdefault("bufferViews", [])
    accessors = gltf_json.setdefault("accessors", [])
    flat = np.ascontiguousarray(indices_u32.reshape(-1))
    if max_vertex_idx < 65535:
        out_arr = np.ascontiguousarray(flat.astype("<u2"))
        comp_type = 5123
    else:
        out_arr = np.ascontiguousarray(flat.astype("<u4"))
        comp_type = 5125

    raw = out_arr.tobytes()
    if reuse_acc_idx is not None:
        old_acc = accessors[reuse_acc_idx]
        old_bv = int(old_acc["bufferView"])
        bv_refs = sum(1 for a in accessors if a.get("bufferView") == old_bv)
        if bv_refs == 1:
            bvs[old_bv] = {"buffer": 0, "byteOffset": 0, "byteLength": len(raw), "target": 34963}
            bv_payloads[old_bv] = raw
            accessors[reuse_acc_idx] = {
                "bufferView": old_bv,
                "byteOffset": 0,
                "componentType": comp_type,
                "count": int(len(out_arr)),
                "type": "SCALAR",
            }
            return reuse_acc_idx

    bv_idx = len(bvs)
    bvs.append({"buffer": 0, "byteOffset": 0, "byteLength": len(raw), "target": 34963})
    bv_payloads.append(raw)

    acc_idx = len(accessors)
    accessors.append(
        {
            "bufferView": bv_idx,
            "byteOffset": 0,
            "componentType": comp_type,
            "count": int(len(out_arr)),
            "type": "SCALAR",
        }
    )
    return acc_idx


def _remove_small_glass_components(
    tris: np.ndarray,
    glass_mask: np.ndarray,
    num_vertices: int,
    min_component_tris: int = DEFAULT_MIN_GLASS_COMPONENT_TRIS,
) -> tuple[np.ndarray, int]:
    """Reassign tiny isolated glass triangle islands (speckles/seam noise) back to opaque."""
    if min_component_tris <= 1 or not np.any(glass_mask):
        return glass_mask, 0

    g_indices = np.flatnonzero(glass_mask)
    if len(g_indices) < min_component_tris:
        return np.zeros_like(glass_mask), int(len(g_indices))

    g_tris = tris[g_indices]
    n_g = len(g_tris)

    try:
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import connected_components

        verts_flat = g_tris.reshape(-1)
        tris_flat = np.repeat(np.arange(n_g, dtype=np.int32), 3)
        inc = csr_matrix(
            (np.ones(len(verts_flat), dtype=np.int8), (tris_flat, verts_flat)),
            shape=(n_g, max(int(num_vertices), int(g_tris.max()) + 1)),
        )
        _, labels = connected_components(inc @ inc.T, directed=False)
    except Exception:
        # Pure-Python union-find fallback if scipy is unavailable
        parent = list(range(n_g))

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a: int, b: int) -> None:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra

        vert_owner: dict[int, int] = {}
        for ti, row in enumerate(g_tris.tolist()):
            for v in row:
                prev = vert_owner.get(v)
                if prev is None:
                    vert_owner[v] = ti
                else:
                    union(prev, ti)
        labels = np.array([find(i) for i in range(n_g)], dtype=np.int32)

    _, inverse = np.unique(labels, return_inverse=True)
    counts = np.bincount(inverse)
    keep = counts[inverse] >= min_component_tris
    removed = int(np.sum(~keep))
    if removed == 0:
        return glass_mask, 0

    cleaned = np.zeros_like(glass_mask)
    cleaned[g_indices[keep]] = True
    return cleaned, removed


def apply_transparency_override_to_gltf(
    gltf_json: dict[str, Any],
    bv_payloads: list[bytes],
    *,
    transparency_mode: str = "auto",
    alpha_cutoff: float = 0.5,
    glass_alpha_threshold: int = DEFAULT_GLASS_ALPHA_THRESHOLD,
    min_glass_component_tris: int = DEFAULT_MIN_GLASS_COMPONENT_TRIS,
) -> dict[str, Any]:
    """Apply explicit or smart-auto transparency handling, separating localized glass from solid opaque surfaces."""
    mode = str(transparency_mode or "auto").lower()
    if mode not in ("auto", "opaque", "mask", "blend"):
        mode = "auto"

    materials = gltf_json.get("materials") or []
    bvs = gltf_json.setdefault("bufferViews", [])
    accessors = gltf_json.setdefault("accessors", [])
    meshes = gltf_json.get("meshes") or []

    alpha_cache: dict[int, tuple[np.ndarray | None, dict[str, Any]]] = {}
    for mat_idx, mat in enumerate(materials):
        alpha_arr = _extract_rgba_alpha(gltf_json, bv_payloads, mat)
        stats = analyze_alpha_channel(alpha_arr) if alpha_arr is not None else {
            "opaque_ratio": 1.0,
            "translucent_ratio": 0.0,
            "mid_alpha_ratio": 0.0,
            "cutout_ratio": 0.0,
            "min_alpha": 255,
            "recommended": "opaque",
        }
        alpha_cache[mat_idx] = (alpha_arr, stats)

    if mode in ("opaque", "mask", "blend"):
        for mat_idx, mat in enumerate(materials):
            pbr = mat.setdefault("pbrMetallicRoughness", {})
            alpha_arr, _ = alpha_cache[mat_idx]
            if mode == "opaque":
                mat["alphaMode"] = "OPAQUE"
                mat.pop("alphaCutoff", None)
                exts = mat.get("extensions")
                if isinstance(exts, dict):
                    exts.pop("KHR_materials_transmission", None)
                    if not exts:
                        mat.pop("extensions", None)
                cf = list(pbr.get("baseColorFactor") or [1.0, 1.0, 1.0, 1.0])
                if len(cf) >= 4:
                    cf[3] = 1.0
                    pbr["baseColorFactor"] = cf
                extras = dict(mat.get("extras") or {})
                extras["openmesh_surface_role"] = "opaque"
                mat["extras"] = extras
            elif mode == "mask":
                if alpha_arr is not None:
                    mat["alphaMode"] = "MASK"
                    mat["alphaCutoff"] = float(alpha_cutoff)
                else:
                    mat["alphaMode"] = "OPAQUE"
                    mat.pop("alphaCutoff", None)
            elif mode == "blend":
                mat["alphaMode"] = "BLEND"
                mat.pop("alphaCutoff", None)

        return {
            "transparency_mode": mode,
            "materials_separated": 0,
            "opaque_faces": None,
            "glass_faces": None,
            "speckle_faces_reclaimed": 0,
            "alpha_stats": [v[1] for v in alpha_cache.values()],
        }

    # Auto mode: prevent accidental global BLEND, convert cutout to MASK, and separate mixed opaque+glass into 2 materials
    separated_mat_pair: dict[int, tuple[int, int]] = {}
    materials_separated = 0
    total_opaque_faces = 0
    total_glass_faces = 0
    total_speckles_reclaimed = 0

    for mesh in meshes:
        orig_prims = list(mesh.get("primitives") or [])
        new_prims: list[dict[str, Any]] = []
        for prim in orig_prims:
            prim_mode = int(prim.get("mode", 4))
            mat_idx = prim.get("material")
            attrs = prim.get("attributes") or {}
            if prim_mode != 4 or mat_idx is None or int(mat_idx) not in alpha_cache:
                new_prims.append(prim)
                continue

            m_idx = int(mat_idx)
            orig_mat = materials[m_idx]
            cur_mat_alpha = str(orig_mat.get("alphaMode") or "OPAQUE").upper()
            orig_role = str((orig_mat.get("extras") or {}).get("openmesh_surface_role") or "").lower()
            alpha_arr, stats = alpha_cache[m_idx]

            # Never split an explicit OPAQUE material (including already-separated *_Opaque primitives)
            if cur_mat_alpha == "OPAQUE" or orig_role == "opaque":
                new_prims.append(prim)
                continue

            if stats["recommended"] != "separate" or alpha_arr is None or "TEXCOORD_0" not in attrs:
                new_prims.append(prim)
                continue

            pos_acc = accessors[int(attrs["POSITION"])]
            v_count = int(pos_acc["count"])
            uv_acc = accessors[int(attrs["TEXCOORD_0"])]
            uv = _read_accessor_from_bv_payloads(uv_acc, bvs, bv_payloads).astype(np.float32)[:, :2]
            if "indices" in prim:
                idx_acc = accessors[int(prim["indices"])]
                indices = _read_accessor_from_bv_payloads(idx_acc, bvs, bv_payloads).reshape(-1).astype(np.uint32)
            else:
                indices = np.arange((v_count // 3) * 3, dtype=np.uint32)

            tris = indices.reshape(-1, 3)
            if len(tris) == 0:
                new_prims.append(prim)
                continue

            h, w = alpha_arr.shape
            u0, u1, u2 = uv[tris[:, 0]], uv[tris[:, 1]], uv[tris[:, 2]]
            uv_pts = np.stack(
                [
                    u0,
                    u1,
                    u2,
                    (u0 + u1) * 0.5,
                    (u1 + u2) * 0.5,
                    (u2 + u0) * 0.5,
                    (u0 + u1 + u2) / 3.0,
                ],
                axis=1,
            )
            px = np.clip((np.clip(uv_pts[..., 0], 0.0, 1.0) * (w - 1)).round().astype(np.int32), 0, w - 1)
            py = np.clip((np.clip(uv_pts[..., 1], 0.0, 1.0) * (h - 1)).round().astype(np.int32), 0, h - 1)
            samples = alpha_arr[py, px]
            centroid_alpha = samples[:, 6]
            median_alpha = np.median(samples, axis=1)

            raw_glass_mask = (centroid_alpha < float(glass_alpha_threshold)) & (
                median_alpha < float(glass_alpha_threshold)
            )
            glass_mask, reclaimed = _remove_small_glass_components(
                tris,
                raw_glass_mask,
                v_count,
                min_component_tris=min_glass_component_tris,
            )
            total_speckles_reclaimed += reclaimed
            opaque_mask = ~glass_mask

            if np.any(opaque_mask) and np.any(glass_mask):
                if m_idx not in separated_mat_pair:
                    orig_name = str(orig_mat.get("name") or f"Material_{m_idx}")
                    base_name = orig_name[:-6] if orig_name.endswith("_Glass") else orig_name

                    opaque_mat = copy.deepcopy(orig_mat)
                    opaque_mat["name"] = f"{base_name}_Opaque"
                    opaque_mat["alphaMode"] = "OPAQUE"
                    opaque_mat.pop("alphaCutoff", None)
                    op_exts = opaque_mat.get("extensions")
                    if isinstance(op_exts, dict):
                        op_exts.pop("KHR_materials_transmission", None)
                        if not op_exts:
                            opaque_mat.pop("extensions", None)
                    opaque_pbr = opaque_mat.setdefault("pbrMetallicRoughness", {})
                    op_cf = list(opaque_pbr.get("baseColorFactor") or [1.0, 1.0, 1.0, 1.0])
                    if len(op_cf) >= 4:
                        op_cf[3] = 1.0
                        opaque_pbr["baseColorFactor"] = op_cf
                    op_extras = dict(opaque_mat.get("extras") or {})
                    op_extras["openmesh_surface_role"] = "opaque"
                    opaque_mat["extras"] = op_extras

                    glass_mat = copy.deepcopy(orig_mat)
                    glass_mat["name"] = f"{base_name}_Glass"
                    glass_mat["alphaMode"] = "BLEND"
                    # Front-face only avoids 2x backface overdraw ghosting on thick generated shells
                    glass_mat["doubleSided"] = False
                    glass_mat.pop("alphaCutoff", None)
                    gl_extras = dict(glass_mat.get("extras") or {})
                    gl_extras["openmesh_surface_role"] = "glass"
                    glass_mat["extras"] = gl_extras

                    materials[m_idx] = opaque_mat
                    glass_mat_idx = len(materials)
                    materials.append(glass_mat)
                    separated_mat_pair[m_idx] = (m_idx, glass_mat_idx)
                    materials_separated += 1

                opaque_mat_idx, glass_mat_idx = separated_mat_pair[m_idx]
                opaque_tris = tris[opaque_mask]
                glass_tris = tris[glass_mask]
                total_opaque_faces += int(len(opaque_tris))
                total_glass_faces += int(len(glass_tris))

                max_v_opaque = int(opaque_tris.max())
                max_v_glass = int(glass_tris.max())

                old_idx_acc = int(prim["indices"]) if "indices" in prim else None
                idx_acc_refs = (
                    sum(1 for m in meshes for p in (m.get("primitives") or []) if p.get("indices") == old_idx_acc)
                    if old_idx_acc is not None
                    else 0
                )
                reuse_acc = old_idx_acc if (old_idx_acc is not None and idx_acc_refs == 1) else None

                opaque_prim = copy.deepcopy(prim)
                opaque_prim["indices"] = _write_index_accessor(
                    gltf_json, bv_payloads, opaque_tris, max_v_opaque, reuse_acc_idx=reuse_acc
                )
                opaque_prim["material"] = opaque_mat_idx

                glass_prim = copy.deepcopy(prim)
                glass_prim["indices"] = _write_index_accessor(gltf_json, bv_payloads, glass_tris, max_v_glass)
                glass_prim["material"] = glass_mat_idx

                new_prims.append(opaque_prim)
                new_prims.append(glass_prim)
            else:
                # All triangles classified opaque after speckle removal
                if not np.any(glass_mask) and cur_mat_alpha != "OPAQUE":
                    orig_mat["alphaMode"] = "OPAQUE"
                    orig_mat.pop("alphaCutoff", None)
                    extras = dict(orig_mat.get("extras") or {})
                    extras["openmesh_surface_role"] = "opaque"
                    orig_mat["extras"] = extras
                new_prims.append(prim)

        mesh["primitives"] = new_prims

    # Apply non-separated auto decisions (noisy BLEND -> OPAQUE, cutout -> MASK, normalize existing glass doubleSided)
    for mat_idx, (alpha_arr, stats) in alpha_cache.items():
        if mat_idx in separated_mat_pair:
            continue
        mat = materials[mat_idx]
        cur_mode = str(mat.get("alphaMode") or "OPAQUE").upper()
        if cur_mode == "OPAQUE":
            extras = dict(mat.get("extras") or {})
            extras.setdefault("openmesh_surface_role", "opaque")
            mat["extras"] = extras
            continue
        rec = stats["recommended"]
        if rec == "opaque":
            mat["alphaMode"] = "OPAQUE"
            mat.pop("alphaCutoff", None)
            extras = dict(mat.get("extras") or {})
            extras["openmesh_surface_role"] = "opaque"
            mat["extras"] = extras
        elif rec == "mask" and alpha_arr is not None:
            mat["alphaMode"] = "MASK"
            mat["alphaCutoff"] = float(alpha_cutoff)
        elif rec == "separate" and cur_mode != "OPAQUE":
            mat["alphaMode"] = "BLEND"
            mat["doubleSided"] = False
            mat.pop("alphaCutoff", None)
            extras = dict(mat.get("extras") or {})
            extras.setdefault("openmesh_surface_role", "glass")
            mat["extras"] = extras

    return {
        "transparency_mode": "auto",
        "materials_separated": materials_separated,
        "opaque_faces": total_opaque_faces if materials_separated else None,
        "glass_faces": total_glass_faces if materials_separated else None,
        "speckle_faces_reclaimed": total_speckles_reclaimed,
        "alpha_stats": [v[1] for v in alpha_cache.values()],
    }


def _parse_glb_raw(glb_bytes: bytes) -> tuple[dict[str, Any], bytes]:
    if len(glb_bytes) < 28:
        raise GLBValidationError("GLB file is too small or truncated.")
    magic, version, total_len = struct.unpack_from("<III", glb_bytes, 0)
    if magic != GLTF_MAGIC or version != 2:
        raise GLBValidationError("Not a valid glTF 2.0 binary GLB file.")
    if total_len > len(glb_bytes):
        raise GLBValidationError("GLB header length exceeds file bytes.")

    offset = 12
    gltf_json: dict[str, Any] | None = None
    bin_chunk = b""
    while offset < total_len:
        if offset + 8 > total_len:
            break
        clen, ctype = struct.unpack_from("<II", glb_bytes, offset)
        offset += 8
        cbytes = glb_bytes[offset : offset + clen]
        offset += clen
        if ctype == CHUNK_JSON and gltf_json is None:
            gltf_json = json.loads(cbytes.decode("utf-8"))
        elif ctype == CHUNK_BIN and not bin_chunk:
            bin_chunk = cbytes

    if gltf_json is None:
        raise GLBValidationError("GLB missing JSON chunk.")
    return gltf_json, bin_chunk


def _pack_glb_raw(gltf_json: dict[str, Any], bin_data: bytes) -> bytes:
    bin_buf = bytearray(bin_data)
    while len(bin_buf) % 4 != 0:
        bin_buf.append(0)

    if gltf_json.get("buffers"):
        gltf_json["buffers"][0]["byteLength"] = len(bin_buf)

    json_bytes = json.dumps(gltf_json, separators=(",", ":")).encode("utf-8")
    while len(json_bytes) % 4 != 0:
        json_bytes += b" "

    has_bin = len(bin_buf) > 0
    total_len = 12 + 8 + len(json_bytes) + (8 + len(bin_buf) if has_bin else 0)
    parts = [
        struct.pack("<III", GLTF_MAGIC, 2, total_len),
        struct.pack("<II", len(json_bytes), CHUNK_JSON),
        json_bytes,
    ]
    if has_bin:
        parts.append(struct.pack("<II", len(bin_buf), CHUNK_BIN))
        parts.append(bytes(bin_buf))
    return b"".join(parts)


def repair_glb_transparency_file(
    glb_path: Path,
    output_path: Path | None = None,
    *,
    transparency_mode: str = "auto",
    alpha_cutoff: float = 0.5,
    glass_alpha_threshold: int = DEFAULT_GLASS_ALPHA_THRESHOLD,
    min_glass_component_tris: int = DEFAULT_MIN_GLASS_COMPONENT_TRIS,
) -> dict[str, Any]:
    """Repair and separate GLB alpha materials in-place or to output_path atomically, then validate."""
    target = output_path or glb_path
    gltf_json, bin_chunk = _parse_glb_raw(glb_path.read_bytes())
    bvs = gltf_json.setdefault("bufferViews", [])
    bv_payloads = [
        bin_chunk[int(bv.get("byteOffset", 0)) : int(bv.get("byteOffset", 0)) + int(bv.get("byteLength", 0))]
        for bv in bvs
    ]

    report = apply_transparency_override_to_gltf(
        gltf_json,
        bv_payloads,
        transparency_mode=transparency_mode,
        alpha_cutoff=alpha_cutoff,
        glass_alpha_threshold=glass_alpha_threshold,
        min_glass_component_tris=min_glass_component_tris,
    )

    new_bin = bytearray()
    for idx, bv in enumerate(bvs):
        payload = bv_payloads[idx]
        while len(new_bin) % 4 != 0:
            new_bin.append(0)
        bv["byteOffset"] = len(new_bin)
        bv["byteLength"] = len(payload)
        new_bin.extend(payload)

    packed = _pack_glb_raw(gltf_json, bytes(new_bin))
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(".glb.tmp")
    tmp_path.write_bytes(packed)
    glb_report = validate_glb_file(tmp_path, require_textures=False)
    os.replace(tmp_path, target)
    return {
        **report,
        "glb_report": glb_report.to_dict(),
    }
