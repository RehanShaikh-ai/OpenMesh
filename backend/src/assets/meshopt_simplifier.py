from __future__ import annotations

import ctypes
import ctypes.util
import json
import os
import struct
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.assets.glb_validator import (
    CHUNK_BIN,
    CHUNK_JSON,
    COMPONENT_SIZES,
    GLTF_MAGIC,
    TYPE_COUNTS,
)

# meshoptimizer v1.3 simplification option flags (from src/meshoptimizer.h)
MESHOPT_SIMPLIFY_LOCK_BORDER = 1 << 0
MESHOPT_SIMPLIFY_SPARSE = 1 << 1
MESHOPT_SIMPLIFY_ERROR_ABSOLUTE = 1 << 2
MESHOPT_SIMPLIFY_PRUNE = 1 << 3
MESHOPT_SIMPLIFY_REGULARIZE = 1 << 4
MESHOPT_SIMPLIFY_PERMISSIVE = 1 << 5
MESHOPT_SIMPLIFY_REGULARIZE_LIGHT = 1 << 6

# meshoptimizer v1.3 vertex lock flags
MESHOPT_SIMPLIFY_VERTEX_LOCK = 1 << 0
MESHOPT_SIMPLIFY_VERTEX_PROTECT = 1 << 1

_COMPONENT_DTYPES: dict[int, np.dtype[Any]] = {
    5120: np.dtype("<i1"),
    5121: np.dtype("<u1"),
    5122: np.dtype("<i2"),
    5123: np.dtype("<u2"),
    5125: np.dtype("<u4"),
    5126: np.dtype("<f4"),
}


@dataclass(frozen=True)
class MeshoptSimplifyOptions:
    """Configuration for attribute-aware meshoptimizer GLB simplification."""

    target_error: float = 0.01
    lock_border: bool = True
    preserve_uv_seams: bool = True
    normal_weight: float = 0.5
    uv_weight: float = 1.0
    tangent_weight: float = 0.25
    regularize: bool = True
    prune: bool = False
    error_absolute: bool = False


class MeshoptimizerUnavailableError(RuntimeError):
    """Raised when the native libmeshoptimizer shared library cannot be loaded."""


_CACHED_LIB: ctypes.CDLL | None = None
_LIB_SEARCH_DONE = False


def _find_meshoptimizer_library() -> str | None:
    env_path = os.environ.get("MESHOPT_LIB_PATH", "").strip()
    candidates = [
        env_path,
        "/usr/local/lib/libmeshoptimizer.so",
        "/usr/lib/libmeshoptimizer.so",
        "/usr/lib/x86_64-linux-gnu/libmeshoptimizer.so",
        "/usr/lib/aarch64-linux-gnu/libmeshoptimizer.so",
        str(Path(__file__).resolve().parent / "libmeshoptimizer.so"),
    ]
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return candidate
    return ctypes.util.find_library("meshoptimizer")


def _load_meshoptimizer() -> ctypes.CDLL:
    global _CACHED_LIB, _LIB_SEARCH_DONE
    if _CACHED_LIB is not None:
        return _CACHED_LIB
    if _LIB_SEARCH_DONE:
        raise MeshoptimizerUnavailableError("libmeshoptimizer shared library is not installed.")

    _LIB_SEARCH_DONE = True
    lib_path = _find_meshoptimizer_library()
    if not lib_path:
        raise MeshoptimizerUnavailableError(
            "libmeshoptimizer.so not found. Build with Dockerfile or set MESHOPT_LIB_PATH."
        )

    lib = ctypes.CDLL(lib_path)

    c_uint_p = ctypes.POINTER(ctypes.c_uint)
    c_float_p = ctypes.POINTER(ctypes.c_float)
    c_uchar_p = ctypes.POINTER(ctypes.c_ubyte)
    c_void_p = ctypes.c_void_p
    c_size_t = ctypes.c_size_t

    lib.meshopt_simplifyWithAttributes.argtypes = [
        c_uint_p,          # destination
        c_uint_p,          # indices
        c_size_t,          # index_count
        c_float_p,         # vertex_positions
        c_size_t,          # vertex_count
        c_size_t,          # vertex_positions_stride
        c_float_p,         # vertex_attributes
        c_size_t,          # vertex_attributes_stride
        c_float_p,         # attribute_weights
        c_size_t,          # attribute_count
        c_uchar_p,         # vertex_lock
        c_size_t,          # target_index_count
        ctypes.c_float,    # target_error
        ctypes.c_uint,     # options
        c_float_p,         # result_error
    ]
    lib.meshopt_simplifyWithAttributes.restype = c_size_t

    lib.meshopt_simplify.argtypes = [
        c_uint_p,          # destination
        c_uint_p,          # indices
        c_size_t,          # index_count
        c_float_p,         # vertex_positions
        c_size_t,          # vertex_count
        c_size_t,          # vertex_positions_stride
        c_size_t,          # target_index_count
        ctypes.c_float,    # target_error
        ctypes.c_uint,     # options
        c_float_p,         # result_error
    ]
    lib.meshopt_simplify.restype = c_size_t

    lib.meshopt_simplifyScale.argtypes = [
        c_float_p,         # vertex_positions
        c_size_t,          # vertex_count
        c_size_t,          # vertex_positions_stride
    ]
    lib.meshopt_simplifyScale.restype = ctypes.c_float

    lib.meshopt_optimizeVertexCache.argtypes = [
        c_uint_p,          # destination
        c_uint_p,          # indices
        c_size_t,          # index_count
        c_size_t,          # vertex_count
    ]
    lib.meshopt_optimizeVertexCache.restype = None

    lib.meshopt_optimizeVertexFetchRemap.argtypes = [
        c_uint_p,          # destination
        c_uint_p,          # indices
        c_size_t,          # index_count
        c_size_t,          # vertex_count
    ]
    lib.meshopt_optimizeVertexFetchRemap.restype = c_size_t

    lib.meshopt_remapIndexBuffer.argtypes = [
        c_uint_p,          # destination
        c_uint_p,          # indices
        c_size_t,          # index_count
        c_uint_p,          # remap
    ]
    lib.meshopt_remapIndexBuffer.restype = None

    lib.meshopt_remapVertexBuffer.argtypes = [
        c_void_p,          # destination
        c_void_p,          # vertices
        c_size_t,          # vertex_count
        c_size_t,          # vertex_size
        c_uint_p,          # remap
    ]
    lib.meshopt_remapVertexBuffer.restype = None

    _CACHED_LIB = lib
    return lib


def is_meshoptimizer_available() -> bool:
    """Return True if libmeshoptimizer can be loaded in the current environment."""
    try:
        _load_meshoptimizer()
        return True
    except (MeshoptimizerUnavailableError, OSError):
        return False


def _read_accessor_raw_rows(
    accessor: dict[str, Any],
    buffer_views: list[dict[str, Any]],
    bin_chunk: bytes,
) -> tuple[np.ndarray, np.dtype[Any], int]:
    """Read an accessor's elements as a contiguous (count, elem_bytes) uint8 array."""
    bv_idx = int(accessor["bufferView"])
    bv = buffer_views[bv_idx]
    bv_offset = int(bv.get("byteOffset", 0))
    acc_offset = int(accessor.get("byteOffset", 0))
    count = int(accessor["count"])
    comp_type = int(accessor["componentType"])
    acc_type = str(accessor["type"])

    comp_count = TYPE_COUNTS[acc_type]
    comp_size = COMPONENT_SIZES[comp_type]
    elem_bytes = comp_count * comp_size
    stride = int(bv.get("byteStride") or elem_bytes)
    dtype = _COMPONENT_DTYPES[comp_type]

    start = bv_offset + acc_offset
    if count == 0:
        return np.zeros((0, elem_bytes), dtype=np.uint8), dtype, comp_count

    needed = start + (count - 1) * stride + elem_bytes
    if needed > len(bin_chunk):
        raise ValueError(f"glTF accessor exceeds BIN chunk bounds ({needed} > {len(bin_chunk)})")

    if stride == elem_bytes:
        raw = np.frombuffer(bin_chunk, dtype=np.uint8, count=count * elem_bytes, offset=start)
        return np.ascontiguousarray(raw.reshape(count, elem_bytes)), dtype, comp_count

    view = np.frombuffer(bin_chunk, dtype=np.uint8, count=(count - 1) * stride + elem_bytes, offset=start)
    strided = np.lib.stride_tricks.as_strided(
        view,
        shape=(count, elem_bytes),
        strides=(stride, 1),
    )
    return np.ascontiguousarray(strided), dtype, comp_count


def _decode_accessor_float32(
    raw_rows: np.ndarray,
    dtype: np.dtype[Any],
    comp_count: int,
    *,
    normalized: bool = False,
) -> np.ndarray:
    """Decode raw accessor rows to contiguous float32 (N, comp_count)."""
    if len(raw_rows) == 0:
        return np.zeros((0, comp_count), dtype=np.float32)

    arr = raw_rows.view(dtype).reshape(len(raw_rows), comp_count)
    out = arr.astype(np.float32, copy=True)
    if normalized and np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        if np.issubdtype(dtype, np.signedinteger):
            out = np.maximum(out / float(info.max), -1.0)
        else:
            out = out / float(info.max)
    # Canonicalize -0.0 to +0.0 so byte deduplication does not split identical values
    out += np.float32(0.0)
    return np.ascontiguousarray(out, dtype=np.float32)


def _sanitize_unit_vectors(arr: np.ndarray, fallback: tuple[float, float, float]) -> np.ndarray:
    """Ensure float32 (N, 3) vectors are finite and unit-length for attribute quadrics."""
    out = np.asarray(arr, dtype=np.float32).copy()
    bad = ~np.all(np.isfinite(out), axis=1)
    if np.any(bad):
        out[bad] = np.array(fallback, dtype=np.float32)
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    zero = norms[:, 0] <= 1e-8
    if np.any(zero):
        out[zero] = np.array(fallback, dtype=np.float32)
        norms[zero] = 1.0
    out /= norms
    return np.ascontiguousarray(out, dtype=np.float32)


def _sanitize_uvs(arr: np.ndarray) -> np.ndarray:
    out = np.asarray(arr, dtype=np.float32).copy()
    bad = ~np.isfinite(out)
    if np.any(bad):
        out[bad] = 0.0
    return np.ascontiguousarray(out, dtype=np.float32)


def _read_indices_uint32(
    primitive: dict[str, Any],
    accessors: list[dict[str, Any]],
    buffer_views: list[dict[str, Any]],
    bin_chunk: bytes,
    vertex_count: int,
) -> np.ndarray:
    if "indices" not in primitive:
        tri_count = vertex_count // 3
        return np.arange(tri_count * 3, dtype=np.uint32)

    acc = accessors[int(primitive["indices"])]
    raw_rows, dtype, comp_count = _read_accessor_raw_rows(acc, buffer_views, bin_chunk)
    if comp_count != 1:
        raise ValueError(f"Expected SCALAR index accessor, got {acc.get('type')}")
    return np.ascontiguousarray(raw_rows.view(dtype).reshape(-1).astype(np.uint32))


def _deduplicate_exact_vertices(
    attr_raw_map: dict[str, np.ndarray],
    indices: np.ndarray,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Weld vertices that are byte-identical across ALL attributes while keeping seam splits distinct."""
    first_arr = next(iter(attr_raw_map.values()))
    v_count = len(first_arr)
    if v_count == 0:
        return attr_raw_map, indices

    packed = np.hstack([np.ascontiguousarray(arr) for arr in attr_raw_map.values()])
    row_view = np.ascontiguousarray(packed).view(np.dtype((np.void, packed.shape[1]))).ravel()
    _, unique_idx, inv = np.unique(row_view, return_index=True, return_inverse=True)

    dedup_map = {k: np.ascontiguousarray(v[unique_idx]) for k, v in attr_raw_map.items()}
    dedup_indices = np.ascontiguousarray(inv[indices].astype(np.uint32))
    return dedup_map, dedup_indices


def _build_uv_seam_protect_lock(positions: np.ndarray, uvs: np.ndarray | None) -> np.ndarray | None:
    """Tag vertices whose 3D position maps to >1 unique UV coordinate with MESHOPT_SIMPLIFY_VERTEX_PROTECT."""
    if uvs is None or len(positions) == 0 or len(uvs) != len(positions):
        return None
    pos_view = np.ascontiguousarray(positions, dtype=np.float32).view(np.dtype((np.void, 12))).ravel()
    _, pos_inv = np.unique(pos_view, return_inverse=True)
    n_pos = int(pos_inv.max()) + 1
    uv_quant = np.round(np.asarray(uvs, dtype=np.float64) * 1e4).astype(np.int64)
    i64_min = np.iinfo(np.int64).min
    i64_max = np.iinfo(np.int64).max
    u_min = np.full(n_pos, i64_max, dtype=np.int64)
    u_max = np.full(n_pos, i64_min, dtype=np.int64)
    v_min = np.full(n_pos, i64_max, dtype=np.int64)
    v_max = np.full(n_pos, i64_min, dtype=np.int64)
    np.minimum.at(u_min, pos_inv, uv_quant[:, 0])
    np.maximum.at(u_max, pos_inv, uv_quant[:, 0])
    np.minimum.at(v_min, pos_inv, uv_quant[:, 1])
    np.maximum.at(v_max, pos_inv, uv_quant[:, 1])
    is_uv_seam_pos = (u_min != u_max) | (v_min != v_max)
    return np.where(is_uv_seam_pos[pos_inv], MESHOPT_SIMPLIFY_VERTEX_PROTECT, 0).astype(np.uint8)


def _parse_glb(glb_bytes: bytes) -> tuple[dict[str, Any], bytes]:
    if len(glb_bytes) < 28:
        raise ValueError("GLB file is truncated")
    magic, version, total_len = struct.unpack_from("<III", glb_bytes, 0)
    if magic != GLTF_MAGIC or version != 2:
        raise ValueError("Unsupported GLB header or glTF version")

    offset = 12
    gltf_json: dict[str, Any] | None = None
    bin_chunk = b""
    while offset < min(total_len, len(glb_bytes)):
        clen, ctype = struct.unpack_from("<II", glb_bytes, offset)
        offset += 8
        cbytes = glb_bytes[offset : offset + clen]
        offset += clen
        if ctype == CHUNK_JSON and gltf_json is None:
            gltf_json = json.loads(cbytes.decode("utf-8"))
        elif ctype == CHUNK_BIN and not bin_chunk:
            bin_chunk = cbytes

    if gltf_json is None:
        raise ValueError("GLB is missing JSON chunk")
    return gltf_json, bin_chunk


def _pack_glb(gltf_json: dict[str, Any], bin_bytes: bytes) -> bytes:
    bin_buf = bytearray(bin_bytes)
    while len(bin_buf) % 4 != 0:
        bin_buf.append(0)

    if gltf_json.get("buffers"):
        gltf_json["buffers"][0]["byteLength"] = len(bin_buf)
    else:
        gltf_json["buffers"] = [{"byteLength": len(bin_buf)}]

    json_bytes = json.dumps(gltf_json, separators=(",", ":")).encode("utf-8")
    while len(json_bytes) % 4 != 0:
        json_bytes += b" "

    out_total = 12 + 8 + len(json_bytes) + 8 + len(bin_buf)
    header = struct.pack("<III", GLTF_MAGIC, 2, out_total)
    json_hdr = struct.pack("<II", len(json_bytes), CHUNK_JSON)
    bin_hdr = struct.pack("<II", len(bin_buf), CHUNK_BIN)
    return header + json_hdr + json_bytes + bin_hdr + bytes(bin_buf)


def simplify_glb_with_meshoptimizer(
    input_glb_path: Path,
    target_faces: int,
    options: MeshoptSimplifyOptions | None = None,
) -> tuple[bytes, dict[str, Any]]:
    """Simplify all triangle primitives in a GLB directly via libmeshoptimizer, preserving materials and attributes."""
    lib = _load_meshoptimizer()
    opts = options or MeshoptSimplifyOptions()

    raw_bytes = input_glb_path.read_bytes()
    gltf_json, bin_chunk = _parse_glb(raw_bytes)

    meshes = gltf_json.get("meshes") or []
    accessors = gltf_json.get("accessors") or []
    buffer_views = gltf_json.get("bufferViews") or []

    # Snapshot every existing bufferView payload so untouched views (e.g. PBR images) survive verbatim
    bv_payloads: list[bytes] = []
    for bv in buffer_views:
        off = int(bv.get("byteOffset", 0))
        length = int(bv.get("byteLength", 0))
        bv_payloads.append(bin_chunk[off : off + length])

    # Collect triangle primitives (glTF mode 4 or omitted)
    tri_primitives: list[tuple[dict[str, Any], int]] = []
    total_orig_faces = 0
    for mesh in meshes:
        for prim in mesh.get("primitives") or []:
            mode = int(prim.get("mode", 4))
            attrs = prim.get("attributes") or {}
            if mode != 4 or "POSITION" not in attrs:
                continue
            pos_acc = accessors[int(attrs["POSITION"])]
            v_count = int(pos_acc["count"])
            if "indices" in prim:
                idx_acc = accessors[int(prim["indices"])]
                f_count = int(idx_acc["count"]) // 3
            else:
                f_count = v_count // 3
            if f_count > 0 and v_count > 0:
                tri_primitives.append((prim, f_count))
                total_orig_faces += f_count

    if not tri_primitives:
        raise ValueError(f"GLB contains no triangle primitives: {input_glb_path}")

    accessor_uses: Counter[int] = Counter()
    for mesh in meshes:
        for prim in mesh.get("primitives") or []:
            accessor_uses.update(int(idx) for idx in (prim.get("attributes") or {}).values())
            if "indices" in prim:
                accessor_uses[int(prim["indices"])] += 1
            for target in prim.get("targets") or []:
                accessor_uses.update(int(idx) for idx in target.values())

    flags = 0
    if opts.lock_border:
        flags |= MESHOPT_SIMPLIFY_LOCK_BORDER
    if not opts.preserve_uv_seams:
        flags |= MESHOPT_SIMPLIFY_PERMISSIVE
    if opts.regularize:
        flags |= MESHOPT_SIMPLIFY_REGULARIZE
    if opts.prune:
        flags |= MESHOPT_SIMPLIFY_PRUNE
    if opts.error_absolute:
        flags |= MESHOPT_SIMPLIFY_ERROR_ABSOLUTE

    replaced_bv_indices: set[int] = set()
    total_new_faces = 0
    total_orig_vertices = 0
    total_new_vertices = 0
    max_result_error = 0.0
    any_normals = False
    any_tangents = False
    any_uvs = False
    prim_notes: list[str] = []

    for prim, orig_faces in tri_primitives:
        attrs = prim["attributes"]
        pos_acc = accessors[int(attrs["POSITION"])]
        orig_v_count = int(pos_acc["count"])
        total_orig_vertices += orig_v_count

        if "NORMAL" in attrs:
            any_normals = True
        if "TANGENT" in attrs:
            any_tangents = True
        if "TEXCOORD_0" in attrs:
            any_uvs = True

        if total_orig_faces > target_faces and len(tri_primitives) > 1:
            share = orig_faces / float(max(1, total_orig_faces))
            prim_target_faces = max(4, int(round(target_faces * share)))
        else:
            prim_target_faces = max(4, int(target_faces))

        if orig_faces <= prim_target_faces or prim.get("targets"):
            total_new_faces += orig_faces
            total_new_vertices += orig_v_count
            if orig_faces > prim_target_faces:
                prim_notes.append("Kept an original primitive to preserve its morph targets.")
            continue

        # Read all primitive attribute buffers as raw rows + metadata
        attr_meta: dict[str, tuple[int, np.dtype[Any], int, bool]] = {}
        attr_raw_map: dict[str, np.ndarray] = {}
        for attr_name, acc_idx in attrs.items():
            acc = accessors[int(acc_idx)]
            if int(acc["count"]) != orig_v_count:
                raise ValueError(
                    f"Attribute {attr_name} count {acc['count']} != POSITION count {orig_v_count}"
                )
            raw_rows, dtype, comp_count = _read_accessor_raw_rows(acc, buffer_views, bin_chunk)
            # Canonicalize -0.0 in float32 streams before exact-attribute deduplication
            if dtype == np.dtype("<f4"):
                f_view = raw_rows.view(np.dtype("<f4")).reshape(orig_v_count, comp_count).copy()
                f_view += np.float32(0.0)
                raw_rows = np.ascontiguousarray(f_view.view(np.uint8).reshape(orig_v_count, -1))
            attr_meta[attr_name] = (int(acc_idx), dtype, comp_count, bool(acc.get("normalized", False)))
            attr_raw_map[attr_name] = raw_rows
            replaced_bv_indices.add(int(acc["bufferView"]))

        if "indices" in prim:
            idx_acc_idx = int(prim["indices"])
            replaced_bv_indices.add(int(accessors[idx_acc_idx]["bufferView"]))

        orig_indices = _read_indices_uint32(prim, accessors, buffer_views, bin_chunk, orig_v_count)
        if len(orig_indices) % 3 != 0:
            orig_indices = orig_indices[: (len(orig_indices) // 3) * 3]

        # Weld only truly byte-identical vertices across ALL attributes so seam splits remain Kind_Seam
        dedup_raw, dedup_indices = _deduplicate_exact_vertices(attr_raw_map, orig_indices)
        tris = dedup_indices.reshape(-1, 3)
        valid_tri = (tris[:, 0] != tris[:, 1]) & (tris[:, 1] != tris[:, 2]) & (tris[:, 0] != tris[:, 2])
        if not np.all(valid_tri):
            dedup_indices = np.ascontiguousarray(tris[valid_tri].reshape(-1), dtype=np.uint32)

        v_count = len(dedup_raw["POSITION"])
        index_count = len(dedup_indices)
        if index_count < 12:
            total_new_faces += index_count // 3
            total_new_vertices += v_count
            continue

        _, pos_dtype, pos_comp, pos_norm = attr_meta["POSITION"]
        positions = _decode_accessor_float32(dedup_raw["POSITION"], pos_dtype, pos_comp, normalized=pos_norm)
        if positions.shape[1] != 3:
            raise ValueError(f"Expected VEC3 POSITION, got shape {positions.shape}")

        # Build weighted attribute matrix for meshopt_simplifyWithAttributes
        attr_blocks: list[np.ndarray] = []
        weights: list[float] = []

        if "NORMAL" in dedup_raw and opts.normal_weight > 0.0:
            _, n_dtype, n_comp, n_norm = attr_meta["NORMAL"]
            normals = _decode_accessor_float32(dedup_raw["NORMAL"], n_dtype, n_comp, normalized=n_norm)
            normals = _sanitize_unit_vectors(normals[:, :3], (0.0, 1.0, 0.0))
            attr_blocks.append(normals)
            weights.extend([float(opts.normal_weight)] * 3)

        uvs_for_lock: np.ndarray | None = None
        if "TEXCOORD_0" in dedup_raw:
            _, uv_dtype, uv_comp, uv_norm = attr_meta["TEXCOORD_0"]
            uvs_raw = _decode_accessor_float32(dedup_raw["TEXCOORD_0"], uv_dtype, uv_comp, normalized=uv_norm)
            uvs_for_lock = _sanitize_uvs(uvs_raw[:, :2])
            if opts.uv_weight > 0.0:
                attr_blocks.append(uvs_for_lock)
                weights.extend([float(opts.uv_weight)] * 2)

        if "TANGENT" in dedup_raw and opts.tangent_weight > 0.0:
            _, t_dtype, t_comp, t_norm = attr_meta["TANGENT"]
            tangents = _decode_accessor_float32(dedup_raw["TANGENT"], t_dtype, t_comp, normalized=t_norm)
            # Use xyz direction for quadric; full VEC4 (including .w handedness) is remapped verbatim below
            tan_xyz = _sanitize_unit_vectors(tangents[:, :3], (1.0, 0.0, 0.0))
            attr_blocks.append(tan_xyz)
            weights.extend([float(opts.tangent_weight)] * 3)

        target_index_count = min(index_count, max(4, prim_target_faces) * 3)
        # Destination MUST have capacity for full `index_count` in case error limit stops simplification early
        dest_indices = np.empty(index_count, dtype=np.uint32)
        result_error_c = ctypes.c_float(0.0)

        pos_ptr = positions.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        idx_ptr = dedup_indices.ctypes.data_as(ctypes.POINTER(ctypes.c_uint))
        dst_ptr = dest_indices.ctypes.data_as(ctypes.POINTER(ctypes.c_uint))

        if attr_blocks:
            vertex_attributes = np.ascontiguousarray(np.hstack(attr_blocks), dtype=np.float32)
            attr_weights = np.ascontiguousarray(np.array(weights, dtype=np.float32))
            attr_count = int(vertex_attributes.shape[1])
            attr_stride = attr_count * 4

            new_index_count = int(
                lib.meshopt_simplifyWithAttributes(
                    dst_ptr,
                    idx_ptr,
                    index_count,
                    pos_ptr,
                    v_count,
                    12,
                    vertex_attributes.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    attr_stride,
                    attr_weights.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    attr_count,
                    None,
                    target_index_count,
                    float(opts.target_error),
                    ctypes.c_uint(flags),
                    ctypes.byref(result_error_c),
                )
            )
        else:
            new_index_count = int(
                lib.meshopt_simplify(
                    dst_ptr,
                    idx_ptr,
                    index_count,
                    pos_ptr,
                    v_count,
                    12,
                    target_index_count,
                    float(opts.target_error),
                    ctypes.c_uint(flags),
                    ctypes.byref(result_error_c),
                )
            )

        if new_index_count < 3:
            simplified_indices = dedup_indices
            prim_error = 0.0
            prim_notes.append("Meshoptimizer produced < 1 triangle under constraints; preserved input topology.")
        else:
            simplified_indices = np.ascontiguousarray(dest_indices[:new_index_count], dtype=np.uint32)
            prim_error = float(result_error_c.value)

        # Retry with PERMISSIVE + UV-seam Vertex_Protect if normal/tangent splits locked simplification below target_error
        if (
            attr_blocks
            and opts.preserve_uv_seams
            and (len(simplified_indices) // 3) > int(prim_target_faces * 1.05)
            and prim_error < float(opts.target_error) * 0.95
        ):
            uv_lock = _build_uv_seam_protect_lock(positions, uvs_for_lock)
            lock_ptr = uv_lock.ctypes.data_as(ctypes.POINTER(ctypes.c_ubyte)) if uv_lock is not None else None
            perm_dest = np.empty(index_count, dtype=np.uint32)
            perm_err_c = ctypes.c_float(0.0)
            perm_count = int(
                lib.meshopt_simplifyWithAttributes(
                    perm_dest.ctypes.data_as(ctypes.POINTER(ctypes.c_uint)),
                    idx_ptr,
                    index_count,
                    pos_ptr,
                    v_count,
                    12,
                    vertex_attributes.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    attr_stride,
                    attr_weights.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    attr_count,
                    lock_ptr,
                    target_index_count,
                    float(opts.target_error),
                    ctypes.c_uint(flags | MESHOPT_SIMPLIFY_PERMISSIVE),
                    ctypes.byref(perm_err_c),
                )
            )
            if perm_count >= 3 and perm_count < len(simplified_indices):
                simplified_indices = np.ascontiguousarray(perm_dest[:perm_count], dtype=np.uint32)
                prim_error = float(perm_err_c.value)

        max_result_error = max(max_result_error, prim_error)
        new_faces = len(simplified_indices) // 3
        if new_faces > int(prim_target_faces * 1.05):
            prim_notes.append(
                f"Stopped at {new_faces:,} faces (vs {prim_target_faces:,} target) to respect target_error={opts.target_error:g} (achieved error={prim_error:.5f})."
            )

        # Optimize vertex cache and compact unused vertices across ALL attribute streams
        lib.meshopt_optimizeVertexCache(
            simplified_indices.ctypes.data_as(ctypes.POINTER(ctypes.c_uint)),
            simplified_indices.ctypes.data_as(ctypes.POINTER(ctypes.c_uint)),
            len(simplified_indices),
            v_count,
        )

        remap = np.empty(v_count, dtype=np.uint32)
        unique_v_count = int(
            lib.meshopt_optimizeVertexFetchRemap(
                remap.ctypes.data_as(ctypes.POINTER(ctypes.c_uint)),
                simplified_indices.ctypes.data_as(ctypes.POINTER(ctypes.c_uint)),
                len(simplified_indices),
                v_count,
            )
        )

        final_indices = np.empty(len(simplified_indices), dtype=np.uint32)
        remap_ptr = remap.ctypes.data_as(ctypes.POINTER(ctypes.c_uint))
        lib.meshopt_remapIndexBuffer(
            final_indices.ctypes.data_as(ctypes.POINTER(ctypes.c_uint)),
            simplified_indices.ctypes.data_as(ctypes.POINTER(ctypes.c_uint)),
            len(simplified_indices),
            remap_ptr,
        )

        # Emit tight bufferView + accessor for indices (U16 if fits, else U32)
        if unique_v_count < 65535:
            idx_out = np.ascontiguousarray(final_indices.astype(np.uint16))
            idx_comp_type = 5123
        else:
            idx_out = np.ascontiguousarray(final_indices.astype(np.uint32))
            idx_comp_type = 5125

        idx_bv_idx = len(buffer_views)
        buffer_views.append({"buffer": 0, "byteOffset": 0, "byteLength": int(idx_out.nbytes), "target": 34963})
        bv_payloads.append(idx_out.tobytes())

        new_idx_acc: dict[str, Any] = {
            "bufferView": idx_bv_idx,
            "byteOffset": 0,
            "componentType": idx_comp_type,
            "count": int(len(idx_out)),
            "type": "SCALAR",
        }
        if "indices" in prim and accessor_uses[int(prim["indices"])] == 1:
            accessors[int(prim["indices"])] = new_idx_acc
        else:
            prim["indices"] = len(accessors)
            accessors.append(new_idx_acc)

        # Remap every attribute buffer via meshopt_remapVertexBuffer and emit fresh bufferViews
        for attr_name, raw_arr in dedup_raw.items():
            acc_idx, dtype, comp_count, _ = attr_meta[attr_name]
            row_bytes = int(raw_arr.shape[1])
            remapped = np.empty((unique_v_count, row_bytes), dtype=np.uint8)
            if row_bytes <= 256:
                lib.meshopt_remapVertexBuffer(
                    remapped.ctypes.data_as(ctypes.c_void_p),
                    raw_arr.ctypes.data_as(ctypes.c_void_p),
                    v_count,
                    row_bytes,
                    remap_ptr,
                )
            else:
                valid_mask = remap != np.uint32(0xFFFFFFFF)
                remapped[remap[valid_mask]] = raw_arr[valid_mask]

            bv_idx = len(buffer_views)
            buffer_views.append({"buffer": 0, "byteOffset": 0, "byteLength": int(remapped.nbytes), "target": 34962})
            bv_payloads.append(remapped.tobytes())

            acc = dict(accessors[acc_idx])
            if accessor_uses[acc_idx] > 1:
                attrs[attr_name] = len(accessors)
                accessors.append(acc)
            else:
                accessors[acc_idx] = acc
            acc["bufferView"] = bv_idx
            acc["byteOffset"] = 0
            acc["count"] = unique_v_count
            acc.pop("sparse", None)
            if attr_name == "POSITION" and dtype == np.dtype("<f4") and comp_count == 3 and unique_v_count > 0:
                pos_out = remapped.view(np.dtype("<f4")).reshape(unique_v_count, 3)
                acc["min"] = [float(x) for x in pos_out.min(axis=0)]
                acc["max"] = [float(x) for x in pos_out.max(axis=0)]
            else:
                acc.pop("min", None)
                acc.pop("max", None)

        total_new_faces += new_faces
        total_new_vertices += unique_v_count

    # Remove old replaced bufferViews that are no longer referenced by any accessor or image
    still_referenced: set[int] = set()
    for acc in accessors:
        if "bufferView" in acc:
            still_referenced.add(int(acc["bufferView"]))
    for img in gltf_json.get("images") or []:
        if "bufferView" in img:
            still_referenced.add(int(img["bufferView"]))

    keep_indices = [
        idx
        for idx in range(len(buffer_views))
        if (idx not in replaced_bv_indices) or (idx in still_referenced)
    ]
    old_to_new_bv = {old_idx: new_idx for new_idx, old_idx in enumerate(keep_indices)}

    new_buffer_views: list[dict[str, Any]] = []
    new_bin = bytearray()
    for old_idx in keep_indices:
        bv = dict(buffer_views[old_idx])
        payload = bv_payloads[old_idx]
        while len(new_bin) % 4 != 0:
            new_bin.append(0)
        bv["byteOffset"] = len(new_bin)
        bv["byteLength"] = len(payload)
        new_bin.extend(payload)
        new_buffer_views.append(bv)

    for acc in accessors:
        if "bufferView" in acc:
            acc["bufferView"] = old_to_new_bv[int(acc["bufferView"])]
    for img in gltf_json.get("images") or []:
        if "bufferView" in img:
            img["bufferView"] = old_to_new_bv[int(img["bufferView"])]

    gltf_json["bufferViews"] = new_buffer_views
    out_glb = _pack_glb(gltf_json, bytes(new_bin))

    stats = {
        "orig_faces": total_orig_faces,
        "new_faces": total_new_faces,
        "orig_vertices": total_orig_vertices,
        "new_vertices": total_new_vertices,
        "result_error": round(max_result_error, 6),
        "target_error": float(opts.target_error),
        "has_normals": any_normals,
        "has_tangents": any_tangents,
        "has_uvs": any_uvs,
        "lock_border": bool(opts.lock_border),
        "preserve_uv_seams": bool(opts.preserve_uv_seams),
        "limitation": "; ".join(prim_notes) if prim_notes else None,
    }
    return out_glb, stats
