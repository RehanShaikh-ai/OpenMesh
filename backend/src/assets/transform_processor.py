from __future__ import annotations

import copy
import math
import struct
from pathlib import Path
from typing import Any

import numpy as np

from src.assets.glb_validator import GLBValidationError, validate_glb_file
from src.assets.material_refiner import _pack_glb, _parse_glb


def _euler_xyz_to_matrix3(rx_deg: float, ry_deg: float, rz_deg: float) -> np.ndarray:
    """Build 3x3 rotation matrix matching Three.js Euler(rx, ry, rz, 'XYZ') intrinsic order (R = Rx @ Ry @ Rz)."""
    rx = math.radians(rx_deg)
    ry = math.radians(ry_deg)
    rz = math.radians(rz_deg)

    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)

    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    Rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return Rx @ Ry @ Rz


def _matrix3_to_euler_xyz_deg(R: np.ndarray) -> list[float]:
    """Decompose 3x3 rotation matrix into intrinsic XYZ Euler angles in degrees (matching Three.js)."""
    m13 = float(np.clip(R[0, 2], -1.0, 1.0))
    ry = math.asin(m13)
    if abs(m13) < 0.9999999:
        rx = math.atan2(-float(R[1, 2]), float(R[2, 2]))
        rz = math.atan2(-float(R[0, 1]), float(R[0, 0]))
    else:
        rx = math.atan2(float(R[2, 1]), float(R[1, 1]))
        rz = 0.0
    return [round(math.degrees(rx), 4), round(math.degrees(ry), 4), round(math.degrees(rz), 4)]


def _quat_to_matrix4(q: list[float]) -> np.ndarray:
    x, y, z, w = [float(v) for v in q]
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n < 1e-12:
        return np.eye(4, dtype=np.float64)
    x, y, z, w = x / n, y / n, z / n, w / n
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    M = np.eye(4, dtype=np.float64)
    M[0, 0] = 1.0 - 2.0 * (yy + zz)
    M[0, 1] = 2.0 * (xy - wz)
    M[0, 2] = 2.0 * (xz + wy)
    M[1, 0] = 2.0 * (xy + wz)
    M[1, 1] = 1.0 - 2.0 * (xx + zz)
    M[1, 2] = 2.0 * (yz - wx)
    M[2, 0] = 2.0 * (xz - wy)
    M[2, 1] = 2.0 * (yz + wx)
    M[2, 2] = 1.0 - 2.0 * (xx + yy)
    return M


def _node_local_matrix4(node: dict[str, Any]) -> np.ndarray:
    if "matrix" in node and len(node["matrix"]) == 16:
        # glTF matrix is column-major
        return np.array(node["matrix"], dtype=np.float64).reshape((4, 4), order="F")
    M = np.eye(4, dtype=np.float64)
    if "translation" in node and len(node["translation"]) == 3:
        M[:3, 3] = [float(v) for v in node["translation"]]
    if "rotation" in node and len(node["rotation"]) == 4:
        M = M @ _quat_to_matrix4(node["rotation"])
    if "scale" in node and len(node["scale"]) == 3:
        sx, sy, sz = [float(v) for v in node["scale"]]
        S = np.diag([sx, sy, sz, 1.0])
        M = M @ S
    return M


def _collect_mesh_world_matrices(gltf_json: dict[str, Any]) -> dict[int, list[tuple[int, np.ndarray]]]:
    """Return mapping mesh_idx -> list of (node_idx, world_matrix_4x4)."""
    nodes = gltf_json.get("nodes") or []
    scenes = gltf_json.get("scenes") or []
    root_indices: list[int] = []
    if scenes:
        sc_idx = int(gltf_json.get("scene", 0))
        if 0 <= sc_idx < len(scenes):
            root_indices = [int(i) for i in (scenes[sc_idx].get("nodes") or [])]
    if not root_indices and nodes:
        child_set = {int(c) for n in nodes for c in (n.get("children") or [])}
        root_indices = [i for i in range(len(nodes)) if i not in child_set]

    mesh_instances: dict[int, list[tuple[int, np.ndarray]]] = {}

    def _walk(node_idx: int, parent_mat: np.ndarray) -> None:
        if node_idx < 0 or node_idx >= len(nodes):
            return
        node = nodes[node_idx]
        world = parent_mat @ _node_local_matrix4(node)
        if "mesh" in node and node["mesh"] is not None:
            m_idx = int(node["mesh"])
            mesh_instances.setdefault(m_idx, []).append((node_idx, world))
        for c_idx in node.get("children") or []:
            _walk(int(c_idx), world)

    ident = np.eye(4, dtype=np.float64)
    for r_idx in root_indices:
        _walk(r_idx, ident)
    return mesh_instances


def _read_accessor_array(
    gltf_json: dict[str, Any],
    bin_chunk: bytes,
    acc_idx: int,
) -> tuple[np.ndarray, int, int, int]:
    """Return (array, bv_idx, byte_offset_in_bin, byte_stride) for tightly-packed or strided accessor."""
    acc = gltf_json["accessors"][acc_idx]
    bv_idx = int(acc["bufferView"])
    bv = gltf_json["bufferViews"][bv_idx]
    count = int(acc["count"])
    comp_type = int(acc["componentType"])
    acc_type = str(acc["type"])

    comp_map: dict[int, Any] = {
        5120: np.int8,
        5121: np.uint8,
        5122: np.int16,
        5123: np.uint16,
        5125: np.uint32,
        5126: np.float32,
    }
    count_map = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}
    dtype = np.dtype(comp_map[comp_type]).newbyteorder("<")
    n_comp = count_map[acc_type]
    elem_bytes = dtype.itemsize * n_comp

    bv_off = int(bv.get("byteOffset", 0))
    acc_off = int(acc.get("byteOffset", 0))
    start = bv_off + acc_off
    stride = int(bv.get("byteStride") or elem_bytes)

    if stride == elem_bytes:
        raw = bin_chunk[start : start + count * elem_bytes]
        arr = np.frombuffer(raw, dtype=dtype).reshape((count, n_comp) if n_comp > 1 else (count,))
        return arr.copy(), bv_idx, start, stride

    # Strided fallback
    out = np.empty((count, n_comp) if n_comp > 1 else (count,), dtype=dtype)
    for i in range(count):
        s = start + i * stride
        vals = np.frombuffer(bin_chunk[s : s + elem_bytes], dtype=dtype)
        out[i] = vals if n_comp > 1 else vals[0]
    return out, bv_idx, start, stride


def _extract_world_positions_and_faces(
    gltf_json: dict[str, Any],
    bin_chunk: bytes,
) -> tuple[np.ndarray, np.ndarray]:
    """Fast extraction of combined world-space positions (N, 3) and triangle indices (F, 3)."""
    meshes = gltf_json.get("meshes") or []
    mesh_instances = _collect_mesh_world_matrices(gltf_json)
    if not mesh_instances:
        # Fallback if scene has no nodes
        mesh_instances = {i: [(-1, np.eye(4, dtype=np.float64))] for i in range(len(meshes))}

    pos_chunks: list[np.ndarray] = []
    face_chunks: list[np.ndarray] = []
    vert_offset = 0

    for m_idx, instances in mesh_instances.items():
        if m_idx < 0 or m_idx >= len(meshes):
            continue
        mesh = meshes[m_idx]
        for _, world in instances:
            R3 = world[:3, :3]
            t3 = world[:3, 3]
            for prim in mesh.get("primitives") or []:
                if int(prim.get("mode", 4)) != 4:
                    continue
                attrs = prim.get("attributes") or {}
                if "POSITION" not in attrs:
                    continue
                pos, _, _, _ = _read_accessor_array(gltf_json, bin_chunk, int(attrs["POSITION"]))
                pos_w = (pos.astype(np.float64) @ R3.T) + t3
                pos_chunks.append(pos_w)

                if "indices" in prim and prim["indices"] is not None:
                    idx_arr, _, _, _ = _read_accessor_array(gltf_json, bin_chunk, int(prim["indices"]))
                    faces = idx_arr.reshape((-1, 3)).astype(np.int64) + vert_offset
                else:
                    n_v = len(pos_w)
                    faces = np.arange((n_v // 3) * 3, dtype=np.int64).reshape((-1, 3)) + vert_offset
                face_chunks.append(faces)
                vert_offset += len(pos_w)

    if not pos_chunks:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int64)
    return np.vstack(pos_chunks), np.vstack(face_chunks)


def get_glb_dimensions(glb_path: Path) -> dict[str, Any]:
    """Return world-space bounding box min, max, center, and [width, height, depth] dimensions."""
    gltf_json, bin_chunk = _parse_glb(glb_path.read_bytes())
    verts, _ = _extract_world_positions_and_faces(gltf_json, bin_chunk)
    if len(verts) == 0:
        return {
            "min": [0.0, 0.0, 0.0],
            "max": [0.0, 0.0, 0.0],
            "center": [0.0, 0.0, 0.0],
            "dimensions": [0.0, 0.0, 0.0],
            "vertex_count": 0,
        }
    vmin = np.min(verts, axis=0)
    vmax = np.max(verts, axis=0)
    center = 0.5 * (vmin + vmax)
    ext = vmax - vmin
    return {
        "min": [round(float(x), 6) for x in vmin],
        "max": [round(float(x), 6) for x in vmax],
        "center": [round(float(x), 6) for x in center],
        "dimensions": [round(float(x), 6) for x in ext],
        "vertex_count": int(len(verts)),
    }


def _rotation_between_vectors(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Compute shortest-arc 3x3 rotation matrix aligning unit vector `src` to `dst`."""
    a = src / max(1e-12, float(np.linalg.norm(src)))
    b = dst / max(1e-12, float(np.linalg.norm(dst)))
    v = np.cross(a, b)
    c = float(np.dot(a, b))
    if c > 0.9999999:
        return np.eye(3, dtype=np.float64)
    if c < -0.9999999:
        # 180-degree flip around X (or Z if parallel to X)
        ortho = np.array([1.0, 0.0, 0.0], dtype=np.float64) if abs(a[0]) < 0.9 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
        axis = np.cross(a, ortho)
        axis /= np.linalg.norm(axis)
        K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]], dtype=np.float64)
        return np.eye(3, dtype=np.float64) + 2.0 * (K @ K)
    vx = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + vx + (vx @ vx) * (1.0 / (1.0 + c))


def detect_upright_orientation(
    glb_path: Path,
    *,
    pivot_mode: str = "bottom_center",
    normalize_scale: bool = False,
) -> dict[str, Any]:
    """Detect whether an asset's tilt comes from baked geometry orientation and compute upright correction."""
    if not glb_path.exists():
        raise FileNotFoundError(f"GLB does not exist: {glb_path}")

    gltf_json, bin_chunk = _parse_glb(glb_path.read_bytes())
    verts, faces = _extract_world_positions_and_faces(gltf_json, bin_chunk)
    if len(verts) == 0 or len(faces) == 0:
        raise GLBValidationError("GLB has no triangle geometry for orientation analysis.")

    raw_min = np.min(verts, axis=0)
    raw_max = np.max(verts, axis=0)
    raw_ext = raw_max - raw_min

    # Subsample faces deterministically for fast (<0.25s) analysis even on 1M-face GLBs
    total_faces = len(faces)
    step = max(1, total_faces // 60_000)
    sub_faces = faces[::step]

    v0 = verts[sub_faces[:, 0]]
    v1 = verts[sub_faces[:, 1]]
    v2 = verts[sub_faces[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    norms = np.linalg.norm(cross, axis=1)
    valid = norms > 1e-10
    n = cross[valid] / norms[valid, None]
    areas = 0.5 * norms[valid]

    if len(n) == 0:
        u = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    else:
        # 250 Fibonacci sphere directions to locate dominant planar/wall up-axis
        n_dirs = 250
        idx = np.arange(n_dirs, dtype=np.float64) + 0.5
        phi = np.arccos(1.0 - 2.0 * idx / n_dirs)
        theta = np.pi * (1.0 + math.sqrt(5.0)) * idx
        dirs = np.stack([np.cos(theta) * np.sin(phi), np.cos(phi), np.sin(theta) * np.sin(phi)], axis=-1)

        abs_dots = np.abs(n @ dirs.T)
        horiz_score = (areas[:, None] * np.exp(-((1.0 - abs_dots) / 0.04) ** 2)).sum(axis=0)
        vert_score = (areas[:, None] * np.exp(-(abs_dots / 0.08) ** 2)).sum(axis=0)
        up_prior = 0.55 + 0.45 * np.abs(dirs[:, 1])
        scores = (horiz_score + 0.65 * vert_score) * up_prior
        cand = dirs[int(np.argmax(scores))].copy()
        if cand[1] < 0:
            cand = -cand

        # Iteratively refine up-vector using horizontal surfaces + vertical wall orthogonality
        u = cand
        for _ in range(6):
            d = n @ u
            h_mask = np.abs(d) > 0.90
            if np.any(h_mask):
                signed_n = n[h_mask] * np.sign(d[h_mask])[:, None]
                w = areas[h_mask] * np.exp(-((1.0 - np.abs(d[h_mask])) / 0.03) ** 2)
                u_h = (signed_n * w[:, None]).sum(axis=0)
                nh = float(np.linalg.norm(u_h))
                u_h = (u_h / nh) if nh > 1e-8 else u
            else:
                u_h = u

            v_mask = np.abs(d) < 0.18
            if int(np.sum(v_mask)) > 50:
                vw = areas[v_mask] * np.exp(-(d[v_mask] / 0.06) ** 2)
                vn = n[v_mask]
                M = (vn * vw[:, None]).T @ vn
                _, eigvecs = np.linalg.eigh(M)
                u_v = eigvecs[:, 0]
                if float(np.dot(u_v, u)) < 0.0:
                    u_v = -u_v
                u = 0.65 * u_h + 0.35 * u_v
            else:
                u = u_h
            u /= max(1e-12, float(np.linalg.norm(u)))

        if u[1] < 0.0:
            u = -u

    tilt_deg = float(math.degrees(math.acos(float(np.clip(u[1], -1.0, 1.0)))))

    # If tilt is negligible (< 0.8 deg), snap to identity rotation
    if tilt_deg < 0.8:
        R_align = np.eye(3, dtype=np.float64)
        rot_deg = [0.0, 0.0, 0.0]
        origin_source = "camera"
        diagnosis = f"Geometry is upright ({tilt_deg:.1f}° from +Y). Any perceived tilt is camera perspective."
    else:
        R_align = _rotation_between_vectors(u, np.array([0.0, 1.0, 0.0], dtype=np.float64))
        rot_deg = _matrix3_to_euler_xyz_deg(R_align)
        origin_source = "geometry"
        diagnosis = (
            f"Tilted {tilt_deg:.1f}° in mesh geometry (detected up=[{u[0]:.3f}, {u[1]:.3f}, {u[2]:.3f}]). "
            f"Auto-upright aligns geometry to +Y up."
        )

    # Compute pivot in raw space and post-rotation bounds
    raw_center = 0.5 * (raw_min + raw_max)
    if pivot_mode == "center":
        pivot_pt = raw_center
    elif pivot_mode == "origin":
        pivot_pt = np.zeros(3, dtype=np.float64)
    else:
        pivot_mode = "bottom_center"
        pivot_pt = np.array([raw_center[0], raw_min[1], raw_center[2]], dtype=np.float64)

    # Rotate vertices (or subsample? exact bounds over all verts is fast: matrix mul on Nx3 takes ~5ms for 670k verts)
    rot_verts = (verts - pivot_pt) @ R_align.T
    al_min = np.min(rot_verts, axis=0)
    al_max = np.max(rot_verts, axis=0)
    al_ext = al_max - al_min

    scale_val = 1.0
    if normalize_scale:
        max_dim = float(np.max(al_ext))
        if max_dim > 1e-6:
            scale_val = round(1.0 / max_dim, 6)

    # Snap-to-ground + X/Z center after rotation & scale
    scaled_min = al_min * scale_val
    scaled_max = al_max * scale_val
    scaled_center = 0.5 * (scaled_min + scaled_max)
    translation = [
        round(float(-scaled_center[0]), 6),
        round(float(-scaled_min[1]), 6),
        round(float(-scaled_center[2]), 6),
    ]

    return {
        "origin_source": origin_source,
        "tilt_deg": round(tilt_deg, 2),
        "detected_up": [round(float(x), 5) for x in u],
        "diagnosis": diagnosis,
        "pivot_mode": pivot_mode,
        "rotation_deg": rot_deg,
        "translation": translation,
        "scale": [scale_val, scale_val, scale_val],
        "uniform_scale": True,
        "raw_dimensions": [round(float(x), 6) for x in raw_ext],
        "aligned_dimensions": [round(float(x * scale_val), 6) for x in al_ext],
    }


def _compute_user_affine_matrix4(
    transform: dict[str, Any],
    raw_min: np.ndarray,
    raw_max: np.ndarray,
) -> np.ndarray:
    """Compute exact 4x4 affine matrix matching Viewport3D userTransformGroup + pivotOffsetGroup."""
    pivot_mode = str(transform.get("pivot_mode") or "bottom_center")
    rot = [float(x) for x in (transform.get("rotation_deg") or [0.0, 0.0, 0.0])[:3]]
    trans = [float(x) for x in (transform.get("translation") or [0.0, 0.0, 0.0])[:3]]
    scale = [float(x) for x in (transform.get("scale") or [1.0, 1.0, 1.0])[:3]]

    raw_center = 0.5 * (raw_min + raw_max)
    if pivot_mode == "center":
        pivot = raw_center
    elif pivot_mode == "origin":
        pivot = np.zeros(3, dtype=np.float64)
    else:
        pivot = np.array([raw_center[0], raw_min[1], raw_center[2]], dtype=np.float64)

    T_neg_pivot = np.eye(4, dtype=np.float64)
    T_neg_pivot[:3, 3] = -pivot

    S = np.diag([scale[0], scale[1], scale[2], 1.0])
    R = np.eye(4, dtype=np.float64)
    R[:3, :3] = _euler_xyz_to_matrix3(rot[0], rot[1], rot[2])

    T_user = np.eye(4, dtype=np.float64)
    T_user[:3, 3] = np.array(trans, dtype=np.float64)

    return T_user @ R @ S @ T_neg_pivot


def _is_identity_transform(transform: dict[str, Any]) -> bool:
    rot = [float(x) for x in (transform.get("rotation_deg") or [0.0, 0.0, 0.0])[:3]]
    trans = [float(x) for x in (transform.get("translation") or [0.0, 0.0, 0.0])[:3]]
    scale = [float(x) for x in (transform.get("scale") or [1.0, 1.0, 1.0])[:3]]
    pivot_mode = str(transform.get("pivot_mode") or "bottom_center")
    # If pivot_mode is bottom_center, even zero user TRS still shifts raw_min_y to 0!
    return (
        pivot_mode == "origin"
        and all(abs(v) < 1e-6 for v in rot)
        and all(abs(v) < 1e-6 for v in trans)
        and all(abs(v - 1.0) < 1e-6 for v in scale)
    )


def apply_transform_to_glb(
    input_path: Path,
    output_path: Path,
    transform: dict[str, Any],
) -> dict[str, Any]:
    """Losslessly bake transform (rotation, scale, translation, pivot) into GLB vertex buffers without altering UVs/textures/extensions."""
    if not input_path.exists():
        raise FileNotFoundError(f"Input GLB does not exist: {input_path}")

    raw_bytes = input_path.read_bytes()
    gltf_json, bin_chunk = _parse_glb(raw_bytes)
    gltf_json = copy.deepcopy(gltf_json)

    verts, _ = _extract_world_positions_and_faces(gltf_json, bin_chunk)
    if len(verts) == 0:
        raise GLBValidationError("GLB contains no vertex positions.")

    raw_min = np.min(verts, axis=0)
    raw_max = np.max(verts, axis=0)
    M_user = _compute_user_affine_matrix4(transform, raw_min, raw_max)

    mesh_instances = _collect_mesh_world_matrices(gltf_json)
    meshes = gltf_json.get("meshes") or []
    nodes = gltf_json.get("nodes") or []
    accessors = gltf_json.get("accessors") or []
    bvs = gltf_json.get("bufferViews") or []

    # Prepare mutable copy of binary buffer chunks per bufferView
    bv_payloads: list[bytearray] = []
    for bv in bvs:
        off = int(bv.get("byteOffset", 0))
        ln = int(bv.get("byteLength", 0))
        bv_payloads.append(bytearray(bin_chunk[off : off + ln]))

    # Track updated accessors so shared accessors aren't double-transformed
    transformed_pos_acc: set[int] = set()
    transformed_norm_acc: set[int] = set()
    transformed_tan_acc: set[int] = set()
    flipped_idx_acc: set[int] = set()

    def _write_back_accessor(acc_idx: int, data: np.ndarray) -> None:
        acc = accessors[acc_idx]
        bv_idx = int(acc["bufferView"])
        bv = bvs[bv_idx]
        acc_off = int(acc.get("byteOffset", 0))
        raw_out = data.astype(np.dtype(data.dtype).newbyteorder("<"), copy=False).tobytes()
        stride = int(bv.get("byteStride") or 0)
        elem_bytes = data.shape[1] * data.dtype.itemsize if data.ndim > 1 else data.dtype.itemsize
        buf = bv_payloads[bv_idx]
        if stride == 0 or stride == elem_bytes:
            buf[acc_off : acc_off + len(raw_out)] = raw_out
        else:
            for i in range(len(data)):
                s = acc_off + i * stride
                buf[s : s + elem_bytes] = data[i].tobytes()

    for m_idx, instances in mesh_instances.items():
        if m_idx < 0 or m_idx >= len(meshes):
            continue
        # Bake first node's world matrix * user matrix into vertex buffers, reset node TRS
        _, node_world = instances[0]
        M_total = M_user @ node_world
        M3 = M_total[:3, :3]
        t3 = M_total[:3, 3]
        det3 = float(np.linalg.det(M3))
        try:
            N3 = np.linalg.inv(M3).T
        except np.linalg.LinAlgError:
            N3 = np.eye(3, dtype=np.float64)

        mesh = meshes[m_idx]
        for prim in mesh.get("primitives") or []:
            attrs = prim.get("attributes") or {}

            if "POSITION" in attrs:
                acc_i = int(attrs["POSITION"])
                if acc_i not in transformed_pos_acc:
                    pos, _, _, _ = _read_accessor_array(gltf_json, bin_chunk, acc_i)
                    pos_new = ((pos.astype(np.float64) @ M3.T) + t3).astype(np.float32)
                    _write_back_accessor(acc_i, pos_new)
                    accessors[acc_i]["min"] = [float(x) for x in np.min(pos_new, axis=0)]
                    accessors[acc_i]["max"] = [float(x) for x in np.max(pos_new, axis=0)]
                    transformed_pos_acc.add(acc_i)

            if "NORMAL" in attrs:
                acc_i = int(attrs["NORMAL"])
                if acc_i not in transformed_norm_acc:
                    nrm, _, _, _ = _read_accessor_array(gltf_json, bin_chunk, acc_i)
                    nrm_t = nrm.astype(np.float64) @ N3.T
                    lens = np.linalg.norm(nrm_t, axis=1, keepdims=True)
                    lens = np.where(lens > 1e-8, lens, 1.0)
                    nrm_new = (nrm_t / lens).astype(np.float32)
                    _write_back_accessor(acc_i, nrm_new)
                    transformed_norm_acc.add(acc_i)

            if "TANGENT" in attrs:
                acc_i = int(attrs["TANGENT"])
                if acc_i not in transformed_tan_acc:
                    tan, _, _, _ = _read_accessor_array(gltf_json, bin_chunk, acc_i)
                    tan_xyz = tan[:, :3].astype(np.float64) @ M3.T
                    lens = np.linalg.norm(tan_xyz, axis=1, keepdims=True)
                    lens = np.where(lens > 1e-8, lens, 1.0)
                    tan_new = tan.astype(np.float32).copy()
                    tan_new[:, :3] = (tan_xyz / lens).astype(np.float32)
                    if det3 < 0.0:
                        tan_new[:, 3] = -tan_new[:, 3]
                    _write_back_accessor(acc_i, tan_new)
                    transformed_tan_acc.add(acc_i)

            if det3 < 0.0 and "indices" in prim and prim["indices"] is not None:
                acc_i = int(prim["indices"])
                if acc_i not in flipped_idx_acc:
                    idx_arr, _, _, _ = _read_accessor_array(gltf_json, bin_chunk, acc_i)
                    tri = idx_arr.reshape((-1, 3)).copy()
                    tri[:, [1, 2]] = tri[:, [2, 1]]
                    _write_back_accessor(acc_i, tri.reshape(-1))
                    flipped_idx_acc.add(acc_i)

        # Reset node TRS on all instances of this mesh (baked into geometry)
        for node_idx, _ in instances:
            if 0 <= node_idx < len(nodes):
                for key in ("matrix", "translation", "rotation", "scale"):
                    nodes[node_idx].pop(key, None)

    # Repack binary buffer cleanly on 4-byte boundaries
    new_bin = bytearray()
    for idx, bv in enumerate(bvs):
        payload = bytes(bv_payloads[idx])
        while len(new_bin) % 4 != 0:
            new_bin.append(0)
        bv["byteOffset"] = len(new_bin)
        bv["byteLength"] = len(payload)
        new_bin.extend(payload)

    packed = _pack_glb(gltf_json, bytes(new_bin))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(packed)

    report = validate_glb_file(output_path, require_textures=False)
    dims = get_glb_dimensions(output_path)
    return {
        "path": str(output_path),
        "size_bytes": report.file_size_bytes,
        "face_count": report.face_count,
        "vertex_count": report.vertex_count,
        "has_uvs": report.has_uvs,
        "pbr_maps": report.pbr_maps,
        "dimensions": dims["dimensions"],
        "min": dims["min"],
        "max": dims["max"],
    }
