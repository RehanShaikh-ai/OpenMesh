from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import trimesh
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


def load_combined_trimesh(glb_path: Path) -> trimesh.Trimesh:
    """Load a GLB (scene or single mesh) and combine all triangle meshes without modifying UVs."""
    loaded = trimesh.load(str(glb_path), force="scene", process=False)
    meshes: list[trimesh.Trimesh] = []
    if isinstance(loaded, trimesh.Scene):
        for node in loaded.graph.nodes_geometry:
            transform, name = loaded.graph[node]
            geom = loaded.geometry[name]
            if isinstance(geom, trimesh.Trimesh) and len(geom.faces) > 0 and len(geom.vertices) > 0:
                if not np.array_equal(transform, np.eye(4)):
                    geom = geom.copy().apply_transform(transform)
                meshes.append(geom)
    elif isinstance(loaded, trimesh.Trimesh) and len(loaded.faces) > 0:
        meshes.append(loaded)

    if not meshes:
        raise ValueError(f"GLB contains no valid triangle geometry: {glb_path}")
    if len(meshes) == 1:
        return meshes[0]

    # Concatenate preserving vertex/face layout (do not weld across sub-meshes)
    verts_list: list[np.ndarray] = []
    faces_list: list[np.ndarray] = []
    uvs_list: list[np.ndarray] = []
    has_all_uvs = True
    v_offset = 0
    for m in meshes:
        v = np.asarray(m.vertices, dtype=np.float64)
        f = np.asarray(m.faces, dtype=np.int64)
        verts_list.append(v)
        faces_list.append(f + v_offset)
        v_offset += len(v)
        uv = getattr(m.visual, "uv", None)
        if uv is not None and len(uv) == len(v):
            uvs_list.append(np.asarray(uv, dtype=np.float64))
        else:
            has_all_uvs = False

    combined_v = np.vstack(verts_list)
    combined_f = np.vstack(faces_list)
    if has_all_uvs and uvs_list:
        vis = trimesh.visual.TextureVisuals(uv=np.vstack(uvs_list))
        return trimesh.Trimesh(vertices=combined_v, faces=combined_f, visual=vis, process=False)
    return trimesh.Trimesh(vertices=combined_v, faces=combined_f, process=False)


def weld_spatial_mesh(vertices: np.ndarray, faces: np.ndarray, tol_ratio: float = 1e-6) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Spatially weld coincident vertices (e.g., UV seam or crease-split duplicates) for topological/dihedral analysis.
    Returns (welded_vertices, welded_faces, orig_to_welded_index)."""
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    if len(v) == 0 or len(f) == 0:
        return v, f, np.arange(len(v), dtype=np.int64)

    bbox = v.max(axis=0) - v.min(axis=0)
    diag = float(np.linalg.norm(bbox))
    step = max(diag * tol_ratio, 1e-9)
    quant = np.round(v / step).astype(np.int64)
    _, unique_idx, inv_idx = np.unique(quant, axis=0, return_index=True, return_inverse=True)

    # Preserve deterministic vertex order by averaging coincident positions
    welded_v = np.zeros((len(unique_idx), 3), dtype=np.float64)
    counts = np.bincount(inv_idx, minlength=len(unique_idx)).astype(np.float64)[:, None]
    np.add.at(welded_v, inv_idx, v)
    welded_v /= np.maximum(counts, 1.0)

    welded_f = inv_idx[f]
    valid = (welded_f[:, 0] != welded_f[:, 1]) & (welded_f[:, 1] != welded_f[:, 2]) & (welded_f[:, 0] != welded_f[:, 2])
    welded_f = welded_f[valid]
    return welded_v, welded_f, inv_idx


def _compute_uv_utilization(uv: np.ndarray | None, faces: np.ndarray, grid_res: int = 512) -> tuple[float, float]:
    """Estimate UV atlas utilization (%) in [0, 1]^2 and out-of-bounds UV ratio using a fast vectorized rasterizer."""
    if uv is None or len(uv) == 0 or len(faces) == 0:
        return 0.0, 0.0

    uv_arr = np.asarray(uv, dtype=np.float64)
    oob = float(np.mean((uv_arr[:, 0] < -1e-4) | (uv_arr[:, 0] > 1.0 + 1e-4) | (uv_arr[:, 1] < -1e-4) | (uv_arr[:, 1] > 1.0 + 1e-4)))

    # Clamp to [0, 1] grid coordinates
    px = np.clip(uv_arr[:, 0], 0.0, 1.0) * (grid_res - 1)
    py = np.clip(uv_arr[:, 1], 0.0, 1.0) * (grid_res - 1)
    tri_x = px[faces]  # (F, 3)
    tri_y = py[faces]  # (F, 3)

    # Filter non-zero area UV triangles
    area2 = np.abs((tri_x[:, 1] - tri_x[:, 0]) * (tri_y[:, 2] - tri_y[:, 0]) - (tri_x[:, 2] - tri_x[:, 0]) * (tri_y[:, 1] - tri_y[:, 0]))
    nonzero = area2 > 1e-6
    if not np.any(nonzero):
        return 0.0, round(oob, 6)

    tri_x = tri_x[nonzero]
    tri_y = tri_y[nonzero]

    occ = np.zeros((grid_res, grid_res), dtype=bool)
    min_x = np.floor(tri_x.min(axis=1)).astype(np.int32)
    max_x = np.ceil(tri_x.max(axis=1)).astype(np.int32)
    min_y = np.floor(tri_y.min(axis=1)).astype(np.int32)
    max_y = np.ceil(tri_y.max(axis=1)).astype(np.int32)

    span = np.maximum(max_x - min_x, max_y - min_y)

    # Fast path: sub-texel / tiny triangles mark their centroid texel
    small = span <= 2
    if np.any(small):
        cx = np.clip(np.round(tri_x[small].mean(axis=1)).astype(np.int32), 0, grid_res - 1)
        cy = np.clip(np.round(tri_y[small].mean(axis=1)).astype(np.int32), 0, grid_res - 1)
        occ[cy, cx] = True

    # Exact scanline barycentric fill for larger triangles
    large_idx = np.flatnonzero(~small)
    for idx in large_idx:
        x0, x1 = max(0, int(min_x[idx])), min(grid_res - 1, int(max_x[idx]))
        y0, y1 = max(0, int(min_y[idx])), min(grid_res - 1, int(max_y[idx]))
        if x1 < x0 or y1 < y0:
            continue
        ax, ay = tri_x[idx, 0], tri_y[idx, 0]
        bx, by = tri_x[idx, 1], tri_y[idx, 1]
        cx_, cy_ = tri_x[idx, 2], tri_y[idx, 2]
        gx, gy = np.meshgrid(np.arange(x0, x1 + 1, dtype=np.float64), np.arange(y0, y1 + 1, dtype=np.float64))
        w0 = (bx - ax) * (gy - ay) - (by - ay) * (gx - ax)
        w1 = (cx_ - bx) * (gy - by) - (cy_ - by) * (gx - bx)
        w2 = (ax - cx_) * (gy - cy_) - (ay - cy_) * (gx - cx_)
        inside = ((w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)) | ((w0 <= 1e-6) & (w1 <= 1e-6) & (w2 <= 1e-6))
        occ[y0 : y1 + 1, x0 : x1 + 1] |= inside

    util_pct = float(occ.mean() * 100.0)
    return round(util_pct, 2), round(oob, 6)


def compute_mesh_quality_metrics(glb_path: Path, *, include_uv: bool = True) -> dict[str, Any]:
    """Compute quantitative hard-surface geometry, topology, and UV quality metrics for a GLB file."""
    mesh = load_combined_trimesh(glb_path)
    orig_v = np.asarray(mesh.vertices, dtype=np.float64)
    orig_f = np.asarray(mesh.faces, dtype=np.int64)

    welded_v, welded_f, _ = weld_spatial_mesh(orig_v, orig_f)
    bbox = welded_v.max(axis=0) - welded_v.min(axis=0)
    diag = float(np.linalg.norm(bbox))
    diag_safe = max(diag, 1e-9)

    # Triangle geometry & aspect quality on welded mesh
    v0 = welded_v[welded_f[:, 0]]
    v1 = welded_v[welded_f[:, 1]]
    v2 = welded_v[welded_f[:, 2]]
    e0 = v1 - v0
    e1 = v2 - v1
    e2 = v0 - v2
    cross = np.cross(e0, v2 - v0)
    double_area = np.linalg.norm(cross, axis=1)
    areas = 0.5 * double_area
    degenerate_faces = len(orig_f) - len(welded_f) + int(np.sum(areas <= 1e-12 * diag_safe**2))

    len2_sum = np.sum(e0 * e0, axis=1) + np.sum(e1 * e1, axis=1) + np.sum(e2 * e2, axis=1)
    aspect_quality = (4.0 * np.sqrt(3.0) * areas) / np.maximum(len2_sum, 1e-18)
    mean_aspect_quality = float(np.mean(np.clip(aspect_quality, 0.0, 1.0))) if len(aspect_quality) else 0.0

    # Face normals (normalized)
    norms = cross / np.maximum(double_area[:, None], 1e-18)

    # Undirected unique edge incidence
    edge_pairs = np.vstack(
        [
            welded_f[:, [0, 1]],
            welded_f[:, [1, 2]],
            welded_f[:, [2, 0]],
        ]
    )
    edge_sorted = np.ascontiguousarray(np.sort(edge_pairs, axis=1), dtype=np.int64)
    face_ids = np.tile(np.arange(len(welded_f), dtype=np.int64), 3)

    # Group by unique edge
    edge_view = edge_sorted.view([("a", np.int64), ("b", np.int64)]).ravel()
    order = np.argsort(edge_view)
    sorted_edges = edge_sorted[order]
    sorted_faces = face_ids[order]

    diff_mask = np.empty(len(sorted_edges), dtype=bool)
    diff_mask[:1] = True
    diff_mask[1:] = np.any(sorted_edges[1:] != sorted_edges[:-1], axis=1)
    group_starts = np.flatnonzero(diff_mask)
    group_counts = np.diff(np.append(group_starts, len(sorted_edges)))

    total_unique_edges = int(len(group_counts))
    boundary_edges = int(np.sum(group_counts == 1))
    interior_mask = group_counts == 2
    interior_edges = int(np.sum(interior_mask))
    non_manifold_edges = int(np.sum(group_counts > 2))
    manifold_edge_ratio = float(interior_edges / max(1, total_unique_edges))
    watertight = bool(total_unique_edges > 0 and boundary_edges == 0 and non_manifold_edges == 0)
    boundary_pairs = sorted_edges[group_starts[group_counts == 1]]
    boundary_length = float(np.linalg.norm(welded_v[boundary_pairs[:, 0]] - welded_v[boundary_pairs[:, 1]], axis=1).sum())
    boundary_ratio = boundary_edges / max(1, total_unique_edges)
    boundary_length_ratio = boundary_length / diag_safe
    boundary_components = 0
    if boundary_edges:
        boundary_vertices, boundary_indices = np.unique(boundary_pairs, return_inverse=True)
        a, b = boundary_indices.reshape(-1, 2).T
        graph = coo_matrix((np.ones(len(a), dtype=bool), (a, b)), shape=(len(boundary_vertices),) * 2)
        boundary_components = connected_components(graph.tocsr(), directed=False, return_labels=False)

    # Connect consecutive incident faces, including all faces at a non-manifold edge.
    adjacent = ~diff_mask[1:]
    a, b = sorted_faces[:-1][adjacent], sorted_faces[1:][adjacent]
    graph = coo_matrix((np.ones(len(a), dtype=bool), (a, b)), shape=(len(welded_f),) * 2)
    component_count, labels = connected_components(graph.tocsr(), directed=False)
    component_faces = np.bincount(labels)
    interior_starts = group_starts[interior_mask]
    forward = edge_pairs[order, 0] < edge_pairs[order, 1]
    inconsistent_edges = int(np.count_nonzero(forward[interior_starts] == forward[interior_starts + 1]))

    # Dihedral angles on interior 2-face edges
    sharp_edge_ratio_30deg = 0.0
    dihedral_p50_deg = 0.0
    dihedral_p90_deg = 0.0
    dihedral_p95_deg = 0.0
    planar_patch_normal_std_deg = 0.0

    if interior_edges > 0:
        int_starts = group_starts[interior_mask]
        fa = sorted_faces[int_starts]
        fb = sorted_faces[int_starts + 1]
        dots = np.clip(np.sum(norms[fa] * norms[fb], axis=1), -1.0, 1.0)
        angles_deg = np.degrees(np.arccos(dots))
        sharp_edge_ratio_30deg = float(np.mean(angles_deg >= 30.0))
        dihedral_p50_deg = float(np.percentile(angles_deg, 50))
        dihedral_p90_deg = float(np.percentile(angles_deg, 90))
        dihedral_p95_deg = float(np.percentile(angles_deg, 95))

        flat_angles = angles_deg[angles_deg < 12.0]
        if len(flat_angles) > 0:
            planar_patch_normal_std_deg = float(np.sqrt(np.mean(flat_angles ** 2)))

    uv_metrics = {}
    if include_uv:
        uv = getattr(mesh.visual, "uv", None)
        uv_util_pct, uv_oob_ratio = _compute_uv_utilization(uv, orig_f)
        uv_metrics = {"uv_utilization_pct": uv_util_pct, "uv_out_of_bounds_ratio": uv_oob_ratio}
    uv_seam_overhead_pct = float(((len(orig_v) - len(welded_v)) / max(1, len(welded_v))) * 100.0)

    return {
        "face_count": int(len(orig_f)),
        "vertex_count": int(len(orig_v)),
        "welded_vertex_count": int(len(welded_v)),
        "bounding_box_diagonal": round(diag, 6),
        "watertight": watertight,
        "manifold_edge_ratio": round(manifold_edge_ratio, 5),
        "boundary_edges": boundary_edges,
        "boundary_components": int(boundary_components),
        "boundary_edge_ratio": round(boundary_ratio, 6),
        "boundary_length_to_diagonal": round(boundary_length_ratio, 6),
        "severely_perforated": bool(
            boundary_edges >= 24 and (
                (boundary_ratio >= 0.02 and boundary_components >= 8)
                or (boundary_length_ratio >= 2 and boundary_components >= 24)
            )
        ),
        "connected_components": int(component_count),
        "largest_component_faces": int(component_faces.max(initial=0)),
        "non_manifold_edges": non_manifold_edges,
        "inconsistent_winding_edges": inconsistent_edges,
        "winding_consistent": inconsistent_edges == 0,
        "degenerate_faces": degenerate_faces,
        "mean_triangle_aspect_quality": round(mean_aspect_quality, 4),
        "sharp_edge_ratio_30deg": round(sharp_edge_ratio_30deg, 5),
        "dihedral_p50_deg": round(dihedral_p50_deg, 3),
        "dihedral_p90_deg": round(dihedral_p90_deg, 3),
        "dihedral_p95_deg": round(dihedral_p95_deg, 3),
        "planar_patch_normal_std_deg": round(planar_patch_normal_std_deg, 4),
        **uv_metrics,
        "uv_seam_vertex_overhead_pct": round(uv_seam_overhead_pct, 2),
    }


def topology_regression(before: dict[str, Any], after: dict[str, Any]) -> str | None:
    """Identify new openings while allowing existing open surfaces and material seams."""
    if before["boundary_edges"] == 0 and after["boundary_edges"] > 0:
        return "opened a mesh that previously had no open boundaries"
    if after["connected_components"] < before["connected_components"]:
        return "removed or merged separate mesh components"
    if before["watertight"] and not after["watertight"]:
        return "made a watertight mesh non-manifold"
    if before["boundary_edges"] == 0 and after["non_manifold_edges"] > max(
        before["non_manifold_edges"] + 16, before["non_manifold_edges"] * 2,
    ):
        return "substantially increased non-manifold edges"
    if not before["severely_perforated"] and after["severely_perforated"]:
        return "introduced widespread open boundaries"
    if after["boundary_length_to_diagonal"] > before["boundary_length_to_diagonal"] * 1.15 + 0.01:
        return "increased the total length of open boundaries"
    if after["degenerate_faces"] > before["degenerate_faces"] + 5:
        return "increased the number of degenerate triangles"
    if before["winding_consistent"] and not after["winding_consistent"]:
        return "introduced inconsistent face winding"
    return None


def _point_to_mesh_distances(points: np.ndarray, mesh: trimesh.Trimesh, k_cand: int = 8) -> np.ndarray:
    """Compute point-to-triangle distances using a cKDTree over triangle centroids (exact for nearest faces, no rtree needed)."""
    v = np.asarray(mesh.vertices, dtype=np.float64)
    f = np.asarray(mesh.faces, dtype=np.int64)
    tris = v[f]  # (F, 3, 3)
    centroids = tris.mean(axis=1)
    tree = cKDTree(centroids)
    k = min(k_cand, len(centroids))
    _, cand_idx = tree.query(points, k=k)
    if k == 1:
        cand_idx = cand_idx[:, None]

    # Exact point-to-triangle distance across k candidates in vectorized NumPy
    a = tris[cand_idx, 0]  # (P, k, 3)
    b = tris[cand_idx, 1]
    c = tris[cand_idx, 2]
    p = points[:, None, :]

    ab = b - a
    ac = c - a
    ap = p - a

    d1 = np.sum(ab * ap, axis=-1)
    d2 = np.sum(ac * ap, axis=-1)
    d3 = np.sum(ab * (p - b), axis=-1)
    d4 = np.sum(ac * (p - b), axis=-1)
    d5 = np.sum(ab * (p - c), axis=-1)
    d6 = np.sum(ac * (p - c), axis=-1)

    # Fallback barycentric projection + edge clamping via trimesh.triangles.closest_point on flattened pairs
    # Flattened P*k is fast for P<=20000, k=8 (~160k)
    p_flat = np.broadcast_to(p, a.shape).reshape(-1, 3)
    tris_flat = tris[cand_idx].reshape(-1, 3, 3)
    closest = trimesh.triangles.closest_point(tris_flat, p_flat).reshape(len(points), k, 3)
    d2_all = np.sum((closest - p) ** 2, axis=-1)
    return np.sqrt(np.min(d2_all, axis=1))


def compare_glb_metrics(
    before_path: Path,
    after_path: Path,
    *,
    sample_count: int = 8_000,
) -> dict[str, Any]:
    """Compare two GLBs quantitatively: before/after metrics, geometric deltas, and symmetric surface deviation."""
    before_metrics = compute_mesh_quality_metrics(before_path)
    after_metrics = compute_mesh_quality_metrics(after_path)

    m_before = load_combined_trimesh(before_path)
    m_after = load_combined_trimesh(after_path)

    v_a = np.asarray(m_before.vertices, dtype=np.float64)
    f_a = np.asarray(m_before.faces, dtype=np.int64)
    v_b = np.asarray(m_after.vertices, dtype=np.float64)
    f_b = np.asarray(m_after.faces, dtype=np.int64)
    diag = max(float(before_metrics["bounding_box_diagonal"]), 1e-9)

    if len(v_a) == len(v_b) and len(f_a) == len(f_b) and np.array_equal(f_a, f_b):
        # Exact vertex-wise displacement when topology is identical (zero sampling noise)
        sym_dists = np.linalg.norm(v_b - v_a, axis=1)
    else:
        rng = np.random.default_rng(0)
        n_pts = max(1000, int(sample_count))

        def _sample_points(v: np.ndarray, f: np.ndarray) -> np.ndarray:
            v0 = v[f[:, 0]]
            v1 = v[f[:, 1]]
            v2 = v[f[:, 2]]
            areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
            total = float(areas.sum())
            if total <= 0.0:
                return v[rng.integers(0, len(v), size=n_pts)]
            f_idx = rng.choice(len(f), size=n_pts, replace=True, p=areas / total)
            r1 = np.sqrt(rng.random(n_pts))[:, None]
            r2 = rng.random(n_pts)[:, None]
            return (1.0 - r1) * v0[f_idx] + (r1 * (1.0 - r2)) * v1[f_idx] + (r1 * r2) * v2[f_idx]

        pts_a = _sample_points(v_a, f_a)
        pts_b = _sample_points(v_b, f_b)
        d_a2b = _point_to_mesh_distances(pts_a, m_after)
        d_b2a = _point_to_mesh_distances(pts_b, m_before)
        sym_dists = np.concatenate([d_a2b, d_b2a])

    mean_dist_ratio = float(np.mean(sym_dists) / diag)
    p95_dist_ratio = float(np.percentile(sym_dists, 95) / diag)
    hausdorff_ratio = float(np.max(sym_dists) / diag)

    deltas = {
        "face_count_delta": after_metrics["face_count"] - before_metrics["face_count"],
        "flatness_improvement_deg": round(
            before_metrics["planar_patch_normal_std_deg"] - after_metrics["planar_patch_normal_std_deg"], 4
        ),
        "sharp_edge_delta": round(
            after_metrics["sharp_edge_ratio_30deg"] - before_metrics["sharp_edge_ratio_30deg"], 5
        ),
        "uv_utilization_delta_pct": round(
            after_metrics["uv_utilization_pct"] - before_metrics["uv_utilization_pct"], 2
        ),
        "mean_surface_distance_ratio": round(mean_dist_ratio, 6),
        "p95_surface_distance_ratio": round(p95_dist_ratio, 6),
        "hausdorff_ratio": round(hausdorff_ratio, 6),
    }

    return {
        "before": before_metrics,
        "after": after_metrics,
        "deltas": deltas,
    }
