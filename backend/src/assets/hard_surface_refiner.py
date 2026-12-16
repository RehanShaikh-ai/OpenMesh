from __future__ import annotations

import shutil
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import trimesh

from src.assets.glb_validator import validate_glb_file
from src.assets.mesh_metrics import compare_glb_metrics, topology_regression, weld_spatial_mesh


def _build_welded_adjacency(
    welded_v: np.ndarray,
    welded_f: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute face normals, areas, interior edge face-pairs, edge vertices, and dihedral angles."""
    v0 = welded_v[welded_f[:, 0]]
    v1 = welded_v[welded_f[:, 1]]
    v2 = welded_v[welded_f[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    double_area = np.linalg.norm(cross, axis=1)
    areas = 0.5 * double_area
    normals = cross / np.maximum(double_area[:, None], 1e-18)

    edge_pairs = np.vstack([welded_f[:, [0, 1]], welded_f[:, [1, 2]], welded_f[:, [2, 0]]])
    edge_sorted = np.ascontiguousarray(np.sort(edge_pairs, axis=1), dtype=np.int64)
    face_ids = np.tile(np.arange(len(welded_f), dtype=np.int64), 3)

    edge_view = edge_sorted.view([("a", np.int64), ("b", np.int64)]).ravel()
    order = np.argsort(edge_view)
    sorted_edges = edge_sorted[order]
    sorted_faces = face_ids[order]

    diff_mask = np.empty(len(sorted_edges), dtype=bool)
    diff_mask[0] = True
    diff_mask[1:] = np.any(sorted_edges[1:] != sorted_edges[:-1], axis=1)
    starts = np.flatnonzero(diff_mask)
    counts = np.diff(np.append(starts, len(sorted_edges)))

    interior = counts == 2
    int_starts = starts[interior]
    adj_faces = np.column_stack([sorted_faces[int_starts], sorted_faces[int_starts + 1]])
    adj_edges = sorted_edges[int_starts]
    dots = np.clip(np.sum(normals[adj_faces[:, 0]] * normals[adj_faces[:, 1]], axis=1), -1.0, 1.0)
    angles_deg = np.degrees(np.arccos(dots))
    return normals, areas, adj_faces, adj_edges, angles_deg, counts


def _connected_components(num_faces: int, adj_pairs: np.ndarray) -> list[np.ndarray]:
    """Fast union-find connected components on face indices."""
    parent = np.arange(num_faces, dtype=np.int64)

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = int(parent[x])
        return x

    for a, b in adj_pairs:
        ra = _find(int(a))
        rb = _find(int(b))
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    groups: dict[int, list[int]] = defaultdict(list)
    for i in range(num_faces):
        groups[_find(i)].append(i)
    return [np.asarray(g, dtype=np.int64) for g in groups.values() if len(g) > 1]


def _fit_planes_conservative(
    verts: np.ndarray,
    faces: np.ndarray,
    normals: np.ndarray,
    areas: np.ndarray,
    adj_faces: np.ndarray,
    angles_deg: np.ndarray,
    diag: float,
    max_dev: float,
) -> tuple[np.ndarray, set[int], int]:
    """Fit flat planar regions conservatively and solve corner/edge intersections cleanly."""
    flat_mask = angles_deg < 6.0
    components = _connected_components(len(faces), adj_faces[flat_mask])
    total_area = max(float(areas.sum()), 1e-12)
    min_faces = max(6, int(0.0005 * len(faces)))

    # Track per-vertex plane constraints: list of (normal, d_offset) where n @ x = d_offset
    vert_planes: dict[int, list[tuple[np.ndarray, float]]] = defaultdict(list)
    claimed_faces: set[int] = set()
    accepted_planes = 0

    for comp in components:
        if len(comp) < min_faces:
            continue
        comp_area = float(areas[comp].sum())
        if comp_area < 0.001 * total_area:
            continue

        # Area-weighted plane fit over component vertices
        f_sub = faces[comp]
        v_idx = np.unique(f_sub.ravel())
        pts = verts[v_idx]
        centroid = pts.mean(axis=0)
        centered = pts - centroid
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        plane_n = vt[-1]
        plane_n /= max(float(np.linalg.norm(plane_n)), 1e-12)

        # Ensure normal agrees with average face normal
        avg_fn = (normals[comp] * areas[comp][:, None]).sum(axis=0)
        if float(np.dot(plane_n, avg_fn)) < 0.0:
            plane_n = -plane_n

        dists = centered @ plane_n
        max_abs = float(np.max(np.abs(dists)))
        rms = float(np.sqrt(np.mean(dists ** 2)))

        # Conservative acceptance: must actually be planar within max_dev and not already machine-flat
        if max_abs > max_dev or rms < 1e-7 * diag:
            continue

        # Verify face normals align with plane normal (prevents curved strips disguised as low step-angle)
        cos_align = np.abs(normals[comp] @ plane_n)
        if float(np.percentile(cos_align, 10)) < np.cos(np.radians(14.0)):
            continue

        d_off = float(np.dot(plane_n, centroid))
        for vi in v_idx:
            vert_planes[int(vi)].append((plane_n, d_off))
        claimed_faces.update(int(fi) for fi in comp)
        accepted_planes += 1

    # Also build vertex->face count to dampen vertices shared with unclaimed curved faces
    vert_total_faces = np.bincount(faces.ravel(), minlength=len(verts))
    vert_claimed_faces = np.zeros(len(verts), dtype=np.int64)
    if claimed_faces:
        cf_arr = np.asarray(sorted(claimed_faces), dtype=np.int64)
        np.add.at(vert_claimed_faces, faces[cf_arr].ravel(), 1)

    out_v = verts.copy()
    for vi, planes in vert_planes.items():
        p0 = verts[vi]
        if len(planes) == 1:
            n, d_off = planes[0]
            delta = (d_off - float(np.dot(n, p0))) * n
        else:
            # Solve QEF-style intersection of active planes regularized toward p0
            A = np.zeros((3, 3), dtype=np.float64)
            b = np.zeros(3, dtype=np.float64)
            for n, d_off in planes:
                A += np.outer(n, n)
                b += d_off * n
            reg = 1e-3
            A_reg = A + reg * np.eye(3)
            b_reg = b + reg * p0
            try:
                target = np.linalg.solve(A_reg, b_reg)
                delta = target - p0
            except np.linalg.LinAlgError:
                continue

        # Dampen boundary vertices bordering unclaimed non-planar geometry
        if vert_claimed_faces[vi] < vert_total_faces[vi]:
            delta *= 0.5

        d_norm = float(np.linalg.norm(delta))
        if d_norm > max_dev:
            delta *= max_dev / d_norm
        out_v[vi] = p0 + delta

    return out_v, claimed_faces, accepted_planes


def _fit_circle_2d(pts_2d: np.ndarray) -> tuple[float, float, float] | None:
    """Algebraic Kasa circle fit in 2D: returns (cx, cy, radius) or None if ill-conditioned."""
    x = pts_2d[:, 0]
    y = pts_2d[:, 1]
    A = np.column_stack([2.0 * x, 2.0 * y, np.ones_like(x)])
    b = x * x + y * y
    try:
        sol, _, rank, _ = np.linalg.lstsq(A, b, rcond=None)
    except np.linalg.LinAlgError:
        return None
    if rank < 3:
        return None
    cx, cy, c = float(sol[0]), float(sol[1]), float(sol[2])
    r2 = cx * cx + cy * cy + c
    if r2 <= 0.0:
        return None
    return cx, cy, float(np.sqrt(r2))


def _fit_cylinders_conservative(
    verts: np.ndarray,
    faces: np.ndarray,
    normals: np.ndarray,
    areas: np.ndarray,
    adj_faces: np.ndarray,
    angles_deg: np.ndarray,
    claimed_faces: set[int],
    diag: float,
    max_dev: float,
) -> tuple[np.ndarray, int]:
    """Detect cylindrical pipes/tanks via normal coplanarity + 2D circle fit and project radially within max_dev."""
    unclaimed = ~np.isin(adj_faces[:, 0], list(claimed_faces)) & ~np.isin(adj_faces[:, 1], list(claimed_faces))
    curved_mask = unclaimed & (angles_deg <= 22.0)
    components = _connected_components(len(faces), adj_faces[curved_mask])

    min_faces = max(12, int(0.001 * len(faces)))
    out_v = verts.copy()
    accepted_cylinders = 0

    for comp in components:
        if len(comp) < min_faces:
            continue

        # Cylinder face normals sweep an arc orthogonal to axis a:
        # svals[1]/svals[0] >= 0.15 (genuinely curved, not a flat plane) & svals[2]/svals[0] <= 0.15 (coplanar normals)
        fn = normals[comp]
        w = np.sqrt(np.maximum(areas[comp], 1e-12))[:, None]
        _, svals, vt = np.linalg.svd(fn * w, full_matrices=False)
        if len(svals) < 3 or svals[0] <= 1e-9:
            continue
        arc_spread_ratio = float(svals[1] / svals[0])
        coplanarity_ratio = float(svals[2] / svals[0])
        if arc_spread_ratio < 0.15 or coplanarity_ratio > 0.15:
            continue

        axis = vt[-1]
        axis /= max(float(np.linalg.norm(axis)), 1e-12)
        if float(np.mean(np.abs(fn @ axis))) > 0.12:
            continue

        # Build orthonormal basis (u, v) perpendicular to cylinder axis
        ref = np.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
        u = np.cross(axis, ref)
        u /= max(float(np.linalg.norm(u)), 1e-12)
        v_basis = np.cross(axis, u)

        v_idx = np.unique(faces[comp].ravel())
        pts = verts[v_idx]
        centroid = pts.mean(axis=0)
        rel = pts - centroid
        pts_2d = np.column_stack([rel @ u, rel @ v_basis])

        circle = _fit_circle_2d(pts_2d)
        if circle is None:
            continue
        cx, cy, radius = circle
        if radius < max_dev * 3.0 or radius > diag * 2.5:
            continue

        dx = pts_2d[:, 0] - cx
        dy = pts_2d[:, 1] - cy
        radii = np.hypot(dx, dy)
        radial_err = np.abs(radii - radius)
        if float(np.percentile(radial_err, 90)) > max_dev * 1.5:
            continue
        if float(np.sqrt(np.mean(radial_err ** 2))) < 1e-7 * diag:
            continue

        # Project vertices radially onto fitted cylinder
        for local_i, vi in enumerate(v_idx):
            r_cur = radii[local_i]
            if r_cur < 1e-12:
                continue
            scale_delta = (radius - r_cur) / r_cur
            radial_vec = dx[local_i] * u + dy[local_i] * v_basis
            delta = scale_delta * radial_vec
            d_norm = float(np.linalg.norm(delta))
            if d_norm > max_dev:
                delta *= max_dev / d_norm
            out_v[int(vi)] = verts[int(vi)] + delta

        accepted_cylinders += 1

    return out_v, accepted_cylinders


def _straighten_crease_edges_conservative(
    verts: np.ndarray,
    adj_edges: np.ndarray,
    angles_deg: np.ndarray,
    crease_angle_deg: float,
    max_dev: float,
) -> tuple[np.ndarray, int]:
    """Align straight crease edge chains (beams, frames) onto fitted 3D lines within max_dev."""
    crease_edges = adj_edges[angles_deg >= crease_angle_deg]
    if len(crease_edges) < 3:
        return verts, 0

    nbrs: dict[int, list[int]] = defaultdict(list)
    for a, b in crease_edges:
        ia, ib = int(a), int(b)
        nbrs[ia].append(ib)
        nbrs[ib].append(ia)

    visited_edges: set[tuple[int, int]] = set()
    out_v = verts.copy()
    aligned_chains = 0

    def _edge_key(u: int, v: int) -> tuple[int, int]:
        return (u, v) if u < v else (v, u)

    for start_u, start_v in crease_edges:
        su, sv = int(start_u), int(start_v)
        ek = _edge_key(su, sv)
        if ek in visited_edges:
            continue
        if len(nbrs[su]) != 2 and len(nbrs[sv]) != 2:
            continue

        chain = [su, sv]
        visited_edges.add(ek)

        # Extend forward from sv while degree == 2 and smooth direction
        for direction in (1, -1):
            while True:
                cur = chain[-1] if direction == 1 else chain[0]
                prev = chain[-2] if direction == 1 else chain[1]
                if len(nbrs[cur]) != 2:
                    break
                cand = nbrs[cur][0] if nbrs[cur][1] == prev else nbrs[cur][1]
                cek = _edge_key(cur, cand)
                if cek in visited_edges or cand in chain:
                    break
                d1 = verts[cur] - verts[prev]
                d2 = verts[cand] - verts[cur]
                n1, n2 = np.linalg.norm(d1), np.linalg.norm(d2)
                if n1 < 1e-12 or n2 < 1e-12:
                    break
                if float(np.dot(d1 / n1, d2 / n2)) < np.cos(np.radians(15.0)):
                    break
                visited_edges.add(cek)
                if direction == 1:
                    chain.append(cand)
                else:
                    chain.insert(0, cand)

        if len(chain) < 5:
            continue

        pts = verts[np.asarray(chain, dtype=np.int64)]
        center = pts.mean(axis=0)
        _, _, vt = np.linalg.svd(pts - center, full_matrices=False)
        line_dir = vt[0]
        line_dir /= max(float(np.linalg.norm(line_dir)), 1e-12)

        rel = pts - center
        proj = np.outer(rel @ line_dir, line_dir)
        perp = rel - proj
        perp_dists = np.linalg.norm(perp, axis=1)
        if float(np.max(perp_dists)) > max_dev * 1.5:
            continue

        # Only align interior chain vertices so junctions/corners remain anchored
        for k in range(1, len(chain) - 1):
            vi = chain[k]
            delta = -perp[k]
            dn = float(np.linalg.norm(delta))
            if dn > max_dev:
                delta *= max_dev / dn
            out_v[vi] = verts[vi] + delta
        aligned_chains += 1

    return out_v, aligned_chains


def refine_hard_surface_glb(
    input_glb: Path,
    output_glb: Path,
    *,
    max_deviation_ratio: float = 0.004,
    fit_planes: bool = True,
    fit_cylinders: bool = True,
    straighten_edges: bool = True,
    crease_angle_deg: float = 40.0,
) -> dict[str, Any]:
    """Apply conservative local CPU ($0 GPU) plane/cylinder/straight-edge fitting to a GLB.
    Preserves PBR textures, UV coordinates, and automatically falls back if deviation exceeds max_deviation_ratio."""
    if input_glb.resolve() == output_glb.resolve():
        raise ValueError("Hard-surface refinement requires a separate output GLB.")
    scene_or_mesh = trimesh.load(str(input_glb), force="scene", process=False)
    if isinstance(scene_or_mesh, trimesh.Scene):
        geoms = [(k, g) for k, g in scene_or_mesh.geometry.items() if isinstance(g, trimesh.Trimesh) and len(g.faces) > 0]
    elif isinstance(scene_or_mesh, trimesh.Trimesh):
        geoms = [("mesh", scene_or_mesh)]
    else:
        raise ValueError(f"Unsupported GLB contents in {input_glb}")

    if not geoms:
        raise ValueError(f"GLB contains no triangle meshes: {input_glb}")

    stats = {"planes_fitted": 0, "cylinders_fitted": 0, "edge_chains_aligned": 0}

    for name, geom in geoms:
        orig_v = np.asarray(geom.vertices, dtype=np.float64)
        orig_f = np.asarray(geom.faces, dtype=np.int64)
        welded_v, welded_f, inv_map = weld_spatial_mesh(orig_v, orig_f)
        if len(welded_v) == 0 or len(welded_f) == 0:
            continue

        diag = max(float(np.linalg.norm(welded_v.max(axis=0) - welded_v.min(axis=0))), 1e-9)
        max_dev = max_deviation_ratio * diag

        normals, areas, adj_faces, adj_edges, angles_deg, _ = _build_welded_adjacency(welded_v, welded_f)
        cur_v = welded_v.copy()
        claimed_faces: set[int] = set()

        if fit_planes and len(adj_faces) > 0:
            cur_v, claimed_faces, n_planes = _fit_planes_conservative(
                cur_v, welded_f, normals, areas, adj_faces, angles_deg, diag, max_dev
            )
            stats["planes_fitted"] += n_planes

        if fit_cylinders and len(adj_faces) > 0:
            normals2, areas2, adj_faces2, adj_edges2, angles2, _ = _build_welded_adjacency(cur_v, welded_f)
            cur_v, n_cyl = _fit_cylinders_conservative(
                cur_v, welded_f, normals2, areas2, adj_faces2, angles2, claimed_faces, diag, max_dev
            )
            stats["cylinders_fitted"] += n_cyl
            adj_edges, angles_deg = adj_edges2, angles2

        if straighten_edges and len(adj_edges) > 0:
            cur_v, n_chains = _straighten_crease_edges_conservative(
                cur_v, adj_edges, angles_deg, crease_angle_deg, max_dev
            )
            stats["edge_chains_aligned"] += n_chains

        # Map welded displacements cleanly back to unwelded UV/crease vertices
        delta_w = cur_v - welded_v
        new_orig_v = orig_v + delta_w[inv_map]
        geom.vertices = new_orig_v

    output_glb.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output_glb.parent, prefix=".refine-") as temp_dir:
        candidate = Path(temp_dir) / output_glb.name
        candidate.write_bytes(trimesh.exchange.gltf.export_glb(scene_or_mesh))

        comparison = compare_glb_metrics(input_glb, candidate)
        p95_dev = float(comparison["deltas"]["p95_surface_distance_ratio"])

        rejection_reason: str | None = None
        topology_issue = topology_regression(comparison["before"], comparison["after"])
        if topology_issue:
            rejection_reason = f"Safety guard rejected refinement: it {topology_issue}."
        elif p95_dev > max_deviation_ratio:
            rejection_reason = f"Safety guard rejected refinement: p95 surface deviation {p95_dev:.5f} > limit {max_deviation_ratio:.5f}"

        if rejection_reason:
            shutil.copy2(input_glb, candidate)
            comparison["rejected_candidate"] = comparison["after"]
            comparison["after"] = comparison["before"]
            comparison["deltas"] = dict.fromkeys(comparison["deltas"], 0)

        report = validate_glb_file(candidate, require_textures=False)
        candidate.replace(output_glb)
    return {
        "accepted": rejection_reason is None,
        "rejection_reason": rejection_reason,
        "stats": stats,
        "comparison": comparison,
        "glb_report": {
            "file_size_bytes": report.file_size_bytes,
            "face_count": report.face_count,
            "vertex_count": report.vertex_count,
            "max_texture_width": report.max_texture_width,
            "pbr_maps": report.pbr_maps,
        },
    }
