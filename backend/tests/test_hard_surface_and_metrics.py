from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import trimesh
from PIL import Image

from src.assets.glb_validator import validate_glb_file
from src.assets.hard_surface_refiner import refine_hard_surface_glb
from src.assets.mesh_metrics import compare_glb_metrics, compute_mesh_quality_metrics


def _export_textured_glb(mesh: trimesh.Trimesh, path: Path) -> None:
    uv = np.column_stack(
        [
            np.linspace(0.05, 0.95, len(mesh.vertices)),
            np.linspace(0.05, 0.95, len(mesh.vertices)),
        ]
    )
    tex = Image.new("RGB", (64, 64), (160, 175, 190))
    mat = trimesh.visual.material.PBRMaterial(baseColorTexture=tex)
    mesh.visual = trimesh.visual.TextureVisuals(uv=uv, material=mat)
    path.write_bytes(trimesh.exchange.gltf.export_glb(mesh))


def test_metrics_and_conservative_plane_fitting_on_noisy_box(tmp_path: Path) -> None:
    box = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
    # Subdivide so each face has interior vertices we can perturb cleanly
    box = box.subdivide().subdivide()
    rng = np.random.default_rng(7)
    noisy_v = np.asarray(box.vertices, dtype=np.float64).copy()
    # Add small surface wobble (within 0.002 * diag) simulating marching/DC discretization jitter
    diag = float(np.linalg.norm(noisy_v.max(axis=0) - noisy_v.min(axis=0)))
    noisy_v += rng.normal(0.0, 0.0012 * diag, size=noisy_v.shape)
    noisy_box = trimesh.Trimesh(vertices=noisy_v, faces=box.faces, process=False)

    in_glb = tmp_path / "noisy_box.glb"
    out_glb = tmp_path / "refined_box.glb"
    _export_textured_glb(noisy_box, in_glb)

    res = refine_hard_surface_glb(in_glb, out_glb, max_deviation_ratio=0.005)
    assert res["accepted"] is True
    assert res["stats"]["planes_fitted"] >= 6

    before = res["comparison"]["before"]
    after = res["comparison"]["after"]
    assert after["planar_patch_normal_std_deg"] < before["planar_patch_normal_std_deg"]
    assert res["comparison"]["deltas"]["flatness_improvement_deg"] > 0.0
    assert res["comparison"]["deltas"]["p95_surface_distance_ratio"] <= 0.005
    assert after["uv_utilization_pct"] > 0.0

    rep = validate_glb_file(out_glb, require_textures=True)
    assert rep.valid is True
    assert "base_color" in rep.pbr_maps


def test_conservative_cylinder_fitting_on_noisy_pipe(tmp_path: Path) -> None:
    cyl = trimesh.creation.cylinder(radius=0.35, height=1.6, sections=48)
    cyl = cyl.subdivide()
    rng = np.random.default_rng(11)
    verts = np.asarray(cyl.vertices, dtype=np.float64).copy()
    diag = float(np.linalg.norm(verts.max(axis=0) - verts.min(axis=0)))
    # Radial noise on cylinder wall
    r_xy = np.hypot(verts[:, 0], verts[:, 1])
    side_mask = r_xy > 0.25
    verts[side_mask, 0] += rng.normal(0.0, 0.001 * diag, size=int(side_mask.sum()))
    verts[side_mask, 1] += rng.normal(0.0, 0.001 * diag, size=int(side_mask.sum()))
    noisy_cyl = trimesh.Trimesh(vertices=verts, faces=cyl.faces, process=False)

    in_glb = tmp_path / "noisy_pipe.glb"
    out_glb = tmp_path / "refined_pipe.glb"
    _export_textured_glb(noisy_cyl, in_glb)

    res = refine_hard_surface_glb(in_glb, out_glb, max_deviation_ratio=0.005)
    assert res["accepted"] is True
    assert res["stats"]["cylinders_fitted"] >= 1
    assert res["comparison"]["deltas"]["p95_surface_distance_ratio"] <= 0.005


def test_organic_sphere_is_not_destructively_flattened(tmp_path: Path) -> None:
    sphere = trimesh.creation.icosphere(subdivisions=3, radius=0.5)
    in_glb = tmp_path / "sphere.glb"
    out_glb = tmp_path / "sphere_refined.glb"
    _export_textured_glb(sphere, in_glb)

    res = refine_hard_surface_glb(in_glb, out_glb, max_deviation_ratio=0.004)
    assert res["stats"]["planes_fitted"] == 0
    assert res["stats"]["cylinders_fitted"] == 0
    assert res["comparison"]["deltas"]["p95_surface_distance_ratio"] <= 0.0005

    m = compute_mesh_quality_metrics(out_glb)
    assert m["watertight"] is True
    assert m["non_manifold_edges"] == 0
    cmp_self = compare_glb_metrics(in_glb, out_glb)
    assert cmp_self["deltas"]["hausdorff_ratio"] <= 0.001
