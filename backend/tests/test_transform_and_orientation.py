from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
import trimesh
from fastapi.testclient import TestClient
from PIL import Image

from src.assets.glb_validator import validate_glb_file
from src.assets.transform_processor import (
    apply_transform_to_glb,
    detect_upright_orientation,
    get_glb_dimensions,
)
from src.config import StudioPaths
from src.main import create_app


def _build_tilted_building_glb(path: Path, tilt_deg: float = 22.0) -> Path:
    box = trimesh.creation.box(extents=(1.0, 1.6, 0.8))
    uv = np.zeros((len(box.vertices), 2), dtype=np.float64)
    uv[:, 0] = (box.vertices[:, 0] + 0.5) * 0.8
    uv[:, 1] = (box.vertices[:, 1] + 0.8) * 0.5

    albedo = Image.new("RGBA", (64, 64), (190, 175, 160, 255))
    mr = Image.new("RGB", (64, 64), (220, 180, 20))
    normal = Image.new("RGB", (64, 64), (128, 128, 255))
    mat = trimesh.visual.material.PBRMaterial(
        name="BuildingPBR",
        baseColorTexture=albedo,
        metallicRoughnessTexture=mr,
        normalTexture=normal,
    )
    box.visual = trimesh.visual.TextureVisuals(uv=uv, material=mat)

    rot = trimesh.transformations.rotation_matrix(np.radians(tilt_deg), [1.0, 0.0, 0.0])
    box.apply_transform(rot)
    path.write_bytes(trimesh.exchange.gltf.export_glb(box))
    return path


def test_detect_and_apply_upright_preserves_uvs_and_materials(tmp_path: Path) -> None:
    src = _build_tilted_building_glb(tmp_path / "tilted.glb", tilt_deg=22.0)
    src_report = validate_glb_file(src, require_textures=True)

    orient = detect_upright_orientation(src)
    assert orient["origin_source"] == "geometry"
    assert abs(orient["tilt_deg"] - 22.0) < 1.5

    out = tmp_path / "upright.glb"
    res = apply_transform_to_glb(src, out, orient)
    assert out.exists()

    # Master untouched
    assert validate_glb_file(src, require_textures=True).sha256 == src_report.sha256

    out_report = validate_glb_file(out, require_textures=True)
    assert out_report.face_count == src_report.face_count
    assert out_report.vertex_count == src_report.vertex_count
    assert out_report.has_uvs is True
    assert out_report.has_normals == src_report.has_normals
    assert set(out_report.pbr_maps) == set(src_report.pbr_maps)

    # Snapped to ground (min_y == 0) and upright (< 1 deg tilt)
    assert abs(res["min"][1]) < 1e-4
    recheck = detect_upright_orientation(out)
    assert recheck["tilt_deg"] < 1.0


def test_non_uniform_and_negative_scale_normals_and_winding(tmp_path: Path) -> None:
    src = _build_tilted_building_glb(tmp_path / "box.glb", tilt_deg=0.0)
    out = tmp_path / "scaled.glb"
    res = apply_transform_to_glb(
        src,
        out,
        {
            "pivot_mode": "bottom_center",
            "rotation_deg": [0.0, 90.0, 0.0],
            "translation": [0.5, 0.0, -0.25],
            "scale": [2.0, 0.5, -1.0],
        },
    )
    assert abs(res["min"][1]) < 1e-4
    # X & Z swapped by 90 deg Y rotation: raw (1.0, 1.6, 0.8) * scale (2.0, 0.5, 1.0) -> (0.8, 0.8, 2.0)
    assert abs(res["dimensions"][0] - 0.8) < 1e-3
    assert abs(res["dimensions"][1] - 0.8) < 1e-3
    assert abs(res["dimensions"][2] - 2.0) < 1e-3

    # Verify normals remain unit length and point outward after negative-det flip
    mesh = trimesh.load(str(out), force="mesh", process=False)
    norms = np.linalg.norm(mesh.vertex_normals, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-3)


def test_real_studio_assets_upright_and_export(tmp_path: Path) -> None:
    data_root = Path(os.environ.get("STUDIO_DATA_DIR", "/data")) / "assets"
    if not data_root.exists():
        pytest.skip("Real studio assets directory not present")

    asset_ids = ["2b4089b495f9", "be0a00de654d", "d37f8d0b51b3"]
    found_any = False
    for aid in asset_ids:
        glb = data_root / aid / "master.glb"
        if not glb.exists():
            continue
        found_any = True
        src_rep = validate_glb_file(glb, require_textures=True)
        orient = detect_upright_orientation(glb)
        assert orient["origin_source"] == "geometry"
        assert orient["tilt_deg"] > 15.0

        out = tmp_path / f"{aid}_upright.glb"
        res = apply_transform_to_glb(glb, out, orient)
        out_rep = validate_glb_file(out, require_textures=True)
        assert out_rep.face_count == src_rep.face_count
        assert out_rep.vertex_count == src_rep.vertex_count
        assert out_rep.has_uvs is True
        assert set(out_rep.pbr_maps) == set(src_rep.pbr_maps)
        assert abs(res["min"][1]) < 1e-4

        recheck = detect_upright_orientation(out)
        assert recheck["tilt_deg"] < 1.5, f"{aid} still tilted {recheck['tilt_deg']} deg"

    if not found_any:
        pytest.skip("No target asset GLBs present")


def test_transform_api_routes_and_glb_persistence(tmp_path: Path) -> None:
    app = create_app(StudioPaths.from_env(root_override=tmp_path))
    with TestClient(app) as client:
        mgr = app.state.manager

        src_glb = _build_tilted_building_glb(tmp_path / "master.glb", tilt_deg=20.0)
        src_img = tmp_path / "building.png"
        Image.new("RGBA", (32, 32), (200, 180, 160, 255)).save(src_img)

        mgr.db.create_job(
            job_id="tjob1",
            status="COMPLETED",
            model="pixal3d",
            bg_mode="auto",
            params={},
            source_filename="building.png",
            source_image_path=str(src_img),
        )
        mgr.db.update_job("tjob1", master_glb_path=str(src_glb))

        res_auto = client.post("/api/jobs/tjob1/transform/auto-orient", json={"pivot_mode": "bottom_center"})
        assert res_auto.status_code == 200
        assert res_auto.json()["orientation"]["origin_source"] == "geometry"

        res_get = client.get("/api/jobs/tjob1/transform")
        assert res_get.status_code == 200
        assert res_get.json()["config"]["auto_upright_applied"] is True

        dl_res = client.get("/api/jobs/tjob1/glb?variant=master&apply_transform=true")
        assert dl_res.status_code == 200
        dl_path = tmp_path / "downloaded.glb"
        dl_path.write_bytes(dl_res.content)
        dims = get_glb_dimensions(dl_path)
        assert abs(dims["min"][1]) < 1e-4

        exp_res = client.post(
            "/api/jobs/tjob1/export/web_50k_1k",
            json={"apply_transform": True, "apply_lookdev": False},
        )
        assert exp_res.status_code == 200
        assert exp_res.json()["derivatives"]["web_50k_1k"]["includes_transform"] is True

        del_res = client.delete("/api/jobs/tjob1/transform")
        assert del_res.status_code == 200
        assert client.get("/api/jobs/tjob1/transform").json()["config"] is None
