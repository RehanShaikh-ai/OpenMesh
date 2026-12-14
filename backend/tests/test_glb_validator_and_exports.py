from __future__ import annotations

import io
import json
import struct
from pathlib import Path

import numpy as np
import pytest
import trimesh
from PIL import Image

from src.assets.export_presets import generate_export_preset
from src.assets.glb_validator import (
    CHUNK_BIN,
    CHUNK_JSON,
    GLTF_MAGIC,
    GLBValidationError,
    build_quality_audit,
    validate_glb_file,
)


def _build_textured_sphere_glb(path: Path, tex_size: int = 512, subdivisions: int = 3) -> Path:
    sphere = trimesh.creation.icosphere(subdivisions=subdivisions, radius=0.5)
    # Assign simple spherical UVs
    verts = sphere.vertices
    u = 0.5 + np.arctan2(verts[:, 2], verts[:, 0]) / (2 * np.pi)
    v = 0.5 - np.arcsin(np.clip(verts[:, 1] / 0.5, -1.0, 1.0)) / np.pi
    uv = np.column_stack([u, v])

    albedo = Image.new("RGBA", (tex_size, tex_size), (180, 120, 80, 255))
    mr = Image.new("RGBA", (tex_size, tex_size), (255, 140, 30, 255))
    normal = Image.new("RGB", (tex_size, tex_size), (128, 128, 255))

    mat = trimesh.visual.material.PBRMaterial(
        name="TestPBR",
        baseColorTexture=albedo,
        metallicRoughnessTexture=mr,
        normalTexture=normal,
    )
    sphere.visual = trimesh.visual.TextureVisuals(uv=uv, material=mat)
    path.write_bytes(trimesh.exchange.gltf.export_glb(sphere))
    return path


def test_validate_genuine_textured_glb_and_export_preset(tmp_path: Path) -> None:
    master = _build_textured_sphere_glb(tmp_path / "master.glb", tex_size=512, subdivisions=4)
    report = validate_glb_file(master, require_textures=True)

    assert report.valid is True
    assert report.face_count == 5120
    assert report.vertex_count > 0
    assert "base_color" in report.pbr_maps
    assert "metallic_roughness" in report.pbr_maps
    assert "normal" in report.pbr_maps
    assert report.max_texture_width == 512

    # Honest quality audit must flag reduced effective resolution if stepped down by token cap
    audit = build_quality_audit(
        requested_params={"resolution": 1536, "max_num_tokens": 49152, "texture_size": 4096, "target_faces": 1_000_000},
        worker_telemetry={
            "diffusion_checkpoint": "pixal3d_bf16.safetensors",
            "effective_resolution": 1408,
            "stage1_512_tokens": 6200,
            "raw_tokens_at_target": 53400,
            "effective_highres_tokens": 46100,
        },
        glb_report=report,
    )
    assert audit["resolution_reduced"] is True
    assert audit["effective_resolution"] == 1408
    assert any("stepped down from 1536 to 1408" in w for w in audit["quality_warnings"])

    # Derivative preset export leaves master untouched and shrinks texture + face count
    master_sha_before = report.sha256
    out_deriv = tmp_path / "web.glb"
    deriv_info = generate_export_preset(master, out_deriv, "web_50k_1k")
    assert out_deriv.exists()
    assert deriv_info["face_count"] == 5120  # already < 50k
    assert validate_glb_file(master, require_textures=True).sha256 == master_sha_before


def test_rejects_corrupt_or_truncated_glb(tmp_path: Path) -> None:
    bad = tmp_path / "bad.glb"
    bad.write_bytes(b"NOT_A_GLB_HEADER_AT_ALL_1234567890")
    with pytest.raises(GLBValidationError, match="Invalid GLB magic"):
        validate_glb_file(bad)

    # Valid header claiming larger length than actual bytes
    trunc = tmp_path / "trunc.glb"
    jbytes = json.dumps({"asset": {"version": "2.0"}}).encode("utf-8")
    hdr = struct.pack("<III", GLTF_MAGIC, 2, 99999) + struct.pack("<II", len(jbytes), CHUNK_JSON) + jbytes
    trunc.write_bytes(hdr)
    with pytest.raises(GLBValidationError, match="Corrupt or incomplete"):
        validate_glb_file(trunc)


def test_glb_validator_and_export_preset_preserve_alpha(tmp_path: Path) -> None:
    sphere = trimesh.creation.icosphere(subdivisions=2, radius=0.5)
    verts = sphere.vertices
    u = 0.5 + np.arctan2(verts[:, 2], verts[:, 0]) / (2 * np.pi)
    v = 0.5 - np.arcsin(np.clip(verts[:, 1] / 0.5, -1.0, 1.0)) / np.pi
    uv = np.column_stack([u, v])

    rgba = Image.new("RGBA", (2048, 2048), (100, 180, 220, 128))
    mat = trimesh.visual.material.PBRMaterial(
        name="AlphaGlass",
        baseColorTexture=rgba,
        alphaMode="BLEND",
    )
    sphere.visual = trimesh.visual.TextureVisuals(uv=uv, material=mat)
    master = tmp_path / "alpha_master.glb"
    master.write_bytes(trimesh.exchange.gltf.export_glb(sphere))

    rep = validate_glb_file(master, require_textures=True)
    assert rep.alpha_mode == "BLEND"
    assert rep.has_alpha_texture is True
    assert rep.textures[0]["has_alpha"] is True

    deriv = tmp_path / "alpha_web.glb"
    generate_export_preset(master, deriv, "web_50k_1k")
    deriv_rep = validate_glb_file(deriv, require_textures=True)
    assert deriv_rep.alpha_mode == "BLEND"
    assert deriv_rep.has_alpha_texture is True
    assert deriv_rep.max_texture_width == 1024


def test_decimation_enforces_target_on_uv_split_mesh_and_embeds_normals(tmp_path: Path) -> None:
    # Build a high-res UV-split sphere (>120k faces) where UV seams duplicate vertices
    sphere = trimesh.creation.icosphere(subdivisions=6, radius=0.5)  # 81,920 faces
    # Split every face's vertices to simulate UV chart seam splits
    split_verts = sphere.vertices[sphere.faces].reshape(-1, 3)
    split_faces = np.arange(len(split_verts), dtype=np.int32).reshape(-1, 3)
    u = 0.5 + np.arctan2(split_verts[:, 2], split_verts[:, 0]) / (2 * np.pi)
    v = 0.5 - np.arcsin(np.clip(split_verts[:, 1] / 0.5, -1.0, 1.0)) / np.pi
    uv = np.column_stack([u, v])

    albedo = Image.new("RGB", (2048, 2048), (160, 140, 120))
    mat = trimesh.visual.material.PBRMaterial(name="SplitMat", baseColorTexture=albedo)
    split_mesh = trimesh.Trimesh(
        vertices=split_verts,
        faces=split_faces,
        visual=trimesh.visual.TextureVisuals(uv=uv, material=mat),
        process=False,
    )
    master = tmp_path / "split_master.glb"
    master.write_bytes(trimesh.exchange.gltf.export_glb(split_mesh, include_normals=True))

    out = tmp_path / "web_50k_1k.glb"
    info = generate_export_preset(master, out, "web_50k_1k")
    assert info["target_met"] is True
    assert info["face_count"] <= int(50_000 * 1.05)
    assert info["has_normals"] is True
    rep = validate_glb_file(out, require_textures=True)
    assert rep.has_normals is True
    assert rep.has_uvs is True
    assert rep.max_texture_width == 1024


@pytest.mark.asyncio
async def test_stale_derivative_invalidation_and_no_double_transform(tmp_path: Path) -> None:
    from src.config import StudioPaths
    from src.runtime.manager import StudioManager

    paths = StudioPaths.from_env(tmp_path / "data")
    worker_dir = Path(__file__).resolve().parent.parent / "worker_payload"
    mgr = StudioManager(paths, worker_dir)
    db = mgr.db

    job_dir = paths.assets_dir / "job1"
    job_dir.mkdir(parents=True, exist_ok=True)
    master = _build_textured_sphere_glb(job_dir / "master.glb", tex_size=512, subdivisions=3)

    db.create_job(
        job_id="job1",
        status="COMPLETED",
        model="pixal3d",
        bg_mode="auto",
        params={"resolution": 1536},
        source_filename="test.png",
        source_image_path=str(tmp_path / "src.png"),
    )
    db.update_job("job1", master_glb_path=str(master))
    mgr.save_job_transform_and_invalidate(
        "job1",
        {"pivot_mode": "bottom_center", "rotation_deg": [0, 15, 0], "translation": [0, 0, 0], "scale": [1, 1, 1], "uniform_scale": True},
    )

    await mgr.create_derivative_export("job1", "web_50k_1k", apply_transform=True, apply_lookdev=False)
    await mgr.refine_job_local("job1")

    job = db.get_job("job1")
    assert job is not None
    assert "web_50k_1k" in job["derivatives"]
    assert "refined_hard_surface" in job["derivatives"]

    # Serving web_50k_1k with apply_transform=True must NOT double-transform it (serves base derivative directly)
    served_path, _ = await mgr.prepare_glb_for_serving("job1", variant="web_50k_1k", apply_transform=True)
    assert served_path == job_dir / "web_50k_1k.glb"

    # Changing transform invalidates web_50k_1k (includes_transform=True) but keeps refined_hard_surface
    mgr.save_job_transform_and_invalidate(
        "job1",
        {"pivot_mode": "bottom_center", "rotation_deg": [0, 45, 0], "translation": [0, 0, 0], "scale": [1, 1, 1], "uniform_scale": True},
    )
    job_after = db.get_job("job1")
    assert job_after is not None
    assert "web_50k_1k" not in job_after["derivatives"]
    assert not (job_dir / "web_50k_1k.glb").exists()
    assert "refined_hard_surface" in job_after["derivatives"]


def _build_uv_split_sphere_with_tangents(path: Path, *, subdivisions: int = 6, tex_size: int = 2048) -> Path:
    """Build a >80k-face UV-split GLB containing NORMAL, TANGENT (VEC4), TEXCOORD_0, and BLEND PBR material."""
    from src.assets.meshopt_simplifier import _pack_glb, _parse_glb

    sphere = trimesh.creation.icosphere(subdivisions=subdivisions, radius=0.5)
    split_verts = np.asarray(sphere.vertices[sphere.faces].reshape(-1, 3), dtype=np.float32)
    split_faces = np.arange(len(split_verts), dtype=np.uint32).reshape(-1, 3)

    u = 0.5 + np.arctan2(split_verts[:, 2], split_verts[:, 0]) / (2 * np.pi)
    v = 0.5 - np.arcsin(np.clip(split_verts[:, 1] / 0.5, -1.0, 1.0)) / np.pi
    uv = np.column_stack([u, v]).astype(np.float32)

    albedo = Image.new("RGBA", (tex_size, tex_size), (180, 120, 80, 200))
    mr = Image.new("RGBA", (tex_size, tex_size), (255, 140, 30, 255))
    normal_tex = Image.new("RGB", (tex_size, tex_size), (128, 128, 255))
    mat = trimesh.visual.material.PBRMaterial(
        name="SplitTanMat",
        baseColorTexture=albedo,
        metallicRoughnessTexture=mr,
        normalTexture=normal_tex,
        alphaMode="BLEND",
    )
    split_mesh = trimesh.Trimesh(
        vertices=split_verts,
        faces=split_faces,
        visual=trimesh.visual.TextureVisuals(uv=uv, material=mat),
        process=False,
    )
    raw_glb = trimesh.exchange.gltf.export_glb(split_mesh, include_normals=True)
    gltf_json, bin_chunk = _parse_glb(raw_glb)

    # Inject a VEC4 TANGENT accessor with alternating +1.0 / -1.0 handedness (.w)
    normals_arr = np.asarray(split_verts / np.maximum(np.linalg.norm(split_verts, axis=1, keepdims=True), 1e-8), dtype=np.float32)
    tan_xyz = np.cross(np.array([0.0, 1.0, 0.0], dtype=np.float32), normals_arr)
    tan_norm = np.linalg.norm(tan_xyz, axis=1, keepdims=True)
    tan_xyz = np.where(tan_norm > 1e-6, tan_xyz / np.maximum(tan_norm, 1e-6), np.array([1.0, 0.0, 0.0], dtype=np.float32))
    w_sign = np.where(split_verts[:, 1] >= 0.0, 1.0, -1.0).astype(np.float32)[:, None]
    tangents = np.ascontiguousarray(np.hstack([tan_xyz, w_sign]), dtype=np.float32)

    bin_buf = bytearray(bin_chunk)
    while len(bin_buf) % 4 != 0:
        bin_buf.append(0)
    bv_offset = len(bin_buf)
    tan_bytes = tangents.tobytes()
    bin_buf.extend(tan_bytes)

    bv_idx = len(gltf_json["bufferViews"])
    gltf_json["bufferViews"].append({
        "buffer": 0,
        "byteOffset": bv_offset,
        "byteLength": len(tan_bytes),
        "target": 34962,
    })
    acc_idx = len(gltf_json["accessors"])
    gltf_json["accessors"].append({
        "bufferView": bv_idx,
        "byteOffset": 0,
        "componentType": 5126,
        "count": int(len(tangents)),
        "type": "VEC4",
    })
    gltf_json["meshes"][0]["primitives"][0]["attributes"]["TANGENT"] = acc_idx

    path.write_bytes(_pack_glb(gltf_json, bytes(bin_buf)))
    return path


def test_meshoptimizer_backend_preserves_attributes_tangents_and_alpha(tmp_path: Path) -> None:
    from src.assets.meshopt_simplifier import (
        _decode_accessor_float32,
        _parse_glb,
        _read_accessor_raw_rows,
        is_meshoptimizer_available,
    )

    if not is_meshoptimizer_available():
        pytest.skip("libmeshoptimizer.so not available in local host test environment")

    master = _build_uv_split_sphere_with_tangents(tmp_path / "master_tan.glb", subdivisions=6, tex_size=2048)
    master_rep = validate_glb_file(master, require_textures=True)
    assert master_rep.has_tangents is True

    out = tmp_path / "meshopt_50k.glb"
    info = generate_export_preset(master, out, "web_50k_1k", backend="meshoptimizer", target_error=0.02)

    assert info["simplification_backend"] == "meshoptimizer"
    assert info["target_met"] is True
    assert info["has_normals"] is True
    assert info["has_tangents"] is True
    assert info["result_error"] is not None
    assert validate_glb_file(master, require_textures=True).sha256 == master_rep.sha256

    rep = validate_glb_file(out, require_textures=True)
    assert rep.has_normals is True
    assert rep.has_tangents is True
    assert rep.has_uvs is True
    assert rep.alpha_mode == "BLEND"
    assert rep.has_alpha_texture is True
    assert rep.max_texture_width == 1024
    assert set(rep.pbr_maps) == {"base_color", "metallic_roughness", "normal"}

    # Verify TANGENT .w handedness values survived intact
    j, b = _parse_glb(out.read_bytes())
    prim = j["meshes"][0]["primitives"][0]
    t_acc = j["accessors"][prim["attributes"]["TANGENT"]]
    raw_t, dt_t, cc_t = _read_accessor_raw_rows(t_acc, j["bufferViews"], b)
    tan_out = _decode_accessor_float32(raw_t, dt_t, cc_t)
    unique_w = {round(float(w), 1) for w in np.unique(tan_out[:, 3])}
    assert unique_w.issubset({-1.0, 1.0}) and len(unique_w) == 2


def test_meshoptimizer_configurable_error_limit_and_pyfqmr_fallback(tmp_path: Path) -> None:
    from src.assets.meshopt_simplifier import is_meshoptimizer_available

    if not is_meshoptimizer_available():
        pytest.skip("libmeshoptimizer.so not available in local host test environment")

    master = _build_uv_split_sphere_with_tangents(tmp_path / "master_err.glb", subdivisions=6, tex_size=512)

    tight_out = tmp_path / "tight.glb"
    tight = generate_export_preset(master, tight_out, "web_50k_1k", backend="meshoptimizer", target_error=0.0005)

    loose_out = tmp_path / "loose.glb"
    loose = generate_export_preset(master, loose_out, "web_50k_1k", backend="meshoptimizer", target_error=0.05)

    assert tight["result_error"] <= 0.0005 + 1e-6
    assert tight["face_count"] >= loose["face_count"]
    assert loose["target_met"] is True

    py_out = tmp_path / "pyfqmr.glb"
    py_info = generate_export_preset(master, py_out, "web_50k_1k", backend="pyfqmr")
    assert py_info["simplification_backend"] == "pyfqmr"
    assert py_info["target_met"] is True

