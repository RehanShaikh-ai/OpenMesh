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
