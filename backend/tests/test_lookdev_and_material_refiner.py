from __future__ import annotations

import hashlib
import io
import json
import struct
from pathlib import Path

import numpy as np
import trimesh
from fastapi.testclient import TestClient
from PIL import Image

from src.assets.glb_validator import CHUNK_BIN, CHUNK_JSON, GLTF_MAGIC, validate_glb_file
from src.assets.material_refiner import refine_glb_materials
from src.config import StudioPaths
from src.db import StudioDB
from src.main import create_app


def _build_architectural_glb(path: Path, *, alpha_mode: str = "OPAQUE", mat_name: str = "FacadePBR") -> Path:
    box = trimesh.creation.box(extents=(1.0, 1.4, 0.8))
    uv = np.zeros((len(box.vertices), 2), dtype=np.float64)
    uv[:, 0] = (box.vertices[:, 0] + 0.5) * 0.9
    uv[:, 1] = (box.vertices[:, 1] + 0.7) * 0.6

    # Paint half dark recesses (windows) and half bright concrete wall
    albedo_arr = np.full((128, 128, 4), [200, 190, 175, 255], dtype=np.uint8)
    albedo_arr[24:72, 24:72] = [20, 22, 26, 140 if alpha_mode == "BLEND" else 255]
    albedo = Image.fromarray(albedo_arr, mode="RGBA")

    mr_arr = np.full((128, 128, 3), [0, 180, 30], dtype=np.uint8)
    mr = Image.fromarray(mr_arr, mode="RGB")

    normal = Image.new("RGB", (128, 128), (128, 128, 255))
    occ = Image.new("RGB", (128, 128), (220, 220, 220))

    mat = trimesh.visual.material.PBRMaterial(
        name=mat_name,
        baseColorTexture=albedo,
        metallicRoughnessTexture=mr,
        normalTexture=normal,
        occlusionTexture=occ,
        alphaMode=alpha_mode,
    )
    box.visual = trimesh.visual.TextureVisuals(uv=uv, material=mat)
    path.write_bytes(trimesh.exchange.gltf.export_glb(box))
    return path


def _read_glb_json_and_bin(path: Path) -> tuple[dict, bytes]:
    data = path.read_bytes()
    magic, version, total_len = struct.unpack_from("<III", data, 0)
    assert magic == GLTF_MAGIC and version == 2 and total_len == len(data)
    offset = 12
    gltf_json = {}
    bin_chunk = b""
    while offset < total_len:
        clen, ctype = struct.unpack_from("<II", data, offset)
        offset += 8
        chunk = data[offset : offset + clen]
        offset += clen
        if ctype == CHUNK_JSON:
            gltf_json = json.loads(chunk.decode("utf-8"))
        elif ctype == CHUNK_BIN:
            bin_chunk = chunk
    return gltf_json, bin_chunk


def test_db_look_presets_and_job_looks_crud(tmp_path: Path) -> None:
    db = StudioDB(tmp_path / "studio.sqlite3")
    cfg = {"lighting": {"keyIntensity": 2.1}, "postProcessing": {"exposure": 1.25}}

    created = db.upsert_look_preset(
        preset_id="custom_test1",
        name="Dusk Brass",
        description="Warm architectural dusk",
        config=cfg,
    )
    assert created["id"] == "custom_test1"
    assert created["name"] == "Dusk Brass"
    assert created["config"]["lighting"]["keyIntensity"] == 2.1

    listed = db.list_look_presets()
    assert len(listed) == 1
    assert listed[0]["id"] == "custom_test1"

    job = db.create_job(
        job_id="job_1",
        status="COMPLETED",
        model="pixal3d",
        bg_mode="auto",
        params={},
        source_filename="building.png",
        source_image_path=str(tmp_path / "src.png"),
    )
    assert job["id"] == "job_1"

    saved_look = db.save_job_look("job_1", preset_id="golden_hour", config=cfg)
    assert saved_look["preset_id"] == "golden_hour"
    assert db.get_job_look("job_1")["config"]["postProcessing"]["exposure"] == 1.25

    assert db.delete_job_look("job_1") is True
    assert db.get_job_look("job_1") is None
    assert db.delete_look_preset("custom_test1") is True
    assert db.list_look_presets() == []


def test_material_refiner_preserves_master_geometry_and_bakes_extensions(tmp_path: Path) -> None:
    master = _build_architectural_glb(tmp_path / "master.glb", alpha_mode="BLEND", mat_name="WindowGlass")
    master_before = validate_glb_file(master, require_textures=True)
    out = tmp_path / "refined_materials.glb"

    info = refine_glb_materials(
        master,
        out,
        {
            "roughness_scale": 0.75,
            "roughness_offset": -0.05,
            "metalness_scale": 1.2,
            "metalness_offset": 0.1,
            "normal_strength": 1.4,
            "ao_map_intensity": 1.3,
            "specular_intensity": 1.25,
            "clearcoat": 0.35,
            "clearcoat_roughness": 0.1,
            "ior": 1.54,
            "sheen": 0.2,
            "albedo_brightness": 1.1,
            "albedo_contrast": 1.08,
            "albedo_saturation": 1.12,
            "albedo_warmth": 0.15,
            "glass_enabled": True,
            "glass_opacity": 0.32,
            "glass_roughness": 0.06,
            "glass_ior": 1.52,
            "glass_transmission": 0.7,
            "glass_tint_color": "#cce7ff",
            "glass_tint_strength": 0.4,
            "window_emissive_enabled": True,
            "window_emissive_color": "#ffcf87",
            "window_emissive_intensity": 2.4,
            "window_emissive_mode": "auto",
            "window_emissive_threshold": 0.25,
            "transparency_mode": "blend",
        },
    )

    assert out.exists()
    # Master GLB must be completely untouched
    master_after = validate_glb_file(master, require_textures=True)
    assert master_after.sha256 == master_before.sha256

    # Geometry & UVs preserved exactly
    refined_report = validate_glb_file(out, require_textures=True)
    assert refined_report.face_count == master_before.face_count
    assert refined_report.vertex_count == master_before.vertex_count
    assert refined_report.has_uvs is True
    assert "emissive" in refined_report.pbr_maps
    assert info["preset"] == "refined_materials"

    gltf_json, _ = _read_glb_json_and_bin(out)
    mat = gltf_json["materials"][0]
    exts = mat.get("extensions") or {}
    assert "KHR_materials_clearcoat" in exts
    assert "KHR_materials_specular" in exts
    assert "KHR_materials_sheen" in exts
    assert "KHR_materials_ior" in exts
    assert "KHR_materials_transmission" in exts
    assert "KHR_materials_emissive_strength" in exts
    assert exts["KHR_materials_emissive_strength"]["emissiveStrength"] == 2.4
    assert "emissiveTexture" in mat


def test_lookdev_api_endpoints_and_refine_materials_route(tmp_path: Path) -> None:
    paths = StudioPaths.from_env(root_override=tmp_path)
    app = create_app(paths)

    with TestClient(app) as client:
        mgr = app.state.manager
        (paths.assets_dir / "job_api").mkdir(parents=True, exist_ok=True)
        master = _build_architectural_glb(paths.assets_dir / "job_api" / "master.glb")
        master_sha = hashlib.sha256(master.read_bytes()).hexdigest()

        src_img = paths.uploads_dir / "job_api" / "source.png"
        src_img.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (64, 64), (150, 140, 130)).save(src_img)

        mgr.db.create_job(
            job_id="job_api",
            status="COMPLETED",
            model="pixal3d",
            bg_mode="auto",
            params={},
            source_filename="villa.png",
            source_image_path=str(src_img),
        )
        mgr.db.update_job("job_api", master_glb_path=str(master))

        boot = client.get("/api/bootstrap")
        assert boot.status_code == 200
        assert "custom_look_presets" in boot.json()

        # Custom Look Presets API
        create_res = client.post(
            "/api/look-presets",
            json={"name": "Studio Sunset", "description": "Warm rim", "config": {"lighting": {"keyIntensity": 2.2}}},
        )
        assert create_res.status_code == 200
        preset_id = create_res.json()["id"]

        list_res = client.get("/api/look-presets")
        assert list_res.status_code == 200
        assert any(p["id"] == preset_id for p in list_res.json())

        # Per-job Look persistence API
        put_look = client.put(
            "/api/jobs/job_api/look",
            json={"preset_id": preset_id, "config": {"postProcessing": {"exposure": 1.3}}},
        )
        assert put_look.status_code == 200
        get_look = client.get("/api/jobs/job_api/look")
        assert get_look.status_code == 200
        assert get_look.json()["preset_id"] == preset_id

        # Local CPU Material Refinement API
        refine_res = client.post(
            "/api/jobs/job_api/refine-materials",
            json={
                "roughness_scale": 0.85,
                "clearcoat": 0.25,
                "window_emissive_enabled": True,
                "window_emissive_intensity": 1.8,
            },
        )
        assert refine_res.status_code == 200
        refined_job = refine_res.json()
        assert "refined_materials" in refined_job["derivatives"]
        assert hashlib.sha256(master.read_bytes()).hexdigest() == master_sha

        glb_res = client.get("/api/jobs/job_api/glb?variant=refined_materials")
        assert glb_res.status_code == 200
        assert glb_res.content[:4] == b"glTF"

        del_res = client.delete(f"/api/look-presets/{preset_id}")
        assert del_res.status_code == 200


def test_material_refiner_untextured_shared_mr_and_surface_masks(tmp_path: Path) -> None:
    from src.assets.export_presets import generate_export_preset
    from src.assets.material_refiner import _pack_glb, _parse_glb

    master = _build_architectural_glb(tmp_path / "arch.glb", alpha_mode="OPAQUE", mat_name="FacadePBR")
    # Paint a green foliage patch at [0:24, 0:24] and inspect localized preservation
    gltf_json, bin_chunk = _parse_glb(master.read_bytes())
    bc_bv = gltf_json["bufferViews"][gltf_json["images"][0]["bufferView"]]
    bc_off, bc_len = int(bc_bv["byteOffset"]), int(bc_bv["byteLength"])
    with Image.open(io.BytesIO(bin_chunk[bc_off : bc_off + bc_len])) as im:
        arr = np.asarray(im.convert("RGBA")).copy()
    arr[0:24, 0:24] = [45, 160, 50, 255]  # foliage patch
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGBA").save(buf, format="PNG")
    new_bc = buf.getvalue()
    # Replace image 0 bytes cleanly
    new_bin = bytearray(bin_chunk)
    new_bin[bc_off : bc_off + bc_len] = new_bc
    # Actually repack via bv_payloads to stay 4-byte aligned
    bvs = gltf_json["bufferViews"]
    payloads = [bin_chunk[int(b.get("byteOffset", 0)) : int(b.get("byteOffset", 0)) + int(b.get("byteLength", 0))] for b in bvs]
    payloads[gltf_json["images"][0]["bufferView"]] = new_bc
    rebuilt_bin = bytearray()
    for idx, b in enumerate(bvs):
        while len(rebuilt_bin) % 4 != 0:
            rebuilt_bin.append(0)
        b["byteOffset"] = len(rebuilt_bin)
        b["byteLength"] = len(payloads[idx])
        rebuilt_bin.extend(payloads[idx])
    master.write_bytes(_pack_glb(gltf_json, bytes(rebuilt_bin)))

    out = tmp_path / "surface_masked.glb"
    info = refine_glb_materials(
        master,
        out,
        {
            "surface_overrides": {
                "foliage": {
                    "enabled": True,
                    "threshold": 0.5,
                    "softness": 0.2,
                    "brightness": 1.35,
                    "albedoTint": "#4ade80",
                    "albedoStrength": 0.6,
                    "roughnessOffset": 0.1,
                    "metalnessOffset": 0.0,
                },
                "windows": {
                    "enabled": True,
                    "threshold": 0.5,
                    "softness": 0.2,
                    "brightness": 1.0,
                    "albedoTint": "#ffcf87",
                    "albedoStrength": 0.0,
                    "roughnessOffset": -0.2,
                    "metalnessOffset": 0.0,
                    "emissiveColor": "#ffcf87",
                    "emissiveIntensity": 2.1,
                },
            }
        },
    )
    assert "foliage" in info["applied_options"]["surface_overrides_active"]
    assert "windows" in info["applied_options"]["surface_overrides_active"]

    # Check foliage patch brightened/tinted while unrelated concrete corner (100, 100) remained unchanged!
    out_json, out_bin = _parse_glb(out.read_bytes())
    out_bc_bv = out_json["bufferViews"][out_json["images"][0]["bufferView"]]
    with Image.open(io.BytesIO(out_bin[out_bc_bv["byteOffset"] : out_bc_bv["byteOffset"] + out_bc_bv["byteLength"]])) as oim:
        oarr = np.asarray(oim.convert("RGBA"))
    assert abs(int(oarr[100, 100, 0]) - 200) <= 2
    assert abs(int(oarr[100, 100, 1]) - 190) <= 2
    assert int(oarr[12, 12, 1]) > 160  # foliage brightened

    # Check glass transmission sets alphaMode=OPAQUE (never BLEND + transmission)
    glass_master = _build_architectural_glb(tmp_path / "glass.glb", alpha_mode="BLEND", mat_name="WindowGlass")
    glass_out = tmp_path / "glass_refined.glb"
    refine_glb_materials(
        glass_master,
        glass_out,
        {"glass_enabled": True, "glass_transmission": 0.72, "glass_roughness": 0.05, "transparency_mode": "blend"},
    )
    gjson, _ = _read_glb_json_and_bin(glass_out)
    gmat = gjson["materials"][0]
    assert gmat["alphaMode"] == "OPAQUE"
    assert gmat["extensions"]["KHR_materials_transmission"]["transmissionFactor"] == 0.72

    # Check export preset with look_config preserves KHR_materials_* extensions
    exp_out = tmp_path / "export_look.glb"
    exp_info = generate_export_preset(
        master,
        exp_out,
        "web_50k_1k",
        look_config={"materialRefinement": {"clearcoat": 0.4, "roughnessScale": 0.8}},
    )
    assert exp_info["includes_lookdev"] is True
    ejson, _ = _read_glb_json_and_bin(exp_out)
    assert "KHR_materials_clearcoat" in (ejson["materials"][0].get("extensions") or {})


def _replace_glb_base_color_alpha(glb_path: Path, alpha_arr: np.ndarray) -> None:
    from src.assets.material_refiner import _pack_glb, _parse_glb

    gltf_json, bin_chunk = _parse_glb(glb_path.read_bytes())
    bvs = gltf_json["bufferViews"]
    payloads = [
        bin_chunk[int(b.get("byteOffset", 0)) : int(b.get("byteOffset", 0)) + int(b.get("byteLength", 0))]
        for b in bvs
    ]
    img_bv = int(gltf_json["images"][0]["bufferView"])
    with Image.open(io.BytesIO(payloads[img_bv])) as im:
        rgba = np.asarray(im.convert("RGBA")).copy()
    rgba[..., 3] = alpha_arr
    buf = io.BytesIO()
    Image.fromarray(rgba, mode="RGBA").save(buf, format="PNG")
    payloads[img_bv] = buf.getvalue()

    rebuilt_bin = bytearray()
    for idx, bv in enumerate(bvs):
        while len(rebuilt_bin) % 4 != 0:
            rebuilt_bin.append(0)
        bv["byteOffset"] = len(rebuilt_bin)
        bv["byteLength"] = len(payloads[idx])
        rebuilt_bin.extend(payloads[idx])
    glb_path.write_bytes(_pack_glb(gltf_json, bytes(rebuilt_bin)))


def test_transparency_auto_fixes_noisy_blend_and_cutout_mask(tmp_path: Path) -> None:
    # 1. Noisy BLEND (<1.5% translucent) -> auto switches to OPAQUE
    noisy = _build_architectural_glb(tmp_path / "noisy.glb", alpha_mode="BLEND")
    noisy_alpha = np.full((128, 128), 255, dtype=np.uint8)
    noisy_alpha[0:8, 0:8] = 100  # 64 / 16384 = 0.39% (< 1.5%)
    _replace_glb_base_color_alpha(noisy, noisy_alpha)

    noisy_out = tmp_path / "noisy_fixed.glb"
    info_noisy = refine_glb_materials(noisy, noisy_out, {"transparency_mode": "auto"})
    assert info_noisy["alpha_mode"] == "OPAQUE"
    nj, _ = _read_glb_json_and_bin(noisy_out)
    assert nj["materials"][0]["alphaMode"] == "OPAQUE"

    # 2. Binary cutout alpha -> auto switches to MASK
    cutout = _build_architectural_glb(tmp_path / "cutout.glb", alpha_mode="BLEND")
    cut_alpha = np.full((128, 128), 255, dtype=np.uint8)
    cut_alpha[0:32, 0:32] = 0  # 6.25% hard cutout, 0% mid-alpha
    _replace_glb_base_color_alpha(cutout, cut_alpha)

    cut_out = tmp_path / "cutout_fixed.glb"
    info_cut = refine_glb_materials(cutout, cut_out, {"transparency_mode": "auto", "alpha_cutoff": 0.45})
    assert info_cut["alpha_mode"] == "MASK"
    cj, _ = _read_glb_json_and_bin(cut_out)
    assert cj["materials"][0]["alphaMode"] == "MASK"
    assert abs(cj["materials"][0]["alphaCutoff"] - 0.45) < 1e-4


def test_transparency_auto_separates_opaque_and_localized_glass_and_force_opaque(tmp_path: Path) -> None:
    # Build subdivided plane/grid spanning [0, 1]^2 UVs: left half opaque (alpha=255), right half glass (alpha=165)
    grid = trimesh.creation.box(extents=(1.0, 1.0, 0.2)).subdivide().subdivide()
    uv = np.column_stack([
        np.clip(grid.vertices[:, 0] + 0.5, 0.0, 1.0),
        np.clip(grid.vertices[:, 1] + 0.5, 0.0, 1.0),
    ])
    tex_rgba = np.full((128, 128, 4), [190, 180, 170, 255], dtype=np.uint8)
    tex_rgba[:, 64:128, :] = [140, 180, 200, 165]  # 50% glass region
    mat = trimesh.visual.material.PBRMaterial(
        name="StationMat",
        baseColorTexture=Image.fromarray(tex_rgba, mode="RGBA"),
        alphaMode="BLEND",
        doubleSided=True,
    )
    grid.visual = trimesh.visual.TextureVisuals(uv=uv, material=mat)
    master = tmp_path / "station_master.glb"
    master.write_bytes(trimesh.exchange.gltf.export_glb(grid, include_normals=True))
    master_sha = hashlib.sha256(master.read_bytes()).hexdigest()
    orig_rep = validate_glb_file(master, require_textures=True)

    # Auto mode separates into Opaque + Glass primitives sharing vertices, keeping total face count intact
    auto_out = tmp_path / "station_auto.glb"
    info_auto = refine_glb_materials(master, auto_out, {"transparency_mode": "auto"})
    assert hashlib.sha256(master.read_bytes()).hexdigest() == master_sha
    assert info_auto["transparency_report"]["materials_separated"] == 1
    assert info_auto["transparency_report"]["opaque_faces"] > 0
    assert info_auto["transparency_report"]["glass_faces"] > 0

    auto_rep = validate_glb_file(auto_out, require_textures=True)
    assert auto_rep.face_count == orig_rep.face_count
    assert auto_rep.primitive_count == 2

    aj, _ = _read_glb_json_and_bin(auto_out)
    assert aj["materials"][0]["alphaMode"] == "OPAQUE"
    assert aj["materials"][1]["alphaMode"] == "BLEND"
    assert aj["materials"][1]["doubleSided"] is False
    assert aj["materials"][0]["extras"]["openmesh_surface_role"] == "opaque"
    assert aj["materials"][1]["extras"]["openmesh_surface_role"] == "glass"
    assert aj["materials"][0]["name"].endswith("_Opaque")
    assert aj["materials"][1]["name"].endswith("_Glass")

    # Force Opaque overrides everything to single OPAQUE material
    opaque_out = tmp_path / "station_opaque.glb"
    info_op = refine_glb_materials(master, opaque_out, {"transparency_mode": "opaque"})
    assert info_op["alpha_mode"] == "OPAQUE"
    oj, _ = _read_glb_json_and_bin(opaque_out)
    assert oj["materials"][0]["alphaMode"] == "OPAQUE"


def test_transparency_speckle_reclamation_and_repair_endpoint(tmp_path: Path) -> None:
    from src.assets.alpha_material_fixer import repair_glb_transparency_file

    # Create a subdivided mesh with a large glass zone (right half) and an isolated tiny speckle (2 tris at UV ~ 0.1, 0.1)
    grid = trimesh.creation.box(extents=(1.0, 1.0, 0.2)).subdivide().subdivide()
    uv = np.column_stack([
        np.clip(grid.vertices[:, 0] + 0.5, 0.0, 1.0),
        np.clip(grid.vertices[:, 1] + 0.5, 0.0, 1.0),
    ])
    tex_rgba = np.full((128, 128, 4), [195, 185, 175, 255], dtype=np.uint8)
    tex_rgba[:, 70:128, :] = [140, 180, 200, 165]  # large glass zone
    tex_rgba[8:14, 8:14, :] = [140, 180, 200, 150]  # tiny isolated speckle on opaque wall

    mat = trimesh.visual.material.PBRMaterial(
        name="StationMat",
        baseColorTexture=Image.fromarray(tex_rgba, mode="RGBA"),
        alphaMode="BLEND",
        doubleSided=True,
    )
    grid.visual = trimesh.visual.TextureVisuals(uv=uv, material=mat)
    master = tmp_path / "speckled.glb"
    master.write_bytes(trimesh.exchange.gltf.export_glb(grid, include_normals=True))

    res = repair_glb_transparency_file(master, transparency_mode="auto", min_glass_component_tris=12)
    assert res["materials_separated"] == 1
    assert res["opaque_faces"] > 0 and res["glass_faces"] > 0
    # Re-running auto repair on already-separated GLB keeps opaque intact
    res2 = repair_glb_transparency_file(master, transparency_mode="auto", min_glass_component_tris=12)
    assert res2["glb_report"]["primitive_count"] == 2

    # Verify /repair-transparency API route
    paths = StudioPaths.from_env(root_override=tmp_path / "studio")
    app = create_app(paths)
    with TestClient(app) as client:
        mgr = app.state.manager
        src_img = tmp_path / "src.png"
        Image.new("RGB", (64, 64), (180, 180, 180)).save(src_img)
        job_dir = paths.assets_dir / "j_rep"
        job_dir.mkdir(parents=True, exist_ok=True)
        glb_path = job_dir / "master.glb"
        glb_path.write_bytes(trimesh.exchange.gltf.export_glb(grid, include_normals=True))
        mgr.db.create_job(
            job_id="j_rep",
            status="COMPLETED",
            model="pixal3d",
            bg_mode="auto",
            params={"alpha_mode": "AUTO"},
            source_filename="station.png",
            source_image_path=str(src_img),
        )
        mgr.db.update_job("j_rep", master_glb_path=str(glb_path))
        resp = client.post("/api/jobs/j_rep/repair-transparency", json={"transparency_mode": "auto"})
        assert resp.status_code == 200
        body = resp.json()
        assert body["metrics"]["transparency_report"]["materials_separated"] == 1

