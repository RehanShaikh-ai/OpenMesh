from __future__ import annotations

import hashlib
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import trimesh
from fastapi.testclient import TestClient
from PIL import Image

from src.assets.storage_manager import cleanup_storage, get_storage_breakdown
from src.config import CHECKPOINT_MANIFEST, StudioPaths
from src.db import StudioDB
from src.main import create_app
from src.preparation.hf_preflight import HuggingFaceManager


def _write_sample_glb(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    box = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
    uv = np.zeros((len(box.vertices), 2), dtype=np.float64)
    img = Image.new("RGBA", (64, 64), (115, 199, 178, 255))
    mat = trimesh.visual.material.PBRMaterial(baseColorTexture=img)
    box.visual = trimesh.visual.TextureVisuals(uv=uv, material=mat)
    path.write_bytes(trimesh.exchange.gltf.export_glb(box))


def test_storage_breakdown_and_safe_cleanup_preserves_assets(tmp_path: Path) -> None:
    paths = StudioPaths.from_env(tmp_path / "data")
    db = StudioDB(paths.db_file)

    # Create a completed job with master, derivative, and orphaned temp export
    job_id = "job_abc123"
    db.create_job(
        job_id=job_id,
        status="COMPLETED",
        model="pixal3d",
        source_filename="chair.png",
        source_image_path=str(paths.uploads_dir / job_id / "source.png"),
        bg_mode="auto",
        params={},
    )
    master_path = paths.assets_dir / job_id / "master.glb"
    deriv_path = paths.assets_dir / job_id / "game_100k_2k.glb"
    temp_export = paths.assets_dir / job_id / "_export_master_deadbeef1234.glb"
    temp_tmp = paths.assets_dir / job_id / "_tmp_deadbeef1234.glb"
    _write_sample_glb(master_path)
    _write_sample_glb(deriv_path)
    temp_export.write_bytes(b"T" * 4096)
    temp_tmp.write_bytes(b"X" * 2048)
    db.update_job(job_id, status="COMPLETED", master_glb_path=str(master_path))

    # Duplicate intermediate files across two completed jobs
    inter1 = paths.intermediates_cache_dir / "job_1" / "stage4_intermediates.pt.zst"
    inter2 = paths.intermediates_cache_dir / "job_2" / "stage4_intermediates.pt.zst"
    inter1.parent.mkdir(parents=True, exist_ok=True)
    inter2.parent.mkdir(parents=True, exist_ok=True)
    payload = b"ZSTD_STAGE4_PAYLOAD_" * 512
    inter1.write_bytes(payload)
    inter2.write_bytes(payload)

    # HF xet log file
    log_file = paths.cache_dir / "hf" / "xet" / "logs" / "xet_test.log"
    log_file.parent.mkdir(parents=True, exist_ok=True)
    log_file.write_text("transfer log", encoding="utf-8")

    before = get_storage_breakdown(paths, db)
    assert before["counts"]["master_assets"] == 1
    assert before["counts"]["derivative_exports"] == 1
    assert before["counts"]["temp_exports"] == 2
    assert before["reclaimable_breakdown"]["temp_exports"] == 6144
    assert before["reclaimable_breakdown"]["hf_logs"] == len("transfer log")
    assert before["reclaimable_breakdown"]["duplicate_intermediates"] == len(payload)

    res = cleanup_storage(
        paths,
        db,
        actions=["temp_exports", "hf_logs", "deduplicate_intermediates"],
    )
    assert not temp_export.exists()
    assert not temp_tmp.exists()
    assert not log_file.exists()
    assert master_path.exists()
    assert deriv_path.exists()
    assert inter1.exists()
    assert inter2.exists()
    # Both intermediate files remain readable, and on same FS share inode when hardlinked
    assert inter1.read_bytes() == payload
    assert inter2.read_bytes() == payload
    assert res["reclaimed_bytes"] >= 6144 + len("transfer log")


def test_hf_download_cleans_duplicate_hf_hub_blob(tmp_path: Path) -> None:
    paths = StudioPaths.from_env(tmp_path / "data")
    hf_mgr = HuggingFaceManager(paths)

    fake_bytes = b"BIREFNET_WEIGHTS_TEST" * 100
    fake_sha = hashlib.sha256(fake_bytes).hexdigest()
    spec = next(s for s in CHECKPOINT_MANIFEST if s.key == "birefnet")
    patched_spec = type(spec)(
        key=spec.key,
        repo_id=spec.repo_id,
        repo_filename=spec.repo_filename,
        comfy_subdir=spec.comfy_subdir,
        local_filename=spec.local_filename,
        size_bytes=len(fake_bytes),
        sha256=fake_sha,
        license_name=spec.license_name,
        required_for=spec.required_for,
    )
    patched_manifest = tuple(patched_spec if s.key == "birefnet" else s for s in CHECKPOINT_MANIFEST)

    blob_path = paths.cache_dir / "hf_hub" / "models--Comfy-Org--BiRefNet" / "blobs" / "abc123"
    blob_path.parent.mkdir(parents=True, exist_ok=True)
    blob_path.write_bytes(fake_bytes)

    snap_link = paths.cache_dir / "hf_hub" / "models--Comfy-Org--BiRefNet" / "snapshots" / "rev1" / "birefnet.safetensors"
    snap_link.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.symlink(blob_path, snap_link)
        dl_ret = str(snap_link)
    except OSError:
        dl_ret = str(blob_path)

    dest = paths.birefnet_dir / "birefnet.safetensors"
    with patch("src.preparation.hf_preflight.CHECKPOINT_MANIFEST", patched_manifest), patch(
        "src.preparation.hf_preflight.hf_hub_download", return_value=dl_ret
    ):
        out = hf_mgr._download_spec_sync("birefnet", dest)

    assert out == dest
    assert dest.exists()
    assert dest.read_bytes() == fake_bytes
    assert not blob_path.exists()


def test_download_glb_cleans_temp_export_after_response(tmp_path: Path) -> None:
    app = create_app(paths=StudioPaths.from_env(tmp_path / "data"))
    with TestClient(app) as client:
        mgr = app.state.manager
        job_id = "job_dl_cleanup"
        master_path = mgr.paths.assets_dir / job_id / "master.glb"
        _write_sample_glb(master_path)
        mgr.db.create_job(
            job_id=job_id,
            status="COMPLETED",
            model="pixal3d",
            source_filename="vase.png",
            source_image_path=str(mgr.paths.uploads_dir / job_id / "source.png"),
            bg_mode="auto",
            params={},
        )
        mgr.db.update_job(job_id, status="COMPLETED", master_glb_path=str(master_path))
        mgr.db.save_job_transform(
            job_id,
            {
                "pivot_mode": "bottom_center",
                "rotation_deg": [0.0, 45.0, 0.0],
                "translation": [0.0, 0.0, 0.0],
                "scale": [1.0, 1.0, 1.0],
                "uniform_scale": True,
            },
        )

        resp = client.get(f"/api/jobs/{job_id}/glb?variant=master&download=true&apply_transform=true")
        assert resp.status_code == 200
        assert len(resp.content) > 100
        # Temporary _export_*.glb should be unlinked by BackgroundTasks after streaming
        leftover_exports = list((mgr.paths.assets_dir / job_id).glob("_export_*.glb"))
        assert leftover_exports == []
        # Master GLB must remain intact
        assert master_path.exists()

        # Storage breakdown & cleanup endpoints respond cleanly
        bd = client.get("/api/storage/breakdown")
        assert bd.status_code == 200
        assert bd.json()["counts"]["master_assets"] == 1
        cl = client.post("/api/storage/cleanup", json={"actions": ["temp_exports"]})
        assert cl.status_code == 200
