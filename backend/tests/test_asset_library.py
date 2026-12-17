from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from src.config import StudioPaths
from src.main import create_app


def _seed_job(paths: StudioPaths, mgr, job_id: str, status: str, filename: str = "station.png", payload_size: int = 1024):
    up_dir = paths.uploads_dir / job_id
    up_dir.mkdir(parents=True, exist_ok=True)
    src = up_dir / filename
    Image.new("RGB", (32, 32), (160, 160, 160)).save(src)
    cut = up_dir / "cutout.png"
    Image.new("RGBA", (32, 32), (160, 160, 160, 255)).save(cut)
    job = mgr.db.create_job(
        job_id=job_id,
        status=status,
        model="pixal3d",
        bg_mode="auto",
        params={"resolution": 1024, "texture_size": 2048},
        source_filename=filename,
        source_image_path=str(src),
        cutout_image_path=str(cut),
    )
    if status == "COMPLETED":
        adir = paths.assets_dir / job_id
        adir.mkdir(parents=True, exist_ok=True)
        glb = adir / "master.glb"
        glb.write_bytes(b"x" * payload_size)
        job = mgr.db.update_job(job_id, master_glb_path=str(glb))
    return job


def test_asset_library_metadata_collections_and_active_protection(tmp_path: Path) -> None:
    paths = StudioPaths.from_env(root_override=tmp_path)
    app = create_app(paths)
    with TestClient(app) as client:
        mgr = app.state.manager
        _seed_job(paths, mgr, "j_done", "COMPLETED", "station.png", payload_size=4096)
        _seed_job(paths, mgr, "j_fail", "FAILED", "bad.png")
        _seed_job(paths, mgr, "j_cancel", "CANCELLED", "old.png")
        _seed_job(paths, mgr, "j_run", "RUNNING", "active.png")
        _seed_job(paths, mgr, "j_queue", "QUEUED", "queued.png")

        # Collections CRUD
        col_r = client.post("/api/collections", json={"name": "Architecture", "color": "#38bdf8"})
        assert col_r.status_code == 200
        col_id = col_r.json()["id"]
        assert client.patch(f"/api/collections/{col_id}", json={"name": "Rail Stations"}).json()["name"] == "Rail Stations"

        # Rename, favorite, archive, assign collection
        p_r = client.patch(
            "/api/jobs/j_done",
            json={
                "display_name": "Central Station v1",
                "is_favorite": True,
                "collection_id": col_id,
            },
        )
        assert p_r.status_code == 200
        assert p_r.json()["display_name"] == "Central Station v1"
        assert p_r.json()["is_favorite"] is True
        assert p_r.json()["collection_id"] == col_id

        # Active job delete protection -> 409 Conflict
        del_run = client.delete("/api/jobs/j_run")
        assert del_run.status_code == 409
        del_queue = client.delete("/api/jobs/j_queue")
        assert del_queue.status_code == 409

        # Bulk action skips active jobs
        bulk = client.post("/api/jobs/bulk", json={"job_ids": ["j_run", "j_done"], "action": "delete"})
        assert bulk.status_code == 200
        assert bulk.json()["skipped_active"] == ["j_run"]
        assert bulk.json()["deleted_ids"] == ["j_done"]
        assert not (paths.assets_dir / "j_done").exists()

        # Storage summary & failed/cancelled cleanup
        checkpoint_dir = paths.intermediates_cache_dir / "j_run"
        checkpoint_dir.mkdir(parents=True)
        (checkpoint_dir / "stage.bin").write_bytes(b"saved cache")
        st = client.get("/api/library/storage").json()
        assert st["checkpoint_bytes"] == st["per_job_checkpoint_bytes"]["j_run"] == len(b"saved cache")
        assert st["total_bytes"] == st["assets_bytes"] + st["uploads_bytes"] + st["checkpoint_bytes"]
        assert st["failed_cancelled_count"] == 2
        assert st["active_count"] == 2
        assert st["failed_cancelled_bytes"] > 0

        cl = client.post("/api/library/cleanup").json()
        assert cl["deleted_count"] == 2
        assert set(cl["deleted_ids"]) == {"j_fail", "j_cancel"}

        # Active jobs remain untouched
        boot = client.get("/api/bootstrap").json()
        remaining_ids = {j["id"] for j in boot["jobs"]}
        assert remaining_ids == {"j_run", "j_queue"}
        assert len(boot["collections"]) == 1

        # Retry creates a new grouped version linked via asset_group_id & parent_job_id
        retry_r = client.post("/api/jobs/j_run/retry", json={"enqueue": False})
        assert retry_r.status_code == 200
        retried = retry_r.json()
        assert retried["parent_job_id"] == "j_run"
        assert retried["asset_group_id"] == "j_run"
        assert retried["status"] == "AWAITING_CUTOUT_APPROVAL"

        # Delete collection clears references cleanly
        assert client.delete(f"/api/collections/{col_id}").status_code == 200
