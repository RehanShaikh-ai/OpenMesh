from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from src.config import StudioPaths
from src.db import StudioDB
from src.main import create_app


def test_balanced_trellis_approval_persists_current_settings(tmp_path: Path) -> None:
    paths = StudioPaths.from_env(root_override=tmp_path)
    app = create_app(paths)
    cutout = tmp_path / "cutout.png"
    cutout.touch()
    with TestClient(app) as client:
        db = app.state.manager.db
        db.create_job(
            job_id="train", status="AWAITING_CUTOUT_APPROVAL", model="trellis2", bg_mode="auto",
            params={"_preset_id": "architectural", "geometry_profile": "hard_surface", "crease_angle": 40,
                    "uv_padding": 4, "_multiview_excluded": ["left"]},
            source_filename="train.png", source_image_path=str(cutout), cutout_image_path=str(cutout),
        )
        balanced = {
            "_preset_id": "balanced", "_preset_name": "Balanced", "_preset_modified": False,
            "resolution": 1280, "texture_size": 2048, "target_faces": 500_000,
            "geometry_profile": "default", "crease_angle": 180, "uv_padding": 1,
        }
        response = client.post("/api/jobs/train/enqueue", json={"model": "trellis2", "params": balanced})
        assert response.status_code == 200, response.text
        assert db.get_job("train")["params"] == {**balanced, "_multiview_excluded": ["left"]}


def test_hard_surface_is_rejected_for_new_work_and_history_is_preserved(tmp_path: Path) -> None:
    paths = StudioPaths.from_env(root_override=tmp_path)
    app = create_app(paths)
    cutout = tmp_path / "cutout.png"
    cutout.write_bytes(b"reference")
    historical_glb = tmp_path / "master.glb"
    historical_glb.write_bytes(b"historical master")
    hard_surface = {"geometry_profile": "hard_surface"}
    with TestClient(app) as client:
        db = app.state.manager.db
        for job_id, status, params in (
            ("waiting", "AWAITING_CUTOUT_APPROVAL", {**hard_surface, "_geometry_profile_override": "hard_surface"}),
            ("history", "COMPLETED", hard_surface),
        ):
            db.create_job(job_id=job_id, status=status, model="pixal3d", bg_mode="auto", params=params,
                          source_filename="cutout.png", source_image_path=str(cutout), cutout_image_path=str(cutout))
        db.update_job("history", master_glb_path=str(historical_glb))
        history = db.get_job("history")

        for path, payload in (
            ("/api/jobs/waiting/enqueue", {}),
            ("/api/jobs/history/reprocess", {"params": {}}),
            ("/api/jobs/history/retry", {"enqueue": False}),
        ):
            response = client.post(path, json=payload)
            assert response.status_code == 400, response.text
            assert "known topology issues" in response.json()["detail"]

        response = client.patch("/api/jobs/waiting/overrides", json={"params": hard_surface})
        assert response.status_code == 400
        batch = client.post("/api/jobs/batch-approve", json={
            "job_ids": ["waiting"], "shared_params": {"geometry_profile": "default"},
        }).json()
        assert batch["count"] == 0
        assert "known topology issues" in batch["skipped"][0]["reason"]

        assert db.get_job("history") == history
        assert historical_glb.read_bytes() == b"historical master"
        assert len(db.list_jobs()) == 2


def test_db_generation_presets_crud_and_default_clearing(tmp_path: Path) -> None:
    db = StudioDB(tmp_path / "studio.sqlite3")
    preset = db.upsert_generation_preset(
        preset_id="gen_custom_amanah",
        name="Amanah",
        description="Amanah architectural standard",
        compatible_models=["pixal3d", "pixal3d_multiview"],
        params={"resolution": 1536, "texture_size": 4096, "max_num_tokens": 98304},
    )
    assert preset["name"] == "Amanah"
    assert preset["compatible_models"] == ["pixal3d", "pixal3d_multiview"]

    db.update_settings(default_generation_preset_id="gen_custom_amanah")
    assert db.get_settings()["default_generation_preset_id"] == "gen_custom_amanah"

    # Deleting default preset clears default_generation_preset_id cleanly
    assert db.delete_generation_preset("gen_custom_amanah") is True
    assert db.get_settings()["default_generation_preset_id"] is None
    assert db.list_generation_presets() == []


def test_generation_presets_api_lifecycle(tmp_path: Path) -> None:
    app = create_app(StudioPaths.from_env(root_override=tmp_path))
    with TestClient(app) as client:
        # 1. Create custom Amanah preset and set as default
        create_res = client.post(
            "/api/generation-presets",
            json={
                "name": "Amanah",
                "description": "High-precision architectural preset",
                "compatible_models": ["pixal3d", "trellis2"],
                "params": {
                    "resolution": 1536,
                    "texture_size": 4096,
                    "max_num_tokens": 98304,
                    "target_faces": 1000000,
                    "geometry_profile": "hard_surface",
                },
                "set_as_default": True,
            },
        )
        assert create_res.status_code == 200
        amanah = create_res.json()
        pid = amanah["id"]
        assert amanah["name"] == "Amanah"

        boot = client.get("/api/bootstrap").json()
        assert boot["settings"]["default_generation_preset_id"] == pid
        assert any(p["id"] == pid for p in boot["custom_generation_presets"])

        # 2. Rename & update
        upd_res = client.put(
            f"/api/generation-presets/{pid}",
            json={
                "name": "Amanah v2",
                "description": "Updated description",
                "compatible_models": ["pixal3d", "pixal3d_multiview", "trellis2"],
                "params": {"resolution": 1536, "texture_size": 4096, "max_num_tokens": 131072},
            },
        )
        assert upd_res.status_code == 200
        assert upd_res.json()["name"] == "Amanah v2"
        assert upd_res.json()["params"]["max_num_tokens"] == 131072

        # 3. Reject forbidden quantized patterns
        bad_res = client.post(
            "/api/generation-presets",
            json={
                "name": "Bad Quant",
                "params": {"checkpoint": "trellis2_fp8_quantized"},
            },
        )
        assert bad_res.status_code == 400

        # 4. Import presets batch
        imp_res = client.post(
            "/api/generation-presets/import",
            json={
                "presets": [
                    {
                        "name": "Imported Studio",
                        "description": "From JSON",
                        "compatible_models": ["pixal3d"],
                        "params": {"resolution": 1280, "texture_size": 2048},
                    }
                ]
            },
        )
        assert imp_res.status_code == 200
        assert len(imp_res.json()) == 1

        # 5. Clear default via PATCH /api/settings with explicit null
        clr_res = client.patch("/api/settings", json={"default_generation_preset_id": None})
        assert clr_res.status_code == 200
        assert clr_res.json()["default_generation_preset_id"] is None

        # 6. Delete preset
        del_res = client.delete(f"/api/generation-presets/{pid}")
        assert del_res.status_code == 200
        assert all(p["id"] != pid for p in client.get("/api/generation-presets").json())
