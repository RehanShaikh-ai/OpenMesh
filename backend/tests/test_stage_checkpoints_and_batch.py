from __future__ import annotations

import asyncio
import hashlib
import io
import json
import os
import re
import time
from pathlib import Path
from typing import Any, AsyncIterator

import numpy as np
import pytest
import trimesh
from fastapi.testclient import TestClient
from PIL import Image

from src.assets.intermediate_cache import IntermediateCacheManager, benchmark_compression, compute_params_hash
from src.config import StudioPaths
from src.main import create_app
from src.runtime.colab_cli import ColabCLI, ColabCLIError, TransferMetrics, UsageInfo
from src.runtime.manager import StudioManager


def _make_sample_glb_bytes() -> tuple[bytes, str]:
    box = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
    uv = np.zeros((len(box.vertices), 2), dtype=np.float64)
    img = Image.new("RGB", (64, 64), (160, 180, 210))
    mat = trimesh.visual.material.PBRMaterial(baseColorTexture=img)
    box.visual = trimesh.visual.TextureVisuals(uv=uv, material=mat)
    data = trimesh.exchange.gltf.export_glb(box)
    return data, hashlib.sha256(data).hexdigest()


def _make_png_bytes(color: tuple[int, int, int, int] = (200, 120, 60, 255)) -> bytes:
    rgba = np.zeros((64, 64, 4), dtype=np.uint8)
    rgba[16:48, 16:48] = list(color)
    buf = io.BytesIO()
    Image.fromarray(rgba, mode="RGBA").save(buf, format="PNG")
    return buf.getvalue()


class _CheckpointResumeFakeColabCLI(ColabCLI):
    """Fake multi-session Colab CLI that emits compressed stage checkpoints and simulates worker-1 loss."""

    def __init__(self, paths: StudioPaths, ckpt_payload: bytes) -> None:
        super().__init__(paths)
        self.ckpt_payload = ckpt_payload
        self.ckpt_sha = hashlib.sha256(ckpt_payload).hexdigest()
        self.sessions: dict[str, str] = {}
        self.specs_by_session: dict[str, list[dict[str, Any]]] = {}
        self.uploaded_files: list[tuple[str, str]] = []
        self.kill_session_after_stage3: str | None = "openmesh-1"
        self.glb_bytes, self.glb_sha = _make_sample_glb_bytes()

    def is_installed(self) -> bool:
        return True

    async def get_usage(self) -> UsageInfo:
        return UsageInfo(balance=100.0, burn_rate_per_hour=4.82, raw_text="Balance: 100.00 CU")

    async def list_sessions(self) -> list[dict[str, str]]:
        return [{"name": s, "raw": f"{s} {g}"} for s, g in sorted(self.sessions.items())]

    async def has_session(self, session_name: str) -> bool:
        return session_name in self.sessions

    async def create_session(self, session_name: str, gpu: str) -> str:
        self.sessions[session_name] = gpu
        return f"Created {session_name}"

    async def stop_session_verified(self, session_name: str, *, max_attempts: int = 3) -> bool:
        self.sessions.pop(session_name, None)
        return True

    async def upload_file(self, session_name: str, local_path: Path, remote_path: str, *, timeout: float = 900.0) -> TransferMetrics:
        self.uploaded_files.append((session_name, remote_path))
        if remote_path.endswith("/spec.json"):
            self.specs_by_session.setdefault(session_name, []).append(
                json.loads(local_path.read_text(encoding="utf-8"))
            )
        sz = local_path.stat().st_size
        return TransferMetrics(size_bytes=sz, elapsed_seconds=0.01, speed_mbps=50.0)

    async def download_file(self, session_name: str, remote_path: str, local_path: Path, *, retries: int = 3, timeout: float = 900.0) -> TransferMetrics:
        local_path.parent.mkdir(parents=True, exist_ok=True)
        if remote_path.endswith(".glb"):
            local_path.write_bytes(self.glb_bytes)
            sz = len(self.glb_bytes)
        else:
            local_path.write_bytes(self.ckpt_payload)
            sz = len(self.ckpt_payload)
        return TransferMetrics(size_bytes=sz, elapsed_seconds=0.02, speed_mbps=round((sz / 1_000_000.0) / 0.02, 2))

    async def exec_python(self, session_name: str, code: str, *, timeout: float = 300.0) -> str:
        if "bundle.sha256" in code:
            return '__OM_PROBE__:{"sha": ""}\n'
        if "bootstrap_entry.py" in code:
            return '__OM_BOOTSTRAP__:{"ok": true, "measured_hf_download_mbps": 120.0, "hardware": {"gpu_name": "NVIDIA L4", "gpu_util_pct": 5, "vram_used_mb": 1200, "vram_total_mb": 23034}}\n'
        if "job_runner.py', 'start'" in code:
            spec = self.specs_by_session[session_name][-1]
            return "__OM_RUNNER__:" + json.dumps({"started": True, "pid": 7777, "prompt_id": spec["prompt_id"]}) + "\n"
        if "job_runner.py" in code and "health" in code:
            return '__OM_RUNNER__:{"comfy_healthy": true, "hardware": {"gpu_name": "NVIDIA L4", "gpu_util_pct": 5, "vram_used_mb": 1200, "vram_total_mb": 23034}}\n'
        return ""

    async def stream_exec_python(self, session_name: str, code: str) -> AsyncIterator[str]:
        m = re.search(r"'([0-9a-f]{12})'", code)
        job_id = m.group(1) if m else "unknown"
        spec = self.specs_by_session[session_name][-1]

        if session_name == self.kill_session_after_stage3 and not spec.get("resume_from_stage"):
            yield '__OM_EVENT__:' + json.dumps({
                "seq": 1,
                "type": "stage_checkpoint_ready",
                "stage": "stage3_shape_hr",
                "filename": "stage3_shape_hr.pt.zst",
                "remote_path": f"/content/openmesh/jobs/{job_id}/checkpoints/stage3_shape_hr.pt.zst",
                "compression": "zstd",
                "raw_bytes": len(self.ckpt_payload) * 3,
                "compressed_bytes": len(self.ckpt_payload),
                "sha256": self.ckpt_sha,
                "message": "Checkpoint ready: stage3_shape_hr",
            })
            # Give local background sync task a moment to finish before killing session
            await asyncio.sleep(0.15)
            self.sessions.pop(session_name, None)
            raise ColabCLIError("Session terminated unexpectedly")

        await asyncio.sleep(0.05)
        yield '__OM_EVENT__:' + json.dumps({
            "seq": 2,
            "type": "job_completed",
            "message": "Resumed & completed",
            "remote_glb_path": f"/content/openmesh/jobs/{job_id}/master.glb",
            "glb_size_bytes": len(self.glb_bytes),
            "glb_sha256": self.glb_sha,
            "worker_telemetry": {"diffusion_checkpoint": "pixal3d_bf16.safetensors", "effective_resolution": 1536},
        })


@pytest.mark.asyncio
@pytest.mark.parametrize("filename", ["stage4_intermediates.pt.zst", "intermediates.pt"])
async def test_reprocess_restores_source_cache_on_another_worker(tmp_path: Path, filename: str) -> None:
    paths = StudioPaths.from_env(tmp_path)
    payload = b"sample Stage 4 payload"
    cli = _CheckpointResumeFakeColabCLI(paths, payload)
    mgr = StudioManager(paths, Path(__file__).resolve().parents[1] / "worker_payload", cli=cli)
    source_id = "0123456789ab"
    src = mgr.db.create_job(
        job_id=source_id, status="COMPLETED", model="trellis2", bg_mode="auto",
        params={"geometry_profile": "hard_surface", "crease_angle": 40, "uv_padding": 4, "seed": 12},
        source_filename="train.png", source_image_path=str(tmp_path / "train.png"),
    )
    mgr.db.update_job(source_id, worker_session_name="openmesh-1")
    with pytest.raises(ValueError, match="Restore the source job's cache"):
        mgr.reprocess_job_from_cache(source_id, {"geometry_profile": "default"})
    assert mgr.with_cache_availability(src)["can_reprocess_from_cache"] is False
    assert mgr.db.count_queued_or_inflight() == 0

    cache_file = mgr.intermediate_cache.stage_file_path(source_id, filename)
    cache_file.write_bytes(payload)
    if filename.startswith("stage4_intermediates"):
        mgr.intermediate_cache.verify_and_register_checkpoint(
            source_id, "stage4_intermediates", cache_file, raw_bytes=len(payload), compressed_bytes=len(payload), compression="zstd",
            sha256=cli.ckpt_sha, transfer_seconds=1, model="trellis2", params_hash=compute_params_hash("trellis2", src["params"]),
        )
    new = mgr.reprocess_job_from_cache(source_id, {"geometry_profile": "default"})
    assert new["parent_job_id"] == source_id
    assert new["params"]["seed"] == 12
    assert new["params"]["geometry_profile"] == "default"
    assert "crease_angle" not in new["params"] and "uv_padding" not in new["params"]
    assert source_id in mgr.cache_cleanup_protected_ids()

    mgr.db.update_worker("worker-2", status="ACTIVE_IDLE", session_name="openmesh-2")
    claimed = mgr.db.claim_next_queued_job_for_worker("worker-2", "openmesh-2", [])
    assert claimed and claimed["id"] == new["id"]
    upload = cli.upload_file
    exec_python = cli.exec_python
    spec_upload_attempts = 0

    async def upload_with_transient_failure(session_name: str, local_path: Path, remote_path: str, *, timeout: float = 900.0) -> TransferMetrics:
        nonlocal spec_upload_attempts
        if remote_path.endswith("/spec.json"):
            spec_upload_attempts += 1
            if spec_upload_attempts == 1:
                if filename == "intermediates.pt":
                    await upload(session_name, local_path, remote_path, timeout=timeout)
                raise ColabCLIError("Transient spec upload timeout")
        return await upload(session_name, local_path, remote_path, timeout=timeout)

    async def verify_after_timeout(session_name: str, code: str, *, timeout: float = 300.0) -> str:
        if filename == "intermediates.pt" and "__OM_CONTROL_FILE_VERIFIED__" in code:
            return "__OM_CONTROL_FILE_VERIFIED__"
        return await exec_python(session_name, code, timeout=timeout)

    cli.upload_file = upload_with_transient_failure
    cli.exec_python = verify_after_timeout
    await mgr._execute_or_resume_job("worker-2", claimed, is_resume=False)

    remote_dir = f"/content/openmesh/jobs/{new['id']}/checkpoints"
    assert spec_upload_attempts == (1 if filename == "intermediates.pt" else 2)
    assert ("openmesh-2", f"{remote_dir}/{filename}") in cli.uploaded_files
    spec = cli.specs_by_session["openmesh-2"][0]
    assert spec["source_cache_dir"] == remote_dir
    assert spec["source_cache"] == {"filename": filename, "sha256": cli.ckpt_sha}
    assert spec["workflow_mode"] == "reprocess" and spec["checkpoints"] == []
    assert not any(path.endswith("/cutout.png") for _, path in cli.uploaded_files)
    completed = mgr.db.get_job(new["id"])
    assert completed["status"] == "COMPLETED", completed["error_message"]
    assert mgr.with_cache_availability(completed)["can_reprocess_from_cache"] is True
    assert mgr.reprocess_job_from_cache(new["id"], {"geometry_profile": "organic"})["params"]["_source_cache_job_id"] == source_id

    legacy = {**completed, "params": {"_source_cache_dir": f"/content/openmesh/jobs/{source_id}/cache"}}
    assert mgr.with_cache_availability(legacy)["can_reprocess_from_cache"] is True
    cache_file.unlink()
    assert mgr.with_cache_availability(completed)["can_reprocess_from_cache"] is False
    with pytest.raises(ValueError, match="cache is missing"):
        await mgr._restore_reprocess_cache(completed, "openmesh-2", remote_dir)


def test_compression_benchmark_and_cache_retention_cleanup(tmp_path: Path) -> None:
    paths = StudioPaths.from_env(tmp_path / "data")
    from src.db import StudioDB

    db = StudioDB(paths.db_file)
    cache_mgr = IntermediateCacheManager(paths, db)

    # Highly compressible tensor-like payload
    sample = (b"\x00\x01\x02\x03" * 65536)
    bench = benchmark_compression(sample)
    assert bench["raw_bytes"] == len(sample)
    assert bench["compressed_bytes"] < bench["raw_bytes"]
    assert bench["compression_ratio"] > 5.0
    assert bench["compress_mbps"] > 0

    # Create 2 jobs with local synced checkpoints; one is active (protected), one is old (expired)
    for jid, old_ts in (("job_old", time.time() - 30 * 86400), ("job_active", time.time() - 30 * 86400)):
        db.create_job(
            job_id=jid,
            status="COMPLETED" if jid == "job_old" else "RUNNING",
            model="pixal3d",
            bg_mode="auto",
            params={"resolution": 1536},
            source_filename=f"{jid}.png",
            source_image_path=str(tmp_path / f"{jid}.png"),
        )
        fp = cache_mgr.stage_file_path(jid, "stage3_shape_hr.pt.zst")
        fp.write_bytes(sample[:4096])
        cache_mgr.verify_and_register_checkpoint(
            jid,
            "stage3_shape_hr",
            fp,
            raw_bytes=16384,
            compressed_bytes=4096,
            compression="zstd",
            sha256=hashlib.sha256(sample[:4096]).hexdigest(),
            transfer_seconds=0.05,
            model="pixal3d",
            params_hash=compute_params_hash("pixal3d", {"resolution": 1536}),
        )
        os.utime(fp, (old_ts, old_ts))
        os.utime(cache_mgr.job_cache_dir(jid) / "manifest.json", (old_ts, old_ts))

    summary_before = cache_mgr.get_cache_summary()
    assert summary_before["job_count"] == 2
    assert summary_before["stage_count"] == 2

    cleaned = cache_mgr.cleanup_cache(
        mode="expired",
        retention_days=14,
        max_cache_gb=20.0,
        active_job_ids={"job_active"},
    )
    assert "job_old" in cleaned["deleted_jobs"]
    assert "job_active" not in cleaned["deleted_jobs"]
    assert cleaned["summary"]["job_count"] == 1
    assert (paths.intermediates_cache_dir / "job_active" / "stage3_shape_hr.pt.zst").exists()


@pytest.mark.asyncio
async def test_interrupted_job_resumes_on_fresh_worker_without_repeating_stages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OPENMESH_AGENT_VERIFICATION_BUDGET_CU", raising=False)
    paths = StudioPaths.from_env(tmp_path / "data")
    worker_dir = Path(__file__).resolve().parent.parent / "worker_payload"
    ckpt_payload = b"COMPRESSED_STAGE3_TENSOR_BLOB_" * 512
    fake_cli = _CheckpointResumeFakeColabCLI(paths, ckpt_payload)
    mgr = StudioManager(paths, worker_dir, cli=fake_cli)

    await mgr.connect_pool(mode="parallel", target_workers=2, gpu_type="L4")
    # Pause worker-2 initially so worker-1 claims the job, emits stage3 checkpoint, and dies
    await mgr.disconnect_worker("worker-2", reason="Hold worker-2 for resume test")

    j = await mgr.upload_and_prepare_cutout(
        filename="mech.png",
        file_bytes=_make_png_bytes(),
        model="pixal3d",
        bg_mode="auto",
        params={"resolution": 1536, "texture_size": 4096, "max_num_tokens": 49152, "target_faces": 1_000_000},
    )
    for _ in range(40):
        cur = mgr.db.get_job(j["id"])
        if cur and cur["status"] == "AWAITING_CUTOUT_APPROVAL":
            break
        await asyncio.sleep(0.05)
    mgr.approve_cutout_and_enqueue(j["id"])

    await mgr.start()
    try:
        for _ in range(80):
            cur = mgr.db.get_job(j["id"])
            if cur and cur["status"] == "FAILED":
                break
            await asyncio.sleep(0.05)

        failed = mgr.db.get_job(j["id"])
        assert failed is not None and failed["status"] == "FAILED"
        assert "stage3_shape_hr" in (failed.get("checkpoint_manifest") or {})

        # Connect fresh worker-2 and resume from synced checkpoint
        await mgr.connect_worker("worker-2", "L4")
        resumed = mgr.resume_job_from_checkpoint(j["id"])
        assert resumed["status"] == "QUEUED"
        assert resumed["resume_stage"] == "stage3_shape_hr"

        for _ in range(80):
            done = mgr.db.get_job(j["id"])
            if done and done["status"] == "COMPLETED":
                break
            await asyncio.sleep(0.05)
    finally:
        await mgr.shutdown()

    done = mgr.db.get_job(j["id"])
    assert done is not None and done["status"] == "COMPLETED"
    assert done["metrics"]["executed_on_worker"] == "worker-2"
    assert done["metrics"]["resumed_from_stage"] == "stage3_shape_hr"

    # Verify worker-2 uploaded the compressed stage3 checkpoint and received resume_from_stage='stage3_shape_hr'
    w2_specs = fake_cli.specs_by_session.get("openmesh-2") or []
    assert len(w2_specs) == 1
    assert w2_specs[0]["resume_from_stage"] == "stage3_shape_hr"
    assert any(
        sess == "openmesh-2" and remote.endswith("/checkpoints/stage3_shape_hr.pt.zst")
        for sess, remote in fake_cli.uploaded_files
    )

    await mgr.disconnect_all_workers()


def test_batch_upload_overrides_bulk_approve_and_auto_postprocess_overlap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("STUDIO_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.delenv("OPENMESH_AGENT_VERIFICATION_BUDGET_CU", raising=False)

    app = create_app()
    with TestClient(app) as client:
        mgr: StudioManager = app.state.manager
        ckpt_payload = b"BATCH_CKPT_" * 256
        fake_cli = _CheckpointResumeFakeColabCLI(mgr.paths, ckpt_payload)
        fake_cli.kill_session_after_stage3 = None
        mgr.cli = fake_cli

        png1 = _make_png_bytes((220, 80, 80, 255))
        png2 = _make_png_bytes((80, 220, 80, 255))

        resp = client.post(
            "/api/jobs/batch-upload",
            files=[
                ("files", ("alpha.png", png1, "image/png")),
                ("files", ("beta.png", png2, "image/png")),
            ],
            data={
                "model": "pixal3d",
                "bg_mode": "auto",
                "params_json": json.dumps({"resolution": 1536, "texture_size": 4096, "max_num_tokens": 49152, "target_faces": 100000}),
                "auto_postprocess_json": json.dumps({"refine_hard_surface": True, "export_presets": ["game_100k_2k"]}),
                "batch_name": "Prop Pack",
                "auto_approve": "false",
            },
        )
        assert resp.status_code == 200
        batch_data = resp.json()
        assert batch_data["count"] == 2
        j1_id = batch_data["jobs"][0]["id"]
        j2_id = batch_data["jobs"][1]["id"]

        # Wait for local CPU BiRefNet cutouts to finish
        for _ in range(60):
            boot = client.get("/api/bootstrap").json()
            statuses = {j["id"]: j["status"] for j in boot["jobs"]}
            if statuses.get(j1_id) == "AWAITING_CUTOUT_APPROVAL" and statuses.get(j2_id) == "AWAITING_CUTOUT_APPROVAL":
                break
            time.sleep(0.05)

        # Apply per-job override on job 2
        ov_resp = client.patch(
            f"/api/jobs/{j2_id}/overrides",
            json={"model": "trellis2", "params": {"seed": 777}},
        )
        assert ov_resp.status_code == 200
        assert ov_resp.json()["model"] == "trellis2"
        assert ov_resp.json()["params"]["seed"] == 777

        # Connect 2-GPU parallel pool via API and bulk approve both jobs
        pool_resp = client.post(
            "/api/workers/connect-pool",
            json={"mode": "parallel", "target_workers": 2, "gpu_type": "L4"},
        )
        assert pool_resp.status_code == 200
        assert pool_resp.json()["runtime"]["active_workers_count"] == 2

        app_resp = client.post(
            "/api/jobs/batch-approve",
            json={"job_ids": [j1_id, j2_id]},
        )
        assert app_resp.status_code == 200
        assert app_resp.json()["count"] == 2

        # Wait for both jobs + asynchronous auto_postprocess to finish
        for _ in range(120):
            boot = client.get("/api/bootstrap").json()
            by_id = {j["id"]: j for j in boot["jobs"]}
            j1, j2 = by_id[j1_id], by_id[j2_id]
            if (
                j1["status"] == "COMPLETED"
                and j2["status"] == "COMPLETED"
                and j1.get("postprocess_status") == "COMPLETED"
                and j2.get("postprocess_status") == "COMPLETED"
            ):
                break
            time.sleep(0.05)

        boot = client.get("/api/bootstrap").json()
        by_id = {j["id"]: j for j in boot["jobs"]}
        assert by_id[j1_id]["status"] == "COMPLETED"
        assert by_id[j2_id]["status"] == "COMPLETED"
        assert "refined_hard_surface" in by_id[j1_id]["derivatives"]
        assert "game_100k_2k" in by_id[j1_id]["derivatives"]
        assert "refined_hard_surface" in by_id[j2_id]["derivatives"]
        assert "game_100k_2k" in by_id[j2_id]["derivatives"]

        dc_resp = client.post("/api/workers/disconnect-all")
        assert dc_resp.status_code == 200
        assert dc_resp.json()["runtime"]["status"] == "DISCONNECTED"
