from __future__ import annotations

import asyncio
import hashlib
import io
import json
import re
import sys
import uuid
from pathlib import Path
from typing import Any, AsyncIterator
from unittest.mock import patch

import numpy as np
import pytest
import trimesh
from PIL import Image

from src.config import StudioPaths
from src.preparation.birefnet_local import has_meaningful_alpha
from src.runtime.colab_cli import ColabCLI, ColabCLIError, TransferMetrics, UsageInfo, parse_sessions_output, parse_usage_output
from src.runtime.manager import StudioManager


def _make_sample_glb_bytes() -> tuple[bytes, str]:
    box = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
    uv = np.zeros((len(box.vertices), 2), dtype=np.float64)
    img = Image.new("RGBA", (256, 256), (100, 160, 220, 255))
    mat = trimesh.visual.material.PBRMaterial(baseColorTexture=img)
    box.visual = trimesh.visual.TextureVisuals(uv=uv, material=mat)
    raw = trimesh.exchange.gltf.export_glb(box)
    return raw, hashlib.sha256(raw).hexdigest()


class FakeIssue220ColabCLI(ColabCLI):
    """Simulates a real Colab session whose `colab exec` stream drops mid-inference (Issue #220)
    and verifies Studio re-attaches without duplicating `create_session` or `job_runner.py start`."""

    def __init__(self, paths: StudioPaths) -> None:
        super().__init__(paths)
        self.session_active = True
        self.create_calls = 0
        self.start_job_calls = 0
        self.stream_calls = 0
        self.stop_calls = 0
        self.glb_bytes, self.glb_sha = _make_sample_glb_bytes()

    def is_installed(self) -> bool:
        return True

    async def get_usage(self) -> UsageInfo:
        return UsageInfo(balance=82.5, burn_rate_per_hour=4.82, raw_text="Balance: 82.50 CU (4.82/hr)")

    async def has_session(self, session_name: str) -> bool:
        return self.session_active

    async def create_session(self, session_name: str, gpu: str) -> str:
        self.create_calls += 1
        self.session_active = True
        return "created"

    async def stop_session_verified(self, session_name: str, *, max_attempts: int = 3) -> bool:
        self.stop_calls += 1
        self.session_active = False
        return True

    async def upload_file(self, session_name: str, local_path: Path, remote_path: str, *, timeout: float = 900.0) -> TransferMetrics:
        sz = local_path.stat().st_size
        return TransferMetrics(size_bytes=sz, elapsed_seconds=0.1, speed_mbps=(sz / 1e6) / 0.1)

    async def download_file(self, session_name: str, remote_path: str, local_path: Path, *, retries: int = 3, timeout: float = 900.0) -> TransferMetrics:
        local_path.parent.mkdir(parents=True, exist_ok=True)
        local_path.write_bytes(self.glb_bytes)
        return TransferMetrics(size_bytes=len(self.glb_bytes), elapsed_seconds=0.05, speed_mbps=20.0)

    async def exec_python(self, session_name: str, code: str, *, timeout: float = 300.0) -> str:
        if "job_runner.py', 'start'" in code:
            self.start_job_calls += 1
            return '__OM_RUNNER__:{"started": true, "pid": 4321}\n'
        if "job_runner.py" in code and "health" in code:
            return '__OM_RUNNER__:{"comfy_healthy": true, "hardware": {"gpu_name": "NVIDIA L4", "gpu_util_pct": 12, "vram_used_mb": 4200, "vram_total_mb": 23034}}\n'
        return ""

    async def stream_exec_python(self, session_name: str, code: str) -> AsyncIterator[str]:
        self.stream_calls += 1
        if self.stream_calls == 1:
            yield '__OM_EVENT__:{"seq": 1, "type": "stage_changed", "stage": "Sampling 3D Coarse Structure (Stage 1/4)", "message": "Stage 1"}'
            yield '__OM_EVENT__:{"seq": 2, "type": "sampler_progress", "stage": "Sampling 3D Coarse Structure (Stage 1/4)", "step": 6, "total_steps": 12, "message": "6/12"}'
            # Simulate google-colab-cli Issue #220 transient connection drop mid-job!
            raise ColabCLIError("Simulated transient connection reset (Issue #220)", returncode=1)
        else:
            # Verify Studio passed last_seq == 2 when re-attaching!
            assert "'2'" in code or '"2"' in code
            yield '__OM_EVENT__:{"seq": 3, "type": "sampler_progress", "stage": "Sampling 1536 High-Resolution Geometry (Stage 3/4)", "step": 12, "total_steps": 12, "message": "12/12"}'
            done_ev = {
                "seq": 4,
                "type": "job_completed",
                "message": "Done",
                "remote_glb_path": "/content/openmesh/jobs/test/master.glb",
                "glb_size_bytes": len(self.glb_bytes),
                "glb_sha256": self.glb_sha,
                "worker_telemetry": {
                    "diffusion_checkpoint": "pixal3d_bf16.safetensors",
                    "effective_resolution": 1536,
                    "stage1_512_tokens": 4100,
                    "raw_tokens_at_target": 29800,
                    "effective_highres_tokens": 29800,
                },
            }
            yield "__OM_EVENT__:" + json.dumps(done_ev)


def test_alpha_detection_and_cli_parsers() -> None:
    opaque = np.full((64, 64, 4), 255, dtype=np.uint8)
    assert has_meaningful_alpha(opaque) is False

    cutout = np.zeros((64, 64, 4), dtype=np.uint8)
    cutout[16:48, 16:48] = [200, 100, 50, 255]
    assert has_meaningful_alpha(cutout) is True

    u = parse_usage_output("Paid compute units balance: 94.35 CU\nCurrent burn rate: 4.82 CU/hr")
    assert u.balance == pytest.approx(94.35)
    assert u.burn_rate_per_hour == pytest.approx(4.82)

    assert parse_sessions_output("No active sessions found.") == []
    assert (
        parse_sessions_output("[colab] Pruned 1 stale local session(s).\n[colab] No active sessions found on server.")
        == []
    )
    s = parse_sessions_output("NAME       GPU   STATUS\nopenmesh   L4    RUNNING")
    assert len(s) == 1 and s[0]["name"] == "openmesh"
    s2 = parse_sessions_output(
        "[colab] Pruned 1 stale local session(s).\n"
        "[openmesh] gpu-l4-s-ass1a0-31dccldb8ck64 | Hardware: L4 | Shape: Standard | Variant: GPU"
    )
    assert len(s2) == 1 and s2[0]["name"] == "openmesh"


@pytest.mark.asyncio
async def test_issue220_reconnect_and_budget_guard(tmp_path: Path) -> None:
    paths = StudioPaths.from_env(tmp_path / "data")
    worker_dir = Path(__file__).resolve().parent.parent / "worker_payload"
    fake_cli = FakeIssue220ColabCLI(paths)
    mgr = StudioManager(paths, worker_dir, cli=fake_cli)

    await mgr.reconcile_on_startup()
    # Adopted existing active session without calling create_session!
    assert fake_cli.create_calls == 0
    assert mgr.db.get_runtime()["status"] == "ACTIVE_IDLE"

    # Upload a pre-cutout transparent PNG (auto-skips BiRefNet immediately at $0 cost)
    rgba = np.zeros((128, 128, 4), dtype=np.uint8)
    rgba[32:96, 32:96] = [240, 120, 60, 255]
    buf = io.BytesIO()
    Image.fromarray(rgba, mode="RGBA").save(buf, format="PNG")

    job = await mgr.upload_and_prepare_cutout(
        filename="transparent_subject.png",
        file_bytes=buf.getvalue(),
        model="pixal3d",
        bg_mode="auto",
        params={"resolution": 1536, "texture_size": 4096, "max_num_tokens": 49152, "target_faces": 1_000_000},
    )

    # Wait for local transparent cutout shortcut
    for _ in range(30):
        cur = mgr.db.get_job(job["id"])
        if cur and cur["status"] == "AWAITING_CUTOUT_APPROVAL":
            break
        await asyncio.sleep(0.05)

    cur = mgr.db.get_job(job["id"])
    assert cur is not None and cur["cutout_reason"] == "skipped_existing_alpha"

    # Enable disconnect_on_queue_complete and run job across simulated Issue #220 drop
    mgr.apply_settings_update(disconnect_on_queue_complete=True)
    mgr.approve_cutout_and_enqueue(job["id"])

    await mgr.start()
    try:
        for _ in range(80):
            done_job = mgr.db.get_job(job["id"])
            if done_job and done_job["status"] in ("COMPLETED", "FAILED"):
                break
            await asyncio.sleep(0.05)
    finally:
        await mgr.shutdown()

    final_job = mgr.db.get_job(job["id"])
    assert final_job is not None
    assert final_job["status"] == "COMPLETED", final_job.get("error_message")
    assert fake_cli.create_calls == 0
    assert fake_cli.start_job_calls == 1  # Never submitted duplicate prompt!
    assert fake_cli.stream_calls == 2     # Re-attached cleanly after Issue #220 drop!
    assert fake_cli.stop_calls == 1       # Disconnected automatically on queue completion!
    assert mgr.db.get_runtime()["status"] == "DISCONNECTED"

    # Budget cap guard blocks new connection when remaining <= reserve
    mgr.db.update_settings(ccu_budget_cap=10.0, ccu_consumed_tracked=9.75)
    with pytest.raises(RuntimeError, match="Compute-unit safety cap reached"):
        await mgr.connect_runtime("L4")


CANONICAL_UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")


@pytest.mark.asyncio
async def test_job_runner_uses_canonical_uuid_prompt_id_and_recovers_on_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import aiohttp

    worker_dir = Path(__file__).resolve().parent.parent / "worker_payload"
    if str(worker_dir) not in sys.path:
        sys.path.insert(0, str(worker_dir))
    import job_runner

    assert job_runner._normalize_prompt_id("2b4089b495f9") is None
    upper_uuid = "A1B2C3D4-E5F6-4789-ABCD-0123456789EF"
    assert job_runner._normalize_prompt_id(upper_uuid) == upper_uuid.lower()

    fake_jobs_dir = tmp_path / "jobs"
    fake_comfy_dir = tmp_path / "ComfyUI"
    monkeypatch.setattr(job_runner, "JOBS_DIR", fake_jobs_dir)
    monkeypatch.setattr(job_runner, "COMFY_DIR", fake_comfy_dir)

    job_id = "2b4089b495f9"
    job_dir = fake_jobs_dir / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    cutout_path = job_dir / "cutout.png"
    cutout_path.write_bytes(b"\x89PNG\r\n\x1a\n")

    out_3d_dir = fake_comfy_dir / "output" / "3d"
    out_3d_dir.mkdir(parents=True, exist_ok=True)
    glb_bytes, _ = _make_sample_glb_bytes()
    (out_3d_dir / f"{job_id}_00001_.glb").write_bytes(glb_bytes)

    spec_path = job_dir / "spec.json"
    spec_path.write_text(
        json.dumps(
            {
                "job_id": job_id,
                "prompt_id": upper_uuid,
                "model": "pixal3d",
                "params": {},
                "checkpoints": [],
                "hf_token": None,
                "remote_cutout_path": str(cutout_path),
            }
        ),
        encoding="utf-8",
    )

    comfy_calls: list[tuple[str, str, Any]] = []

    def _fake_comfy_request(path: str, *, method: str = "GET", body: dict | None = None, timeout: float = 20.0) -> Any:
        comfy_calls.append((method, path, body))
        if path == "/object_info":
            return {}
        if path == "/prompt":
            return {"prompt_id": body["prompt_id"], "number": 1}
        if path.startswith("/history/"):
            hist_pid = path.split("/history/", 1)[1]
            return {hist_pid: {"status": {"completed": True, "status_str": "success"}}}
        return {}

    class _FakeWSMsg:
        def __init__(self, payload: dict[str, Any]) -> None:
            self.type = aiohttp.WSMsgType.TEXT
            self.data = json.dumps(payload)

    class _FakeWS:
        def __init__(self, expected_pid: str) -> None:
            self._msgs = [
                _FakeWSMsg({"type": "executing", "data": {"prompt_id": "00000000-0000-0000-0000-000000000000", "node": None}}),
                _FakeWSMsg({"type": "execution_start", "data": {"prompt_id": expected_pid}}),
            ]
            self._idx = 0

        async def __aenter__(self) -> "_FakeWS":
            return self

        async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
            return None

        async def receive(self) -> Any:
            if self._idx < len(self._msgs):
                m = self._msgs[self._idx]
                self._idx += 1
                return m
            raise asyncio.TimeoutError

    class _FakeSession:
        def __init__(self, expected_pid: str) -> None:
            self._expected_pid = expected_pid

        async def __aenter__(self) -> "_FakeSession":
            return self

        async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
            return None

        def ws_connect(self, url: str, **kwargs: Any) -> _FakeWS:
            assert f"clientId=openmesh_{job_id}" in url
            return _FakeWS(self._expected_pid)

    async def _fake_ensure_ckpts(*args: Any, **kwargs: Any) -> list[str]:
        return []

    expected_pid = upper_uuid.lower()
    monkeypatch.setattr(job_runner, "_ensure_checkpoints_on_vm", _fake_ensure_ckpts)
    monkeypatch.setattr(job_runner, "_comfy_request", _fake_comfy_request)
    monkeypatch.setattr(job_runner, "build_comfy_workflow", lambda **kwargs: {"1": {"class_type": "Stub"}})
    monkeypatch.setattr(job_runner, "_probe_hw", lambda: {})
    monkeypatch.setattr(aiohttp, "ClientSession", lambda: _FakeSession(expected_pid))

    await job_runner._run_job_async(spec_path)

    prompt_posts = [body for method, path, body in comfy_calls if method == "POST" and path == "/prompt"]
    assert len(prompt_posts) == 1
    submitted_pid = prompt_posts[0]["prompt_id"]
    assert submitted_pid == expected_pid
    assert submitted_pid != job_id
    assert CANONICAL_UUID_RE.match(submitted_pid)

    history_gets = [path for method, path, _ in comfy_calls if method == "GET" and path.startswith("/history/")]
    assert history_gets == [f"/history/{expected_pid}"]

    state = json.loads((job_dir / "state.json").read_text(encoding="utf-8"))
    assert state["job_id"] == job_id
    assert state["prompt_id"] == expected_pid
    assert state["prompt_submitted"] is True
    assert state["status"] == "COMPLETED"

    comfy_calls.clear()
    cancel_res = job_runner.cmd_cancel(job_id)
    assert cancel_res["prompt_id"] == expected_pid
    queue_deletes = [body for method, path, body in comfy_calls if method == "POST" and path == "/queue"]
    assert queue_deletes == [{"delete": [expected_pid]}]

    # cmd_start idempotency on FAILED state vs new retry prompt_id
    failed_job = "deadbeef1234"
    failed_dir = fake_jobs_dir / failed_job
    failed_dir.mkdir(parents=True, exist_ok=True)
    failed_spec = failed_dir / "spec.json"
    attempt1_pid = str(uuid.uuid4())
    attempt2_pid = str(uuid.uuid4())

    (failed_dir / "cancel.flag").write_text("1", encoding="utf-8")
    (failed_dir / "events.jsonl").write_text('{"seq": 203, "type": "job_failed"}\n', encoding="utf-8")
    job_runner.EventJournal(failed_dir).save_state(
        status="FAILED",
        job_id=failed_job,
        prompt_id=attempt1_pid,
        prompt_submitted=False,
        error="previous failure",
    )

    failed_spec.write_text(json.dumps({"job_id": failed_job, "prompt_id": attempt1_pid}), encoding="utf-8")
    dup_res = job_runner.cmd_start(str(failed_spec))
    assert dup_res["started"] is False
    assert dup_res["already_terminal"] is True

    failed_spec.write_text(json.dumps({"job_id": failed_job, "prompt_id": attempt2_pid}), encoding="utf-8")

    class _FakeProc:
        pid = 98765

    with patch.object(job_runner.subprocess, "Popen", return_value=_FakeProc()):
        retry_res = job_runner.cmd_start(str(failed_spec))

    assert retry_res["started"] is True
    assert retry_res["prompt_id"] == attempt2_pid
    assert not (failed_dir / "cancel.flag").exists()
    assert not (failed_dir / "events.jsonl").exists()
    retry_state = json.loads((failed_dir / "state.json").read_text(encoding="utf-8"))
    assert retry_state["prompt_id"] == attempt2_pid
    assert retry_state["prompt_submitted"] is False
    assert retry_state["error"] is None


class _PromptMappingFakeColabCLI(FakeIssue220ColabCLI):
    def __init__(self, paths: StudioPaths) -> None:
        super().__init__(paths)
        self.uploaded_specs: list[dict[str, Any]] = []
        self.uploaded_runner = False
        self.fail_first_attempt = True
        self.attempt = 0

    async def upload_file(
        self, session_name: str, local_path: Path, remote_path: str, *, timeout: float = 900.0
    ) -> TransferMetrics:
        if remote_path.endswith("/spec.json"):
            self.uploaded_specs.append(json.loads(local_path.read_text(encoding="utf-8")))
        if remote_path.endswith("/supervisor/job_runner.py"):
            self.uploaded_runner = True
        return await super().upload_file(session_name, local_path, remote_path, timeout=timeout)

    async def exec_python(self, session_name: str, code: str, *, timeout: float = 300.0) -> str:
        if "job_runner.py', 'start'" in code:
            self.start_job_calls += 1
            self.attempt += 1
            last_pid = self.uploaded_specs[-1]["prompt_id"]
            return "__OM_RUNNER__:" + json.dumps({"started": True, "pid": 4321, "prompt_id": last_pid}) + "\n"
        return await super().exec_python(session_name, code, timeout=timeout)

    async def stream_exec_python(self, session_name: str, code: str) -> AsyncIterator[str]:
        self.stream_calls += 1
        last_pid = self.uploaded_specs[-1]["prompt_id"]
        if self.fail_first_attempt and self.attempt == 1:
            yield '__OM_EVENT__:{"seq": 1, "type": "checkpoint_ready", "filename": "pixal3d_bf16.safetensors", "cache_status": "CACHED", "message": "Cached"}'
            yield '__OM_EVENT__:' + json.dumps({"seq": 2, "type": "job_failed", "message": "Simulated failure", "error": "Simulated failure", "is_oom": False})
            return

        assert "'0'" in code or '"0"' in code
        yield '__OM_EVENT__:' + json.dumps(
            {"seq": 1, "type": "prompt_queued", "prompt_id": last_pid, "message": "Queued"}
        )
        yield '__OM_EVENT__:' + json.dumps(
            {
                "seq": 2,
                "type": "job_completed",
                "message": "Done",
                "remote_glb_path": "/content/openmesh/jobs/test/master.glb",
                "glb_size_bytes": len(self.glb_bytes),
                "glb_sha256": self.glb_sha,
                "worker_telemetry": {
                    "diffusion_checkpoint": "pixal3d_bf16.safetensors",
                    "effective_resolution": 1536,
                },
            }
        )


@pytest.mark.asyncio
async def test_manager_persists_prompt_id_mapping_and_retries_without_session_reset(tmp_path: Path) -> None:
    paths = StudioPaths.from_env(tmp_path / "data")
    worker_dir = Path(__file__).resolve().parent.parent / "worker_payload"
    fake_cli = _PromptMappingFakeColabCLI(paths)
    mgr = StudioManager(paths, worker_dir, cli=fake_cli)

    await mgr.reconcile_on_startup()
    assert fake_cli.create_calls == 0

    rgba = np.zeros((64, 64, 4), dtype=np.uint8)
    rgba[16:48, 16:48] = [200, 120, 60, 255]
    buf = io.BytesIO()
    Image.fromarray(rgba, mode="RGBA").save(buf, format="PNG")

    job = await mgr.upload_and_prepare_cutout(
        filename="building.png",
        file_bytes=buf.getvalue(),
        model="pixal3d",
        bg_mode="auto",
        params={"resolution": 1536, "texture_size": 4096, "max_num_tokens": 49152, "target_faces": 1_000_000},
    )
    for _ in range(30):
        cur = mgr.db.get_job(job["id"])
        if cur and cur["status"] == "AWAITING_CUTOUT_APPROVAL":
            break
        await asyncio.sleep(0.05)

    mgr.approve_cutout_and_enqueue(job["id"])
    await mgr.start()
    try:
        for _ in range(60):
            failed_job = mgr.db.get_job(job["id"])
            if failed_job and failed_job["status"] == "FAILED":
                break
            await asyncio.sleep(0.05)

        failed_job = mgr.db.get_job(job["id"])
        assert failed_job is not None and failed_job["status"] == "FAILED"
        first_prompt_id = failed_job["remote_prompt_id"]
        assert first_prompt_id is not None
        assert first_prompt_id != job["id"]
        assert CANONICAL_UUID_RE.match(first_prompt_id)
        assert fake_cli.uploaded_specs[0]["prompt_id"] == first_prompt_id
        assert fake_cli.uploaded_runner is True
        mapped = mgr.db.get_job_by_remote_prompt_id(first_prompt_id)
        assert mapped is not None and mapped["id"] == job["id"]

        # Retry on existing runtime
        requeued = mgr.approve_cutout_and_enqueue(job["id"])
        assert requeued["last_event_seq"] == 0
        assert requeued["remote_prompt_id"] is None

        for _ in range(80):
            done_job = mgr.db.get_job(job["id"])
            if done_job and done_job["status"] == "COMPLETED":
                break
            await asyncio.sleep(0.05)
    finally:
        await mgr.shutdown()

    done_job = mgr.db.get_job(job["id"])
    assert done_job is not None and done_job["status"] == "COMPLETED"
    second_prompt_id = done_job["remote_prompt_id"]
    assert second_prompt_id is not None and second_prompt_id != first_prompt_id
    assert CANONICAL_UUID_RE.match(second_prompt_id)
    assert fake_cli.uploaded_specs[1]["prompt_id"] == second_prompt_id
    assert mgr.db.get_job_by_remote_prompt_id(second_prompt_id)["id"] == job["id"]
    assert fake_cli.create_calls == 0
    assert fake_cli.start_job_calls == 2


@pytest.mark.asyncio
async def test_elapsed_time_resets_on_requeue_and_health_probe_debounces(tmp_path: Path) -> None:
    import time

    paths = StudioPaths.from_env(tmp_path / "data")
    worker_dir = Path(__file__).resolve().parent.parent / "worker_payload"
    fake_cli = _PromptMappingFakeColabCLI(paths)
    mgr = StudioManager(paths, worker_dir, cli=fake_cli)
    await mgr.reconcile_on_startup()

    rgba = np.zeros((64, 64, 4), dtype=np.uint8)
    rgba[16:48, 16:48] = [200, 120, 60, 255]
    buf = io.BytesIO()
    Image.fromarray(rgba, mode="RGBA").save(buf, format="PNG")

    job = await mgr.upload_and_prepare_cutout(
        filename="elapsed_test.png",
        file_bytes=buf.getvalue(),
        model="pixal3d",
        bg_mode="auto",
        params={"resolution": 1536, "texture_size": 4096, "max_num_tokens": 49152, "target_faces": 1_000_000},
    )
    for _ in range(30):
        cur = mgr.db.get_job(job["id"])
        if cur and cur["status"] == "AWAITING_CUTOUT_APPROVAL":
            break
        await asyncio.sleep(0.05)

    # Simulate a stale started_at from 6 hours ago on a failed attempt
    stale_started = time.time() - 21600.0
    mgr.db.update_job(job["id"], status="FAILED", started_at=stale_started)

    requeued = mgr.approve_cutout_and_enqueue(job["id"])
    assert requeued["started_at"] is None

    fake_cli.fail_first_attempt = False
    await mgr.start()
    try:
        for _ in range(80):
            done_job = mgr.db.get_job(job["id"])
            if done_job and done_job["status"] == "COMPLETED":
                break
            await asyncio.sleep(0.05)
    finally:
        await mgr.shutdown()

    done_job = mgr.db.get_job(job["id"])
    assert done_job is not None and done_job["status"] == "COMPLETED"
    assert done_job["metrics"]["total_elapsed_seconds"] < 60.0

    # Health probe debounce: 1 transient failure keeps HEALTHY, 2 consecutive failures mark DEGRADED
    mgr.db.update_runtime(status="ACTIVE_IDLE", worker_health="HEALTHY")
    mgr._consecutive_health_failures = 0

    async def _fail_exec(session_name: str, code: str, *, timeout: float = 25.0) -> str:
        raise ColabCLIError("transient timeout")

    fake_cli.exec_python = _fail_exec  # type: ignore[method-assign]
    await mgr._poll_remote_worker_health()
    assert mgr.db.get_runtime()["worker_health"] == "HEALTHY"

    await mgr._poll_remote_worker_health()
    rt_deg = mgr.db.get_runtime()
    assert rt_deg["worker_health"] == "DEGRADED"
    assert "transient timeout" in (rt_deg["status_detail"] or "")

    async def _ok_exec(session_name: str, code: str, *, timeout: float = 25.0) -> str:
        return '__OM_RUNNER__:{"comfy_healthy": true, "hardware": {"gpu_name": "NVIDIA L4"}}\n'

    fake_cli.exec_python = _ok_exec  # type: ignore[method-assign]
    await mgr._poll_remote_worker_health()
    assert mgr.db.get_runtime()["worker_health"] == "HEALTHY"
