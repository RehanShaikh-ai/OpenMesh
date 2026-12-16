from __future__ import annotations

import asyncio
import hashlib
import io
import json
import re
from pathlib import Path
from typing import Any, AsyncIterator

import numpy as np
import pytest
import trimesh
from PIL import Image

from src.config import StudioPaths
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


class _MultiWorkerFakeColabCLI(ColabCLI):
    """Fully mocked multi-session Colab CLI supporting 1-3 named GPU workers locally."""

    def __init__(self, paths: StudioPaths, *, initial_balance: float = 100.0) -> None:
        super().__init__(paths)
        self.balance = initial_balance
        self.sessions: dict[str, str] = {}
        self.create_calls: list[tuple[str, str]] = []
        self.stop_calls: list[str] = []
        self.fail_create_sessions: dict[str, str] = {}
        self.specs_by_session: dict[str, list[dict[str, Any]]] = {}
        self.executed_jobs: list[tuple[str, str]] = []
        self.job_delay_seconds = 0.08
        self.drop_first_stream_for_session: set[str] = set()
        self.health_fail_sessions: set[str] = set()
        self.glb_bytes, self.glb_sha = _make_sample_glb_bytes()

    def is_installed(self) -> bool:
        return True

    async def get_usage(self) -> UsageInfo:
        return UsageInfo(
            balance=self.balance,
            burn_rate_per_hour=None,
            raw_text=f"Balance: {self.balance:.2f} CU",
        )

    async def list_sessions(self) -> list[dict[str, str]]:
        return [{"name": s, "raw": f"{s} {gpu}"} for s, gpu in sorted(self.sessions.items())]

    async def has_session(self, session_name: str) -> bool:
        return session_name in self.sessions

    async def create_session(self, session_name: str, gpu: str) -> str:
        self.create_calls.append((session_name, gpu))
        if session_name in self.fail_create_sessions:
            msg = self.fail_create_sessions[session_name]
            raise ColabCLIError(msg, returncode=1, stderr=msg)
        self.sessions[session_name] = gpu
        return f"Created {session_name} ({gpu})"

    async def stop_session_verified(self, session_name: str, *, max_attempts: int = 3) -> bool:
        self.stop_calls.append(session_name)
        self.sessions.pop(session_name, None)
        return True

    async def upload_file(self, session_name: str, local_path: Path, remote_path: str, *, timeout: float = 900.0) -> TransferMetrics:
        if remote_path.endswith("/spec.json"):
            spec = json.loads(local_path.read_text(encoding="utf-8"))
            self.specs_by_session.setdefault(session_name, []).append(spec)
        sz = local_path.stat().st_size
        return TransferMetrics(size_bytes=sz, elapsed_seconds=0.02, speed_mbps=40.0)

    async def download_file(self, session_name: str, remote_path: str, local_path: Path, *, retries: int = 3, timeout: float = 900.0) -> TransferMetrics:
        local_path.parent.mkdir(parents=True, exist_ok=True)
        local_path.write_bytes(self.glb_bytes)
        return TransferMetrics(size_bytes=len(self.glb_bytes), elapsed_seconds=0.02, speed_mbps=40.0)

    async def exec_python(self, session_name: str, code: str, *, timeout: float = 300.0) -> str:
        if "bundle.sha256" in code:
            return '__OM_PROBE__:{"sha": ""}\n'
        if "bootstrap_entry.py" in code:
            return '__OM_BOOTSTRAP__:{"ok": true, "measured_hf_download_mbps": 120.0, "hardware": {"gpu_name": "NVIDIA L4", "gpu_util_pct": 4, "vram_used_mb": 1200, "vram_total_mb": 23034}}\n'
        if "job_runner.py', 'start'" in code:
            spec = self.specs_by_session[session_name][-1]
            self.executed_jobs.append((session_name, spec["job_id"]))
            return "__OM_RUNNER__:" + json.dumps({"started": True, "pid": 5000, "prompt_id": spec["prompt_id"]}) + "\n"
        if "job_runner.py', 'cancel'" in code:
            return '__OM_RUNNER__:{"cancelled": true}\n'
        if "job_runner.py" in code and "health" in code:
            if session_name in self.health_fail_sessions:
                raise ColabCLIError(f"{session_name} health timeout")
            return '__OM_RUNNER__:{"comfy_healthy": true, "hardware": {"gpu_name": "NVIDIA L4", "gpu_util_pct": 8, "vram_used_mb": 1800, "vram_total_mb": 23034}}\n'
        return ""

    async def stream_exec_python(self, session_name: str, code: str) -> AsyncIterator[str]:
        m = re.search(r"'([0-9a-f]{12})'", code)
        job_id = m.group(1) if m else "unknown"
        if session_name in self.drop_first_stream_for_session:
            self.drop_first_stream_for_session.discard(session_name)
            yield '__OM_EVENT__:{"seq": 1, "type": "stage_changed", "stage": "Sampling", "message": "Step 1"}'
            raise ColabCLIError(f"Simulated transient stream drop on {session_name}")

        await asyncio.sleep(self.job_delay_seconds)
        yield '__OM_EVENT__:{"seq": 2, "type": "stage_changed", "stage": "Baking", "message": "Baking PBR"}'
        done_ev = {
            "seq": 3,
            "type": "job_completed",
            "message": "Done",
            "remote_glb_path": f"/content/openmesh/jobs/{job_id}/master.glb",
            "glb_size_bytes": len(self.glb_bytes),
            "glb_sha256": self.glb_sha,
            "worker_telemetry": {"diffusion_checkpoint": "pixal3d_bf16.safetensors", "effective_resolution": 1536},
        }
        yield "__OM_EVENT__:" + json.dumps(done_ev)


async def _create_and_enqueue_jobs(mgr: StudioManager, models: list[str]) -> list[str]:
    png = _make_png_bytes()
    ids: list[str] = []
    for idx, model in enumerate(models):
        j = await mgr.upload_and_prepare_cutout(
            filename=f"item_{idx}_{model}.png",
            file_bytes=png,
            model=model,  # type: ignore[arg-type]
            bg_mode="auto",
            params={"resolution": 1536, "texture_size": 4096, "max_num_tokens": 49152, "target_faces": 1_000_000},
        )
        ids.append(j["id"])
    for jid in ids:
        for _ in range(40):
            cur = mgr.db.get_job(jid)
            if cur and cur["status"] == "AWAITING_CUTOUT_APPROVAL":
                break
            await asyncio.sleep(0.05)
        mgr.approve_cutout_and_enqueue(jid)
    return ids


@pytest.mark.asyncio
async def test_parallel_workers_no_duplicate_execution_and_model_aware_scheduling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OPENMESH_AGENT_VERIFICATION_BUDGET_CU", raising=False)
    paths = StudioPaths.from_env(tmp_path / "data")
    worker_dir = Path(__file__).resolve().parent.parent / "worker_payload"
    fake_cli = _MultiWorkerFakeColabCLI(paths)
    fake_cli.job_delay_seconds = 0.08
    mgr = StudioManager(paths, worker_dir, cli=fake_cli)

    # Test atomic claim model-aware affinity + starvation guard directly on DB first
    j_ids = await _create_and_enqueue_jobs(mgr, ["trellis2", "trellis2", "pixal3d", "pixal3d"])
    # worker-1 has pixal3d warm; head job is trellis2 -> skips head once to pick pixal3d!
    c1 = mgr.db.claim_next_queued_job_for_worker("worker-1", "openmesh-1", ["pixal3d"])
    assert c1 is not None and c1["model"] == "pixal3d"
    # worker-1 finishes and claims again -> head trellis2 skipped twice -> starvation guard picks trellis2?
    # First skip count was 1; second skip increments to 2 and picks second pixal3d; third claim sees skips==2 -> picks head trellis2!
    mgr.db.release_job_lease(c1["id"], "COMPLETED")
    c2 = mgr.db.claim_next_queued_job_for_worker("worker-1", "openmesh-1", ["pixal3d"])
    assert c2 is not None and c2["model"] == "pixal3d"
    mgr.db.release_job_lease(c2["id"], "COMPLETED")
    c3 = mgr.db.claim_next_queued_job_for_worker("worker-1", "openmesh-1", ["pixal3d"])
    assert c3 is not None and c3["model"] == "trellis2"
    mgr.db.release_job_lease(c3["id"], "COMPLETED")
    c4 = mgr.db.claim_next_queued_job_for_worker("worker-1", "openmesh-1", ["pixal3d"])
    assert c4 is not None and c4["model"] == "trellis2"
    mgr.db.release_job_lease(c4["id"], "COMPLETED")

    # Now run 6 jobs concurrently across 3 parallel mocked GPU workers
    batch_ids = await _create_and_enqueue_jobs(mgr, ["pixal3d"] * 6)
    pool = await mgr.connect_pool(mode="parallel", target_workers=3, gpu_type="L4")
    assert pool["runtime"]["active_workers_count"] == 3
    assert set(fake_cli.sessions.keys()) == {"openmesh-1", "openmesh-2", "openmesh-3"}

    await mgr.start()
    try:
        for _ in range(120):
            done = [mgr.db.get_job(jid) for jid in batch_ids]
            if all(d and d["status"] == "COMPLETED" for d in done):
                break
            await asyncio.sleep(0.05)
    finally:
        await mgr.shutdown()

    # Zero duplicate execution: each job executed exactly once across the 3 workers
    executed_batch = [(s, jid) for (s, jid) in fake_cli.executed_jobs if jid in set(batch_ids)]
    assert len(executed_batch) == 6
    assert len({jid for _, jid in executed_batch}) == 6
    used_sessions = {s for s, _ in executed_batch}
    assert len(used_sessions) >= 2

    await mgr.disconnect_all_workers(reason="Parallel test done")
    assert fake_cli.sessions == {}
    assert mgr.db.get_runtime()["status"] == "DISCONNECTED"


@pytest.mark.asyncio
async def test_adaptive_mode_and_graceful_allocation_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OPENMESH_AGENT_VERIFICATION_BUDGET_CU", raising=False)
    paths = StudioPaths.from_env(tmp_path / "data")
    worker_dir = Path(__file__).resolve().parent.parent / "worker_payload"
    fake_cli = _MultiWorkerFakeColabCLI(paths)
    # Simulate Colab concurrent session limit on openmesh-3 while openmesh-1 and openmesh-2 succeed
    fake_cli.fail_create_sessions["openmesh-3"] = "Cannot connect to GPU backend: too many sessions / usage limit"
    mgr = StudioManager(paths, worker_dir, cli=fake_cli)

    # Parallel request for 3 workers gracefully connects 2 and marks worker-3 ALLOCATION_LIMITED
    await mgr.connect_pool(mode="parallel", target_workers=3, gpu_type="L4")
    w1 = mgr.db.get_worker("worker-1")
    w2 = mgr.db.get_worker("worker-2")
    w3 = mgr.db.get_worker("worker-3")
    assert w1["status"] == "ACTIVE_IDLE"
    assert w2["status"] == "ACTIVE_IDLE"
    assert w3["status"] == "ALLOCATION_LIMITED"
    assert w3["allocation_cooldown_until"] is not None
    assert "allocation limit" in (mgr.db.get_runtime()["pool_notice"] or "").lower()

    await mgr.disconnect_all_workers()
    assert fake_cli.sessions == {}
    assert mgr.db.get_runtime()["last_error"] is None
    assert mgr.db.get_runtime()["pool_notice"] is None

    # Adaptive mode connects worker-1 initially, then scales up when >=2 jobs are queued
    fake_cli.fail_create_sessions.clear()
    await mgr.connect_pool(mode="adaptive", target_workers=2, gpu_type="L4")
    assert set(fake_cli.sessions.keys()) == {"openmesh-1"}

    # Queue 3 jobs and trigger adaptive check via start/watchdog or connect_pool scale
    jids = await _create_and_enqueue_jobs(mgr, ["pixal3d", "trellis2", "pixal3d"])
    assert mgr.db.count_queued_jobs() == 3
    # Trigger adaptive connect_pool check on existing queue (simulating watchdog tick without waiting 5s)
    await mgr.connect_pool(mode="adaptive", target_workers=2, gpu_type="L4")
    assert "openmesh-2" in fake_cli.sessions
    await mgr.start()
    try:
        for _ in range(100):
            if all((mgr.db.get_job(jid) or {}).get("status") == "COMPLETED" for jid in jids):
                break
            await asyncio.sleep(0.05)
    finally:
        await mgr.shutdown()

    assert all((mgr.db.get_job(jid) or {}).get("status") == "COMPLETED" for jid in jids)
    await mgr.disconnect_all_workers()
    assert fake_cli.sessions == {}


@pytest.mark.asyncio
async def test_stop_during_allocation_reports_stopping_before_provider_finishes(tmp_path, monkeypatch):
    paths = StudioPaths.from_env(tmp_path / "data")
    cli = _MultiWorkerFakeColabCLI(paths)
    mgr = StudioManager(paths, Path(__file__).resolve().parent.parent / "worker_payload", cli=cli)
    allocation_started = asyncio.Event()
    finish_allocation = asyncio.Event()
    create = cli.create_session

    async def pending_create(session_name, gpu):
        allocation_started.set()
        await finish_allocation.wait()
        return await create(session_name, gpu)

    async def unexpected_bootstrap(*args, **kwargs):
        pytest.fail("Stop requested during allocation; worker bootstrap must be skipped.")

    monkeypatch.setattr(cli, "create_session", pending_create)
    monkeypatch.setattr(mgr, "_bootstrap_remote_worker", unexpected_bootstrap)
    connect = asyncio.create_task(mgr.connect_worker("worker-1", "L4"))
    await asyncio.wait_for(allocation_started.wait(), timeout=2)
    stop = asyncio.create_task(mgr.disconnect_worker("worker-1"))
    try:
        await asyncio.sleep(0)
        assert mgr.db.get_worker("worker-1")["status"] == "DISCONNECTING"
        assert mgr.db.get_runtime()["status"] == "DISCONNECTING"
        assert not stop.done()
    finally:
        finish_allocation.set()
        await asyncio.wait_for(asyncio.gather(connect, stop), timeout=2)
    assert cli.stop_calls == ["openmesh-1"]
    assert not cli.sessions
    assert mgr.db.get_worker("worker-1")["status"] == "DISCONNECTED"


@pytest.mark.asyncio
async def test_aggregate_account_cu_tracking_no_double_counting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OPENMESH_AGENT_VERIFICATION_BUDGET_CU", raising=False)
    paths = StudioPaths.from_env(tmp_path / "data")
    worker_dir = Path(__file__).resolve().parent.parent / "worker_payload"
    fake_cli = _MultiWorkerFakeColabCLI(paths, initial_balance=200.0)
    mgr = StudioManager(paths, worker_dir, cli=fake_cli)

    await mgr.connect_pool(mode="parallel", target_workers=2, gpu_type="L4")
    assert mgr.db.get_runtime()["active_workers_count"] == 2

    # Simulate 30 minutes elapsed for both workers, with shared account balance dropping by 2.00 CU total
    mgr._last_ccu_tick_at = (mgr._last_ccu_tick_at or 0.0) - 1800.0
    fake_cli.balance = 198.0
    budget = await mgr._refresh_ccu_usage()

    # CRITICAL: Aggregate CU must be 2.00 CU (NOT 4.00 CU!)
    assert budget["session_consumed"] == pytest.approx(2.0)
    assert budget["cumulative_consumed"] == pytest.approx(2.0)

    w1 = mgr.db.get_worker("worker-1")
    w2 = mgr.db.get_worker("worker-2")
    assert w1["session_ccu_attributed"] == pytest.approx(1.0, abs=0.01)
    assert w2["session_ccu_attributed"] == pytest.approx(1.0, abs=0.01)
    assert w1["session_ccu_attributed"] + w2["session_ccu_attributed"] == pytest.approx(2.0, abs=0.02)

    # Staggered disconnect: worker-2 stops while worker-1 keeps running another 0.50 CU drop
    await mgr.disconnect_worker("worker-2", reason="Staggered stop")
    # Pool window stays open because worker-1 is still active -> archived must still be 0.0
    assert mgr.db.get_settings()["ccu_cumulative_archived"] == pytest.approx(0.0)

    fake_cli.balance = 197.5  # Total pool drop = 2.50 CU
    mgr._last_ccu_tick_at = (mgr._last_ccu_tick_at or 0.0) - 600.0
    b2 = await mgr._refresh_ccu_usage()
    assert b2["session_consumed"] == pytest.approx(2.5)
    assert b2["cumulative_consumed"] == pytest.approx(2.5)

    # Disconnect last worker -> commits 2.50 CU ONCE
    await mgr.disconnect_worker("worker-1", reason="Last worker stop")
    assert mgr.db.get_settings()["ccu_cumulative_archived"] == pytest.approx(2.5)
    assert mgr.db.get_settings()["ccu_consumed_tracked"] == pytest.approx(2.5)


@pytest.mark.asyncio
async def test_independent_worker_health_reconnect_and_startup_adoption(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OPENMESH_AGENT_VERIFICATION_BUDGET_CU", raising=False)
    paths = StudioPaths.from_env(tmp_path / "data")
    worker_dir = Path(__file__).resolve().parent.parent / "worker_payload"
    fake_cli = _MultiWorkerFakeColabCLI(paths)
    mgr = StudioManager(paths, worker_dir, cli=fake_cli)

    await mgr.connect_pool(mode="parallel", target_workers=2, gpu_type="L4")
    fake_cli.health_fail_sessions.add("openmesh-2")

    # Worker 2 fails health twice -> DEGRADED, while Worker 1 remains HEALTHY
    await mgr._poll_remote_worker_health("worker-1")
    await mgr._poll_remote_worker_health("worker-2")
    await mgr._poll_remote_worker_health("worker-2")
    assert mgr.db.get_worker("worker-1")["worker_health"] == "HEALTHY"
    assert mgr.db.get_worker("worker-2")["worker_health"] == "DEGRADED"

    # Reconnecting worker-2 restores HEALTHY
    fake_cli.health_fail_sessions.discard("openmesh-2")
    await mgr.reconnect_worker("worker-2")
    assert mgr.db.get_worker("worker-2")["worker_health"] == "HEALTHY"

    # Startup reconciliation adopts both existing sessions without allocating duplicates
    creates_before = len(fake_cli.create_calls)
    mgr2 = StudioManager(paths, worker_dir, cli=fake_cli)
    await mgr2.reconcile_on_startup()
    assert len(fake_cli.create_calls) == creates_before
    assert mgr2.db.get_worker("worker-1")["status"] == "ACTIVE_IDLE"
    assert mgr2.db.get_worker("worker-2")["status"] == "ACTIVE_IDLE"

    await mgr2.disconnect_all_workers()
    assert fake_cli.sessions == {}

@pytest.mark.asyncio
async def test_queue_arrival_during_pool_stop_lock_preserves_worker(tmp_path):
    paths = StudioPaths.from_env(tmp_path / "data")
    cli = _MultiWorkerFakeColabCLI(paths)
    mgr = StudioManager(paths, Path(__file__).resolve().parent.parent / "worker_payload", cli=cli)
    cli.sessions["openmesh-1"] = "L4"
    mgr.db.update_worker("worker-1", status="ACTIVE_IDLE", worker_health="HEALTHY")
    async with mgr._runtime_lock:
        stop = asyncio.create_task(mgr.disconnect_all_workers(reason="Queue completed", only_if_drained=True))
        await asyncio.sleep(0)
        assert not stop.done()
        await _create_and_enqueue_jobs(mgr, ["trellis2"])
    await stop
    assert not cli.stop_calls
    assert mgr.db.get_worker("worker-1")["status"] == "ACTIVE_IDLE"


@pytest.mark.asyncio
async def test_legacy_worker_allocation_uses_one_inventory(tmp_path, monkeypatch):
    paths = StudioPaths.from_env(tmp_path / "data")
    cli = _MultiWorkerFakeColabCLI(paths)
    mgr = StudioManager(paths, Path(__file__).resolve().parent.parent / "worker_payload", cli=cli)
    cli.sessions["openmesh"] = "L4"
    inventories = 0
    list_sessions = cli.list_sessions

    async def inventory():
        nonlocal inventories
        inventories += 1
        return await list_sessions()

    async def unexpected_probe(session_name):
        pytest.fail(f"Redundant session probe for {session_name}")

    monkeypatch.setattr(cli, "list_sessions", inventory)
    monkeypatch.setattr(cli, "has_session", unexpected_probe)
    worker = await mgr.connect_worker("worker-1", "L4")
    assert worker["session_name"] == "openmesh"
    assert inventories == 1
    assert not cli.create_calls
