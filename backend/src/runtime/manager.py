from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import json
import os
import shutil
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

from src.assets.alpha_material_fixer import repair_glb_transparency_file
from src.assets.export_presets import EXPORT_PRESETS, generate_export_preset, look_config_to_refine_options
from src.assets.glb_validator import GLBValidationError, build_quality_audit, validate_glb_file
from src.assets.hard_surface_refiner import refine_hard_surface_glb
from src.assets.material_refiner import refine_glb_materials
from src.assets.mesh_metrics import compare_glb_metrics, compute_mesh_quality_metrics
from src.assets.transform_processor import apply_transform_to_glb, detect_upright_orientation, get_glb_dimensions
from src.config import (
    CCU_SHUTDOWN_RESERVE,
    COLAB_SESSION_NAME,
    ESTIMATED_BURN_RATE_PER_HOUR,
    FORBIDDEN_QUANTIZED_PATTERNS,
    SUPPORTED_GPUS,
    ModelId,
    StudioPaths,
    checkpoints_for_model,
)
from src.db import StudioDB
from src.preparation.birefnet_local import BgMode, LocalBiRefNetProcessor, image_needs_birefnet
from src.preparation.google_auth import GoogleAuthManager
from src.preparation.hf_preflight import HuggingFaceManager
from src.preparation.multiview_prep import (
    CANONICAL_SLOTS,
    QwenMultiViewSynthesizerConfig,
    normalize_multiview_set,
    plan_missing_view_synthesis,
    slice_turnaround_sheet,
)
from src.preparation.worker_bundle import ensure_worker_bundle
from src.runtime.colab_cli import ColabCLI, ColabCLIError


ACTIVE_JOB_STATUSES = (
    "CUTOUT_PROCESSING",
    "QUEUED",
    "PREPARING_MODELS",
    "RUNNING",
    "TRANSFERRING_GLB",
    "VALIDATING",
)
CLEANUP_JOB_STATUSES = ("FAILED", "FAILED_OOM", "CANCELLED")


def _dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    total = 0
    for p in path.rglob("*"):
        if p.is_file():
            try:
                total += p.stat().st_size
            except OSError:
                pass
    return total


def _canonical_uuid(value: str | None) -> str | None:
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    if not stripped:
        return None
    try:
        return str(uuid.UUID(stripped))
    except (ValueError, AttributeError, TypeError):
        return None


class EventBroadcaster:
    """In-memory pub/sub fanning live state updates out to connected SSE browser clients."""

    def __init__(self) -> None:
        self._subscribers: set[asyncio.Queue[dict[str, Any]]] = set()

    def subscribe(self) -> asyncio.Queue[dict[str, Any]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=256)
        self._subscribers.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue[dict[str, Any]]) -> None:
        self._subscribers.discard(q)

    def publish(self, event_type: str, data: dict[str, Any]) -> None:
        msg = {"type": event_type, "ts": time.time(), "data": data}
        for q in list(self._subscribers):
            if q.full():
                try:
                    q.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            try:
                q.put_nowait(msg)
            except asyncio.QueueFull:
                pass


class StudioManager:
    """Authoritative orchestrator for Colab runtime lifecycle, 10-CU budget guard, 15m idle watchdog,
    local CPU BiRefNet cutouts, FIFO queue processing, and Issue #220 reconnect resilience."""

    def __init__(self, paths: StudioPaths, worker_payload_dir: Path, cli: ColabCLI | None = None) -> None:
        self.paths = paths
        self.worker_payload_dir = worker_payload_dir
        self.db = StudioDB(paths.db_file)
        self.cli = cli or ColabCLI(paths)
        self.google_auth = GoogleAuthManager(paths, self.cli)
        self.hf = HuggingFaceManager(paths)
        self.birefnet = LocalBiRefNetProcessor(paths)
        self.events = EventBroadcaster()

        self._runtime_lock = asyncio.Lock()
        self._queue_wakeup = asyncio.Event()
        self._bg_tasks: list[asyncio.Task[Any]] = []
        self._stopping = False
        self._last_ccu_tick_at: float | None = None
        self._ran_job_since_connect = False
        self._consecutive_health_failures = 0
        self._prep_state: dict[str, Any] = {
            "running": False,
            "stage": "idle",
            "bytes_done": 0,
            "bytes_total": 0,
            "speed_mbps": 0.0,
            "error": None,
        }

    # --- Lifecycle ---
    async def start(self) -> None:
        self._stopping = False
        await self.reconcile_on_startup()
        self._bg_tasks = [
            asyncio.create_task(self._queue_worker_loop(), name="fifo_queue_worker"),
            asyncio.create_task(self._watchdog_and_health_loop(), name="idle_and_ccu_watchdog"),
        ]

    async def shutdown(self) -> None:
        self._stopping = True
        self._queue_wakeup.set()
        for t in self._bg_tasks:
            t.cancel()
        await asyncio.gather(*self._bg_tasks, return_exceptions=True)
        self._bg_tasks.clear()

    def _broadcast_snapshot(self) -> None:
        self.events.publish(
            "snapshot",
            {
                "runtime": self.db.get_runtime(),
                "settings": self.db.get_settings(),
                "preparation": self._prep_state,
            },
        )

    def _broadcast_job(self, job_id: str) -> None:
        job = self.db.get_job(job_id)
        if job:
            self.events.publish("job_updated", {"job": job})

    # --- Startup Reconciliation ---
    async def reconcile_on_startup(self) -> None:
        """Detect existing Colab runtimes on startup to prevent orphaned sessions or duplicate allocations."""
        # Clean up any local cutout tasks interrupted by container restart
        for j in self.db.list_jobs(limit=200):
            if j["status"] == "CUTOUT_PROCESSING":
                self.db.update_job(
                    j["id"],
                    status="FAILED",
                    stage="Cutout Interrupted",
                    error_code="RESTART_INTERRUPTED",
                    error_message="Container restarted during local cutout extraction.",
                    recovery_actions=[{"action": "reprocess_cutout", "label": "Re-run Local Cutout"}],
                )

        if not self.cli.is_installed():
            self.db.update_runtime(status="DISCONNECTED", worker_health="OFFLINE", active_job_id=None)
            return

        try:
            has_remote = await self.cli.has_session(COLAB_SESSION_NAME)
        except ColabCLIError:
            self.db.update_runtime(status="DISCONNECTED", worker_health="OFFLINE", active_job_id=None)
            return

        now = time.time()
        inflight = self.db.get_inflight_job()

        if not has_remote:
            if inflight:
                self.db.update_job(
                    inflight["id"],
                    status="FAILED",
                    stage="Runtime Lost",
                    error_code="RUNTIME_GONE",
                    error_message="Remote Colab runtime terminated while Studio was offline.",
                    recovery_actions=[{"action": "retry", "label": "Re-queue Job"}],
                )
            self.db.update_runtime(
                status="DISCONNECTED",
                worker_health="OFFLINE",
                active_job_id=None,
                idle_deadline_at=None,
                status_detail="No active Colab session.",
            )
            return

        # Active remote Colab session exists — adopt it without allocating a duplicate!
        settings = self.db.get_settings()
        idle_deadline = None if settings["keep_gpu_warm"] else (now + int(settings["idle_timeout_seconds"]))
        self._last_ccu_tick_at = now
        self.db.update_runtime(
            status="ACTIVE_BUSY" if inflight else "ACTIVE_IDLE",
            session_name=COLAB_SESSION_NAME,
            connected_at=self.db.get_runtime().get("connected_at") or now,
            last_active_at=now,
            idle_deadline_at=None if inflight else idle_deadline,
            worker_health="HEALTHY",
            status_detail="Adopted existing Colab runtime on startup.",
            last_error=None,
        )
        await self._refresh_ccu_usage()
        await self._poll_remote_worker_health()
        self._queue_wakeup.set()

    # --- Preparation & Cache ---
    def get_preparation_status(self) -> dict[str, Any]:
        return {
            **self._prep_state,
            "cache": self.hf.get_cache_summary(),
        }

    async def prepare_local_environment(self, *, mirror_3d_weights: bool = False) -> dict[str, Any]:
        if self._prep_state["running"]:
            return self.get_preparation_status()

        self._prep_state.update(
            {"running": True, "stage": "Verifying Hugging Face manifests...", "bytes_done": 0, "bytes_total": 0, "error": None}
        )
        self._broadcast_snapshot()
        try:
            preflight = await self.hf.verify_preflight()
            if not preflight.get("ok"):
                errs = "; ".join(preflight.get("errors") or ["Preflight failed"])
                raise RuntimeError(errs)

            self._prep_state.update({"stage": "Packaging pinned ComfyUI v0.48.0 worker bundle..."})
            self._broadcast_snapshot()
            await ensure_worker_bundle(self.paths, self.worker_payload_dir)

            self._prep_state.update({"stage": "Caching local BiRefNet checkpoint (444 MB)..."})
            self._broadcast_snapshot()

            def _biref_cb(done: int, total: int, mbps: float) -> None:
                self._prep_state.update(
                    {
                        "stage": "Caching local BiRefNet checkpoint...",
                        "bytes_done": done,
                        "bytes_total": total,
                        "speed_mbps": round(mbps, 2),
                    }
                )
                self._broadcast_snapshot()

            await self.hf.ensure_birefnet_cached(progress_cb=_biref_cb)

            if mirror_3d_weights or self.db.get_settings().get("local_mirror_enabled"):
                def _mirror_cb(key: str, done: int, total: int, mbps: float) -> None:
                    self._prep_state.update(
                        {
                            "stage": f"Mirroring {key} locally...",
                            "bytes_done": done,
                            "bytes_total": total,
                            "speed_mbps": round(mbps, 2),
                        }
                    )
                    self._broadcast_snapshot()

                await self.hf.mirror_all_3d_checkpoints(progress_cb=_mirror_cb)

            self._prep_state.update({"running": False, "stage": "Ready", "speed_mbps": 0.0, "error": None})
            self._broadcast_snapshot()
            return self.get_preparation_status()
        except Exception as exc:
            self._prep_state.update({"running": False, "stage": "Failed", "error": str(exc)})
            self._broadcast_snapshot()
            raise

    # --- Compute Unit Budget Tracking ---
    async def _refresh_ccu_usage(self) -> dict[str, Any]:
        settings = self.db.get_settings()
        rt = self.db.get_runtime()
        now = time.time()

        # Integrate wall-clock burn while runtime is allocated
        is_allocated = rt["status"] in ("ALLOCATING", "BOOTSTRAPPING", "ACTIVE_IDLE", "ACTIVE_BUSY", "RECONNECTING")
        tracked = float(settings.get("ccu_consumed_tracked") or 0.0)
        if is_allocated and self._last_ccu_tick_at is not None:
            dt_hours = max(0.0, (now - self._last_ccu_tick_at) / 3600.0)
            rate = float(rt.get("ccu_burn_rate_per_hour") or ESTIMATED_BURN_RATE_PER_HOUR.get(rt["gpu_type"], 4.82))
            tracked += dt_hours * rate
        self._last_ccu_tick_at = now if is_allocated else None

        balance = rt.get("ccu_balance")
        burn_rate = rt.get("ccu_burn_rate_per_hour")
        try:
            usage = await self.cli.get_usage()
            if usage.balance is not None:
                balance = usage.balance
                baseline = settings.get("ccu_baseline_balance")
                if baseline is None:
                    self.db.update_settings(ccu_baseline_balance=balance)
                else:
                    delta_from_balance = max(0.0, float(baseline) - float(balance))
                    tracked = max(tracked, delta_from_balance)
            if usage.burn_rate_per_hour is not None and usage.burn_rate_per_hour > 0:
                burn_rate = usage.burn_rate_per_hour
        except ColabCLIError:
            pass

        if burn_rate is None and is_allocated:
            burn_rate = ESTIMATED_BURN_RATE_PER_HOUR.get(rt["gpu_type"], 4.82)

        self.db.update_settings(ccu_consumed_tracked=round(tracked, 4))
        self.db.update_runtime(ccu_balance=balance, ccu_burn_rate_per_hour=burn_rate)
        return {
            "consumed": tracked,
            "cap": float(settings["ccu_budget_cap"]),
            "remaining": float(settings["ccu_budget_cap"]) - tracked,
            "balance": balance,
            "burn_rate": burn_rate,
        }

    def _check_budget_allows_work(self) -> None:
        s = self.db.get_settings()
        remaining = float(s["ccu_budget_cap"]) - float(s["ccu_consumed_tracked"])
        if remaining <= CCU_SHUTDOWN_RESERVE:
            raise RuntimeError(
                f"Compute-unit safety cap reached ({s['ccu_consumed_tracked']:.2f} / {s['ccu_budget_cap']:.2f} CU used; "
                f"{CCU_SHUTDOWN_RESERVE:.2f} CU reserved for safe shutdown). Increase budget cap in Settings if authorized."
            )

    # --- Runtime Connection, Bootstrap & Verified Disconnection ---
    async def connect_runtime(self, gpu_type: str | None = None) -> dict[str, Any]:
        async with self._runtime_lock:
            settings = self.db.get_settings()
            gpu = (gpu_type or settings.get("preferred_gpu") or "L4").upper()
            if gpu not in SUPPORTED_GPUS:
                raise ValueError(f"Unsupported GPU '{gpu}'. Supported: {SUPPORTED_GPUS}")

            self._check_budget_allows_work()
            self.db.update_settings(preferred_gpu=gpu)

            rt = self.db.get_runtime()
            if rt["status"] in ("ACTIVE_IDLE", "ACTIVE_BUSY") and rt["worker_health"] == "HEALTHY":
                return rt

            self.db.update_runtime(
                status="ALLOCATING",
                gpu_type=gpu,
                status_detail=f"Checking existing Colab sessions before requesting {gpu}...",
                last_error=None,
            )
            self._broadcast_snapshot()

            try:
                # Record baseline CCU balance prior to allocation
                await self._refresh_ccu_usage()
                self._check_budget_allows_work()

                already_exists = await self.cli.has_session(COLAB_SESSION_NAME)
                if not already_exists:
                    self.db.update_runtime(
                        status="ALLOCATING",
                        status_detail=f"Allocating Google Colab {gpu} GPU session...",
                    )
                    self._broadcast_snapshot()
                    await self.cli.create_session(COLAB_SESSION_NAME, gpu)

                now = time.time()
                self._last_ccu_tick_at = now
                self._ran_job_since_connect = False
                self.db.update_runtime(
                    status="BOOTSTRAPPING",
                    connected_at=now,
                    last_active_at=now,
                    idle_deadline_at=None,
                    status_detail="Preparing pinned ComfyUI v0.48.0 headless runtime...",
                )
                self._broadcast_snapshot()

                bundle_meta = await ensure_worker_bundle(self.paths, self.worker_payload_dir)
                await self._bootstrap_remote_worker(bundle_meta)

                now = time.time()
                s = self.db.get_settings()
                idle_deadline = None if s["keep_gpu_warm"] else (now + int(s["idle_timeout_seconds"]))
                updated = self.db.update_runtime(
                    status="ACTIVE_IDLE",
                    worker_health="HEALTHY",
                    last_active_at=now,
                    last_heartbeat_at=now,
                    idle_deadline_at=idle_deadline,
                    status_detail=f"Connected to {gpu} — Headless ComfyUI v0.48.0 ready.",
                    last_error=None,
                )
                self._consecutive_health_failures = 0
                await self._refresh_ccu_usage()
                self._broadcast_snapshot()
                self._queue_wakeup.set()
                return updated

            except Exception as exc:
                self.db.update_runtime(
                    status="FAILED",
                    worker_health="OFFLINE",
                    status_detail="Failed to connect or bootstrap Colab runtime.",
                    last_error=str(exc),
                )
                self._broadcast_snapshot()
                raise

    async def _bootstrap_remote_worker(self, bundle_meta: dict[str, Any]) -> None:
        remote_dir = "/content/openmesh"
        remote_archive = f"{remote_dir}/worker_bundle.tar.zst"
        expected_sha = bundle_meta["sha256"]

        # Check if matching bundle is already extracted on the VM
        probe_code = (
            "import json, pathlib\n"
            "p = pathlib.Path('/content/openmesh/bundle.sha256')\n"
            "print('__OM_PROBE__:' + json.dumps({'sha': p.read_text().strip() if p.exists() else ''}))\n"
        )
        probe_out = await self.cli.exec_python(COLAB_SESSION_NAME, probe_code, timeout=45.0)
        remote_sha = ""
        for line in probe_out.splitlines():
            if "__OM_PROBE__:" in line:
                remote_sha = json.loads(line.split("__OM_PROBE__:", 1)[1]).get("sha", "")

        upload_mbps: float | None = None
        if remote_sha != expected_sha:
            await self.cli.exec_python(
                COLAB_SESSION_NAME,
                "import pathlib; pathlib.Path('/content/openmesh').mkdir(parents=True, exist_ok=True)\n",
                timeout=30.0,
            )
            self.db.update_runtime(
                status_detail=f"Uploading worker bundle ({bundle_meta['size_bytes'] / 1_000_000:.1f} MB)..."
            )
            self._broadcast_snapshot()
            metrics = await self.cli.upload_file(COLAB_SESSION_NAME, self.paths.worker_bundle_file, remote_archive)
            upload_mbps = round(metrics.speed_mbps, 2)

        # Upload bootstrap.py directly as entrypoint and execute
        remote_bootstrap = f"{remote_dir}/bootstrap_entry.py"
        await self.cli.upload_file(
            COLAB_SESSION_NAME,
            self.worker_payload_dir / "bootstrap.py",
            remote_bootstrap,
            timeout=60.0,
        )
        self.db.update_runtime(status_detail="Starting headless ComfyUI v0.48.0 & benchmarking download speed...")
        self._broadcast_snapshot()

        boot_cfg = json.dumps(
            {
                "archive_path": remote_archive,
                "expected_sha256": expected_sha,
                "hf_token": self.hf.get_saved_token(),
            }
        )
        run_code = (
            "import subprocess, sys\n"
            f"r = subprocess.run([sys.executable, {remote_bootstrap!r}, {boot_cfg!r}], text=True, capture_output=True)\n"
            "print(r.stdout)\n"
            "if r.returncode != 0:\n"
            "    raise RuntimeError(r.stderr or r.stdout)\n"
        )
        boot_out = await self.cli.exec_python(COLAB_SESSION_NAME, run_code, timeout=300.0)
        boot_data: dict[str, Any] | None = None
        for line in boot_out.splitlines():
            if "__OM_BOOTSTRAP__:" in line:
                boot_data = json.loads(line.split("__OM_BOOTSTRAP__:", 1)[1])

        if not boot_data or not boot_data.get("ok"):
            raise RuntimeError(f"Unexpected remote bootstrap output: {boot_out[-1000:]}")

        hf_mbps = boot_data.get("measured_hf_download_mbps")
        s_updates: dict[str, Any] = {}
        if upload_mbps is not None:
            s_updates["measured_upload_mbps"] = upload_mbps
        if hf_mbps is not None:
            s_updates["measured_hf_download_mbps"] = hf_mbps

        cur_s = self.db.get_settings()
        eff_up = upload_mbps if upload_mbps is not None else cur_s.get("measured_upload_mbps")
        eff_hf = hf_mbps if hf_mbps is not None else cur_s.get("measured_hf_download_mbps")
        if eff_up is not None and eff_hf is not None:
            s_updates["preferred_restore_method"] = (
                "local_upload" if (cur_s.get("local_mirror_enabled") and eff_up > eff_hf) else "hf_direct"
            )
        elif eff_hf is not None:
            s_updates["preferred_restore_method"] = "hf_direct"

        if s_updates:
            self.db.update_settings(**s_updates)

        hw = boot_data.get("hardware") or {}
        self.db.update_runtime(
            gpu_name_reported=hw.get("gpu_name"),
            gpu_util_pct=hw.get("gpu_util_pct"),
            vram_used_mb=hw.get("vram_used_mb"),
            vram_total_mb=hw.get("vram_total_mb"),
            ram_used_mb=hw.get("ram_used_mb"),
            ram_total_mb=hw.get("ram_total_mb"),
        )

    async def disconnect_runtime(self, *, reason: str = "Disconnected by user") -> dict[str, Any]:
        async with self._runtime_lock:
            self.db.update_runtime(status="DISCONNECTING", status_detail=f"Stopping Colab runtime ({reason})...")
            self._broadcast_snapshot()

            await self._refresh_ccu_usage()
            confirmed = True
            try:
                if await self.cli.has_session(COLAB_SESSION_NAME):
                    confirmed = await self.cli.stop_session_verified(COLAB_SESSION_NAME, max_attempts=3)
            except ColabCLIError as exc:
                confirmed = False
                self.db.update_runtime(
                    status="FAILED",
                    status_detail="Could not verify Colab runtime termination!",
                    last_error=f"Stop verification failed: {exc}. Run `colab sessions` / check Colab UI immediately.",
                )
                self._broadcast_snapshot()
                raise

            if not confirmed:
                self.db.update_runtime(
                    status="FAILED",
                    status_detail="Colab session still listed after stop attempts!",
                    last_error="Session 'openmesh' remained visible in `colab sessions`. Check Colab active runtimes.",
                )
                self._broadcast_snapshot()
                raise RuntimeError("Failed to confirm Colab session termination.")

            self._last_ccu_tick_at = None
            self._consecutive_health_failures = 0
            updated = self.db.update_runtime(
                status="DISCONNECTED",
                worker_health="OFFLINE",
                active_job_id=None,
                loaded_models=[],
                idle_deadline_at=None,
                gpu_util_pct=None,
                vram_used_mb=None,
                ram_used_mb=None,
                status_detail=reason,
                last_error=None,
            )
            self._broadcast_snapshot()
            return updated

    def extend_idle_timer(self, extra_seconds: int | None = None) -> dict[str, Any]:
        s = self.db.get_settings()
        rt = self.db.get_runtime()
        if rt["status"] != "ACTIVE_IDLE":
            return rt
        delta = extra_seconds if extra_seconds is not None else int(s["idle_timeout_seconds"])
        base = max(time.time(), float(rt.get("idle_deadline_at") or time.time()))
        updated = self.db.update_runtime(idle_deadline_at=base + delta, last_active_at=time.time())
        self._broadcast_snapshot()
        return updated

    def apply_settings_update(self, **fields: Any) -> dict[str, Any]:
        s = self.db.update_settings(**fields)
        rt = self.db.get_runtime()
        if rt["status"] == "ACTIVE_IDLE":
            if s["keep_gpu_warm"]:
                self.db.update_runtime(idle_deadline_at=None)
            else:
                last_act = float(rt.get("last_active_at") or time.time())
                self.db.update_runtime(idle_deadline_at=last_act + int(s["idle_timeout_seconds"]))
        self._broadcast_snapshot()
        return s

    # --- Image Upload, Local CPU BiRefNet Cutout & Approval ---
    async def upload_and_prepare_cutout(
        self,
        *,
        filename: str,
        file_bytes: bytes,
        model: ModelId,
        bg_mode: BgMode,
        params: dict[str, Any],
    ) -> dict[str, Any]:
        # Validate quality guardrails: never allow quantized parameters
        for v in params.values():
            if isinstance(v, str) and any(p in v.lower() for p in FORBIDDEN_QUANTIZED_PATTERNS):
                raise ValueError(f"Quantized model setting '{v}' is forbidden.")

        job_id = uuid.uuid4().hex[:12]
        job_upload_dir = self.paths.uploads_dir / job_id
        job_upload_dir.mkdir(parents=True, exist_ok=True)
        safe_ext = Path(filename).suffix.lower()
        if safe_ext not in (".png", ".jpg", ".jpeg", ".webp"):
            safe_ext = ".png"
        source_path = job_upload_dir / f"source{safe_ext}"
        source_path.write_bytes(file_bytes)

        job = self.db.create_job(
            job_id=job_id,
            status="CUTOUT_PROCESSING",
            model=model,
            bg_mode=bg_mode,
            params=params,
            source_filename=filename,
            source_image_path=str(source_path),
        )
        self.db.append_job_event(job_id, "uploaded", f"Uploaded {filename} ({len(file_bytes) / 1024:.1f} KB)")
        self._broadcast_job(job_id)

        asyncio.create_task(self._run_local_cutout_task(job_id, source_path, bg_mode))
        return job

    async def upload_multiview_and_prepare_cutouts(
        self,
        *,
        front: tuple[str, bytes],
        extra_views: dict[str, tuple[str, bytes]],
        bg_mode: BgMode,
        params: dict[str, Any],
    ) -> dict[str, Any]:
        for v in params.values():
            if isinstance(v, str) and any(p in v.lower() for p in FORBIDDEN_QUANTIZED_PATTERNS):
                raise ValueError(f"Quantized model setting '{v}' is forbidden.")

        job_id = uuid.uuid4().hex[:12]
        job_upload_dir = self.paths.uploads_dir / job_id
        job_upload_dir.mkdir(parents=True, exist_ok=True)

        def _save_view(fname: str, data: bytes, prefix: str) -> Path:
            ext = Path(fname).suffix.lower()
            if ext not in (".png", ".jpg", ".jpeg", ".webp"):
                ext = ".png"
            p = job_upload_dir / f"{prefix}{ext}"
            p.write_bytes(data)
            return p

        front_name, front_bytes = front
        source_path = _save_view(front_name, front_bytes, "source")
        extra_sources: dict[str, Path] = {}
        for view_key in ("left", "back", "right"):
            if view_key in extra_views:
                v_fname, v_bytes = extra_views[view_key]
                extra_sources[view_key] = _save_view(v_fname, v_bytes, f"source_{view_key}")

        merged_params = dict(params)
        merged_params["_multiview_sources"] = {k: str(p) for k, p in extra_sources.items()}

        job = self.db.create_job(
            job_id=job_id,
            status="CUTOUT_PROCESSING",
            model="pixal3d_multiview",
            bg_mode=bg_mode,
            params=merged_params,
            source_filename=front_name,
            source_image_path=str(source_path),
        )
        view_count = 1 + len(extra_sources)
        self.db.append_job_event(
            job_id,
            "uploaded",
            f"Uploaded {view_count} multiview reference image(s) (front={front_name})",
        )
        self._broadcast_job(job_id)

        asyncio.create_task(self._run_local_cutout_task(job_id, source_path, bg_mode, extra_sources=extra_sources))
        return job

    async def _run_local_cutout_task(
        self,
        job_id: str,
        source_path: Path,
        bg_mode: BgMode,
        *,
        extra_sources: dict[str, Path] | None = None,
    ) -> None:
        cutout_path = self.paths.uploads_dir / job_id / "cutout.png"
        try:
            job_row = self.db.get_job(job_id)
            if extra_sources is None and job_row:
                raw_mv = (job_row.get("params") or {}).get("_multiview_sources") or {}
                if raw_mv:
                    extra_sources = {k: Path(v) for k, v in raw_mv.items()}

            all_sources = [source_path] + list((extra_sources or {}).values())
            needs_model = False
            for sp in all_sources:
                if await asyncio.to_thread(image_needs_birefnet, sp, bg_mode):
                    needs_model = True
                    break
            if needs_model and not self.hf.is_birefnet_cached():
                self.db.update_job(
                    job_id,
                    stage="Caching Local BiRefNet (One-Time 444 MB)",
                    stage_detail="Downloading MIT-licensed BiRefNet for local CPU cutout...",
                )
                self._broadcast_job(job_id)
                await self.hf.ensure_birefnet_cached()

            res = await self.birefnet.process_image(
                source_path,
                cutout_path,
                bg_mode=bg_mode,
                birefnet_checkpoint=self.hf.get_birefnet_local_path(),
            )
            mv_cutout_paths: dict[str, str] = {}
            mv_raw_cutouts: dict[str, str] = {}
            is_mv = bool(extra_sources) or (job_row and job_row.get("model") == "pixal3d_multiview")
            if is_mv:
                front_raw_p = self.paths.uploads_dir / job_id / "cutout_raw_front.png"
                shutil.copy2(cutout_path, front_raw_p)
                mv_raw_cutouts["front"] = str(front_raw_p)

            for view_key, src_p in (extra_sources or {}).items():
                raw_out_p = self.paths.uploads_dir / job_id / f"cutout_raw_{view_key}.png"
                out_p = self.paths.uploads_dir / job_id / f"cutout_{view_key}.png"
                await self.birefnet.process_image(
                    src_p,
                    raw_out_p,
                    bg_mode=bg_mode,
                    birefnet_checkpoint=self.hf.get_birefnet_local_path(),
                )
                mv_raw_cutouts[view_key] = str(raw_out_p)
                mv_cutout_paths[view_key] = str(out_p)

            reason_labels = {
                "skipped_existing_alpha": "Transparent PNG detected — preserved existing alpha cutout.",
                "birefnet_local_cpu": f"Local CPU BiRefNet cutout ready ({res.elapsed_seconds:.1f}s, $0 GPU cost).",
                "birefnet_forced_cpu": f"Forced local CPU BiRefNet cutout ready ({res.elapsed_seconds:.1f}s).",
                "skipped_by_user": "Background removal skipped per user setting.",
            }
            detail = reason_labels.get(res.reason, res.reason)

            update_kwargs: dict[str, Any] = {
                "status": "AWAITING_CUTOUT_APPROVAL",
                "cutout_image_path": str(cutout_path),
                "cutout_reason": res.reason,
                "stage": "Awaiting Cutout Approval",
                "stage_detail": detail,
                "error_code": None,
                "error_message": None,
                "recovery_actions": [],
            }
            if is_mv and job_row:
                next_params = dict(job_row.get("params") or {})
                flip_slots = set(next_params.get("_multiview_flipped") or [])
                excluded_slots = set(next_params.get("_multiview_excluded") or [])
                views_bytes = {
                    slot: Path(p).read_bytes()
                    for slot, p in mv_raw_cutouts.items()
                    if Path(p).exists()
                }
                norm_res = await asyncio.to_thread(
                    normalize_multiview_set,
                    views_bytes,
                    bg_mode="skip" if bg_mode == "skip" else "auto",
                    birefnet=None,
                    flip_slots=flip_slots,
                    excluded_slots=excluded_slots,
                )
                for slot, png_bytes in norm_res["normalized_pngs"].items():
                    dst_p = cutout_path if slot == "front" else (self.paths.uploads_dir / job_id / f"cutout_{slot}.png")
                    dst_p.write_bytes(png_bytes)
                    if slot != "front":
                        mv_cutout_paths[slot] = str(dst_p)

                active_extra = [s for s in mv_cutout_paths if s not in excluded_slots]
                next_params["_multiview_paths"] = mv_cutout_paths
                next_params["_multiview_raw_cutouts"] = mv_raw_cutouts
                next_params["_multiview_normalized"] = True
                next_params["_multiview_diagnostics"] = norm_res["diagnostics"]
                next_params["_multiview_excluded"] = sorted(excluded_slots)
                next_params["_multiview_flipped"] = sorted(flip_slots)
                next_params["_multiview_fallback_single_view"] = len(active_extra) == 0
                synth_enabled = bool(next_params.get("synthesize_missing_views", False))
                next_params["_multiview_synthesis_plan"] = plan_missing_view_synthesis(
                    [s for s in ("front", *active_extra) if s in CANONICAL_SLOTS],  # type: ignore[misc]
                    config=QwenMultiViewSynthesizerConfig(enabled=synth_enabled),
                )
                update_kwargs["params"] = next_params
                warn_cnt = sum(
                    1
                    for d in norm_res["diagnostics"].values()
                    if d.get("status") in ("warning", "error")
                )
                detail = (
                    f"{detail} ({1 + len(mv_cutout_paths)} shared-scale multiview cutouts ready"
                    + (f", {warn_cnt} view warning(s)" if warn_cnt else "")
                    + ")"
                )
                update_kwargs["stage_detail"] = detail

            self.db.update_job(job_id, **update_kwargs)
            self.db.append_job_event(
                job_id,
                "cutout_ready",
                detail,
                payload={"reason": res.reason, "elapsed_seconds": round(res.elapsed_seconds, 2)},
            )
            self._broadcast_job(job_id)
        except Exception as exc:
            self.db.update_job(
                job_id,
                status="FAILED",
                stage="Cutout Failed",
                error_code="CUTOUT_ERROR",
                error_message=str(exc),
                recovery_actions=[
                    {"action": "reprocess_cutout", "label": "Retry Local Cutout"},
                    {"action": "skip_cutout", "label": "Skip Background Removal"},
                ],
            )
            self.db.append_job_event(job_id, "cutout_failed", str(exc), level="ERROR")
            self._broadcast_job(job_id)

    async def reprocess_cutout(self, job_id: str, bg_mode: BgMode) -> dict[str, Any]:
        job = self.db.get_job(job_id)
        if not job:
            raise KeyError(f"Job not found: {job_id}")
        if job["status"] in ("PREPARING_MODELS", "RUNNING", "TRANSFERRING_GLB", "VALIDATING"):
            raise ValueError("Cannot modify cutout while 3D generation is actively running.")
        updated = self.db.update_job(
            job_id,
            status="CUTOUT_PROCESSING",
            bg_mode=bg_mode,
            stage="Processing Cutout",
            stage_detail=f"Running local cutout ({bg_mode})...",
            error_code=None,
            error_message=None,
        )
        self._broadcast_job(job_id)
        asyncio.create_task(self._run_local_cutout_task(job_id, Path(job["source_image_path"]), bg_mode))
        return updated

    def approve_cutout_and_enqueue(
        self,
        job_id: str,
        *,
        model: ModelId | None = None,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        job = self.db.get_job(job_id)
        if not job:
            raise KeyError(f"Job not found: {job_id}")
        if not job.get("cutout_image_path") or not Path(job["cutout_image_path"]).exists():
            raise ValueError("Cutout image is not ready yet.")
        if job["status"] not in ("AWAITING_CUTOUT_APPROVAL", "FAILED", "FAILED_OOM", "CANCELLED"):
            if job["status"] == "QUEUED":
                return job
            raise ValueError(f"Cannot enqueue job from status {job['status']}")

        updates: dict[str, Any] = {
            "status": "QUEUED",
            "approved_at": time.time(),
            "stage": "Queued (FIFO)",
            "stage_detail": "Cutout approved. Waiting for connected GPU worker.",
            "error_code": None,
            "error_message": None,
            "recovery_actions": [],
            "sampler_step": None,
            "sampler_total_steps": None,
            "last_event_seq": 0,
            "remote_prompt_id": None,
            "started_at": None,
            "completed_at": None,
        }
        if model is not None:
            updates["model"] = model
        if params is not None:
            merged_p = dict(params)
            for k, v in (job.get("params") or {}).items():
                if str(k).startswith("_") and k not in merged_p:
                    merged_p[k] = v
            updates["params"] = merged_p

        eff_model = updates.get("model", job["model"])
        eff_params = updates.get("params", job.get("params") or {})
        if eff_model == "pixal3d_multiview":
            mv_paths = eff_params.get("_multiview_paths") or {}
            excluded = set(eff_params.get("_multiview_excluded") or [])
            active_extra = [k for k in mv_paths if k not in excluded]
            if len(active_extra) == 0:
                updates["model"] = "pixal3d"
                eff_params = dict(eff_params)
                eff_params["_multiview_fallback_single_view"] = True
                updates["params"] = eff_params
                self.db.append_job_event(
                    job_id,
                    "multiview_fallback",
                    "Automatically fell back to single-view Pixal3D (no active secondary views).",
                )

        updated = self.db.update_job(job_id, **updates)
        self.db.append_job_event(job_id, "queued", f"Approved cutout and added to FIFO queue ({updated['model']})")
        self._broadcast_job(job_id)
        self._queue_wakeup.set()
        return updated

    async def update_multiview_job(
        self,
        job_id: str,
        *,
        excluded_views: list[str] | None = None,
        flipped_views: list[str] | None = None,
        swap_slots: tuple[str, str] | None = None,
    ) -> dict[str, Any]:
        """Update multiview slot exclusions, horizontal flips, or slot swaps and re-normalize shared scale."""
        job = self.db.get_job(job_id)
        if not job:
            raise KeyError(f"Job not found: {job_id}")
        if job["status"] in ("PREPARING_MODELS", "RUNNING", "TRANSFERRING_GLB", "VALIDATING"):
            raise ValueError("Cannot edit multiview slots while 3D generation is actively running.")

        next_params = dict(job.get("params") or {})
        mv_sources = dict(next_params.get("_multiview_sources") or {})
        mv_raw_cutouts = dict(next_params.get("_multiview_raw_cutouts") or {})
        excluded_set = set(excluded_views if excluded_views is not None else (next_params.get("_multiview_excluded") or []))
        excluded_set.discard("front")  # Front slot is always kept as canonical anchor
        flipped_set = set(flipped_views if flipped_views is not None else (next_params.get("_multiview_flipped") or []))

        if swap_slots is not None:
            a, b = swap_slots
            if a not in CANONICAL_SLOTS or b not in CANONICAL_SLOTS or a == b:
                raise ValueError("Invalid swap_slots pair.")
            # Swap raw cutout paths and source paths
            all_raw = dict(mv_raw_cutouts)
            if "front" not in all_raw and job.get("cutout_image_path"):
                all_raw["front"] = str(job["cutout_image_path"])
            all_src = {"front": str(job["source_image_path"]), **mv_sources}

            ra, rb = all_raw.get(a), all_raw.get(b)
            sa, sb = all_src.get(a), all_src.get(b)
            if ra and rb:
                all_raw[a], all_raw[b] = rb, ra
            elif ra and not rb:
                all_raw[b] = ra
                all_raw.pop(a, None)
            elif rb and not ra:
                all_raw[a] = rb
                all_raw.pop(b, None)

            if sa and sb:
                all_src[a], all_src[b] = sb, sa
            elif sa and not sb:
                all_src[b] = sa
                all_src.pop(a, None)
            elif sb and not sa:
                all_src[a] = sb
                all_src.pop(b, None)

            # Update exclusion/flip membership across swapped slots
            a_ex, b_ex = (a in excluded_set), (b in excluded_set)
            excluded_set.discard(a)
            excluded_set.discard(b)
            if a_ex:
                excluded_set.add(b)
            if b_ex:
                excluded_set.add(a)
            excluded_set.discard("front")

            a_fl, b_fl = (a in flipped_set), (b in flipped_set)
            flipped_set.discard(a)
            flipped_set.discard(b)
            if a_fl:
                flipped_set.add(b)
            if b_fl:
                flipped_set.add(a)

            mv_raw_cutouts = {k: v for k, v in all_raw.items() if k in CANONICAL_SLOTS}
            mv_sources = {k: v for k, v in all_src.items() if k != "front" and v}
            if "front" in all_src:
                self.db.update_job(job_id, source_image_path=all_src["front"], source_filename=Path(all_src["front"]).name)

        views_bytes: dict[str, bytes] = {}
        for slot in CANONICAL_SLOTS:
            p_str = mv_raw_cutouts.get(slot)
            if not p_str and slot == "front":
                p_str = job.get("cutout_image_path") or job.get("source_image_path")
            if not p_str:
                p_str = mv_sources.get(slot)
            if p_str and Path(p_str).exists():
                views_bytes[slot] = Path(p_str).read_bytes()

        if "front" not in views_bytes:
            raise ValueError("Front view image is missing; cannot normalize multiview set.")

        norm_res = await asyncio.to_thread(
            normalize_multiview_set,
            views_bytes,
            bg_mode="skip" if job.get("bg_mode") == "skip" else "auto",
            birefnet=None,
            flip_slots=flipped_set,
            excluded_slots=excluded_set,
        )

        job_upload_dir = self.paths.uploads_dir / job_id
        cutout_path = job_upload_dir / "cutout.png"
        mv_cutout_paths: dict[str, str] = {}
        for slot, png_bytes in norm_res["normalized_pngs"].items():
            dst_p = cutout_path if slot == "front" else (job_upload_dir / f"cutout_{slot}.png")
            dst_p.write_bytes(png_bytes)
            if slot != "front":
                mv_cutout_paths[slot] = str(dst_p)

        active_extra = [s for s in mv_cutout_paths if s not in excluded_set]
        next_params["_multiview_sources"] = mv_sources
        next_params["_multiview_raw_cutouts"] = mv_raw_cutouts
        next_params["_multiview_paths"] = mv_cutout_paths
        next_params["_multiview_normalized"] = True
        next_params["_multiview_diagnostics"] = norm_res["diagnostics"]
        next_params["_multiview_excluded"] = sorted(excluded_set)
        next_params["_multiview_flipped"] = sorted(flipped_set)
        next_params["_multiview_fallback_single_view"] = len(active_extra) == 0

        updated = self.db.update_job(
            job_id,
            cutout_image_path=str(cutout_path),
            params=next_params,
        )
        self.db.append_job_event(
            job_id,
            "multiview_updated",
            f"Updated multiview slots ({1 + len(active_extra)} active views"
            + (", single-view fallback ready" if len(active_extra) == 0 else "")
            + ")",
        )
        self._broadcast_job(job_id)
        return updated

    # --- Asset Library & Collections ---
    def is_job_active(self, job: dict[str, Any]) -> bool:
        runtime = self.db.get_runtime()
        if runtime.get("active_job_id") == job["id"]:
            return True
        return str(job.get("status") or "") in ACTIVE_JOB_STATUSES

    def _job_storage_bytes(self, job_id: str) -> int:
        return _dir_size_bytes(self.paths.assets_dir / job_id) + _dir_size_bytes(self.paths.uploads_dir / job_id)

    def _delete_job_files(self, job_id: str) -> int:
        freed = self._job_storage_bytes(job_id)
        for root in (self.paths.assets_dir / job_id, self.paths.uploads_dir / job_id):
            if root.exists():
                shutil.rmtree(root, ignore_errors=True)
        return freed

    def update_job_library_metadata(
        self,
        job_id: str,
        *,
        display_name: str | None = None,
        clear_display_name: bool = False,
        is_favorite: bool | None = None,
        is_archived: bool | None = None,
        collection_id: str | None = None,
        clear_collection: bool = False,
        asset_group_id: str | None = None,
    ) -> dict[str, Any]:
        job = self.db.get_job(job_id)
        if not job:
            raise KeyError(f"Job not found: {job_id}")
        fields: dict[str, Any] = {}
        if clear_display_name:
            fields["display_name"] = None
        elif display_name is not None:
            cleaned = display_name.strip()
            fields["display_name"] = cleaned if cleaned else None
        if is_favorite is not None:
            fields["is_favorite"] = bool(is_favorite)
        if is_archived is not None:
            fields["is_archived"] = bool(is_archived)
        if clear_collection:
            fields["collection_id"] = None
        elif collection_id is not None:
            if collection_id == "":
                fields["collection_id"] = None
            else:
                if not self.db.get_collection(collection_id):
                    raise KeyError(f"Collection not found: {collection_id}")
                fields["collection_id"] = collection_id
        if asset_group_id is not None:
            fields["asset_group_id"] = asset_group_id or job_id
        if not fields:
            return job
        updated = self.db.update_job(job_id, **fields)
        self._broadcast_job(job_id)
        return updated

    def delete_job_and_files(self, job_id: str) -> dict[str, Any]:
        job = self.db.get_job(job_id)
        if not job:
            raise KeyError(f"Job not found: {job_id}")
        if self.is_job_active(job):
            raise PermissionError(f"Cannot delete active or queued job '{job_id}' ({job['status']}).")
        freed = self._delete_job_files(job_id)
        self.db.delete_job(job_id)
        self._broadcast_snapshot()
        return {"ok": True, "deleted_id": job_id, "freed_bytes": freed}

    def bulk_job_action(
        self,
        job_ids: list[str],
        action: str,
        *,
        collection_id: str | None = None,
    ) -> dict[str, Any]:
        unique_ids = list(dict.fromkeys(jid for jid in job_ids if jid))
        updated_ids: list[str] = []
        deleted_ids: list[str] = []
        skipped_active: list[str] = []
        freed_bytes = 0

        if action == "set_collection" and collection_id:
            if not self.db.get_collection(collection_id):
                raise KeyError(f"Collection not found: {collection_id}")

        for jid in unique_ids:
            job = self.db.get_job(jid)
            if not job:
                continue
            if action == "delete":
                if self.is_job_active(job):
                    skipped_active.append(jid)
                    continue
                freed_bytes += self._delete_job_files(jid)
                self.db.delete_job(jid)
                deleted_ids.append(jid)
            elif action == "favorite":
                self.db.update_job(jid, is_favorite=True)
                updated_ids.append(jid)
            elif action == "unfavorite":
                self.db.update_job(jid, is_favorite=False)
                updated_ids.append(jid)
            elif action == "archive":
                self.db.update_job(jid, is_archived=True)
                updated_ids.append(jid)
            elif action == "unarchive":
                self.db.update_job(jid, is_archived=False)
                updated_ids.append(jid)
            elif action == "set_collection":
                self.db.update_job(jid, collection_id=collection_id if collection_id else None)
                updated_ids.append(jid)
            else:
                raise ValueError(f"Unsupported bulk action '{action}'")

        self._broadcast_snapshot()
        return {
            "ok": True,
            "action": action,
            "updated_ids": updated_ids,
            "deleted_ids": deleted_ids,
            "skipped_active": skipped_active,
            "freed_bytes": freed_bytes,
        }

    def get_library_storage_summary(self) -> dict[str, Any]:
        jobs = self.db.list_jobs(limit=500)
        per_job_bytes: dict[str, int] = {}
        failed_cancelled_count = 0
        failed_cancelled_bytes = 0
        active_count = 0
        for j in jobs:
            jid = j["id"]
            b = self._job_storage_bytes(jid)
            per_job_bytes[jid] = b
            if self.is_job_active(j):
                active_count += 1
            elif j["status"] in CLEANUP_JOB_STATUSES:
                failed_cancelled_count += 1
                failed_cancelled_bytes += b

        assets_bytes = _dir_size_bytes(self.paths.assets_dir)
        uploads_bytes = _dir_size_bytes(self.paths.uploads_dir)
        return {
            "total_bytes": assets_bytes + uploads_bytes,
            "assets_bytes": assets_bytes,
            "uploads_bytes": uploads_bytes,
            "job_count": len(jobs),
            "active_count": active_count,
            "failed_cancelled_count": failed_cancelled_count,
            "failed_cancelled_bytes": failed_cancelled_bytes,
            "per_job_bytes": per_job_bytes,
        }

    def cleanup_failed_cancelled_jobs(self) -> dict[str, Any]:
        jobs = self.db.list_jobs(limit=500)
        deleted_ids: list[str] = []
        skipped_active: list[str] = []
        freed_bytes = 0
        for j in jobs:
            if j["status"] not in CLEANUP_JOB_STATUSES:
                continue
            if self.is_job_active(j):
                skipped_active.append(j["id"])
                continue
            freed_bytes += self._delete_job_files(j["id"])
            self.db.delete_job(j["id"])
            deleted_ids.append(j["id"])

        self._broadcast_snapshot()
        return {
            "ok": True,
            "deleted_count": len(deleted_ids),
            "deleted_ids": deleted_ids,
            "skipped_active": skipped_active,
            "freed_bytes": freed_bytes,
        }

    async def retry_job_as_new_version(self, job_id: str, *, enqueue: bool = True) -> dict[str, Any]:
        src_job = self.db.get_job(job_id)
        if not src_job:
            raise KeyError(f"Job not found: {job_id}")
        src_img = Path(src_job["source_image_path"])
        if not src_img.exists():
            raise ValueError("Source reference image is missing on disk; cannot retry.")

        new_id = uuid.uuid4().hex[:12]
        new_upload_dir = self.paths.uploads_dir / new_id
        new_upload_dir.mkdir(parents=True, exist_ok=True)
        new_src = new_upload_dir / src_img.name
        shutil.copy2(src_img, new_src)

        params = dict(src_job.get("params") or {})
        new_mv_sources: dict[str, str] = {}
        for slot, sp_str in (params.get("_multiview_sources") or {}).items():
            sp = Path(sp_str)
            if sp.exists():
                dst_sp = new_upload_dir / sp.name
                shutil.copy2(sp, dst_sp)
                new_mv_sources[slot] = str(dst_sp)
        if new_mv_sources:
            params["_multiview_sources"] = new_mv_sources
        params.pop("_multiview_paths", None)
        params.pop("_multiview_raw_cutouts", None)

        src_cutout_str = src_job.get("cutout_image_path")
        has_cutout = bool(src_cutout_str and Path(src_cutout_str).exists())
        new_cutout: Path | None = None
        if has_cutout and not new_mv_sources:
            new_cutout = new_upload_dir / "cutout.png"
            shutil.copy2(Path(src_cutout_str), new_cutout)

        group_id = src_job.get("asset_group_id") or src_job["id"]
        created = self.db.create_job(
            job_id=new_id,
            status="AWAITING_CUTOUT_APPROVAL" if new_cutout else "CUTOUT_PROCESSING",
            model=src_job["model"],
            bg_mode=src_job["bg_mode"],
            params=params,
            source_filename=src_job["source_filename"],
            source_image_path=str(new_src),
            cutout_image_path=str(new_cutout) if new_cutout else None,
            display_name=src_job.get("display_name"),
            collection_id=src_job.get("collection_id"),
            asset_group_id=group_id,
            parent_job_id=src_job["id"],
        )
        self.db.append_job_event(new_id, "retried", f"Created new version from {src_job['id']}")

        if new_cutout and enqueue:
            return self.approve_cutout_and_enqueue(new_id)

        if not new_cutout:
            asyncio.create_task(
                self._run_local_cutout_task(
                    new_id,
                    new_src,
                    src_job["bg_mode"],
                    extra_sources={k: Path(v) for k, v in new_mv_sources.items()} if new_mv_sources else None,
                )
            )
        self._broadcast_job(new_id)
        return created

    async def cancel_job(self, job_id: str) -> dict[str, Any]:
        job = self.db.get_job(job_id)
        if not job:
            raise KeyError(f"Job not found: {job_id}")

        if job["status"] in ("AWAITING_CUTOUT_APPROVAL", "QUEUED"):
            updated = self.db.update_job(
                job_id,
                status="CANCELLED",
                stage="Cancelled",
                stage_detail="Removed from queue before GPU execution.",
                completed_at=time.time(),
            )
            self.db.append_job_event(job_id, "cancelled", "Cancelled before remote execution")
            self._broadcast_job(job_id)
            return updated

        if job["status"] in ("PREPARING_MODELS", "RUNNING"):
            try:
                cancel_cmd = (
                    "import subprocess, sys\n"
                    f"subprocess.run([sys.executable, '/content/openmesh/openmesh_worker/supervisor/job_runner.py', 'cancel', {job_id!r}], check=False)\n"
                )
                await self.cli.exec_python(COLAB_SESSION_NAME, cancel_cmd, timeout=25.0)
            except Exception:
                pass
            updated = self.db.update_job(
                job_id,
                status="CANCELLED",
                stage="Cancelling...",
                stage_detail="Sent interrupt signal to remote ComfyUI worker.",
                completed_at=time.time(),
            )
            self.db.append_job_event(job_id, "cancel_sent", "Interrupt requested on remote ComfyUI worker", level="WARN")
            self._broadcast_job(job_id)
            return updated

        return job

    async def create_derivative_export(
        self,
        job_id: str,
        preset_key: str,
        *,
        apply_transform: bool = True,
        apply_lookdev: bool = False,
        backend: str | None = None,
        target_error: float | None = None,
        lock_border: bool = True,
        preserve_uv_seams: bool = True,
    ) -> dict[str, Any]:
        if preset_key not in EXPORT_PRESETS:
            raise ValueError(f"Unknown preset '{preset_key}'")
        job = self.db.get_job(job_id)
        if not job or not job.get("master_glb_path"):
            raise ValueError("Master GLB is not available for this job.")
        master_path = Path(job["master_glb_path"])
        out_path = self.paths.assets_dir / job_id / f"{preset_key}.glb"
        for p in (self.paths.assets_dir / job_id).glob(f"_export_{preset_key}_*.glb"):
            p.unlink(missing_ok=True)
        transform_row = self.db.get_job_transform(job_id) if apply_transform else None
        transform_cfg = transform_row.get("config") if transform_row else None
        look_row = self.db.get_job_look(job_id) if apply_lookdev else None
        look_cfg = look_row.get("config") if look_row else None
        info = await asyncio.to_thread(
            generate_export_preset,
            master_path,
            out_path,
            preset_key,
            transform_config=transform_cfg,
            look_config=look_cfg,
            backend=backend,
            target_error=target_error,
            lock_border=lock_border,
            preserve_uv_seams=preserve_uv_seams,
        )
        derivatives = dict(job.get("derivatives") or {})
        derivatives[preset_key] = info
        updated = self.db.update_job(job_id, derivatives=derivatives)
        self.db.append_job_event(
            job_id,
            "derivative_exported",
            f"Exported local preset {info['label']} ({info['face_count']:,} faces)",
            payload=info,
        )
        self._broadcast_job(job_id)
        return updated

    async def get_job_transform_state(self, job_id: str) -> dict[str, Any]:
        job = self.db.get_job(job_id)
        if not job:
            raise KeyError(f"Job not found: {job_id}")
        saved = self.db.get_job_transform(job_id)
        dims: dict[str, Any] | None = None
        if job.get("master_glb_path") and Path(job["master_glb_path"]).exists():
            dims = await asyncio.to_thread(get_glb_dimensions, Path(job["master_glb_path"]))
        return {
            "job_id": job_id,
            "config": saved["config"] if saved else None,
            "updated_at": saved["updated_at"] if saved else None,
            "raw_dimensions": dims["dimensions"] if dims else None,
            "raw_min": dims["min"] if dims else None,
            "raw_max": dims["max"] if dims else None,
        }

    async def auto_orient_job(
        self,
        job_id: str,
        *,
        pivot_mode: str = "bottom_center",
        normalize_scale: bool = False,
    ) -> dict[str, Any]:
        job = self.db.get_job(job_id)
        if not job:
            raise KeyError(f"Job not found: {job_id}")
        if not job.get("master_glb_path") or not Path(job["master_glb_path"]).exists():
            raise ValueError("Master GLB is not available for this job.")
        master_path = Path(job["master_glb_path"])
        info = await asyncio.to_thread(
            detect_upright_orientation,
            master_path,
            pivot_mode=pivot_mode,
            normalize_scale=normalize_scale,
        )
        cfg = {
            "pivot_mode": info["pivot_mode"],
            "rotation_deg": info["rotation_deg"],
            "translation": info["translation"],
            "scale": info["scale"],
            "uniform_scale": True,
            "auto_upright_applied": True,
            "origin_source": info["origin_source"],
            "tilt_deg": info["tilt_deg"],
            "diagnosis": info["diagnosis"],
        }
        saved = self.db.save_job_transform(job_id, cfg)
        self.invalidate_stale_derivatives(job_id, transform_changed=True)
        return {
            "job_id": job_id,
            "config": saved["config"],
            "updated_at": saved["updated_at"],
            "orientation": info,
        }

    def invalidate_stale_derivatives(
        self,
        job_id: str,
        *,
        transform_changed: bool = False,
        look_changed: bool = False,
    ) -> list[str]:
        """Remove cached _export_ GLBs and invalidate derivatives whose baked transform or look is now stale."""
        job_dir = self.paths.assets_dir / job_id
        if job_dir.exists():
            for p in job_dir.glob("_export_*.glb"):
                p.unlink(missing_ok=True)
            for p in job_dir.glob("_tmp_*.glb"):
                p.unlink(missing_ok=True)

        job = self.db.get_job(job_id)
        if not job:
            return []

        derivatives = dict(job.get("derivatives") or {})
        removed: list[str] = []
        for key in list(derivatives.keys()):
            info = derivatives.get(key) or {}
            stale = (transform_changed and bool(info.get("includes_transform"))) or (
                look_changed and (bool(info.get("includes_lookdev")) or key == "refined_materials")
            )
            if not stale:
                continue
            path_str = info.get("path")
            if path_str:
                try:
                    Path(path_str).unlink(missing_ok=True)
                except OSError:
                    pass
            derivatives.pop(key, None)
            removed.append(key)

        if removed:
            self.db.update_job(job_id, derivatives=derivatives)
            self.db.append_job_event(
                job_id,
                "derivatives_invalidated",
                f"Cleared stale cached derivatives ({', '.join(removed)}) after {'transform' if transform_changed else 'material'} update.",
                payload={"removed": removed, "transform_changed": transform_changed, "look_changed": look_changed},
            )
            self._broadcast_job(job_id)
        return removed

    def save_job_transform_and_invalidate(self, job_id: str, config: dict[str, Any]) -> dict[str, Any]:
        prev = self.db.get_job_transform(job_id)
        prev_cfg = prev.get("config") if prev else None
        saved = self.db.save_job_transform(job_id, config)
        if prev_cfg != saved["config"]:
            self.invalidate_stale_derivatives(job_id, transform_changed=True)
        return saved

    def delete_job_transform_and_invalidate(self, job_id: str) -> bool:
        deleted = self.db.delete_job_transform(job_id)
        self.invalidate_stale_derivatives(job_id, transform_changed=True)
        return deleted

    def save_job_look_and_invalidate(
        self, job_id: str, *, preset_id: str | None, config: dict[str, Any]
    ) -> dict[str, Any]:
        prev = self.db.get_job_look(job_id)
        prev_cfg = prev.get("config") if prev else None
        saved = self.db.save_job_look(job_id, preset_id=preset_id, config=config)
        if prev_cfg != saved["config"]:
            self.invalidate_stale_derivatives(job_id, look_changed=True)
        return saved

    def delete_job_look_and_invalidate(self, job_id: str) -> bool:
        deleted = self.db.delete_job_look(job_id)
        self.invalidate_stale_derivatives(job_id, look_changed=True)
        return deleted

    async def prepare_glb_for_serving(
        self,
        job_id: str,
        *,
        variant: str = "master",
        apply_transform: bool = False,
        apply_lookdev: bool = False,
    ) -> tuple[Path, str]:
        job = self.db.get_job(job_id)
        if not job:
            raise KeyError(f"Job not found: {job_id}")
        stem = Path(job["source_filename"]).stem or job_id
        deriv: dict[str, Any] | None = None
        if variant == "master":
            glb_path_str = job.get("master_glb_path")
            dl_name = f"{stem}_{job['model']}_master_1M_4K.glb"
        else:
            deriv = (job.get("derivatives") or {}).get(variant)
            glb_path_str = deriv.get("path") if deriv else None
            dl_name = f"{stem}_{job['model']}_{variant}.glb"

        if not glb_path_str or not Path(glb_path_str).exists():
            raise ValueError(f"GLB variant '{variant}' not available")

        base_path = Path(glb_path_str)
        already_transformed = bool(deriv and deriv.get("includes_transform"))
        already_lookdev = bool(deriv and (deriv.get("includes_lookdev") or variant == "refined_materials"))

        transform_row = self.db.get_job_transform(job_id) if (apply_transform and not already_transformed) else None
        transform_cfg = transform_row.get("config") if transform_row else None
        look_row = self.db.get_job_look(job_id) if (apply_lookdev and not already_lookdev) else None
        look_cfg = look_row.get("config") if look_row else None

        if not transform_cfg and not look_cfg:
            return base_path, dl_name

        # Check if transform is pure identity at origin
        if transform_cfg:
            rot = transform_cfg.get("rotation_deg") or [0.0, 0.0, 0.0]
            trans = transform_cfg.get("translation") or [0.0, 0.0, 0.0]
            scl = transform_cfg.get("scale") or [1.0, 1.0, 1.0]
            piv = transform_cfg.get("pivot_mode") or "bottom_center"
            if (
                piv == "origin"
                and all(abs(float(v)) < 1e-6 for v in rot)
                and all(abs(float(v)) < 1e-6 for v in trans)
                and all(abs(float(v) - 1.0) < 1e-6 for v in scl)
            ):
                transform_cfg = None

        if not transform_cfg and not look_cfg:
            return base_path, dl_name

        sig_payload = json.dumps(
            {
                "variant": variant,
                "mtime": base_path.stat().st_mtime,
                "transform": transform_cfg,
                "look": look_cfg,
            },
            sort_keys=True,
        ).encode("utf-8")
        cache_hash = hashlib.sha256(sig_payload).hexdigest()[:12]
        out_path = self.paths.assets_dir / job_id / f"_export_{variant}_{cache_hash}.glb"
        if not out_path.exists():
            def _build_export() -> None:
                cur_in = base_path
                tmp_path = self.paths.assets_dir / job_id / f"_tmp_{cache_hash}.glb"
                if transform_cfg is not None:
                    apply_transform_to_glb(cur_in, tmp_path if look_cfg is not None else out_path, transform_cfg)
                    cur_in = tmp_path
                if look_cfg is not None:
                    refine_glb_materials(cur_in, out_path, look_config_to_refine_options(look_cfg))
                if tmp_path.exists():
                    tmp_path.unlink(missing_ok=True)

            await asyncio.to_thread(_build_export)

        suffix = "_transformed" if transform_cfg else ""
        if look_cfg:
            suffix += "_lookdev"
        dl_stem = Path(dl_name).stem
        return out_path, f"{dl_stem}{suffix}.glb"

    async def refine_job_local(self, job_id: str, **options: Any) -> dict[str, Any]:
        """Run conservative local CPU ($0 GPU) primitive fitting (planes, cylinders, straight edges) on master.glb."""
        job = self.db.get_job(job_id)
        if not job or not job.get("master_glb_path"):
            raise ValueError("Master GLB is not available for this job.")
        master_path = Path(job["master_glb_path"])
        out_path = self.paths.assets_dir / job_id / "refined_hard_surface.glb"
        for p in (self.paths.assets_dir / job_id).glob("_export_refined_hard_surface_*.glb"):
            p.unlink(missing_ok=True)
        res = await asyncio.to_thread(
            refine_hard_surface_glb,
            master_path,
            out_path,
            max_deviation_ratio=float(options.get("max_deviation_ratio", 0.004)),
            fit_planes=bool(options.get("fit_planes", True)),
            fit_cylinders=bool(options.get("fit_cylinders", True)),
            straighten_edges=bool(options.get("straighten_edges", True)),
            crease_angle_deg=float(options.get("crease_angle_deg", 40.0)),
        )
        derivatives = dict(job.get("derivatives") or {})
        derivatives["refined_hard_surface"] = {
            "preset": "refined_hard_surface",
            "label": "Hard-Surface Refined (Local $0 GPU)",
            "path": str(out_path),
            "accepted": res["accepted"],
            "rejection_reason": res["rejection_reason"],
            "stats": res["stats"],
            "comparison": res["comparison"],
            **res["glb_report"],
        }
        updated = self.db.update_job(job_id, derivatives=derivatives)
        msg = (
            f"Hard-surface refinement complete (planes={res['stats']['planes_fitted']}, "
            f"cylinders={res['stats']['cylinders_fitted']}, edges={res['stats']['edge_chains_aligned']})"
            if res["accepted"]
            else (res["rejection_reason"] or "Refinement rejected by safety guard; preserved original geometry.")
        )
        self.db.append_job_event(job_id, "hard_surface_refined", msg, payload=res["stats"])
        self._broadcast_job(job_id)
        return updated

    async def refine_job_materials(self, job_id: str, options: dict[str, Any]) -> dict[str, Any]:
        """Bake non-geometry-altering material refinements into a derivative GLB on local CPU ($0 GPU), keeping master.glb neutral."""
        job = self.db.get_job(job_id)
        if not job:
            raise KeyError(f"Job not found: {job_id}")
        if not job.get("master_glb_path"):
            raise ValueError("Master GLB is not available for this job.")
        master_path = Path(job["master_glb_path"])
        out_path = self.paths.assets_dir / job_id / "refined_materials.glb"
        for p in (self.paths.assets_dir / job_id).glob("_export_refined_materials_*.glb"):
            p.unlink(missing_ok=True)
        info = await asyncio.to_thread(refine_glb_materials, master_path, out_path, options)
        derivatives = dict(job.get("derivatives") or {})
        derivatives["refined_materials"] = info
        updated = self.db.update_job(job_id, derivatives=derivatives)
        self.db.append_job_event(
            job_id,
            "materials_refined",
            f"Baked local material refinement derivative ({info['size_bytes'] / 1_000_000:.1f} MB, $0 GPU)",
            payload=info.get("applied_options"),
        )
        self._broadcast_job(job_id)
        return updated

    async def repair_job_transparency(
        self,
        job_id: str,
        *,
        transparency_mode: str = "auto",
        include_derivatives: bool = True,
    ) -> dict[str, Any]:
        """Repair alpha material separation on master.glb (and derivatives) locally without GPU regeneration."""
        job = self.db.get_job(job_id)
        if not job:
            raise KeyError(f"Job not found: {job_id}")
        if not job.get("master_glb_path"):
            raise ValueError("Master GLB is not available for this job.")

        master_path = Path(job["master_glb_path"])
        if not master_path.exists():
            raise ValueError(f"Master GLB file missing: {master_path}")

        for p in (self.paths.assets_dir / job_id).glob("_export_*.glb"):
            p.unlink(missing_ok=True)

        master_rep = await asyncio.to_thread(
            repair_glb_transparency_file,
            master_path,
            transparency_mode=transparency_mode,
        )
        glb_report = await asyncio.to_thread(validate_glb_file, master_path, require_textures=True)

        derivatives = dict(job.get("derivatives") or {})
        if include_derivatives:
            for dkey in list(derivatives.keys()):
                dinfo = dict(derivatives.get(dkey) or {})
                dpath_str = dinfo.get("path")
                if not dpath_str:
                    continue
                dpath = Path(dpath_str)
                if not dpath.exists():
                    continue
                if dkey == "refined_materials":
                    opts = dict(dinfo.get("applied_options") or {})
                    opts["transparency_mode"] = transparency_mode
                    if "surface_overrides_active" in opts and "surface_overrides" not in opts:
                        saved_look = self.db.get_job_look(job_id)
                        if saved_look and isinstance(saved_look.get("config"), dict):
                            opts = look_config_to_refine_options(saved_look["config"])
                            opts["transparency_mode"] = transparency_mode
                    derivatives[dkey] = await asyncio.to_thread(refine_glb_materials, master_path, dpath, opts)
                else:
                    drep = await asyncio.to_thread(
                        repair_glb_transparency_file,
                        dpath,
                        transparency_mode=transparency_mode,
                    )
                    dinfo.update(drep["glb_report"])
                    dinfo["transparency_report"] = {
                        k: v for k, v in drep.items() if k != "glb_report"
                    }
                    derivatives[dkey] = dinfo

        metrics = dict(job.get("metrics") or {})
        metrics["glb_report"] = glb_report.to_dict()
        metrics["transparency_report"] = {
            k: v for k, v in master_rep.items() if k != "glb_report"
        }

        quality_report = dict(job.get("quality_report") or {})
        quality_report["alpha_mode"] = glb_report.alpha_mode
        quality_report["final_glb_faces"] = glb_report.face_count

        updated = self.db.update_job(
            job_id,
            derivatives=derivatives,
            metrics=metrics,
            quality_report=quality_report,
        )
        self.db.append_job_event(
            job_id,
            "transparency_repaired",
            (
                f"Repaired GLB transparency ({transparency_mode}): "
                f"separated={master_rep.get('materials_separated', 0)}, "
                f"speckles_reclaimed={master_rep.get('speckle_faces_reclaimed', 0)}"
            ),
            payload=metrics["transparency_report"],
        )
        self._broadcast_job(job_id)
        return updated

    async def compare_job_variants(
        self,
        job_id: str,
        *,
        other_job_id: str | None = None,
        variant_a: str = "master",
        variant_b: str = "refined_hard_surface",
    ) -> dict[str, Any]:
        """Compute quantitative before/after mesh & UV comparison metrics on local CPU."""
        def _resolve_glb(jid: str, var: str) -> Path:
            j = self.db.get_job(jid)
            if not j:
                raise KeyError(f"Job not found: {jid}")
            if var == "master":
                p = j.get("master_glb_path")
            else:
                p = ((j.get("derivatives") or {}).get(var) or {}).get("path")
            if not p or not Path(p).exists():
                raise ValueError(f"GLB variant '{var}' not available for job {jid}")
            return Path(p)

        path_a = _resolve_glb(job_id, variant_a)
        path_b = _resolve_glb(other_job_id or job_id, variant_b)
        return await asyncio.to_thread(compare_glb_metrics, path_a, path_b)

    def reprocess_job_from_cache(self, source_job_id: str, params: dict[str, Any]) -> dict[str, Any]:
        """Queue a zero-inference reprocess/re-bake job using cached intermediates from source_job_id."""
        src = self.db.get_job(source_job_id)
        if not src:
            raise KeyError(f"Source job not found: {source_job_id}")
        if src["status"] != "COMPLETED":
            raise ValueError("Source job must be completed before cache-backed reprocessing.")
        for v in params.values():
            if isinstance(v, str) and any(p in v.lower() for p in FORBIDDEN_QUANTIZED_PATTERNS):
                raise ValueError(f"Quantized model setting '{v}' is forbidden.")

        new_id = uuid.uuid4().hex[:12]
        merged_params = dict(src.get("params") or {})
        merged_params.update(params)
        wf_mode = str(params.get("_workflow_mode") or "reprocess")
        if wf_mode not in ("reprocess", "direct3d_refine"):
            wf_mode = "reprocess"
        merged_params["_workflow_mode"] = wf_mode
        merged_params["_source_cache_dir"] = f"/content/openmesh/jobs/{source_job_id}/cache"

        created = self.db.create_job(
            job_id=new_id,
            status="QUEUED",
            model=src["model"],
            bg_mode=src["bg_mode"],
            params=merged_params,
            source_filename=src["source_filename"],
            source_image_path=src["source_image_path"],
            cutout_image_path=src.get("cutout_image_path"),
        )
        self.db.update_job(
            new_id,
            approved_at=time.time(),
            stage="Queued (Cache Reprocess)",
            stage_detail=f"Reprocessing geometry/UV/PBR from {source_job_id} cache without Stage 1-4 diffusion.",
        )
        self.db.append_job_event(
            new_id,
            "queued",
            f"Queued cache-backed reprocess from job {source_job_id}",
        )
        self._broadcast_job(new_id)
        self._queue_wakeup.set()
        return self.db.get_job(new_id) or created

    # --- FIFO Queue Worker & Issue #220 Re-Attachment ---
    async def _queue_worker_loop(self) -> None:
        while not self._stopping:
            try:
                rt = self.db.get_runtime()
                inflight = self.db.get_inflight_job()

                if rt["status"] in ("ACTIVE_IDLE", "ACTIVE_BUSY", "RECONNECTING"):
                    if inflight:
                        await self._execute_or_resume_job(inflight, is_resume=True)
                        continue
                    next_job = self.db.next_queued_job()
                    if next_job:
                        await self._execute_or_resume_job(next_job, is_resume=False)
                        continue

                self._queue_wakeup.clear()
                try:
                    await asyncio.wait_for(self._queue_wakeup.wait(), timeout=3.0)
                except asyncio.TimeoutError:
                    pass
            except asyncio.CancelledError:
                break
            except Exception as exc:
                await asyncio.sleep(2.0)

    async def _execute_or_resume_job(self, job: dict[str, Any], *, is_resume: bool) -> None:
        job_id = job["id"]
        model_id: ModelId = job["model"]
        is_reattach = is_resume or bool(job.get("remote_prompt_id"))
        t_job_start = (job.get("started_at") or time.time()) if is_reattach else time.time()

        try:
            await self._refresh_ccu_usage()
            self._check_budget_allows_work()
        except Exception as budget_exc:
            self.db.update_job(
                job_id,
                status="FAILED",
                stage="Budget Cap Reached",
                error_code="CCU_BUDGET_CAP",
                error_message=str(budget_exc),
                recovery_actions=[{"action": "retry", "label": "Re-queue After Increasing Budget"}],
            )
            self._broadcast_job(job_id)
            return

        self.db.update_runtime(
            status="ACTIVE_BUSY",
            active_job_id=job_id,
            idle_deadline_at=None,
            last_active_at=time.time(),
            status_detail=f"{'Re-attaching to' if is_resume else 'Running'} {model_id.upper()} job {job_id}...",
        )
        self._broadcast_snapshot()

        remote_job_dir = f"/content/openmesh/jobs/{job_id}"
        remote_cutout = f"{remote_job_dir}/cutout.png"
        remote_spec = f"{remote_job_dir}/spec.json"

        try:
            if not is_resume:
                prompt_id = str(uuid.uuid4())
                self.db.update_job(
                    job_id,
                    status="PREPARING_MODELS",
                    started_at=t_job_start,
                    remote_prompt_id=prompt_id,
                    stage="Uploading Approved Cutout",
                    stage_detail="Transferring RGBA cutout to Colab runtime...",
                )
                self._broadcast_job(job_id)

                await self.cli.exec_python(
                    COLAB_SESSION_NAME,
                    f"import pathlib; pathlib.Path({remote_job_dir!r}).mkdir(parents=True, exist_ok=True)\n",
                    timeout=30.0,
                )
                workflow_mode = str((job.get("params") or {}).get("_workflow_mode") or "generate")
                extra_remote_views: dict[str, str] = {}

                if workflow_mode != "reprocess":
                    up_metrics = await self.cli.upload_file(
                        COLAB_SESSION_NAME, Path(job["cutout_image_path"]), remote_cutout, timeout=120.0
                    )
                    self.db.append_job_event(
                        job_id,
                        "cutout_uploaded",
                        f"Uploaded cutout ({up_metrics.size_bytes / 1024:.1f} KB at {up_metrics.speed_mbps:.2f} MB/s)",
                    )
                    excluded_mv = set((job.get("params") or {}).get("_multiview_excluded") or [])
                    for view_key, local_v_str in ((job.get("params") or {}).get("_multiview_paths") or {}).items():
                        if view_key in excluded_mv:
                            continue
                        local_vp = Path(local_v_str)
                        if local_vp.exists():
                            remote_vp = f"{remote_job_dir}/cutout_{view_key}.png"
                            await self.cli.upload_file(COLAB_SESSION_NAME, local_vp, remote_vp, timeout=120.0)
                            extra_remote_views[view_key] = remote_vp

                if workflow_mode == "reprocess":
                    ckpt_specs = []
                else:
                    ckpt_list = checkpoints_for_model(
                        model_id,
                        include_direct3d_refine=(workflow_mode == "direct3d_refine"),
                    )
                    ckpt_specs = [dataclasses.asdict(c) for c in ckpt_list]
                s = self.db.get_settings()

                # If local mirror is explicitly faster than HF direct, upload locally mirrored weights first
                if workflow_mode != "reprocess" and s.get("preferred_restore_method") == "local_upload" and s.get("local_mirror_enabled"):
                    for c_obj in checkpoints_for_model(model_id, include_direct3d_refine=(workflow_mode == "direct3d_refine")):
                        local_c = self.hf.mirrored_checkpoint_path(c_obj)
                        if local_c.exists() and local_c.stat().st_size == c_obj.size_bytes:
                            remote_c = f"/content/openmesh/openmesh_worker/ComfyUI/models/{c_obj.comfy_subdir}/{c_obj.local_filename}"
                            self.db.update_job(
                                job_id,
                                stage=f"Uploading Mirrored {c_obj.local_filename}",
                                transfer_bytes_total=c_obj.size_bytes,
                            )
                            self._broadcast_job(job_id)
                            await self.cli.upload_file(COLAB_SESSION_NAME, local_c, remote_c, timeout=1800.0)

                spec_payload = {
                    "job_id": job_id,
                    "prompt_id": prompt_id,
                    "model": model_id,
                    "params": job["params"],
                    "checkpoints": ckpt_specs,
                    "hf_token": self.hf.get_saved_token(),
                    "remote_cutout_path": remote_cutout,
                    "extra_view_paths": extra_remote_views,
                    "workflow_mode": workflow_mode,
                    "source_cache_dir": (job.get("params") or {}).get("_source_cache_dir"),
                }
                with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tf:
                    json.dump(spec_payload, tf)
                    tmp_spec_path = Path(tf.name)
                try:
                    await self.cli.upload_file(COLAB_SESSION_NAME, tmp_spec_path, remote_spec, timeout=30.0)
                finally:
                    tmp_spec_path.unlink(missing_ok=True)

                await self.cli.upload_file(
                    COLAB_SESSION_NAME,
                    self.worker_payload_dir / "job_runner.py",
                    "/content/openmesh/openmesh_worker/supervisor/job_runner.py",
                    timeout=30.0,
                )
                await self.cli.upload_file(
                    COLAB_SESSION_NAME,
                    self.worker_payload_dir / "workflow_builder.py",
                    "/content/openmesh/openmesh_worker/supervisor/workflow_builder.py",
                    timeout=30.0,
                )

                start_cmd = (
                    "import subprocess, sys\n"
                    f"r = subprocess.run([sys.executable, '/content/openmesh/openmesh_worker/supervisor/job_runner.py', 'start', {remote_spec!r}], text=True, capture_output=True, check=True)\n"
                    "print(r.stdout)\n"
                )
                start_out = await self.cli.exec_python(COLAB_SESSION_NAME, start_cmd, timeout=30.0)
                for line in start_out.splitlines():
                    if "__OM_RUNNER__:" in line:
                        try:
                            runner_info = json.loads(line.split("__OM_RUNNER__:", 1)[1])
                            parsed_pid = _canonical_uuid(runner_info.get("prompt_id"))
                            if parsed_pid:
                                prompt_id = parsed_pid
                        except Exception:
                            pass
                self.db.update_job(job_id, status="RUNNING", remote_prompt_id=prompt_id, stage="Starting Remote Worker")
                self._broadcast_job(job_id)

            # Stream JSONL event journal with automatic Issue #220 connection-drop re-attachment
            completion_ev = await self._tail_job_with_reconnect(job_id)

            if completion_ev["type"] == "job_cancelled":
                self.db.update_job(
                    job_id,
                    status="CANCELLED",
                    stage="Cancelled",
                    stage_detail=completion_ev.get("message", "Job cancelled."),
                    completed_at=time.time(),
                )
                self._broadcast_job(job_id)
                return

            if completion_ev["type"] == "job_failed":
                is_oom = bool(completion_ev.get("is_oom"))
                err_msg = completion_ev.get("error") or completion_ev.get("message") or "Remote inference failed"
                recovery = (
                    [
                        {"action": "edit_settings", "label": "Adjust Resolution / Token Budget in Advanced Settings"},
                        {"action": "retry", "label": "Retry Job"},
                    ]
                    if is_oom
                    else [{"action": "retry", "label": "Retry Job"}]
                )
                self.db.update_job(
                    job_id,
                    status="FAILED_OOM" if is_oom else "FAILED",
                    stage="Out of GPU Memory (No Silent Downgrade)" if is_oom else "Generation Failed",
                    stage_detail=completion_ev.get("message"),
                    error_code="CUDA_OOM" if is_oom else "WORKER_FAILED",
                    error_message=err_msg,
                    recovery_actions=recovery,
                    completed_at=time.time(),
                )
                self._broadcast_job(job_id)
                return

            # Download and strictly validate master.glb
            remote_glb = completion_ev["remote_glb_path"]
            expected_glb_size = int(completion_ev["glb_size_bytes"])
            expected_glb_sha = completion_ev["glb_sha256"]

            self.db.update_job(
                job_id,
                status="TRANSFERRING_GLB",
                stage="Downloading Textured GLB",
                stage_detail=f"Retrieving {expected_glb_size / 1_000_000:.2f} MB GLB from Colab...",
                transfer_bytes_done=0,
                transfer_bytes_total=expected_glb_size,
            )
            self._broadcast_job(job_id)

            asset_dir = self.paths.assets_dir / job_id
            asset_dir.mkdir(parents=True, exist_ok=True)
            local_master_glb = asset_dir / "master.glb"
            dl_metrics = await self.cli.download_file(
                COLAB_SESSION_NAME, remote_glb, local_master_glb, retries=3, timeout=900.0
            )

            self.db.update_job(
                job_id,
                status="VALIDATING",
                stage="Validating Binary GLB & PBR Maps",
                transfer_bytes_done=dl_metrics.size_bytes,
                transfer_bytes_total=expected_glb_size,
                transfer_speed_mbps=round(dl_metrics.speed_mbps, 2),
            )
            self._broadcast_job(job_id)

            glb_report = await asyncio.to_thread(validate_glb_file, local_master_glb, require_textures=True)
            if glb_report.sha256 != expected_glb_sha:
                raise GLBValidationError(
                    f"Transferred GLB SHA256 mismatch (expected {expected_glb_sha}, got {glb_report.sha256})"
                )

            req_alpha = str((job.get("params") or {}).get("alpha_mode") or "AUTO").upper()
            transparency_report: dict[str, Any] | None = None
            if req_alpha != "OPAQUE":
                t_mode_map = {"AUTO": "auto", "MASK": "mask", "BLEND": "blend"}
                t_mode = t_mode_map.get(req_alpha, "auto")
                t_rep = await asyncio.to_thread(
                    repair_glb_transparency_file,
                    local_master_glb,
                    transparency_mode=t_mode,
                )
                transparency_report = {k: v for k, v in t_rep.items() if k != "glb_report"}
                glb_report = await asyncio.to_thread(validate_glb_file, local_master_glb, require_textures=True)

            # Optional non-destructive auto-orientation & ground-plane alignment (master.glb stays intact)
            try:
                studio_settings = self.db.get_settings()
                if studio_settings.get("auto_orient_on_generate", True):
                    orient_info = await asyncio.to_thread(
                        detect_upright_orientation,
                        local_master_glb,
                        pivot_mode="bottom_center",
                        normalize_scale=bool(studio_settings.get("auto_normalize_on_generate", False)),
                    )
                    self.db.save_job_transform(
                        job_id,
                        {
                            "pivot_mode": orient_info["pivot_mode"],
                            "rotation_deg": orient_info["rotation_deg"],
                            "translation": orient_info["translation"],
                            "scale": orient_info["scale"],
                            "uniform_scale": True,
                            "auto_upright_applied": True,
                            "origin_source": orient_info["origin_source"],
                            "tilt_deg": orient_info["tilt_deg"],
                            "diagnosis": orient_info["diagnosis"],
                        },
                    )
            except Exception:
                pass

            worker_telemetry = completion_ev.get("worker_telemetry") or {}
            try:
                mesh_metrics = await asyncio.to_thread(compute_mesh_quality_metrics, local_master_glb)
            except Exception:
                mesh_metrics = None
            quality_audit = build_quality_audit(
                requested_params=job["params"],
                worker_telemetry=worker_telemetry,
                glb_report=glb_report,
                mesh_metrics=mesh_metrics,
            )
            total_elapsed = round(time.time() - t_job_start, 2)
            metrics_summary = {
                "total_elapsed_seconds": total_elapsed,
                "glb_download_mbps": round(dl_metrics.speed_mbps, 2),
                "glb_report": glb_report.to_dict(),
                **({"transparency_report": transparency_report} if transparency_report is not None else {}),
            }

            loaded_models = list(set(self.db.get_runtime().get("loaded_models", []) + [model_id]))
            self.db.update_runtime(loaded_models=loaded_models)
            self._ran_job_since_connect = True

            self.db.update_job(
                job_id,
                status="COMPLETED",
                master_glb_path=str(local_master_glb),
                stage="Completed",
                stage_detail=(
                    f"{glb_report.face_count:,} faces • {glb_report.max_texture_width}px PBR "
                    f"({', '.join(glb_report.pbr_maps)}) • {total_elapsed:.1f}s"
                ),
                quality_report=quality_audit,
                metrics=metrics_summary,
                completed_at=time.time(),
            )
            self.db.append_job_event(
                job_id,
                "completed",
                f"Verified GLB ({glb_report.face_count:,} faces, {glb_report.file_size_bytes / 1_000_000:.2f} MB)",
                payload=quality_audit,
            )
            self._broadcast_job(job_id)

        except Exception as exc:
            self.db.update_job(
                job_id,
                status="FAILED",
                stage="Failed",
                error_code="PIPELINE_ERROR",
                error_message=str(exc),
                recovery_actions=[{"action": "retry", "label": "Retry Job"}],
                completed_at=time.time(),
            )
            self.db.append_job_event(job_id, "failed", str(exc), level="ERROR")
            self._broadcast_job(job_id)

        finally:
            await self._transition_after_job()

    async def _tail_job_with_reconnect(self, job_id: str) -> dict[str, Any]:
        """Stream detached worker events over `colab exec`; seamlessly recover from Issue #220 CLI drops."""
        reconnect_attempts = 0
        max_reconnects = 8

        while True:
            cur_job = self.db.get_job(job_id)
            last_seq = int((cur_job or {}).get("last_event_seq") or 0)
            tail_code = (
                "import subprocess, sys\n"
                f"p = subprocess.Popen([sys.executable, '-u', '/content/openmesh/openmesh_worker/supervisor/tail_events.py', {job_id!r}, {str(last_seq)!r}], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)\n"
                "for line in p.stdout:\n"
                "    print(line, end='', flush=True)\n"
                "sys.exit(p.wait())\n"
            )
            try:
                async for line in self.cli.stream_exec_python(COLAB_SESSION_NAME, tail_code):
                    if reconnect_attempts > 0:
                        reconnect_attempts = 0
                        self.db.update_runtime(
                            status="ACTIVE_BUSY",
                            worker_health="HEALTHY",
                            status_detail=f"Re-attached to active job {job_id}.",
                        )
                        self._broadcast_snapshot()

                    if "__OM_KEEPALIVE__:" in line:
                        self._consecutive_health_failures = 0
                        self.db.update_runtime(last_heartbeat_at=time.time(), worker_health="HEALTHY")
                        continue
                    if "__OM_EVENT__:" not in line:
                        continue

                    ev = json.loads(line.split("__OM_EVENT__:", 1)[1])
                    seq = int(ev.get("seq", last_seq))
                    if seq > last_seq:
                        last_seq = seq
                        self._apply_worker_event(job_id, ev)

                    if ev.get("type") in ("job_completed", "job_failed", "job_cancelled"):
                        return ev

                # Stream exited without terminal event — treat as transient CLI stream drop (Issue #220)
                raise ColabCLIError("colab exec event stream closed before terminal job event")

            except ColabCLIError as exc:
                reconnect_attempts += 1
                self.db.update_runtime(
                    status="RECONNECTING",
                    worker_health="DEGRADED",
                    status_detail=(
                        f"Transient CLI stream drop (attempt {reconnect_attempts}/{max_reconnects}); "
                        f"re-attaching to detached worker from event #{last_seq}..."
                    ),
                )
                self.db.append_job_event(
                    job_id,
                    "cli_reconnecting",
                    f"CLI stream interrupted ({exc}); re-attaching from seq={last_seq} without duplicating job",
                    level="WARN",
                )
                self._broadcast_snapshot()
                self._broadcast_job(job_id)

                if reconnect_attempts > max_reconnects:
                    raise RuntimeError(
                        f"Lost connection to Colab runtime after {max_reconnects} reconnect attempts: {exc}"
                    ) from exc

                await asyncio.sleep(min(2.0 * reconnect_attempts, 12.0))
                still_alive = await self.cli.has_session(COLAB_SESSION_NAME)
                if not still_alive:
                    self.db.update_runtime(
                        status="DISCONNECTED",
                        worker_health="OFFLINE",
                        active_job_id=None,
                        status_detail="Remote Colab session terminated unexpectedly.",
                    )
                    self._broadcast_snapshot()
                    raise RuntimeError("Remote Colab runtime was terminated externally during inference.")

    def _apply_worker_event(self, job_id: str, ev: dict[str, Any]) -> None:
        ev_type = ev.get("type", "info")
        seq = int(ev.get("seq", 0))
        msg = ev.get("message", "")

        if ev_type == "telemetry":
            hw = ev.get("hardware") or {}
            self._consecutive_health_failures = 0
            self.db.update_runtime(
                gpu_name_reported=hw.get("gpu_name") or self.db.get_runtime().get("gpu_name_reported"),
                gpu_util_pct=hw.get("gpu_util_pct"),
                vram_used_mb=hw.get("vram_used_mb"),
                vram_total_mb=hw.get("vram_total_mb"),
                ram_used_mb=hw.get("ram_used_mb"),
                ram_total_mb=hw.get("ram_total_mb"),
                last_heartbeat_at=time.time(),
                worker_health="HEALTHY",
            )
            self.db.update_job(job_id, last_event_seq=seq)
            self._broadcast_snapshot()
            return

        job_updates: dict[str, Any] = {"last_event_seq": seq}
        if ev_type == "download_started":
            job_updates.update(
                {
                    "status": "PREPARING_MODELS",
                    "stage": f"Restoring {ev.get('filename', 'Checkpoint')}",
                    "stage_detail": msg,
                    "cache_status": "MISS",
                    "transfer_bytes_done": 0,
                    "transfer_bytes_total": ev.get("bytes_total"),
                }
            )
        elif ev_type == "download_progress":
            job_updates.update(
                {
                    "stage_detail": msg,
                    "transfer_bytes_done": ev.get("bytes_done"),
                    "transfer_bytes_total": ev.get("bytes_total"),
                    "transfer_speed_mbps": ev.get("speed_mbps"),
                }
            )
        elif ev_type == "checkpoint_ready":
            job_updates.update(
                {
                    "cache_status": ev.get("cache_status"),
                    "stage_detail": msg,
                    "transfer_speed_mbps": ev.get("speed_mbps"),
                }
            )
        elif ev_type == "models_warm_reused":
            job_updates.update({"cache_status": "WARM_VRAM", "stage_detail": msg})
        elif ev_type == "prompt_queued":
            parsed_pid = _canonical_uuid(ev.get("prompt_id"))
            if parsed_pid:
                job_updates["remote_prompt_id"] = parsed_pid
        elif ev_type == "stage_changed":
            job_updates.update(
                {
                    "status": "RUNNING",
                    "stage": ev.get("stage", msg),
                    "stage_detail": msg,
                    "sampler_step": None,
                    "sampler_total_steps": None,
                }
            )
        elif ev_type == "sampler_progress":
            job_updates.update(
                {
                    "status": "RUNNING",
                    "stage": ev.get("stage", "Sampling"),
                    "stage_detail": msg,
                    "sampler_step": ev.get("step"),
                    "sampler_total_steps": ev.get("total_steps"),
                }
            )

        self.db.update_job(job_id, **job_updates)
        if ev_type != "download_progress":
            self.db.append_job_event(job_id, ev_type, msg, seq=seq, payload=ev)
        self._broadcast_job(job_id)

    async def _transition_after_job(self) -> None:
        await self._refresh_ccu_usage()
        now = time.time()
        s = self.db.get_settings()
        rt = self.db.get_runtime()

        if rt["status"] in ("DISCONNECTED", "DISCONNECTING"):
            return

        remaining_jobs = self.db.count_queued_or_inflight()
        if remaining_jobs == 0 and s.get("disconnect_on_queue_complete") and self._ran_job_since_connect:
            await self.disconnect_runtime(reason="Queue completed (auto-disconnect enabled)")
            return

        idle_deadline = None if s["keep_gpu_warm"] else (now + int(s["idle_timeout_seconds"]))
        self.db.update_runtime(
            status="ACTIVE_IDLE" if remaining_jobs == 0 else "ACTIVE_BUSY",
            active_job_id=None,
            last_active_at=now,
            idle_deadline_at=None if remaining_jobs > 0 else idle_deadline,
            status_detail="GPU warm and ready for next generation." if remaining_jobs == 0 else "Advancing FIFO queue...",
        )
        self._broadcast_snapshot()

    # --- Backend Idle Watchdog & Independent Worker Health Loop ---
    async def _watchdog_and_health_loop(self) -> None:
        last_health_poll = 0.0
        while not self._stopping:
            try:
                await asyncio.sleep(5.0)
                rt = self.db.get_runtime()
                status = rt["status"]

                if status not in ("ALLOCATING", "BOOTSTRAPPING", "ACTIVE_IDLE", "ACTIVE_BUSY", "RECONNECTING"):
                    continue

                budget = await self._refresh_ccu_usage()

                # Emergency budget protection: never burn past (cap - reserve)
                if budget["remaining"] <= CCU_SHUTDOWN_RESERVE:
                    if status == "ACTIVE_IDLE" or budget["remaining"] <= (CCU_SHUTDOWN_RESERVE * 0.6):
                        inflight = self.db.get_inflight_job()
                        if inflight:
                            await self.cancel_job(inflight["id"])
                        await self.disconnect_runtime(
                            reason=f"Auto-disconnected to protect {budget['cap']:.1f} CU budget ceiling"
                        )
                        continue

                # Idle auto-disconnect check (strictly ONLY during genuine ACTIVE_IDLE with 0 queued/running jobs)
                if status == "ACTIVE_IDLE" and self.db.count_queued_or_inflight() == 0:
                    s = self.db.get_settings()
                    deadline = rt.get("idle_deadline_at")
                    if not s["keep_gpu_warm"] and deadline is not None and time.time() >= float(deadline):
                        await self.disconnect_runtime(
                            reason=f"Auto-disconnected after {int(s['idle_timeout_seconds']) // 60}m idle timeout"
                        )
                        continue

                    # Independent worker health probe every 25s while idle
                    if time.time() - last_health_poll >= 25.0:
                        last_health_poll = time.time()
                        await self._poll_remote_worker_health()

                self._broadcast_snapshot()
            except asyncio.CancelledError:
                break
            except Exception:
                pass

    async def _poll_remote_worker_health(self) -> None:
        try:
            alive = await self.cli.has_session(COLAB_SESSION_NAME)
            if not alive:
                self._consecutive_health_failures = 0
                self.db.update_runtime(
                    status="DISCONNECTED",
                    worker_health="OFFLINE",
                    active_job_id=None,
                    idle_deadline_at=None,
                    status_detail="Colab session ended remotely.",
                )
                self._broadcast_snapshot()
                return

            cmd = (
                "import subprocess, sys, pathlib\n"
                "p = pathlib.Path('/content/openmesh/openmesh_worker/supervisor/job_runner.py')\n"
                "if p.exists():\n"
                "    r = subprocess.run([sys.executable, str(p), 'health'], text=True, capture_output=True)\n"
                "    if r.stdout:\n"
                "        print(r.stdout, end='')\n"
                "    if r.stderr:\n"
                "        print('__OM_HEALTH_STDERR__:' + r.stderr.strip(), flush=True)\n"
            )
            out = await self.cli.exec_python(COLAB_SESSION_NAME, cmd, timeout=25.0)
            payload: dict[str, Any] | None = None
            stderr_lines: list[str] = []
            for line in out.splitlines():
                if "__OM_RUNNER__:" in line:
                    payload = json.loads(line.split("__OM_RUNNER__:", 1)[1])
                elif "__OM_HEALTH_STDERR__:" in line:
                    stderr_lines.append(line.split("__OM_HEALTH_STDERR__:", 1)[1].strip())

            if payload is None:
                reason = "; ".join(stderr_lines) if stderr_lines else "Missing health payload from remote worker"
                self._record_health_failure(reason)
                return

            hw = payload.get("hardware") or {}
            comfy_healthy = bool(payload.get("comfy_healthy"))
            rt_updates: dict[str, Any] = {
                "gpu_name_reported": hw.get("gpu_name") or self.db.get_runtime().get("gpu_name_reported"),
                "gpu_util_pct": hw.get("gpu_util_pct"),
                "vram_used_mb": hw.get("vram_used_mb"),
                "vram_total_mb": hw.get("vram_total_mb"),
                "ram_used_mb": hw.get("ram_used_mb"),
                "ram_total_mb": hw.get("ram_total_mb"),
                "last_heartbeat_at": time.time(),
            }
            if comfy_healthy:
                self._consecutive_health_failures = 0
                rt_updates["worker_health"] = "HEALTHY"
                self.db.update_runtime(**rt_updates)
            else:
                reason = payload.get("comfy_error") or ("; ".join(stderr_lines) if stderr_lines else "ComfyUI /system_stats did not respond")
                self._record_health_failure(reason, extra_updates=rt_updates)
        except Exception as exc:
            self._record_health_failure(str(exc) or type(exc).__name__)

    def _record_health_failure(self, reason: str, *, extra_updates: dict[str, Any] | None = None) -> None:
        self._consecutive_health_failures += 1
        updates: dict[str, Any] = dict(extra_updates or {})
        if self._consecutive_health_failures >= 2:
            updates["worker_health"] = "DEGRADED"
            updates["status_detail"] = f"Worker health degraded: {reason}"
        if updates:
            self.db.update_runtime(**updates)
