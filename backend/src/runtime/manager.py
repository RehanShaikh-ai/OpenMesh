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
from src.assets.intermediate_cache import (
    INFERENCE_HASH_KEYS,
    STAGE4,
    STAGE4_FILENAMES,
    IntermediateCacheManager,
    compute_params_hash,
    referenced_cache_job_id,
    sha256_file,
)
from src.assets.material_refiner import refine_glb_materials
from src.assets.mesh_metrics import compare_glb_metrics, compute_mesh_quality_metrics, topology_regression
from src.assets.transform_processor import apply_transform_to_glb, detect_upright_orientation, get_glb_dimensions
from src.config import (
    CCU_SHUTDOWN_RESERVE,
    COLAB_SESSION_NAME,
    DEFAULT_ADAPTIVE_SCALE_DOWN_SECONDS,
    DEFAULT_ALLOCATION_COOLDOWN_SECONDS,
    DEFAULT_MAX_CPU_CUTOUT_CONCURRENCY,
    DEFAULT_MAX_LOCAL_POSTPROCESS_CONCURRENCY,
    ESTIMATED_BURN_RATE_PER_HOUR,
    FORBIDDEN_QUANTIZED_PATTERNS,
    LEGACY_COLAB_SESSION_NAME,
    MAX_WORKERS,
    SUPPORTED_GPUS,
    WORKER_IDS,
    WORKER_SESSION_NAMES,
    ExecutionMode,
    ModelId,
    StudioPaths,
    checkpoints_for_model,
    get_agent_verification_budget_cu,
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
from src.runtime.colab_cli import ColabCLI, ColabCLIError, is_allocation_limit_error


ACTIVE_JOB_STATUSES = (
    "CUTOUT_PROCESSING",
    "QUEUED",
    "PREPARING_MODELS",
    "RUNNING",
    "TRANSFERRING_GLB",
    "VALIDATING",
)
ACTIVE_WORKER_STATUSES = (
    "ALLOCATING",
    "BOOTSTRAPPING",
    "ACTIVE_IDLE",
    "ACTIVE_BUSY",
    "RECONNECTING",
)
CLEANUP_JOB_STATUSES = ("FAILED", "FAILED_OOM", "CANCELLED")


def _validate_generation_profile(params: dict[str, Any]) -> None:
    if str(params.get("geometry_profile") or "").lower() == "hard_surface":
        raise ValueError("Hard Surface: Under refinement — known topology issues. Choose Default or Organic.")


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
    """Authoritative orchestrator for Colab runtime lifecycle, optional CU guard, 15m idle watchdog,
    local CPU BiRefNet cutouts, FIFO queue processing, and Issue #220 reconnect resilience."""

    def __init__(self, paths: StudioPaths, worker_payload_dir: Path, cli: ColabCLI | None = None) -> None:
        self.paths = paths
        self.worker_payload_dir = worker_payload_dir
        self.db = StudioDB(paths.db_file)
        self.cli = cli or ColabCLI(paths)
        self.google_auth = GoogleAuthManager(paths, self.cli)
        self.hf = HuggingFaceManager(paths)
        self.birefnet = LocalBiRefNetProcessor(paths)
        self.intermediate_cache = IntermediateCacheManager(paths, self.db)
        self.events = EventBroadcaster()

        self._runtime_lock = asyncio.Lock()
        self._ccu_lock = asyncio.Lock()
        self._worker_locks: dict[str, asyncio.Lock] = {wid: asyncio.Lock() for wid in WORKER_IDS}
        self._worker_stops: dict[str, asyncio.Task[dict[str, Any]]] = {}
        self._queue_wakeup = asyncio.Event()
        self._bg_tasks: list[asyncio.Task[Any]] = []
        self._worker_tasks: dict[str, asyncio.Task[Any]] = {}
        self._postprocess_tasks: set[asyncio.Task[Any]] = set()
        self._worker_sync_tasks: dict[str, set[asyncio.Task[Any]]] = {}
        self._cpu_cutout_sem = asyncio.Semaphore(DEFAULT_MAX_CPU_CUTOUT_CONCURRENCY)
        self._local_postprocess_sem = asyncio.Semaphore(DEFAULT_MAX_LOCAL_POSTPROCESS_CONCURRENCY)
        self._stopping = False
        self._last_ccu_tick_at: float | None = None
        self._session_cu_committed = False
        self._ran_job_since_connect = False
        self._worker_ran_job: dict[str, bool] = {wid: False for wid in WORKER_IDS}
        self._consecutive_health_failures = 0
        self._worker_health_failures: dict[str, int] = {wid: 0 for wid in WORKER_IDS}
        self._adaptive_idle_since: dict[str, float | None] = {wid: None for wid in WORKER_IDS}
        self._prep_state: dict[str, Any] = {
            "running": False,
            "stage": "idle",
            "bytes_done": 0,
            "bytes_total": 0,
            "speed_mbps": 0.0,
            "error": None,
        }

    # --- Lifecycle ---
    def sweep_orphaned_temp_exports(self) -> int:
        """Remove leftover _export_*.glb and _tmp_*.glb files from previous sessions."""
        removed = 0
        if self.paths.assets_dir.exists():
            for p in list(self.paths.assets_dir.rglob("*")):
                if p.is_file() and (p.name.startswith("_export_") or p.name.startswith("_tmp_")):
                    try:
                        p.unlink(missing_ok=True)
                        removed += 1
                    except OSError:
                        pass
        return removed

    async def start(self) -> None:
        self._stopping = False
        self.sweep_orphaned_temp_exports()
        await self.reconcile_on_startup()
        self._bg_tasks = [
            asyncio.create_task(self._worker_loop(wid), name=f"worker_loop_{wid}")
            for wid in WORKER_IDS
        ] + [
            asyncio.create_task(self._watchdog_and_health_loop(), name="idle_and_ccu_watchdog"),
        ]

    async def shutdown(self) -> None:
        self._stopping = True
        self._queue_wakeup.set()
        all_tasks = [*self._bg_tasks, *self._postprocess_tasks]
        for s in self._worker_sync_tasks.values():
            all_tasks.extend(s)
        for t in all_tasks:
            t.cancel()
        if all_tasks:
            await asyncio.gather(*all_tasks, return_exceptions=True)
        self._bg_tasks.clear()
        self._postprocess_tasks.clear()
        self._worker_sync_tasks.clear()

    def _broadcast_snapshot(self) -> None:
        self.events.publish(
            "snapshot",
            {
                "runtime": self.db.get_runtime(),
                "workers": self.db.list_workers(),
                "settings": self.db.get_settings(),
                "preparation": self._prep_state,
                "intermediate_cache": self.intermediate_cache.get_cache_summary(),
            },
        )

    def _broadcast_job(self, job_id: str) -> None:
        job = self.db.get_job(job_id)
        if job:
            self.events.publish("job_updated", {"job": self.with_cache_availability(job)})

    def _ensure_legacy_worker_mirror(self) -> None:
        """If a caller/test mutated runtime_state directly without touching workers, mirror onto worker-1."""
        rt = self.db.get_runtime()
        workers = self.db.list_workers()
        active_workers = [w for w in workers if w["status"] in ACTIVE_WORKER_STATUSES]
        if rt["status"] in ACTIVE_WORKER_STATUSES and not active_workers:
            w1 = self.db.get_worker("worker-1")
            baseline = rt.get("session_ccu_baseline_balance")
            self.db.update_worker(
                "worker-1",
                status=rt["status"],
                session_name=rt.get("session_name") or w1["session_name"],
                gpu_type=rt.get("gpu_type") or w1["gpu_type"],
                worker_health=rt.get("worker_health") or "HEALTHY",
                active_job_id=rt.get("active_job_id"),
                connected_at=rt.get("connected_at") or time.time(),
                last_active_at=rt.get("last_active_at") or time.time(),
                idle_deadline_at=rt.get("idle_deadline_at"),
                last_heartbeat_at=rt.get("last_heartbeat_at") or time.time(),
                status_detail=rt.get("status_detail"),
            )
            if baseline is not None and rt.get("pool_ccu_baseline_balance") is None:
                self.db.update_runtime(pool_ccu_baseline_balance=baseline)
        elif len(active_workers) == 1 and active_workers[0]["worker_id"] == "worker-1":
            w1 = active_workers[0]
            rt_dl = rt.get("idle_deadline_at")
            w_dl = w1.get("idle_deadline_at")
            if rt["status"] == "ACTIVE_IDLE" and rt_dl is not None and (w_dl is None or float(rt_dl) < float(w_dl)):
                self.db.update_worker("worker-1", idle_deadline_at=float(rt_dl))

    def _sync_aggregate_runtime(self) -> dict[str, Any]:
        """Recompute aggregate runtime_state fields from worker-1..3 without losing pool CU state."""
        workers = self.db.list_workers()
        settings = self.db.get_settings()
        rt = self.db.get_runtime()
        active = [w for w in workers if w["status"] in ACTIVE_WORKER_STATUSES]

        if any(w["status"] == "ACTIVE_BUSY" for w in workers):
            agg_status = "ACTIVE_BUSY"
        elif any(w["status"] == "RECONNECTING" for w in workers):
            agg_status = "RECONNECTING"
        elif any(w["status"] == "BOOTSTRAPPING" for w in workers):
            agg_status = "BOOTSTRAPPING"
        elif any(w["status"] == "ALLOCATING" for w in workers):
            agg_status = "ALLOCATING"
        elif any(w["status"] == "ACTIVE_IDLE" for w in workers):
            agg_status = "ACTIVE_IDLE"
        elif any(w["status"] == "DISCONNECTING" for w in workers):
            agg_status = "DISCONNECTING"
        elif any(w["status"] == "FAILED" for w in workers):
            agg_status = "FAILED"
        else:
            agg_status = "DISCONNECTED"

        if not active:
            agg_health = "OFFLINE"
        elif any(w["worker_health"] == "DEGRADED" for w in active):
            agg_health = "DEGRADED"
        elif any(w["worker_health"] == "HEALTHY" for w in active):
            agg_health = "HEALTHY"
        else:
            agg_health = active[0]["worker_health"]

        loaded_union: list[str] = []
        for w in active:
            for m in w.get("loaded_models") or []:
                if m not in loaded_union:
                    loaded_union.append(m)

        primary = active[0] if active else workers[0]
        idle_deadlines = [float(w["idle_deadline_at"]) for w in active if w["status"] == "ACTIVE_IDLE" and w.get("idle_deadline_at")]
        agg_idle = min(idle_deadlines) if (active and all(w["status"] == "ACTIVE_IDLE" for w in active) and idle_deadlines) else None

        active_job_id = next((w["active_job_id"] for w in active if w.get("active_job_id")), None)
        last_err = next((w["last_error"] for w in workers if w.get("last_error") and w["status"] in ("FAILED", "ALLOCATION_LIMITED")), None)
        limited = next((w for w in workers if w["status"] == "ALLOCATION_LIMITED"), None)

        updates: dict[str, Any] = {
            "status": agg_status,
            "session_name": primary["session_name"],
            "gpu_type": primary["gpu_type"],
            "gpu_name_reported": primary.get("gpu_name_reported"),
            "gpu_util_pct": primary.get("gpu_util_pct"),
            "vram_used_mb": primary.get("vram_used_mb"),
            "vram_total_mb": primary.get("vram_total_mb"),
            "ram_used_mb": primary.get("ram_used_mb"),
            "ram_total_mb": primary.get("ram_total_mb"),
            "worker_health": agg_health,
            "loaded_models": loaded_union,
            "active_job_id": active_job_id,
            "idle_deadline_at": agg_idle,
            "execution_mode": settings.get("execution_mode", "standard"),
            "target_workers": int(settings.get("target_workers", 1)),
            "active_workers_count": len(active),
        }
        if limited:
            updates["pool_notice"] = f"{limited['worker_id']} paused by Colab allocation limit."
        elif "paused by Colab allocation limit" in (rt.get("pool_notice") or ""):
            updates["pool_notice"] = None
        if agg_status == "DISCONNECTING":
            updates["status_detail"] = next(w["status_detail"] for w in workers if w["status"] == "DISCONNECTING")
        if active:
            updates["connected_at"] = rt.get("connected_at") or min(float(w.get("connected_at") or time.time()) for w in active)
            updates["last_active_at"] = max(float(w.get("last_active_at") or time.time()) for w in active)
            hbs = [float(w["last_heartbeat_at"]) for w in active if w.get("last_heartbeat_at")]
            if hbs:
                updates["last_heartbeat_at"] = max(hbs)
            if len(active) == 1 and primary.get("status_detail"):
                updates["status_detail"] = primary["status_detail"]
            elif len(active) > 1:
                busy_cnt = sum(1 for w in active if w["status"] == "ACTIVE_BUSY")
                updates["status_detail"] = (
                    f"{len(active)} GPU workers connected ({busy_cnt} busy, {len(active) - busy_cnt} ready)."
                )
            updates["last_error"] = last_err
        else:
            updates["last_error"] = last_err
            if primary.get("status_detail") and agg_status in ("DISCONNECTED", "FAILED"):
                updates["status_detail"] = primary["status_detail"]

        return self.db.update_runtime(**updates)

    # --- Startup Reconciliation ---
    async def reconcile_on_startup(self) -> None:
        """Detect existing Colab runtimes on startup to prevent orphaned sessions or duplicate allocations."""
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
            for wid in WORKER_IDS:
                self.db.update_worker(wid, status="DISCONNECTED", worker_health="OFFLINE", active_job_id=None)
            self._sync_aggregate_runtime()
            return

        prev_rt = self.db.get_runtime()
        live_names: set[str] = set()
        list_failed = False
        try:
            sessions = await self.cli.list_sessions()
            for s in sessions:
                if s.get("name"):
                    live_names.add(str(s["name"]))
                for token in str(s.get("raw") or "").split():
                    if token.startswith("openmesh"):
                        live_names.add(token)
        except ColabCLIError:
            list_failed = True

        if list_failed:
            try:
                has_legacy = await self.cli.has_session(LEGACY_COLAB_SESSION_NAME)
                probe_nonexistent = await self.cli.has_session("__openmesh_probe_nonexistent__")
                if has_legacy and probe_nonexistent:
                    # Single-session legacy fake CLI that ignores session_name
                    live_names.add(LEGACY_COLAB_SESSION_NAME)
                else:
                    if has_legacy:
                        live_names.add(LEGACY_COLAB_SESSION_NAME)
                    for cand in WORKER_SESSION_NAMES.values():
                        if await self.cli.has_session(cand):
                            live_names.add(cand)
            except ColabCLIError:
                for wid in WORKER_IDS:
                    self.db.update_worker(wid, status="DISCONNECTED", worker_health="OFFLINE", active_job_id=None)
                self._sync_aggregate_runtime()
                return

        now = time.time()
        settings = self.db.get_settings()
        idle_deadline = None if settings["keep_gpu_warm"] else (now + int(settings["idle_timeout_seconds"]))

        # Map worker-1..3 to live session names (adopting legacy 'openmesh' on worker-1 if present)
        known_sessions: set[str] = set()
        adopted_workers: list[str] = []
        for wid in WORKER_IDS:
            w = self.db.get_worker(wid)
            expected_sess = WORKER_SESSION_NAMES[wid]
            matched_sess: str | None = None
            if expected_sess in live_names:
                matched_sess = expected_sess
            elif wid == "worker-1" and LEGACY_COLAB_SESSION_NAME in live_names:
                matched_sess = LEGACY_COLAB_SESSION_NAME
            elif w.get("session_name") in live_names:
                matched_sess = str(w["session_name"])

            inflight_w = self.db.get_inflight_job_for_worker(wid)
            if wid == "worker-1" and not inflight_w:
                # Backward-compat: adopt inflight job with unassigned worker if worker-1 is live
                legacy_inf = self.db.get_inflight_job()
                if legacy_inf and not legacy_inf.get("assigned_worker_id"):
                    inflight_w = legacy_inf
                    self.db.update_job(
                        legacy_inf["id"],
                        assigned_worker_id="worker-1",
                        worker_session_name=matched_sess or expected_sess,
                    )

            if matched_sess:
                known_sessions.add(matched_sess)
                adopted_workers.append(wid)
                eff_idle_dl = idle_deadline
                if wid == "worker-1" and prev_rt.get("status") in ACTIVE_WORKER_STATUSES and prev_rt.get("idle_deadline_at") is not None:
                    eff_idle_dl = prev_rt["idle_deadline_at"]
                self.db.update_worker(
                    wid,
                    session_name=matched_sess,
                    status="ACTIVE_BUSY" if inflight_w else "ACTIVE_IDLE",
                    gpu_type=(prev_rt.get("gpu_type") if wid == "worker-1" and prev_rt.get("status") in ACTIVE_WORKER_STATUSES else None) or w["gpu_type"],
                    connected_at=w.get("connected_at") or prev_rt.get("connected_at") or now,
                    last_active_at=now,
                    idle_deadline_at=None if inflight_w else eff_idle_dl,
                    worker_health="HEALTHY",
                    active_job_id=inflight_w["id"] if inflight_w else None,
                    status_detail="Adopted existing Colab runtime on startup.",
                    last_error=None,
                )
            else:
                self.db.update_worker(
                    wid,
                    session_name=expected_sess,
                    status="DISCONNECTED",
                    worker_health="OFFLINE",
                    active_job_id=None,
                    idle_deadline_at=None,
                    status_detail="No active Colab session.",
                )

        # Reconcile any orphaned inflight jobs whose worker session is no longer alive
        for inf in self.db.get_inflight_jobs():
            inf_wid = inf.get("assigned_worker_id")
            if inf_wid and inf_wid in adopted_workers:
                continue
            resumable = self.intermediate_cache.get_best_resumable_stage(inf)
            if resumable:
                self.db.release_job_lease(
                    inf["id"],
                    "QUEUED",
                    resume_stage=resumable["stage"],
                    stage="Queued (Resume Ready)",
                    stage_detail=f"Previous worker lost; will resume from local {resumable['stage']} checkpoint.",
                    error_code=None,
                    error_message=None,
                    remote_prompt_id=None,
                    last_event_seq=0,
                )
                self.db.append_job_event(
                    inf["id"],
                    "checkpoint_resume_queued",
                    f"Auto-requeued on startup to resume from {resumable['stage']} on next healthy worker.",
                    level="WARN",
                )
            else:
                self.db.release_job_lease(
                    inf["id"],
                    "FAILED",
                    stage="Runtime Lost",
                    error_code="RUNTIME_GONE",
                    error_message="Remote Colab runtime terminated while Studio was offline.",
                    recovery_actions=[{"action": "retry", "label": "Re-queue Job"}],
                )

        unknown_sessions = sorted(s for s in live_names if s.startswith("openmesh") and s not in known_sessions)
        pool_notice = (
            f"Detected untracked Colab session(s): {', '.join(unknown_sessions)}. Check Colab active runtimes if unexpected."
            if unknown_sessions
            else None
        )

        if not adopted_workers:
            if self.db.get_runtime()["status"] in ACTIVE_WORKER_STATUSES:
                self._finalize_session_cu()
            self.db.update_runtime(pool_notice=pool_notice)
            self._sync_aggregate_runtime()
            return

        self._last_ccu_tick_at = now
        self._session_cu_committed = False
        self.db.update_runtime(pool_notice=pool_notice)
        self._sync_aggregate_runtime()
        await self._refresh_ccu_usage()
        for wid in adopted_workers:
            await self._poll_remote_worker_health(wid)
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
    def _get_budget_policy(self) -> dict[str, Any]:
        agent_cap = get_agent_verification_budget_cu()
        settings = self.db.get_settings()
        rt = self.db.get_runtime()
        session_consumed = float(rt.get("session_ccu_consumed") or 0.0)
        cumulative_consumed = float(settings.get("ccu_consumed_tracked") or 0.0)

        if agent_cap is not None:
            return {
                "mode": "agent_verification",
                "scope": "session",
                "strict_cap_enabled": True,
                "cap": float(agent_cap),
                "used_for_cap": session_consumed,
                "remaining": float(agent_cap) - session_consumed,
                "warn_enabled": False,
                "warn_threshold": None,
            }

        scope = settings.get("ccu_cap_scope") or "session"
        used_for_scope = session_consumed if scope == "session" else cumulative_consumed
        raw_cap = settings.get("ccu_budget_cap")
        strict_cap_enabled = bool(settings.get("ccu_cap_enabled")) and raw_cap is not None and float(raw_cap) > 0
        cap = float(raw_cap) if strict_cap_enabled else None

        raw_warn = settings.get("ccu_warn_threshold")
        warn_enabled = bool(settings.get("ccu_warn_enabled")) and raw_warn is not None and float(raw_warn) > 0
        warn_threshold = float(raw_warn) if warn_enabled else None

        return {
            "mode": "personal",
            "scope": scope,
            "strict_cap_enabled": strict_cap_enabled,
            "cap": cap,
            "used_for_cap": used_for_scope,
            "remaining": (cap - used_for_scope) if cap is not None else None,
            "warn_enabled": warn_enabled,
            "warn_threshold": warn_threshold,
        }

    @staticmethod
    def _evaluate_warning(
        *,
        mode: str,
        scope: str,
        warn_enabled: bool,
        warn_threshold: float | None,
        session_consumed: float,
        cumulative_consumed: float,
    ) -> tuple[bool, str | None]:
        if mode != "personal" or not warn_enabled or warn_threshold is None:
            return False, None
        warn_used = session_consumed if scope == "session" else cumulative_consumed
        if warn_used >= warn_threshold:
            label = "Session" if scope == "session" else "Cumulative"
            return (
                True,
                f"{label} CU warning: {warn_used:.2f} / {warn_threshold:.2f} CU reached (generation continues).",
            )
        return False, None

    def _finalize_session_cu(self) -> None:
        if self._session_cu_committed:
            return
        self._session_cu_committed = True
        self._last_ccu_tick_at = None

        rt = self.db.get_runtime()
        settings = self.db.get_settings()
        session_cu = float(rt.get("session_ccu_consumed") or 0.0)
        agent_cap = get_agent_verification_budget_cu()

        if agent_cap is None:
            archived = float(settings.get("ccu_cumulative_archived") or 0.0) + session_cu
            self.db.update_settings(
                ccu_cumulative_archived=round(archived, 4),
                ccu_consumed_tracked=round(archived, 4),
            )
        else:
            agent_total = float(settings.get("agent_ccu_consumed") or 0.0) + session_cu
            self.db.update_settings(agent_ccu_consumed=round(agent_total, 4))

        for wid in WORKER_IDS:
            self.db.update_worker(
                wid,
                pool_wall_snapshot=0.0,
                session_ccu_wall_estimate=0.0,
                session_ccu_attributed=0.0,
            )

        self.db.update_runtime(
            session_ccu_baseline_balance=None,
            pool_ccu_baseline_balance=None,
            pool_ccu_wall_total=0.0,
            session_ccu_wall_estimate=0.0,
            budget_warning_active=False,
            budget_warning_message=None,
        )

    async def _refresh_ccu_usage(self) -> dict[str, Any]:
        async with self._ccu_lock:
            self._ensure_legacy_worker_mirror()
            settings = self.db.get_settings()
            rt = self.db.get_runtime()
            workers = self.db.list_workers()
            now = time.time()

            active_workers = [w for w in workers if w["status"] in ACTIVE_WORKER_STATUSES]
            is_allocated = len(active_workers) > 0

            usage_balance: float | None = None
            reported_burn_rate: float | None = None
            try:
                usage = await self.cli.get_usage()
                if usage.balance is not None:
                    usage_balance = usage.balance
                if usage.burn_rate_per_hour is not None and usage.burn_rate_per_hour > 0:
                    reported_burn_rate = usage.burn_rate_per_hour
            except ColabCLIError:
                pass

            if is_allocated and self._last_ccu_tick_at is not None:
                dt_hours = max(0.0, (now - self._last_ccu_tick_at) / 3600.0)
                if dt_hours > 0.0:
                    for w in active_workers:
                        if len(active_workers) == 1 and reported_burn_rate is not None:
                            w_rate = float(reported_burn_rate)
                        else:
                            w_rate = ESTIMATED_BURN_RATE_PER_HOUR.get(w["gpu_type"], 4.82)
                        delta_w = dt_hours * w_rate
                        new_wall = float(w.get("session_ccu_wall_estimate") or 0.0) + delta_w
                        new_snap = float(w.get("pool_wall_snapshot") or 0.0) + delta_w
                        self.db.update_worker(
                            w["worker_id"],
                            session_ccu_wall_estimate=round(new_wall, 6),
                            pool_wall_snapshot=round(new_snap, 6),
                        )
                    workers = self.db.list_workers()
                    active_workers = [w for w in workers if w["status"] in ACTIVE_WORKER_STATUSES]
            self._last_ccu_tick_at = now if is_allocated else None

            if is_allocated:
                if len(active_workers) == 1 and reported_burn_rate is not None:
                    burn_rate: float | None = float(reported_burn_rate)
                else:
                    burn_rate = round(
                        sum(ESTIMATED_BURN_RATE_PER_HOUR.get(w["gpu_type"], 4.82) for w in active_workers),
                        2,
                    )
            else:
                burn_rate = rt.get("ccu_burn_rate_per_hour")

            pool_wall_total = sum(float(w.get("pool_wall_snapshot") or 0.0) for w in workers)
            session_baseline = rt.get("pool_ccu_baseline_balance")
            if session_baseline is None:
                session_baseline = rt.get("session_ccu_baseline_balance")

            session_consumed = float(rt.get("session_ccu_consumed") or 0.0)
            session_source = rt.get("session_ccu_source") or "estimated"
            balance = rt.get("ccu_balance")

            if usage_balance is not None:
                balance = usage_balance
                if is_allocated:
                    if session_baseline is None:
                        session_baseline = balance
                    else:
                        # Single authoritative account-level balance delta across ALL concurrent workers (zero double-counting)
                        balance_delta = max(0.0, float(session_baseline) - float(balance))
                        if balance_delta > 0.0:
                            session_consumed = balance_delta
                            session_source = "colab_balance"
                            if pool_wall_total > 0.0:
                                for w in workers:
                                    snap = float(w.get("pool_wall_snapshot") or 0.0)
                                    if snap > 0.0:
                                        share = balance_delta * (snap / pool_wall_total)
                                        self.db.update_worker(w["worker_id"], session_ccu_attributed=round(share, 4))
                            else:
                                even_share = balance_delta / max(len(active_workers), 1)
                                for w in active_workers:
                                    self.db.update_worker(w["worker_id"], session_ccu_attributed=round(even_share, 4))
                        else:
                            session_consumed = pool_wall_total
                            session_source = "estimated"
                            for w in workers:
                                snap = float(w.get("pool_wall_snapshot") or 0.0)
                                if snap > 0.0:
                                    self.db.update_worker(w["worker_id"], session_ccu_attributed=round(snap, 4))
            elif is_allocated:
                session_consumed = pool_wall_total
                session_source = "estimated"
                for w in workers:
                    snap = float(w.get("pool_wall_snapshot") or 0.0)
                    if snap > 0.0:
                        self.db.update_worker(w["worker_id"], session_ccu_attributed=round(snap, 4))

            agent_cap = get_agent_verification_budget_cu()
            if agent_cap is None:
                archived = float(settings.get("ccu_cumulative_archived") or 0.0)
                cumulative = round(archived + session_consumed, 4) if is_allocated else round(archived, 4)
                settings_updates: dict[str, Any] = {"ccu_consumed_tracked": cumulative}
                if balance is not None and settings.get("ccu_baseline_balance") is None:
                    settings_updates["ccu_baseline_balance"] = balance
                self.db.update_settings(**settings_updates)
            else:
                cumulative = float(settings.get("ccu_consumed_tracked") or 0.0)

            mode = "agent_verification" if agent_cap is not None else "personal"
            scope = "session" if agent_cap is not None else (settings.get("ccu_cap_scope") or "session")
            raw_warn = settings.get("ccu_warn_threshold")
            warn_enabled = (
                mode == "personal"
                and bool(settings.get("ccu_warn_enabled"))
                and raw_warn is not None
                and float(raw_warn) > 0
            )
            warn_threshold = float(raw_warn) if warn_enabled else None

            warning_active, warning_message = self._evaluate_warning(
                mode=mode,
                scope=scope,
                warn_enabled=warn_enabled,
                warn_threshold=warn_threshold,
                session_consumed=session_consumed,
                cumulative_consumed=cumulative,
            )

            self.db.update_runtime(
                ccu_balance=balance,
                ccu_burn_rate_per_hour=burn_rate,
                session_ccu_baseline_balance=session_baseline,
                pool_ccu_baseline_balance=session_baseline,
                pool_ccu_wall_total=round(pool_wall_total, 4),
                session_ccu_consumed=round(session_consumed, 4),
                session_ccu_wall_estimate=round(pool_wall_total, 4),
                session_ccu_source=session_source,
                budget_warning_active=warning_active if is_allocated else False,
                budget_warning_message=warning_message if is_allocated else None,
            )

            policy = self._get_budget_policy()
            return {
                "mode": policy["mode"],
                "scope": policy["scope"],
                "session_consumed": round(session_consumed, 4),
                "cumulative_consumed": cumulative,
                "consumed": policy["used_for_cap"],
                "strict_cap_enabled": policy["strict_cap_enabled"],
                "cap": policy["cap"],
                "remaining": policy["remaining"],
                "warn_enabled": policy["warn_enabled"],
                "warn_threshold": policy["warn_threshold"],
                "warning_active": warning_active if is_allocated else False,
                "warning_message": warning_message if is_allocated else None,
                "balance": balance,
                "burn_rate": burn_rate,
                "active_workers": len(active_workers),
            }

    @staticmethod
    def _effective_shutdown_reserve(cap: float) -> float:
        return min(CCU_SHUTDOWN_RESERVE, max(0.05, cap * 0.25))

    def _check_budget_allows_work(self) -> None:
        policy = self._get_budget_policy()
        if not policy["strict_cap_enabled"] or policy["cap"] is None or policy["remaining"] is None:
            return
        cap = float(policy["cap"])
        reserve = self._effective_shutdown_reserve(cap)
        if float(policy["remaining"]) <= reserve:
            if policy["mode"] == "agent_verification":
                raise RuntimeError(
                    f"Agent verification budget cap reached ({policy['used_for_cap']:.2f} / {cap:.2f} CU used; "
                    f"{reserve:.2f} CU reserved for safe shutdown)."
                )
            raise RuntimeError(
                f"Optional strict compute-unit cap reached ({policy['used_for_cap']:.2f} / {cap:.2f} CU used; "
                f"{reserve:.2f} CU reserved for safe shutdown). Disable or raise the cap in Runtime Settings to continue."
            )

    # --- Worker Pool & Per-Worker Connection, Bootstrap, Reconnect & Verified Shutdown ---
    def _validate_worker_id(self, worker_id: str) -> str:
        if worker_id not in self._worker_locks:
            raise ValueError(f"Unknown worker '{worker_id}'. Expected one of {WORKER_IDS}.")
        return worker_id

    async def connect_worker(
        self,
        worker_id: str,
        gpu_type: str | None = None,
        *,
        graceful_on_limit: bool = False,
    ) -> dict[str, Any]:
        self._validate_worker_id(worker_id)
        async with self._worker_locks[worker_id]:
            settings = self.db.get_settings()
            w = self.db.get_worker(worker_id)
            if worker_id in self._worker_stops or self._runtime_lock.locked():
                return w
            gpu = (gpu_type or w.get("gpu_type") or settings.get("preferred_gpu") or "L4").upper()
            if gpu not in SUPPORTED_GPUS:
                raise ValueError(f"Unsupported GPU '{gpu}'. Supported: {SUPPORTED_GPUS}")

            if w["status"] in ("ACTIVE_IDLE", "ACTIVE_BUSY") and w["worker_health"] == "HEALTHY":
                return w

            cooldown_until = w.get("allocation_cooldown_until")
            if graceful_on_limit and cooldown_until and time.time() < float(cooldown_until):
                return w

            active_before = [
                x for x in self.db.list_workers()
                if x["status"] in ACTIVE_WORKER_STATUSES or x["status"] == "DISCONNECTING"
            ]
            if not active_before:
                self._session_cu_committed = False
                self._last_ccu_tick_at = None
                self.db.update_runtime(
                    session_ccu_baseline_balance=None,
                    pool_ccu_baseline_balance=None,
                    pool_ccu_wall_total=0.0,
                    session_ccu_consumed=0.0,
                    session_ccu_wall_estimate=0.0,
                    session_ccu_source="estimated",
                    budget_warning_active=False,
                    budget_warning_message=None,
                    pool_notice=None,
                )

            self._check_budget_allows_work()
            if worker_id == "worker-1":
                self.db.update_settings(preferred_gpu=gpu)

            # Determine session name (preserve legacy 'openmesh' if already live for worker-1)
            session_name = WORKER_SESSION_NAMES[worker_id]
            self.db.update_worker(
                worker_id,
                session_name=session_name,
                status="ALLOCATING",
                gpu_type=gpu,
                allocation_cooldown_until=None,
                status_detail=f"Checking Colab session '{session_name}' before requesting {gpu}...",
                last_error=None,
            )
            self._sync_aggregate_runtime()
            self._broadcast_snapshot()

            try:
                await self._refresh_ccu_usage()
                self._check_budget_allows_work()

                names = {session["name"] for session in await self.cli.list_sessions()}
                if worker_id == "worker-1" and session_name not in names and LEGACY_COLAB_SESSION_NAME in names:
                    session_name = LEGACY_COLAB_SESSION_NAME
                    self.db.update_worker(worker_id, session_name=session_name)
                already_exists = session_name in names
                if worker_id in self._worker_stops:
                    return self.db.get_worker(worker_id)
                if not already_exists:
                    self.db.update_worker(
                        worker_id,
                        status="ALLOCATING",
                        status_detail=f"Allocating Google Colab {gpu} GPU ({session_name})...",
                    )
                    self._sync_aggregate_runtime()
                    self._broadcast_snapshot()
                    await self.cli.create_session(session_name, gpu)
                if worker_id in self._worker_stops:
                    return self.db.get_worker(worker_id)

                now = time.time()
                if self._last_ccu_tick_at is None:
                    self._last_ccu_tick_at = now
                self._ran_job_since_connect = False
                self._worker_ran_job[worker_id] = False
                self._adaptive_idle_since[worker_id] = None
                self.db.update_worker(
                    worker_id,
                    status="BOOTSTRAPPING",
                    connected_at=now,
                    last_active_at=now,
                    idle_deadline_at=None,
                    status_detail=f"Bootstrapping ComfyUI v0.48.0 on {session_name}...",
                )
                self._sync_aggregate_runtime()
                self._broadcast_snapshot()

                bundle_meta = await ensure_worker_bundle(self.paths, self.worker_payload_dir)
                if worker_id in self._worker_stops:
                    return self.db.get_worker(worker_id)
                await self._bootstrap_remote_worker(bundle_meta, worker_id=worker_id, session_name=session_name)
                if worker_id in self._worker_stops:
                    return self.db.get_worker(worker_id)

                now = time.time()
                s = self.db.get_settings()
                idle_deadline = None if s["keep_gpu_warm"] else (now + int(s["idle_timeout_seconds"]))
                updated = self.db.update_worker(
                    worker_id,
                    status="ACTIVE_IDLE",
                    worker_health="HEALTHY",
                    last_active_at=now,
                    last_heartbeat_at=now,
                    idle_deadline_at=idle_deadline,
                    status_detail=f"{gpu} ready ({session_name})",
                    last_error=None,
                )
                self._worker_health_failures[worker_id] = 0
                if worker_id == "worker-1":
                    self._consecutive_health_failures = 0
                self._sync_aggregate_runtime()
                await self._refresh_ccu_usage()
                self._broadcast_snapshot()
                self._queue_wakeup.set()
                return updated

            except Exception as exc:
                if worker_id in self._worker_stops:
                    return self.db.get_worker(worker_id)
                alloc_limited = isinstance(exc, ColabCLIError) and exc.allocation_limited or is_allocation_limit_error(exc)
                if alloc_limited:
                    cooldown_until = time.time() + DEFAULT_ALLOCATION_COOLDOWN_SECONDS
                    w_lim = self.db.update_worker(
                        worker_id,
                        status="ALLOCATION_LIMITED",
                        worker_health="OFFLINE",
                        allocation_cooldown_until=cooldown_until,
                        status_detail=f"Colab GPU allocation limit reached; cooling down {DEFAULT_ALLOCATION_COOLDOWN_SECONDS}s.",
                        last_error=str(exc),
                    )
                    self._sync_aggregate_runtime()
                    self._broadcast_snapshot()
                    if graceful_on_limit:
                        return w_lim
                    raise

                self.db.update_worker(
                    worker_id,
                    status="FAILED",
                    worker_health="OFFLINE",
                    status_detail=f"Failed to connect {worker_id} ({session_name}).",
                    last_error=str(exc),
                )
                self._sync_aggregate_runtime()
                self._broadcast_snapshot()
                raise

    async def _bootstrap_remote_worker(
        self,
        bundle_meta: dict[str, Any],
        *,
        worker_id: str = "worker-1",
        session_name: str | None = None,
    ) -> None:
        sess = session_name or self.db.get_worker(worker_id)["session_name"]
        remote_dir = "/content/openmesh"
        remote_archive = f"{remote_dir}/worker_bundle.tar.zst"
        expected_sha = bundle_meta["sha256"]

        probe_code = (
            "import json, pathlib\n"
            "p = pathlib.Path('/content/openmesh/bundle.sha256')\n"
            "print('__OM_PROBE__:' + json.dumps({'sha': p.read_text().strip() if p.exists() else ''}))\n"
        )
        probe_out = await self.cli.exec_python(sess, probe_code, timeout=45.0)
        remote_sha = ""
        for line in probe_out.splitlines():
            if "__OM_PROBE__:" in line:
                remote_sha = json.loads(line.split("__OM_PROBE__:", 1)[1]).get("sha", "")

        upload_mbps: float | None = None
        if remote_sha != expected_sha:
            await self.cli.exec_python(
                sess,
                "import pathlib; pathlib.Path('/content/openmesh').mkdir(parents=True, exist_ok=True)\n",
                timeout=30.0,
            )
            self.db.update_worker(
                worker_id,
                status_detail=f"Uploading worker bundle ({bundle_meta['size_bytes'] / 1_000_000:.1f} MB)...",
            )
            self._sync_aggregate_runtime()
            self._broadcast_snapshot()
            metrics = await self.cli.upload_file(sess, self.paths.worker_bundle_file, remote_archive)
            upload_mbps = round(metrics.speed_mbps, 2)

        remote_bootstrap = f"{remote_dir}/bootstrap_entry.py"
        await self.cli.upload_file(
            sess,
            self.worker_payload_dir / "bootstrap.py",
            remote_bootstrap,
            timeout=60.0,
        )
        self.db.update_worker(
            worker_id,
            status_detail="Starting headless ComfyUI v0.48.0 & benchmarking download speed...",
        )
        self._sync_aggregate_runtime()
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
        boot_out = await self.cli.exec_python(sess, run_code, timeout=300.0)
        boot_data: dict[str, Any] | None = None
        for line in boot_out.splitlines():
            if "__OM_BOOTSTRAP__:" in line:
                boot_data = json.loads(line.split("__OM_BOOTSTRAP__:", 1)[1])

        if not boot_data or not boot_data.get("ok"):
            raise RuntimeError(f"Unexpected remote bootstrap output on {sess}: {boot_out[-1000:]}")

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
        self.db.update_worker(
            worker_id,
            gpu_name_reported=hw.get("gpu_name"),
            gpu_util_pct=hw.get("gpu_util_pct"),
            vram_used_mb=hw.get("vram_used_mb"),
            vram_total_mb=hw.get("vram_total_mb"),
            ram_used_mb=hw.get("ram_used_mb"),
            ram_total_mb=hw.get("ram_total_mb"),
        )

    async def disconnect_worker(self, worker_id: str, *, reason: str = "Disconnected by user", only_if_drained: bool = False) -> dict[str, Any]:
        self._validate_worker_id(worker_id)
        # Recheck after any awaited health probe, stop, or pool lock acquisition.
        if only_if_drained and self.db.count_queued_or_inflight():
            return self.db.get_worker(worker_id)
        task = self._worker_stops.get(worker_id)
        if task is None:
            task = asyncio.create_task(self._disconnect_worker(worker_id, reason))
            self._worker_stops[worker_id] = task
            task.add_done_callback(lambda _: self._worker_stops.pop(worker_id, None))
            w = self.db.get_worker(worker_id)
            self.db.update_worker(worker_id, status="DISCONNECTING", status_detail=f"Stopping {w['session_name']} ({reason})...")
            self._sync_aggregate_runtime()
            self._broadcast_snapshot()
        return await asyncio.shield(task)

    async def _disconnect_worker(self, worker_id: str, reason: str) -> dict[str, Any]:
        async with self._worker_locks[worker_id]:
            w = self.db.get_worker(worker_id)
            sess = w["session_name"]

            # Requeue or cancel active job cleanly if one is leased on this worker
            inflight = self.db.get_inflight_job_for_worker(worker_id)
            if inflight:
                try:
                    cancel_cmd = (
                        "import subprocess, sys\n"
                        f"subprocess.run([sys.executable, '/content/openmesh/openmesh_worker/supervisor/job_runner.py', 'cancel', {inflight['id']!r}], check=False)\n"
                    )
                    await self.cli.exec_python(sess, cancel_cmd, timeout=15.0)
                except Exception:
                    pass
                resumable = self.intermediate_cache.get_best_resumable_stage(inflight)
                if resumable:
                    self.db.release_job_lease(
                        inflight["id"],
                        "QUEUED",
                        resume_stage=resumable["stage"],
                        stage="Queued (Resume Ready)",
                        stage_detail=f"Worker {worker_id} stopped; ready to resume from {resumable['stage']}.",
                        remote_prompt_id=None,
                        last_event_seq=0,
                    )
                    self._broadcast_job(inflight["id"])

            await self._refresh_ccu_usage()
            confirmed = True
            try:
                if await self.cli.has_session(sess):
                    confirmed = await self.cli.stop_session_verified(sess, max_attempts=3)
            except Exception as exc:
                self.db.update_worker(
                    worker_id,
                    status="FAILED",
                    status_detail="Could not verify Colab runtime termination!",
                    last_error=f"Stop verification failed on {sess}: {exc}. Check Colab active runtimes.",
                )
                self._sync_aggregate_runtime()
                self._broadcast_snapshot()
                raise

            if not confirmed:
                self.db.update_worker(
                    worker_id,
                    status="FAILED",
                    status_detail="Colab session still listed after stop attempts!",
                    last_error=f"Session '{sess}' remained visible in `colab sessions`. Check Colab active runtimes.",
                )
                self._sync_aggregate_runtime()
                self._broadcast_snapshot()
                raise RuntimeError(f"Failed to confirm Colab session '{sess}' termination.")

            self._worker_health_failures[worker_id] = 0
            if worker_id == "worker-1":
                self._consecutive_health_failures = 0
            self._adaptive_idle_since[worker_id] = None

            updated_w = self.db.update_worker(
                worker_id,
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

            # Finalize pool CU only when the LAST active worker in the pool window disconnects
            remaining_active = [
                x for x in self.db.list_workers()
                if x["status"] in ACTIVE_WORKER_STATUSES or x["status"] == "DISCONNECTING"
            ]
            if not remaining_active:
                self._finalize_session_cu()

            self._sync_aggregate_runtime()
            self._broadcast_snapshot()
            return updated_w

    async def reconnect_worker(self, worker_id: str) -> dict[str, Any]:
        self._validate_worker_id(worker_id)
        async with self._worker_locks[worker_id]:
            w = self.db.get_worker(worker_id)
            if worker_id in self._worker_stops or self._runtime_lock.locked():
                return w
            sess = w["session_name"]
            exists = await self.cli.has_session(sess)
            if worker_id in self._worker_stops:
                return self.db.get_worker(worker_id)
            if exists:
                return await self._reattach_worker(worker_id, sess)
        return await self.connect_worker(worker_id, w.get("gpu_type"))

    async def _reattach_worker(self, worker_id: str, sess: str) -> dict[str, Any]:
        self.db.update_worker(worker_id, status="RECONNECTING", status_detail=f"Re-attaching to {sess}...")
        self._sync_aggregate_runtime()
        self._broadcast_snapshot()
        await self._poll_remote_worker_health(worker_id)
        w_after = self.db.get_worker(worker_id)
        if worker_id in self._worker_stops or w_after["status"] == "DISCONNECTED":
            return w_after
        if w_after["worker_health"] != "HEALTHY":
            bundle_meta = await ensure_worker_bundle(self.paths, self.worker_payload_dir)
            if worker_id in self._worker_stops:
                return self.db.get_worker(worker_id)
            await self._bootstrap_remote_worker(bundle_meta, worker_id=worker_id, session_name=sess)
        if worker_id in self._worker_stops:
            return self.db.get_worker(worker_id)
        inflight = self.db.get_inflight_job_for_worker(worker_id)
        now = time.time()
        s = self.db.get_settings()
        idle_deadline = None if s["keep_gpu_warm"] else (now + int(s["idle_timeout_seconds"]))
        updated = self.db.update_worker(
            worker_id,
            status="ACTIVE_BUSY" if inflight else "ACTIVE_IDLE",
            worker_health="HEALTHY",
            last_heartbeat_at=now,
            idle_deadline_at=None if inflight else idle_deadline,
            status_detail=f"Reconnected ({sess})",
            last_error=None,
        )
        self._sync_aggregate_runtime()
        self._broadcast_snapshot()
        self._queue_wakeup.set()
        return updated

    async def connect_pool(
        self,
        *,
        mode: ExecutionMode | None = None,
        target_workers: int | None = None,
        gpu_type: str | None = None,
    ) -> dict[str, Any]:
        settings = self.db.get_settings()
        eff_mode: ExecutionMode = (mode or settings.get("execution_mode") or "standard")  # type: ignore[assignment]
        eff_target = max(1, min(MAX_WORKERS, int(target_workers or settings.get("target_workers") or 1)))
        if eff_mode == "standard":
            eff_target = 1
        elif eff_mode in ("parallel", "adaptive") and target_workers is None and eff_target < 2:
            eff_target = 2

        gpu = (gpu_type or settings.get("preferred_gpu") or "L4").upper()
        if gpu not in SUPPORTED_GPUS:
            raise ValueError(f"Unsupported GPU '{gpu}'. Supported: {SUPPORTED_GPUS}")

        self.db.update_settings(execution_mode=eff_mode, target_workers=eff_target, preferred_gpu=gpu)
        self._sync_aggregate_runtime()

        # Standard and Adaptive start immediately with worker-1; Parallel starts 1..eff_target concurrently
        initial_ids = list(WORKER_IDS[:eff_target]) if eff_mode == "parallel" else ["worker-1"]
        results = await asyncio.gather(
            *[
                self.connect_worker(wid, gpu, graceful_on_limit=(wid != "worker-1"))
                for wid in initial_ids
            ],
            return_exceptions=True,
        )
        # Propagate error if worker-1 itself failed to connect
        if isinstance(results[0], Exception):
            raise results[0]
        if eff_mode == "adaptive" and results[0]["status"] == "ACTIVE_IDLE" and self.db.count_queued_jobs() >= 2 and eff_target > 1:
            await asyncio.gather(
                *[
                    self.connect_worker(wid, gpu, graceful_on_limit=True)
                    for wid in WORKER_IDS[1:eff_target]
                ],
                return_exceptions=True,
            )
        return {
            "runtime": self._sync_aggregate_runtime(),
            "workers": self.db.list_workers(),
        }

    async def disconnect_all_workers(self, *, reason: str = "Disconnected by user", only_if_drained: bool = False) -> dict[str, Any]:
        async with self._runtime_lock:
            workers = self.db.list_workers()
            to_stop = [
                w["worker_id"]
                for w in workers
                if w["status"] in ACTIVE_WORKER_STATUSES
                or w["status"] in ("FAILED", "ALLOCATION_LIMITED", "DISCONNECTING")
                or self._worker_locks[w["worker_id"]].locked()
            ]
            # Always check worker-1 if legacy tests expect stop_session_verified on runtime disconnect
            if not to_stop and self.db.get_runtime()["status"] in ACTIVE_WORKER_STATUSES:
                self._ensure_legacy_worker_mirror()
                to_stop = ["worker-1"]
            if to_stop:
                results = await asyncio.gather(
                    *[self.disconnect_worker(wid, reason=reason, only_if_drained=only_if_drained) for wid in to_stop],
                    return_exceptions=True,
                )
                for r in results:
                    if isinstance(r, Exception):
                        raise r
            else:
                self._finalize_session_cu()
            rt = self._sync_aggregate_runtime()
            self._broadcast_snapshot()
            return rt

    async def connect_runtime(self, gpu_type: str | None = None) -> dict[str, Any]:
        res = await self.connect_pool(gpu_type=gpu_type)
        return res["runtime"]

    async def disconnect_runtime(self, *, reason: str = "Disconnected by user") -> dict[str, Any]:
        return await self.disconnect_all_workers(reason=reason)

    def extend_idle_timer(self, extra_seconds: int | None = None) -> dict[str, Any]:
        s = self.db.get_settings()
        workers = self.db.list_workers()
        delta = extra_seconds if extra_seconds is not None else int(s["idle_timeout_seconds"])
        now = time.time()
        changed = False
        for w in workers:
            if w["status"] == "ACTIVE_IDLE":
                base = max(now, float(w.get("idle_deadline_at") or now))
                self.db.update_worker(w["worker_id"], idle_deadline_at=base + delta, last_active_at=now)
                changed = True
        rt = self._sync_aggregate_runtime() if changed else self.db.get_runtime()
        self._broadcast_snapshot()
        return rt

    def apply_settings_update(self, **fields: Any) -> dict[str, Any]:
        s = self.db.update_settings(**fields)
        now = time.time()
        for w in self.db.list_workers():
            if w["status"] == "ACTIVE_IDLE":
                if s["keep_gpu_warm"]:
                    self.db.update_worker(w["worker_id"], idle_deadline_at=None)
                else:
                    last_act = float(w.get("last_active_at") or now)
                    self.db.update_worker(w["worker_id"], idle_deadline_at=last_act + int(s["idle_timeout_seconds"]))

        rt = self._sync_aggregate_runtime()
        is_allocated = rt["status"] in ACTIVE_WORKER_STATUSES
        if is_allocated:
            policy = self._get_budget_policy()
            warning_active, warning_message = self._evaluate_warning(
                mode=policy["mode"],
                scope=policy["scope"],
                warn_enabled=policy["warn_enabled"],
                warn_threshold=policy["warn_threshold"],
                session_consumed=float(rt.get("session_ccu_consumed") or 0.0),
                cumulative_consumed=float(s.get("ccu_consumed_tracked") or 0.0),
            )
            self.db.update_runtime(
                budget_warning_active=warning_active,
                budget_warning_message=warning_message,
            )
        else:
            self.db.update_runtime(budget_warning_active=False, budget_warning_message=None)

        self._broadcast_snapshot()
        return s

    def reset_cumulative_cu_tracking(self) -> dict[str, Any]:
        rt = self.db.get_runtime()
        is_allocated = rt["status"] in ("ALLOCATING", "BOOTSTRAPPING", "ACTIVE_IDLE", "ACTIVE_BUSY", "RECONNECTING")
        agent_cap = get_agent_verification_budget_cu()
        active_personal_session = (
            float(rt.get("session_ccu_consumed") or 0.0) if (is_allocated and agent_cap is None) else 0.0
        )
        s = self.db.update_settings(
            ccu_cumulative_archived=0.0,
            ccu_consumed_tracked=round(active_personal_session, 4),
        )
        if is_allocated:
            policy = self._get_budget_policy()
            warning_active, warning_message = self._evaluate_warning(
                mode=policy["mode"],
                scope=policy["scope"],
                warn_enabled=policy["warn_enabled"],
                warn_threshold=policy["warn_threshold"],
                session_consumed=float(rt.get("session_ccu_consumed") or 0.0),
                cumulative_consumed=float(s.get("ccu_consumed_tracked") or 0.0),
            )
            self.db.update_runtime(
                budget_warning_active=warning_active,
                budget_warning_message=warning_message,
            )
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
        batch_id: str | None = None,
        batch_name: str | None = None,
        collection_id: str | None = None,
        auto_approve: bool = False,
        auto_postprocess: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        # Validate quality guardrails: never allow quantized parameters
        _validate_generation_profile(params)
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
            collection_id=collection_id,
            batch_id=batch_id,
            batch_name=batch_name,
            auto_postprocess=auto_postprocess,
        )
        self.db.append_job_event(job_id, "uploaded", f"Uploaded {filename} ({len(file_bytes) / 1024:.1f} KB)")
        self._broadcast_job(job_id)

        asyncio.create_task(
            self._run_local_cutout_task(job_id, source_path, bg_mode, auto_approve=auto_approve)
        )
        return job

    async def batch_upload_and_prepare(
        self,
        *,
        files: list[tuple[str, bytes]],
        model: ModelId,
        bg_mode: BgMode,
        params: dict[str, Any],
        batch_name: str | None = None,
        collection_id: str | None = None,
        auto_approve: bool = False,
        auto_postprocess: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not files:
            raise ValueError("No image files provided for batch upload.")
        batch_id = uuid.uuid4().hex[:10]
        eff_name = (batch_name or "").strip() or f"Batch {time.strftime('%H:%M:%S')}"
        created_jobs: list[dict[str, Any]] = []
        for idx, (fname, fbytes) in enumerate(files):
            job_params = dict(params)
            if "seed" in job_params and isinstance(job_params["seed"], int):
                # Keep deterministic distinct seeds across batch items unless overridden per-job
                job_params["seed"] = (int(job_params["seed"]) + idx) & 0x7FFFFFFF
            j = await self.upload_and_prepare_cutout(
                filename=Path(fname).name or f"image_{idx + 1}.png",
                file_bytes=fbytes,
                model=model,
                bg_mode=bg_mode,
                params=job_params,
                batch_id=batch_id,
                batch_name=eff_name,
                collection_id=collection_id,
                auto_approve=auto_approve,
                auto_postprocess=auto_postprocess,
            )
            created_jobs.append(j)
        return {
            "batch_id": batch_id,
            "batch_name": eff_name,
            "count": len(created_jobs),
            "auto_approve": auto_approve,
            "jobs": created_jobs,
        }

    async def upload_multiview_and_prepare_cutouts(
        self,
        *,
        front: tuple[str, bytes],
        extra_views: dict[str, tuple[str, bytes]],
        bg_mode: BgMode,
        params: dict[str, Any],
    ) -> dict[str, Any]:
        _validate_generation_profile(params)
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
        auto_approve: bool = False,
    ) -> None:
        cutout_path = self.paths.uploads_dir / job_id / "cutout.png"
        try:
            async with self._cpu_cutout_sem:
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

            if auto_approve:
                self.approve_cutout_and_enqueue(job_id)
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
        auto_postprocess: dict[str, Any] | None = None,
        resume_stage: str | None = None,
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
            "stage": "Queued (Resume Ready)" if resume_stage else "Queued (FIFO)",
            "stage_detail": (
                f"Will resume from local {resume_stage} checkpoint."
                if resume_stage
                else "Cutout approved. Waiting for connected GPU worker."
            ),
            "error_code": None,
            "error_message": None,
            "recovery_actions": [],
            "sampler_step": None,
            "sampler_total_steps": None,
            "last_event_seq": 0,
            "remote_prompt_id": None,
            "assigned_worker_id": None,
            "worker_session_name": None,
            "lease_token": None,
            "resume_stage": resume_stage,
            "started_at": None,
            "completed_at": None,
        }
        if model is not None:
            updates["model"] = model
        if auto_postprocess is not None:
            updates["auto_postprocess"] = auto_postprocess
        if params is not None:
            merged_p = dict(params)
            for k, v in (job.get("params") or {}).items():
                if str(k).startswith("_") and k not in merged_p:
                    merged_p[k] = v
            updates["params"] = merged_p

        eff_model = updates.get("model", job["model"])
        eff_params = updates.get("params", job.get("params") or {})
        _validate_generation_profile(eff_params)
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

    def update_job_overrides(
        self,
        job_id: str,
        *,
        model: ModelId | None = None,
        params: dict[str, Any] | None = None,
        auto_postprocess: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        job = self.db.get_job(job_id)
        if not job:
            raise KeyError(f"Job not found: {job_id}")
        if job["status"] in ("PREPARING_MODELS", "RUNNING", "TRANSFERRING_GLB", "VALIDATING"):
            raise ValueError("Cannot edit overrides while job is executing on GPU.")
        updates: dict[str, Any] = {}
        if model is not None:
            updates["model"] = model
        if params is not None:
            _validate_generation_profile(params)
            for v in params.values():
                if isinstance(v, str) and any(p in v.lower() for p in FORBIDDEN_QUANTIZED_PATTERNS):
                    raise ValueError(f"Quantized model setting '{v}' is forbidden.")
            merged = dict(job.get("params") or {})
            merged.update(params)
            if "geometry_profile" in params:
                merged["_geometry_profile_override"] = params["geometry_profile"]
                merged["_preset_modified"] = True
            updates["params"] = merged
        if auto_postprocess is not None:
            merged_pp = dict(job.get("auto_postprocess") or {})
            merged_pp.update(auto_postprocess)
            updates["auto_postprocess"] = merged_pp
        if not updates:
            return job
        updated = self.db.update_job(job_id, **updates)
        self._broadcast_job(job_id)
        return updated

    def batch_approve_and_enqueue(
        self,
        *,
        job_ids: list[str],
        shared_model: ModelId | None = None,
        shared_params: dict[str, Any] | None = None,
        shared_auto_postprocess: dict[str, Any] | None = None,
        per_job_overrides: dict[str, dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        enqueued: list[dict[str, Any]] = []
        skipped: list[dict[str, str]] = []
        overrides = per_job_overrides or {}
        for jid in job_ids:
            job = self.db.get_job(jid)
            if not job:
                skipped.append({"job_id": jid, "reason": "Not found"})
                continue
            ov = overrides.get(jid) or {}
            eff_model = ov.get("model") or shared_model
            eff_params: dict[str, Any] | None = None
            if shared_params is not None or ov.get("params"):
                eff_params = dict(job.get("params") or {})
                if shared_params:
                    eff_params.update(shared_params)
                    saved = job.get("params") or {}
                    if saved.get("_geometry_profile_override"):
                        for key in ("geometry_profile", "crease_angle", "uv_segmenter", "uv_padding"):
                            eff_params[key] = saved.get(key)
                        eff_params["_preset_modified"] = True
                if ov.get("params"):
                    eff_params.update(ov["params"])
            eff_pp: dict[str, Any] | None = None
            if shared_auto_postprocess is not None or ov.get("auto_postprocess"):
                eff_pp = dict(job.get("auto_postprocess") or {})
                if shared_auto_postprocess:
                    eff_pp.update(shared_auto_postprocess)
                if ov.get("auto_postprocess"):
                    eff_pp.update(ov["auto_postprocess"])
            try:
                res = self.approve_cutout_and_enqueue(
                    jid,
                    model=eff_model,
                    params=eff_params,
                    auto_postprocess=eff_pp,
                )
                enqueued.append(res)
            except Exception as exc:
                skipped.append({"job_id": jid, "reason": str(exc)})
        return {"enqueued": enqueued, "skipped": skipped, "count": len(enqueued)}

    def resume_job_from_checkpoint(self, job_id: str, *, force_stage: str | None = None) -> dict[str, Any]:
        job = self.db.get_job(job_id)
        if not job:
            raise KeyError(f"Job not found: {job_id}")
        if job["status"] in ("PREPARING_MODELS", "RUNNING", "TRANSFERRING_GLB", "VALIDATING", "QUEUED"):
            return job
        best = self.intermediate_cache.get_best_resumable_stage(job, preferred_stage=force_stage)
        if not best:
            raise ValueError(f"No valid local stage checkpoint available to resume job {job_id}.")
        return self.approve_cutout_and_enqueue(job_id, resume_stage=best["stage"])

    def _schedule_auto_postprocess(self, job_id: str) -> None:
        job = self.db.get_job(job_id)
        if not job:
            return
        pp = dict(job.get("auto_postprocess") or {})
        if not (pp.get("refine_hard_surface") or pp.get("export_presets") or pp.get("look_preset_id")):
            return

        async def _runner() -> None:
            async with self._local_postprocess_sem:
                try:
                    self.db.update_job(job_id, postprocess_status="RUNNING")
                    self._broadcast_job(job_id)
                    if pp.get("look_preset_id"):
                        lp = self.db.get_look_preset(str(pp["look_preset_id"]))
                        if lp:
                            self.save_job_look_and_invalidate(job_id, preset_id=lp["id"], config=lp["config"])
                    if pp.get("refine_hard_surface"):
                        await self.refine_job_local(
                            job_id,
                            preserve_hard_edges=True,
                            crease_angle_deg=float(pp.get("crease_angle_deg", 40.0)),
                            target_faces=pp.get("target_faces"),
                        )
                    for preset_key in pp.get("export_presets") or []:
                        if preset_key in EXPORT_PRESETS:
                            await self.create_derivative_export(
                                job_id,
                                preset_key,
                                apply_transform=True,
                                apply_lookdev=bool(pp.get("look_preset_id")),
                            )
                    self.db.update_job(job_id, postprocess_status="COMPLETED")
                    self._broadcast_job(job_id)
                except Exception as exc:
                    self.db.update_job(job_id, postprocess_status=f"FAILED: {exc}")
                    self.db.append_job_event(job_id, "auto_postprocess_failed", str(exc), level="WARN")
                    self._broadcast_job(job_id)

        task = asyncio.create_task(_runner(), name=f"auto_postprocess_{job_id}")
        self._postprocess_tasks.add(task)
        task.add_done_callback(self._postprocess_tasks.discard)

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
        if any(w.get("active_job_id") == job["id"] for w in self.db.list_workers()):
            return True
        return str(job.get("status") or "") in ACTIVE_JOB_STATUSES

    def _job_storage_bytes(self, job_id: str) -> int:
        return (
            _dir_size_bytes(self.paths.assets_dir / job_id)
            + _dir_size_bytes(self.paths.uploads_dir / job_id)
            + _dir_size_bytes(self.paths.intermediates_cache_dir / job_id)
        )

    def _delete_job_files(self, job_id: str) -> int:
        freed = self._job_storage_bytes(job_id)
        for root in (
            self.paths.assets_dir / job_id,
            self.paths.uploads_dir / job_id,
            self.paths.intermediates_cache_dir / job_id,
        ):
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
        per_job_checkpoint_bytes: dict[str, int] = {}
        failed_cancelled_count = 0
        failed_cancelled_bytes = 0
        active_count = 0
        for j in jobs:
            jid = j["id"]
            checkpoint_bytes = _dir_size_bytes(self.paths.intermediates_cache_dir / jid)
            per_job_checkpoint_bytes[jid] = checkpoint_bytes
            b = checkpoint_bytes + _dir_size_bytes(self.paths.assets_dir / jid) + _dir_size_bytes(self.paths.uploads_dir / jid)
            per_job_bytes[jid] = b
            if self.is_job_active(j):
                active_count += 1
            elif j["status"] in CLEANUP_JOB_STATUSES:
                failed_cancelled_count += 1
                failed_cancelled_bytes += b

        assets_bytes = _dir_size_bytes(self.paths.assets_dir)
        uploads_bytes = _dir_size_bytes(self.paths.uploads_dir)
        checkpoint_bytes = _dir_size_bytes(self.paths.intermediates_cache_dir)
        return {
            "total_bytes": assets_bytes + uploads_bytes + checkpoint_bytes,
            "assets_bytes": assets_bytes,
            "uploads_bytes": uploads_bytes,
            "checkpoint_bytes": checkpoint_bytes,
            "job_count": len(jobs),
            "active_count": active_count,
            "failed_cancelled_count": failed_cancelled_count,
            "failed_cancelled_bytes": failed_cancelled_bytes,
            "per_job_bytes": per_job_bytes,
            "per_job_checkpoint_bytes": per_job_checkpoint_bytes,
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
        params = dict(src_job.get("params") or {})
        _validate_generation_profile(params)
        if params.get("_workflow_mode") in ("reprocess", "direct3d_refine"):
            if not self._reprocess_cache(src_job):
                raise ValueError("The source Stage 4 cache is unavailable. Restore it before retrying this re-bake.")
        src_img = Path(src_job["source_image_path"])
        if not src_img.exists():
            raise ValueError("Source reference image is missing on disk; cannot retry.")

        new_id = uuid.uuid4().hex[:12]
        new_upload_dir = self.paths.uploads_dir / new_id
        new_upload_dir.mkdir(parents=True, exist_ok=True)
        new_src = new_upload_dir / src_img.name
        shutil.copy2(src_img, new_src)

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
            updated = self.db.release_job_lease(
                job_id,
                "CANCELLED",
                stage="Cancelled",
                stage_detail="Removed from queue before GPU execution.",
                completed_at=time.time(),
            ) or job
            self.db.append_job_event(job_id, "cancelled", "Cancelled before remote execution")
            self._broadcast_job(job_id)
            return updated

        if job["status"] in ("PREPARING_MODELS", "RUNNING"):
            target_sess = job.get("worker_session_name") or COLAB_SESSION_NAME
            try:
                cancel_cmd = (
                    "import subprocess, sys\n"
                    f"subprocess.run([sys.executable, '/content/openmesh/openmesh_worker/supervisor/job_runner.py', 'cancel', {job_id!r}], check=False)\n"
                )
                await self.cli.exec_python(target_sess, cancel_cmd, timeout=25.0)
            except Exception:
                pass
            updated = self.db.update_job(
                job_id,
                status="CANCELLED",
                stage="Cancelling...",
                stage_detail=f"Sent interrupt signal to remote ComfyUI worker ({target_sess}).",
                completed_at=time.time(),
            )
            self.db.append_job_event(
                job_id,
                "cancel_sent",
                f"Interrupt requested on remote ComfyUI worker ({target_sess})",
                level="WARN",
            )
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
        job_assets_dir = self.paths.assets_dir / job_id
        out_path = job_assets_dir / f"_export_{variant}_{cache_hash}.glb"
        if job_assets_dir.exists():
            for old in job_assets_dir.glob(f"_export_{variant}_*.glb"):
                if old != out_path:
                    old.unlink(missing_ok=True)
        if not out_path.exists():
            def _build_export() -> None:
                cur_in = base_path
                tmp_path = job_assets_dir / f"_tmp_{cache_hash}.glb"
                try:
                    if transform_cfg is not None:
                        apply_transform_to_glb(cur_in, tmp_path if look_cfg is not None else out_path, transform_cfg)
                        cur_in = tmp_path
                    if look_cfg is not None:
                        refine_glb_materials(cur_in, out_path, look_config_to_refine_options(look_cfg))
                finally:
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

    def _reprocess_cache(self, job: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]] | None:
        params = job.get("params") or {}
        source_id = referenced_cache_job_id(params)
        source = self.db.get_job(source_id) if source_id else job
        if not source or source["model"] != job["model"] or source["status"] != "COMPLETED":
            return None
        entry = self.intermediate_cache.get_stage4(source)
        expected = params.get("_source_cache_sha256")
        if entry and (not expected or not entry.get("sha256") or entry["sha256"] == expected):
            return source, entry
        return None

    def with_cache_availability(self, job: dict[str, Any]) -> dict[str, Any]:
        return {**job, "can_reprocess_from_cache": job["status"] == "COMPLETED" and self._reprocess_cache(job) is not None}

    def cache_cleanup_protected_ids(self) -> set[str]:
        active = self.db.get_inflight_jobs()
        sources = {referenced_cache_job_id(p) for p in self.db.pending_job_params()}
        syncing = {job_id for job_id, tasks in self._worker_sync_tasks.items() if tasks}
        return {j["id"] for j in active} | (sources - {None}) | syncing

    def broadcast_cache_cleanup(self, deleted_jobs: list[str]) -> None:
        removed = set(deleted_jobs)
        if removed:
            for job in self.db.list_jobs(limit=250):
                if job["id"] in removed or referenced_cache_job_id(job.get("params") or {}) in removed:
                    self.events.publish("job_updated", {"job": self.with_cache_availability(job)})

    def reprocess_job_from_cache(self, source_job_id: str, params: dict[str, Any]) -> dict[str, Any]:
        """Queue a zero-inference reprocess/re-bake job using cached intermediates from source_job_id."""
        src = self.db.get_job(source_job_id)
        if not src:
            raise KeyError(f"Source job not found: {source_job_id}")
        if src["status"] != "COMPLETED":
            raise ValueError("Source job must be completed before cache-backed reprocessing.")
        _validate_generation_profile({**(src.get("params") or {}), **params})
        cache = self._reprocess_cache(src)
        if not cache:
            raise ValueError("No usable Stage 4 cache is saved for this asset. Restore the source job's cache or select a version with a saved cache.")
        owner, entry = cache
        cached_params = owner.get("params") or {}
        if any(key in params and params[key] != cached_params.get(key) for key in INFERENCE_HASH_KEYS):
            raise ValueError("A cache re-bake uses the original sampling settings. Change remesh or bake settings to reuse this cache.")
        for v in params.values():
            if isinstance(v, str) and any(p in v.lower() for p in FORBIDDEN_QUANTIZED_PATTERNS):
                raise ValueError(f"Quantized model setting '{v}' is forbidden.")

        new_id = uuid.uuid4().hex[:12]
        merged_params = dict(src.get("params") or {})
        if "geometry_profile" in params:
            for key in ("remesh_sign_mode", "remesh_qef", "remesh_project_back", "remesh_smooth_iters", "remesh_fix_poles",
                        "decimate_mode", "crease_angle", "uv_segmenter", "uv_padding"):
                merged_params.pop(key, None)
            merged_params["_preset_modified"] = True
        merged_params.update(params)
        wf_mode = str(params.get("_workflow_mode") or "reprocess")
        if wf_mode not in ("reprocess", "direct3d_refine"):
            wf_mode = "reprocess"
        merged_params["_workflow_mode"] = wf_mode
        merged_params.pop("_source_cache_dir", None)
        merged_params.pop("_geometry_profile_override", None)
        merged_params["_source_cache_job_id"] = owner["id"]
        merged_params["_source_cache_sha256"] = entry.get("sha256")

        created = self.db.create_job(
            job_id=new_id,
            status="QUEUED",
            model=src["model"],
            bg_mode=src["bg_mode"],
            params=merged_params,
            source_filename=src["source_filename"],
            source_image_path=src["source_image_path"],
            cutout_image_path=src.get("cutout_image_path"),
            display_name=src.get("display_name"),
            collection_id=src.get("collection_id"),
            asset_group_id=src.get("asset_group_id") or source_job_id,
            parent_job_id=source_job_id,
        )
        self.db.update_job(
            new_id,
            approved_at=time.time(),
            stage="Queued (Cache Reprocess)",
            stage_detail=f"Using the Stage 4 cache from {owner['id']} on the assigned worker.",
        )
        self.db.append_job_event(
            new_id,
            "queued",
            f"Queued cache-backed reprocess from job {source_job_id}",
        )
        self._broadcast_job(new_id)
        self._queue_wakeup.set()
        return self.db.get_job(new_id) or created

    # --- Multi-Worker Queue Execution, Stage Checkpoint Sync & Issue #220 Re-Attachment ---
    async def _worker_loop(self, worker_id: str) -> None:
        while not self._stopping:
            try:
                if worker_id == "worker-1":
                    self._ensure_legacy_worker_mirror()
                w = self.db.get_worker(worker_id)
                if w["status"] in ("ACTIVE_IDLE", "ACTIVE_BUSY", "RECONNECTING"):
                    inflight = self.db.get_inflight_job_for_worker(worker_id)
                    if inflight:
                        await self._execute_or_resume_job(worker_id, inflight, is_resume=True)
                        continue
                    claimed = self.db.claim_next_queued_job_for_worker(
                        worker_id,
                        w["session_name"],
                        w.get("loaded_models") or [],
                    )
                    if claimed:
                        await self._execute_or_resume_job(worker_id, claimed, is_resume=False)
                        continue

                self._queue_wakeup.clear()
                try:
                    await asyncio.wait_for(self._queue_wakeup.wait(), timeout=2.0)
                except asyncio.TimeoutError:
                    pass
            except asyncio.CancelledError:
                break
            except Exception:
                await asyncio.sleep(2.0)

    def _spawn_checkpoint_sync(self, worker_id: str, session_name: str, job_id: str, ev: dict[str, Any]) -> None:
        settings = self.db.get_settings()
        if not settings.get("intermediate_sync_enabled", True):
            return
        stage = str(ev.get("stage") or "")
        remote_path = str(ev.get("remote_path") or "")
        filename = str(ev.get("filename") or "")
        if not stage or not remote_path or not filename:
            return

        async def _sync() -> None:
            local_path = self.intermediate_cache.stage_file_path(job_id, filename)
            t0 = time.monotonic()
            try:
                dl = await self.cli.download_file(session_name, remote_path, local_path, retries=3, timeout=600.0)
                job_now = self.db.get_job(job_id)
                if not job_now:
                    return
                entry = await asyncio.to_thread(
                    self.intermediate_cache.verify_and_register_checkpoint,
                    job_id,
                    stage,
                    local_path,
                    raw_bytes=int(ev.get("raw_bytes") or dl.size_bytes),
                    compressed_bytes=int(ev.get("compressed_bytes") or dl.size_bytes),
                    compression=str(ev.get("compression") or "zstd"),
                    sha256=ev.get("sha256"),
                    transfer_seconds=dl.elapsed_seconds,
                    model=job_now["model"],
                    params_hash=compute_params_hash(job_now["model"], job_now.get("params")),
                    worker_id=worker_id,
                )
                self.db.append_job_event(
                    job_id,
                    "checkpoint_synced",
                    f"Synced {stage} ({entry['compressed_bytes'] / 1_000_000:.2f} MB, ratio {entry['compression_ratio']}x at {entry['transfer_speed_mbps']:.1f} MB/s)",
                    payload=entry,
                )
                self._broadcast_job(job_id)
            except Exception as exc:
                self.db.append_job_event(
                    job_id,
                    "checkpoint_sync_warn",
                    f"Non-fatal sync warning for {stage} ({time.monotonic() - t0:.1f}s): {exc}",
                    level="WARN",
                )

        task = asyncio.create_task(_sync(), name=f"sync_ckpt_{job_id}_{stage}")
        bucket = self._worker_sync_tasks.setdefault(job_id, set())
        bucket.add(task)
        task.add_done_callback(bucket.discard)

    async def _await_job_checkpoint_syncs(self, job_id: str, timeout: float | None = None) -> None:
        tasks = list(self._worker_sync_tasks.get(job_id) or ())
        if tasks:
            await asyncio.wait(tasks, timeout=timeout)

    async def _restore_reprocess_cache(self, job: dict[str, Any], session_name: str, remote_dir: str) -> dict[str, str]:
        cache = self._reprocess_cache(job)
        if not cache:
            raise ValueError("The source Stage 4 cache is missing or incompatible. Restore it in Studio before retrying.")
        source, entry = cache
        path = Path(entry["local_path"])
        digest = await asyncio.to_thread(sha256_file, path)
        expected = (job.get("params") or {}).get("_source_cache_sha256") or entry.get("sha256")
        if expected and digest != expected:
            raise ValueError(f"The Stage 4 cache for {source['id']} failed its checksum. Restore a verified copy before retrying.")
        remote_path = f"{remote_dir}/{path.name}"
        reused = False
        if source.get("worker_session_name") == session_name:
            probe = (
                "from pathlib import Path\nimport hashlib, os\n"
                f"root = Path('/content/openmesh/jobs') / {source['id']!r}\n"
                f"dest = Path({remote_path!r})\n"
                f"for folder in ('checkpoints', 'cache'):\n"
                f"    for name in {STAGE4_FILENAMES!r}:\n"
                "        src = root / folder / name\n"
                f"        if src.is_file() and src.stat().st_size == {path.stat().st_size}:\n"
                "            with src.open('rb') as stream:\n"
                f"                if hashlib.file_digest(stream, 'sha256').hexdigest() != {digest!r}:\n"
                "                    continue\n"
                "            if src.suffix != dest.suffix:\n                continue\n"
                "            if dest.exists():\n                if not os.path.samefile(src, dest):\n                    continue\n"
                "            else:\n                os.link(src, dest)\n"
                "            print('__OM_CACHE_REUSED__'); break\n"
                "    else:\n        continue\n"
                "    break\n"
            )
            try:
                reused = "__OM_CACHE_REUSED__" in await self.cli.exec_python(session_name, probe, timeout=60.0)
            except ColabCLIError:
                pass
        if not reused:
            await self.cli.upload_file(session_name, path, remote_path, timeout=600.0)
        self.db.append_job_event(job["id"], "reprocess_cache_restored", f"Restored Stage 4 from {source['id']}", payload={
            "source_job_id": source["id"], "sha256": digest, "reused_on_worker": reused,
        })
        return {"filename": path.name, "sha256": digest}

    async def _execute_or_resume_job(self, worker_id: str, job: dict[str, Any], *, is_resume: bool) -> None:
        job_id = job["id"]
        if not is_resume:
            try:
                _validate_generation_profile(job.get("params") or {})
            except ValueError as exc:
                self.db.release_job_lease(
                    job_id, "FAILED", stage="Profile Unavailable",
                    error_code="PROFILE_UNAVAILABLE", error_message=str(exc), recovery_actions=[],
                )
                self.db.append_job_event(job_id, "profile_unavailable", str(exc), level="WARN")
                self._broadcast_job(job_id)
                return
        model_id: ModelId = job["model"]
        worker = self.db.get_worker(worker_id)
        session_name = worker["session_name"]
        is_reattach = is_resume or bool(job.get("remote_prompt_id"))
        t_job_start = (job.get("started_at") or time.time()) if is_reattach else time.time()

        try:
            await self._refresh_ccu_usage()
            self._check_budget_allows_work()
        except Exception as budget_exc:
            self.db.release_job_lease(
                job_id,
                "FAILED",
                stage="Budget Cap Reached",
                error_code="CCU_BUDGET_CAP",
                error_message=str(budget_exc),
                recovery_actions=[{"action": "retry", "label": "Re-queue After Increasing Budget"}],
            )
            self._sync_aggregate_runtime()
            self._broadcast_job(job_id)
            return

        self.db.update_worker(
            worker_id,
            status="ACTIVE_BUSY",
            active_job_id=job_id,
            idle_deadline_at=None,
            last_active_at=time.time(),
            status_detail=f"{'Re-attaching to' if is_resume else 'Running'} {model_id.upper()} job {job_id}...",
        )
        self._adaptive_idle_since[worker_id] = None
        self._sync_aggregate_runtime()
        self._broadcast_snapshot()

        remote_job_dir = f"/content/openmesh/jobs/{job_id}"
        remote_cutout = f"{remote_job_dir}/cutout.png"
        remote_spec = f"{remote_job_dir}/spec.json"
        remote_ckpt_dir = f"{remote_job_dir}/checkpoints"
        resume_stage: str | None = job.get("resume_stage")
        workflow_mode = str((job.get("params") or {}).get("_workflow_mode") or "generate")
        uses_source_cache = workflow_mode in ("reprocess", "direct3d_refine")

        try:
            if not is_resume:
                prompt_id = str(uuid.uuid4())
                if uses_source_cache:
                    stage = "Restoring Source Stage 4 Cache"
                    detail = f"Preparing cached mesh and materials on {worker_id} ({session_name})..."
                elif resume_stage:
                    stage = "Resuming From Local Checkpoint"
                    detail = f"Preparing {resume_stage} checkpoint on {worker_id} ({session_name})..."
                else:
                    stage = "Uploading Approved Cutout"
                    detail = f"Transferring RGBA cutout to {worker_id} ({session_name})..."
                self.db.update_job(
                    job_id,
                    status="PREPARING_MODELS",
                    started_at=t_job_start,
                    remote_prompt_id=prompt_id,
                    assigned_worker_id=worker_id,
                    worker_session_name=session_name,
                    stage=stage,
                    stage_detail=detail,
                )
                self._broadcast_job(job_id)

                await self.cli.exec_python(
                    session_name,
                    (
                        "import pathlib; "
                        f"pathlib.Path({remote_job_dir!r}).mkdir(parents=True, exist_ok=True); "
                        f"pathlib.Path({remote_ckpt_dir!r}).mkdir(parents=True, exist_ok=True)\n"
                    ),
                    timeout=30.0,
                )

                # If resuming from a local stage checkpoint, upload it to the target worker first
                ckpt_upload_overhead_s = 0.0
                source_cache = None
                if uses_source_cache:
                    source_cache = await self._restore_reprocess_cache(job, session_name, remote_ckpt_dir)
                elif resume_stage:
                    ckpt_entry = self.intermediate_cache.get_best_resumable_stage(job, preferred_stage=resume_stage)
                    if ckpt_entry and Path(ckpt_entry["local_path"]).exists():
                        local_cp = Path(ckpt_entry["local_path"])
                        remote_cp = f"{remote_ckpt_dir}/{local_cp.name}"
                        up_cp = await self.cli.upload_file(session_name, local_cp, remote_cp, timeout=600.0)
                        ckpt_upload_overhead_s = round(up_cp.elapsed_seconds, 3)
                        self.db.append_job_event(
                            job_id,
                            "checkpoint_uploaded_for_resume",
                            f"Uploaded {resume_stage} checkpoint ({up_cp.size_bytes / 1_000_000:.2f} MB in {up_cp.elapsed_seconds:.2f}s at {up_cp.speed_mbps:.1f} MB/s) to {worker_id}",
                            payload={
                                "stage": resume_stage,
                                "worker_id": worker_id,
                                "size_bytes": up_cp.size_bytes,
                                "elapsed_seconds": ckpt_upload_overhead_s,
                                "speed_mbps": round(up_cp.speed_mbps, 2),
                            },
                        )
                    else:
                        raise ValueError(f"The local {resume_stage} checkpoint is unavailable. Restore the checkpoint before resuming.")

                extra_remote_views: dict[str, str] = {}

                if workflow_mode != "reprocess" and resume_stage != "stage4_intermediates":
                    up_metrics = await self.cli.upload_file(
                        session_name, Path(job["cutout_image_path"]), remote_cutout, timeout=120.0
                    )
                    self.db.append_job_event(
                        job_id,
                        "cutout_uploaded",
                        f"Uploaded cutout to {worker_id} ({up_metrics.size_bytes / 1024:.1f} KB at {up_metrics.speed_mbps:.2f} MB/s)",
                    )
                    excluded_mv = set((job.get("params") or {}).get("_multiview_excluded") or [])
                    for view_key, local_v_str in ((job.get("params") or {}).get("_multiview_paths") or {}).items():
                        if view_key in excluded_mv:
                            continue
                        local_vp = Path(local_v_str)
                        if local_vp.exists():
                            remote_vp = f"{remote_job_dir}/cutout_{view_key}.png"
                            await self.cli.upload_file(session_name, local_vp, remote_vp, timeout=120.0)
                            extra_remote_views[view_key] = remote_vp

                if workflow_mode == "reprocess" or resume_stage == "stage4_intermediates":
                    ckpt_specs = []
                else:
                    ckpt_list = checkpoints_for_model(
                        model_id,
                        include_direct3d_refine=(workflow_mode == "direct3d_refine"),
                    )
                    ckpt_specs = [dataclasses.asdict(c) for c in ckpt_list]
                s = self.db.get_settings()

                # If local mirror is explicitly faster than HF direct, upload locally mirrored weights first
                if (
                    workflow_mode != "reprocess"
                    and resume_stage != "stage4_intermediates"
                    and s.get("preferred_restore_method") == "local_upload"
                    and s.get("local_mirror_enabled")
                ):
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
                            await self.cli.upload_file(session_name, local_c, remote_c, timeout=1800.0)

                spec_payload = {
                    "job_id": job_id,
                    "prompt_id": prompt_id,
                    "model": model_id,
                    "params": job["params"],
                    "checkpoints": ckpt_specs,
                    "hf_token": self.hf.get_saved_token() if ckpt_specs else None,
                    "remote_cutout_path": remote_cutout,
                    "extra_view_paths": extra_remote_views,
                    "workflow_mode": workflow_mode,
                    "source_cache_dir": remote_ckpt_dir if uses_source_cache else None,
                    "source_cache": source_cache,
                    "checkpoint_dir": remote_ckpt_dir,
                    "checkpoint_compression": str(s.get("intermediate_compression") or "zstd"),
                    "resume_from_stage": resume_stage,
                }
                with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tf:
                    json.dump(spec_payload, tf)
                    tmp_spec_path = Path(tf.name)
                try:
                    supervisor = "/content/openmesh/openmesh_worker/supervisor"
                    for local_file, remote_file in (
                        (tmp_spec_path, remote_spec),
                        (self.worker_payload_dir / "job_runner.py", f"{supervisor}/job_runner.py"),
                        (self.worker_payload_dir / "workflow_builder.py", f"{supervisor}/workflow_builder.py"),
                    ):
                        for attempt in range(3):
                            try:
                                await self.cli.upload_file(session_name, local_file, remote_file, timeout=30.0)
                                break
                            except ColabCLIError:
                                # The VM can receive the file while the CLI loses its transfer acknowledgement.
                                digest = sha256_file(local_file)
                                probe = (
                                    "import hashlib, pathlib\n"
                                    f"p = pathlib.Path({remote_file!r})\n"
                                    f"if p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest() == {digest!r}:\n"
                                    "    print('__OM_CONTROL_FILE_VERIFIED__')\n"
                                )
                                try:
                                    result = await self.cli.exec_python(session_name, probe, timeout=30.0)
                                except ColabCLIError:
                                    result = ""
                                if "__OM_CONTROL_FILE_VERIFIED__" in result:
                                    break
                                if attempt == 2:
                                    raise
                                name = Path(remote_file).name
                                self.db.append_job_event(job_id, "control_upload_retry", f"Retrying transfer of {name} before submitting the workflow.", level="WARN")
                                await asyncio.sleep(2.0)
                finally:
                    tmp_spec_path.unlink(missing_ok=True)

                start_cmd = (
                    "import subprocess, sys\n"
                    f"r = subprocess.run([sys.executable, '/content/openmesh/openmesh_worker/supervisor/job_runner.py', 'start', {remote_spec!r}], text=True, capture_output=True, check=True)\n"
                    "print(r.stdout)\n"
                )
                start_out = await self.cli.exec_python(session_name, start_cmd, timeout=30.0)
                for line in start_out.splitlines():
                    if "__OM_RUNNER__:" in line:
                        try:
                            runner_info = json.loads(line.split("__OM_RUNNER__:", 1)[1])
                            parsed_pid = _canonical_uuid(runner_info.get("prompt_id"))
                            if parsed_pid:
                                prompt_id = parsed_pid
                        except Exception:
                            pass
                self.db.update_job(
                    job_id,
                    status="RUNNING",
                    remote_prompt_id=prompt_id,
                    stage=f"Running on {worker_id}" + (f" (resumed {resume_stage})" if resume_stage else ""),
                )
                self._broadcast_job(job_id)

            # Stream JSONL event journal with automatic Issue #220 connection-drop re-attachment
            completion_ev = await self._tail_job_with_reconnect(worker_id, session_name, job_id)
            await self._await_job_checkpoint_syncs(job_id)

            if completion_ev["type"] == "job_cancelled":
                self.db.release_job_lease(
                    job_id,
                    "CANCELLED",
                    stage="Cancelled",
                    stage_detail=completion_ev.get("message", "Job cancelled."),
                    completed_at=time.time(),
                )
                self._broadcast_job(job_id)
                return

            if completion_ev["type"] == "job_failed":
                is_oom = bool(completion_ev.get("is_oom"))
                err_msg = completion_ev.get("error") or completion_ev.get("message") or "Remote inference failed"
                cur_j = self.db.get_job(job_id) or job
                best_cp = self.intermediate_cache.get_best_resumable_stage(cur_j)
                recovery = (
                    [
                        {"action": "edit_settings", "label": "Adjust Resolution / Token Budget in Advanced Settings"},
                        {"action": "retry", "label": "Retry Job"},
                    ]
                    if is_oom
                    else [{"action": "retry", "label": "Retry Job"}]
                )
                if best_cp:
                    recovery.insert(0, {"action": "resume", "label": f"Resume from {best_cp['stage']}"})
                self.db.release_job_lease(
                    job_id,
                    "FAILED_OOM" if is_oom else "FAILED",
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
                stage_detail=f"Retrieving {expected_glb_size / 1_000_000:.2f} MB GLB from {worker_id}...",
                transfer_bytes_done=0,
                transfer_bytes_total=expected_glb_size,
            )
            self._broadcast_job(job_id)

            asset_dir = self.paths.assets_dir / job_id
            asset_dir.mkdir(parents=True, exist_ok=True)
            local_master_glb = asset_dir / "master.glb"
            dl_metrics = await self.cli.download_file(
                session_name, remote_glb, local_master_glb, retries=3, timeout=900.0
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

            mesh_metrics = None
            try:
                mesh_metrics = await asyncio.to_thread(compute_mesh_quality_metrics, local_master_glb)
            except Exception as exc:
                self.db.append_job_event(job_id, "mesh_audit_unavailable", f"Could not inspect worker mesh topology: {exc}", level="WARN")

            req_alpha = str((job.get("params") or {}).get("alpha_mode") or "AUTO").upper()
            transparency_report: dict[str, Any] | None = None
            if req_alpha != "OPAQUE":
                t_mode_map = {"AUTO": "auto", "MASK": "mask", "BLEND": "blend"}
                t_mode = t_mode_map.get(req_alpha, "auto")
                with tempfile.TemporaryDirectory(dir=asset_dir, prefix=".alpha-") as temp_dir:
                    candidate = Path(temp_dir) / "master.glb"
                    t_rep = await asyncio.to_thread(
                        repair_glb_transparency_file, local_master_glb, candidate, transparency_mode=t_mode,
                    )
                    transparency_report = {k: v for k, v in t_rep.items() if k != "glb_report"}
                    candidate_report = await asyncio.to_thread(validate_glb_file, candidate, require_textures=True)
                    issue = None
                    if candidate_report.face_count != glb_report.face_count:
                        issue = "changed the triangle count"
                    elif t_rep.get("materials_separated"):
                        if mesh_metrics is None:
                            issue = "could not be checked against the original topology"
                        else:
                            try:
                                candidate_topology = await asyncio.to_thread(
                                    compute_mesh_quality_metrics, candidate, include_uv=False,
                                )
                                transparency_report["candidate_topology"] = candidate_topology
                                issue = topology_regression(mesh_metrics, candidate_topology)
                            except Exception:
                                issue = "could not be checked against the original topology"
                    if issue:
                        transparency_report["rejection_reason"] = issue
                        self.db.append_job_event(job_id, "alpha_repair_rejected", f"Kept the worker GLB because alpha separation {issue}.", level="WARN")
                    elif candidate_report.sha256 != glb_report.sha256:
                        # Keep the exact verified download when alpha preparation changes the GLB.
                        original = asset_dir / f"worker-{glb_report.sha256}.glb"
                        if not original.exists():
                            preserved = Path(temp_dir) / "original.glb"
                            await asyncio.to_thread(shutil.copyfile, local_master_glb, preserved)
                            preserved.replace(original)
                        transparency_report["worker_original"] = original.name
                        candidate.replace(local_master_glb)
                        glb_report = candidate_report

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
            quality_audit = build_quality_audit(
                requested_params=job["params"],
                worker_telemetry=worker_telemetry,
                glb_report=glb_report,
                mesh_metrics=mesh_metrics,
            )
            total_elapsed = round(time.time() - t_job_start, 2)
            cur_job_metrics = dict((self.db.get_job(job_id) or {}).get("metrics") or {})
            cur_job_metrics.update({
                "total_elapsed_seconds": total_elapsed,
                "glb_download_mbps": round(dl_metrics.speed_mbps, 2),
                "glb_report": glb_report.to_dict(),
                "executed_on_worker": worker_id,
                **({"resumed_from_stage": resume_stage} if resume_stage else {}),
                **({"transparency_report": transparency_report} if transparency_report is not None else {}),
            })

            w_now = self.db.get_worker(worker_id)
            loaded_models = list(set((w_now.get("loaded_models") or []) + [model_id]))
            self.db.update_worker(worker_id, loaded_models=loaded_models, active_job_id=None)
            self._ran_job_since_connect = True
            self._worker_ran_job[worker_id] = True

            self.db.update_job(
                job_id,
                status="COMPLETED",
                master_glb_path=str(local_master_glb),
                stage="Completed",
                stage_detail=(
                    f"{glb_report.face_count:,} faces • {glb_report.max_texture_width}px PBR "
                    f"({', '.join(glb_report.pbr_maps)}) • {total_elapsed:.1f}s ({worker_id})"
                ),
                quality_report=quality_audit,
                metrics=cur_job_metrics,
                completed_at=time.time(),
            )
            self.db.append_job_event(
                job_id,
                "completed",
                f"Verified GLB on {worker_id} ({glb_report.face_count:,} faces, {glb_report.file_size_bytes / 1_000_000:.2f} MB)",
                payload=quality_audit,
            )
            self._broadcast_job(job_id)

            # Overlap optional local refinement/export with the next GPU job!
            self._schedule_auto_postprocess(job_id)

            # Enforce configured intermediate cache retention/budget in background
            s_cur = self.db.get_settings()
            cleanup = await asyncio.to_thread(
                self.intermediate_cache.cleanup_cache,
                mode="expired",
                retention_days=int(s_cur.get("intermediate_retention_days", 14)),
                max_cache_gb=float(s_cur.get("intermediate_max_cache_gb", 20.0)),
                active_job_ids=self.cache_cleanup_protected_ids(),
            )
            self.broadcast_cache_cleanup(cleanup["deleted_jobs"])

        except Exception as exc:
            await self._await_job_checkpoint_syncs(job_id, timeout=10.0)
            cur_j = self.db.get_job(job_id) or job
            best_cp = None if uses_source_cache else self.intermediate_cache.get_best_resumable_stage(cur_j)
            cur_metrics = dict(cur_j.get("metrics") or {})
            auto_resumes = int(cur_metrics.get("auto_resume_count") or 0)
            other_healthy = any(
                w["worker_id"] != worker_id and w["status"] in ("ACTIVE_IDLE", "ACTIVE_BUSY") and w["worker_health"] == "HEALTHY"
                for w in self.db.list_workers()
            )
            err_low = str(exc).lower()
            worker_lost = ("terminated externally" in err_low) or ("lost connection" in err_low)
            if best_cp and worker_lost and other_healthy and auto_resumes < 1:
                cur_metrics["auto_resume_count"] = auto_resumes + 1
                self.db.release_job_lease(
                    job_id,
                    "QUEUED",
                    resume_stage=best_cp["stage"],
                    stage="Queued (Auto-Resume)",
                    stage_detail=f"{worker_id} lost; re-queued to resume from {best_cp['stage']} on another worker.",
                    metrics=cur_metrics,
                    remote_prompt_id=None,
                    last_event_seq=0,
                )
                self.db.append_job_event(
                    job_id,
                    "checkpoint_auto_requeued",
                    f"Auto-requeued after {worker_id} failure to resume from {best_cp['stage']}.",
                    level="WARN",
                )
                self._broadcast_job(job_id)
                self._queue_wakeup.set()
            else:
                rec = [{"action": "retry", "label": "Retry Job"}]
                if best_cp:
                    rec.insert(0, {"action": "resume", "label": f"Resume from {best_cp['stage']}"})
                self.db.release_job_lease(
                    job_id,
                    "FAILED",
                    stage="Failed",
                    error_code="PIPELINE_ERROR",
                    error_message=str(exc),
                    recovery_actions=rec,
                    completed_at=time.time(),
                )
                self.db.append_job_event(job_id, "failed", str(exc), level="ERROR")
                self._broadcast_job(job_id)

        finally:
            await self._transition_after_job(worker_id)

    async def _tail_job_with_reconnect(self, worker_id: str, session_name: str, job_id: str) -> dict[str, Any]:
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
                async for line in self.cli.stream_exec_python(session_name, tail_code):
                    if reconnect_attempts > 0:
                        reconnect_attempts = 0
                        self.db.update_worker(
                            worker_id,
                            status="ACTIVE_BUSY",
                            worker_health="HEALTHY",
                            status_detail=f"Re-attached to active job {job_id}.",
                        )
                        self._sync_aggregate_runtime()
                        self._broadcast_snapshot()

                    if "__OM_KEEPALIVE__:" in line:
                        self._worker_health_failures[worker_id] = 0
                        if worker_id == "worker-1":
                            self._consecutive_health_failures = 0
                        self.db.update_worker(worker_id, last_heartbeat_at=time.time(), worker_health="HEALTHY")
                        continue
                    if "__OM_EVENT__:" not in line:
                        continue

                    ev = json.loads(line.split("__OM_EVENT__:", 1)[1])
                    seq = int(ev.get("seq", last_seq))
                    if seq > last_seq:
                        last_seq = seq
                        self._apply_worker_event(worker_id, session_name, job_id, ev)

                    if ev.get("type") in ("job_completed", "job_failed", "job_cancelled"):
                        return ev

                raise ColabCLIError("colab exec event stream closed before terminal job event")

            except ColabCLIError as exc:
                reconnect_attempts += 1
                self.db.update_worker(
                    worker_id,
                    status="RECONNECTING",
                    worker_health="DEGRADED",
                    status_detail=(
                        f"Transient CLI stream drop (attempt {reconnect_attempts}/{max_reconnects}); "
                        f"re-attaching to {session_name} from event #{last_seq}..."
                    ),
                )
                self._sync_aggregate_runtime()
                self.db.append_job_event(
                    job_id,
                    "cli_reconnecting",
                    f"CLI stream interrupted on {worker_id} ({exc}); re-attaching from seq={last_seq} without duplicating job",
                    level="WARN",
                )
                self._broadcast_snapshot()
                self._broadcast_job(job_id)

                if reconnect_attempts > max_reconnects:
                    raise RuntimeError(
                        f"Lost connection to {worker_id} ({session_name}) after {max_reconnects} reconnect attempts: {exc}"
                    ) from exc

                await asyncio.sleep(min(2.0 * reconnect_attempts, 12.0))
                still_alive = await self.cli.has_session(session_name)
                if not still_alive:
                    self.db.update_worker(
                        worker_id,
                        status="DISCONNECTED",
                        worker_health="OFFLINE",
                        active_job_id=None,
                        status_detail=f"Remote Colab session '{session_name}' terminated unexpectedly.",
                    )
                    self._sync_aggregate_runtime()
                    self._broadcast_snapshot()
                    raise RuntimeError(f"Remote Colab runtime '{session_name}' was terminated externally during inference.")

    def _apply_worker_event(self, worker_id: str, session_name: str, job_id: str, ev: dict[str, Any]) -> None:
        ev_type = ev.get("type", "info")
        seq = int(ev.get("seq", 0))
        msg = ev.get("message", "")

        if ev_type == "telemetry":
            hw = ev.get("hardware") or {}
            self._worker_health_failures[worker_id] = 0
            if worker_id == "worker-1":
                self._consecutive_health_failures = 0
            w_cur = self.db.get_worker(worker_id)
            self.db.update_worker(
                worker_id,
                gpu_name_reported=hw.get("gpu_name") or w_cur.get("gpu_name_reported"),
                gpu_util_pct=hw.get("gpu_util_pct"),
                vram_used_mb=hw.get("vram_used_mb"),
                vram_total_mb=hw.get("vram_total_mb"),
                ram_used_mb=hw.get("ram_used_mb"),
                ram_total_mb=hw.get("ram_total_mb"),
                last_heartbeat_at=time.time(),
                worker_health="HEALTHY",
            )
            self._sync_aggregate_runtime()
            self.db.update_job(job_id, last_event_seq=seq)
            self._broadcast_snapshot()
            return

        if ev_type == "stage_checkpoint_ready":
            self._spawn_checkpoint_sync(worker_id, session_name, job_id, ev)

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

    async def _transition_after_job(self, worker_id: str = "worker-1") -> None:
        await self._refresh_ccu_usage()
        now = time.time()
        s = self.db.get_settings()
        w = self.db.get_worker(worker_id)

        if w["status"] in ("DISCONNECTED", "DISCONNECTING"):
            self._sync_aggregate_runtime()
            return

        queued_cnt = self.db.count_queued_jobs()
        total_remaining = self.db.count_queued_or_inflight()

        idle_deadline = None if s["keep_gpu_warm"] else (now + int(s["idle_timeout_seconds"]))
        self.db.update_worker(
            worker_id,
            status="ACTIVE_IDLE",
            active_job_id=None,
            last_active_at=now,
            idle_deadline_at=None if queued_cnt > 0 else idle_deadline,
            status_detail="GPU warm and ready for next generation." if queued_cnt == 0 else "Claiming next queued job...",
        )
        if queued_cnt == 0:
            self._adaptive_idle_since[worker_id] = now

        if total_remaining == 0 and s.get("disconnect_on_queue_complete") and self._ran_job_since_connect:
            await self.disconnect_all_workers(reason="Queue completed (auto-disconnect enabled)", only_if_drained=True)
            return

        self._sync_aggregate_runtime()
        self._broadcast_snapshot()
        if queued_cnt > 0:
            self._queue_wakeup.set()

    # --- Backend Idle Watchdog, Adaptive Scaler & Independent Per-Worker Health Loop ---
    async def _watchdog_and_health_loop(self) -> None:
        last_health_poll: dict[str, float] = {wid: 0.0 for wid in WORKER_IDS}
        while not self._stopping:
            try:
                await asyncio.sleep(5.0)
                self._ensure_legacy_worker_mirror()
                workers = self.db.list_workers()
                active_workers = [w for w in workers if w["status"] in ACTIVE_WORKER_STATUSES]

                if not active_workers:
                    continue

                budget = await self._refresh_ccu_usage()

                # Strict budget protection: ONLY enforced when an optional strict cap or agent verification budget is active.
                if budget["strict_cap_enabled"] and budget["cap"] is not None and budget["remaining"] is not None:
                    reserve = self._effective_shutdown_reserve(float(budget["cap"]))
                    if float(budget["remaining"]) <= reserve:
                        all_idle = all(w["status"] == "ACTIVE_IDLE" for w in active_workers)
                        if all_idle or float(budget["remaining"]) <= (reserve * 0.6):
                            for inf in self.db.get_inflight_jobs():
                                await self.cancel_job(inf["id"])
                            prefix = (
                                "Auto-disconnected to enforce agent verification"
                                if budget["mode"] == "agent_verification"
                                else "Auto-disconnected to protect optional strict"
                            )
                            await self.disconnect_all_workers(
                                reason=f"{prefix} {float(budget['cap']):.1f} CU cap"
                            )
                            continue

                s = self.db.get_settings()
                now = time.time()
                queued_cnt = self.db.count_queued_jobs()
                total_remaining = self.db.count_queued_or_inflight()

                # Adaptive mode scale-up & scale-down
                if s.get("execution_mode") == "adaptive":
                    target_w = max(1, min(MAX_WORKERS, int(s.get("target_workers") or 2)))
                    if queued_cnt >= 2 and len(active_workers) < target_w:
                        for wid in WORKER_IDS[:target_w]:
                            w_cand = self.db.get_worker(wid)
                            if w_cand["status"] in ACTIVE_WORKER_STATUSES:
                                continue
                            cooldown = w_cand.get("allocation_cooldown_until")
                            if cooldown and now < float(cooldown):
                                continue
                            try:
                                self._check_budget_allows_work()
                                await self.connect_worker(wid, s.get("preferred_gpu"), graceful_on_limit=True)
                            except Exception:
                                pass
                            break
                    elif total_remaining == 0 and len(active_workers) > 1:
                        for wid in reversed(WORKER_IDS[1:]):
                            w_sec = self.db.get_worker(wid)
                            if w_sec["status"] == "ACTIVE_IDLE":
                                since = self._adaptive_idle_since.get(wid)
                                if since is None:
                                    self._adaptive_idle_since[wid] = now
                                elif (now - since) >= DEFAULT_ADAPTIVE_SCALE_DOWN_SECONDS:
                                    await self.disconnect_worker(wid, reason="Adaptive scale-down (queue drained)", only_if_drained=True)

                # Per-worker idle timeout & independent health probes
                for w in self.db.list_workers():
                    wid = w["worker_id"]
                    if w["status"] != "ACTIVE_IDLE":
                        continue
                    if total_remaining == 0:
                        deadline = w.get("idle_deadline_at")
                        if not s["keep_gpu_warm"] and deadline is not None and now >= float(deadline):
                            await self.disconnect_worker(
                                wid,
                                only_if_drained=True,
                                reason=f"Auto-disconnected after {int(s['idle_timeout_seconds']) // 60}m idle timeout",
                            )
                            continue
                    if now - last_health_poll.get(wid, 0.0) >= 25.0:
                        last_health_poll[wid] = now
                        await self._poll_remote_worker_health(wid)

                self._sync_aggregate_runtime()
                self._broadcast_snapshot()
            except asyncio.CancelledError:
                break
            except Exception:
                pass

    async def _poll_remote_worker_health(self, worker_id: str = "worker-1") -> None:
        if worker_id in self._worker_stops:
            return
        self._ensure_legacy_worker_mirror()
        w = self.db.get_worker(worker_id)
        sess = w["session_name"]
        try:
            alive = await self.cli.has_session(sess)
            current = self.db.get_worker(worker_id)
            if worker_id in self._worker_stops or any(
                current[key] != w[key] for key in ("session_name", "status", "connected_at", "active_job_id")
            ):
                return
            if not alive:
                self._worker_health_failures[worker_id] = 0
                if worker_id == "worker-1":
                    self._consecutive_health_failures = 0
                self.db.update_worker(
                    worker_id,
                    status="DISCONNECTED",
                    worker_health="OFFLINE",
                    active_job_id=None,
                    idle_deadline_at=None,
                    status_detail="Colab session ended remotely.",
                    last_error=None,
                )
                remaining_active = [
                    x for x in self.db.list_workers()
                    if x["status"] in ACTIVE_WORKER_STATUSES or x["status"] == "DISCONNECTING"
                ]
                if not remaining_active:
                    self._finalize_session_cu()
                self._sync_aggregate_runtime()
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
            out = await self.cli.exec_python(sess, cmd, timeout=25.0)
            if worker_id in self._worker_stops or self.db.get_worker(worker_id)["status"] == "DISCONNECTED":
                return
            payload: dict[str, Any] | None = None
            stderr_lines: list[str] = []
            for line in out.splitlines():
                if "__OM_RUNNER__:" in line:
                    payload = json.loads(line.split("__OM_RUNNER__:", 1)[1])
                elif "__OM_HEALTH_STDERR__:" in line:
                    stderr_lines.append(line.split("__OM_HEALTH_STDERR__:", 1)[1].strip())

            if payload is None:
                reason = "; ".join(stderr_lines) if stderr_lines else "Missing health payload from remote worker"
                self._record_health_failure(reason, worker_id=worker_id)
                return

            hw = payload.get("hardware") or {}
            comfy_healthy = bool(payload.get("comfy_healthy"))
            w_updates: dict[str, Any] = {
                "gpu_name_reported": hw.get("gpu_name") or w.get("gpu_name_reported"),
                "gpu_util_pct": hw.get("gpu_util_pct"),
                "vram_used_mb": hw.get("vram_used_mb"),
                "vram_total_mb": hw.get("vram_total_mb"),
                "ram_used_mb": hw.get("ram_used_mb"),
                "ram_total_mb": hw.get("ram_total_mb"),
                "last_heartbeat_at": time.time(),
            }
            if comfy_healthy:
                self._worker_health_failures[worker_id] = 0
                if worker_id == "worker-1":
                    self._consecutive_health_failures = 0
                w_updates["worker_health"] = "HEALTHY"
                self.db.update_worker(worker_id, **w_updates)
                self._sync_aggregate_runtime()
            else:
                reason = payload.get("comfy_error") or ("; ".join(stderr_lines) if stderr_lines else "ComfyUI /system_stats did not respond")
                self._record_health_failure(reason, extra_updates=w_updates, worker_id=worker_id)
        except Exception as exc:
            self._record_health_failure(str(exc) or type(exc).__name__, worker_id=worker_id)

    def _record_health_failure(
        self,
        reason: str,
        *,
        extra_updates: dict[str, Any] | None = None,
        worker_id: str = "worker-1",
    ) -> None:
        if worker_id in self._worker_stops:
            return
        if worker_id == "worker-1":
            # Keep backward compatibility with tests that reset mgr._consecutive_health_failures = 0 directly
            if self._consecutive_health_failures == 0 and self._worker_health_failures[worker_id] > 0:
                self._worker_health_failures[worker_id] = 0
            self._consecutive_health_failures += 1
            self._worker_health_failures[worker_id] = self._consecutive_health_failures
        else:
            self._worker_health_failures[worker_id] = self._worker_health_failures.get(worker_id, 0) + 1

        failures = self._worker_health_failures[worker_id]
        updates: dict[str, Any] = dict(extra_updates or {})
        if failures >= 2:
            updates["worker_health"] = "DEGRADED"
            updates["status_detail"] = f"Worker health degraded: {reason}"
        if updates:
            self.db.update_worker(worker_id, **updates)
            self._sync_aggregate_runtime()
