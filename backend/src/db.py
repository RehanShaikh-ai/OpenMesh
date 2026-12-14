from __future__ import annotations

import json
import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from src.config import DEFAULT_CCU_BUDGET_CAP, DEFAULT_GPU_TYPE, COLAB_SESSION_NAME


class StudioDB:
    """Thread-safe SQLite WAL single source of truth for runtime state, settings, CCU budget, and FIFO jobs."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self._lock = threading.RLock()
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            conn = sqlite3.connect(str(self.db_path), timeout=30.0, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute("PRAGMA foreign_keys=ON;")
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def _init_schema(self) -> None:
        now = time.time()
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS settings (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    idle_timeout_seconds INTEGER NOT NULL DEFAULT 900,
                    keep_gpu_warm INTEGER NOT NULL DEFAULT 0,
                    disconnect_on_queue_complete INTEGER NOT NULL DEFAULT 0,
                    local_mirror_enabled INTEGER NOT NULL DEFAULT 0,
                    preferred_gpu TEXT NOT NULL DEFAULT 'L4',
                    ccu_budget_cap REAL NOT NULL DEFAULT 10.0,
                    ccu_consumed_tracked REAL NOT NULL DEFAULT 0.0,
                    ccu_baseline_balance REAL,
                    measured_upload_mbps REAL,
                    measured_hf_download_mbps REAL,
                    preferred_restore_method TEXT,
                    updated_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS runtime_state (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    status TEXT NOT NULL DEFAULT 'DISCONNECTED',
                    session_name TEXT NOT NULL DEFAULT 'openmesh',
                    gpu_type TEXT NOT NULL DEFAULT 'L4',
                    gpu_name_reported TEXT,
                    vram_used_mb INTEGER,
                    vram_total_mb INTEGER,
                    gpu_util_pct INTEGER,
                    ram_used_mb INTEGER,
                    ram_total_mb INTEGER,
                    worker_health TEXT NOT NULL DEFAULT 'OFFLINE',
                    loaded_models_json TEXT NOT NULL DEFAULT '[]',
                    active_job_id TEXT,
                    connected_at REAL,
                    last_active_at REAL,
                    idle_deadline_at REAL,
                    last_heartbeat_at REAL,
                    ccu_balance REAL,
                    ccu_burn_rate_per_hour REAL,
                    status_detail TEXT,
                    last_error TEXT,
                    updated_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY,
                    queue_position INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    model TEXT NOT NULL,
                    bg_mode TEXT NOT NULL DEFAULT 'auto',
                    cutout_reason TEXT,
                    params_json TEXT NOT NULL,
                    source_filename TEXT NOT NULL,
                    source_image_path TEXT NOT NULL,
                    cutout_image_path TEXT,
                    master_glb_path TEXT,
                    derivatives_json TEXT NOT NULL DEFAULT '{}',
                    stage TEXT NOT NULL DEFAULT 'Uploaded',
                    stage_detail TEXT,
                    sampler_step INTEGER,
                    sampler_total_steps INTEGER,
                    transfer_bytes_done INTEGER,
                    transfer_bytes_total INTEGER,
                    transfer_speed_mbps REAL,
                    cache_status TEXT,
                    remote_prompt_id TEXT,
                    last_event_seq INTEGER NOT NULL DEFAULT 0,
                    quality_report_json TEXT,
                    metrics_json TEXT NOT NULL DEFAULT '{}',
                    error_code TEXT,
                    error_message TEXT,
                    recovery_actions_json TEXT NOT NULL DEFAULT '[]',
                    created_at REAL NOT NULL,
                    approved_at REAL,
                    started_at REAL,
                    completed_at REAL,
                    updated_at REAL NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_jobs_status_pos ON jobs (status, queue_position);
                CREATE INDEX IF NOT EXISTS idx_jobs_remote_prompt_id ON jobs (remote_prompt_id);

                CREATE TABLE IF NOT EXISTS job_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    job_id TEXT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
                    seq INTEGER,
                    level TEXT NOT NULL DEFAULT 'INFO',
                    event_type TEXT NOT NULL,
                    message TEXT NOT NULL,
                    payload_json TEXT,
                    created_at REAL NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_job_events_job_id ON job_events (job_id, id);

                CREATE TABLE IF NOT EXISTS look_presets (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    description TEXT NOT NULL DEFAULT '',
                    config_json TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS job_looks (
                    job_id TEXT PRIMARY KEY REFERENCES jobs(id) ON DELETE CASCADE,
                    preset_id TEXT,
                    config_json TEXT NOT NULL,
                    updated_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS job_transforms (
                    job_id TEXT PRIMARY KEY REFERENCES jobs(id) ON DELETE CASCADE,
                    config_json TEXT NOT NULL,
                    updated_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS generation_presets (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    description TEXT NOT NULL DEFAULT '',
                    compatible_models_json TEXT NOT NULL DEFAULT '["pixal3d","pixal3d_multiview","trellis2"]',
                    params_json TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS collections (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    color TEXT NOT NULL DEFAULT '#64748b',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );
                """
            )
            existing_jobs_cols = {
                r["name"] for r in conn.execute("PRAGMA table_info(jobs)").fetchall()
            }
            if "display_name" not in existing_jobs_cols:
                conn.execute("ALTER TABLE jobs ADD COLUMN display_name TEXT")
            if "is_favorite" not in existing_jobs_cols:
                conn.execute("ALTER TABLE jobs ADD COLUMN is_favorite INTEGER NOT NULL DEFAULT 0")
            if "is_archived" not in existing_jobs_cols:
                conn.execute("ALTER TABLE jobs ADD COLUMN is_archived INTEGER NOT NULL DEFAULT 0")
            if "collection_id" not in existing_jobs_cols:
                conn.execute("ALTER TABLE jobs ADD COLUMN collection_id TEXT")
            if "asset_group_id" not in existing_jobs_cols:
                conn.execute("ALTER TABLE jobs ADD COLUMN asset_group_id TEXT")
            if "parent_job_id" not in existing_jobs_cols:
                conn.execute("ALTER TABLE jobs ADD COLUMN parent_job_id TEXT")

            existing_settings_cols = {
                r["name"] for r in conn.execute("PRAGMA table_info(settings)").fetchall()
            }
            if "default_generation_preset_id" not in existing_settings_cols:
                conn.execute("ALTER TABLE settings ADD COLUMN default_generation_preset_id TEXT")
            if "auto_orient_on_generate" not in existing_settings_cols:
                conn.execute("ALTER TABLE settings ADD COLUMN auto_orient_on_generate INTEGER NOT NULL DEFAULT 1")
            if "auto_normalize_on_generate" not in existing_settings_cols:
                conn.execute("ALTER TABLE settings ADD COLUMN auto_normalize_on_generate INTEGER NOT NULL DEFAULT 0")
            conn.execute(
                """
                INSERT OR IGNORE INTO settings (
                    id, idle_timeout_seconds, keep_gpu_warm, disconnect_on_queue_complete,
                    local_mirror_enabled, preferred_gpu, ccu_budget_cap, ccu_consumed_tracked, updated_at
                ) VALUES (1, 900, 0, 0, 0, ?, ?, 0.0, ?)
                """,
                (DEFAULT_GPU_TYPE, DEFAULT_CCU_BUDGET_CAP, now),
            )
            conn.execute(
                """
                INSERT OR IGNORE INTO runtime_state (
                    id, status, session_name, gpu_type, worker_health, loaded_models_json, updated_at
                ) VALUES (1, 'DISCONNECTED', ?, ?, 'OFFLINE', '[]', ?)
                """,
                (COLAB_SESSION_NAME, DEFAULT_GPU_TYPE, now),
            )

    # --- Settings ---
    def get_settings(self) -> dict[str, Any]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM settings WHERE id = 1").fetchone()
            d = dict(row)
            for bkey in (
                "keep_gpu_warm",
                "disconnect_on_queue_complete",
                "local_mirror_enabled",
                "auto_orient_on_generate",
                "auto_normalize_on_generate",
            ):
                if bkey in d:
                    d[bkey] = bool(d[bkey])
            return d

    def update_settings(self, **fields: Any) -> dict[str, Any]:
        if not fields:
            return self.get_settings()
        allowed = {
            "idle_timeout_seconds",
            "keep_gpu_warm",
            "disconnect_on_queue_complete",
            "local_mirror_enabled",
            "preferred_gpu",
            "ccu_budget_cap",
            "ccu_consumed_tracked",
            "ccu_baseline_balance",
            "measured_upload_mbps",
            "measured_hf_download_mbps",
            "preferred_restore_method",
            "default_generation_preset_id",
            "auto_orient_on_generate",
            "auto_normalize_on_generate",
        }
        updates: dict[str, Any] = {}
        for k, v in fields.items():
            if k not in allowed:
                raise ValueError(f"Unknown setting field: {k}")
            if isinstance(v, bool):
                updates[k] = int(v)
            else:
                updates[k] = v
        updates["updated_at"] = time.time()
        cols = ", ".join(f"{k} = ?" for k in updates)
        with self._connect() as conn:
            conn.execute(f"UPDATE settings SET {cols} WHERE id = 1", list(updates.values()))
        return self.get_settings()

    # --- Runtime State ---
    def get_runtime(self) -> dict[str, Any]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM runtime_state WHERE id = 1").fetchone()
            d = dict(row)
            d["loaded_models"] = json.loads(d.pop("loaded_models_json") or "[]")
            return d

    def update_runtime(self, **fields: Any) -> dict[str, Any]:
        if "loaded_models" in fields:
            fields["loaded_models_json"] = json.dumps(fields.pop("loaded_models"))
        fields["updated_at"] = time.time()
        cols = ", ".join(f"{k} = ?" for k in fields)
        with self._connect() as conn:
            conn.execute(f"UPDATE runtime_state SET {cols} WHERE id = 1", list(fields.values()))
        return self.get_runtime()

    # --- Jobs ---
    def _deserialize_job(self, row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        d["params"] = json.loads(d.pop("params_json") or "{}")
        d["derivatives"] = json.loads(d.pop("derivatives_json") or "{}")
        d["quality_report"] = json.loads(d["quality_report_json"]) if d.get("quality_report_json") else None
        d.pop("quality_report_json", None)
        d["metrics"] = json.loads(d.pop("metrics_json") or "{}")
        d["recovery_actions"] = json.loads(d.pop("recovery_actions_json") or "[]")
        d["is_favorite"] = bool(d.get("is_favorite"))
        d["is_archived"] = bool(d.get("is_archived"))
        return d

    def create_job(
        self,
        *,
        job_id: str,
        status: str,
        model: str,
        bg_mode: str,
        params: dict[str, Any],
        source_filename: str,
        source_image_path: str,
        cutout_image_path: str | None = None,
        display_name: str | None = None,
        collection_id: str | None = None,
        asset_group_id: str | None = None,
        parent_job_id: str | None = None,
    ) -> dict[str, Any]:
        now = time.time()
        eff_group = asset_group_id or job_id
        with self._connect() as conn:
            max_pos_row = conn.execute("SELECT COALESCE(MAX(queue_position), 0) AS m FROM jobs").fetchone()
            next_pos = int(max_pos_row["m"]) + 1
            conn.execute(
                """
                INSERT INTO jobs (
                    id, queue_position, status, model, bg_mode, params_json,
                    source_filename, source_image_path, cutout_image_path, stage,
                    display_name, collection_id, asset_group_id, parent_job_id,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job_id,
                    next_pos,
                    status,
                    model,
                    bg_mode,
                    json.dumps(params),
                    source_filename,
                    source_image_path,
                    cutout_image_path,
                    "Processing Cutout" if status == "CUTOUT_PROCESSING" else "Uploaded",
                    display_name,
                    collection_id,
                    eff_group,
                    parent_job_id,
                    now,
                    now,
                ),
            )
        return self.get_job(job_id)  # type: ignore[return-value]

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
            return self._deserialize_job(row) if row else None

    def get_job_by_remote_prompt_id(self, remote_prompt_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM jobs WHERE remote_prompt_id = ? LIMIT 1",
                (remote_prompt_id,),
            ).fetchone()
            return self._deserialize_job(row) if row else None

    def list_jobs(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
            return [self._deserialize_job(r) for r in rows]

    def next_queued_job(self) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM jobs WHERE status = 'QUEUED' ORDER BY queue_position ASC, created_at ASC LIMIT 1"
            ).fetchone()
            return self._deserialize_job(row) if row else None

    def get_inflight_job(self) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT * FROM jobs
                WHERE status IN ('PREPARING_MODELS', 'RUNNING', 'TRANSFERRING_GLB', 'VALIDATING')
                ORDER BY updated_at DESC LIMIT 1
                """
            ).fetchone()
            return self._deserialize_job(row) if row else None

    def count_queued_or_inflight(self) -> int:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT COUNT(*) AS c FROM jobs
                WHERE status IN ('QUEUED', 'PREPARING_MODELS', 'RUNNING', 'TRANSFERRING_GLB', 'VALIDATING')
                """
            ).fetchone()
            return int(row["c"])

    def update_job(self, job_id: str, **fields: Any) -> dict[str, Any]:
        mapping = {
            "params": "params_json",
            "derivatives": "derivatives_json",
            "quality_report": "quality_report_json",
            "metrics": "metrics_json",
            "recovery_actions": "recovery_actions_json",
        }
        sql_fields: dict[str, Any] = {}
        for k, v in fields.items():
            if k in mapping:
                sql_fields[mapping[k]] = json.dumps(v) if v is not None else None
            elif k in ("is_favorite", "is_archived"):
                sql_fields[k] = 1 if v else 0
            else:
                sql_fields[k] = v
        sql_fields["updated_at"] = time.time()
        cols = ", ".join(f"{k} = ?" for k in sql_fields)
        with self._connect() as conn:
            conn.execute(f"UPDATE jobs SET {cols} WHERE id = ?", [*sql_fields.values(), job_id])
        job = self.get_job(job_id)
        if job is None:
            raise KeyError(f"Job not found: {job_id}")
        return job

    def delete_job(self, job_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM jobs WHERE id = ?", (job_id,))
            return cur.rowcount > 0

    def append_job_event(
        self,
        job_id: str,
        event_type: str,
        message: str,
        *,
        level: str = "INFO",
        seq: int | None = None,
        payload: dict[str, Any] | None = None,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO job_events (job_id, seq, level, event_type, message, payload_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job_id,
                    seq,
                    level,
                    event_type,
                    message,
                    json.dumps(payload) if payload is not None else None,
                    time.time(),
                ),
            )

    def get_job_events(self, job_id: str, limit: int = 500) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM job_events WHERE job_id = ? ORDER BY id ASC LIMIT ?",
                (job_id, limit),
            ).fetchall()
            result = []
            for r in rows:
                d = dict(r)
                d["payload"] = json.loads(d.pop("payload_json")) if d.get("payload_json") else None
                result.append(d)
            return result

    # --- Custom Look Presets & Per-Job Look State ---
    def _deserialize_look_preset(self, row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        d["config"] = json.loads(d.pop("config_json") or "{}")
        return d

    def list_look_presets(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM look_presets ORDER BY updated_at DESC, created_at DESC"
            ).fetchall()
            return [self._deserialize_look_preset(r) for r in rows]

    def get_look_preset(self, preset_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM look_presets WHERE id = ?", (preset_id,)).fetchone()
            return self._deserialize_look_preset(row) if row else None

    def upsert_look_preset(
        self,
        *,
        preset_id: str,
        name: str,
        description: str,
        config: dict[str, Any],
    ) -> dict[str, Any]:
        now = time.time()
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT created_at FROM look_presets WHERE id = ?", (preset_id,)
            ).fetchone()
            created_at = float(existing["created_at"]) if existing else now
            conn.execute(
                """
                INSERT INTO look_presets (id, name, description, config_json, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    name = excluded.name,
                    description = excluded.description,
                    config_json = excluded.config_json,
                    updated_at = excluded.updated_at
                """,
                (preset_id, name, description, json.dumps(config), created_at, now),
            )
        return self.get_look_preset(preset_id)  # type: ignore[return-value]

    def delete_look_preset(self, preset_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM look_presets WHERE id = ?", (preset_id,))
            return cur.rowcount > 0

    def get_job_look(self, job_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM job_looks WHERE job_id = ?", (job_id,)).fetchone()
            if not row:
                return None
            d = dict(row)
            d["config"] = json.loads(d.pop("config_json") or "{}")
            return d

    def save_job_look(
        self,
        job_id: str,
        *,
        preset_id: str | None,
        config: dict[str, Any],
    ) -> dict[str, Any]:
        now = time.time()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO job_looks (job_id, preset_id, config_json, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(job_id) DO UPDATE SET
                    preset_id = excluded.preset_id,
                    config_json = excluded.config_json,
                    updated_at = excluded.updated_at
                """,
                (job_id, preset_id, json.dumps(config), now),
            )
        return self.get_job_look(job_id)  # type: ignore[return-value]

    def delete_job_look(self, job_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM job_looks WHERE job_id = ?", (job_id,))
            return cur.rowcount > 0

    # --- Per-Job Transform State ---
    def get_job_transform(self, job_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM job_transforms WHERE job_id = ?", (job_id,)).fetchone()
            if not row:
                return None
            d = dict(row)
            d["config"] = json.loads(d.pop("config_json") or "{}")
            return d

    def save_job_transform(self, job_id: str, config: dict[str, Any]) -> dict[str, Any]:
        now = time.time()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO job_transforms (job_id, config_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(job_id) DO UPDATE SET
                    config_json = excluded.config_json,
                    updated_at = excluded.updated_at
                """,
                (job_id, json.dumps(config), now),
            )
        return self.get_job_transform(job_id)  # type: ignore[return-value]

    def delete_job_transform(self, job_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM job_transforms WHERE job_id = ?", (job_id,))
            return cur.rowcount > 0

    # --- Custom Generation Presets ---
    def _deserialize_generation_preset(self, row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        d["compatible_models"] = json.loads(
            d.pop("compatible_models_json") or '["pixal3d","pixal3d_multiview","trellis2"]'
        )
        d["params"] = json.loads(d.pop("params_json") or "{}")
        return d

    def list_generation_presets(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM generation_presets ORDER BY updated_at DESC, created_at DESC"
            ).fetchall()
            return [self._deserialize_generation_preset(r) for r in rows]

    def get_generation_preset(self, preset_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM generation_presets WHERE id = ?", (preset_id,)).fetchone()
            return self._deserialize_generation_preset(row) if row else None

    def upsert_generation_preset(
        self,
        *,
        preset_id: str,
        name: str,
        description: str,
        compatible_models: list[str],
        params: dict[str, Any],
    ) -> dict[str, Any]:
        now = time.time()
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT created_at FROM generation_presets WHERE id = ?", (preset_id,)
            ).fetchone()
            created_at = float(existing["created_at"]) if existing else now
            conn.execute(
                """
                INSERT INTO generation_presets (
                    id, name, description, compatible_models_json, params_json, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    name = excluded.name,
                    description = excluded.description,
                    compatible_models_json = excluded.compatible_models_json,
                    params_json = excluded.params_json,
                    updated_at = excluded.updated_at
                """,
                (
                    preset_id,
                    name,
                    description,
                    json.dumps(compatible_models),
                    json.dumps(params),
                    created_at,
                    now,
                ),
            )
        return self.get_generation_preset(preset_id)  # type: ignore[return-value]

    def delete_generation_preset(self, preset_id: str) -> bool:
        with self._connect() as conn:
            conn.execute(
                "UPDATE settings SET default_generation_preset_id = NULL WHERE id = 1 AND default_generation_preset_id = ?",
                (preset_id,),
            )
            cur = conn.execute("DELETE FROM generation_presets WHERE id = ?", (preset_id,))
            return cur.rowcount > 0

    # --- Asset Library Collections ---
    def list_collections(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM collections ORDER BY name COLLATE NOCASE ASC, created_at ASC"
            ).fetchall()
            return [dict(r) for r in rows]

    def get_collection(self, collection_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM collections WHERE id = ?", (collection_id,)).fetchone()
            return dict(row) if row else None

    def create_collection(self, *, collection_id: str, name: str, color: str = "#64748b") -> dict[str, Any]:
        now = time.time()
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO collections (id, name, color, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
                (collection_id, name.strip(), color, now, now),
            )
        return self.get_collection(collection_id)  # type: ignore[return-value]

    def update_collection(
        self,
        collection_id: str,
        *,
        name: str | None = None,
        color: str | None = None,
    ) -> dict[str, Any]:
        updates: dict[str, Any] = {"updated_at": time.time()}
        if name is not None:
            updates["name"] = name.strip()
        if color is not None:
            updates["color"] = color
        cols = ", ".join(f"{k} = ?" for k in updates)
        with self._connect() as conn:
            conn.execute(f"UPDATE collections SET {cols} WHERE id = ?", [*updates.values(), collection_id])
        col = self.get_collection(collection_id)
        if col is None:
            raise KeyError(f"Collection not found: {collection_id}")
        return col

    def delete_collection(self, collection_id: str) -> bool:
        with self._connect() as conn:
            conn.execute("UPDATE jobs SET collection_id = NULL WHERE collection_id = ?", (collection_id,))
            cur = conn.execute("DELETE FROM collections WHERE id = ?", (collection_id,))
            return cur.rowcount > 0
