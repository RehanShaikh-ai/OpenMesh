from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Literal

from src.config import CHECKPOINT_STAGES, StudioPaths
from src.db import StudioDB

STAGE_ORDER: dict[str, int] = {stage: idx for idx, stage in enumerate(CHECKPOINT_STAGES)}
STAGE4 = "stage4_intermediates"
STAGE4_FILENAMES = tuple(
    f"{stem}{suffix}"
    for stem in (STAGE4, "intermediates")
    for suffix in (".pt.zst", ".pt.gz", ".pt")
)


def referenced_cache_job_id(params: dict[str, Any]) -> str | None:
    source = params.get("_source_cache_job_id")
    if isinstance(source, str) and re.fullmatch(r"[0-9a-f]{12}", source):
        return source
    legacy = re.fullmatch(r"/content/openmesh/jobs/([0-9a-f]{12})/(?:cache|checkpoints)/?", str(params.get("_source_cache_dir") or ""))
    return legacy[1] if legacy else None

INFERENCE_HASH_KEYS = (
    "resolution",
    "max_num_tokens",
    "seed",
    "structure_steps",
    "structure_cfg",
    "shape_512_steps",
    "shape_512_cfg",
    "shape_hr_steps",
    "shape_hr_cfg",
    "texture_steps",
    "texture_cfg",
    "multiview_fov",
    "strict_resolution",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(4 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def compute_params_hash(model: str, params: dict[str, Any] | None) -> str:
    p = params or {}
    payload = {
        "model": model,
        **{k: p.get(k) for k in INFERENCE_HASH_KEYS},
        "multiview_excluded": sorted(p.get("_multiview_excluded") or []),
        "multiview_flipped": sorted(p.get("_multiview_flipped") or []),
    }
    encoded = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def benchmark_compression(sample_bytes: bytes) -> dict[str, Any]:
    """Benchmark local zstd compression/decompression ratio and throughput on a byte payload."""
    raw_len = len(sample_bytes)
    if raw_len == 0:
        return {
            "codec": "none",
            "raw_bytes": 0,
            "compressed_bytes": 0,
            "compression_ratio": 1.0,
            "compress_seconds": 0.0,
            "decompress_seconds": 0.0,
            "compress_mbps": 0.0,
            "decompress_mbps": 0.0,
        }

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        raw_path = tdir / "payload.bin"
        raw_path.write_bytes(sample_bytes)

        if shutil.which("zstd"):
            zst_path = tdir / "payload.bin.zst"
            t0 = time.monotonic()
            subprocess.run(["zstd", "-3", "-T0", "-q", "-f", str(raw_path), "-o", str(zst_path)], check=True)
            t_comp = max(time.monotonic() - t0, 1e-4)
            comp_bytes = int(zst_path.stat().st_size)

            out_path = tdir / "payload.out"
            t1 = time.monotonic()
            subprocess.run(["zstd", "-d", "-q", "-f", str(zst_path), "-o", str(out_path)], check=True)
            t_decomp = max(time.monotonic() - t1, 1e-4)
            codec = "zstd"
        else:
            import gzip

            gz_path = tdir / "payload.bin.gz"
            t0 = time.monotonic()
            with gzip.open(gz_path, "wb", compresslevel=3) as f:
                f.write(sample_bytes)
            t_comp = max(time.monotonic() - t0, 1e-4)
            comp_bytes = int(gz_path.stat().st_size)

            t1 = time.monotonic()
            with gzip.open(gz_path, "rb") as f:
                _ = f.read()
            t_decomp = max(time.monotonic() - t1, 1e-4)
            codec = "gzip"

    return {
        "codec": codec,
        "raw_bytes": raw_len,
        "compressed_bytes": comp_bytes,
        "compression_ratio": round(raw_len / max(comp_bytes, 1), 3),
        "compress_seconds": round(t_comp, 4),
        "decompress_seconds": round(t_decomp, 4),
        "compress_mbps": round((raw_len / 1_000_000.0) / t_comp, 2),
        "decompress_mbps": round((raw_len / 1_000_000.0) / t_decomp, 2),
    }


class IntermediateCacheManager:
    """Manages persistent local synchronization of compressed stage checkpoints and resumable intermediates."""

    def __init__(self, paths: StudioPaths, db: StudioDB) -> None:
        self.paths = paths
        self.db = db
        self.root = paths.intermediates_cache_dir
        self.root.mkdir(parents=True, exist_ok=True)
        self._manifest_lock = threading.Lock()

    def job_cache_dir(self, job_id: str) -> Path:
        d = self.root / job_id
        d.mkdir(parents=True, exist_ok=True)
        return d

    def stage_file_path(self, job_id: str, filename: str) -> Path:
        return self.job_cache_dir(job_id) / Path(filename).name

    def _manifest_file(self, job_id: str) -> Path:
        return self.job_cache_dir(job_id) / "manifest.json"

    def _read_disk_manifest(self, job_id: str) -> dict[str, Any]:
        mf = self.root / job_id / "manifest.json"
        if not mf.exists():
            return {}
        try:
            return json.loads(mf.read_text(encoding="utf-8"))
        except Exception:
            return {}

    def _write_disk_manifest(self, job_id: str, manifest: dict[str, Any]) -> None:
        mf = self._manifest_file(job_id)
        tmp = mf.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        os.replace(tmp, mf)

    def verify_and_register_checkpoint(
        self,
        job_id: str,
        stage: str,
        local_path: Path,
        *,
        raw_bytes: int,
        compressed_bytes: int,
        compression: str,
        sha256: str | None,
        transfer_seconds: float,
        model: str,
        params_hash: str,
        worker_id: str | None = None,
    ) -> dict[str, Any]:
        if stage not in STAGE_ORDER:
            raise ValueError(f"Unsupported checkpoint stage '{stage}'")
        if not local_path.exists():
            raise FileNotFoundError(f"Downloaded checkpoint missing at {local_path}")

        actual_bytes = int(local_path.stat().st_size)
        actual_sha = sha256_file(local_path)
        if sha256 and actual_sha != sha256:
            local_path.unlink(missing_ok=True)
            raise RuntimeError(
                f"SHA256 mismatch syncing checkpoint {stage} for {job_id}: expected {sha256}, got {actual_sha}"
            )

        elapsed = max(float(transfer_seconds), 1e-3)
        eff_raw = int(raw_bytes or actual_bytes)
        eff_comp = int(compressed_bytes or actual_bytes)
        entry = {
            "stage": stage,
            "filename": local_path.name,
            "local_path": str(local_path),
            "compression": compression,
            "raw_bytes": eff_raw,
            "compressed_bytes": eff_comp,
            "compression_ratio": round(eff_raw / max(eff_comp, 1), 3),
            "sha256": actual_sha,
            "transfer_seconds": round(elapsed, 3),
            "transfer_speed_mbps": round((actual_bytes / 1_000_000.0) / elapsed, 2),
            "model": model,
            "params_hash": params_hash,
            "worker_id": worker_id,
            "synced_at": time.time(),
        }
        with self._manifest_lock:
            self.db.update_job_checkpoint_manifest(job_id, stage, entry)
            manifest = self._read_disk_manifest(job_id)
            manifest[stage] = entry
            self._write_disk_manifest(job_id, manifest)
        return entry

    def get_best_resumable_stage(
        self,
        job: dict[str, Any],
        *,
        preferred_stage: str | None = None,
    ) -> dict[str, Any] | None:
        manifest = self._read_disk_manifest(job["id"])
        manifest.update(job.get("checkpoint_manifest") or {})

        cur_hash = compute_params_hash(job["model"], job.get("params"))
        candidates = [preferred_stage] if preferred_stage else list(reversed(CHECKPOINT_STAGES))
        for stage in candidates:
            if stage == STAGE4:
                entry = self.get_stage4(job, manifest=manifest)
                if entry:
                    return entry
                continue
            entry = manifest.get(stage)
            if not isinstance(entry, dict):
                continue
            lp = entry.get("local_path")
            if not lp:
                continue
            p = Path(lp)
            if not p.exists() or p.stat().st_size <= 0:
                continue
            if entry.get("model") and entry.get("model") != job["model"]:
                continue
            if entry.get("params_hash") and entry.get("params_hash") != cur_hash:
                continue
            return entry
        return None

    def get_stage4(self, job: dict[str, Any], *, manifest: dict[str, Any] | None = None) -> dict[str, Any] | None:
        job_dir = self.root / job["id"]
        if manifest is None:
            manifest = self._read_disk_manifest(job["id"])
            manifest.update(job.get("checkpoint_manifest") or {})
        entry = manifest.get(STAGE4)
        if isinstance(entry, dict):
            filename = entry.get("filename") or Path(entry.get("local_path") or "").name
            if filename not in STAGE4_FILENAMES or entry.get("model") not in (None, job["model"]):
                return None
            candidates = (filename,)
        else:
            entry = {}
            candidates = STAGE4_FILENAMES
        for filename in candidates:
            path = job_dir / filename
            try:
                if not path.is_file():
                    continue
                size = path.stat().st_size
                if not size or (entry.get("compressed_bytes") and size != entry["compressed_bytes"]):
                    continue
            except OSError:
                continue
            return {**entry, "stage": STAGE4, "local_path": str(path), "filename": filename}
        return None

    def get_cache_summary(self) -> dict[str, Any]:
        total_bytes = 0
        total_raw_bytes = 0
        stage_count = 0
        jobs_info: list[dict[str, Any]] = []
        speeds: list[float] = []
        overheads: list[float] = []

        if self.root.exists():
            for jdir in sorted(self.root.iterdir()):
                if not jdir.is_dir():
                    continue
                manifest = self._read_disk_manifest(jdir.name)
                job_bytes = 0
                job_raw = 0
                stages: list[str] = []
                last_synced = 0.0
                for f in jdir.iterdir():
                    if f.is_file() and f.name != "manifest.json":
                        try:
                            job_bytes += f.stat().st_size
                            last_synced = max(last_synced, f.stat().st_mtime)
                        except OSError:
                            pass
                for stage, entry in manifest.items():
                    if not isinstance(entry, dict):
                        continue
                    stages.append(stage)
                    stage_count += 1
                    job_raw += int(entry.get("raw_bytes") or entry.get("compressed_bytes") or 0)
                    if entry.get("transfer_speed_mbps"):
                        speeds.append(float(entry["transfer_speed_mbps"]))
                    if entry.get("transfer_seconds"):
                        overheads.append(float(entry["transfer_seconds"]))
                    if entry.get("synced_at"):
                        last_synced = max(last_synced, float(entry["synced_at"]))
                if job_bytes > 0 or stages:
                    total_bytes += job_bytes
                    total_raw_bytes += max(job_raw, job_bytes)
                    jobs_info.append(
                        {
                            "job_id": jdir.name,
                            "stages": sorted(stages, key=lambda s: STAGE_ORDER.get(s, 99)),
                            "bytes": job_bytes,
                            "raw_bytes": max(job_raw, job_bytes),
                            "last_synced_at": last_synced,
                        }
                    )

        return {
            "total_bytes": total_bytes,
            "total_raw_bytes": total_raw_bytes,
            "compression_ratio": round(total_raw_bytes / max(total_bytes, 1), 3) if total_bytes > 0 else 1.0,
            "job_count": len(jobs_info),
            "stage_count": stage_count,
            "avg_transfer_speed_mbps": round(sum(speeds) / len(speeds), 2) if speeds else None,
            "avg_transfer_overhead_seconds": round(sum(overheads) / len(overheads), 2) if overheads else None,
            "jobs": jobs_info,
        }

    def cleanup_cache(
        self,
        *,
        mode: Literal["expired", "lru_to_budget", "all", "job"] = "expired",
        retention_days: int = 14,
        max_cache_gb: float = 20.0,
        job_id: str | None = None,
        active_job_ids: set[str] | None = None,
        keep_stage4_only: bool = False,
    ) -> dict[str, Any]:
        active = active_job_ids or set()
        now = time.time()
        reclaimed_bytes = 0
        deleted_files = 0
        deleted_jobs: list[str] = []

        def _remove_job_dir(jdir: Path, only_non_stage4: bool = False) -> None:
            nonlocal reclaimed_bytes, deleted_files
            jid = jdir.name
            if jid in active:
                return
            if only_non_stage4:
                manifest = self._read_disk_manifest(jid)
                changed = False
                for st in ("stage1_structure", "stage2_shape_512", "stage3_shape_hr"):
                    entry = manifest.pop(st, None)
                    if isinstance(entry, dict) and entry.get("local_path"):
                        p = Path(entry["local_path"])
                        if p.exists():
                            reclaimed_bytes += p.stat().st_size
                            p.unlink(missing_ok=True)
                            deleted_files += 1
                        changed = True
                if changed:
                    self._write_disk_manifest(jid, manifest)
                    if self.db.get_job(jid):
                        self.db.update_job(jid, checkpoint_manifest=manifest)
                return

            for f in jdir.rglob("*"):
                if f.is_file():
                    try:
                        reclaimed_bytes += f.stat().st_size
                        deleted_files += 1
                    except OSError:
                        pass
            shutil.rmtree(jdir, ignore_errors=True)
            deleted_jobs.append(jid)
            if self.db.get_job(jid):
                self.db.update_job(jid, checkpoint_manifest={})

        if mode == "job":
            if not job_id:
                raise ValueError("job_id is required when cleanup mode is 'job'")
            jdir = self.root / job_id
            if jdir.exists():
                _remove_job_dir(jdir, only_non_stage4=keep_stage4_only)
        elif mode == "all":
            if self.root.exists():
                for jdir in list(self.root.iterdir()):
                    if jdir.is_dir():
                        _remove_job_dir(jdir, only_non_stage4=keep_stage4_only)
        elif mode == "expired":
            cutoff = now - max(retention_days, 1) * 86400.0
            if self.root.exists():
                for jdir in list(self.root.iterdir()):
                    if not jdir.is_dir() or jdir.name in active:
                        continue
                    mtimes = [f.stat().st_mtime for f in jdir.rglob("*") if f.is_file()]
                    newest = max(mtimes) if mtimes else jdir.stat().st_mtime
                    if newest < cutoff:
                        _remove_job_dir(jdir, only_non_stage4=keep_stage4_only)

        # Enforce max_cache_gb budget via LRU whenever requested or after expired pass
        if mode in ("expired", "lru_to_budget"):
            budget_bytes = int(max(float(max_cache_gb), 0.05) * (1024 ** 3))
            summary = self.get_cache_summary()
            cur_bytes = summary["total_bytes"]
            if cur_bytes > budget_bytes:
                ordered = sorted(summary["jobs"], key=lambda j: j["last_synced_at"])
                for item in ordered:
                    if cur_bytes <= budget_bytes:
                        break
                    jid = item["job_id"]
                    if jid in active:
                        continue
                    jdir = self.root / jid
                    if jdir.exists():
                        before = reclaimed_bytes
                        _remove_job_dir(jdir, only_non_stage4=keep_stage4_only)
                        cur_bytes = max(0, cur_bytes - (reclaimed_bytes - before))

        return {
            "mode": mode,
            "reclaimed_bytes": reclaimed_bytes,
            "deleted_files": deleted_files,
            "deleted_jobs": deleted_jobs,
            "summary": self.get_cache_summary(),
        }
