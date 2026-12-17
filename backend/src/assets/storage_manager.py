from __future__ import annotations

import hashlib
import os
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any, Literal

from src.assets.intermediate_cache import IntermediateCacheManager, sha256_file
from src.config import CHECKPOINT_MANIFEST, CheckpointSpec, StudioPaths
from src.db import StudioDB

StorageCleanupAction = Literal[
    "temp_exports",
    "duplicate_hf_cache",
    "hf_logs",
    "deduplicate_intermediates",
    "expired_intermediates",
]


def _safe_stat(path: Path) -> os.stat_result | None:
    try:
        return path.stat()
    except OSError:
        return None


def _dir_physical_bytes(root: Path, seen_inodes: set[tuple[int, int]] | None = None) -> tuple[int, int]:
    """Return (physical_bytes, file_count) for a directory tree, deduplicating hardlinks via (st_dev, st_ino)."""
    if not root.exists():
        return 0, 0
    seen = seen_inodes if seen_inodes is not None else set()
    total = 0
    count = 0
    for p in root.rglob("*"):
        if p.is_symlink() or not p.is_file():
            continue
        st = _safe_stat(p)
        if st is None:
            continue
        count += 1
        key = (st.st_dev, st.st_ino)
        if key not in seen:
            seen.add(key)
            total += st.st_size
    return total, count


def _verify_checkpoint_file(path: Path, spec: CheckpointSpec) -> bool:
    st = _safe_stat(path)
    if st is None or st.st_size != spec.size_bytes:
        return False
    return sha256_file(path) == spec.sha256


def _checkpoint_by_sha256() -> dict[str, tuple[CheckpointSpec, Path]]:
    return {}


def _find_verified_local_checkpoints(paths: StudioPaths) -> dict[str, Path]:
    """Map pinned SHA256 -> verified canonical checkpoint path on disk (birefnet or mirrored checkpoints)."""
    verified: dict[str, Path] = {}
    for spec in CHECKPOINT_MANIFEST:
        candidate = (
            paths.birefnet_dir / "birefnet.safetensors"
            if spec.key == "birefnet"
            else paths.checkpoints_mirror_dir / spec.comfy_subdir / spec.local_filename
        )
        st = _safe_stat(candidate)
        if st is None or st.st_size != spec.size_bytes:
            continue
        # Only verify hash when inspecting/cleaning duplicates
        if sha256_file(candidate) == spec.sha256:
            verified[spec.sha256] = candidate
    return verified


def _scan_duplicate_hf_hub_blobs(paths: StudioPaths) -> tuple[int, list[Path]]:
    """Find redundant files in cache/hf_hub and cache/hf/hub that duplicate verified local checkpoints."""
    hf_roots = [paths.cache_dir / "hf_hub", paths.cache_dir / "hf" / "hub"]
    existing_roots = [r for r in hf_roots if r.exists()]
    if not existing_roots:
        return 0, []

    verified_by_sha = _find_verified_local_checkpoints(paths)
    if not verified_by_sha:
        return 0, []

    verified_by_size: dict[int, list[str]] = defaultdict(list)
    for spec in CHECKPOINT_MANIFEST:
        if spec.sha256 in verified_by_sha:
            verified_by_size[spec.size_bytes].append(spec.sha256)

    verified_inodes = {
        (st.st_dev, st.st_ino)
        for p in verified_by_sha.values()
        if (st := _safe_stat(p)) is not None
    }

    duplicate_paths: list[Path] = []
    seen_inodes: set[tuple[int, int]] = set()
    reclaimable = 0

    for root in existing_roots:
        for p in root.rglob("*"):
            if p.is_symlink():
                target = p.resolve()
                # Remove snapshot symlinks whose target will be removed or matches a verified checkpoint
                if any(target == dp or target.parent == dp.parent for dp in duplicate_paths):
                    duplicate_paths.append(p)
                continue
            if not p.is_file():
                continue
            st = _safe_stat(p)
            if st is None:
                continue
            if (st.st_dev, st.st_ino) in verified_inodes:
                continue
            candidate_shas = verified_by_size.get(st.st_size)
            if not candidate_shas:
                continue
            digest = sha256_file(p)
            if digest in candidate_shas:
                duplicate_paths.append(p)
                key = (st.st_dev, st.st_ino)
                if key not in seen_inodes:
                    seen_inodes.add(key)
                    reclaimable += st.st_size

        # Second pass for symlinks pointing to any marked blob
        marked_resolved = {dp.resolve() for dp in duplicate_paths if not dp.is_symlink()}
        for p in root.rglob("*"):
            if p.is_symlink() and p not in duplicate_paths:
                try:
                    if p.resolve() in marked_resolved:
                        duplicate_paths.append(p)
                except OSError:
                    pass

    return reclaimable, duplicate_paths


def _scan_duplicate_intermediates(
    paths: StudioPaths,
    *,
    active_job_ids: set[str] | None = None,
) -> tuple[int, list[tuple[Path, Path]]]:
    """Identify byte-identical intermediate checkpoint files that are not yet hardlinked together."""
    root = paths.intermediates_cache_dir
    if not root.exists():
        return 0, []
    active = active_job_ids or set()

    by_size: dict[int, list[Path]] = defaultdict(list)
    for jdir in root.iterdir():
        if not jdir.is_dir() or jdir.name in active:
            continue
        for f in jdir.iterdir():
            if not f.is_file() or f.is_symlink() or f.name == "manifest.json" or f.name.endswith(".part"):
                continue
            st = _safe_stat(f)
            if st is not None and st.st_size > 0:
                by_size[st.st_size].append(f)

    reclaimable = 0
    pairs: list[tuple[Path, Path]] = []  # (canonical, duplicate)
    for size, files in by_size.items():
        if len(files) < 2:
            continue
        by_sha_dev: dict[tuple[str, int], list[Path]] = defaultdict(list)
        for f in files:
            st = _safe_stat(f)
            if st is None:
                continue
            digest = sha256_file(f)
            by_sha_dev[(digest, st.st_dev)].append(f)

        for group in by_sha_dev.values():
            if len(group) < 2:
                continue
            group_sorted = sorted(group, key=lambda p: p.stat().st_mtime)
            canonical = group_sorted[0]
            can_st = _safe_stat(canonical)
            if can_st is None:
                continue
            seen_inodes = {(can_st.st_dev, can_st.st_ino)}
            for dup in group_sorted[1:]:
                dup_st = _safe_stat(dup)
                if dup_st is None:
                    continue
                key = (dup_st.st_dev, dup_st.st_ino)
                if key not in seen_inodes:
                    seen_inodes.add(key)
                    reclaimable += dup_st.st_size
                    pairs.append((canonical, dup))

    return reclaimable, pairs


def get_storage_breakdown(paths: StudioPaths, db: StudioDB) -> dict[str, Any]:
    """Compute a detailed, non-destructive storage breakdown across assets, caches, uploads, and reclaimable files."""
    active_ids = {j["id"] for j in db.get_inflight_jobs()}

    master_bytes = 0
    master_count = 0
    derivatives_bytes = 0
    derivatives_count = 0
    temp_export_bytes = 0
    temp_export_count = 0
    other_asset_bytes = 0

    if paths.assets_dir.exists():
        for p in paths.assets_dir.rglob("*"):
            if p.is_symlink() or not p.is_file():
                continue
            st = _safe_stat(p)
            if st is None:
                continue
            name = p.name
            if name.startswith("_export_") or name.startswith("_tmp_") or name.endswith(".part"):
                temp_export_bytes += st.st_size
                temp_export_count += 1
            elif name == "master.glb":
                master_bytes += st.st_size
                master_count += 1
            elif p.suffix.lower() == ".glb":
                derivatives_bytes += st.st_size
                derivatives_count += 1
            else:
                other_asset_bytes += st.st_size

    uploads_bytes, uploads_count = _dir_physical_bytes(paths.uploads_dir)
    birefnet_bytes, birefnet_count = _dir_physical_bytes(paths.birefnet_dir)
    mirrored_bytes, mirrored_count = _dir_physical_bytes(paths.checkpoints_mirror_dir)
    intermediates_bytes, intermediates_count = _dir_physical_bytes(paths.intermediates_cache_dir)

    wb_st = _safe_stat(paths.worker_bundle_file)
    worker_bundle_bytes = wb_st.st_size if wb_st else 0

    hf_hub_bytes, hf_hub_count = _dir_physical_bytes(paths.cache_dir / "hf_hub")
    hf_alt_bytes, hf_alt_count = _dir_physical_bytes(paths.cache_dir / "hf" / "hub")
    hf_hub_total_bytes = hf_hub_bytes + hf_alt_bytes
    hf_hub_total_count = hf_hub_count + hf_alt_count

    hf_logs_bytes, hf_logs_count = _dir_physical_bytes(paths.cache_dir / "hf" / "xet" / "logs")
    db_bytes, db_count = _dir_physical_bytes(paths.db_dir)

    dup_hf_bytes, dup_hf_paths = _scan_duplicate_hf_hub_blobs(paths)
    dup_inter_bytes, dup_inter_pairs = _scan_duplicate_intermediates(paths, active_job_ids=active_ids)

    reclaimable_breakdown = {
        "temp_exports": temp_export_bytes,
        "duplicate_hf_cache": dup_hf_bytes,
        "hf_logs": hf_logs_bytes,
        "duplicate_intermediates": dup_inter_bytes,
    }
    reclaimable_bytes = sum(reclaimable_breakdown.values())

    total_bytes = (
        master_bytes
        + derivatives_bytes
        + temp_export_bytes
        + other_asset_bytes
        + uploads_bytes
        + birefnet_bytes
        + mirrored_bytes
        + intermediates_bytes
        + worker_bundle_bytes
        + hf_hub_total_bytes
        + hf_logs_bytes
        + db_bytes
    )

    return {
        "total_bytes": total_bytes,
        "reclaimable_bytes": reclaimable_bytes,
        "reclaimable_breakdown": reclaimable_breakdown,
        "counts": {
            "master_assets": master_count,
            "derivative_exports": derivatives_count,
            "temp_exports": temp_export_count,
            "uploads": uploads_count,
            "birefnet_files": birefnet_count,
            "mirrored_checkpoints": mirrored_count,
            "intermediate_files": intermediates_count,
            "hf_hub_files": hf_hub_total_count,
            "duplicate_hf_files": len(dup_hf_paths),
            "duplicate_intermediate_files": len(dup_inter_pairs),
            "hf_log_files": hf_logs_count,
            "db_files": db_count,
        },
        "categories": [
            {
                "key": "assets_master",
                "label": "Master 3D Assets",
                "bytes": master_bytes + other_asset_bytes,
                "count": master_count,
                "protected": True,
                "description": "Original high-detail GLBs and thumbnails.",
            },
            {
                "key": "assets_derivatives",
                "label": "Exported Variants",
                "bytes": derivatives_bytes,
                "count": derivatives_count,
                "protected": True,
                "description": "Game, web, and locally refined GLB variants.",
            },
            {
                "key": "uploads",
                "label": "Source & Cutout Images",
                "bytes": uploads_bytes,
                "count": uploads_count,
                "protected": True,
                "description": "Uploaded reference photos and CPU BiRefNet cutouts.",
            },
            {
                "key": "birefnet_checkpoint",
                "label": "Local BiRefNet Model",
                "bytes": birefnet_bytes,
                "count": birefnet_count,
                "protected": True,
                "description": "Verified MIT-licensed local background removal weights.",
            },
            {
                "key": "mirrored_checkpoints",
                "label": "Mirrored 3D Weights",
                "bytes": mirrored_bytes,
                "count": mirrored_count,
                "protected": True,
                "description": "Optional local mirrors of remote 3D model checkpoints.",
            },
            {
                "key": "intermediates_cache",
                "label": "Resumable Stage Checkpoints",
                "bytes": intermediates_bytes,
                "count": intermediates_count,
                "protected": False,
                "description": "Compressed zstd checkpoints for fast GPU resume and re-export.",
            },
            {
                "key": "worker_bundle",
                "label": "Worker Payload Bundle",
                "bytes": worker_bundle_bytes,
                "count": 1 if worker_bundle_bytes > 0 else 0,
                "protected": True,
                "description": "Pinned ComfyUI v0.48.0 runtime archive for Colab workers.",
            },
            {
                "key": "temp_exports",
                "label": "Temporary Export Buffers",
                "bytes": temp_export_bytes,
                "count": temp_export_count,
                "protected": False,
                "reclaimable": True,
                "description": "Transient baked GLB files left over from downloads.",
            },
            {
                "key": "hf_hub_cache",
                "label": "Hugging Face Staging Cache",
                "bytes": hf_hub_total_bytes,
                "count": hf_hub_total_count,
                "protected": False,
                "reclaimable": dup_hf_bytes > 0,
                "description": "Residual download blobs already promoted and SHA256-verified.",
            },
            {
                "key": "hf_logs",
                "label": "Transfer & System Logs",
                "bytes": hf_logs_bytes + db_bytes,
                "count": hf_logs_count + db_count,
                "protected": False,
                "description": "SQLite database and Hugging Face transfer logs.",
            },
        ],
    }


def _prune_empty_dirs(root: Path) -> None:
    if not root.exists():
        return
    for d in sorted((p for p in root.rglob("*") if p.is_dir()), key=lambda p: len(p.parts), reverse=True):
        try:
            if not any(d.iterdir()):
                d.rmdir()
        except OSError:
            pass


def cleanup_storage(
    paths: StudioPaths,
    db: StudioDB,
    *,
    actions: list[StorageCleanupAction],
    active_job_ids: set[str] | None = None,
    intermediate_cache: IntermediateCacheManager | None = None,
) -> dict[str, Any]:
    """Run safe, targeted storage cleanup and deduplication without touching user assets."""
    active = active_job_ids if active_job_ids is not None else {j["id"] for j in db.get_inflight_jobs()}
    reclaimed_by_action: dict[str, int] = {}
    files_affected: dict[str, int] = {}
    expired_intermediate_jobs: list[str] = []

    if "temp_exports" in actions:
        freed = 0
        count = 0
        if paths.assets_dir.exists():
            for p in list(paths.assets_dir.rglob("*")):
                if not p.is_file():
                    continue
                if p.name.startswith("_export_") or p.name.startswith("_tmp_") or p.name.endswith(".part"):
                    st = _safe_stat(p)
                    sz = st.st_size if st else 0
                    try:
                        p.unlink(missing_ok=True)
                        freed += sz
                        count += 1
                    except OSError:
                        pass
        reclaimed_by_action["temp_exports"] = freed
        files_affected["temp_exports"] = count

    if "duplicate_hf_cache" in actions:
        freed = 0
        count = 0
        _, dup_paths = _scan_duplicate_hf_hub_blobs(paths)
        seen_inodes: set[tuple[int, int]] = set()
        # Unlink symlinks first, then blobs
        for p in sorted(dup_paths, key=lambda x: (0 if x.is_symlink() else 1)):
            if not p.exists() and not p.is_symlink():
                continue
            if p.is_symlink():
                try:
                    p.unlink(missing_ok=True)
                    count += 1
                except OSError:
                    pass
                continue
            st = _safe_stat(p)
            sz = st.st_size if st else 0
            key = (st.st_dev, st.st_ino) if st else None
            try:
                p.unlink(missing_ok=True)
                count += 1
                if key and key not in seen_inodes:
                    seen_inodes.add(key)
                    freed += sz
            except OSError:
                pass
        _prune_empty_dirs(paths.cache_dir / "hf_hub")
        _prune_empty_dirs(paths.cache_dir / "hf" / "hub")
        reclaimed_by_action["duplicate_hf_cache"] = freed
        files_affected["duplicate_hf_cache"] = count

    if "hf_logs" in actions:
        freed = 0
        count = 0
        logs_dir = paths.cache_dir / "hf" / "xet" / "logs"
        if logs_dir.exists():
            for p in list(logs_dir.rglob("*")):
                if p.is_file():
                    st = _safe_stat(p)
                    sz = st.st_size if st else 0
                    try:
                        p.unlink(missing_ok=True)
                        freed += sz
                        count += 1
                    except OSError:
                        pass
        reclaimed_by_action["hf_logs"] = freed
        files_affected["hf_logs"] = count

    if "deduplicate_intermediates" in actions:
        freed = 0
        count = 0
        _, pairs = _scan_duplicate_intermediates(paths, active_job_ids=active)
        for canonical, dup in pairs:
            st = _safe_stat(dup)
            sz = st.st_size if st else 0
            tmp_link = dup.with_name(f".{dup.name}.dedup_tmp")
            try:
                tmp_link.unlink(missing_ok=True)
                os.link(canonical, tmp_link)
                tmp_link.replace(dup)
                freed += sz
                count += 1
            except OSError:
                tmp_link.unlink(missing_ok=True)
        reclaimed_by_action["deduplicate_intermediates"] = freed
        files_affected["deduplicate_intermediates"] = count

    if "expired_intermediates" in actions and intermediate_cache is not None:
        settings = db.get_settings()
        res = intermediate_cache.cleanup_cache(
            mode="expired",
            retention_days=int(settings.get("intermediate_retention_days", 14)),
            max_cache_gb=float(settings.get("intermediate_max_cache_gb", 20.0)),
            active_job_ids=active,
        )
        reclaimed_by_action["expired_intermediates"] = int(res.get("reclaimed_bytes", 0))
        files_affected["expired_intermediates"] = int(res.get("deleted_files", 0))
        expired_intermediate_jobs = res["deleted_jobs"]

    total_reclaimed = sum(reclaimed_by_action.values())
    return {
        "actions": actions,
        "reclaimed_bytes": total_reclaimed,
        "reclaimed_by_action": reclaimed_by_action,
        "files_affected": files_affected,
        "expired_intermediate_jobs": expired_intermediate_jobs,
        "breakdown": get_storage_breakdown(paths, db),
    }
