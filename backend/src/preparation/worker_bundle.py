from __future__ import annotations

import asyncio
import hashlib
import json
import shutil
import subprocess
import tempfile
import threading
import uuid
from pathlib import Path
from typing import Any

from src.config import COMFYUI_COMMIT_SHA, COMFYUI_VERSION_TAG, StudioPaths

EXCLUDED_DIRS = {".git", ".github", "__pycache__", "tests", "tests-unit", ".pytest_cache"}


def _worker_payload_sha256(worker_payload_dir: Path) -> str:
    h = hashlib.sha256()
    files = sorted(
        p
        for p in worker_payload_dir.rglob("*")
        if p.is_file()
        and not p.name.endswith(".pyc")
        and not any(part in EXCLUDED_DIRS for part in p.relative_to(worker_payload_dir).parts)
    )
    for p in files:
        rel = p.relative_to(worker_payload_dir).as_posix()
        h.update(rel.encode("utf-8"))
        h.update(b"\x00")
        h.update(p.read_bytes())
        h.update(b"\x00")
    return h.hexdigest()


_BUNDLE_BUILD_LOCK = threading.Lock()


def _read_valid_bundle_meta(paths: StudioPaths, worker_payload_dir: Path) -> dict[str, Any] | None:
    meta_file = paths.worker_bundle_file.with_suffix(".json")
    if not (paths.worker_bundle_file.exists() and meta_file.exists()):
        return None
    try:
        expected_payload_sha = _worker_payload_sha256(worker_payload_dir)
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        if (
            meta.get("comfyui_commit_sha") == COMFYUI_COMMIT_SHA
            and meta.get("worker_payload_sha256") == expected_payload_sha
            and paths.worker_bundle_file.stat().st_size == meta.get("size_bytes")
        ):
            return meta
    except Exception:
        return None
    return None


def build_worker_bundle_sync(paths: StudioPaths, worker_payload_dir: Path, *, force: bool = True) -> dict[str, Any]:
    """Package pinned ComfyUI v0.48.0 + OpenMesh telemetry node + detached supervisor into worker_bundle.tar.zst."""
    if not paths.comfyui_src_dir.exists():
        raise FileNotFoundError(f"Pinned ComfyUI source tree not found at {paths.comfyui_src_dir}")
    if not worker_payload_dir.exists():
        raise FileNotFoundError(f"Worker payload directory not found at {worker_payload_dir}")

    with _BUNDLE_BUILD_LOCK:
        if not force:
            cached = _read_valid_bundle_meta(paths, worker_payload_dir)
            if cached is not None:
                return cached

        paths.worker_bundle_file.parent.mkdir(parents=True, exist_ok=True)
        meta_file = paths.worker_bundle_file.with_suffix(".json")

        with tempfile.TemporaryDirectory(prefix="openmesh_bundle_") as tmp:
            stage = Path(tmp) / "openmesh_worker"
            comfy_dst = stage / "ComfyUI"
            sup_dst = stage / "supervisor"
            stage.mkdir(parents=True, exist_ok=True)

            def _ignore(directory: str, names: list[str]) -> set[str]:
                return {n for n in names if n in EXCLUDED_DIRS or n.endswith(".pyc")}

            shutil.copytree(paths.comfyui_src_dir, comfy_dst, ignore=_ignore)
            shutil.copytree(
                worker_payload_dir / "custom_nodes" / "openmesh_telemetry",
                comfy_dst / "custom_nodes" / "openmesh_telemetry",
                dirs_exist_ok=True,
                ignore=_ignore,
            )

            sup_dst.mkdir(parents=True, exist_ok=True)
            for script_name in ("bootstrap.py", "job_runner.py", "tail_events.py", "workflow_builder.py"):
                shutil.copy2(worker_payload_dir / script_name, sup_dst / script_name)

            version_stamp = {
                "comfyui_version_tag": COMFYUI_VERSION_TAG,
                "comfyui_commit_sha": COMFYUI_COMMIT_SHA,
            }
            (stage / "VERSION.json").write_text(json.dumps(version_stamp, indent=2), encoding="utf-8")

            tmp_archive = paths.worker_bundle_file.with_name(f"worker_bundle_{uuid.uuid4().hex[:8]}.part")
            try:
                subprocess.run(
                    [
                        "tar",
                        "--zstd",
                        "-cf",
                        str(tmp_archive),
                        "-C",
                        str(tmp),
                        "openmesh_worker",
                    ],
                    check=True,
                )

                sha256 = hashlib.sha256(tmp_archive.read_bytes()).hexdigest()
                size_bytes = tmp_archive.stat().st_size
                tmp_archive.replace(paths.worker_bundle_file)
            finally:
                tmp_archive.unlink(missing_ok=True)

            meta = {
                "comfyui_version_tag": COMFYUI_VERSION_TAG,
                "comfyui_commit_sha": COMFYUI_COMMIT_SHA,
                "worker_payload_sha256": _worker_payload_sha256(worker_payload_dir),
                "bundle_path": str(paths.worker_bundle_file),
                "size_bytes": size_bytes,
                "sha256": sha256,
            }
            meta_file.write_text(json.dumps(meta, indent=2), encoding="utf-8")
            return meta


async def ensure_worker_bundle(paths: StudioPaths, worker_payload_dir: Path, *, force: bool = False) -> dict[str, Any]:
    if not force:
        cached = _read_valid_bundle_meta(paths, worker_payload_dir)
        if cached is not None:
            return cached
    return await asyncio.to_thread(build_worker_bundle_sync, paths, worker_payload_dir, force=force)
