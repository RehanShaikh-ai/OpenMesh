from __future__ import annotations

import asyncio
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Callable

from huggingface_hub import HfApi, hf_hub_download

from src.config import CHECKPOINT_MANIFEST, CheckpointSpec, StudioPaths


class HuggingFaceManager:
    """Manages Hugging Face token persistence, exact SHA256/byte preflight checks, and local caching."""

    def __init__(self, paths: StudioPaths) -> None:
        self.paths = paths

    def get_saved_token(self) -> str | None:
        if self.paths.hf_token_file.exists():
            tok = self.paths.hf_token_file.read_text(encoding="utf-8").strip()
            return tok or None
        env_tok = os.environ.get("HF_TOKEN", "").strip()
        return env_tok or None

    def save_token(self, token: str) -> None:
        cleaned = token.strip()
        self.paths.hf_token_file.parent.mkdir(parents=True, exist_ok=True)
        self.paths.hf_token_file.write_text(cleaned, encoding="utf-8")
        try:
            os.chmod(self.paths.hf_token_file, 0o600)
        except OSError:
            pass

    def clear_token(self) -> None:
        if self.paths.hf_token_file.exists():
            self.paths.hf_token_file.unlink()

    def get_birefnet_local_path(self) -> Path:
        return self.paths.birefnet_dir / "birefnet.safetensors"

    def is_birefnet_cached(self) -> bool:
        spec = next(s for s in CHECKPOINT_MANIFEST if s.key == "birefnet")
        p = self.get_birefnet_local_path()
        return p.exists() and p.stat().st_size == spec.size_bytes

    def mirrored_checkpoint_path(self, spec: CheckpointSpec) -> Path:
        return self.paths.checkpoints_mirror_dir / spec.comfy_subdir / spec.local_filename

    def get_cache_summary(self) -> dict[str, Any]:
        birefnet_spec = next(s for s in CHECKPOINT_MANIFEST if s.key == "birefnet")
        birefnet_ready = self.is_birefnet_cached()
        mirrored: list[dict[str, Any]] = []
        mirrored_bytes = 0
        total_remote_bytes = 0

        for spec in CHECKPOINT_MANIFEST:
            if spec.key == "birefnet":
                continue
            total_remote_bytes += spec.size_bytes
            mp = self.mirrored_checkpoint_path(spec)
            present = mp.exists() and mp.stat().st_size == spec.size_bytes
            if present:
                mirrored_bytes += spec.size_bytes
            mirrored.append(
                {
                    "key": spec.key,
                    "filename": spec.local_filename,
                    "repo_id": spec.repo_id,
                    "size_bytes": spec.size_bytes,
                    "cached_locally": present,
                    "license": spec.license_name,
                    "required_for": list(spec.required_for),
                }
            )

        preflight = None
        if self.paths.manifest_cache_file.exists():
            try:
                preflight = json.loads(self.paths.manifest_cache_file.read_text(encoding="utf-8"))
            except Exception:
                preflight = None

        return {
            "token_configured": self.get_saved_token() is not None,
            "birefnet_cached": birefnet_ready,
            "birefnet_size_bytes": birefnet_spec.size_bytes,
            "worker_bundle_cached": self.paths.worker_bundle_file.exists(),
            "worker_bundle_size_bytes": (
                self.paths.worker_bundle_file.stat().st_size if self.paths.worker_bundle_file.exists() else 0
            ),
            "mirrored_checkpoints": mirrored,
            "mirrored_bytes": mirrored_bytes,
            "total_remote_3d_bytes": total_remote_bytes,
            "preflight": preflight,
        }

    async def verify_preflight(self, token_override: str | None = None) -> dict[str, Any]:
        token = token_override if token_override is not None else self.get_saved_token()
        return await asyncio.to_thread(self._verify_preflight_sync, token)

    def _verify_preflight_sync(self, token: str | None) -> dict[str, Any]:
        api = HfApi(token=token or None)
        username: str | None = None
        if token:
            who = api.whoami(token=token)
            username = who.get("name")

        repos_checked: dict[str, dict[str, Any]] = {}
        verified_files: list[dict[str, Any]] = []
        errors: list[str] = []

        by_repo: dict[str, list[CheckpointSpec]] = {}
        for spec in CHECKPOINT_MANIFEST:
            by_repo.setdefault(spec.repo_id, []).append(spec)

        for repo_id, specs in by_repo.items():
            try:
                info = api.model_info(repo_id=repo_id, files_metadata=True)
                sibling_map = {s.rfilename: s for s in (info.siblings or [])}
                repos_checked[repo_id] = {"accessible": True, "gated": bool(getattr(info, "gated", False))}
                for spec in specs:
                    sib = sibling_map.get(spec.repo_filename)
                    if sib is None:
                        errors.append(f"Missing {spec.repo_filename} in {repo_id}")
                        continue
                    remote_size = getattr(sib, "size", None)
                    lfs = getattr(sib, "lfs", None)
                    remote_sha = getattr(lfs, "sha256", None) if lfs else None
                    if isinstance(lfs, dict):
                        remote_sha = lfs.get("sha256") or lfs.get("oid")
                    size_ok = remote_size is None or int(remote_size) == spec.size_bytes
                    sha_ok = remote_sha is None or remote_sha == spec.sha256
                    if not size_ok:
                        errors.append(
                            f"Size mismatch for {repo_id}/{spec.repo_filename}: expected {spec.size_bytes}, got {remote_size}"
                        )
                    if not sha_ok:
                        errors.append(
                            f"SHA256 mismatch for {repo_id}/{spec.repo_filename}: expected {spec.sha256}, got {remote_sha}"
                        )
                    verified_files.append(
                        {
                            "key": spec.key,
                            "repo_id": repo_id,
                            "filename": spec.repo_filename,
                            "size_bytes": spec.size_bytes,
                            "sha256": spec.sha256,
                            "verified": size_ok and sha_ok,
                        }
                    )
            except Exception as exc:
                repos_checked[repo_id] = {"accessible": False, "error": str(exc)}
                errors.append(f"Cannot access {repo_id}: {exc}")

        report = {
            "ok": len(errors) == 0,
            "authenticated_user": username,
            "checked_at": time.time(),
            "repos": repos_checked,
            "files": verified_files,
            "errors": errors,
        }
        self.paths.manifest_cache_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report

    async def ensure_birefnet_cached(
        self, progress_cb: Callable[[int, int, float], None] | None = None
    ) -> Path:
        if self.is_birefnet_cached():
            spec = next(s for s in CHECKPOINT_MANIFEST if s.key == "birefnet")
            if progress_cb:
                progress_cb(spec.size_bytes, spec.size_bytes, 0.0)
            return self.get_birefnet_local_path()
        return await asyncio.to_thread(self._download_spec_sync, "birefnet", self.get_birefnet_local_path(), progress_cb)

    async def mirror_all_3d_checkpoints(
        self, progress_cb: Callable[[str, int, int, float], None] | None = None
    ) -> list[str]:
        downloaded: list[str] = []
        for spec in CHECKPOINT_MANIFEST:
            if spec.key == "birefnet":
                continue
            dest = self.mirrored_checkpoint_path(spec)
            if dest.exists() and dest.stat().st_size == spec.size_bytes:
                downloaded.append(spec.key)
                continue

            def _item_cb(done: int, total: int, mbps: float, k: str = spec.key) -> None:
                if progress_cb:
                    progress_cb(k, done, total, mbps)

            await asyncio.to_thread(self._download_spec_sync, spec.key, dest, _item_cb)
            downloaded.append(spec.key)
        return downloaded

    def _download_spec_sync(
        self,
        spec_key: str,
        dest_path: Path,
        progress_cb: Callable[[int, int, float], None] | None = None,
    ) -> Path:
        spec = next(s for s in CHECKPOINT_MANIFEST if s.key == spec_key)
        token = self.get_saved_token()
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.monotonic()

        os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
        cached_file = Path(
            hf_hub_download(
                repo_id=spec.repo_id,
                filename=spec.repo_filename,
                token=token,
                cache_dir=str(self.paths.cache_dir / "hf_hub"),
            )
        )

        # Verify exact byte size and SHA256 before promoting to destination
        actual_size = cached_file.stat().st_size
        if actual_size != spec.size_bytes:
            raise RuntimeError(
                f"Downloaded {spec.local_filename} size {actual_size} does not match pinned {spec.size_bytes}"
            )

        hasher = hashlib.sha256()
        tmp_dest = dest_path.with_suffix(dest_path.suffix + ".part")
        copied = 0
        with cached_file.open("rb") as src, tmp_dest.open("wb") as dst:
            while True:
                buf = src.read(8 * 1024 * 1024)
                if not buf:
                    break
                hasher.update(buf)
                dst.write(buf)
                copied += len(buf)
                if progress_cb:
                    elapsed = max(time.monotonic() - t0, 1e-3)
                    progress_cb(copied, spec.size_bytes, (copied / 1_000_000.0) / elapsed)

        digest = hasher.hexdigest()
        if digest != spec.sha256:
            tmp_dest.unlink(missing_ok=True)
            raise RuntimeError(
                f"SHA256 verification failed for {spec.local_filename}: expected {spec.sha256}, got {digest}"
            )

        tmp_dest.replace(dest_path)
        self._cleanup_hf_hub_duplicate(cached_file, dest_path)
        return dest_path

    def _cleanup_hf_hub_duplicate(self, cached_file: Path, dest_path: Path) -> None:
        """Remove redundant hf_hub snapshot/blob copy once destination is SHA256-verified."""
        hf_hub_root = (self.paths.cache_dir / "hf_hub").resolve()
        try:
            dest_stat = dest_path.stat()
            resolved_blob = cached_file.resolve()
            targets = [cached_file]
            if resolved_blob != cached_file:
                targets.append(resolved_blob)
            for t in targets:
                try:
                    t_abs = t.resolve() if not t.is_symlink() else t.parent.resolve()
                    if hf_hub_root not in t_abs.parents and t_abs != hf_hub_root:
                        continue
                    if not t.is_symlink() and t.exists() and t.stat().st_ino == dest_stat.st_ino:
                        continue
                    t.unlink(missing_ok=True)
                except OSError:
                    pass
            # Prune empty directories left in hf_hub
            if hf_hub_root.exists():
                for d in sorted(
                    (p for p in hf_hub_root.rglob("*") if p.is_dir()),
                    key=lambda p: len(p.parts),
                    reverse=True,
                ):
                    try:
                        if not any(d.iterdir()):
                            d.rmdir()
                    except OSError:
                        pass
        except OSError:
            pass
