from __future__ import annotations

import asyncio
import re
import time
from typing import Any

from src.config import StudioPaths
from src.runtime.colab_cli import ColabCLI, ColabCLIError, build_colab_env, strip_ansi

_URL_RE = re.compile(r"https://accounts\.google\.com/\S+")


class GoogleAuthManager:
    """Manages interactive Google Sign-In via `google-colab-cli`'s remote OAuth2 copy-paste flow."""

    def __init__(self, paths: StudioPaths, cli: ColabCLI) -> None:
        self.paths = paths
        self.cli = cli
        self._lock = asyncio.Lock()
        self._pending_proc: asyncio.subprocess.Process | None = None
        self._pending_url: str | None = None
        self._pending_started_at: float | None = None

    async def get_status(self) -> dict[str, Any]:
        if not self.cli.is_installed():
            return {
                "cli_installed": False,
                "authenticated": False,
                "awaiting_code": False,
                "auth_url": None,
                "ccu_balance": None,
                "ccu_burn_rate_per_hour": None,
                "detail": "google-colab-cli binary ('colab') is not installed in PATH.",
            }

        if self._pending_proc is not None and self._pending_proc.returncode is None:
            return {
                "cli_installed": True,
                "authenticated": False,
                "awaiting_code": True,
                "auth_url": self._pending_url,
                "ccu_balance": None,
                "ccu_burn_rate_per_hour": None,
                "detail": "Waiting for Google verification code.",
            }

        try:
            usage = await self.cli.get_usage()
            return {
                "cli_installed": True,
                "authenticated": True,
                "awaiting_code": False,
                "auth_url": None,
                "ccu_balance": usage.balance,
                "ccu_burn_rate_per_hour": usage.burn_rate_per_hour,
                "raw_usage": usage.raw_text,
                "detail": "Signed in to Google Colab.",
            }
        except ColabCLIError as exc:
            # Fallback check with `colab sessions` in case `colab usage` endpoint experienced transient error
            if not exc.auth_required:
                try:
                    await self.cli.list_sessions()
                    return {
                        "cli_installed": True,
                        "authenticated": True,
                        "awaiting_code": False,
                        "auth_url": None,
                        "ccu_balance": None,
                        "ccu_burn_rate_per_hour": None,
                        "detail": "Signed in to Google Colab (usage metrics temporarily unavailable).",
                    }
                except ColabCLIError:
                    pass
            return {
                "cli_installed": True,
                "authenticated": False,
                "awaiting_code": False,
                "auth_url": None,
                "ccu_balance": None,
                "ccu_burn_rate_per_hour": None,
                "detail": "Sign in with Google required.",
            }

    async def start_login(self) -> dict[str, Any]:
        async with self._lock:
            # Check if already signed in
            current = await self.get_status()
            if current.get("authenticated"):
                return current

            await self._cleanup_pending()

            proc = await asyncio.create_subprocess_exec(
                self.cli.binary,
                "sessions",
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                env=build_colab_env(self.paths),
            )
            assert proc.stdout is not None
            collected = ""
            auth_url: str | None = None
            deadline = time.monotonic() + 20.0

            while time.monotonic() < deadline:
                try:
                    chunk = await asyncio.wait_for(proc.stdout.read(4096), timeout=1.0)
                except asyncio.TimeoutError:
                    chunk = b""
                if chunk:
                    collected += strip_ansi(chunk.decode("utf-8", errors="replace"))
                    m = _URL_RE.search(collected)
                    if m and ("enter the authorization code" in collected.lower() or "\n" in collected[m.end() :]):
                        auth_url = m.group(0).rstrip(").,'\"")
                        break
                elif proc.returncode is not None:
                    m = _URL_RE.search(collected)
                    if m:
                        auth_url = m.group(0).rstrip(").,'\"")
                    break

            if auth_url is None:
                if proc.returncode is None:
                    proc.kill()
                    await proc.wait()
                # Maybe it actually succeeded without needing auth
                if proc.returncode == 0:
                    return await self.get_status()
                raise ColabCLIError(f"Could not start Google OAuth flow. CLI output: {collected.strip()}")

            self._pending_proc = proc
            self._pending_url = auth_url
            self._pending_started_at = time.time()
            return {
                "cli_installed": True,
                "authenticated": False,
                "awaiting_code": True,
                "auth_url": auth_url,
                "detail": "Open the Google Sign-In link, authorize Colab CLI, and paste the verification code.",
            }

    async def submit_code(self, code: str) -> dict[str, Any]:
        cleaned = code.strip()
        if not cleaned:
            raise ValueError("Verification code cannot be empty.")

        async with self._lock:
            proc = self._pending_proc
            if proc is None or proc.returncode is not None:
                self._pending_proc = None
                self._pending_url = None
                raise ColabCLIError("No active Google Sign-In prompt. Please click 'Start Sign-In' again.")

            assert proc.stdin is not None and proc.stdout is not None
            try:
                proc.stdin.write((cleaned + "\n").encode("utf-8"))
                await proc.stdin.drain()
                proc.stdin.close()
                rest = await asyncio.wait_for(proc.stdout.read(), timeout=30.0)
                rc = await asyncio.wait_for(proc.wait(), timeout=10.0)
                out_text = strip_ansi(rest.decode("utf-8", errors="replace")).strip()
            finally:
                self._pending_proc = None
                self._pending_url = None
                self._pending_started_at = None
                if proc.returncode is None:
                    proc.kill()
                    await proc.wait()

            if rc != 0:
                raise ColabCLIError(f"Google Sign-In verification failed: {out_text or f'exit code {rc}'}")

        return await self.get_status()

    async def logout(self) -> dict[str, Any]:
        async with self._lock:
            await self._cleanup_pending()
            await self.cli.run(["logout"], timeout=20.0, check=False)
        return await self.get_status()

    async def _cleanup_pending(self) -> None:
        if self._pending_proc is not None:
            if self._pending_proc.returncode is None:
                self._pending_proc.kill()
                await self._pending_proc.wait()
            self._pending_proc = None
            self._pending_url = None
            self._pending_started_at = None
