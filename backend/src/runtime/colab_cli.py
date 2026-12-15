from __future__ import annotations

import asyncio
import os
import re
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import AsyncIterator

from src.config import StudioPaths


_ALLOCATION_LIMIT_PATTERNS = (
    "cannot connect to gpu backend",
    "usage limit",
    "too many sessions",
    "maximum number of",
    "quota",
    "resource exhausted",
    "no backend",
    "gpu unavailable",
    "limit exceeded",
    "concurrent session",
)


def is_allocation_limit_error(err: Exception | str) -> bool:
    low = str(err).lower()
    return any(pat in low for pat in _ALLOCATION_LIMIT_PATTERNS)


class ColabCLIError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        returncode: int = -1,
        stdout: str = "",
        stderr: str = "",
        auth_required: bool = False,
        allocation_limited: bool = False,
    ) -> None:
        super().__init__(message)
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr
        self.auth_required = auth_required
        self.allocation_limited = allocation_limited or is_allocation_limit_error(message)


@dataclass
class TransferMetrics:
    size_bytes: int
    elapsed_seconds: float
    speed_mbps: float  # MB/s (decimal megabytes/sec for clear UI display)


@dataclass
class UsageInfo:
    balance: float | None
    burn_rate_per_hour: float | None
    raw_text: str


def build_colab_env(paths: StudioPaths) -> dict[str, str]:
    env = os.environ.copy()
    env["HOME"] = str(paths.root / "home")
    env["XDG_CONFIG_HOME"] = str(paths.auth_dir / "xdg_config")
    env["XDG_DATA_HOME"] = str(paths.auth_dir / "xdg_data")
    env["PYTHON_KEYRING_BACKEND"] = "keyrings.alt.file.PlaintextKeyring"
    env["PYTHONUNBUFFERED"] = "1"
    env["NO_COLOR"] = "1"
    env["TERM"] = "dumb"
    env["COLUMNS"] = "2000"
    return env


_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def strip_ansi(text: str) -> str:
    return _ANSI_RE.sub("", text)


def _looks_like_auth_prompt(output: str) -> bool:
    low = output.lower()
    return (
        "applicationdefaultauthcode.html" in low
        or "accounts.google.com/o/oauth2" in low
        or "enter verification code" in low
        or "authorization code" in low
        or "not logged in" in low
        or "unauthenticated" in low
        or "eoferror" in low
    )


class ColabCLI:
    """Direct async wrapper over Google's official `colab` CLI (`google-colab-cli`)."""

    def __init__(self, paths: StudioPaths, binary: str = "colab") -> None:
        self.paths = paths
        self.binary = binary

    def is_installed(self) -> bool:
        return shutil.which(self.binary) is not None

    async def run(
        self,
        args: list[str],
        *,
        stdin_text: str | None = None,
        timeout: float = 120.0,
        check: bool = True,
    ) -> tuple[int, str, str]:
        proc = await asyncio.create_subprocess_exec(
            self.binary,
            *args,
            stdin=asyncio.subprocess.PIPE if stdin_text is not None else asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=build_colab_env(self.paths),
        )
        try:
            out_b, err_b = await asyncio.wait_for(
                proc.communicate(stdin_text.encode("utf-8") if stdin_text is not None else None),
                timeout=timeout,
            )
        except asyncio.TimeoutError:
            proc.kill()
            await proc.wait()
            raise ColabCLIError(f"Colab CLI timed out after {timeout:.0f}s running: colab {' '.join(args)}")

        stdout = strip_ansi(out_b.decode("utf-8", errors="replace"))
        stderr = strip_ansi(err_b.decode("utf-8", errors="replace"))
        rc = proc.returncode or 0
        combined = f"{stdout}\n{stderr}"

        if check and rc != 0:
            auth_req = _looks_like_auth_prompt(combined)
            alloc_lim = is_allocation_limit_error(combined)
            raise ColabCLIError(
                f"colab {' '.join(args)} exited with {rc}: {stderr.strip() or stdout.strip()}",
                returncode=rc,
                stdout=stdout,
                stderr=stderr,
                auth_required=auth_req,
                allocation_limited=alloc_lim,
            )
        return rc, stdout, stderr

    async def get_usage(self) -> UsageInfo:
        rc, out, err = await self.run(["usage"], timeout=30.0, check=False)
        combined = f"{out}\n{err}".strip()
        if rc != 0:
            raise ColabCLIError(
                f"Failed to query Colab usage: {combined}",
                returncode=rc,
                stdout=out,
                stderr=err,
                auth_required=_looks_like_auth_prompt(combined),
            )
        return parse_usage_output(combined)

    async def list_sessions(self) -> list[dict[str, str]]:
        rc, out, err = await self.run(["sessions"], timeout=30.0, check=False)
        combined = f"{out}\n{err}".strip()
        if rc != 0:
            raise ColabCLIError(
                f"Failed to list Colab sessions: {combined}",
                returncode=rc,
                stdout=out,
                stderr=err,
                auth_required=_looks_like_auth_prompt(combined),
            )
        return parse_sessions_output(out)

    async def has_session(self, session_name: str) -> bool:
        sessions = await self.list_sessions()
        for s in sessions:
            if s.get("name") == session_name or session_name in s.get("raw", "").split():
                return True
        return False

    async def get_status(self, session_name: str) -> str:
        _, out, err = await self.run(["status", "-s", session_name], timeout=30.0, check=True)
        return (out or err).strip()

    async def create_session(self, session_name: str, gpu: str) -> str:
        _, out, err = await self.run(["new", "-s", session_name, "--gpu", gpu], timeout=300.0, check=True)
        return f"{out}\n{err}".strip()

    async def stop_session_verified(self, session_name: str, *, max_attempts: int = 3) -> bool:
        """Stop a Colab runtime and confirm it disappears from `colab sessions`."""
        for attempt in range(1, max_attempts + 1):
            await self.run(["stop", "-s", session_name], timeout=60.0, check=False)
            await asyncio.sleep(1.5 * attempt)
            sessions = await self.list_sessions()
            still_present = any(
                s.get("name") == session_name or re.search(rf"\b{re.escape(session_name)}\b", s.get("raw", ""))
                for s in sessions
            )
            if not still_present:
                return True
        return False

    async def upload_file(self, session_name: str, local_path: Path, remote_path: str, *, timeout: float = 900.0) -> TransferMetrics:
        size = local_path.stat().st_size
        t0 = time.monotonic()
        await self.run(["upload", "-s", session_name, str(local_path), remote_path], timeout=timeout, check=True)
        elapsed = max(time.monotonic() - t0, 1e-3)
        speed_mbps = (size / 1_000_000.0) / elapsed
        return TransferMetrics(size_bytes=size, elapsed_seconds=elapsed, speed_mbps=speed_mbps)

    async def download_file(
        self,
        session_name: str,
        remote_path: str,
        local_path: Path,
        *,
        retries: int = 3,
        timeout: float = 900.0,
    ) -> TransferMetrics:
        local_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = local_path.with_suffix(local_path.suffix + ".part")
        last_err: Exception | None = None
        for attempt in range(1, retries + 1):
            if tmp_path.exists():
                tmp_path.unlink()
            t0 = time.monotonic()
            try:
                await self.run(["download", "-s", session_name, remote_path, str(tmp_path)], timeout=timeout, check=True)
                if not tmp_path.exists() or tmp_path.stat().st_size == 0:
                    raise ColabCLIError(f"Downloaded file {remote_path} is missing or empty")
                elapsed = max(time.monotonic() - t0, 1e-3)
                size = tmp_path.stat().st_size
                tmp_path.replace(local_path)
                return TransferMetrics(size_bytes=size, elapsed_seconds=elapsed, speed_mbps=(size / 1_000_000.0) / elapsed)
            except Exception as exc:
                last_err = exc
                if attempt < retries:
                    await asyncio.sleep(2.0 * attempt)
        raise ColabCLIError(f"Failed downloading {remote_path} after {retries} attempts: {last_err}")

    async def exec_python(self, session_name: str, code: str, *, timeout: float = 300.0) -> str:
        _, out, _ = await self.run(
            ["exec", "-s", session_name, "--timeout", "0"],
            stdin_text=code,
            timeout=timeout,
            check=True,
        )
        return out

    async def stream_exec_python(self, session_name: str, code: str) -> AsyncIterator[str]:
        """Stream stdout line-by-line from `colab exec --timeout 0`. Raises ColabCLIError if interrupted (Issue #220)."""
        proc = await asyncio.create_subprocess_exec(
            self.binary,
            "exec",
            "-s",
            session_name,
            "--timeout",
            "0",
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=build_colab_env(self.paths),
        )
        assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None
        proc.stdin.write(code.encode("utf-8"))
        await proc.stdin.drain()
        proc.stdin.close()

        try:
            while True:
                line_b = await proc.stdout.readline()
                if not line_b:
                    break
                yield strip_ansi(line_b.decode("utf-8", errors="replace")).rstrip("\r\n")
            err_b = await proc.stderr.read()
            rc = await proc.wait()
            if rc != 0:
                stderr = strip_ansi(err_b.decode("utf-8", errors="replace"))
                raise ColabCLIError(
                    f"colab exec stream interrupted (rc={rc}): {stderr.strip()}",
                    returncode=rc,
                    stderr=stderr,
                )
        finally:
            if proc.returncode is None:
                proc.kill()
                await proc.wait()


def parse_usage_output(text: str) -> UsageInfo:
    """Extract compute-unit balance and burn rate from `colab usage` human/table output."""
    balance: float | None = None
    burn_rate: float | None = None

    for line in text.splitlines():
        low = line.lower()
        nums = [float(m.replace(",", "")) for m in re.findall(r"[-+]?\d+(?:,\d{3})*(?:\.\d+)?", line)]
        if not nums:
            continue
        if any(k in low for k in ("balance", "available", "remaining", "paid compute units", "total compute")):
            if balance is None:
                balance = nums[0]
        if any(k in low for k in ("burn", "rate", "/hr", "per hour", "consumption")):
            if burn_rate is None:
                burn_rate = nums[0]

    # Fallback: e.g. "Compute units: 84.52 (4.82/hr)"
    if balance is None:
        m = re.search(r"(\d+(?:\.\d+)?)\s*(?:compute units|ccu|cu)\b", text, re.IGNORECASE)
        if m:
            balance = float(m.group(1))
    if burn_rate is None:
        m = re.search(r"(\d+(?:\.\d+)?)\s*(?:cu|ccu|units?)?\s*(?:/|per\s+)h(?:our|r)?", text, re.IGNORECASE)
        if m:
            burn_rate = float(m.group(1))

    return UsageInfo(balance=balance, burn_rate_per_hour=burn_rate, raw_text=text)


def parse_sessions_output(text: str) -> list[dict[str, str]]:
    """Parse `colab sessions` output lines while filtering headers, borders, and 'no active sessions' banners."""
    sessions: list[dict[str, str]] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        low = line.lower()
        if any(
            skip in low
            for skip in (
                "no active",
                "no sessions",
                "0 sessions",
                "none found",
            )
        ):
            return []
        if low.startswith("[colab]"):
            continue
        if set(line) <= set("-=+─━│┌┐└┘├┤┬┴┼| "):
            continue
        bracket_m = re.match(r"^\[([^\]]+)\]\s+", line)
        if bracket_m:
            sessions.append({"name": bracket_m.group(1).strip(), "raw": line})
            continue
        # Strip table pipe borders if formatted as rich/ascii table
        cells = [c.strip() for c in re.split(r"[│|]|\s{2,}", line) if c.strip()]
        if not cells:
            continue
        first_low = cells[0].lower()
        if first_low in ("name", "session", "id", "session name", "status"):
            continue
        sessions.append({"name": cells[0], "raw": line})
    return sessions
