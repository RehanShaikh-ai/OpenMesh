from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

WORKSPACE = Path("/content/openmesh") if Path("/content").exists() else Path("/tmp/openmesh")
WORKER_ROOT = WORKSPACE / "openmesh_worker"
COMFY_DIR = WORKER_ROOT / "ComfyUI"
SUPERVISOR_DIR = WORKER_ROOT / "supervisor"
LOGS_DIR = WORKSPACE / "logs"
JOBS_DIR = WORKSPACE / "jobs"
PID_FILE = WORKSPACE / "comfyui.pid"
BUNDLE_SHA_FILE = WORKSPACE / "bundle.sha256"
BENCHMARK_FILE = WORKSPACE / "hf_speed_benchmark.json"
COMFY_URL = "http://127.0.0.1:8188"


def _comfy_healthy() -> bool:
    try:
        with urllib.request.urlopen(f"{COMFY_URL}/system_stats", timeout=2.5) as resp:
            return resp.status == 200
    except Exception:
        return False


def _gpu_and_mem_probe() -> dict:
    info: dict = {
        "gpu_name": None,
        "gpu_util_pct": 0,
        "vram_used_mb": 0,
        "vram_total_mb": 0,
        "ram_used_mb": 0,
        "ram_total_mb": 0,
    }
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
        if out:
            parts = [p.strip() for p in out.splitlines()[0].split(",")]
            if len(parts) >= 4:
                info["gpu_name"] = parts[0]
                info["gpu_util_pct"] = int(float(parts[1]))
                info["vram_used_mb"] = int(float(parts[2]))
                info["vram_total_mb"] = int(float(parts[3]))
    except Exception:
        pass

    try:
        meminfo = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                meminfo[k.strip()] = int(v.strip().split()[0])  # kB
        total_kb = meminfo.get("MemTotal", 0)
        avail_kb = meminfo.get("MemAvailable", 0)
        info["ram_total_mb"] = total_kb // 1024
        info["ram_used_mb"] = max(0, (total_kb - avail_kb) // 1024)
    except Exception:
        pass
    return info


def _extract_bundle(archive_path: Path, expected_sha256: str) -> bool:
    WORKSPACE.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    JOBS_DIR.mkdir(parents=True, exist_ok=True)

    if (
        COMFY_DIR.exists()
        and BUNDLE_SHA_FILE.exists()
        and BUNDLE_SHA_FILE.read_text().strip() == expected_sha256
    ):
        return False

    actual_sha = hashlib.sha256(archive_path.read_bytes()).hexdigest()
    if expected_sha256 and actual_sha != expected_sha256:
        raise RuntimeError(f"Uploaded worker_bundle.tar.zst SHA256 mismatch: expected {expected_sha256}, got {actual_sha}")

    if WORKER_ROOT.exists():
        # Preserve already-downloaded models directory across code updates!
        preserved_models = WORKSPACE / "_preserved_models"
        models_dir = COMFY_DIR / "models"
        if models_dir.exists():
            if preserved_models.exists():
                shutil.rmtree(preserved_models)
            shutil.move(str(models_dir), str(preserved_models))
        shutil.rmtree(WORKER_ROOT)
    else:
        preserved_models = None

    if shutil.which("zstd"):
        subprocess.run(["tar", "--zstd", "-xf", str(archive_path), "-C", str(WORKSPACE)], check=True)
    else:
        subprocess.run(["apt-get", "update", "-qq"], check=False)
        subprocess.run(["apt-get", "install", "-y", "-qq", "zstd"], check=True)
        subprocess.run(["tar", "--zstd", "-xf", str(archive_path), "-C", str(WORKSPACE)], check=True)

    if preserved_models is not None and preserved_models.exists():
        target_models = COMFY_DIR / "models"
        if target_models.exists():
            shutil.rmtree(target_models)
        shutil.move(str(preserved_models), str(target_models))

    for sub in ("diffusion_models", "clip_vision", "vae", "geometry_estimation", "background_removal"):
        (COMFY_DIR / "models" / sub).mkdir(parents=True, exist_ok=True)

    BUNDLE_SHA_FILE.write_text(actual_sha)
    return True


def _install_python_deps() -> float:
    t0 = time.monotonic()
    stamp = WORKSPACE / "deps_installed.stamp"
    if stamp.exists():
        return 0.0

    req_lines = []
    for raw in (COMFY_DIR / "requirements.txt").read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        pkg = line.split("=")[0].split(">")[0].split("<")[0].split("~")[0].strip().lower()
        # Keep Colab's pre-installed CUDA-enabled torch & torchvision intact
        if pkg in ("torch", "torchvision", "torchaudio"):
            continue
        req_lines.append(line)

    req_lines.extend(["huggingface_hub>=0.27.0", "hf_transfer"])
    filtered_req = WORKSPACE / "comfy_colab_requirements.txt"
    filtered_req.write_text("\n".join(req_lines) + "\n")

    if shutil.which("uv"):
        cmd = ["uv", "pip", "install", "--system", "--quiet", "-r", str(filtered_req)]
    else:
        cmd = [sys.executable, "-m", "pip", "install", "--quiet", "--disable-pip-version-check", "-r", str(filtered_req)]

    subprocess.run(cmd, check=True)
    stamp.write_text(str(time.time()))
    return time.monotonic() - t0


def _measure_hf_download_speed(hf_token: str | None) -> float | None:
    """Measure real Hugging Face -> Colab VM ingress throughput using a 16 MB range probe (never assumed)."""
    if BENCHMARK_FILE.exists():
        try:
            return float(json.loads(BENCHMARK_FILE.read_text())["hf_download_mbps"])
        except Exception:
            pass

    probe_url = "https://huggingface.co/Comfy-Org/Pixal3D/resolve/main/vae/trellis_2_texture_vae_bf16.safetensors"
    headers = {"Range": "bytes=0-16777215", "User-Agent": "OpenMeshStudio/1.0"}
    if hf_token:
        headers["Authorization"] = f"Bearer {hf_token}"

    req = urllib.request.Request(probe_url, headers=headers)
    t0 = time.monotonic()
    total = 0
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                total += len(chunk)
        elapsed = max(time.monotonic() - t0, 1e-3)
        mbps = round((total / 1_000_000.0) / elapsed, 2)
        BENCHMARK_FILE.write_text(json.dumps({"hf_download_mbps": mbps, "bytes": total, "elapsed": elapsed}))
        return mbps
    except Exception:
        return None


def _ensure_comfy_started() -> dict:
    if _comfy_healthy():
        return {"already_running": True}

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOGS_DIR / "comfyui.log"
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["HF_HUB_ENABLE_HF_TRANSFER"] = "1"

    log_f = open(log_path, "ab")
    proc = subprocess.Popen(
        [
            sys.executable,
            "-u",
            "main.py",
            "--listen",
            "127.0.0.1",
            "--port",
            "8188",
            "--disable-auto-launch",
        ],
        cwd=str(COMFY_DIR),
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=log_f,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    PID_FILE.write_text(str(proc.pid))

    deadline = time.monotonic() + 150.0
    while time.monotonic() < deadline:
        if _comfy_healthy():
            return {"already_running": False, "pid": proc.pid}
        if proc.poll() is not None:
            tail = log_path.read_text(errors="replace")[-3000:] if log_path.exists() else ""
            raise RuntimeError(f"Headless ComfyUI exited unexpectedly with code {proc.returncode}:\n{tail}")
        time.sleep(1.0)

    tail = log_path.read_text(errors="replace")[-3000:] if log_path.exists() else ""
    raise RuntimeError(f"Timed out waiting for headless ComfyUI on 127.0.0.1:8188:\n{tail}")


def bootstrap(archive_path: str, expected_sha256: str, hf_token: str | None = None) -> dict:
    t0 = time.monotonic()
    extracted = _extract_bundle(Path(archive_path), expected_sha256)
    deps_sec = _install_python_deps()
    hf_mbps = _measure_hf_download_speed(hf_token)
    comfy_info = _ensure_comfy_started()
    hw = _gpu_and_mem_probe()

    return {
        "ok": True,
        "workspace": str(WORKSPACE),
        "bundle_extracted": extracted,
        "deps_install_seconds": round(deps_sec, 2),
        "measured_hf_download_mbps": hf_mbps,
        "comfy": comfy_info,
        "hardware": hw,
        "bootstrap_total_seconds": round(time.monotonic() - t0, 2),
    }


if __name__ == "__main__":
    cfg = json.loads(sys.argv[1])
    res = bootstrap(
        archive_path=cfg["archive_path"],
        expected_sha256=cfg.get("expected_sha256", ""),
        hf_token=cfg.get("hf_token"),
    )
    print("__OM_BOOTSTRAP__:" + json.dumps(res), flush=True)
