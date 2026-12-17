from __future__ import annotations

import asyncio
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any

WORKSPACE = Path("/content/openmesh") if Path("/content").exists() else Path("/tmp/openmesh")
WORKER_ROOT = WORKSPACE / "openmesh_worker"
COMFY_DIR = WORKER_ROOT / "ComfyUI"
SUPERVISOR_DIR = WORKER_ROOT / "supervisor"
JOBS_DIR = WORKSPACE / "jobs"
COMFY_HTTP = "http://127.0.0.1:8188"
COMFY_WS = "ws://127.0.0.1:8188/ws"

if str(SUPERVISOR_DIR) not in sys.path:
    sys.path.insert(0, str(SUPERVISOR_DIR))

from workflow_builder import (  # noqa: E402
    build_comfy_workflow,
    build_direct3d_refine_workflow,
    build_reprocess_workflow,
    resolve_geometry_settings,
    workflow_stage_labels,
)


class EventJournal:
    """Append-only sequence-numbered JSONL event journal enabling lossless Issue #220 CLI re-attachment."""

    def __init__(self, job_dir: Path) -> None:
        self.job_dir = job_dir
        self.events_file = job_dir / "events.jsonl"
        self.state_file = job_dir / "state.json"
        self._seq = 0
        if self.events_file.exists():
            for line in self.events_file.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    try:
                        self._seq = max(self._seq, int(json.loads(line).get("seq", 0)))
                    except Exception:
                        pass

    def emit(self, event_type: str, message: str, **payload: Any) -> int:
        self._seq += 1
        record = {
            "seq": self._seq,
            "ts": time.time(),
            "type": event_type,
            "message": message,
            **payload,
        }
        with self.events_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
            f.flush()
        return self._seq

    def save_state(self, **fields: Any) -> dict[str, Any]:
        state: dict[str, Any] = {}
        if self.state_file.exists():
            try:
                state = json.loads(self.state_file.read_text(encoding="utf-8"))
            except Exception:
                state = {}
        state.update(fields)
        state["updated_at"] = time.time()
        tmp = self.state_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
        os.replace(tmp, self.state_file)
        return state

    def load_state(self) -> dict[str, Any]:
        if not self.state_file.exists():
            return {}
        try:
            return json.loads(self.state_file.read_text(encoding="utf-8"))
        except Exception:
            return {}


def _probe_hw() -> dict[str, Any]:
    hw: dict[str, Any] = {}
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=4,
        ).strip()
        if out:
            p = [x.strip() for x in out.splitlines()[0].split(",")]
            hw["gpu_name"] = p[0]
            hw["gpu_util_pct"] = int(float(p[1]))
            hw["vram_used_mb"] = int(float(p[2]))
            hw["vram_total_mb"] = int(float(p[3]))
    except Exception:
        pass
    try:
        mi = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                mi[k.strip()] = int(v.strip().split()[0])
        tot = mi.get("MemTotal", 0)
        avail = mi.get("MemAvailable", 0)
        hw["ram_total_mb"] = tot // 1024
        hw["ram_used_mb"] = max(0, (tot - avail) // 1024)
    except Exception:
        pass
    return hw


def _normalize_prompt_id(value: str | None) -> str | None:
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    if not stripped:
        return None
    try:
        return str(uuid.UUID(stripped))
    except (ValueError, AttributeError, TypeError):
        return None


def _resolve_prompt_id(spec: dict[str, Any], state: dict[str, Any]) -> str:
    return (
        _normalize_prompt_id(state.get("prompt_id"))
        or _normalize_prompt_id(spec.get("prompt_id"))
        or str(uuid.uuid4())
    )


def _comfy_request(path: str, *, method: str = "GET", body: dict | None = None, timeout: float = 20.0) -> Any:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(f"{COMFY_HTTP}{path}", data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
        return json.loads(raw) if raw.strip() else {}


def _pid_alive(pid: int | None) -> bool:
    if not pid or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(8 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


async def _ensure_checkpoints_on_vm(
    checkpoints: list[dict[str, Any]],
    hf_token: str | None,
    journal: EventJournal,
    cancel_flag: Path,
) -> list[str]:
    """Ensure required BF16 checkpoints exist in ComfyUI/models; emit authentic byte progress & cache status."""
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    from huggingface_hub import hf_hub_download

    ready_names: list[str] = []
    hf_cache_dir = WORKSPACE / "hf_cache"
    hf_cache_dir.mkdir(parents=True, exist_ok=True)

    for spec in checkpoints:
        if cancel_flag.exists():
            raise InterruptedError("Job cancelled during checkpoint preparation.")

        subdir = spec["comfy_subdir"]
        fname = spec["local_filename"]
        expected_size = int(spec["size_bytes"])
        expected_sha = spec["sha256"]
        repo_id = spec["repo_id"]
        repo_filename = spec["repo_filename"]

        dest = COMFY_DIR / "models" / subdir / fname
        dest.parent.mkdir(parents=True, exist_ok=True)

        if dest.exists() and dest.stat().st_size == expected_size:
            journal.emit(
                "checkpoint_ready",
                f"Using cached BF16 checkpoint {fname}",
                filename=fname,
                cache_status="HIT",
                size_bytes=expected_size,
            )
            ready_names.append(fname)
            continue

        journal.emit(
            "download_started",
            f"Restoring {fname} ({expected_size / 1e9:.2f} GB) from Hugging Face ({repo_id})",
            filename=fname,
            cache_status="MISS",
            bytes_done=0,
            bytes_total=expected_size,
        )

        t0 = time.monotonic()
        done_evt = asyncio.Event()
        dl_result: dict[str, Any] = {}

        def _dl() -> None:
            try:
                p = hf_hub_download(
                    repo_id=repo_id,
                    filename=repo_filename,
                    token=hf_token or None,
                    cache_dir=str(hf_cache_dir),
                )
                dl_result["path"] = Path(p)
            except Exception as exc:
                dl_result["error"] = exc
            finally:
                done_evt.set()

        loop = asyncio.get_running_loop()
        fut = loop.run_in_executor(None, _dl)

        # Monitor live bytes written inside hf_cache blobs while hf_transfer downloads
        blobs_dir = hf_cache_dir / f"models--{repo_id.replace('/', '--')}" / "blobs"
        while not done_evt.is_set():
            if cancel_flag.exists():
                raise InterruptedError("Job cancelled during checkpoint download.")
            await asyncio.sleep(1.5)
            cur_bytes = 0
            if blobs_dir.exists():
                for bf in blobs_dir.iterdir():
                    try:
                        if bf.name.startswith(expected_sha) or bf.suffix in (".incomplete", ""):
                            cur_bytes = max(cur_bytes, bf.stat().st_size)
                    except OSError:
                        pass
            if cur_bytes > 0:
                cur_bytes = min(cur_bytes, expected_size)
                elapsed = max(time.monotonic() - t0, 1e-3)
                journal.emit(
                    "download_progress",
                    f"Downloading {fname}: {cur_bytes / 1e9:.2f} / {expected_size / 1e9:.2f} GB",
                    filename=fname,
                    bytes_done=cur_bytes,
                    bytes_total=expected_size,
                    speed_mbps=round((cur_bytes / 1_000_000.0) / elapsed, 2),
                )

        await fut
        if "error" in dl_result:
            raise RuntimeError(f"Failed downloading {repo_id}/{repo_filename}: {dl_result['error']}")

        downloaded_path: Path = dl_result["path"]
        dl_elapsed = max(time.monotonic() - t0, 1e-3)
        dl_mbps = round((expected_size / 1_000_000.0) / dl_elapsed, 2)

        actual_size = downloaded_path.stat().st_size
        if actual_size != expected_size:
            raise RuntimeError(f"Size mismatch on {fname}: expected {expected_size}, got {actual_size}")

        journal.emit("verifying_checkpoint", f"Verifying SHA256 integrity of {fname}...", filename=fname)
        actual_sha = await asyncio.to_thread(_sha256_file, downloaded_path)
        if actual_sha != expected_sha:
            raise RuntimeError(f"SHA256 mismatch on {fname}: expected {expected_sha}, got {actual_sha}")

        # Symlink or move into ComfyUI/models/<subdir>/<fname> to avoid doubling disk usage
        if dest.exists() or dest.is_symlink():
            dest.unlink()
        os.symlink(str(downloaded_path.resolve()), str(dest))

        journal.emit(
            "checkpoint_ready",
            f"Verified {fname} ({dl_mbps:.1f} MB/s)",
            filename=fname,
            cache_status="DOWNLOADED",
            size_bytes=expected_size,
            speed_mbps=dl_mbps,
        )
        ready_names.append(fname)

    return ready_names


async def _run_job_async(job_file: Path) -> None:
    import aiohttp

    spec = json.loads(job_file.read_text(encoding="utf-8"))
    job_id: str = spec["job_id"]
    model_id: str = spec["model"]
    params: dict[str, Any] = spec.get("params") or {}
    checkpoints: list[dict[str, Any]] = spec["checkpoints"]
    hf_token: str | None = spec.get("hf_token")
    cutout_src = Path(spec["remote_cutout_path"])

    job_dir = JOBS_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    cancel_flag = job_dir / "cancel.flag"
    telemetry_path = job_dir / "telemetry.json"
    journal = EventJournal(job_dir)

    journal.save_state(status="RUNNING", pid=os.getpid(), job_id=job_id, model=model_id)
    stop_hw = asyncio.Event()
    workflow_mode = str(spec.get("workflow_mode") or "generate")
    resume_from_stage = spec.get("resume_from_stage")
    cache_only = workflow_mode == "reprocess" or resume_from_stage == "stage4_intermediates"
    pipeline_label = "Stage 4 cache re-bake" if cache_only else "BF16 pipeline"
    journal.emit("job_started", f"Starting {model_id.upper()} {pipeline_label}", model=model_id)
    checkpoint_compression = str(spec.get("checkpoint_compression") or "zstd")
    cache_dir = str(spec.get("checkpoint_dir") or (job_dir / "checkpoints"))
    source_cache_dir = str(spec.get("source_cache_dir") or cache_dir)
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    emitted_checkpoints: set[str] = set()

    def _scan_and_emit_checkpoints() -> None:
        cdir = Path(cache_dir)
        if not cdir.exists():
            return
        for meta_file in sorted(cdir.glob("*.meta.json")):
            try:
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
                stage = str(meta.get("stage") or "")
                if not stage or stage in emitted_checkpoints:
                    continue
                if resume_from_stage and stage == resume_from_stage:
                    # Do not re-emit the input checkpoint we just uploaded to resume from
                    emitted_checkpoints.add(stage)
                    continue
                emitted_checkpoints.add(stage)
                journal.emit(
                    "stage_checkpoint_ready",
                    f"Checkpoint ready: {stage} ({meta.get('compressed_bytes', 0) / 1_000_000:.2f} MB, {meta.get('compression', 'zstd')})",
                    **meta,
                )
            except Exception:
                pass

    async def _hw_poller() -> None:
        while not stop_hw.is_set():
            hw = await asyncio.to_thread(_probe_hw)
            if hw:
                journal.emit("telemetry", "Hardware telemetry", hardware=hw)
            _scan_and_emit_checkpoints()
            try:
                await asyncio.wait_for(stop_hw.wait(), timeout=2.0)
            except asyncio.TimeoutError:
                pass

    hw_task = asyncio.create_task(_hw_poller())

    try:
        source_cache = spec.get("source_cache")
        if source_cache:
            cache_file = Path(source_cache_dir) / Path(source_cache["filename"]).name
            if not cache_file.is_file() or await asyncio.to_thread(_sha256_file, cache_file) != source_cache["sha256"]:
                raise RuntimeError("The restored Stage 4 cache is missing or failed its checksum on this worker. Retry to transfer it again.")

        # 1. Restore required BF16 checkpoints (skip when reprocessing/resuming purely from stage4)
        if cache_only:
            ready_ckpts = []
        else:
            ready_ckpts = await _ensure_checkpoints_on_vm(checkpoints, hf_token, journal, cancel_flag)

        # 2. Place approved cutout (and optional multiview cutouts) in ComfyUI/input/
        comfy_in = COMFY_DIR / "input"
        comfy_in.mkdir(parents=True, exist_ok=True)
        input_name = f"{job_id}.png"
        if cutout_src.exists():
            shutil.copy2(cutout_src, comfy_in / input_name)

        extra_view_images: dict[str, str] = {}
        for view_key, view_src_str in (spec.get("extra_view_paths") or {}).items():
            if view_src_str and Path(view_src_str).exists():
                vname = f"{job_id}_{view_key}.png"
                shutil.copy2(Path(view_src_str), comfy_in / vname)
                extra_view_images[view_key] = vname

        # 3. Query live ComfyUI /object_info and construct verified BF16 prompt graph
        object_info = await asyncio.to_thread(_comfy_request, "/object_info")
        output_prefix = f"3d/{job_id}"

        if model_id == "pixal3d_multiview":
            unet_ckpt = "pixal3d_multiview_bf16.safetensors"
        elif model_id == "pixal3d":
            unet_ckpt = "pixal3d_bf16.safetensors"
        else:
            unet_ckpt = "trellis_2_bf16.safetensors"

        diffusion_checkpoint = unet_ckpt
        if cache_only:
            diffusion_checkpoint = ""
            prompt_graph = build_reprocess_workflow(
                cache_dir=source_cache_dir,
                output_prefix=output_prefix,
                telemetry_path=str(telemetry_path),
                params=params,
                object_info=object_info,
            )
        elif workflow_mode == "direct3d_refine":
            prompt_graph = build_direct3d_refine_workflow(
                cache_dir=source_cache_dir,
                input_image_name=input_name,
                output_prefix=output_prefix,
                telemetry_path=str(telemetry_path),
                params=params,
                object_info=object_info,
                start_resolution=int(params.get("direct3d_start_resolution", 1024)),
                upsample_1536=bool(params.get("direct3d_upsample_1536", False)),
            )
            diffusion_checkpoint = prompt_graph["82"]["inputs"]["unet_name"]
        else:
            prompt_graph = build_comfy_workflow(
                model_id=model_id,
                input_image_name=input_name,
                output_prefix=output_prefix,
                telemetry_path=str(telemetry_path),
                params=params,
                object_info=object_info,
                extra_view_images=extra_view_images or None,
                cache_dir=cache_dir,
                checkpoint_dir=cache_dir,
                checkpoint_compression=checkpoint_compression,
                resume_from_stage=resume_from_stage,
            )

        # Record what was submitted, including overrides and live schema-specific combo values.
        postprocess_settings = {
            name: {key: value for key, value in prompt_graph[node]["inputs"].items() if not isinstance(value, list)}
            for name, node in (("remesh", "60"), ("decimate", "62"), ("normals", "63"), ("unwrap", "64"))
            if node in prompt_graph
        }
        telemetry_path.write_text(
            json.dumps({
                "diffusion_checkpoint": diffusion_checkpoint,
                "model_id": model_id,
                "workflow_mode": workflow_mode,
                "geometry_profile": resolve_geometry_settings(params)["geometry_profile"],
                "postprocess_settings": postprocess_settings,
                "source_cache_sha256": source_cache["sha256"] if source_cache else None,
            }, indent=2),
            encoding="utf-8",
        )

        stage_labels = workflow_stage_labels(prompt_graph)
        client_id = f"openmesh_{job_id}"
        state = journal.load_state()
        prompt_id = _resolve_prompt_id(spec, state)
        journal.save_state(job_id=job_id, prompt_id=prompt_id, client_id=client_id)

        async with aiohttp.ClientSession() as session:
            async with session.ws_connect(f"{COMFY_WS}?clientId={client_id}", heartbeat=15.0) as ws:
                if not state.get("prompt_submitted"):
                    payload = {
                        "prompt": prompt_graph,
                        "client_id": client_id,
                        "prompt_id": prompt_id,
                    }
                    try:
                        resp = await asyncio.to_thread(_comfy_request, "/prompt", method="POST", body=payload)
                    except urllib.error.HTTPError as http_err:
                        err_body = http_err.read().decode("utf-8", errors="replace")
                        raise RuntimeError(f"ComfyUI rejected workflow prompt ({http_err.code}): {err_body}") from http_err

                    if isinstance(resp, dict):
                        resp_pid = _normalize_prompt_id(resp.get("prompt_id"))
                        if resp_pid:
                            prompt_id = resp_pid

                    journal.save_state(
                        prompt_submitted=True,
                        job_id=job_id,
                        prompt_id=prompt_id,
                        client_id=client_id,
                    )

                journal.emit(
                    "prompt_queued",
                    "Submitted workflow to headless ComfyUI execution engine",
                    prompt_id=prompt_id,
                    job_id=job_id,
                )

                execution_done = False
                while not execution_done:
                    if cancel_flag.exists():
                        await asyncio.to_thread(_comfy_request, "/interrupt", method="POST", body={})
                        raise InterruptedError("Cancelled by user.")

                    try:
                        msg = await asyncio.wait_for(ws.receive(), timeout=3.0)
                    except asyncio.TimeoutError:
                        # Check /history/{prompt_id} fallback in case execution finished concurrently
                        hist = await asyncio.to_thread(_comfy_request, f"/history/{prompt_id}")
                        if prompt_id in hist:
                            st = (hist[prompt_id].get("status") or {})
                            if st.get("status_str") == "error":
                                raise RuntimeError(f"ComfyUI execution error: {json.dumps(st.get('messages'))}")
                            if st.get("completed"):
                                execution_done = True
                        continue

                    if msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                        raise RuntimeError("Local WebSocket to ComfyUI closed unexpectedly.")
                    if msg.type != aiohttp.WSMsgType.TEXT:
                        continue

                    ev = json.loads(msg.data)
                    ev_type = ev.get("type")
                    data = ev.get("data") or {}
                    ev_pid = data.get("prompt_id")
                    if ev_pid and ev_pid != prompt_id:
                        continue

                    if ev_type == "execution_start":
                        journal.emit("comfy_execution_start", "ComfyUI started graph execution")
                    elif ev_type == "execution_cached":
                        cached_nodes = data.get("nodes") or []
                        if any(n in cached_nodes for n in ("20", "21", "22", "23", "24")):
                            journal.emit(
                                "models_warm_reused",
                                "Reusing warm BF16 models already loaded in ComfyUI memory",
                                cached_nodes=cached_nodes,
                            )
                    elif ev_type == "executing":
                        node_id = data.get("node")
                        if node_id is None:
                            execution_done = True
                        else:
                            stage_label = stage_labels.get(str(node_id), f"Executing Node #{node_id}")
                            journal.emit("stage_changed", stage_label, node_id=str(node_id), stage=stage_label)
                    elif ev_type == "progress":
                        val = int(data.get("value", 0))
                        mx = int(data.get("max", 0))
                        node_id = str(data.get("node", ""))
                        stage_label = stage_labels.get(node_id, "Sampling")
                        journal.emit(
                            "sampler_progress",
                            f"{stage_label}: step {val}/{mx}",
                            node_id=node_id,
                            stage=stage_label,
                            step=val,
                            total_steps=mx,
                        )
                    elif ev_type == "execution_error":
                        exc_type = data.get("exception_type") or "ExecutionError"
                        exc_msg = data.get("exception_message") or "Unknown ComfyUI node failure"
                        node_type = data.get("node_type") or data.get("node_id") or "unknown"
                        tb = "".join(data.get("traceback") or [])[-2000:]
                        is_oom = "outofmemory" in exc_type.lower() or "out of memory" in exc_msg.lower()
                        # Free transient VRAM activations while keeping model caches warm if possible
                        try:
                            await asyncio.to_thread(
                                _comfy_request,
                                "/free",
                                method="POST",
                                body={"unload_models": False, "free_memory": True},
                            )
                        except Exception:
                            pass
                        raise RuntimeError(
                            f"{'CUDA_OOM' if is_oom else exc_type} in {node_type}: {exc_msg}\n{tb}"
                        )

        # 4. Locate saved GLB output file
        out_3d_dir = COMFY_DIR / "output" / "3d"
        candidates = sorted(
            out_3d_dir.glob(f"{job_id}*.glb"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if not candidates:
            raise RuntimeError(f"ComfyUI completed without writing output GLB under {out_3d_dir}")

        src_glb = candidates[0]
        final_glb = job_dir / "master.glb"
        shutil.copy2(src_glb, final_glb)
        glb_size = final_glb.stat().st_size
        glb_sha = await asyncio.to_thread(_sha256_file, final_glb)

        worker_telemetry: dict[str, Any] = {}
        if telemetry_path.exists():
            try:
                worker_telemetry = json.loads(telemetry_path.read_text(encoding="utf-8"))
            except Exception:
                worker_telemetry = {}

        _scan_and_emit_checkpoints()

        journal.save_state(
            status="COMPLETED",
            remote_glb_path=str(final_glb),
            glb_size_bytes=glb_size,
            glb_sha256=glb_sha,
            loaded_checkpoints=ready_ckpts,
        )
        journal.emit(
            "job_completed",
            f"Generated {final_glb.name} ({glb_size / 1_000_000:.2f} MB)",
            remote_glb_path=str(final_glb),
            glb_size_bytes=glb_size,
            glb_sha256=glb_sha,
            worker_telemetry=worker_telemetry,
            loaded_checkpoints=ready_ckpts,
        )

    except InterruptedError as exc:
        journal.save_state(status="CANCELLED", error=str(exc))
        journal.emit("job_cancelled", str(exc))
    except Exception as exc:
        msg = str(exc)
        is_oom = "CUDA_OOM" in msg or "out of memory" in msg.lower()
        journal.save_state(status="FAILED", error=msg, is_oom=is_oom)
        journal.emit(
            "job_failed",
            msg.splitlines()[0] if msg else "Remote worker execution failed",
            error=msg,
            is_oom=is_oom,
        )
    finally:
        stop_hw.set()
        await hw_task


def cmd_start(job_file_str: str) -> dict[str, Any]:
    job_file = Path(job_file_str)
    spec = json.loads(job_file.read_text(encoding="utf-8"))
    job_id = spec["job_id"]
    spec_prompt_id = _normalize_prompt_id(spec.get("prompt_id")) or str(uuid.uuid4())
    job_dir = JOBS_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    journal = EventJournal(job_dir)
    state = journal.load_state()

    # Idempotency guard: never launch duplicate execution for the same job_id/prompt_id!
    if state.get("status") == "RUNNING" and _pid_alive(state.get("pid")):
        return {
            "started": False,
            "already_running": True,
            "pid": state.get("pid"),
            "prompt_id": state.get("prompt_id"),
        }
    if state.get("status") == "COMPLETED":
        return {"started": False, "already_terminal": True, "state": state}
    if state.get("status") in ("FAILED", "CANCELLED"):
        if state.get("prompt_id") == spec_prompt_id:
            return {"started": False, "already_terminal": True, "state": state}
        (job_dir / "cancel.flag").unlink(missing_ok=True)
        (job_dir / "events.jsonl").unlink(missing_ok=True)
        journal = EventJournal(job_dir)
        journal.save_state(error=None, is_oom=False, prompt_submitted=False)

    log_f = open(job_dir / "runner.log", "ab")
    proc = subprocess.Popen(
        [sys.executable, "-u", str(Path(__file__).resolve()), "run-detached", str(job_file)],
        stdin=subprocess.DEVNULL,
        stdout=log_f,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    journal.save_state(
        status="RUNNING",
        pid=proc.pid,
        job_id=job_id,
        prompt_id=spec_prompt_id,
        prompt_submitted=False,
    )
    return {"started": True, "pid": proc.pid, "job_id": job_id, "prompt_id": spec_prompt_id}


def cmd_cancel(job_id: str) -> dict[str, Any]:
    job_dir = JOBS_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    (job_dir / "cancel.flag").write_text(str(time.time()))
    state = EventJournal(job_dir).load_state()
    prompt_id = _normalize_prompt_id(state.get("prompt_id"))
    try:
        _comfy_request("/interrupt", method="POST", body={})
        if prompt_id:
            _comfy_request("/queue", method="POST", body={"delete": [prompt_id]})
    except Exception:
        pass
    return {"cancelled_requested": True, "job_id": job_id, "prompt_id": prompt_id}


def cmd_health() -> dict[str, Any]:
    comfy_ok = False
    comfy_error: str | None = None
    for attempt in range(2):
        try:
            _comfy_request("/system_stats", timeout=8.0)
            comfy_ok = True
            comfy_error = None
            break
        except Exception as exc:
            comfy_error = str(exc) or type(exc).__name__
            if attempt == 0:
                time.sleep(0.5)

    hw = _probe_hw()
    cached_models = []
    models_root = COMFY_DIR / "models"
    if models_root.exists():
        for p in models_root.rglob("*.safetensors"):
            cached_models.append(p.name)

    return {
        "comfy_healthy": comfy_ok,
        "comfy_error": comfy_error,
        "hardware": hw,
        "cached_models": sorted(cached_models),
    }


if __name__ == "__main__":
    action = sys.argv[1]
    if action == "start":
        print("__OM_RUNNER__:" + json.dumps(cmd_start(sys.argv[2])), flush=True)
    elif action == "run-detached":
        asyncio.run(_run_job_async(Path(sys.argv[2])))
    elif action == "cancel":
        print("__OM_RUNNER__:" + json.dumps(cmd_cancel(sys.argv[2])), flush=True)
    elif action == "health":
        print("__OM_RUNNER__:" + json.dumps(cmd_health()), flush=True)
