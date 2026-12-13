from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, StreamingResponse

from src.api.schemas import (
    EnqueueJobRequest,
    GoogleVerifyRequest,
    HFTokenRequest,
    PrepareRequest,
    ReprocessCutoutRequest,
    RuntimeConnectRequest,
    RuntimeExtendRequest,
    SettingsUpdateRequest,
)
from src.assets.export_presets import EXPORT_PRESETS
from src.config import COMFYUI_COMMIT_SHA, COMFYUI_VERSION_TAG
from src.runtime.colab_cli import ColabCLIError
from src.runtime.manager import StudioManager

router = APIRouter(prefix="/api")


def get_manager(request: Request) -> StudioManager:
    return request.app.state.manager


@router.get("/bootstrap")
async def get_bootstrap_state(mgr: StudioManager = Depends(get_manager)) -> dict[str, Any]:
    google_status = await mgr.google_auth.get_status()
    return {
        "comfyui": {
            "version_tag": COMFYUI_VERSION_TAG,
            "commit_sha": COMFYUI_COMMIT_SHA,
        },
        "auth": {
            "google": google_status,
            "hf_token_configured": mgr.hf.get_saved_token() is not None,
        },
        "preparation": mgr.get_preparation_status(),
        "runtime": mgr.db.get_runtime(),
        "settings": mgr.db.get_settings(),
        "jobs": mgr.db.list_jobs(limit=100),
        "export_presets": [
            {
                "key": p.key,
                "label": p.label,
                "target_faces": p.target_faces,
                "max_texture_size": p.max_texture_size,
            }
            for p in EXPORT_PRESETS.values()
        ],
    }


@router.get("/events")
async def stream_events(request: Request, mgr: StudioManager = Depends(get_manager)) -> StreamingResponse:
    q = mgr.events.subscribe()

    async def _gen():
        try:
            initial = {
                "type": "snapshot",
                "data": {
                    "runtime": mgr.db.get_runtime(),
                    "settings": mgr.db.get_settings(),
                    "preparation": mgr.get_preparation_status(),
                },
            }
            yield f"data: {json.dumps(initial)}\n\n"
            while True:
                if await request.is_disconnected():
                    break
                try:
                    msg = await asyncio.wait_for(q.get(), timeout=15.0)
                    yield f"data: {json.dumps(msg)}\n\n"
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
        finally:
            mgr.events.unsubscribe(q)

    return StreamingResponse(
        _gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# --- Auth & Preparation ---
@router.get("/auth/google")
async def google_auth_status(mgr: StudioManager = Depends(get_manager)) -> dict[str, Any]:
    return await mgr.google_auth.get_status()


@router.post("/auth/google/start")
async def google_auth_start(mgr: StudioManager = Depends(get_manager)) -> dict[str, Any]:
    try:
        return await mgr.google_auth.start_login()
    except ColabCLIError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/auth/google/verify")
async def google_auth_verify(req: GoogleVerifyRequest, mgr: StudioManager = Depends(get_manager)) -> dict[str, Any]:
    try:
        return await mgr.google_auth.submit_code(req.code)
    except (ColabCLIError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/auth/google/logout")
async def google_auth_logout(mgr: StudioManager = Depends(get_manager)) -> dict[str, Any]:
    return await mgr.google_auth.logout()


@router.post("/auth/hf")
async def save_and_verify_hf(req: HFTokenRequest, mgr: StudioManager = Depends(get_manager)) -> dict[str, Any]:
    if req.token.strip():
        mgr.hf.save_token(req.token.strip())
    report = await mgr.hf.verify_preflight()
    if not report.get("ok"):
        raise HTTPException(status_code=400, detail="; ".join(report.get("errors") or ["HF verification failed"]))
    return {"ok": True, "preflight": report, "token_configured": mgr.hf.get_saved_token() is not None}


@router.delete("/auth/hf")
async def clear_hf_token(mgr: StudioManager = Depends(get_manager)) -> dict[str, Any]:
    mgr.hf.clear_token()
    return {"ok": True, "token_configured": False}


@router.post("/preparation/run")
async def trigger_preparation(
    req: PrepareRequest,
    bg: BackgroundTasks,
    mgr: StudioManager = Depends(get_manager),
) -> dict[str, Any]:
    if not mgr.get_preparation_status()["running"]:
        bg.add_task(mgr.prepare_local_environment, mirror_3d_weights=req.mirror_3d_weights)
    return mgr.get_preparation_status()


# --- Runtime & Settings ---
@router.post("/runtime/connect")
async def runtime_connect(req: RuntimeConnectRequest, mgr: StudioManager = Depends(get_manager)) -> dict[str, Any]:
    try:
        return await mgr.connect_runtime(req.gpu_type)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/runtime/disconnect")
async def runtime_disconnect(mgr: StudioManager = Depends(get_manager)) -> dict[str, Any]:
    try:
        return await mgr.disconnect_runtime(reason="Disconnected by user")
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post("/runtime/extend")
async def runtime_extend(req: RuntimeExtendRequest, mgr: StudioManager = Depends(get_manager)) -> dict[str, Any]:
    return mgr.extend_idle_timer(req.extra_seconds)


@router.patch("/settings")
async def patch_settings(req: SettingsUpdateRequest, mgr: StudioManager = Depends(get_manager)) -> dict[str, Any]:
    updates = {k: v for k, v in req.model_dump().items() if v is not None}
    return mgr.apply_settings_update(**updates)


# --- Jobs & Assets ---
@router.post("/jobs/upload")
async def upload_job(
    file: UploadFile = File(...),
    model: Literal["pixal3d", "trellis2"] = Form("pixal3d"),
    bg_mode: Literal["auto", "force", "skip"] = Form("auto"),
    params_json: str = Form("{}"),
    mgr: StudioManager = Depends(get_manager),
) -> dict[str, Any]:
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded image file is empty.")
    try:
        params = json.loads(params_json) if params_json else {}
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid params_json: {exc}") from exc

    try:
        return await mgr.upload_and_prepare_cutout(
            filename=file.filename or "reference.png",
            file_bytes=raw_bytes,
            model=model,
            bg_mode=bg_mode,
            params=params,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/jobs/{job_id}/reprocess-cutout")
async def reprocess_cutout(
    job_id: str,
    req: ReprocessCutoutRequest,
    mgr: StudioManager = Depends(get_manager),
) -> dict[str, Any]:
    try:
        return await mgr.reprocess_cutout(job_id, req.bg_mode)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/jobs/{job_id}/enqueue")
async def enqueue_job(
    job_id: str,
    req: EnqueueJobRequest,
    mgr: StudioManager = Depends(get_manager),
) -> dict[str, Any]:
    try:
        return mgr.approve_cutout_and_enqueue(job_id, model=req.model, params=req.params)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/jobs/{job_id}/cancel")
async def cancel_job(job_id: str, mgr: StudioManager = Depends(get_manager)) -> dict[str, Any]:
    try:
        return await mgr.cancel_job(job_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/jobs/{job_id}/events")
async def get_job_logs(job_id: str, mgr: StudioManager = Depends(get_manager)) -> dict[str, Any]:
    job = mgr.db.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return {"job_id": job_id, "events": mgr.db.get_job_events(job_id)}


@router.get("/jobs/{job_id}/source-image")
async def get_source_image(job_id: str, mgr: StudioManager = Depends(get_manager)) -> FileResponse:
    job = mgr.db.get_job(job_id)
    if not job or not Path(job["source_image_path"]).exists():
        raise HTTPException(status_code=404, detail="Source image not found")
    return FileResponse(job["source_image_path"])


@router.get("/jobs/{job_id}/cutout-image")
async def get_cutout_image(job_id: str, mgr: StudioManager = Depends(get_manager)) -> FileResponse:
    job = mgr.db.get_job(job_id)
    if not job or not job.get("cutout_image_path") or not Path(job["cutout_image_path"]).exists():
        raise HTTPException(status_code=404, detail="Cutout image not ready")
    return FileResponse(job["cutout_image_path"], media_type="image/png", headers={"Cache-Control": "no-cache"})


@router.post("/jobs/{job_id}/export/{preset_key}")
async def export_preset_glb(
    job_id: str,
    preset_key: str,
    mgr: StudioManager = Depends(get_manager),
) -> dict[str, Any]:
    try:
        return await mgr.create_derivative_export(job_id, preset_key)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/jobs/{job_id}/glb")
async def download_glb(
    job_id: str,
    variant: str = Query(default="master"),
    download: bool = Query(default=False),
    mgr: StudioManager = Depends(get_manager),
) -> FileResponse:
    job = mgr.db.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    stem = Path(job["source_filename"]).stem or job_id
    if variant == "master":
        glb_path_str = job.get("master_glb_path")
        dl_name = f"{stem}_{job['model']}_master_1M_4K.glb"
    else:
        deriv = (job.get("derivatives") or {}).get(variant)
        glb_path_str = deriv.get("path") if deriv else None
        dl_name = f"{stem}_{job['model']}_{variant}.glb"

    if not glb_path_str or not Path(glb_path_str).exists():
        raise HTTPException(status_code=404, detail=f"GLB variant '{variant}' not available")

    headers = {}
    if download:
        headers["Content-Disposition"] = f'attachment; filename="{dl_name}"'
    return FileResponse(glb_path_str, media_type="model/gltf-binary", headers=headers)
