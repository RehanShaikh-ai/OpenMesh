from __future__ import annotations

import asyncio
import base64
import json
import uuid
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, BackgroundTasks, Body, Depends, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, StreamingResponse

from src.api.schemas import (
    AutoOrientRequest,
    BatchApproveRequest,
    BulkJobActionRequest,
    CollectionSaveRequest,
    CollectionUpdateRequest,
    CompareJobsRequest,
    EnqueueJobRequest,
    ExportPresetRequest,
    GenerationPresetImportRequest,
    GenerationPresetSaveRequest,
    GoogleVerifyRequest,
    HFTokenRequest,
    IntermediateCacheCleanupRequest,
    JobLookSaveRequest,
    JobMetadataUpdateRequest,
    JobOverridesUpdateRequest,
    JobTransformSaveRequest,
    LocalRefineRequest,
    LookPresetSaveRequest,
    MaterialRefineRequest,
    MultiviewUpdateRequest,
    PoolConnectRequest,
    PrepareRequest,
    ReprocessCutoutRequest,
    ReprocessJobRequest,
    ResumeCheckpointRequest,
    RetryJobRequest,
    RuntimeConnectRequest,
    RuntimeExtendRequest,
    SettingsUpdateRequest,
    StorageCleanupRequest,
    TransparencyRepairRequest,
    WorkerConnectRequest,
)
from src.assets.storage_manager import cleanup_storage, get_storage_breakdown
from src.assets.export_presets import (
    DEFAULT_MESHOPT_TARGET_ERROR,
    DEFAULT_SIMPLIFICATION_BACKEND,
    EXPORT_PRESETS,
    SUPPORTED_SIMPLIFICATION_BACKENDS,
)
from src.config import COMFYUI_COMMIT_SHA, COMFYUI_VERSION_TAG, FORBIDDEN_QUANTIZED_PATTERNS
from src.preparation.multiview_prep import CANONICAL_SLOTS, slice_turnaround_sheet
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
        "workers": mgr.db.list_workers(),
        "intermediate_cache": mgr.intermediate_cache.get_cache_summary(),
        "settings": mgr.db.get_settings(),
        "jobs": [mgr.with_cache_availability(job) for job in mgr.db.list_jobs(limit=250)],
        "collections": mgr.db.list_collections(),
        "custom_look_presets": mgr.db.list_look_presets(),
        "custom_generation_presets": mgr.db.list_generation_presets(),
        "export_presets": [
            {
                "key": p.key,
                "label": p.label,
                "target_faces": p.target_faces,
                "max_texture_size": p.max_texture_size,
            }
            for p in EXPORT_PRESETS.values()
        ],
        "simplification_backends": list(SUPPORTED_SIMPLIFICATION_BACKENDS),
        "default_simplification_backend": DEFAULT_SIMPLIFICATION_BACKEND,
        "default_meshopt_target_error": DEFAULT_MESHOPT_TARGET_ERROR,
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
                    "workers": mgr.db.list_workers(),
                    "settings": mgr.db.get_settings(),
                    "preparation": mgr.get_preparation_status(),
                    "intermediate_cache": mgr.intermediate_cache.get_cache_summary(),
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


# --- Multi-Worker Pool ---
@router.get("/workers")
async def list_workers(mgr: StudioManager = Depends(get_manager)) -> dict[str, Any]:
    return {"workers": mgr.db.list_workers(), "runtime": mgr.db.get_runtime()}


@router.post("/workers/connect-pool")
async def connect_pool(req: PoolConnectRequest, mgr: StudioManager = Depends(get_manager)) -> dict[str, Any]:
    try:
        return await mgr.connect_pool(
            mode=req.mode,
            target_workers=req.target_workers,
            gpu_type=req.gpu_type,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/workers/disconnect-all")
async def disconnect_all_workers(mgr: StudioManager = Depends(get_manager)) -> dict[str, Any]:
    try:
        rt = await mgr.disconnect_all_workers(reason="Disconnected all workers by user")
        return {"runtime": rt, "workers": mgr.db.list_workers()}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post("/workers/{worker_id}/connect")
async def connect_single_worker(
    worker_id: str,
    req: WorkerConnectRequest = Body(default_factory=WorkerConnectRequest),
    mgr: StudioManager = Depends(get_manager),
) -> dict[str, Any]:
    try:
        w = await mgr.connect_worker(worker_id, req.gpu_type)
        return {"worker": w, "runtime": mgr.db.get_runtime()}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/workers/{worker_id}/disconnect")
async def disconnect_single_worker(worker_id: str, mgr: StudioManager = Depends(get_manager)) -> dict[str, Any]:
    try:
        w = await mgr.disconnect_worker(worker_id, reason="Disconnected by user")
        return {"worker": w, "runtime": mgr.db.get_runtime()}
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post("/workers/{worker_id}/reconnect")
async def reconnect_single_worker(worker_id: str, mgr: StudioManager = Depends(get_manager)) -> dict[str, Any]:
    try:
        w = await mgr.reconnect_worker(worker_id)
        return {"worker": w, "runtime": mgr.db.get_runtime()}
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.patch("/settings")
async def patch_settings(req: SettingsUpdateRequest, mgr: StudioManager = Depends(get_manager)) -> dict[str, Any]:
    updates = req.model_dump(exclude_unset=True)
    return mgr.apply_settings_update(**updates)


@router.post("/settings/reset-cu-tracking")
async def reset_cu_tracking(mgr: StudioManager = Depends(get_manager)) -> dict[str, Any]:
    return mgr.reset_cumulative_cu_tracking()


# --- Jobs & Assets ---
@router.post("/jobs/upload")
async def upload_job(
    file: UploadFile = File(...),
    model: Literal["pixal3d", "pixal3d_multiview", "trellis2"] = Form("pixal3d"),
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


@router.post("/jobs/upload-multiview")
async def upload_multiview_job(
    front: UploadFile = File(...),
    left: UploadFile | None = File(None),
    back: UploadFile | None = File(None),
    right: UploadFile | None = File(None),
    bg_mode: Literal["auto", "force", "skip"] = Form("auto"),
    params_json: str = Form("{}"),
    mgr: StudioManager = Depends(get_manager),
) -> dict[str, Any]:
    front_bytes = await front.read()
    if not front_bytes:
        raise HTTPException(status_code=400, detail="Front reference image is empty.")
    try:
        params = json.loads(params_json) if params_json else {}
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid params_json: {exc}") from exc

    extra_views: dict[str, tuple[str, bytes]] = {}
    for key, uf in (("left", left), ("back", back), ("right", right)):
        if uf is not None:
            b = await uf.read()
            if b:
                extra_views[key] = (uf.filename or f"{key}.png", b)

    try:
        return await mgr.upload_multiview_and_prepare_cutouts(
            front=(front.filename or "front.png", front_bytes),
            extra_views=extra_views,
            bg_mode=bg_mode,
            params=params,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/multiview/slice-turnaround")
async def slice_multiview_turnaround(
    file: UploadFile = File(...),
    layout: Literal["auto", "4x1", "2x2", "3x1", "2x1"] = Form("auto"),
) -> dict[str, Any]:
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded turnaround image is empty.")
    try:
        sliced = slice_turnaround_sheet(raw_bytes, layout=layout)
        return {
            "layout": layout,
            "slots": {
                slot: f"data:image/png;base64,{base64.b64encode(png_b).decode('ascii')}"
                for slot, png_b in sliced.items()
            },
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.patch("/jobs/{job_id}/multiview")
async def update_multiview_slots(
    job_id: str,
    req: MultiviewUpdateRequest,
    mgr: StudioManager = Depends(get_manager),
) -> dict[str, Any]:
    try:
        swap_pair = (req.swap_slots[0], req.swap_slots[1]) if req.swap_slots else None
        return await mgr.update_multiview_job(
            job_id,
            excluded_views=req.excluded_views,
            flipped_views=req.flipped_views,
            swap_slots=swap_pair,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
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
        return mgr.approve_cutout_and_enqueue(
            job_id,
            model=req.model,
            params=req.params,
            auto_postprocess=req.auto_postprocess,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/jobs/batch-upload")
async def batch_upload_jobs(
    files: list[UploadFile] = File(...),
    model: Literal["pixal3d", "pixal3d_multiview", "trellis2"] = Form("pixal3d"),
    bg_mode: Literal["auto", "force", "skip"] = Form("auto"),
    params_json: str = Form("{}"),
    auto_postprocess_json: str = Form("{}"),
    batch_name: str | None = Form(None),
    collection_id: str | None = Form(None),
    auto_approve: bool = Form(False),
    mgr: StudioManager = Depends(get_manager),
) -> dict[str, Any]:
    try:
        params = json.loads(params_json) if params_json else {}
        auto_pp = json.loads(auto_postprocess_json) if auto_postprocess_json else {}
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid JSON payload: {exc}") from exc

    file_pairs: list[tuple[str, bytes]] = []
    for uf in files:
        raw = await uf.read()
        if raw:
            file_pairs.append((uf.filename or "image.png", raw))
    if not file_pairs:
        raise HTTPException(status_code=400, detail="No non-empty image files uploaded.")

    try:
        return await mgr.batch_upload_and_prepare(
            files=file_pairs,
            model=model,
            bg_mode=bg_mode,
            params=params,
            batch_name=batch_name,
            collection_id=collection_id or None,
            auto_approve=auto_approve,
            auto_postprocess=auto_pp,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/jobs/batch-approve")
async def batch_approve_jobs(
    req: BatchApproveRequest,
    mgr: StudioManager = Depends(get_manager),
) -> dict[str, Any]:
    return mgr.batch_approve_and_enqueue(
        job_ids=req.job_ids,
        shared_model=req.shared_model,
        shared_params=req.shared_params,
        shared_auto_postprocess=req.shared_auto_postprocess,
        per_job_overrides=req.per_job_overrides,
    )


@router.patch("/jobs/{job_id}/overrides")
async def patch_job_overrides(
    job_id: str,
    req: JobOverridesUpdateRequest,
    mgr: StudioManager = Depends(get_manager),
) -> dict[str, Any]:
    try:
        return mgr.update_job_overrides(
            job_id,
            model=req.model,
            params=req.params,
            auto_postprocess=req.auto_postprocess,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/jobs/{job_id}/resume")
async def resume_job_checkpoint(
    job_id: str,
    req: ResumeCheckpointRequest = Body(default_factory=ResumeCheckpointRequest),
    mgr: StudioManager = Depends(get_manager),
) -> dict[str, Any]:
    try:
        return mgr.resume_job_from_checkpoint(job_id, force_stage=req.force_stage)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/cache/intermediates")
async def get_intermediate_cache_summary(mgr: StudioManager = Depends(get_manager)) -> dict[str, Any]:
    return mgr.intermediate_cache.get_cache_summary()


@router.post("/cache/intermediates/cleanup")
async def cleanup_intermediate_cache(
    req: IntermediateCacheCleanupRequest = Body(default_factory=IntermediateCacheCleanupRequest),
    mgr: StudioManager = Depends(get_manager),
) -> dict[str, Any]:
    s = mgr.db.get_settings()
    active_ids = mgr.cache_cleanup_protected_ids()
    try:
        res = mgr.intermediate_cache.cleanup_cache(
            mode=req.mode,
            retention_days=int(req.retention_days or s.get("intermediate_retention_days", 14)),
            max_cache_gb=float(req.max_cache_gb or s.get("intermediate_max_cache_gb", 20.0)),
            job_id=req.job_id,
            active_job_ids=active_ids,
            keep_stage4_only=req.keep_stage4_only,
        )
        mgr._broadcast_snapshot()
        mgr.broadcast_cache_cleanup(res["deleted_jobs"])
        return res
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/storage/breakdown")
async def storage_breakdown(mgr: StudioManager = Depends(get_manager)) -> dict[str, Any]:
    return await asyncio.to_thread(get_storage_breakdown, mgr.paths, mgr.db)


@router.post("/storage/cleanup")
async def storage_cleanup(
    req: StorageCleanupRequest = Body(default_factory=StorageCleanupRequest),
    mgr: StudioManager = Depends(get_manager),
) -> dict[str, Any]:
    active_ids = mgr.cache_cleanup_protected_ids()
    res = await asyncio.to_thread(
        cleanup_storage,
        mgr.paths,
        mgr.db,
        actions=list(req.actions),
        active_job_ids=active_ids,
        intermediate_cache=mgr.intermediate_cache,
    )
    mgr._broadcast_snapshot()
    mgr.broadcast_cache_cleanup(res["expired_intermediate_jobs"])
    return res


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


@router.get("/jobs/{job_id}/view-image/{slot}")
async def get_multiview_slot_image(
    job_id: str,
    slot: Literal["front", "left", "back", "right"],
    mgr: StudioManager = Depends(get_manager),
) -> FileResponse:
    job = mgr.db.get_job(job_id)
    if not job or slot not in CANONICAL_SLOTS:
        raise HTTPException(status_code=404, detail="Job or view slot not found")
    params = job.get("params") or {}
    if slot == "front":
        target = job.get("cutout_image_path") or job.get("source_image_path")
    else:
        mv_paths = params.get("_multiview_paths") or {}
        mv_sources = params.get("_multiview_sources") or {}
        target = mv_paths.get(slot) or mv_sources.get(slot)
    if not target or not Path(target).exists():
        raise HTTPException(status_code=404, detail=f"Image for slot '{slot}' not found")
    return FileResponse(target, media_type="image/png", headers={"Cache-Control": "no-cache"})


@router.post("/jobs/{job_id}/export/{preset_key}")
async def export_preset_glb(
    job_id: str,
    preset_key: str,
    req: ExportPresetRequest | None = Body(default=None),
    mgr: StudioManager = Depends(get_manager),
) -> dict[str, Any]:
    try:
        opts = req or ExportPresetRequest()
        return await mgr.create_derivative_export(
            job_id,
            preset_key,
            apply_transform=opts.apply_transform,
            apply_lookdev=opts.apply_lookdev,
            backend=opts.backend,
            target_error=opts.target_error,
            lock_border=opts.lock_border,
            preserve_uv_seams=opts.preserve_uv_seams,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/jobs/{job_id}/refine-local")
async def refine_local_hard_surface(
    job_id: str,
    req: LocalRefineRequest,
    mgr: StudioManager = Depends(get_manager),
) -> dict[str, Any]:
    try:
        return await mgr.refine_job_local(job_id, **req.model_dump())
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/jobs/{job_id}/reprocess")
async def reprocess_job_from_cache(
    job_id: str,
    req: ReprocessJobRequest,
    mgr: StudioManager = Depends(get_manager),
) -> dict[str, Any]:
    try:
        return mgr.reprocess_job_from_cache(job_id, req.params)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/jobs/{job_id}/compare")
async def compare_job_variants(
    job_id: str,
    req: CompareJobsRequest,
    mgr: StudioManager = Depends(get_manager),
) -> dict[str, Any]:
    try:
        return await mgr.compare_job_variants(
            job_id,
            other_job_id=req.other_job_id,
            variant_a=req.variant_a,
            variant_b=req.variant_b,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _safe_unlink_file(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


@router.get("/jobs/{job_id}/glb")
async def download_glb(
    job_id: str,
    background_tasks: BackgroundTasks,
    variant: str = Query(default="master"),
    download: bool = Query(default=False),
    apply_transform: bool = Query(default=False),
    apply_lookdev: bool = Query(default=False),
    mgr: StudioManager = Depends(get_manager),
) -> FileResponse:
    try:
        out_path, dl_name = await mgr.prepare_glb_for_serving(
            job_id,
            variant=variant,
            apply_transform=apply_transform,
            apply_lookdev=apply_lookdev,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    headers = {"Cache-Control": "no-store"}
    if download:
        headers["Content-Disposition"] = f'attachment; filename="{dl_name}"'
    if out_path.name.startswith("_export_"):
        background_tasks.add_task(_safe_unlink_file, out_path)
    return FileResponse(str(out_path), media_type="model/gltf-binary", headers=headers)


# --- Non-Destructive Look Development & Material Refinement ---
@router.get("/look-presets")
async def list_look_presets(mgr: StudioManager = Depends(get_manager)) -> list[dict[str, Any]]:
    return mgr.db.list_look_presets()


@router.post("/look-presets")
async def create_look_preset(
    req: LookPresetSaveRequest,
    mgr: StudioManager = Depends(get_manager),
) -> dict[str, Any]:
    preset_id = f"custom_{uuid.uuid4().hex[:10]}"
    return mgr.db.upsert_look_preset(
        preset_id=preset_id,
        name=req.name.strip(),
        description=req.description.strip(),
        config=req.config,
    )


@router.put("/look-presets/{preset_id}")
async def update_look_preset(
    preset_id: str,
    req: LookPresetSaveRequest,
    mgr: StudioManager = Depends(get_manager),
) -> dict[str, Any]:
    return mgr.db.upsert_look_preset(
        preset_id=preset_id,
        name=req.name.strip(),
        description=req.description.strip(),
        config=req.config,
    )


@router.delete("/look-presets/{preset_id}")
async def delete_look_preset(
    preset_id: str,
    mgr: StudioManager = Depends(get_manager),
) -> dict[str, Any]:
    deleted = mgr.db.delete_look_preset(preset_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Look preset not found")
    return {"ok": True, "id": preset_id}


@router.get("/jobs/{job_id}/look")
async def get_job_look(
    job_id: str,
    mgr: StudioManager = Depends(get_manager),
) -> dict[str, Any]:
    job = mgr.db.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    saved = mgr.db.get_job_look(job_id)
    if not saved:
        return {"job_id": job_id, "preset_id": "neutral_studio", "config": None, "updated_at": None}
    return saved


@router.put("/jobs/{job_id}/look")
async def save_job_look(
    job_id: str,
    req: JobLookSaveRequest,
    mgr: StudioManager = Depends(get_manager),
) -> dict[str, Any]:
    job = mgr.db.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return mgr.save_job_look_and_invalidate(job_id, preset_id=req.preset_id, config=req.config)


@router.delete("/jobs/{job_id}/look")
async def reset_job_look(
    job_id: str,
    mgr: StudioManager = Depends(get_manager),
) -> dict[str, Any]:
    job = mgr.db.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    mgr.delete_job_look_and_invalidate(job_id)
    return {"ok": True, "job_id": job_id}


@router.post("/jobs/{job_id}/refine-materials")
async def refine_job_materials(
    job_id: str,
    req: MaterialRefineRequest,
    mgr: StudioManager = Depends(get_manager),
) -> dict[str, Any]:
    try:
        return await mgr.refine_job_materials(job_id, req.model_dump())
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/jobs/{job_id}/repair-transparency")
async def repair_job_transparency(
    job_id: str,
    req: TransparencyRepairRequest,
    mgr: StudioManager = Depends(get_manager),
) -> dict[str, Any]:
    try:
        return await mgr.repair_job_transparency(
            job_id,
            transparency_mode=req.transparency_mode,
            include_derivatives=req.include_derivatives,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# --- Orientation & Non-Destructive Transform Tools ---
@router.get("/jobs/{job_id}/transform")
async def get_job_transform(job_id: str, mgr: StudioManager = Depends(get_manager)) -> dict[str, Any]:
    try:
        return await mgr.get_job_transform_state(job_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.put("/jobs/{job_id}/transform")
async def save_job_transform(
    job_id: str,
    req: JobTransformSaveRequest,
    mgr: StudioManager = Depends(get_manager),
) -> dict[str, Any]:
    job = mgr.db.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return mgr.save_job_transform_and_invalidate(job_id, req.model_dump())


@router.delete("/jobs/{job_id}/transform")
async def reset_job_transform(job_id: str, mgr: StudioManager = Depends(get_manager)) -> dict[str, Any]:
    job = mgr.db.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    mgr.delete_job_transform_and_invalidate(job_id)
    return {"ok": True, "job_id": job_id}


@router.post("/jobs/{job_id}/transform/auto-orient")
async def auto_orient_job(
    job_id: str,
    req: AutoOrientRequest | None = Body(default=None),
    mgr: StudioManager = Depends(get_manager),
) -> dict[str, Any]:
    opts = req or AutoOrientRequest()
    try:
        return await mgr.auto_orient_job(
            job_id,
            pivot_mode=opts.pivot_mode,
            normalize_scale=opts.normalize_scale,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# --- Generation Presets (Separate from Look Development) ---
def _validate_preset_params(params: dict[str, Any]) -> None:
    for v in params.values():
        if isinstance(v, str) and any(p in v.lower() for p in FORBIDDEN_QUANTIZED_PATTERNS):
            raise HTTPException(status_code=400, detail=f"Quantized model setting '{v}' is forbidden.")


@router.get("/generation-presets")
async def list_generation_presets(mgr: StudioManager = Depends(get_manager)) -> list[dict[str, Any]]:
    return mgr.db.list_generation_presets()


@router.post("/generation-presets")
async def create_generation_preset(
    req: GenerationPresetSaveRequest,
    mgr: StudioManager = Depends(get_manager),
) -> dict[str, Any]:
    _validate_preset_params(req.params)
    preset_id = f"gen_custom_{uuid.uuid4().hex[:10]}"
    created = mgr.db.upsert_generation_preset(
        preset_id=preset_id,
        name=req.name.strip(),
        description=req.description.strip(),
        compatible_models=list(req.compatible_models),
        params=req.params,
    )
    if req.set_as_default:
        mgr.apply_settings_update(default_generation_preset_id=preset_id)
    return created


@router.put("/generation-presets/{preset_id}")
async def update_generation_preset(
    preset_id: str,
    req: GenerationPresetSaveRequest,
    mgr: StudioManager = Depends(get_manager),
) -> dict[str, Any]:
    _validate_preset_params(req.params)
    updated = mgr.db.upsert_generation_preset(
        preset_id=preset_id,
        name=req.name.strip(),
        description=req.description.strip(),
        compatible_models=list(req.compatible_models),
        params=req.params,
    )
    if req.set_as_default:
        mgr.apply_settings_update(default_generation_preset_id=preset_id)
    return updated


@router.delete("/generation-presets/{preset_id}")
async def delete_generation_preset(
    preset_id: str,
    mgr: StudioManager = Depends(get_manager),
) -> dict[str, Any]:
    deleted = mgr.db.delete_generation_preset(preset_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Generation preset not found")
    mgr._broadcast_snapshot()
    return {"ok": True, "id": preset_id}


@router.post("/generation-presets/import")
async def import_generation_presets(
    req: GenerationPresetImportRequest,
    mgr: StudioManager = Depends(get_manager),
) -> list[dict[str, Any]]:
    imported: list[dict[str, Any]] = []
    for item in req.presets:
        _validate_preset_params(item.params)
        pid = f"gen_custom_{uuid.uuid4().hex[:10]}"
        created = mgr.db.upsert_generation_preset(
            preset_id=pid,
            name=item.name.strip(),
            description=item.description.strip(),
            compatible_models=list(item.compatible_models),
            params=item.params,
        )
        if item.set_as_default:
            mgr.apply_settings_update(default_generation_preset_id=pid)
        imported.append(created)
    return imported


# --- Asset Library & Collections ---
@router.patch("/jobs/{job_id}")
async def update_job_metadata(
    job_id: str,
    req: JobMetadataUpdateRequest,
    mgr: StudioManager = Depends(get_manager),
) -> dict[str, Any]:
    try:
        return mgr.update_job_library_metadata(
            job_id,
            display_name=req.display_name,
            clear_display_name=req.clear_display_name,
            is_favorite=req.is_favorite,
            is_archived=req.is_archived,
            collection_id=req.collection_id,
            clear_collection=req.clear_collection,
            asset_group_id=req.asset_group_id,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.delete("/jobs/{job_id}")
async def delete_job_record(
    job_id: str,
    mgr: StudioManager = Depends(get_manager),
) -> dict[str, Any]:
    try:
        return mgr.delete_job_and_files(job_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/jobs/bulk")
async def bulk_job_action(
    req: BulkJobActionRequest,
    mgr: StudioManager = Depends(get_manager),
) -> dict[str, Any]:
    try:
        return mgr.bulk_job_action(req.job_ids, req.action, collection_id=req.collection_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/jobs/{job_id}/retry")
async def retry_job_route(
    job_id: str,
    req: RetryJobRequest | None = Body(default=None),
    mgr: StudioManager = Depends(get_manager),
) -> dict[str, Any]:
    try:
        return await mgr.retry_job_as_new_version(job_id, enqueue=bool(req.enqueue if req else True))
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/library/storage")
async def get_library_storage(mgr: StudioManager = Depends(get_manager)) -> dict[str, Any]:
    return mgr.get_library_storage_summary()


@router.post("/library/cleanup")
async def cleanup_failed_cancelled(mgr: StudioManager = Depends(get_manager)) -> dict[str, Any]:
    return mgr.cleanup_failed_cancelled_jobs()


@router.get("/collections")
async def list_collections(mgr: StudioManager = Depends(get_manager)) -> list[dict[str, Any]]:
    return mgr.db.list_collections()


@router.post("/collections")
async def create_collection(
    req: CollectionSaveRequest,
    mgr: StudioManager = Depends(get_manager),
) -> dict[str, Any]:
    col = mgr.db.create_collection(collection_id=f"col_{uuid.uuid4().hex[:8]}", name=req.name, color=req.color)
    mgr._broadcast_snapshot()
    return col


@router.patch("/collections/{collection_id}")
async def update_collection(
    collection_id: str,
    req: CollectionUpdateRequest,
    mgr: StudioManager = Depends(get_manager),
) -> dict[str, Any]:
    try:
        col = mgr.db.update_collection(collection_id, name=req.name, color=req.color)
        mgr._broadcast_snapshot()
        return col
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.delete("/collections/{collection_id}")
async def delete_collection(
    collection_id: str,
    mgr: StudioManager = Depends(get_manager),
) -> dict[str, Any]:
    if not mgr.db.delete_collection(collection_id):
        raise HTTPException(status_code=404, detail="Collection not found")
    mgr._broadcast_snapshot()
    return {"ok": True, "id": collection_id}
