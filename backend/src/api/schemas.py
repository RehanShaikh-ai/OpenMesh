from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class GoogleVerifyRequest(BaseModel):
    code: str = Field(..., min_length=2)


class HFTokenRequest(BaseModel):
    token: str = Field(default="")


class PrepareRequest(BaseModel):
    mirror_3d_weights: bool = False


class RuntimeConnectRequest(BaseModel):
    gpu_type: Literal["L4", "A100", "H100", "T4"] = "L4"


class RuntimeExtendRequest(BaseModel):
    extra_seconds: int = Field(default=900, ge=60, le=14400)


class SettingsUpdateRequest(BaseModel):
    idle_timeout_seconds: int | None = Field(default=None, ge=120, le=14400)
    keep_gpu_warm: bool | None = None
    disconnect_on_queue_complete: bool | None = None
    local_mirror_enabled: bool | None = None
    preferred_gpu: Literal["L4", "A100", "H100", "T4"] | None = None
    ccu_budget_cap: float | None = Field(default=None, ge=1.0, le=1000.0)


class ReprocessCutoutRequest(BaseModel):
    bg_mode: Literal["auto", "force", "skip"]


class EnqueueJobRequest(BaseModel):
    model: Literal["pixal3d", "trellis2"] | None = None
    params: dict[str, Any] | None = None
