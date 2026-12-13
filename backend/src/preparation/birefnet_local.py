from __future__ import annotations

import asyncio
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from PIL import Image, ImageOps

from src.config import StudioPaths

BgMode = Literal["auto", "force", "skip"]


@dataclass
class CutoutResult:
    cutout_path: Path
    reason: str  # skipped_existing_alpha | birefnet_local_cpu | birefnet_forced_cpu | skipped_by_user
    width: int
    height: int
    elapsed_seconds: float
    foreground_coverage: float


def has_meaningful_alpha(rgba: np.ndarray) -> bool:
    """Return True if an RGBA array already contains a genuine transparent background cutout."""
    if rgba.ndim != 3 or rgba.shape[2] < 4:
        return False
    alpha = rgba[:, :, 3]
    total = float(alpha.size)
    if total == 0:
        return False
    transparent_ratio = float(np.count_nonzero(alpha < 32)) / total
    opaque_ratio = float(np.count_nonzero(alpha > 224)) / total
    # Must have both a real transparent region (>= 2%) and a real subject (>= 1%)
    return transparent_ratio >= 0.02 and opaque_ratio >= 0.01


def image_needs_birefnet(source_path: Path, bg_mode: BgMode) -> bool:
    """Return True only when local BiRefNet neural matting will actually execute."""
    if bg_mode == "skip":
        return False
    if bg_mode == "force":
        return True
    with Image.open(source_path) as raw_im:
        im = ImageOps.exif_transpose(raw_im)
        has_alpha_band = im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info)
        if not has_alpha_band:
            return True
        rgba_np = np.asarray(im.convert("RGBA"), dtype=np.uint8)
        return not has_meaningful_alpha(rgba_np)


class LocalBiRefNetProcessor:
    """Runs ComfyUI v0.48.0's native pure-PyTorch BiRefNet model locally on CPU at $0 GPU cost."""

    def __init__(self, paths: StudioPaths) -> None:
        self.paths = paths
        self._model_lock = threading.Lock()
        self._bg_model = None

    def _ensure_model_loaded(self, checkpoint_path: Path):
        with self._model_lock:
            if self._bg_model is not None:
                return self._bg_model
            if not checkpoint_path.exists():
                raise FileNotFoundError(
                    f"Local BiRefNet checkpoint not cached yet ({checkpoint_path}). Run Setup -> Prepare Cache first."
                )
            comfy_dir = str(self.paths.comfyui_src_dir)
            if comfy_dir not in sys.path:
                sys.path.insert(0, comfy_dir)
            if not torch.cuda.is_available():
                from comfy.cli_args import args as comfy_args

                comfy_args.cpu = True
            from comfy.bg_removal_model import load as load_comfy_bg_model

            model = load_comfy_bg_model(str(checkpoint_path))
            if model is None:
                raise RuntimeError(f"Failed loading BiRefNet model from {checkpoint_path}")
            self._bg_model = model
            return self._bg_model

    async def process_image(
        self,
        source_path: Path,
        output_cutout_path: Path,
        *,
        bg_mode: BgMode,
        birefnet_checkpoint: Path,
    ) -> CutoutResult:
        return await asyncio.to_thread(
            self._process_sync,
            source_path,
            output_cutout_path,
            bg_mode,
            birefnet_checkpoint,
        )

    def _process_sync(
        self,
        source_path: Path,
        output_cutout_path: Path,
        bg_mode: BgMode,
        birefnet_checkpoint: Path,
    ) -> CutoutResult:
        t0 = time.monotonic()
        output_cutout_path.parent.mkdir(parents=True, exist_ok=True)

        with Image.open(source_path) as raw_im:
            im = ImageOps.exif_transpose(raw_im)
            has_alpha_band = im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info)
            rgba_im = im.convert("RGBA")

        rgba_np = np.asarray(rgba_im, dtype=np.uint8).copy()
        h, w = rgba_np.shape[:2]

        if bg_mode == "skip":
            rgba_np[:, :, 3] = 255
            Image.fromarray(rgba_np, mode="RGBA").save(output_cutout_path, format="PNG", compress_level=4)
            return CutoutResult(
                cutout_path=output_cutout_path,
                reason="skipped_by_user",
                width=w,
                height=h,
                elapsed_seconds=time.monotonic() - t0,
                foreground_coverage=1.0,
            )

        if bg_mode == "auto" and has_alpha_band and has_meaningful_alpha(rgba_np):
            fg = float(np.count_nonzero(rgba_np[:, :, 3] > 32)) / float(max(w * h, 1))
            Image.fromarray(rgba_np, mode="RGBA").save(output_cutout_path, format="PNG", compress_level=4)
            return CutoutResult(
                cutout_path=output_cutout_path,
                reason="skipped_existing_alpha",
                width=w,
                height=h,
                elapsed_seconds=time.monotonic() - t0,
                foreground_coverage=fg,
            )

        # Composite onto neutral dark background if input had partial alpha before running BiRefNet
        if has_alpha_band:
            alpha_f = (rgba_np[:, :, 3:4].astype(np.float32)) / 255.0
            rgb_f = (rgba_np[:, :, :3].astype(np.float32) / 255.0) * alpha_f
        else:
            rgb_f = rgba_np[:, :, :3].astype(np.float32) / 255.0

        bg_model = self._ensure_model_loaded(birefnet_checkpoint)
        img_tensor = torch.from_numpy(rgb_f).unsqueeze(0).contiguous()  # [1, H, W, 3] float32 in [0, 1]
        with torch.inference_mode():
            mask_tensor = bg_model.encode_image(img_tensor, image_size=1024)

        mask_np = mask_tensor[0].detach().cpu().numpy()
        if mask_np.shape != (h, w):
            mask_pil = Image.fromarray(np.clip(mask_np * 255.0, 0, 255).astype(np.uint8), mode="L")
            mask_pil = mask_pil.resize((w, h), Image.Resampling.LANCZOS)
            alpha_u8 = np.asarray(mask_pil, dtype=np.uint8)
        else:
            alpha_u8 = np.clip(mask_np * 255.0, 0, 255).astype(np.uint8)

        out_rgba = np.zeros((h, w, 4), dtype=np.uint8)
        out_rgba[:, :, :3] = np.clip(rgb_f * 255.0, 0, 255).astype(np.uint8)
        out_rgba[:, :, 3] = alpha_u8

        fg_cov = float(np.count_nonzero(alpha_u8 > 32)) / float(max(w * h, 1))
        Image.fromarray(out_rgba, mode="RGBA").save(output_cutout_path, format="PNG", compress_level=4)

        return CutoutResult(
            cutout_path=output_cutout_path,
            reason="birefnet_forced_cpu" if bg_mode == "force" else "birefnet_local_cpu",
            width=w,
            height=h,
            elapsed_seconds=time.monotonic() - t0,
            foreground_coverage=fg_cov,
        )
