from __future__ import annotations

import dataclasses
import io
from pathlib import Path
from typing import Any, Literal

import numpy as np
from PIL import Image, ImageOps

from src.preparation.birefnet_local import BgMode, LocalBiRefNetProcessor, image_needs_birefnet

CanonicalViewSlot = Literal["front", "left", "back", "right"]
TurnaroundLayout = Literal["auto", "4x1", "2x2", "3x1", "2x1"]

CANONICAL_SLOTS: tuple[CanonicalViewSlot, ...] = ("front", "left", "back", "right")

CANONICAL_CAMERA_SPECS: dict[CanonicalViewSlot, dict[str, Any]] = {
    "front": {
        "azimuth_deg": 0.0,
        "elevation_deg": 0.0,
        "label": "Front (0°)",
        "hint": "Facing camera head-on",
        "qwen_prompt": "<sks> front view eye-level shot medium shot",
    },
    "left": {
        "azimuth_deg": 90.0,
        "elevation_deg": 0.0,
        "label": "Left (90°)",
        "hint": "Subject front faces image-left",
        "qwen_prompt": "<sks> left side view eye-level shot medium shot",
    },
    "back": {
        "azimuth_deg": 180.0,
        "elevation_deg": 0.0,
        "label": "Back (180°)",
        "hint": "Rear view facing camera",
        "qwen_prompt": "<sks> back view eye-level shot medium shot",
    },
    "right": {
        "azimuth_deg": 270.0,
        "elevation_deg": 0.0,
        "label": "Right (270°)",
        "hint": "Subject front faces image-right",
        "qwen_prompt": "<sks> right side view eye-level shot medium shot",
    },
}


@dataclasses.dataclass
class QwenMultiViewSynthesizerConfig:
    """Optional opt-in configuration for missing-view synthesis using Qwen-Image-Edit-2511 + Multiple-Angles-LoRA."""

    enabled: bool = False
    base_model: str = "Qwen/Qwen-Image-Edit-2511"
    lora_repo: str = "fal/Qwen-Image-Edit-2511-Multiple-Angles-LoRA"
    license: str = "apache-2.0"
    precision: str = "bf16"
    target_slots: tuple[CanonicalViewSlot, ...] = ("left", "back", "right")


def plan_missing_view_synthesis(
    present_slots: list[CanonicalViewSlot],
    *,
    config: QwenMultiViewSynthesizerConfig | None = None,
) -> dict[str, Any]:
    """Build a non-allocating execution plan for optional missing-view generation (off by default)."""
    cfg = config or QwenMultiViewSynthesizerConfig()
    missing = [s for s in CANONICAL_SLOTS if s not in present_slots and s in cfg.target_slots]
    return {
        "enabled": bool(cfg.enabled),
        "base_model": cfg.base_model,
        "lora_repo": cfg.lora_repo,
        "license": cfg.license,
        "precision": cfg.precision,
        "missing_slots": missing,
        "poses": {
            slot: CANONICAL_CAMERA_SPECS[slot]["qwen_prompt"]
            for slot in missing
        },
    }


def slice_turnaround_sheet(
    image_bytes: bytes,
    layout: TurnaroundLayout = "auto",
) -> dict[str, bytes]:
    """Slice a turnaround sheet image into canonical view PNG bytes (front, left, back, right)."""
    with Image.open(io.BytesIO(image_bytes)) as im:
        im = ImageOps.exif_transpose(im)
        rgba = im.convert("RGBA")

    w, h = rgba.size
    if w < 16 or h < 16:
        raise ValueError("Turnaround image is too small to slice.")

    eff_layout = layout
    if eff_layout == "auto":
        aspect = w / float(h)
        if aspect >= 3.2:
            eff_layout = "4x1"
        elif aspect >= 2.35:
            eff_layout = "3x1"
        elif aspect >= 1.65:
            eff_layout = "2x1"
        else:
            eff_layout = "2x2"

    boxes: list[tuple[CanonicalViewSlot, tuple[int, int, int, int]]] = []
    if eff_layout == "4x1":
        step = w // 4
        for idx, slot in enumerate(("front", "left", "back", "right")):
            x0 = idx * step
            x1 = w if idx == 3 else (idx + 1) * step
            boxes.append((slot, (x0, 0, x1, h)))
    elif eff_layout == "3x1":
        step = w // 3
        for idx, slot in enumerate(("front", "left", "back")):
            x0 = idx * step
            x1 = w if idx == 2 else (idx + 1) * step
            boxes.append((slot, (x0, 0, x1, h)))
    elif eff_layout == "2x1":
        mid = w // 2
        boxes.append(("front", (0, 0, mid, h)))
        boxes.append(("back", (mid, 0, w, h)))
    elif eff_layout == "2x2":
        mx, my = w // 2, h // 2
        boxes.append(("front", (0, 0, mx, my)))
        boxes.append(("left", (mx, 0, w, my)))
        boxes.append(("back", (0, my, mx, h)))
        boxes.append(("right", (mx, my, w, h)))
    else:
        raise ValueError(f"Unsupported turnaround layout '{layout}'.")

    out: dict[str, bytes] = {}
    for slot, (x0, y0, x1, y1) in boxes:
        # Trim 1% edge margin on internal seams if panel is large enough to avoid divider lines
        pw, ph = x1 - x0, y1 - y0
        pad_x = max(0, int(pw * 0.01)) if pw > 120 else 0
        pad_y = max(0, int(ph * 0.01)) if ph > 120 else 0
        crop = rgba.crop((x0 + pad_x, y0 + pad_y, x1 - pad_x, y1 - pad_y))
        buf = io.BytesIO()
        crop.save(buf, format="PNG")
        out[slot] = buf.getvalue()
    return out


def drop_mask_specks(alpha_u8: np.ndarray, *, threshold: int = 128, min_fraction: float = 0.02) -> np.ndarray:
    """Zero out isolated foreground mask islands smaller than `min_fraction` of the largest island."""
    a = np.asarray(alpha_u8, dtype=np.uint8).copy()
    binary = a >= threshold
    if not np.any(binary) or min_fraction <= 0.0:
        return a

    try:
        from scipy import ndimage

        grown = ndimage.binary_dilation(binary, iterations=2)
        labels, count = ndimage.label(grown)
        if count <= 1:
            return a
        sizes = ndimage.sum(binary, labels, index=range(1, count + 1))
        max_sz = float(np.max(sizes)) if len(sizes) else 0.0
        if max_sz <= 0.0:
            return a
        keep_ids = [idx + 1 for idx, sz in enumerate(sizes) if float(sz) >= min_fraction * max_sz]
        keep = np.isin(labels, keep_ids)
        a[~keep] = 0
        return a
    except ImportError:
        return a


def _extract_cutout_rgba(
    img_bytes: bytes,
    *,
    bg_mode: BgMode,
    birefnet: LocalBiRefNetProcessor | None,
) -> tuple[Image.Image, str]:
    with Image.open(io.BytesIO(img_bytes)) as im:
        im = ImageOps.exif_transpose(im)
        rgba = im.convert("RGBA")

    has_meaningful_alpha = False
    alpha_arr = np.asarray(rgba, dtype=np.uint8)[..., 3]
    if np.min(alpha_arr) < 245 and float(np.mean(alpha_arr < 240)) >= 0.02:
        has_meaningful_alpha = True

    if bg_mode == "skip":
        return rgba, "skipped"
    if bg_mode == "auto" and has_meaningful_alpha:
        return rgba, "preserved_alpha"
    if birefnet is None:
        # Fallback simple near-white/black border flood heuristic if BiRefNet isn't provided (e.g. fast unit tests)
        if has_meaningful_alpha:
            return rgba, "preserved_alpha"
        arr = np.asarray(rgba, dtype=np.uint8).copy()
        rgb = arr[..., :3].astype(np.int16)
        border = np.concatenate([rgb[0, :], rgb[-1, :], rgb[:, 0], rgb[:, -1]], axis=0)
        bg_med = np.median(border, axis=0)
        dist = np.linalg.norm(rgb - bg_med[None, None, :], axis=2)
        arr[..., 3] = np.where(dist < 22.0, 0, 255).astype(np.uint8)
        return Image.fromarray(arr, mode="RGBA"), "border_matte"

    # Run BiRefNet on temporary in-memory/path buffer via PIL or temp file
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        src_p = Path(td) / "src.png"
        dst_p = Path(td) / "out.png"
        rgba.save(src_p, format="PNG")
        res = birefnet.process_image(src_p, dst_p, bg_mode=bg_mode)
        with Image.open(dst_p) as out_im:
            return out_im.convert("RGBA").copy(), res.reason


def _compute_raw_view_stats(rgba: Image.Image, alpha_clean: np.ndarray) -> dict[str, Any]:
    h, w = alpha_clean.shape
    fg = alpha_clean >= 128
    coverage = float(np.mean(fg))
    if not np.any(fg):
        return {
            "raw_w": w,
            "raw_h": h,
            "bbox": (0, 0, w, h),
            "bbox_w": 0,
            "bbox_h": 0,
            "coverage": 0.0,
            "border_clipped": False,
            "border_touch_edges": 0,
            "mean_rgb": [0.0, 0.0, 0.0],
        }

    ys, xs = np.nonzero(fg)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    margin = 2
    edges_touched = int(y0 <= margin) + int(y1 >= h - margin) + int(x0 <= margin) + int(x1 >= w - margin)
    edge_ratio = max(
        float(np.mean(fg[:margin, :])) if h > margin else 0.0,
        float(np.mean(fg[-margin:, :])) if h > margin else 0.0,
        float(np.mean(fg[:, :margin])) if w > margin else 0.0,
        float(np.mean(fg[:, -margin:])) if w > margin else 0.0,
    )
    arr_rgb = np.asarray(rgba, dtype=np.float32)[..., :3]
    mean_rgb = arr_rgb[fg].mean(axis=0).tolist()
    return {
        "raw_w": w,
        "raw_h": h,
        "bbox": (x0, y0, x1, y1),
        "bbox_w": x1 - x0,
        "bbox_h": y1 - y0,
        "coverage": round(coverage, 4),
        "border_clipped": bool(edges_touched >= 2 or edge_ratio > 0.22),
        "border_touch_edges": edges_touched,
        "mean_rgb": [round(float(c), 1) for c in mean_rgb],
    }


def analyze_multiview_consistency(
    raw_stats: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Detect clipped borders, scale/aspect anomalies, empty masks, and foreground palette mismatches."""
    diagnostics: dict[str, dict[str, Any]] = {}
    ref_key = "front" if "front" in raw_stats else next(iter(raw_stats), None)
    ref = raw_stats.get(ref_key) if ref_key else None

    for slot, st in raw_stats.items():
        warnings: list[str] = []
        severity = "ok"
        recommended_exclude = False

        cov = float(st["coverage"])
        bh = int(st["bbox_h"])
        bw = int(st["bbox_w"])

        if bh <= 4 or bw <= 4 or cov < 0.01:
            warnings.append("Subject mask is empty or nearly invisible (<1% frame).")
            severity = "error"
            recommended_exclude = True
        elif cov > 0.94:
            warnings.append("Background removal failed (>94% opaque); subject not isolated.")
            severity = "error"
            recommended_exclude = True

        if st.get("border_clipped"):
            warnings.append("Subject is clipped at image borders; missing geometry may cause holes.")
            if severity == "ok":
                severity = "warning"

        if ref is not None and slot != ref_key and ref["bbox_h"] > 4 and bh > 4:
            h_ratio = bh / float(ref["bbox_h"])
            if h_ratio < 0.45 or h_ratio > 2.2:
                warnings.append(
                    f"Raw scale differs sharply from {ref_key} ({h_ratio:.2f}x); normalized, but verify perspective."
                )
                if severity == "ok":
                    severity = "warning"

            # Front vs Back should have comparable aspect ratio (within ~35%)
            if {slot, ref_key} == {"front", "back"}:
                ref_aspect = ref["bbox_w"] / float(max(1, ref["bbox_h"]))
                cur_aspect = bw / float(max(1, bh))
                rel_diff = abs(cur_aspect - ref_aspect) / max(0.2, ref_aspect)
                if rel_diff > 0.35:
                    warnings.append(
                        f"Back aspect ratio ({cur_aspect:.2f}) mismatches front ({ref_aspect:.2f}); check view angle or crop."
                    )
                    if severity == "ok":
                        severity = "warning"
                    if rel_diff > 0.65:
                        recommended_exclude = True

            # Foreground mean color shift (e.g., wrong lighting or mismatched subject)
            c_ref = np.array(ref["mean_rgb"], dtype=np.float32)
            c_cur = np.array(st["mean_rgb"], dtype=np.float32)
            color_dist = float(np.linalg.norm(c_cur - c_ref))
            if color_dist > 55.0:
                warnings.append(
                    f"Strong foreground color/lighting mismatch vs {ref_key} (ΔRGB={color_dist:.0f})."
                )
                if severity == "ok":
                    severity = "warning"
                if color_dist > 85.0:
                    recommended_exclude = True

        diagnostics[slot] = {
            "status": severity,
            "warnings": warnings,
            "recommended_exclude": recommended_exclude,
            "coverage": st["coverage"],
            "raw_bbox_size": [bw, bh],
            "border_clipped": st["border_clipped"],
        }
    return diagnostics


def normalize_multiview_set(
    views: dict[str, bytes],
    *,
    bg_mode: BgMode = "auto",
    birefnet: LocalBiRefNetProcessor | None = None,
    target_size: int = 1024,
    pad_factor: float = 1.1,
    flip_slots: set[str] | None = None,
    excluded_slots: set[str] | None = None,
) -> dict[str, Any]:
    """Cut out, clean mask specks, and normalize all multiview slots onto a shared-scale 1024x1024 rig frame."""
    if not views:
        raise ValueError("At least one view must be provided for multiview normalization.")

    flip_set = flip_slots or set()
    excluded_set = excluded_slots or set()
    cutout_images: dict[str, Image.Image] = {}
    clean_alphas: dict[str, np.ndarray] = {}
    cutout_reasons: dict[str, str] = {}
    raw_stats: dict[str, dict[str, Any]] = {}

    for slot in CANONICAL_SLOTS:
        raw_bytes = views.get(slot)
        if not raw_bytes:
            continue
        rgba, reason = _extract_cutout_rgba(raw_bytes, bg_mode=bg_mode, birefnet=birefnet)
        if slot in flip_set:
            rgba = ImageOps.mirror(rgba)
        arr = np.asarray(rgba, dtype=np.uint8).copy()
        cleaned_a = drop_mask_specks(arr[..., 3], threshold=128, min_fraction=0.02)
        arr[..., 3] = cleaned_a
        rgba_clean = Image.fromarray(arr, mode="RGBA")
        cutout_images[slot] = rgba_clean
        clean_alphas[slot] = cleaned_a
        cutout_reasons[slot] = reason
        raw_stats[slot] = _compute_raw_view_stats(rgba_clean, cleaned_a)

    if not cutout_images:
        raise ValueError("No valid view images decoded.")

    diagnostics = analyze_multiview_consistency(raw_stats)

    # Shared-scale normalization (matching comfyui-multiview-kit MultiViewScaleNormalize)
    active_valid = [
        s
        for s in CANONICAL_SLOTS
        if s not in excluded_set and s in raw_stats and raw_stats[s]["bbox_h"] > 4 and raw_stats[s]["bbox_w"] > 4
    ]
    valid_slots = [s for s in CANONICAL_SLOTS if s in raw_stats and raw_stats[s]["bbox_h"] > 4 and raw_stats[s]["bbox_w"] > 4]
    scale_basis = active_valid or valid_slots
    ref_slot = "front" if "front" in scale_basis else (scale_basis[0] if scale_basis else next(iter(cutout_images)))
    ref_h = float(max(1, raw_stats[ref_slot]["bbox_h"])) if ref_slot in raw_stats else float(target_size)

    scale_factors: dict[str, float] = {}
    max_scaled_extent = ref_h
    for slot in scale_basis:
        st = raw_stats[slot]
        k = ref_h / float(max(1, st["bbox_h"]))
        scale_factors[slot] = k
        max_scaled_extent = max(max_scaled_extent, st["bbox_w"] * k, st["bbox_h"] * k)
    for slot in valid_slots:
        if slot not in scale_factors:
            st = raw_stats[slot]
            scale_factors[slot] = ref_h / float(max(1, st["bbox_h"]))

    frame = max(1.0, float(pad_factor) * max_scaled_extent)

    normalized_pngs: dict[str, bytes] = {}
    for slot, rgba in cutout_images.items():
        st = raw_stats[slot]
        if slot in valid_slots:
            x0, y0, x1, y1 = st["bbox"]
            crop = rgba.crop((x0, y0, x1, y1))
            cw, ch = crop.size
            final_scale = scale_factors[slot] * float(target_size) / frame
            nw = max(1, min(target_size, int(round(cw * final_scale))))
            nh = max(1, min(target_size, int(round(ch * final_scale))))
            resized = crop.resize((nw, nh), Image.Resampling.LANCZOS)
            canvas = Image.new("RGBA", (target_size, target_size), (0, 0, 0, 0))
            left = (target_size - nw) // 2
            top = (target_size - nh) // 2
            canvas.paste(resized, (left, top), resized)
        else:
            canvas = rgba.resize((target_size, target_size), Image.Resampling.LANCZOS)

        buf = io.BytesIO()
        canvas.save(buf, format="PNG")
        normalized_pngs[slot] = buf.getvalue()

    return {
        "normalized_pngs": normalized_pngs,
        "cutout_reasons": cutout_reasons,
        "diagnostics": diagnostics,
        "raw_stats": raw_stats,
        "normalized": True,
        "target_size": target_size,
        "pad_factor": pad_factor,
    }


def views_need_birefnet(paths: list[Path], bg_mode: BgMode) -> bool:
    if bg_mode == "skip":
        return False
    return any(image_needs_birefnet(p, bg_mode) for p in paths if p.exists())
