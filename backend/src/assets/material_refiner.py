from __future__ import annotations

import copy
import io
import json
import re
import struct
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from src.assets.alpha_material_fixer import apply_transparency_override_to_gltf
from src.assets.glb_validator import CHUNK_BIN, CHUNK_JSON, GLTF_MAGIC, GLBValidationError, validate_glb_file

_GLASS_NAME_RE = re.compile(r"(window|glass|pane|glaz)", re.IGNORECASE)
_SURFACE_KEYS = ("glass", "stone", "metal", "foliage", "windows")


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(value)))


def _srgb_to_linear(arr: np.ndarray) -> np.ndarray:
    a = np.clip(arr, 0.0, 1.0)
    return np.where(a <= 0.04045, a / 12.92, np.power((a + 0.055) / 1.055, 2.4))


def _linear_to_srgb(arr: np.ndarray) -> np.ndarray:
    a = np.clip(arr, 0.0, 1.0)
    return np.where(a <= 0.0031308, a * 12.92, 1.055 * np.power(a, 1.0 / 2.4) - 0.055)


def _hex_to_rgb_unit(hex_color: str, default: tuple[float, float, float] = (1.0, 1.0, 1.0)) -> tuple[float, float, float]:
    s = (hex_color or "").strip().lstrip("#")
    if len(s) == 3:
        s = "".join(ch * 2 for ch in s)
    if len(s) != 6:
        return default
    try:
        r = int(s[0:2], 16) / 255.0
        g = int(s[2:4], 16) / 255.0
        b = int(s[4:6], 16) / 255.0
        return (r, g, b)
    except ValueError:
        return default


def _parse_glb(glb_bytes: bytes) -> tuple[dict[str, Any], bytes]:
    if len(glb_bytes) < 28:
        raise GLBValidationError("GLB file is too small or truncated.")
    magic, version, total_len = struct.unpack_from("<III", glb_bytes, 0)
    if magic != GLTF_MAGIC or version != 2:
        raise GLBValidationError("Not a valid glTF 2.0 binary GLB file.")
    if total_len > len(glb_bytes):
        raise GLBValidationError("GLB header length exceeds file bytes.")

    offset = 12
    gltf_json: dict[str, Any] | None = None
    bin_chunk = b""
    while offset < total_len:
        if offset + 8 > total_len:
            break
        clen, ctype = struct.unpack_from("<II", glb_bytes, offset)
        offset += 8
        cbytes = glb_bytes[offset : offset + clen]
        offset += clen
        if ctype == CHUNK_JSON and gltf_json is None:
            gltf_json = json.loads(cbytes.decode("utf-8"))
        elif ctype == CHUNK_BIN and not bin_chunk:
            bin_chunk = cbytes

    if gltf_json is None:
        raise GLBValidationError("GLB missing JSON chunk.")
    return gltf_json, bin_chunk


def _pack_glb(gltf_json: dict[str, Any], bin_data: bytes) -> bytes:
    bin_buf = bytearray(bin_data)
    while len(bin_buf) % 4 != 0:
        bin_buf.append(0)

    if gltf_json.get("buffers"):
        gltf_json["buffers"][0]["byteLength"] = len(bin_buf)

    json_bytes = json.dumps(gltf_json, separators=(",", ":")).encode("utf-8")
    while len(json_bytes) % 4 != 0:
        json_bytes += b" "

    has_bin = len(bin_buf) > 0
    total_len = 12 + 8 + len(json_bytes) + (8 + len(bin_buf) if has_bin else 0)
    parts = [
        struct.pack("<III", GLTF_MAGIC, 2, total_len),
        struct.pack("<II", len(json_bytes), CHUNK_JSON),
        json_bytes,
    ]
    if has_bin:
        parts.append(struct.pack("<II", len(bin_buf), CHUNK_BIN))
        parts.append(bytes(bin_buf))
    return b"".join(parts)


def _resolve_texture_image_index(gltf_json: dict[str, Any], tex_ref: dict[str, Any] | None) -> int | None:
    if not tex_ref or "index" not in tex_ref:
        return None
    textures = gltf_json.get("textures") or []
    t_idx = int(tex_ref["index"])
    if t_idx < 0 or t_idx >= len(textures):
        return None
    tex_obj = textures[t_idx]
    img_idx = tex_obj.get("source")
    if img_idx is None:
        ext = (tex_obj.get("extensions") or {}).get("EXT_texture_webp") or {}
        img_idx = ext.get("source")
    if img_idx is None:
        return None
    img_idx_int = int(img_idx)
    images = gltf_json.get("images") or []
    if img_idx_int < 0 or img_idx_int >= len(images):
        return None
    return img_idx_int


def _grade_linear_rgb(
    lin: np.ndarray,
    *,
    brightness: float,
    contrast: float,
    saturation: float,
    warmth: float,
) -> np.ndarray:
    """Grade RGB in linear light space with perceptual mid-gray (0.214) contrast pivot."""
    out = lin.copy()
    if abs(brightness - 1.0) > 1e-4:
        out = out * brightness
    if abs(contrast - 1.0) > 1e-4:
        pivot = 0.214
        out = (out - pivot) * contrast + pivot
    if abs(saturation - 1.0) > 1e-4:
        luma = (0.2126 * out[..., 0] + 0.7152 * out[..., 1] + 0.0722 * out[..., 2])[..., None]
        out = luma + (out - luma) * saturation
    if abs(warmth) > 1e-4:
        out[..., 0] = out[..., 0] * (1.0 + warmth * 0.24)
        out[..., 1] = out[..., 1] * (1.0 + warmth * 0.04)
        out[..., 2] = out[..., 2] * (1.0 - warmth * 0.24)
    return np.clip(out, 0.0, 1.0)


def _compute_surface_mask(
    surface_key: str,
    bc_arr_srgb: np.ndarray,
    mr_arr: np.ndarray | None,
    cfg: dict[str, Any],
) -> np.ndarray:
    """Compute soft [0..1] surface mask matching frontend surfaceMasks.ts heuristics."""
    h, w = bc_arr_srgb.shape[:2]
    rgb = bc_arr_srgb[..., :3]
    alpha = bc_arr_srgb[..., 3] if bc_arr_srgb.shape[-1] == 4 else np.ones((h, w), dtype=np.float32)

    lin = _srgb_to_linear(rgb)
    luma = 0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2]
    max_c = np.max(rgb, axis=-1)
    min_c = np.min(rgb, axis=-1)
    sat = np.where(max_c > 1e-4, (max_c - min_c) / np.maximum(max_c, 1e-4), 0.0)

    if mr_arr is not None:
        if mr_arr.shape[:2] != (h, w):
            mr_pil = Image.fromarray((np.clip(mr_arr, 0, 1) * 255).astype(np.uint8)).resize((w, h), Image.Resampling.BILINEAR)
            mr_resized = np.asarray(mr_pil, dtype=np.float32) / 255.0
        else:
            mr_resized = mr_arr
        rough = mr_resized[..., 1]
        metal = mr_resized[..., 2]
    else:
        rough = np.full((h, w), 0.7, dtype=np.float32)
        metal = np.zeros((h, w), dtype=np.float32)

    threshold = _clamp(cfg.get("threshold", 0.5), 0.05, 0.95)
    softness = _clamp(cfg.get("softness", 0.2), 0.02, 0.6)

    # If user picked a 3D surface seed, blend seed similarity into the semantic heuristic
    seed_rgb = cfg.get("seedColor")
    seed_mask: np.ndarray | None = None
    if isinstance(seed_rgb, (list, tuple)) and len(seed_rgb) >= 3:
        sr, sg, sb = float(seed_rgb[0]), float(seed_rgb[1]), float(seed_rgb[2])
        # seedColor is sRGB [0..1]
        dist = np.sqrt((rgb[..., 0] - sr) ** 2 + (rgb[..., 1] - sg) ** 2 + (rgb[..., 2] - sb) ** 2)
        tol = 0.12 + threshold * 0.35
        seed_mask = np.clip(1.0 - (dist - tol * 0.45) / max(0.05, softness + tol * 0.55), 0.0, 1.0)

    if surface_key == "glass":
        # Semi-transparent glazing OR dark/cool low-roughness specular panes
        semi = np.where((alpha > 0.03) & (alpha < 0.96), 1.0, 0.0)
        cool_bias = np.clip((rgb[..., 2] - rgb[..., 0] + 0.15) * 2.0, 0.0, 1.0)
        smooth_dark = np.clip((1.0 - rough / max(0.15, threshold * 0.75)), 0.0, 1.0) * np.clip(
            (0.45 - luma) / 0.28, 0.0, 1.0
        )
        heur = np.maximum(semi, smooth_dark * (0.55 + 0.45 * cool_bias))
    elif surface_key == "windows":
        semi = np.where((alpha > 0.03) & (alpha < 0.96), 1.0, 0.0)
        dark_cut = threshold * 0.24
        dark_band = np.clip((dark_cut - luma) / max(0.025, softness * 0.2), 0.0, 1.0)
        sat_guard = np.clip(1.0 - np.maximum(0.0, sat - 0.35) * 2.2, 0.0, 1.0)
        not_foliage = np.where(
            ((rgb[..., 1] > rgb[..., 0] * 1.06) & (rgb[..., 1] > rgb[..., 2] * 1.06))
            | ((rgb[..., 1] - np.maximum(rgb[..., 0], rgb[..., 2])) > 0.025),
            0.0,
            1.0,
        )
        glossy_guard = np.clip((0.68 - rough) / 0.18, 0.0, 1.0)
        not_warm_roof = np.where(
            (rgb[..., 0] > rgb[..., 2] * 1.25) & (rgb[..., 0] > rgb[..., 1] * 1.04) & (rough > 0.45),
            0.0,
            1.0,
        )
        heur = np.maximum(semi, dark_band * sat_guard * not_foliage * glossy_guard * not_warm_roof)
    elif surface_key == "metal":
        heur = np.clip((metal - (0.7 - threshold * 0.6)) / max(0.05, softness), 0.0, 1.0)
    elif surface_key == "foliage":
        # Green-dominant hues with non-metallic roughness
        green_dom = rgb[..., 1] - np.maximum(rgb[..., 0], rgb[..., 2])
        heur = (
            np.clip((green_dom - (0.08 - threshold * 0.06)) / max(0.03, softness * 0.25), 0.0, 1.0)
            * np.clip((sat - 0.15) / 0.2, 0.0, 1.0)
            * np.clip(1.0 - metal * 1.5, 0.0, 1.0)
        )
    elif surface_key == "stone":
        # Matte, low-saturation, non-metallic mid-to-light mineral surfaces
        matte = np.clip((rough - (0.8 - threshold * 0.45)) / max(0.05, softness), 0.0, 1.0)
        low_sat = np.clip((0.38 - sat) / 0.2, 0.0, 1.0)
        non_metal = np.clip(1.0 - metal * 2.0, 0.0, 1.0)
        mid_val = np.clip((luma - 0.06) / 0.12, 0.0, 1.0)
        heur = matte * low_sat * non_metal * mid_val
    else:
        heur = np.zeros((h, w), dtype=np.float32)

    if seed_mask is not None:
        mask = np.clip(0.65 * seed_mask + 0.35 * heur, 0.0, 1.0)
    else:
        mask = np.clip(heur, 0.0, 1.0)
    return (mask * (alpha > 0.04)).astype(np.float32)


def _adjust_base_color_image(
    payload: bytes,
    mime_type: str,
    *,
    brightness: float,
    contrast: float,
    saturation: float,
    warmth: float,
    surface_masks: dict[str, tuple[np.ndarray, dict[str, Any]]] | None = None,
) -> tuple[bytes, str]:
    with Image.open(io.BytesIO(payload)) as im:
        has_alpha = im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info
        rgba = im.convert("RGBA" if has_alpha else "RGB")
        arr = np.asarray(rgba, dtype=np.float32) / 255.0

    lin = _srgb_to_linear(arr[..., :3])
    lin = _grade_linear_rgb(
        lin,
        brightness=brightness,
        contrast=contrast,
        saturation=saturation,
        warmth=warmth,
    )

    if surface_masks:
        for _, (mask, cfg) in surface_masks.items():
            if not cfg.get("enabled"):
                continue
            m = mask[..., None]
            s_bright = _clamp(cfg.get("brightness", 1.0), 0.3, 2.0)
            tint_str = _clamp(cfg.get("albedoStrength", 0.0), 0.0, 1.0)
            tint_srgb = np.array(_hex_to_rgb_unit(str(cfg.get("albedoTint") or "#ffffff")), dtype=np.float32)
            tint_lin = _srgb_to_linear(tint_srgb)
            target_lin = lin * s_bright
            if tint_str > 1e-4:
                target_lin = target_lin * (1.0 - tint_str) + (target_lin * tint_lin * 1.45) * tint_str
            lin = lin * (1.0 - m) + np.clip(target_lin, 0.0, 1.0) * m

    rgb = _linear_to_srgb(lin)
    if has_alpha:
        out_arr = np.concatenate([rgb, arr[..., 3:4]], axis=-1)
        out_im = Image.fromarray((np.clip(out_arr, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8), mode="RGBA")
    else:
        out_im = Image.fromarray((np.clip(rgb, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8), mode="RGB")

    fmt = "WEBP" if "webp" in mime_type.lower() else "PNG"
    buf = io.BytesIO()
    out_im.save(buf, format=fmt)
    return buf.getvalue(), f"image/{fmt.lower()}"


def _adjust_metallic_roughness_image(
    payload: bytes,
    mime_type: str,
    *,
    roughness_scale: float,
    roughness_offset: float,
    metalness_scale: float,
    metalness_offset: float,
    base_roughness_factor: float,
    base_metallic_factor: float,
    override_roughness: float | None = None,
    surface_masks: dict[str, tuple[np.ndarray, dict[str, Any]]] | None = None,
) -> tuple[bytes, str]:
    with Image.open(io.BytesIO(payload)) as im:
        rgb_im = im.convert("RGB")
        arr = np.asarray(rgb_im, dtype=np.float32) / 255.0

    # glTF 2.0 ORM/metallicRoughnessTexture: R = occlusion (preserved!), G = roughness, B = metalness
    if override_roughness is not None:
        arr[..., 1] = np.full(arr.shape[:2], _clamp(override_roughness, 0.02, 1.0), dtype=np.float32)
    else:
        arr[..., 1] = np.clip((arr[..., 1] * base_roughness_factor) * roughness_scale + roughness_offset, 0.02, 1.0)
    arr[..., 2] = np.clip((arr[..., 2] * base_metallic_factor) * metalness_scale + metalness_offset, 0.0, 1.0)

    if surface_masks:
        for skey, (mask, cfg) in surface_masks.items():
            if not cfg.get("enabled"):
                continue
            r_off = float(cfg.get("roughnessOffset", 0.0))
            m_off = float(cfg.get("metalnessOffset", 0.0))
            if abs(r_off) > 1e-4:
                arr[..., 1] = np.clip(arr[..., 1] + mask * r_off, 0.02, 1.0)
            if abs(m_off) > 1e-4:
                arr[..., 2] = np.clip(arr[..., 2] + mask * m_off, 0.0, 1.0)
            if skey == "glass" and cfg.get("glassRoughness") is not None:
                gr = _clamp(cfg["glassRoughness"], 0.02, 1.0)
                arr[..., 1] = arr[..., 1] * (1.0 - mask) + gr * mask

    out_im = Image.fromarray((np.clip(arr, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8), mode="RGB")
    fmt = "WEBP" if "webp" in mime_type.lower() else "PNG"
    buf = io.BytesIO()
    out_im.save(buf, format=fmt)
    return buf.getvalue(), f"image/{fmt.lower()}"


def _build_window_emissive_mask(
    base_color_payload: bytes,
    *,
    mode: str,
    threshold: float,
    selective_mask: np.ndarray | None = None,
    mr_payload: bytes | None = None,
) -> bytes:
    with Image.open(io.BytesIO(base_color_payload)) as im:
        rgba = im.convert("RGBA")
        arr = np.asarray(rgba, dtype=np.float32) / 255.0

    if selective_mask is not None:
        mask = np.clip(selective_mask, 0.0, 1.0)
    else:
        rgb = arr[..., :3]
        alpha = arr[..., 3]
        lin = _srgb_to_linear(rgb)
        effective_mode = mode
        if effective_mode == "auto":
            semi_ratio = float(np.mean((alpha > 0.04) & (alpha < 0.96)))
            effective_mode = "alpha_glass" if semi_ratio > 0.004 else "dark_recess"

        if effective_mode == "alpha_glass":
            mask = np.where((alpha > 0.03) & (alpha < 0.96), 1.0, 0.0).astype(np.float32)
        elif effective_mode == "dark_recess":
            h, w = rgb.shape[:2]
            if mr_payload is not None:
                with Image.open(io.BytesIO(mr_payload)) as mr_im:
                    mr_resized = mr_im.convert("RGB").resize((w, h), Image.Resampling.BILINEAR)
                    rough = np.asarray(mr_resized, dtype=np.float32)[..., 1] / 255.0
                glossy_guard = np.clip((0.68 - rough) / 0.18, 0.0, 1.0)
            else:
                rough = np.full((h, w), 0.7, dtype=np.float32)
                glossy_guard = np.ones((h, w), dtype=np.float32)
            luma = 0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2]
            max_c = np.max(rgb, axis=-1)
            min_c = np.min(rgb, axis=-1)
            sat = np.where(max_c > 1e-4, (max_c - min_c) / np.maximum(max_c, 1e-4), 0.0)
            soft_band = np.clip((threshold - luma) / max(0.04, threshold * 0.45), 0.0, 1.0)
            sat_guard = np.clip(1.0 - np.maximum(0.0, sat - 0.38) * 2.0, 0.0, 1.0)
            not_foliage = np.where(
                ((rgb[..., 1] > rgb[..., 0] * 1.06) & (rgb[..., 1] > rgb[..., 2] * 1.06))
                | ((rgb[..., 1] - np.maximum(rgb[..., 0], rgb[..., 2])) > 0.025),
                0.0,
                1.0,
            )
            not_warm_roof = np.where(
                (rgb[..., 0] > rgb[..., 2] * 1.25) & (rgb[..., 0] > rgb[..., 1] * 1.04) & (rough > 0.45),
                0.0,
                1.0,
            )
            opaque_guard = (alpha > 0.05).astype(np.float32)
            mask = soft_band * sat_guard * not_foliage * glossy_guard * not_warm_roof * opaque_guard
        else:
            mask = (alpha > 0.05).astype(np.float32)

    mask_u8 = (np.clip(mask, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    mask_rgb = np.stack([mask_u8, mask_u8, mask_u8], axis=-1)
    out_im = Image.fromarray(mask_rgb, mode="RGB")
    buf = io.BytesIO()
    out_im.save(buf, format="PNG")
    return buf.getvalue()


def _add_extension_used(gltf_json: dict[str, Any], ext_name: str) -> None:
    used = gltf_json.setdefault("extensionsUsed", [])
    if ext_name not in used:
        used.append(ext_name)


def refine_glb_materials(master_glb_path: Path, output_path: Path, options: dict[str, Any]) -> dict[str, Any]:
    """Create a local $0-GPU derivative GLB with refined materials, surface masks, and textures without altering geometry or master.glb."""
    if not master_glb_path.exists():
        raise FileNotFoundError(f"Master GLB does not exist: {master_glb_path}")

    roughness_scale = _clamp(options.get("roughness_scale", 1.0), 0.1, 3.0)
    roughness_offset = _clamp(options.get("roughness_offset", 0.0), -1.0, 1.0)
    metalness_scale = _clamp(options.get("metalness_scale", 1.0), 0.0, 3.0)
    metalness_offset = _clamp(options.get("metalness_offset", 0.0), -1.0, 1.0)
    normal_strength = _clamp(options.get("normal_strength", 1.0), 0.0, 3.0)
    ao_map_intensity = _clamp(options.get("ao_map_intensity", 1.0), 0.0, 2.5)
    specular_intensity = _clamp(options.get("specular_intensity", 1.0), 0.0, 2.0)
    clearcoat = _clamp(options.get("clearcoat", 0.0), 0.0, 1.0)
    clearcoat_roughness = _clamp(options.get("clearcoat_roughness", 0.15), 0.0, 1.0)
    ior = _clamp(options.get("ior", 1.5), 1.0, 2.5)
    sheen = _clamp(options.get("sheen", 0.0), 0.0, 1.0)

    albedo_brightness = _clamp(options.get("albedo_brightness", 1.0), 0.4, 1.8)
    albedo_contrast = _clamp(options.get("albedo_contrast", 1.0), 0.5, 1.8)
    albedo_saturation = _clamp(options.get("albedo_saturation", 1.0), 0.0, 2.0)
    albedo_warmth = _clamp(options.get("albedo_warmth", 0.0), -0.6, 0.6)

    glass_enabled = bool(options.get("glass_enabled", False))
    glass_opacity = _clamp(options.get("glass_opacity", 0.35), 0.05, 1.0)
    glass_roughness = _clamp(options.get("glass_roughness", 0.08), 0.0, 1.0)
    glass_ior = _clamp(options.get("glass_ior", 1.52), 1.0, 2.5)
    glass_transmission = _clamp(options.get("glass_transmission", 0.65), 0.0, 1.0)
    glass_tint_color = str(options.get("glass_tint_color") or "#cbe7ff")
    glass_tint_strength = _clamp(options.get("glass_tint_strength", 0.35), 0.0, 1.0)

    window_emissive_enabled = bool(options.get("window_emissive_enabled", False))
    window_emissive_color = str(options.get("window_emissive_color") or "#ffcf87")
    window_emissive_intensity = _clamp(options.get("window_emissive_intensity", 1.2), 0.0, 8.0)
    window_emissive_mode = str(options.get("window_emissive_mode") or "auto")
    window_emissive_threshold = _clamp(options.get("window_emissive_threshold", 0.24), 0.02, 0.85)
    transparency_mode = str(options.get("transparency_mode") or "auto").lower()
    if transparency_mode not in ("auto", "opaque", "mask", "blend"):
        transparency_mode = "auto"
    alpha_cutoff = _clamp(options.get("alpha_cutoff", 0.5), 0.05, 0.95)

    raw_surface_overrides = options.get("surface_overrides") or {}
    active_surfaces: dict[str, dict[str, Any]] = {}
    for skey in _SURFACE_KEYS:
        scfg = raw_surface_overrides.get(skey)
        if isinstance(scfg, dict) and scfg.get("enabled"):
            active_surfaces[skey] = scfg

    gltf_json, bin_chunk = _parse_glb(master_glb_path.read_bytes())
    materials = gltf_json.get("materials")
    if not materials:
        materials = [{"name": "default", "pbrMetallicRoughness": {"roughnessFactor": 1.0, "metallicFactor": 0.0}}]
        gltf_json["materials"] = materials

    images = gltf_json.setdefault("images", [])
    textures = gltf_json.setdefault("textures", [])
    bvs = gltf_json.setdefault("bufferViews", [])

    bv_payloads: list[bytes] = []
    for bv in bvs:
        off = int(bv.get("byteOffset", 0))
        ln = int(bv.get("byteLength", 0))
        bv_payloads.append(bin_chunk[off : off + ln])

    transparency_report = apply_transparency_override_to_gltf(
        gltf_json,
        bv_payloads,
        transparency_mode=transparency_mode,
        alpha_cutoff=alpha_cutoff,
    )
    materials = gltf_json.get("materials") or materials

    albedo_changed = (
        abs(albedo_brightness - 1.0) > 1e-4
        or abs(albedo_contrast - 1.0) > 1e-4
        or abs(albedo_saturation - 1.0) > 1e-4
        or abs(albedo_warmth) > 1e-4
        or any(k != "windows" for k in active_surfaces)
    )
    mr_changed = (
        abs(roughness_scale - 1.0) > 1e-4
        or abs(roughness_offset) > 1e-4
        or abs(metalness_scale - 1.0) > 1e-4
        or abs(metalness_offset) > 1e-4
        or any(
            abs(float(cfg.get("roughnessOffset", 0.0))) > 1e-4 or abs(float(cfg.get("metalnessOffset", 0.0))) > 1e-4
            for cfg in active_surfaces.values()
        )
    )

    processed_base_images: dict[int, int] = {}
    processed_mr_images: dict[tuple[int, float, float, float | None, str], int] = {}
    emissive_mask_cache: dict[tuple[int, str, float], int] = {}

    for mat in materials:
        pbr = mat.setdefault("pbrMetallicRoughness", {})
        mat_name = str(mat.get("name") or "")
        alpha_mode = str(mat.get("alphaMode") or "OPAQUE").upper()
        is_glass_mat = alpha_mode in ("BLEND", "MASK") or bool(_GLASS_NAME_RE.search(mat_name))

        bc_img_idx = _resolve_texture_image_index(gltf_json, pbr.get("baseColorTexture"))
        mr_img_idx = _resolve_texture_image_index(gltf_json, pbr.get("metallicRoughnessTexture"))

        original_bc_payload: bytes | None = None
        if bc_img_idx is not None:
            bv_idx = images[bc_img_idx].get("bufferView")
            if bv_idx is not None and 0 <= int(bv_idx) < len(bv_payloads):
                original_bc_payload = bv_payloads[int(bv_idx)]

        original_mr_payload: bytes | None = None
        if mr_img_idx is not None:
            bv_idx = images[mr_img_idx].get("bufferView")
            if bv_idx is not None and 0 <= int(bv_idx) < len(bv_payloads):
                original_mr_payload = bv_payloads[int(bv_idx)]

        # Compute localized surface masks in texture space if active
        surface_masks: dict[str, tuple[np.ndarray, dict[str, Any]]] = {}
        if active_surfaces and original_bc_payload is not None:
            with Image.open(io.BytesIO(original_bc_payload)) as bc_im:
                bc_arr = np.asarray(bc_im.convert("RGBA"), dtype=np.float32) / 255.0
            mr_arr: np.ndarray | None = None
            if original_mr_payload is not None:
                with Image.open(io.BytesIO(original_mr_payload)) as mr_im:
                    mr_arr = np.asarray(mr_im.convert("RGB"), dtype=np.float32) / 255.0
            for skey, scfg in active_surfaces.items():
                mask = _compute_surface_mask(skey, bc_arr, mr_arr, scfg)
                surface_masks[skey] = (mask, scfg)

        # 1. BaseColor grading (textured OR untextured factor!)
        if bc_img_idx is not None and original_bc_payload is not None:
            img_meta = images[bc_img_idx]
            bv_idx = int(img_meta["bufferView"])
            if albedo_changed and bc_img_idx not in processed_base_images:
                mime = str(img_meta.get("mimeType") or "image/png")
                new_bytes, new_mime = _adjust_base_color_image(
                    original_bc_payload,
                    mime,
                    brightness=albedo_brightness,
                    contrast=albedo_contrast,
                    saturation=albedo_saturation,
                    warmth=albedo_warmth,
                    surface_masks=surface_masks or None,
                )
                bv_payloads[bv_idx] = new_bytes
                img_meta["mimeType"] = new_mime
                processed_base_images[bc_img_idx] = bc_img_idx
        elif albedo_changed:
            # Untextured material: grade linear baseColorFactor directly
            base_cf = list(pbr.get("baseColorFactor") or [1.0, 1.0, 1.0, 1.0])
            while len(base_cf) < 4:
                base_cf.append(1.0)
            rgb_lin = np.array(base_cf[:3], dtype=np.float32)
            graded_lin = _grade_linear_rgb(
                rgb_lin,
                brightness=albedo_brightness,
                contrast=albedo_contrast,
                saturation=albedo_saturation,
                warmth=albedo_warmth,
            )
            pbr["baseColorFactor"] = [float(graded_lin[0]), float(graded_lin[1]), float(graded_lin[2]), float(base_cf[3])]

        # 2. Roughness & Metalness (handles shared MR textures safely without overwriting sibling materials!)
        glass_rough_override = glass_roughness if (glass_enabled and is_glass_mat) else None
        if mr_img_idx is not None and original_mr_payload is not None and (mr_changed or glass_rough_override is not None):
            base_r = float(pbr.get("roughnessFactor", 1.0))
            base_m = float(pbr.get("metallicFactor", 1.0))
            surf_sig = json.dumps(active_surfaces, sort_keys=True) if surface_masks else ""
            mr_key = (mr_img_idx, round(base_r, 4), round(base_m, 4), glass_rough_override, surf_sig)
            target_tex_idx: int | None = processed_mr_images.get(mr_key)

            if target_tex_idx is None:
                img_meta = images[mr_img_idx]
                mime = str(img_meta.get("mimeType") or "image/png")
                new_bytes, new_mime = _adjust_metallic_roughness_image(
                    original_mr_payload,
                    mime,
                    roughness_scale=roughness_scale,
                    roughness_offset=roughness_offset,
                    metalness_scale=metalness_scale,
                    metalness_offset=metalness_offset,
                    base_roughness_factor=base_r,
                    base_metallic_factor=base_m,
                    override_roughness=glass_rough_override,
                    surface_masks=surface_masks or None,
                )
                # First user of mr_img_idx updates in place; subsequent distinct factor/override users get cloned image+tex
                already_used_img = any(k[0] == mr_img_idx for k in processed_mr_images)
                if not already_used_img:
                    bv_idx = int(img_meta["bufferView"])
                    bv_payloads[bv_idx] = new_bytes
                    img_meta["mimeType"] = new_mime
                    target_tex_idx = int(pbr["metallicRoughnessTexture"]["index"])
                else:
                    new_bv_idx = len(bvs)
                    bvs.append({"buffer": 0, "byteOffset": 0, "byteLength": len(new_bytes)})
                    bv_payloads.append(new_bytes)
                    new_img_idx = len(images)
                    images.append({"bufferView": new_bv_idx, "mimeType": new_mime, "name": f"mr_refined_{new_img_idx}"})
                    orig_tex = textures[int(pbr["metallicRoughnessTexture"]["index"])]
                    new_tex = copy.deepcopy(orig_tex)
                    new_tex["source"] = new_img_idx
                    target_tex_idx = len(textures)
                    textures.append(new_tex)
                processed_mr_images[mr_key] = target_tex_idx

            pbr["metallicRoughnessTexture"]["index"] = target_tex_idx
            pbr["roughnessFactor"] = 1.0
            pbr["metallicFactor"] = 1.0
        elif mr_changed:
            cur_r = float(pbr.get("roughnessFactor", 1.0))
            cur_m = float(pbr.get("metallicFactor", 1.0))
            pbr["roughnessFactor"] = _clamp(cur_r * roughness_scale + roughness_offset, 0.02, 1.0)
            pbr["metallicFactor"] = _clamp(cur_m * metalness_scale + metalness_offset, 0.0, 1.0)

        # 3. Normal & Occlusion texture strengths
        if "normalTexture" in mat and abs(normal_strength - 1.0) > 1e-4:
            mat["normalTexture"]["scale"] = normal_strength
        if "occlusionTexture" in mat and abs(ao_map_intensity - 1.0) > 1e-4:
            mat["occlusionTexture"]["strength"] = ao_map_intensity

        # 4. Physical extensions
        mat_exts = mat.setdefault("extensions", {})
        if clearcoat > 1e-4:
            mat_exts["KHR_materials_clearcoat"] = {
                "clearcoatFactor": clearcoat,
                "clearcoatRoughnessFactor": clearcoat_roughness,
            }
            _add_extension_used(gltf_json, "KHR_materials_clearcoat")
        if abs(specular_intensity - 1.0) > 1e-4:
            mat_exts["KHR_materials_specular"] = {"specularFactor": specular_intensity}
            _add_extension_used(gltf_json, "KHR_materials_specular")
        if sheen > 1e-4:
            mat_exts["KHR_materials_sheen"] = {
                "sheenColorFactor": [sheen, sheen, sheen],
                "sheenRoughnessFactor": 0.5,
            }
            _add_extension_used(gltf_json, "KHR_materials_sheen")

        effective_ior = glass_ior if (glass_enabled and is_glass_mat) else ior
        if abs(effective_ior - 1.5) > 1e-4 or (glass_enabled and is_glass_mat):
            mat_exts["KHR_materials_ior"] = {"ior": effective_ior}
            _add_extension_used(gltf_json, "KHR_materials_ior")

        # 5. Glass material overrides (never combine BLEND + transmission per glTF 2.0)
        if glass_enabled and is_glass_mat:
            tint_rgb = _hex_to_rgb_unit(glass_tint_color, (0.8, 0.9, 1.0))
            base_cf = list(pbr.get("baseColorFactor") or [1.0, 1.0, 1.0, 1.0])
            while len(base_cf) < 4:
                base_cf.append(1.0)
            for ci in range(3):
                base_cf[ci] = _clamp(
                    base_cf[ci] * (1.0 - glass_tint_strength) + tint_rgb[ci] * glass_tint_strength,
                    0.0,
                    1.0,
                )
            if glass_transmission > 0.02:
                mat["alphaMode"] = "OPAQUE"
                base_cf[3] = 1.0
                mat_exts["KHR_materials_transmission"] = {"transmissionFactor": glass_transmission}
                _add_extension_used(gltf_json, "KHR_materials_transmission")
            else:
                mat["alphaMode"] = "BLEND"
                base_cf[3] = glass_opacity
            pbr["baseColorFactor"] = base_cf
            if mr_img_idx is None:
                pbr["roughnessFactor"] = glass_roughness

        # 6. Window emissive baking (global windowEmissive OR selective surface_overrides.windows)
        win_surf = active_surfaces.get("windows")
        use_win_surf = bool(win_surf and float(win_surf.get("emissiveIntensity", 0.0)) > 1e-4)
        eff_em_enabled = (window_emissive_enabled and window_emissive_intensity > 1e-4) or use_win_surf
        if eff_em_enabled:
            eff_color = str(win_surf.get("emissiveColor") or window_emissive_color) if use_win_surf else window_emissive_color
            eff_intensity = float(win_surf.get("emissiveIntensity", window_emissive_intensity)) if use_win_surf else window_emissive_intensity
            em_rgb = _hex_to_rgb_unit(eff_color, (1.0, 0.81, 0.53))
            if eff_intensity > 1.0:
                mat["emissiveFactor"] = [em_rgb[0], em_rgb[1], em_rgb[2]]
                mat_exts["KHR_materials_emissive_strength"] = {"emissiveStrength": eff_intensity}
                _add_extension_used(gltf_json, "KHR_materials_emissive_strength")
            else:
                mat["emissiveFactor"] = [em_rgb[0] * eff_intensity, em_rgb[1] * eff_intensity, em_rgb[2] * eff_intensity]

            sel_mask = surface_masks["windows"][0] if (use_win_surf and "windows" in surface_masks) else None
            if (sel_mask is not None or window_emissive_mode != "all") and bc_img_idx is not None and original_bc_payload is not None:
                cache_key = (
                    bc_img_idx,
                    "selective_windows" if sel_mask is not None else window_emissive_mode,
                    round(float(win_surf.get("threshold", window_emissive_threshold)) if use_win_surf else window_emissive_threshold, 3),
                )
                tex_idx = emissive_mask_cache.get(cache_key)
                if tex_idx is None:
                    mask_png = _build_window_emissive_mask(
                        original_bc_payload,
                        mode=window_emissive_mode,
                        threshold=window_emissive_threshold,
                        selective_mask=sel_mask,
                        mr_payload=original_mr_payload,
                    )
                    new_bv_idx = len(bvs)
                    bvs.append({"buffer": 0, "byteOffset": 0, "byteLength": len(mask_png)})
                    bv_payloads.append(mask_png)

                    new_img_idx = len(images)
                    images.append({"bufferView": new_bv_idx, "mimeType": "image/png", "name": "window_emissive_mask"})

                    tex_entry: dict[str, Any] = {"source": new_img_idx}
                    if textures and "sampler" in textures[0]:
                        tex_entry["sampler"] = textures[0]["sampler"]
                    tex_idx = len(textures)
                    textures.append(tex_entry)
                    emissive_mask_cache[cache_key] = tex_idx

                mat["emissiveTexture"] = {"index": tex_idx}

        if not mat_exts:
            mat.pop("extensions", None)

    new_bin = bytearray()
    for idx, bv in enumerate(bvs):
        payload = bv_payloads[idx]
        while len(new_bin) % 4 != 0:
            new_bin.append(0)
        bv["byteOffset"] = len(new_bin)
        bv["byteLength"] = len(payload)
        new_bin.extend(payload)

    packed = _pack_glb(gltf_json, bytes(new_bin))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(packed)

    report = validate_glb_file(output_path, require_textures=False)
    return {
        "preset": "refined_materials",
        "label": "Refined Materials ($0 GPU)",
        "path": str(output_path),
        "size_bytes": report.file_size_bytes,
        "face_count": report.face_count,
        "vertex_count": report.vertex_count,
        "max_texture_width": report.max_texture_width,
        "pbr_maps": report.pbr_maps,
        "alpha_mode": report.alpha_mode,
        "transparency_report": transparency_report,
        "applied_options": {
            "transparency_mode": transparency_mode,
            "alpha_cutoff": alpha_cutoff,
            "roughness_scale": roughness_scale,
            "roughness_offset": roughness_offset,
            "metalness_scale": metalness_scale,
            "metalness_offset": metalness_offset,
            "normal_strength": normal_strength,
            "ao_map_intensity": ao_map_intensity,
            "specular_intensity": specular_intensity,
            "clearcoat": clearcoat,
            "clearcoat_roughness": clearcoat_roughness,
            "ior": ior,
            "sheen": sheen,
            "albedo_brightness": albedo_brightness,
            "albedo_contrast": albedo_contrast,
            "albedo_saturation": albedo_saturation,
            "albedo_warmth": albedo_warmth,
            "glass_enabled": glass_enabled,
            "window_emissive_enabled": window_emissive_enabled,
            "surface_overrides_active": list(active_surfaces.keys()),
        },
    }
