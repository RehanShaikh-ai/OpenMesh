# Multiview 3D Reconstruction Architecture & Evaluation

## 1. Canonical Camera Alignment for `Pixal3DMultiViewConditioning`

Inspection of ComfyUI v0.48.0's `Pixal3DMultiViewConditioning` (`comfy_extras/nodes_trellis2.py`) confirms the exact fixed-orbit rig contract:

| Slot | Azimuth | Elevation | Camera Position (Z-up) | Subject Facing in Image |
| --- | --- | --- | --- | --- |
| `front` | `0°` | `0°` | `(0, -d, 0)` looking `+Y` | Facing camera head-on |
| `left` | `90°` | `0°` | `(+d, 0, 0)` looking `-X` | Subject front faces **image-left** |
| `back` | `180°` | `0°` | `(0, +d, 0)` looking `-Y` | Rear view facing camera |
| `right` | `270°` | `0°` | `(-d, 0, 0)` looking `+X` | Subject front faces **image-right** |

- **Framing pad**: `_VIEW_PAD = 1.1` (the subject's widest dimension across all connected views spans `1 / 1.1` ≈ `90.9%` of the `1024×1024` frame).
- **Pose anchor**: The first connected slot in `(front, left, back, right)` order defines the mesh's canonical forward axis.
- **FOV**: `20°` for orthographic-like rig renders / turnaround sheets, or `MoGeGeometryToFOV` (`multiview_fov <= 0`) for perspective photos.

---

## 2. Reusable Preprocessing Adopted from `nabotz/comfyui-multiview-kit`

Review of [`nabotz/comfyui-multiview-kit`](https://github.com/nabotz/comfyui-multiview-kit) identified the critical failure mode when feeding ComfyUI's default `ImageCropToMask` per view:
- Per-view `ImageCropToMask` scales each view independently to its own bounding box. Wide side views of elongated objects shrink vertically compared to narrow front views, causing duplicate geometry (extra faces/limbs) and misaligned proportions.

OpenMesh Studio adopts and extends these preprocessing steps locally on CPU (`backend/src/preparation/multiview_prep.py`):
1. **Mask speck removal (`drop_mask_specks`)**: Removes isolated foreground islands smaller than `2%` of the largest connected component before computing tight bounding boxes.
2. **Shared-scale normalization (`normalize_multiview_set`)**:
   - Scales every active view to a shared vertical subject height (`k_v = ref_height / view_height`), then fits the widest scaled view inside `1024 / 1.1` with consistent horizontal centering and vertical alignment.
   - Composites onto black `#000000` inside ComfyUI via `EmptyImage` + `ImageCompositeMasked` when `_multiview_normalized` is set, bypassing per-view `ImageCropToMask` so shared scale is preserved end-to-end.
3. **Turnaround sheet slicing (`slice_turnaround_sheet`)**: Supports `4×1`, `2×2`, `3×1`, `2×1`, and `auto` aspect-ratio slicing into canonical slots.
4. **Consistency diagnostics & view exclusion (`analyze_multiview_consistency`)**: Flags empty/full masks, clipped borders, extreme front-vs-back aspect distortion, and foreground palette/lighting mismatch so users can exclude problematic views or fall back cleanly to single-view `pixal3d`.

---

## 3. Optional Missing-View Synthesis: `Qwen-Image-Edit-2511` + `Multiple-Angles-LoRA`

- **Model**: `Qwen/Qwen-Image-Edit-2511` + [`fal/Qwen-Image-Edit-2511-Multiple-Angles-LoRA`](https://huggingface.co/fal/Qwen-Image-Edit-2511-Multiple-Angles-LoRA) (Apache 2.0 license).
- **Capabilities**: Trained on 3,000+ Gaussian Splatting renders across **96 discrete camera poses** (8 azimuths × 4 elevations × 3 distances) using `<sks> [azimuth] [elevation] [distance]` prompts.
- **Canonical angle mapping from `front`**:
  - `left` (`90°`): `<sks> left side view eye-level shot medium shot`
  - `back` (`180°`): `<sks> back view eye-level shot medium shot`
  - `right` (`270°`): `<sks> right side view eye-level shot medium shot`
- **Integration policy**: Exposed strictly as an **opt-in** configuration hook (`synthesize_missing_views: bool = False`, off by default). OpenMesh preserves BF16 precision, does not download or allocate extra VRAM/GPU budget for Qwen-Image-Edit unless explicitly enabled, and always supports 1-to-4 view execution or automatic single-view `pixal3d` fallback.

---

## 4. Evaluation for Future Arbitrary-Camera Reconstruction

### `facebookresearch/map-anything`
- **Repository**: [`facebookresearch/map-anything`](https://github.com/facebookresearch/map-anything)
- **Licensing**:
  - `facebook/map-anything`: CC-BY-NC-4.0 (research / non-commercial only).
  - **`facebook/map-anything-apache`**: **Apache 2.0** (commercial-friendly; identical API and model architecture, trained on commercially cleared datasets).
- **Capability fit**: Universal feed-forward metric 3D reconstruction producing camera poses, intrinsics, metric depth, and ray directions from arbitrary uncalibrated image sets.
- **Role in OpenMesh**: Strong future fit as a **camera pose & depth pre-conditioning stage** when users upload arbitrary unposed photos (e.g., 3–12 handheld photos instead of canonical 90° orbit views), estimating per-view extrinsics/FOV before multiview conditioning or point-cloud fusion.

### `AlayaLab/WorldSculpt`
- **Repository**: [`AlayaLab/WorldSculpt`](https://github.com/AlayaLab/WorldSculpt)
- **Licensing**:
  - Core WorldSculpt codebase: **Apache 2.0**.
  - Upstream vendored components: Pixal3D, TRELLIS.2, MoGe (**MIT**), DINOv2 (**Apache 2.0**).
  - **Caveat**: Relies on Meta **DINOv3** weights (gated custom Meta DINOv3 license — requires explicit license acceptance and careful commercial review).
- **Capability fit**: Compositional multi-object scene meshification from grounded views/videos with 3D bounding boxes and instance masks.
- **Role in OpenMesh**: Useful reference for future multi-object scene assembly, but not a drop-in replacement for single-asset canonical `pixal3d_multiview` reconstruction due to heavier scene-level video/grounding dependencies and gated DINOv3 weight licensing.

---

## 5. Commercial & Precision Guarantees

- All active generation paths preserve unquantized **BF16** weights (`pixal3d_multiview_bf16.safetensors`, `pixal3d_bf16.safetensors`, `trellis_2_bf16.safetensors`, `trellis_2_shape_vae_bf16.safetensors`, `trellis_2_texture_vae_bf16.safetensors`).
- Single-view fallback (`pixal3d`) remains automatic whenever secondary views are absent or excluded.
