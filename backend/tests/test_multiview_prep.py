from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from src.config import StudioPaths
from src.main import create_app
from src.preparation.multiview_prep import (
    QwenMultiViewSynthesizerConfig,
    drop_mask_specks,
    normalize_multiview_set,
    plan_missing_view_synthesis,
    slice_turnaround_sheet,
)

WORKER_DIR = Path(__file__).resolve().parent.parent / "worker_payload"
if str(WORKER_DIR) not in sys.path:
    sys.path.insert(0, str(WORKER_DIR))

from workflow_builder import build_comfy_workflow  # noqa: E402


def _make_rgba_view(size: tuple[int, int], box: tuple[int, int, int, int], color: tuple[int, int, int, int]) -> bytes:
    arr = np.zeros((size[1], size[0], 4), dtype=np.uint8)
    x0, y0, x1, y1 = box
    arr[y0:y1, x0:x1] = color
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGBA").save(buf, format="PNG")
    return buf.getvalue()


def test_slice_turnaround_sheet_layouts() -> None:
    # 4x1 horizontal strip
    strip = Image.new("RGBA", (800, 200), (0, 0, 0, 0))
    colors = [(220, 40, 40, 255), (40, 220, 40, 255), (40, 40, 220, 255), (220, 220, 40, 255)]
    for i, c in enumerate(colors):
        panel = Image.new("RGBA", (180, 180), c)
        strip.paste(panel, (i * 200 + 10, 10))
    buf = io.BytesIO()
    strip.save(buf, format="PNG")

    sliced = slice_turnaround_sheet(buf.getvalue(), layout="auto")
    assert set(sliced.keys()) == {"front", "left", "back", "right"}
    for slot, expected_rgb in zip(("front", "left", "back", "right"), colors):
        with Image.open(io.BytesIO(sliced[slot])) as im:
            center_px = im.getpixel((im.width // 2, im.height // 2))
            assert center_px[:3] == expected_rgb[:3]

    # 2x2 grid
    grid = Image.new("RGBA", (400, 400), (0, 0, 0, 0))
    positions = [(0, 0), (200, 0), (0, 200), (200, 200)]
    for pos, c in zip(positions, colors):
        grid.paste(Image.new("RGBA", (180, 180), c), (pos[0] + 10, pos[1] + 10))
    buf2 = io.BytesIO()
    grid.save(buf2, format="PNG")
    sliced2 = slice_turnaround_sheet(buf2.getvalue(), layout="2x2")
    assert set(sliced2.keys()) == {"front", "left", "back", "right"}


def test_drop_mask_specks_and_shared_scale_normalization() -> None:
    # Front is tall & narrow (bbox 60x160), Left is wide & short in raw pixels (bbox 200x80)
    # After shared-scale normalization, both must have nearly identical rendered heights in the 1024 frame!
    front_bytes = _make_rgba_view((256, 256), (98, 48, 158, 208), (180, 170, 160, 255))
    left_bytes = _make_rgba_view((320, 256), (60, 140, 260, 220), (180, 170, 160, 255))

    # Add a stray 2x2 speck far from front subject to verify speck removal
    with Image.open(io.BytesIO(front_bytes)) as fim:
        farr = np.asarray(fim).copy()
    farr[4:6, 4:6, :] = [255, 255, 255, 255]
    cleaned = drop_mask_specks(farr[..., 3], threshold=128, min_fraction=0.02)
    assert cleaned[4, 4] == 0 and cleaned[100, 128] == 255

    fbuf = io.BytesIO()
    Image.fromarray(farr, mode="RGBA").save(fbuf, format="PNG")

    res = normalize_multiview_set({"front": fbuf.getvalue(), "left": left_bytes}, bg_mode="auto")
    assert res["normalized"] is True
    assert set(res["normalized_pngs"].keys()) == {"front", "left"}

    def _fg_height(png_b: bytes) -> int:
        with Image.open(io.BytesIO(png_b)) as im:
            a = np.asarray(im)[..., 3]
            ys = np.nonzero(a >= 128)[0]
            return int(ys.max() - ys.min() + 1)

    fh = _fg_height(res["normalized_pngs"]["front"])
    lh = _fg_height(res["normalized_pngs"]["left"])
    assert abs(fh - lh) <= 3  # shared-scale match within 3px on 1024px canvas


def test_consistency_diagnostics_detects_clipped_color_mismatch_and_empty_mask() -> None:
    front_bytes = _make_rgba_view((256, 256), (70, 40, 186, 216), (200, 190, 180, 255))
    # Empty mask view
    empty_bytes = _make_rgba_view((256, 256), (0, 0, 1, 1), (0, 0, 0, 0))
    # Strongly mismatched color + clipped border on back
    bad_back = _make_rgba_view((256, 256), (0, 0, 256, 256), (20, 30, 180, 255))

    res = normalize_multiview_set({"front": front_bytes, "left": empty_bytes, "back": bad_back}, bg_mode="skip")
    diags = res["diagnostics"]
    assert diags["left"]["recommended_exclude"] is True
    assert diags["back"]["status"] in ("warning", "error")


def test_multiview_api_slice_patch_and_single_view_fallback(tmp_path: Path) -> None:
    # Also test Qwen synthesis planner is off by default and BF16 workflow builds cleanly
    plan = plan_missing_view_synthesis(["front"], config=QwenMultiViewSynthesizerConfig(enabled=False))
    assert plan["enabled"] is False
    assert plan["precision"] == "bf16"
    assert plan["missing_slots"] == ["left", "back", "right"]

    wf_norm = build_comfy_workflow(
        model_id="pixal3d_multiview",
        input_image_name="front.png",
        output_prefix="3d/test_mv",
        telemetry_path="/tmp/t.json",
        params={"_multiview_normalized": True},
        extra_view_images={"left": "left.png"},
    )
    assert wf_norm["12"]["class_type"] == "ImageCompositeMasked"
    assert wf_norm["20"]["inputs"]["unet_name"] == "pixal3d_multiview_bf16.safetensors"

    paths = StudioPaths.from_env(root_override=tmp_path)
    app = create_app(paths)
    with TestClient(app) as client:
        front_b = _make_rgba_view((256, 256), (70, 40, 186, 216), (180, 175, 170, 255))
        left_b = _make_rgba_view((256, 256), (60, 40, 196, 216), (175, 170, 165, 255))

        resp = client.post(
            "/api/jobs/upload-multiview",
            files={
                "front": ("front.png", front_b, "image/png"),
                "left": ("left.png", left_b, "image/png"),
            },
            data={"bg_mode": "auto", "params_json": json.dumps({"resolution": 1024})},
        )
        assert resp.status_code == 200
        job_id = resp.json()["id"]

        # Wait briefly for async local cutout task
        import time

        for _ in range(40):
            j = client.get("/api/bootstrap").json()["jobs"][0]
            if j["status"] == "AWAITING_CUTOUT_APPROVAL":
                break
            time.sleep(0.05)
        assert j["status"] == "AWAITING_CUTOUT_APPROVAL"
        assert j["params"]["_multiview_normalized"] is True

        # Exclude left -> triggers single-view fallback on enqueue
        patch_resp = client.patch(
            f"/api/jobs/{job_id}/multiview",
            json={"excluded_views": ["left"], "flipped_views": ["front"]},
        )
        assert patch_resp.status_code == 200
        assert patch_resp.json()["params"]["_multiview_fallback_single_view"] is True

        enq = client.post(
            f"/api/jobs/{job_id}/enqueue",
            json={"model": "pixal3d_multiview", "params": {"resolution": 1024}},
        )
        assert enq.status_code == 200
        assert enq.json()["model"] == "pixal3d"
