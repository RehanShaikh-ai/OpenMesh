from __future__ import annotations

import inspect
import os
import sys
import uuid
from pathlib import Path

import pytest

from src.config import COMFYUI_COMMIT_SHA, StudioPaths, checkpoints_for_model
from src.preparation.worker_bundle import build_worker_bundle_sync

WORKER_DIR = Path(__file__).resolve().parent.parent / "worker_payload"
if str(WORKER_DIR) not in sys.path:
    sys.path.insert(0, str(WORKER_DIR))

from workflow_builder import (  # noqa: E402
    build_comfy_workflow,
    build_direct3d_refine_workflow,
    build_reprocess_workflow,
    workflow_stage_labels,
)


def test_checkpoints_strictly_bf16_unquantized() -> None:
    for m in ("pixal3d", "pixal3d_multiview", "trellis2"):
        specs = checkpoints_for_model(m)
        assert len(specs) >= 4
        names = [s.local_filename for s in specs]
        assert all("int8" not in n.lower() for n in names)
        if m == "pixal3d":
            assert "pixal3d_bf16.safetensors" in names
            assert "moge_2_vitl_normal_fp16.safetensors" in names
        elif m == "pixal3d_multiview":
            assert "pixal3d_multiview_bf16.safetensors" in names
            assert "moge_2_vitl_normal_fp16.safetensors" in names
        else:
            assert "trellis_2_bf16.safetensors" in names

    d3d_specs = checkpoints_for_model("pixal3d", include_direct3d_refine=True)
    d3d_names = [s.local_filename for s in d3d_specs]
    assert "direct3d_v3_1.1_1024_bf16.safetensors" in d3d_names
    assert "dino_v3_vit_h_bf16.safetensors" in d3d_names
    assert all("int8" not in n.lower() for n in d3d_names)


def test_worker_bundle_and_comfy_v048_node_schemas(tmp_path: Path) -> None:
    comfy_src = Path(os.environ.get("COMFYUI_SRC_DIR", "/opt/comfyui_src"))
    if not comfy_src.exists():
        pytest.skip("Pinned /opt/comfyui_src only present inside Docker container")

    paths = StudioPaths.from_env(tmp_path / "data")
    meta = build_worker_bundle_sync(paths, WORKER_DIR)
    assert meta["comfyui_commit_sha"] == COMFYUI_COMMIT_SHA
    assert Path(meta["bundle_path"]).exists()
    assert meta["size_bytes"] > 100_000

    # Load real ComfyUI v0.48.0 node registry + OpenMesh custom telemetry extension on CPU!
    if str(comfy_src) not in sys.path:
        sys.path.insert(0, str(comfy_src))

    import asyncio
    from unittest.mock import patch
    from comfy.cli_args import args as comfy_args

    comfy_args.cpu = True
    import execution
    import folder_paths
    import nodes
    import importlib.util
    from comfy_api.latest import _io

    asyncio.run(nodes.init_extra_nodes(init_custom_nodes=False))

    spec = importlib.util.spec_from_file_location(
        "openmesh_telemetry",
        str(WORKER_DIR / "custom_nodes" / "openmesh_telemetry" / "__init__.py"),
    )
    assert spec and spec.loader
    om_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(om_mod)

    async def _register_om():
        ext = await om_mod.comfy_entrypoint()
        for ncls in await ext.get_node_list():
            schema = ncls.define_schema()
            nodes.NODE_CLASS_MAPPINGS[schema.node_id] = ncls

    asyncio.run(_register_om())
    known_classes = nodes.NODE_CLASS_MAPPINGS

    # Create dummy input file and mock checkpoint filename lists so ComfyUI's own execution.validate_prompt runs end-to-end!
    in_dir = Path(folder_paths.get_input_directory())
    in_dir.mkdir(parents=True, exist_ok=True)
    (in_dir / "sample.png").write_bytes(b"\x89PNG\r\n\x1a\n")

    fake_files = {
        "diffusion_models": [
            "pixal3d_bf16.safetensors",
            "pixal3d_multiview_bf16.safetensors",
            "trellis_2_bf16.safetensors",
            "direct3d_v3_1.1_512_bf16.safetensors",
            "direct3d_v3_1.1_1024_bf16.safetensors",
            "direct3d_v3_1.1_1536_bf16.safetensors",
        ],
        "unet": [
            "pixal3d_bf16.safetensors",
            "pixal3d_multiview_bf16.safetensors",
            "trellis_2_bf16.safetensors",
            "direct3d_v3_1.1_512_bf16.safetensors",
            "direct3d_v3_1.1_1024_bf16.safetensors",
            "direct3d_v3_1.1_1536_bf16.safetensors",
        ],
        "vae": ["trellis_2_shape_vae_bf16.safetensors", "trellis_2_texture_vae_bf16.safetensors"],
        "clip_vision": ["dino_v3_L_naf_fp32.safetensors", "dino_v3_vit_l.safetensors", "dino_v3_vit_h_bf16.safetensors"],
        "geometry_estimation": ["moge_2_vitl_normal_fp16.safetensors"],
    }
    orig_get_list = folder_paths.get_filename_list

    def _mock_get_filename_list(folder_name: str):
        if folder_name in fake_files:
            return fake_files[folder_name]
        return orig_get_list(folder_name)

    fake_object_info = {
        "CFGOverride": {},
        "RemeshMesh": {"input": {"required": {"sign_mode": ["COMFY_DYNAMICCOMBO_V3", {}]}}},
        "DecimateMesh": {"input": {"required": {"placement_mode": ["COMFY_DYNAMICCOMBO_V3", {}]}}},
    }

    with patch.object(folder_paths, "get_filename_list", side_effect=_mock_get_filename_list):
        workflows_to_validate: list[tuple[str, dict, str]] = []
        balanced = build_comfy_workflow(
            model_id="trellis2",
            input_image_name="sample.png",
            output_prefix="3d/balanced",
            telemetry_path="/tmp/telemetry.json",
            params={"resolution": 1280, "remesh_resolution": 640, "target_faces": 500_000, "texture_size": 2048,
                    "geometry_profile": "default", "crease_angle": 180, "uv_padding": 1, "_preset_id": "balanced"},
            object_info=fake_object_info,
        )
        assert balanced["60"]["inputs"]["resolution"] == 640
        assert balanced["62"]["inputs"]["target_face_count"] == 500_000
        assert balanced["63"]["inputs"]["crease_angle"] == 180
        assert balanced["64"]["inputs"]["padding"] == 1
        assert balanced["64"]["inputs"]["resolution"] == 2048
        labels = workflow_stage_labels(balanced)
        assert labels["62"] == "Decimating Master Mesh (500,000 Face Target)"
        assert labels["65"].endswith("(2048px)")
        workflows_to_validate.append(("trellis2:balanced", balanced, "default"))
        for model_id in ("pixal3d", "pixal3d_multiview", "trellis2"):
            for obj_info in (None, fake_object_info):
                for extra_params in (
                    None,
                    {"geometry_profile": "hard_surface", "strict_resolution": True, "max_num_tokens": 131072, "preserve_alpha": True, "alpha_mode": "BLEND", "_multiview_normalized": True},
                    {"geometry_profile": "organic", "strict_resolution": False, "max_num_tokens": 262144, "preserve_alpha": False},
                ):
                    extra_views = (
                        {"left": "sample.png", "back": "sample.png", "right": "sample.png"}
                        if model_id == "pixal3d_multiview"
                        else None
                    )
                    wf = build_comfy_workflow(
                        model_id=model_id,
                        input_image_name="sample.png",
                        output_prefix="3d/test_job",
                        telemetry_path="/tmp/telemetry.json",
                        params=extra_params,
                        object_info=obj_info,
                        extra_view_images=extra_views,
                        cache_dir="/tmp/om_cache",
                    )
                    prof = (extra_params or {}).get("geometry_profile", "default")
                    workflows_to_validate.append((f"{model_id}:{prof}", wf, prof))

        workflows_to_validate.append((
            "reprocess:hard_surface",
            build_reprocess_workflow(
                cache_dir="/tmp/om_cache",
                output_prefix="3d/reproc",
                telemetry_path="/tmp/telemetry.json",
                params={"geometry_profile": "hard_surface"},
                object_info=fake_object_info,
            ),
            "hard_surface",
        ))
        workflows_to_validate.append((
            "direct3d_refine:1024",
            build_direct3d_refine_workflow(
                cache_dir="/tmp/om_cache",
                input_image_name="sample.png",
                output_prefix="3d/d3d",
                telemetry_path="/tmp/telemetry.json",
                params={"geometry_profile": "hard_surface"},
                object_info=fake_object_info,
                start_resolution=1024,
                upsample_1536=True,
            ),
            "hard_surface",
        ))

        for stage_name in ("stage1_structure", "stage2_shape_512", "stage3_shape_hr", "stage4_intermediates"):
            workflows_to_validate.append((
                f"resume:{stage_name}",
                build_comfy_workflow(
                    model_id="pixal3d",
                    input_image_name="sample.png",
                    output_prefix="3d/resumed",
                    telemetry_path="/tmp/telemetry.json",
                    params={"geometry_profile": "hard_surface"},
                    object_info=fake_object_info,
                    checkpoint_dir="/tmp/om_cache",
                    checkpoint_compression="zstd",
                    resume_from_stage=stage_name,
                ),
                "hard_surface",
            ))

        for label, wf, prof in workflows_to_validate:
            for node_id, node_def in wf.items():
                ctype = node_def["class_type"]
                assert ctype in known_classes, f"{label} node #{node_id} class_type '{ctype}' missing in ComfyUI v0.48.0!"

                cls = known_classes[ctype]
                live_inputs = node_def["inputs"]
                valid_inputs = cls.INPUT_TYPES()
                is_v3 = hasattr(cls, "GET_SCHEMA")
                v3_data = None
                if is_v3:
                    valid_inputs, _hidden, v3_data = _io.get_finalized_class_inputs(valid_inputs, live_inputs)

                resolved: dict = {}
                missing_required: list[str] = []
                for req_k in valid_inputs.get("required", {}):
                    if req_k in live_inputs:
                        resolved[req_k] = live_inputs[req_k]
                    else:
                        missing_required.append(req_k)
                for opt_k in valid_inputs.get("optional", {}):
                    if opt_k in live_inputs:
                        resolved[opt_k] = live_inputs[opt_k]

                extra_unused = [
                    k
                    for k in live_inputs
                    if k not in valid_inputs.get("required", {}) and k not in valid_inputs.get("optional", {})
                ]
                assert not missing_required, f"{label} node #{node_id} ({ctype}) missing_required={missing_required}"
                assert not extra_unused, f"{label} node #{node_id} ({ctype}) extra_unused={extra_unused}"

                if v3_data is not None:
                    resolved = _io.build_nested_inputs(resolved, v3_data)

                if ctype == "RemeshMesh":
                    if prof == "hard_surface":
                        assert resolved["sign_mode"] == {"sign_mode": "sdf", "qef": True, "manifold": False}
                    else:
                        assert resolved["sign_mode"] == {"sign_mode": "solid", "fill": 20.0, "qef": False}
                elif ctype == "DecimateMesh":
                    if prof == "hard_surface":
                        assert resolved["placement_mode"]["placement_mode"] == "qem"
                    else:
                        assert resolved["placement_mode"] == {"placement_mode": "midpoint"}

                if is_v3:
                    sig = inspect.signature(cls.execute)
                else:
                    fn = getattr(cls, cls.FUNCTION)
                    sig = inspect.signature(fn)
                    params = list(sig.parameters.values())
                    if params and params[0].name == "self":
                        sig = sig.replace(parameters=params[1:])
                sig.bind(**resolved)

            valid, err, good_outputs, node_errors = asyncio.run(
                execution.validate_prompt(str(uuid.uuid4()), wf, None)
            )
            assert valid is True, f"ComfyUI v0.48.0 validate_prompt failed for {label}: err={err}, node_errors={node_errors}"
            assert "70" in good_outputs

    # Verify _patch_glb_with_alpha produces valid RGBA + BLEND GLB
    import torch
    import trimesh
    import numpy as np
    from PIL import Image
    from src.assets.glb_validator import validate_glb_file

    box = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
    uv = np.zeros((len(box.vertices), 2), dtype=np.float64)
    rgb_img = Image.new("RGB", (64, 64), (120, 180, 220))
    mat = trimesh.visual.material.PBRMaterial(baseColorTexture=rgb_img)
    box.visual = trimesh.visual.TextureVisuals(uv=uv, material=mat)
    raw_glb = trimesh.exchange.gltf.export_glb(box)

    alpha_t = torch.ones((64, 64, 3), dtype=torch.float32)
    alpha_t[:32, :, :] = 0.0
    patched_glb = om_mod._patch_glb_with_alpha(raw_glb, alpha_t, "AUTO", 0.5)
    patched_path = tmp_path / "alpha_patched.glb"
    patched_path.write_bytes(patched_glb)
    rep = validate_glb_file(patched_path, require_textures=True)
    assert rep.alpha_mode == "MASK"
    assert rep.has_alpha_texture is True

    blend_t = torch.full((64, 64, 3), 0.5, dtype=torch.float32)
    blend_glb = om_mod._patch_glb_with_alpha(raw_glb, blend_t, "AUTO", 0.5)
    blend_path = tmp_path / "alpha_blend.glb"
    blend_path.write_bytes(blend_glb)
    rep_blend = validate_glb_file(blend_path, require_textures=True)
    assert rep_blend.alpha_mode == "BLEND"
    assert rep_blend.has_alpha_texture is True

    # Verify OpenMeshSaveStageCheckpoint + OpenMeshLoadStageCheckpoint zstd roundtrip
    from comfy_api.latest import Types

    ckpt_dir = tmp_path / "stage_ckpts"
    vox = Types.VOXEL(torch.ones((1, 4, 4, 4), dtype=torch.float32), resolution=32)
    lat = {"samples": torch.randn((1, 32, 8, 1)), "coords": torch.zeros((8, 4), dtype=torch.int32)}
    om_mod.OpenMeshSaveStageCheckpoint.execute(
        stage_name="stage1_structure",
        checkpoint_dir=str(ckpt_dir),
        compression="zstd",
        voxel=vox,
        telemetry_path=str(tmp_path / "tel1.json"),
    )
    om_mod.OpenMeshSaveStageCheckpoint.execute(
        stage_name="stage3_shape_hr",
        checkpoint_dir=str(ckpt_dir),
        compression="zstd",
        latent=lat,
        telemetry_path=str(tmp_path / "tel3.json"),
    )
    assert (ckpt_dir / "stage1_structure.meta.json").exists()
    assert (ckpt_dir / "stage3_shape_hr.meta.json").exists()
    loaded_v_out = om_mod.OpenMeshLoadStageCheckpoint.execute("stage1_structure", str(ckpt_dir))
    assert torch.allclose(loaded_v_out.args[0].data, vox.data)
    loaded_l_out = om_mod.OpenMeshLoadStageCheckpoint.execute("stage3_shape_hr", str(ckpt_dir))
    assert torch.allclose(loaded_l_out.args[1]["samples"], lat["samples"])
