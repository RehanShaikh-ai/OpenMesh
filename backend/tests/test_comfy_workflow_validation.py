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

from workflow_builder import build_comfy_workflow  # noqa: E402


def test_checkpoints_strictly_bf16_unquantized() -> None:
    for m in ("pixal3d", "trellis2"):
        specs = checkpoints_for_model(m)
        assert len(specs) >= 4
        names = [s.local_filename for s in specs]
        assert all("int8" not in n.lower() for n in names)
        if m == "pixal3d":
            assert "pixal3d_bf16.safetensors" in names
            assert "moge_2_vitl_normal_fp16.safetensors" in names
        else:
            assert "trellis_2_bf16.safetensors" in names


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
        "diffusion_models": ["pixal3d_bf16.safetensors", "trellis_2_bf16.safetensors"],
        "unet": ["pixal3d_bf16.safetensors", "trellis_2_bf16.safetensors"],
        "vae": ["trellis_2_shape_vae_bf16.safetensors", "trellis_2_texture_vae_bf16.safetensors"],
        "clip_vision": ["dino_v3_L_naf_fp32.safetensors", "dino_v3_vit_l.safetensors"],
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
        for model_id in ("pixal3d", "trellis2"):
            for obj_info in (None, fake_object_info):
                wf = build_comfy_workflow(
                    model_id=model_id,
                    input_image_name="sample.png",
                    output_prefix="3d/test_job",
                    telemetry_path="/tmp/telemetry.json",
                    object_info=obj_info,
                )
                for node_id, node_def in wf.items():
                    ctype = node_def["class_type"]
                    assert ctype in known_classes, f"Node #{node_id} class_type '{ctype}' missing in ComfyUI v0.48.0!"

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
                    assert not missing_required, f"{model_id} node #{node_id} ({ctype}) missing_required={missing_required}"
                    assert not extra_unused, f"{model_id} node #{node_id} ({ctype}) extra_unused={extra_unused}"

                    if v3_data is not None:
                        resolved = _io.build_nested_inputs(resolved, v3_data)

                    if ctype == "RemeshMesh":
                        assert resolved["sign_mode"] == {"sign_mode": "solid", "fill": 20.0, "qef": False}
                    elif ctype == "DecimateMesh":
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
                assert valid is True, f"ComfyUI v0.48.0 validate_prompt failed for {model_id}: err={err}, node_errors={node_errors}"
                assert "70" in good_outputs
