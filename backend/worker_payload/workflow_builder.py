from __future__ import annotations

from typing import Any

# Human-readable pipeline stages mapped to deterministic node IDs in our API graph
NODE_STAGE_LABELS: dict[str, str] = {
    "10": "Loading Approved Cutout",
    "11": "Preparing Foreground Mask",
    "12": "Framing Subject (1024x1024)",
    "20": "Loading BF16 Diffusion Checkpoint",
    "21": "Loading BF16 Shape VAE",
    "22": "Loading BF16 Texture VAE",
    "23": "Loading DINOv3 Vision Encoder",
    "24": "Loading MoGe-2 Camera Estimator",
    "25": "Estimating Camera Intrinsics (MoGe-2)",
    "26": "Deriving Camera Horizontal FoV",
    "27": "Extracting Pixel-Aligned DINOv3+NAF Features",
    "28": "Extracting DINOv3 Semantic Features",
    "30": "Configuring Structure Flow Guidance",
    "31": "Rescaling Structure Guidance",
    "32": "Configuring Flow-Matching Schedule",
    "33": "Initializing 3D Sparse Structure Grid",
    "34": "Sampling 3D Coarse Structure (Stage 1/4)",
    "35": "Decoding Sparse Voxel Occupancy",
    "40": "Preparing 512 Base Shape Latents",
    "41": "Configuring Shape Flow Guidance",
    "42": "Rescaling Shape Guidance",
    "43": "Sampling 512 Base Geometry (Stage 2/4)",
    "44": "Upsampling O-Voxel Cascade to 1536 (49,152 Token Budget)",
    "45": "Sampling 1536 High-Resolution Geometry (Stage 3/4)",
    "46": "Decoding High-Resolution O-Voxel Surface",
    "47": "Recording Raw Extracted Surface Telemetry",
    "50": "Preparing 3D PBR Material Latents",
    "51": "Sampling 3D PBR Material Volume (Stage 4/4)",
    "52": "Decoding Volumetric PBR Attributes",
    "60": "Watertight Surface Remeshing",
    "61": "Recording Remeshed Surface Telemetry",
    "62": "Decimating Master Mesh (1,000,000 Face Target)",
    "63": "Smoothing Vertex Normals",
    "64": "Unwrapping 4096px UV Atlas",
    "65": "Baking 4K Base Color, Roughness & Metallic Maps",
    "66": "Baking 4K High-to-Low Poly Normal Map",
    "67": "Baking 4K Ambient Occlusion Map",
    "68": "Binding PBR Textures to Master Mesh",
    "69": "Finalizing Tangents & Smooth Normals",
    "70": "Serializing Textured GLB Asset",
}


DEFAULT_GENERATION_PARAMS: dict[str, Any] = {
    "resolution": 1536,
    "texture_size": 4096,
    "max_num_tokens": 49152,
    "target_faces": 1_000_000,
    "seed": 42,
    "structure_steps": 12,
    "structure_cfg": 7.5,
    "shape_512_steps": 20,
    "shape_512_cfg": 7.5,
    "shape_hr_steps": 12,
    "shape_hr_cfg": 7.5,
    "texture_steps": 12,
    "texture_cfg": 1.0,
    "remesh_resolution": 768,
    "bake_normal_map": True,
    "bake_ao_map": True,
    "ao_samples": 64,
}


def merge_params(overrides: dict[str, Any] | None) -> dict[str, Any]:
    merged = dict(DEFAULT_GENERATION_PARAMS)
    if overrides:
        for k, v in overrides.items():
            if v is not None and k in merged:
                merged[k] = v
    return merged


def _format_dynamic_combo(
    object_info: dict[str, Any] | None,
    class_type: str,
    param_name: str,
    selected_key: str,
    sub_values: dict[str, Any],
) -> dict[str, Any]:
    """Serialize ComfyUI v0.48.0 V3 DynamicCombo inputs using flat dotted wire keys
    (`param_name: selected_key`, `param_name.sub_key: val`) expected by
    `comfy_api.latest._io.DynamicCombo._expand_schema_for_dynamic` and `build_nested_inputs`."""
    del object_info, class_type
    out: dict[str, Any] = {param_name: selected_key}
    for sub_k, sub_v in sub_values.items():
        out[f"{param_name}.{sub_k}"] = sub_v
    return out


def build_comfy_workflow(
    *,
    model_id: str,
    input_image_name: str,
    output_prefix: str,
    telemetry_path: str,
    params: dict[str, Any] | None = None,
    object_info: dict[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """Construct verified native ComfyUI v0.48.0 API workflow JSON for Pixal3D or TRELLIS.2 using BF16 weights only."""
    if model_id not in ("pixal3d", "trellis2"):
        raise ValueError(f"Unsupported model_id '{model_id}'")

    p = merge_params(params)
    seed = int(p["seed"]) & 0x7FFFFFFFFFFFFFFF
    resolution = int(p["resolution"])
    texture_size = int(p["texture_size"])
    max_num_tokens = int(p["max_num_tokens"])
    target_faces = int(p["target_faces"])
    remesh_res = int(p["remesh_resolution"])

    is_pixal = model_id == "pixal3d"
    unet_ckpt = "pixal3d_bf16.safetensors" if is_pixal else "trellis_2_bf16.safetensors"
    dino_ckpt = "dino_v3_L_naf_fp32.safetensors" if is_pixal else "dino_v3_vit_l.safetensors"
    pad_factor = 1.1 if is_pixal else 1.0

    graph: dict[str, dict[str, Any]] = {
        # 1. Load locally approved RGBA cutout & invert ComfyUI's (1 - alpha) mask back to foreground mask
        "10": {
            "class_type": "LoadImage",
            "inputs": {"image": input_image_name},
        },
        "11": {
            "class_type": "InvertMask",
            "inputs": {"mask": ["10", 1]},
        },
        "12": {
            "class_type": "ImageCropToMask",
            "inputs": {
                "images": ["10", 0],
                "masks": ["11", 0],
                "width": 1024,
                "height": 1024,
                "pad_factor": pad_factor,
                "grow_mask": 0,
                "background": "#000000",
            },
        },
        # 2. Load strictly unquantized BF16 diffusion + BF16 VAEs + DINOv3
        "20": {
            "class_type": "UNETLoader",
            "inputs": {"unet_name": unet_ckpt, "weight_dtype": "default"},
        },
        "21": {
            "class_type": "VAELoader",
            "inputs": {"vae_name": "trellis_2_shape_vae_bf16.safetensors"},
        },
        "22": {
            "class_type": "VAELoader",
            "inputs": {"vae_name": "trellis_2_texture_vae_bf16.safetensors"},
        },
        "23": {
            "class_type": "CLIPVisionLoader",
            "inputs": {"clip_name": dino_ckpt},
        },
    }

    if is_pixal:
        graph["24"] = {
            "class_type": "LoadMoGeModel",
            "inputs": {"model_name": "moge_2_vitl_normal_fp16.safetensors"},
        }
        graph["25"] = {
            "class_type": "MoGeInference",
            "inputs": {
                "moge_model": ["24", 0],
                "image": ["12", 0],
                "resolution_level": 9,
                "fov_x_degrees": 0.0,
                "batch_size": 1,
                "force_projection": True,
                "apply_mask": True,
                "refine_steps": 3,
            },
        }
        graph["26"] = {
            "class_type": "MoGeGeometryToFOV",
            "inputs": {
                "moge_geometry": ["25", 0],
                "axis": "horizontal",
                "unit": "degrees",
            },
        }
        graph["27"] = {
            "class_type": "Pixal3DConditioning",
            "inputs": {
                "clip_vision_model": ["23", 0],
                "image": ["12", 0],
                "camera_angle_x": ["26", 0],
            },
        }
        cond_node = "27"
    else:
        graph["28"] = {
            "class_type": "Trellis2Conditioning",
            "inputs": {
                "clip_vision_model": ["23", 0],
                "image": ["12", 0],
            },
        }
        cond_node = "28"

    # 3. Sparse Structure Stage (Stage 1/4)
    # Check whether CFGOverride exists in object_info; include official guidance chain matching Comfy-Org template
    has_cfg_override = object_info is None or "CFGOverride" in object_info
    if has_cfg_override:
        graph["30"] = {
            "class_type": "CFGOverride",
            "inputs": {"model": ["20", 0], "cfg": 1.0, "start_percent": 0.667, "end_percent": 1.0},
        }
        struct_cfg_src = ["30", 0]
    else:
        struct_cfg_src = ["20", 0]

    graph["31"] = {
        "class_type": "RescaleCFG",
        "inputs": {"model": struct_cfg_src, "multiplier": 0.7},
    }
    graph["32"] = {
        "class_type": "ModelSamplingSD3",
        "inputs": {"model": ["31", 0], "shift": 5.0},
    }
    graph["33"] = {
        "class_type": "EmptyTrellis2LatentStructure",
        "inputs": {"batch_size": 1},
    }
    graph["34"] = {
        "class_type": "KSampler",
        "inputs": {
            "model": ["32", 0],
            "seed": seed,
            "steps": int(p["structure_steps"]),
            "cfg": float(p["structure_cfg"]),
            "sampler_name": "euler",
            "scheduler": "normal",
            "positive": [cond_node, 0],
            "negative": [cond_node, 1],
            "latent_image": ["33", 0],
            "denoise": 1.0,
        },
    }
    graph["35"] = {
        "class_type": "VaeDecodeStructureTrellis2",
        "inputs": {"samples": ["34", 0], "vae": ["21", 0], "resolution": "32"},
    }

    # 4. Shape 512 + High-Resolution 1536 Cascade (Stages 2/4 & 3/4)
    graph["40"] = {
        "class_type": "Trellis2ShapeStage",
        "inputs": {
            "positive": [cond_node, 0],
            "negative": [cond_node, 1],
            "voxel": ["35", 0],
        },
    }
    if has_cfg_override:
        graph["41"] = {
            "class_type": "CFGOverride",
            "inputs": {"model": ["20", 0], "cfg": 1.0, "start_percent": 0.769, "end_percent": 1.0},
        }
        shape_cfg_src = ["41", 0]
    else:
        shape_cfg_src = ["20", 0]

    graph["42"] = {
        "class_type": "RescaleCFG",
        "inputs": {"model": shape_cfg_src, "multiplier": 0.5},
    }
    graph["43"] = {
        "class_type": "KSampler",
        "inputs": {
            "model": ["42", 0],
            "seed": (seed + 1) & 0x7FFFFFFFFFFFFFFF,
            "steps": int(p["shape_512_steps"]),
            "cfg": float(p["shape_512_cfg"]),
            "sampler_name": "euler",
            "scheduler": "normal",
            "positive": ["40", 0],
            "negative": ["40", 1],
            "latent_image": ["40", 2],
            "denoise": 1.0,
        },
    }
    graph["44"] = {
        "class_type": "OpenMeshUpsampleWithTokenBudget",
        "inputs": {
            "positive": ["40", 0],
            "negative": ["40", 1],
            "shape_latent": ["43", 0],
            "vae": ["21", 0],
            "target_resolution": resolution,
            "max_num_tokens": max_num_tokens,
            "telemetry_path": telemetry_path,
        },
    }
    graph["45"] = {
        "class_type": "KSampler",
        "inputs": {
            "model": ["42", 0],
            "seed": (seed + 2) & 0x7FFFFFFFFFFFFFFF,
            "steps": int(p["shape_hr_steps"]),
            "cfg": float(p["shape_hr_cfg"]),
            "sampler_name": "euler",
            "scheduler": "simple",
            "positive": ["44", 0],
            "negative": ["44", 1],
            "latent_image": ["44", 2],
            "denoise": 1.0,
        },
    }
    graph["46"] = {
        "class_type": "VaeDecodeShapeTrellis",
        "inputs": {"samples": ["45", 0], "vae": ["21", 0]},
    }
    graph["47"] = {
        "class_type": "OpenMeshMeshTelemetryTap",
        "inputs": {
            "mesh": ["46", 0],
            "stage_key": "raw_extracted",
            "telemetry_path": telemetry_path,
        },
    }

    # 5. Volumetric PBR Texture Stage (Stage 4/4)
    graph["50"] = {
        "class_type": "Trellis2TextureStage",
        "inputs": {
            "positive": ["44", 0],
            "negative": ["44", 1],
            "shape_latent": ["45", 0],
        },
    }
    graph["51"] = {
        "class_type": "KSampler",
        "inputs": {
            "model": ["20", 0],
            "seed": (seed + 3) & 0x7FFFFFFFFFFFFFFF,
            "steps": int(p["texture_steps"]),
            "cfg": float(p["texture_cfg"]),
            "sampler_name": "euler",
            "scheduler": "normal",
            "positive": ["50", 0],
            "negative": ["50", 1],
            "latent_image": ["50", 2],
            "denoise": 1.0,
        },
    }
    graph["52"] = {
        "class_type": "VaeDecodeTextureTrellis",
        "inputs": {
            "samples": ["51", 0],
            "vae": ["22", 0],
            "shape_subdivides": ["46", 1],
        },
    }

    # 6. Mesh Post-Processing, 1M-Face Decimation, 4K UV Unwrap & Full 4K PBR Baking
    remesh_combo = _format_dynamic_combo(
        object_info,
        "RemeshMesh",
        "sign_mode",
        "solid",
        {"fill": 20.0, "qef": False},
    )
    graph["60"] = {
        "class_type": "RemeshMesh",
        "inputs": {
            "mesh": ["47", 0],
            "resolution": remesh_res,
            **remesh_combo,
            "band": 1.0,
            "project_back": 0.0,
            "fix_poles": False,
            "smooth_iters": 20,
            "drop_small_components": 0.01,
            "precluster_max_verts": 20_000_000,
        },
    }
    graph["61"] = {
        "class_type": "OpenMeshMeshTelemetryTap",
        "inputs": {
            "mesh": ["60", 0],
            "stage_key": "remeshed",
            "telemetry_path": telemetry_path,
        },
    }

    decimate_combo = _format_dynamic_combo(
        object_info,
        "DecimateMesh",
        "placement_mode",
        "midpoint",
        {},
    )
    graph["62"] = {
        "class_type": "DecimateMesh",
        "inputs": {
            "mesh": ["61", 0],
            "target_face_count": target_faces,
            **decimate_combo,
        },
    }
    graph["63"] = {
        "class_type": "MeshSmoothNormals",
        "inputs": {"mesh": ["62", 0], "crease_angle": 180.0},
    }
    graph["64"] = {
        "class_type": "UnwrapMesh",
        "inputs": {
            "mesh": ["63", 0],
            "segmenter": "pec",
            "resolution": texture_size,
            "padding": 1,
            "weld_distance": 0.0002,
        },
    }
    graph["65"] = {
        "class_type": "BakeTextureFromVoxel",
        "inputs": {
            "mesh": ["64", 0],
            "voxel_colors": ["52", 0],
            "texture_size": texture_size,
            "reference_mesh": ["46", 0],
        },
    }

    apply_inputs: dict[str, Any] = {
        "mesh": ["64", 0],
        "base_color": ["65", 0],
        "metallic": ["65", 1],
        "roughness": ["65", 2],
    }

    if p.get("bake_normal_map", True):
        graph["66"] = {
            "class_type": "BakeNormalMapFromMesh",
            "inputs": {
                "low_poly": ["64", 0],
                "high_poly": ["61", 0],
                "resolution": texture_size,
                "cage_distance": 0.05,
                "ignore_backfaces": True,
            },
        }
        apply_inputs["normal_map"] = ["66", 0]

    if p.get("bake_ao_map", True):
        graph["67"] = {
            "class_type": "BakeAmbientOcclusion",
            "inputs": {
                "low_poly": ["64", 0],
                "high_poly": ["61", 0],
                "resolution": texture_size,
                "samples": int(p.get("ao_samples", 64)),
                "max_distance": 0.71,
                "strength": 1.0,
                "bias": 0.01,
            },
        }
        apply_inputs["occlusion"] = ["67", 0]

    graph["68"] = {
        "class_type": "ApplyTextureToMesh",
        "inputs": apply_inputs,
    }
    graph["69"] = {
        "class_type": "MeshSmoothNormals",
        "inputs": {"mesh": ["68", 0], "crease_angle": 180.0},
    }
    graph["70"] = {
        "class_type": "SaveGLB",
        "inputs": {
            "mesh": ["69", 0],
            "filename_prefix": output_prefix,
        },
    }

    return graph
