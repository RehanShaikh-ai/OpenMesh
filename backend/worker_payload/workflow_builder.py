from __future__ import annotations

from typing import Any

# Human-readable pipeline stages mapped to deterministic node IDs in our API graph
NODE_STAGE_LABELS: dict[str, str] = {
    "10": "Loading Approved Cutout",
    "11": "Preparing Foreground Mask",
    "12": "Framing Subject (1024x1024)",
    "13a": "Loading Left View",
    "13b": "Preparing Left Foreground Mask",
    "13c": "Framing Left View (1024x1024)",
    "14a": "Loading Back View",
    "14b": "Preparing Back Foreground Mask",
    "14c": "Framing Back View (1024x1024)",
    "15a": "Loading Right View",
    "15b": "Preparing Right Foreground Mask",
    "15c": "Framing Right View (1024x1024)",
    "20": "Loading BF16 Diffusion Checkpoint",
    "21": "Loading BF16 Shape VAE",
    "22": "Loading BF16 Texture VAE",
    "23": "Loading DINOv3 Vision Encoder",
    "24": "Loading MoGe-2 Camera Estimator",
    "25": "Estimating Camera Intrinsics (MoGe-2)",
    "26": "Deriving Camera Horizontal FoV",
    "27": "Extracting Pixel-Aligned DINOv3+NAF Features",
    "27m": "Fusing Multi-View DINOv3+NAF Features",
    "28": "Extracting DINOv3 Semantic Features",
    "30": "Configuring Structure Flow Guidance",
    "31": "Rescaling Structure Guidance",
    "32": "Configuring Flow-Matching Schedule",
    "33": "Initializing 3D Sparse Structure Grid",
    "34": "Sampling 3D Coarse Structure (Stage 1/4)",
    "35": "Decoding Sparse Voxel Occupancy",
    "35c": "Saving Stage 1 Structure Checkpoint",
    "40": "Preparing 512 Base Shape Latents",
    "41": "Configuring Shape Flow Guidance",
    "42": "Rescaling Shape Guidance",
    "43": "Sampling 512 Base Geometry (Stage 2/4)",
    "43c": "Saving Stage 2 Shape Checkpoint",
    "44": "Upsampling O-Voxel Cascade (Token Budget Enforcement)",
    "45": "Sampling High-Resolution Geometry (Stage 3/4)",
    "45c": "Saving Stage 3 HR Geometry Checkpoint",
    "46": "Decoding High-Resolution O-Voxel Surface",
    "47": "Recording Raw Extracted Surface Telemetry",
    "50": "Preparing 3D PBR Material Latents",
    "51": "Sampling 3D PBR Material Volume (Stage 4/4)",
    "52": "Decoding Volumetric PBR Attributes",
    "55": "Caching Intermediate Geometry & Material Data",
    "60": "Remeshing Surface",
    "61": "Recording Remeshed Surface Telemetry",
    "62": "Decimating Master Mesh",
    "63": "Smoothing Vertex Normals",
    "64": "Unwrapping UV Atlas",
    "65": "Baking Base Color, Roughness & Metallic Maps",
    "65a": "Baking Volumetric Alpha Channel",
    "66": "Baking High-to-Low Poly Normal Map",
    "67": "Baking Ambient Occlusion Map",
    "68": "Binding PBR Textures to Master Mesh",
    "69": "Finalizing Tangents & Smooth Normals",
    "70": "Serializing Textured GLB Asset",
    "80": "Loading Cached Geometry & PBR Voxels",
    "81": "Loading DINOv3 ViT-H Encoder (Direct3D-V3)",
    "82": "Loading Direct3D-V3 1.1 BF16 Refinement Model",
    "83": "Voxelizing SDF Conditioning (Direct3D-V3)",
    "84": "Refining High-Resolution SDF Geometry (Direct3D-V3)",
    "85": "Upsampling Direct3D-V3 SDF Cascade",
    "86": "Refining 1536 SDF Detail (Direct3D-V3)",
    "87": "Extracting Refined Surface Nets Mesh",
    "80c": "Loading Resumable Stage Checkpoint",
}


def workflow_stage_labels(graph: dict[str, dict[str, Any]]) -> dict[str, str]:
    labels = dict(NODE_STAGE_LABELS)
    if "62" in graph:
        faces = graph["62"]["inputs"]["target_face_count"]
        labels["62"] = f"{labels['62']} ({faces:,} Face Target)"
    for node_id, key in (("64", "resolution"), ("65", "texture_size"), ("65a", "texture_size"),
                         ("66", "resolution"), ("67", "resolution")):
        if node_id in graph:
            size = graph[node_id]["inputs"].get(key)
            if size is not None:
                labels[node_id] = f"{labels[node_id]} ({size}px)"
    return labels


GEOMETRY_PROFILES: dict[str, dict[str, Any]] = {
    "default": {
        "remesh_sign_mode": "solid",
        "remesh_fill": 20.0,
        "remesh_qef": False,
        "remesh_manifold": False,
        "remesh_project_back": 0.0,
        "remesh_fix_poles": False,
        "remesh_smooth_iters": 20,
        "decimate_mode": "midpoint",
        "line_quadric_weight": 0.0,
        "feature_edge_quadric_weight": 0.0,
        "feature_edge_min_dihedral_deg": 30.0,
        "clamp_v_to_edge": True,
        "crease_angle": 180.0,
        "uv_segmenter": "pec",
        "uv_padding": 1,
        "uv_weld_distance": 0.0002,
    },
    "hard_surface": {
        "remesh_sign_mode": "sdf",
        "remesh_fill": 20.0,
        "remesh_qef": True,
        "remesh_manifold": False,
        "remesh_project_back": 0.75,
        "remesh_fix_poles": True,
        "remesh_smooth_iters": 1,
        "decimate_mode": "qem",
        "line_quadric_weight": 2.0,
        "feature_edge_quadric_weight": 25.0,
        "feature_edge_min_dihedral_deg": 30.0,
        "clamp_v_to_edge": True,
        "crease_angle": 40.0,
        "uv_segmenter": "pec",
        "uv_padding": 4,
        "uv_weld_distance": 0.0002,
    },
    "organic": {
        "remesh_sign_mode": "solid",
        "remesh_fill": 20.0,
        "remesh_qef": False,
        "remesh_manifold": False,
        "remesh_project_back": 0.25,
        "remesh_fix_poles": False,
        "remesh_smooth_iters": 4,
        "decimate_mode": "midpoint",
        "line_quadric_weight": 0.0,
        "feature_edge_quadric_weight": 0.0,
        "feature_edge_min_dihedral_deg": 30.0,
        "clamp_v_to_edge": True,
        "crease_angle": 180.0,
        "uv_segmenter": "pec",
        "uv_padding": 2,
        "uv_weld_distance": 0.0002,
    },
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
    "strict_resolution": False,
    "preserve_alpha": True,
    "alpha_mode": "AUTO",
    "geometry_profile": "default",
    "remesh_sign_mode": None,
    "remesh_qef": None,
    "remesh_project_back": None,
    "remesh_smooth_iters": None,
    "remesh_fix_poles": None,
    "decimate_mode": None,
    "crease_angle": None,
    "uv_segmenter": None,
    "uv_padding": None,
    "cache_intermediates": True,
    "multiview_fov": 20.0,
}


def resolve_geometry_settings(params: dict[str, Any]) -> dict[str, Any]:
    """Resolve effective remesh/decimate/UV/normal settings from geometry_profile + explicit overrides."""
    profile_key = str(params.get("geometry_profile") or "default").lower()
    if profile_key not in GEOMETRY_PROFILES:
        profile_key = "default"
    cfg = dict(GEOMETRY_PROFILES[profile_key])
    cfg["geometry_profile"] = profile_key
    for key in (
        "remesh_sign_mode",
        "remesh_qef",
        "remesh_project_back",
        "remesh_smooth_iters",
        "remesh_fix_poles",
        "decimate_mode",
        "crease_angle",
        "uv_segmenter",
        "uv_padding",
    ):
        val = params.get(key)
        if val is not None:
            cfg[key] = val
    return cfg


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


def _build_remesh_combo(object_info: dict[str, Any] | None, gcfg: dict[str, Any]) -> dict[str, Any]:
    sign_mode = str(gcfg.get("remesh_sign_mode") or "solid").lower()
    qef = bool(gcfg.get("remesh_qef", sign_mode == "sdf"))
    if sign_mode == "sdf":
        sub = {"qef": qef, "manifold": bool(gcfg.get("remesh_manifold", False))}
    elif sign_mode == "udf":
        sub = {
            "qef": qef,
            "drop_inverted_components": bool(gcfg.get("drop_inverted_components", False)),
            "drop_enclosed_components": bool(gcfg.get("drop_enclosed_components", False)),
        }
    else:
        sign_mode = "solid"
        sub = {"fill": float(gcfg.get("remesh_fill", 20.0)), "qef": qef}
    return _format_dynamic_combo(object_info, "RemeshMesh", "sign_mode", sign_mode, sub)


def _build_decimate_combo(object_info: dict[str, Any] | None, gcfg: dict[str, Any]) -> dict[str, Any]:
    mode = str(gcfg.get("decimate_mode") or "midpoint").lower()
    if mode == "qem":
        sub = {
            "line_quadric_weight": float(gcfg.get("line_quadric_weight", 2.0)),
            "feature_edge_quadric_weight": float(gcfg.get("feature_edge_quadric_weight", 25.0)),
            "feature_edge_min_dihedral_deg": float(gcfg.get("feature_edge_min_dihedral_deg", 30.0)),
            "clamp_v_to_edge": bool(gcfg.get("clamp_v_to_edge", True)),
        }
    else:
        mode = "midpoint"
        sub = {}
    return _format_dynamic_combo(object_info, "DecimateMesh", "placement_mode", mode, sub)


def _append_postprocess_pipeline(
    graph: dict[str, dict[str, Any]],
    *,
    raw_mesh_ref: list[Any],
    reference_mesh_ref: list[Any],
    voxel_colors_ref: list[Any],
    output_prefix: str,
    telemetry_path: str,
    params: dict[str, Any],
    object_info: dict[str, Any] | None = None,
) -> None:
    """Append RemeshMesh -> DecimateMesh -> MeshSmoothNormals -> UnwrapMesh -> PBR Bake -> SaveGLB."""
    gcfg = resolve_geometry_settings(params)
    texture_size = int(params["texture_size"])
    target_faces = int(params["target_faces"])
    remesh_res = int(params["remesh_resolution"])
    crease_angle = float(gcfg.get("crease_angle", 180.0))

    remesh_combo = _build_remesh_combo(object_info, gcfg)
    graph["60"] = {
        "class_type": "RemeshMesh",
        "inputs": {
            "mesh": raw_mesh_ref,
            "resolution": remesh_res,
            **remesh_combo,
            "band": 1.0,
            "project_back": float(gcfg.get("remesh_project_back", 0.0)),
            "fix_poles": bool(gcfg.get("remesh_fix_poles", False)),
            "smooth_iters": int(gcfg.get("remesh_smooth_iters", 20)),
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

    decimate_combo = _build_decimate_combo(object_info, gcfg)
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
        "inputs": {"mesh": ["62", 0], "crease_angle": crease_angle},
    }
    graph["64"] = {
        "class_type": "UnwrapMesh",
        "inputs": {
            "mesh": ["63", 0],
            "segmenter": str(gcfg.get("uv_segmenter") or "pec"),
            "resolution": texture_size,
            "padding": int(gcfg.get("uv_padding", 1)),
            "weld_distance": float(gcfg.get("uv_weld_distance", 0.0002)),
        },
    }
    graph["65"] = {
        "class_type": "BakeTextureFromVoxel",
        "inputs": {
            "mesh": ["64", 0],
            "voxel_colors": voxel_colors_ref,
            "texture_size": texture_size,
            "reference_mesh": reference_mesh_ref,
        },
    }

    apply_inputs: dict[str, Any] = {
        "mesh": ["64", 0],
        "base_color": ["65", 0],
        "metallic": ["65", 1],
        "roughness": ["65", 2],
    }

    if params.get("bake_normal_map", True):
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

    if params.get("bake_ao_map", True):
        graph["67"] = {
            "class_type": "BakeAmbientOcclusion",
            "inputs": {
                "low_poly": ["64", 0],
                "high_poly": ["61", 0],
                "resolution": texture_size,
                "samples": int(params.get("ao_samples", 64)),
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
        "inputs": {"mesh": ["68", 0], "crease_angle": crease_angle},
    }

    preserve_alpha = bool(params.get("preserve_alpha", True))
    alpha_mode = str(params.get("alpha_mode", "AUTO")).upper()
    if alpha_mode not in ("AUTO", "BLEND", "MASK", "OPAQUE"):
        alpha_mode = "AUTO"

    if preserve_alpha and alpha_mode != "OPAQUE":
        graph["65a"] = {
            "class_type": "OpenMeshBakeAlphaFromVoxel",
            "inputs": {
                "mesh": ["64", 0],
                "voxel_colors": voxel_colors_ref,
                "texture_size": texture_size,
                "reference_mesh": reference_mesh_ref,
            },
        }
        graph["70"] = {
            "class_type": "OpenMeshSaveGLB",
            "inputs": {
                "mesh": ["69", 0],
                "filename_prefix": output_prefix,
                "alpha_map": ["65a", 0],
                "preserve_alpha": True,
                "alpha_mode": alpha_mode,
                "alpha_cutoff": 0.5,
            },
        }
    else:
        graph["70"] = {
            "class_type": "SaveGLB",
            "inputs": {
                "mesh": ["69", 0],
                "filename_prefix": output_prefix,
            },
        }


def build_comfy_workflow(
    *,
    model_id: str,
    input_image_name: str,
    output_prefix: str,
    telemetry_path: str,
    params: dict[str, Any] | None = None,
    object_info: dict[str, Any] | None = None,
    extra_view_images: dict[str, str] | None = None,
    cache_dir: str | None = None,
    checkpoint_dir: str | None = None,
    checkpoint_compression: str = "zstd",
    resume_from_stage: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Construct verified native ComfyUI v0.48.0 API workflow JSON for Pixal3D, Pixal3D Multiview, or TRELLIS.2 using BF16 weights only."""
    if model_id not in ("pixal3d", "pixal3d_multiview", "trellis2"):
        raise ValueError(f"Unsupported model_id '{model_id}'")

    eff_ckpt_dir = checkpoint_dir or cache_dir
    if resume_from_stage == "stage4_intermediates":
        if not eff_ckpt_dir:
            raise ValueError("checkpoint_dir or cache_dir is required to resume from stage4_intermediates")
        return build_reprocess_workflow(
            cache_dir=eff_ckpt_dir,
            output_prefix=output_prefix,
            telemetry_path=telemetry_path,
            params=params,
            object_info=object_info,
        )

    if resume_from_stage is not None and resume_from_stage not in (
        "stage1_structure",
        "stage2_shape_512",
        "stage3_shape_hr",
    ):
        raise ValueError(f"Unsupported resume_from_stage '{resume_from_stage}'")

    p = merge_params(params)
    seed = int(p["seed"]) & 0x7FFFFFFFFFFFFFFF
    resolution = int(p["resolution"])
    max_num_tokens = int(p["max_num_tokens"])

    is_multiview = model_id == "pixal3d_multiview"
    is_pixal = model_id in ("pixal3d", "pixal3d_multiview")
    if is_multiview:
        unet_ckpt = "pixal3d_multiview_bf16.safetensors"
    elif model_id == "pixal3d":
        unet_ckpt = "pixal3d_bf16.safetensors"
    else:
        unet_ckpt = "trellis_2_bf16.safetensors"
    dino_ckpt = "dino_v3_L_naf_fp32.safetensors" if is_pixal else "dino_v3_vit_l.safetensors"
    pad_factor = 1.1 if is_pixal else 1.0

    mv_pre_normalized = is_multiview and bool((params or {}).get("_multiview_normalized"))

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
    }
    if mv_pre_normalized:
        # Views are already shared-scale normalized to 1024x1024 (pad 1.1); composite on black without re-cropping
        graph["10bg"] = {
            "class_type": "EmptyImage",
            "inputs": {"width": 1024, "height": 1024, "batch_size": 1, "color": 0},
        }
        graph["12"] = {
            "class_type": "ImageCompositeMasked",
            "inputs": {
                "destination": ["10bg", 0],
                "source": ["10", 0],
                "x": 0,
                "y": 0,
                "resize_source": True,
                "mask": ["11", 0],
            },
        }
    else:
        graph["12"] = {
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
        }

    # 2. Load strictly unquantized BF16 diffusion + BF16 VAEs + DINOv3
    graph.update({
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
    })

    if is_multiview:
        mv_fov = float(p.get("multiview_fov", 20.0))
        if mv_fov <= 0.0:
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
            fov_val: Any = ["26", 0]
        else:
            fov_val = mv_fov

        mv_inputs: dict[str, Any] = {
            "clip_vision_model": ["23", 0],
            "fov": fov_val,
            "front": ["12", 0],
        }
        view_prefixes = {"left": "13", "back": "14", "right": "15"}
        extra_views = extra_view_images or {}
        for view_name, pfx in view_prefixes.items():
            img_name = extra_views.get(view_name)
            if not img_name:
                continue
            graph[f"{pfx}a"] = {"class_type": "LoadImage", "inputs": {"image": img_name}}
            graph[f"{pfx}b"] = {"class_type": "InvertMask", "inputs": {"mask": [f"{pfx}a", 1]}}
            if mv_pre_normalized:
                graph[f"{pfx}c"] = {
                    "class_type": "ImageCompositeMasked",
                    "inputs": {
                        "destination": ["10bg", 0],
                        "source": [f"{pfx}a", 0],
                        "x": 0,
                        "y": 0,
                        "resize_source": True,
                        "mask": [f"{pfx}b", 0],
                    },
                }
            else:
                graph[f"{pfx}c"] = {
                    "class_type": "ImageCropToMask",
                    "inputs": {
                        "images": [f"{pfx}a", 0],
                        "masks": [f"{pfx}b", 0],
                        "width": 1024,
                        "height": 1024,
                        "pad_factor": 1.1,
                        "grow_mask": 0,
                        "background": "#000000",
                    },
                }
            mv_inputs[view_name] = [f"{pfx}c", 0]

        graph["27m"] = {
            "class_type": "Pixal3DMultiViewConditioning",
            "inputs": mv_inputs,
        }
        cond_node = "27m"
    elif model_id == "pixal3d":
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
    save_stage_ckpts = bool(eff_ckpt_dir and p.get("cache_intermediates", True))

    if resume_from_stage in ("stage1_structure", "stage2_shape_512", "stage3_shape_hr"):
        if not eff_ckpt_dir:
            raise ValueError(f"checkpoint_dir or cache_dir is required to resume from {resume_from_stage}")
        graph["80c"] = {
            "class_type": "OpenMeshLoadStageCheckpoint",
            "inputs": {
                "stage_name": resume_from_stage,
                "checkpoint_dir": eff_ckpt_dir,
                "telemetry_path": telemetry_path,
            },
        }

    if resume_from_stage is None:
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
        voxel_ref: list[Any] = ["35", 0]
        if save_stage_ckpts:
            graph["35c"] = {
                "class_type": "OpenMeshSaveStageCheckpoint",
                "inputs": {
                    "stage_name": "stage1_structure",
                    "checkpoint_dir": eff_ckpt_dir,
                    "compression": checkpoint_compression,
                    "voxel": ["35", 0],
                    "telemetry_path": telemetry_path,
                },
            }
            voxel_ref = ["35c", 0]
    else:
        voxel_ref = ["80c", 0]

    # 4. Shape 512 + High-Resolution 1536 Cascade (Stages 2/4 & 3/4)
    if resume_from_stage in (None, "stage1_structure", "stage2_shape_512"):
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

    if resume_from_stage in (None, "stage1_structure"):
        graph["40"] = {
            "class_type": "Trellis2ShapeStage",
            "inputs": {
                "positive": [cond_node, 0],
                "negative": [cond_node, 1],
                "voxel": voxel_ref,
            },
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
        shape_512_ref: list[Any] = ["43", 0]
        if save_stage_ckpts:
            graph["43c"] = {
                "class_type": "OpenMeshSaveStageCheckpoint",
                "inputs": {
                    "stage_name": "stage2_shape_512",
                    "checkpoint_dir": eff_ckpt_dir,
                    "compression": checkpoint_compression,
                    "latent": ["43", 0],
                    "telemetry_path": telemetry_path,
                },
            }
            shape_512_ref = ["43c", 1]
        up_pos_ref: list[Any] = ["40", 0]
        up_neg_ref: list[Any] = ["40", 1]
    elif resume_from_stage == "stage2_shape_512":
        shape_512_ref = ["80c", 1]
        up_pos_ref = [cond_node, 0]
        up_neg_ref = [cond_node, 1]

    if resume_from_stage in (None, "stage1_structure", "stage2_shape_512"):
        graph["44"] = {
            "class_type": "OpenMeshUpsampleWithTokenBudget",
            "inputs": {
                "positive": up_pos_ref,
                "negative": up_neg_ref,
                "shape_latent": shape_512_ref,
                "vae": ["21", 0],
                "target_resolution": resolution,
                "max_num_tokens": max_num_tokens,
                "telemetry_path": telemetry_path,
                "strict_resolution": bool(p.get("strict_resolution", False)),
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
        shape_hr_ref: list[Any] = ["45", 0]
        if save_stage_ckpts:
            graph["45c"] = {
                "class_type": "OpenMeshSaveStageCheckpoint",
                "inputs": {
                    "stage_name": "stage3_shape_hr",
                    "checkpoint_dir": eff_ckpt_dir,
                    "compression": checkpoint_compression,
                    "latent": ["45", 0],
                    "telemetry_path": telemetry_path,
                },
            }
            shape_hr_ref = ["45c", 1]
        tex_pos_ref: list[Any] = ["44", 0]
        tex_neg_ref: list[Any] = ["44", 1]
    else:
        shape_hr_ref = ["80c", 1]
        tex_pos_ref = [cond_node, 0]
        tex_neg_ref = [cond_node, 1]

    graph["46"] = {
        "class_type": "VaeDecodeShapeTrellis",
        "inputs": {"samples": shape_hr_ref, "vae": ["21", 0]},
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
            "positive": tex_pos_ref,
            "negative": tex_neg_ref,
            "shape_latent": shape_hr_ref,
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

    # 5b. Optional Intermediate Cache (zero-inference re-remesh / re-bake)
    raw_mesh_ref: list[Any] = ["47", 0]
    if eff_ckpt_dir and p.get("cache_intermediates", True):
        graph["55"] = {
            "class_type": "OpenMeshSaveIntermediateCache",
            "inputs": {
                "mesh": ["47", 0],
                "shape_latent": shape_hr_ref,
                "voxel_colors": ["52", 0],
                "cache_dir": eff_ckpt_dir,
                "telemetry_path": telemetry_path,
                "compression": checkpoint_compression,
            },
        }
        raw_mesh_ref = ["55", 0]

    # 6. Mesh Post-Processing, Decimation, UV Unwrap & Full PBR Baking
    _append_postprocess_pipeline(
        graph,
        raw_mesh_ref=raw_mesh_ref,
        reference_mesh_ref=["46", 0],
        voxel_colors_ref=["52", 0],
        output_prefix=output_prefix,
        telemetry_path=telemetry_path,
        params=p,
        object_info=object_info,
    )

    return graph


def build_reprocess_workflow(
    *,
    cache_dir: str,
    output_prefix: str,
    telemetry_path: str,
    params: dict[str, Any] | None = None,
    object_info: dict[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """Re-run remesh, decimation, UV unwrapping, and PBR baking from cached intermediates without Stage 1-4 diffusion."""
    p = merge_params(params)
    graph: dict[str, dict[str, Any]] = {
        "80": {
            "class_type": "OpenMeshLoadIntermediateCache",
            "inputs": {
                "cache_dir": cache_dir,
                "telemetry_path": telemetry_path,
            },
        },
    }
    _append_postprocess_pipeline(
        graph,
        raw_mesh_ref=["80", 0],
        reference_mesh_ref=["80", 0],
        voxel_colors_ref=["80", 1],
        output_prefix=output_prefix,
        telemetry_path=telemetry_path,
        params=p,
        object_info=object_info,
    )
    return graph


def build_direct3d_refine_workflow(
    *,
    cache_dir: str,
    input_image_name: str,
    output_prefix: str,
    telemetry_path: str,
    params: dict[str, Any] | None = None,
    object_info: dict[str, Any] | None = None,
    start_resolution: int = 1024,
    upsample_1536: bool = False,
) -> dict[str, dict[str, Any]]:
    """Experimental optional Direct3D-V3 1.1 BF16 SDF mesh refinement workflow over a cached coarse/generated mesh."""
    if start_resolution not in (512, 1024, 1536):
        raise ValueError(f"Unsupported Direct3D-V3 start_resolution '{start_resolution}'")
    p = merge_params(params)
    seed = int(p["seed"]) & 0x7FFFFFFFFFFFFFFF
    denoise = float((params or {}).get("direct3d_denoise", 0.55))
    steps = int((params or {}).get("direct3d_steps", 20))
    cfg = float((params or {}).get("direct3d_cfg", 7.0))

    graph: dict[str, dict[str, Any]] = {
        "10": {"class_type": "LoadImage", "inputs": {"image": input_image_name}},
        "11": {"class_type": "InvertMask", "inputs": {"mask": ["10", 1]}},
        "80": {
            "class_type": "OpenMeshLoadIntermediateCache",
            "inputs": {"cache_dir": cache_dir, "telemetry_path": telemetry_path},
        },
        "81": {
            "class_type": "CLIPVisionLoader",
            "inputs": {"clip_name": "dino_v3_vit_h_bf16.safetensors"},
        },
        "82": {
            "class_type": "UNETLoader",
            "inputs": {
                "unet_name": f"direct3d_v3_1.1_{start_resolution}_bf16.safetensors",
                "weight_dtype": "default",
            },
        },
        "83": {
            "class_type": "Direct3DV3Conditioning",
            "inputs": {
                "clip_vision": ["81", 0],
                "resolution": str(start_resolution),
                "mesh": ["80", 0],
                "front_image": ["10", 0],
                "front_mask": ["11", 0],
            },
        },
        "84": {
            "class_type": "KSampler",
            "inputs": {
                "model": ["82", 0],
                "seed": seed,
                "steps": steps,
                "cfg": cfg,
                "sampler_name": "euler",
                "scheduler": "normal",
                "positive": ["83", 0],
                "negative": ["83", 1],
                "latent_image": ["83", 2],
                "denoise": denoise,
            },
        },
    }

    latent_ref: list[Any] = ["84", 0]
    if upsample_1536 and start_resolution < 1536:
        graph["82b"] = {
            "class_type": "UNETLoader",
            "inputs": {
                "unet_name": "direct3d_v3_1.1_1536_bf16.safetensors",
                "weight_dtype": "default",
            },
        }
        graph["85"] = {
            "class_type": "Direct3DV3UpsampleStage",
            "inputs": {
                "positive": ["83", 0],
                "samples": ["84", 0],
                "resolution": "1536",
            },
        }
        graph["86"] = {
            "class_type": "KSampler",
            "inputs": {
                "model": ["82b", 0],
                "seed": (seed + 1) & 0x7FFFFFFFFFFFFFFF,
                "steps": max(8, steps // 2),
                "cfg": cfg,
                "sampler_name": "euler",
                "scheduler": "normal",
                "positive": ["85", 0],
                "negative": ["85", 1],
                "latent_image": ["85", 2],
                "denoise": denoise,
            },
        }
        latent_ref = ["86", 0]

    graph["87"] = {
        "class_type": "Direct3DV3Decode",
        "inputs": {"samples": latent_ref},
    }
    _append_postprocess_pipeline(
        graph,
        raw_mesh_ref=["87", 0],
        reference_mesh_ref=["80", 0],
        voxel_colors_ref=["80", 1],
        output_prefix=output_prefix,
        telemetry_path=telemetry_path,
        params=p,
        object_info=object_info,
    )
    return graph
