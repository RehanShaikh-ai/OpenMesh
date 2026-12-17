from __future__ import annotations

import gzip
import hashlib
import io
import json
import os
import shutil
import struct
import subprocess
import time
from pathlib import Path
from typing_extensions import override

import comfy.model_management
import comfy.utils
import folder_paths
import numpy as np
import torch
from PIL import Image
from comfy.cli_args import args
from comfy_api.latest import ComfyExtension, IO, Types, UI
from comfy_extras.nodes_mesh_postprocess import (
    _back_project_positions,
    _bake_position_map,
    _normalize_uvs_to_unit,
    _prepare_gpu_mesh_processing,
    _sample_voxel_attrs_per_texel,
    _seam_fill,
)
from comfy_extras.nodes_save_3d import get_mesh_batch_item, mesh_item_to_glb_bytes
from comfy_extras.nodes_trellis2 import (
    Trellis2UpsampleStage,
    _conditioning_set_extras,
    _proj_pack_from_conditioning,
    compute_stage_proj_feats,
    flatten_batched_sparse_latent,
    infer_batched_coord_layout,
    shape_norm,
    split_batched_sparse_latent,
)


def _merge_telemetry(telemetry_path: str, payload: dict) -> None:
    if not telemetry_path:
        return
    p = Path(telemetry_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    existing: dict = {}
    if p.exists():
        try:
            existing = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            existing = {}
    existing.update(payload)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    os.replace(tmp, p)


class OpenMeshUpsampleWithTokenBudget(IO.ComfyNode):
    """Wraps ComfyUI v0.48.0's Trellis2UpsampleStage to enforce `max_num_tokens` (49,152 default)
    and record exact factual stage-1 tokens, raw target tokens, effective tokens, and effective resolution."""

    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="OpenMeshUpsampleWithTokenBudget",
            category="model/conditioning/trellis",
            display_name="OpenMesh Trellis2/Pixal3D Upsample (Token Budget + Telemetry)",
            inputs=[
                IO.Conditioning.Input("positive"),
                IO.Conditioning.Input("negative"),
                IO.Latent.Input("shape_latent"),
                IO.Vae.Input("vae"),
                IO.Int.Input("target_resolution", default=1536, min=1024, max=2048, step=128),
                IO.Int.Input("max_num_tokens", default=49152, min=8192, max=262144, step=1024),
                IO.String.Input("telemetry_path", default=""),
                IO.Boolean.Input("strict_resolution", default=False, optional=True),
            ],
            outputs=[
                IO.Conditioning.Output(display_name="positive"),
                IO.Conditioning.Output(display_name="negative"),
                IO.Latent.Output(),
            ],
        )

    @classmethod
    def execute(
        cls,
        positive,
        negative,
        shape_latent,
        vae,
        target_resolution: int,
        max_num_tokens: int,
        telemetry_path: str = "",
        strict_resolution: bool = False,
    ):
        device = comfy.model_management.get_torch_device()
        vae.prepare_decode(shape_latent["samples"].shape)

        _, _, stage1_tokens = infer_batched_coord_layout(shape_latent["coords"])
        coord_counts = shape_latent.get("coord_counts")
        shape_vae = vae.first_stage_model
        lr_resolution = 512
        proj_pack = _proj_pack_from_conditioning(positive)
        pixal3d_mode = proj_pack is not None

        if coord_counts is None:
            feats, coords_512 = flatten_batched_sparse_latent(
                shape_latent["samples"], shape_latent["coords"], coord_counts
            )
            slat = shape_norm(feats.to(device), coords_512.to(device))
            sample_hr_coords = [shape_vae.upsample_shape(slat.to(vae.vae_dtype), upsample_times=4)]
        else:
            items = split_batched_sparse_latent(
                shape_latent["samples"], shape_latent["coords"], coord_counts
            )
            sample_hr_coords = []
            for feats_i, coords_i in items:
                coords_i = coords_i.to(device).clone()
                coords_i[:, 0] = 0
                slat_i = shape_norm(feats_i.to(device), coords_i)
                sample_hr_coords.append(shape_vae.upsample_shape(slat_i.to(vae.vae_dtype), upsample_times=4))

        def _quantize_at(res_candidate: int):
            q_list = [
                Trellis2UpsampleStage._quantize_unique(hr_c, lr_resolution, res_candidate, pixal3d_mode)
                for hr_c in sample_hr_coords
            ]
            per_counts = []
            for offset, qu in enumerate(q_list):
                qu[:, 0] = offset
                per_counts.append(int(qu.shape[0]))
            c_cat = torch.cat(q_list, dim=0)
            c_tensor = torch.tensor(per_counts, dtype=torch.int64)
            b_sz, _, m_toks = infer_batched_coord_layout(c_cat)
            return c_cat, c_tensor, b_sz, m_toks

        coords, counts, batch_size, raw_tokens_at_target = _quantize_at(target_resolution)
        hr_resolution = int(target_resolution)
        max_tokens_out = int(raw_tokens_at_target)

        if strict_resolution:
            if max_tokens_out > max_num_tokens:
                suggested_budget = ((max_tokens_out + 4095) // 4096) * 4096
                _merge_telemetry(
                    telemetry_path,
                    {
                        "requested_resolution": int(target_resolution),
                        "effective_resolution": int(target_resolution),
                        "token_budget": int(max_num_tokens),
                        "stage1_512_tokens": int(stage1_tokens),
                        "raw_tokens_at_target": int(raw_tokens_at_target),
                        "effective_highres_tokens": int(max_tokens_out),
                        "strict_resolution": True,
                        "strict_resolution_rejected": True,
                    },
                )
                raise RuntimeError(
                    f"Strict resolution ({target_resolution}) requires {max_tokens_out:,} active sparse voxel tokens, "
                    f"exceeding the configured token budget ({max_num_tokens:,}). "
                    f"Increase Token Budget to at least {suggested_budget:,} in Settings or disable Strict Resolution."
                )
        else:
            # Match upstream cascade safety rule: step down by 128 if active sparse voxels exceed max_num_tokens
            while max_tokens_out > max_num_tokens and hr_resolution > 1024:
                hr_resolution -= 128
                coords, counts, batch_size, max_tokens_out = _quantize_at(hr_resolution)

        if max_tokens_out > max_num_tokens:
            _merge_telemetry(
                telemetry_path,
                {
                    "requested_resolution": int(target_resolution),
                    "effective_resolution": int(hr_resolution),
                    "token_budget": int(max_num_tokens),
                    "stage1_512_tokens": int(stage1_tokens),
                    "raw_tokens_at_target": int(raw_tokens_at_target),
                    "effective_highres_tokens": int(max_tokens_out),
                    "token_budget_exceeded_even_at_1024": True,
                },
            )
            raise RuntimeError(
                f"Active sparse voxel tokens ({max_tokens_out:,} at {hr_resolution} grid; "
                f"{raw_tokens_at_target:,} at {target_resolution}) exceed configured token budget ({max_num_tokens:,}). "
                f"Increase token budget in Advanced Settings or simplify foreground crop."
            )

        coord_resolution = hr_resolution // 16
        latent = torch.zeros(batch_size, 32, max_tokens_out, 1)

        extras = {
            "trellis2_generation_mode": "shape_generation",
            "trellis2_coords": coords,
            "trellis2_coord_counts": counts,
        }
        if proj_pack is not None:
            extras["trellis2_proj_feats"] = compute_stage_proj_feats(
                proj_pack, "shape_1024", coords=coords, coord_resolution=coord_resolution
            )
        positive_out = _conditioning_set_extras(positive, extras)
        negative_out = _conditioning_set_extras(negative, extras)
        out_latent = {
            "samples": latent,
            "coords": coords,
            "coord_counts": counts,
            "coord_resolution": coord_resolution,
            "type": "trellis2",
            "model_frame": shape_latent.get("model_frame", "y_up" if proj_pack is not None else "z_up"),
        }

        _merge_telemetry(
            telemetry_path,
            {
                "requested_resolution": int(target_resolution),
                "effective_resolution": int(hr_resolution),
                "coord_resolution": int(coord_resolution),
                "token_budget": int(max_num_tokens),
                "stage1_512_tokens": int(stage1_tokens),
                "raw_tokens_at_target": int(raw_tokens_at_target),
                "effective_highres_tokens": int(max_tokens_out),
                "texture_tokens": int(max_tokens_out),
                "strict_resolution": bool(strict_resolution),
                "resolution_capped_by_token_budget": bool(hr_resolution < target_resolution),
            },
        )
        return IO.NodeOutput(positive_out, negative_out, out_latent)


class OpenMeshMeshTelemetryTap(IO.ComfyNode):
    """Pass-through mesh tap recording exact vertex and triangle counts at each post-processing stage."""

    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="OpenMeshMeshTelemetryTap",
            category="3d/telemetry",
            display_name="OpenMesh Mesh Telemetry Tap",
            inputs=[
                IO.Mesh.Input("mesh"),
                IO.String.Input("stage_key", default="raw_extracted"),
                IO.String.Input("telemetry_path", default=""),
            ],
            outputs=[
                IO.Mesh.Output("mesh"),
            ],
        )

    @classmethod
    def execute(cls, mesh, stage_key: str, telemetry_path: str = ""):
        faces = None
        verts = None
        try:
            # ComfyUI MESH wrapper holds .vertices / .faces tensors (batched or single)
            f_attr = getattr(mesh, "faces", None)
            v_attr = getattr(mesh, "vertices", None)
            if isinstance(f_attr, (list, tuple)) and f_attr:
                f_attr = f_attr[0]
            if isinstance(v_attr, (list, tuple)) and v_attr:
                v_attr = v_attr[0]
            if hasattr(f_attr, "shape"):
                faces = int(f_attr.shape[-2]) if f_attr.ndim >= 2 else int(f_attr.shape[0])
            if hasattr(v_attr, "shape"):
                verts = int(v_attr.shape[-2]) if v_attr.ndim >= 2 else int(v_attr.shape[0])
        except Exception:
            pass

        payload = {}
        if faces is not None:
            payload[f"{stage_key}_faces"] = faces
        if verts is not None:
            payload[f"{stage_key}_vertices"] = verts
        if payload:
            _merge_telemetry(telemetry_path, payload)
        return IO.NodeOutput(mesh)


def _bake_alpha_item(
    verts_t: torch.Tensor,
    faces_t: torch.Tensor,
    uvs_t: torch.Tensor,
    voxel_coords: torch.Tensor,
    voxel_colors: torch.Tensor,
    resolution: int,
    texture_size: int,
    ref_item: tuple[torch.Tensor, torch.Tensor] | None,
) -> torch.Tensor:
    """Bake channel-5 voxel opacity onto the normalized UV atlas as a 3-channel grayscale [H,W,3] map."""
    if voxel_colors.shape[-1] < 6 or voxel_coords.shape[0] == 0 or faces_t.numel() == 0:
        return torch.ones((texture_size, texture_size, 3), dtype=torch.float32)

    v_np = verts_t.detach().cpu().numpy().astype(np.float32)
    f_np = faces_t.detach().cpu().numpy().astype(np.uint32)
    uv_np = _normalize_uvs_to_unit(
        uvs_t.detach().cpu().numpy().astype(np.float32), True, log_prefix="[OpenMeshBakeAlpha] "
    )
    position_map, mask = _bake_position_map(v_np, f_np, uv_np, texture_size)
    if ref_item is not None:
        position_map = _back_project_positions(position_map, mask, ref_item[0], ref_item[1])
    attrs = _sample_voxel_attrs_per_texel(position_map, mask, voxel_coords, voxel_colors, resolution)
    alpha_1ch = np.clip(attrs[..., 5:6], 0.0, 1.0)
    alpha_rgb = np.repeat(alpha_1ch, 3, axis=-1)
    alpha_filled = _seam_fill(alpha_rgb, mask)
    return torch.from_numpy(np.ascontiguousarray(alpha_filled)).float().clamp(0.0, 1.0).cpu()


class OpenMeshBakeAlphaFromVoxel(IO.ComfyNode):
    """Samples the 6th volumetric PBR channel (alpha) from VaeDecodeTextureTrellis onto the mesh's UV atlas."""

    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="OpenMeshBakeAlphaFromVoxel",
            category="3d/texturing",
            display_name="OpenMesh Bake Alpha From Voxel",
            inputs=[
                IO.Mesh.Input("mesh"),
                IO.Voxel.Input("voxel_colors"),
                IO.Int.Input("texture_size", display_name="resolution", default=2048, min=64, max=8192),
                IO.Mesh.Input("reference_mesh", optional=True),
            ],
            outputs=[
                IO.Image.Output(display_name="alpha"),
            ],
        )

    @classmethod
    def execute(cls, mesh, voxel_colors, texture_size: int, reference_mesh=None):
        mesh_uvs = mesh.uvs
        if mesh_uvs is None:
            raise ValueError("OpenMeshBakeAlphaFromVoxel: input mesh has no UVs.")
        coords = voxel_colors.data
        colors = voxel_colors.voxel_colors
        resolution = voxel_colors.resolution
        _prepare_gpu_mesh_processing(comfy.model_management.get_torch_device(), texture_size * texture_size * 128)

        if coords.shape[-1] == 4:
            batch_idx = coords[:, 0].long()
            voxel_xyz = coords[:, 1:]
            batch_size = int(mesh.vertices.shape[0])
            out_maps: list[torch.Tensor] = []
            for i in range(batch_size):
                sel = batch_idx == i
                v_i, f_i, *_ = get_mesh_batch_item(mesh, i)
                ev_i = mesh_uvs[i, : v_i.shape[0]] if mesh_uvs.ndim == 3 else mesh_uvs[: v_i.shape[0]]
                ref_i = None
                if reference_mesh is not None:
                    ref_idx = i if reference_mesh.vertices.shape[0] > 1 else 0
                    rv_i, rf_i, *_ = get_mesh_batch_item(reference_mesh, ref_idx)
                    ref_i = (rv_i, rf_i)
                out_maps.append(
                    _bake_alpha_item(
                        v_i, f_i, ev_i, voxel_xyz[sel], colors[sel], resolution, texture_size, ref_i
                    )
                )
            return IO.NodeOutput(torch.stack(out_maps, dim=0) if out_maps else torch.ones((1, texture_size, texture_size, 3)))

        v0 = mesh.vertices.squeeze(0)
        f0 = mesh.faces.squeeze(0)
        ev0 = mesh_uvs.squeeze(0)
        ref0 = None
        if reference_mesh is not None:
            ref0 = (reference_mesh.vertices.squeeze(0), reference_mesh.faces.squeeze(0))
        alpha_img = _bake_alpha_item(v0, f0, ev0, coords, colors, resolution, texture_size, ref0)
        return IO.NodeOutput(alpha_img.unsqueeze(0))


def _patch_glb_with_alpha(
    glb_bytes: bytes,
    alpha_tensor: torch.Tensor,
    alpha_mode: str,
    alpha_cutoff: float,
) -> bytes:
    """Embed baked alpha into the GLB's baseColorTexture PNG and set glTF 2.0 alphaMode when transparent."""
    alpha_np = alpha_tensor[..., 0].detach().float().clamp(0.0, 1.0).cpu().numpy()
    if alpha_mode == "OPAQUE":
        return glb_bytes
    opaque_ratio = float(np.mean(alpha_np >= 0.94))
    translucent_ratio = float(np.mean(alpha_np < 0.94))
    cutout_ratio = float(np.mean(alpha_np < 0.08))
    mid_alpha_ratio = float(np.mean((alpha_np >= 0.08) & (alpha_np < 0.90)))
    if alpha_mode == "AUTO" and translucent_ratio < 0.015:
        return glb_bytes

    magic, version, total_len = struct.unpack_from("<III", glb_bytes, 0)
    if magic != 0x46546C67 or version != 2:
        return glb_bytes

    offset = 12
    gltf_json: dict | None = None
    bin_chunk = b""
    while offset < total_len:
        clen, ctype = struct.unpack_from("<II", glb_bytes, offset)
        offset += 8
        cbytes = glb_bytes[offset : offset + clen]
        offset += clen
        if ctype == 0x4E4F534A and gltf_json is None:
            gltf_json = json.loads(cbytes.decode("utf-8"))
        elif ctype == 0x004E4942 and not bin_chunk:
            bin_chunk = cbytes

    if not gltf_json or not bin_chunk:
        return glb_bytes

    materials = gltf_json.get("materials") or []
    textures = gltf_json.get("textures") or []
    images = gltf_json.get("images") or []
    bvs = gltf_json.get("bufferViews") or []
    if not materials:
        return glb_bytes

    bv_payloads = [
        bin_chunk[int(bv.get("byteOffset", 0)) : int(bv.get("byteOffset", 0)) + int(bv.get("byteLength", 0))]
        for bv in bvs
    ]

    pbr = materials[0].get("pbrMetallicRoughness") or {}
    bc_tex = pbr.get("baseColorTexture")
    if not bc_tex or "index" not in bc_tex:
        return glb_bytes
    tex_idx = int(bc_tex["index"])
    if tex_idx >= len(textures):
        return glb_bytes
    img_idx = textures[tex_idx].get("source")
    if img_idx is None or int(img_idx) >= len(images):
        return glb_bytes
    bv_idx = images[int(img_idx)].get("bufferView")
    if bv_idx is None or int(bv_idx) >= len(bvs):
        return glb_bytes
    target_bv_idx = int(bv_idx)

    alpha_u8 = (alpha_np * 255.0).round().astype(np.uint8)
    alpha_pil = Image.fromarray(alpha_u8, mode="L")
    with Image.open(io.BytesIO(bv_payloads[target_bv_idx])) as base_im:
        rgba = base_im.convert("RGBA")
        alpha_resized = alpha_pil.resize(rgba.size, Image.Resampling.BILINEAR) if alpha_pil.size != rgba.size else alpha_pil
        rgba.putalpha(alpha_resized)
        alpha_u8_tex = np.asarray(rgba, dtype=np.uint8)[..., 3]
        buf = io.BytesIO()
        rgba.save(buf, format="PNG", compress_level=4)
        bv_payloads[target_bv_idx] = buf.getvalue()
        images[int(img_idx)]["mimeType"] = "image/png"

    if alpha_mode == "MASK" or (alpha_mode == "AUTO" and cutout_ratio >= 0.015 and mid_alpha_ratio < 0.015):
        materials[0]["alphaMode"] = "MASK"
        materials[0]["alphaCutoff"] = float(alpha_cutoff)
    elif alpha_mode == "AUTO" and opaque_ratio >= 0.35 and translucent_ratio >= 0.015:
        # Mixed opaque + localized glass: separate triangles by UV-sampled alpha so opaque surfaces retain depthWrite
        import copy as _copy
        accessors = gltf_json.get("accessors") or []
        comp_dtypes = {5120: np.dtype("<i1"), 5121: np.dtype("<u1"), 5122: np.dtype("<i2"), 5123: np.dtype("<u2"), 5125: np.dtype("<u4"), 5126: np.dtype("<f4")}
        type_counts = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}
        comp_sizes = {5120: 1, 5121: 1, 5122: 2, 5123: 2, 5125: 4, 5126: 4}

        def _read_acc(acc_i: int) -> np.ndarray:
            a_obj = accessors[acc_i]
            bv_i = int(a_obj["bufferView"])
            bv_o = bvs[bv_i]
            pl = bv_payloads[bv_i]
            off = int(a_obj.get("byteOffset", 0))
            cnt = int(a_obj["count"])
            ct = int(a_obj["componentType"])
            cc = type_counts[str(a_obj["type"])]
            eb = cc * comp_sizes[ct]
            st = int(bv_o.get("byteStride") or eb)
            dt = comp_dtypes[ct]
            if st == eb:
                return np.ascontiguousarray(np.frombuffer(pl, dtype=np.uint8, count=cnt * eb, offset=off)).view(dt).reshape(cnt, cc)
            vw = np.frombuffer(pl, dtype=np.uint8, count=(cnt - 1) * st + eb, offset=off)
            return np.ascontiguousarray(np.lib.stride_tricks.as_strided(vw, shape=(cnt, eb), strides=(st, 1))).view(dt).reshape(cnt, cc)

        split_any = False
        glass_mat_idx: int | None = None
        h_tex, w_tex = alpha_u8_tex.shape
        for mesh in gltf_json.get("meshes") or []:
            new_prims = []
            for prim in mesh.get("primitives") or []:
                attrs = prim.get("attributes") or {}
                if int(prim.get("mode", 4)) != 4 or prim.get("material", 0) != 0 or "TEXCOORD_0" not in attrs or "indices" not in prim:
                    new_prims.append(prim)
                    continue
                uv = _read_acc(int(attrs["TEXCOORD_0"])).astype(np.float32)[:, :2]
                tris = _read_acc(int(prim["indices"])).reshape(-1, 3).astype(np.uint32)
                uv_pts = np.stack([uv[tris[:, 0]], uv[tris[:, 1]], uv[tris[:, 2]], uv[tris].mean(axis=1)], axis=1)
                px = np.clip((np.clip(uv_pts[..., 0], 0.0, 1.0) * (w_tex - 1)).round().astype(np.int32), 0, w_tex - 1)
                py = np.clip((np.clip(uv_pts[..., 1], 0.0, 1.0) * (h_tex - 1)).round().astype(np.int32), 0, h_tex - 1)
                glass_mask = alpha_u8_tex[py, px].mean(axis=1) < 235.0
                opaque_mask = ~glass_mask
                if np.any(opaque_mask) and np.any(glass_mask):
                    if glass_mat_idx is None:
                        orig_m = materials[0]
                        orig_name = str(orig_m.get("name") or "Material_0")
                        op_m = _copy.deepcopy(orig_m)
                        op_m["name"] = f"{orig_name}_Opaque"
                        op_m["alphaMode"] = "OPAQUE"
                        op_m.pop("alphaCutoff", None)
                        gl_m = _copy.deepcopy(orig_m)
                        gl_m["name"] = f"{orig_name}_Glass"
                        gl_m["alphaMode"] = "BLEND"
                        gl_m["doubleSided"] = True
                        gl_m.pop("alphaCutoff", None)
                        materials[0] = op_m
                        glass_mat_idx = len(materials)
                        materials.append(gl_m)

                    for sub_tris, m_i in ((tris[opaque_mask], 0), (tris[glass_mask], glass_mat_idx)):
                        use_u16 = int(sub_tris.max()) < 65535
                        arr_out = np.ascontiguousarray(sub_tris.reshape(-1).astype("<u2" if use_u16 else "<u4"))
                        new_bv_i = len(bvs)
                        bvs.append({"buffer": 0, "byteOffset": 0, "byteLength": arr_out.nbytes, "target": 34963})
                        bv_payloads.append(arr_out.tobytes())
                        new_acc_i = len(accessors)
                        accessors.append({"bufferView": new_bv_i, "byteOffset": 0, "componentType": 5123 if use_u16 else 5125, "count": int(len(arr_out)), "type": "SCALAR"})
                        sub_p = _copy.deepcopy(prim)
                        sub_p["indices"] = new_acc_i
                        sub_p["material"] = m_i
                        new_prims.append(sub_p)
                    split_any = True
                else:
                    new_prims.append(prim)
            mesh["primitives"] = new_prims
        if not split_any:
            materials[0]["alphaMode"] = "BLEND"
            materials[0].pop("alphaCutoff", None)
    else:
        materials[0]["alphaMode"] = "BLEND"
        materials[0].pop("alphaCutoff", None)

    new_bin = bytearray()
    for idx, bv in enumerate(bvs):
        payload = bv_payloads[idx]
        while len(new_bin) % 4 != 0:
            new_bin.append(0)
        bv["byteOffset"] = len(new_bin)
        bv["byteLength"] = len(payload)
        new_bin.extend(payload)

    while len(new_bin) % 4 != 0:
        new_bin.append(0)

    if gltf_json.get("buffers"):
        gltf_json["buffers"][0]["byteLength"] = len(new_bin)

    json_bytes = json.dumps(gltf_json, separators=(",", ":")).encode("utf-8")
    while len(json_bytes) % 4 != 0:
        json_bytes += b" "

    out_total = 12 + 8 + len(json_bytes) + 8 + len(new_bin)
    return (
        struct.pack("<III", 0x46546C67, 2, out_total)
        + struct.pack("<II", len(json_bytes), 0x4E4F534A)
        + json_bytes
        + struct.pack("<II", len(new_bin), 0x004E4942)
        + bytes(new_bin)
    )


class OpenMeshSaveGLB(IO.ComfyNode):
    """SaveGLB variant that optionally preserves baked RGBA alpha and glTF alphaMode."""

    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="OpenMeshSaveGLB",
            display_name="OpenMesh Save GLB (Alpha-Aware)",
            category="3d",
            is_output_node=True,
            inputs=[
                IO.Mesh.Input("mesh"),
                IO.String.Input("filename_prefix", default="3d/OpenMesh"),
                IO.Image.Input("alpha_map", optional=True),
                IO.Boolean.Input("preserve_alpha", default=True, optional=True),
                IO.Combo.Input("alpha_mode", options=["AUTO", "BLEND", "MASK", "OPAQUE"], default="AUTO", optional=True),
                IO.Float.Input("alpha_cutoff", default=0.5, min=0.0, max=1.0, optional=True),
            ],
            hidden=[IO.Hidden.prompt, IO.Hidden.extra_pnginfo],
        )

    @classmethod
    def execute(
        cls,
        mesh,
        filename_prefix: str,
        alpha_map=None,
        preserve_alpha: bool = True,
        alpha_mode: str = "AUTO",
        alpha_cutoff: float = 0.5,
    ) -> IO.NodeOutput:
        full_output_folder, filename, counter, subfolder, filename_prefix = folder_paths.get_save_image_path(
            filename_prefix, folder_paths.get_output_directory()
        )
        results = []
        metadata = {}
        if not args.disable_metadata:
            if cls.hidden.prompt is not None:
                metadata["prompt"] = json.dumps(cls.hidden.prompt)
            if cls.hidden.extra_pnginfo is not None:
                for x in cls.hidden.extra_pnginfo:
                    metadata[x] = json.dumps(cls.hidden.extra_pnginfo[x])

        for i in range(mesh.vertices.shape[0]):
            glb = mesh_item_to_glb_bytes(mesh, i, metadata)
            if glb is None:
                continue
            if preserve_alpha and alpha_map is not None and alpha_mode != "OPAQUE":
                alpha_i = alpha_map[i] if i < alpha_map.shape[0] else alpha_map[0]
                glb = _patch_glb_with_alpha(glb, alpha_i, alpha_mode, alpha_cutoff)
            f = f"{filename}_{counter:05}_.glb"
            with open(os.path.join(full_output_folder, f), "wb") as fh:
                fh.write(glb)
            results.append(UI.SavedResult(f, subfolder, IO.FolderType.output))
            counter += 1
        return IO.NodeOutput(ui=UI.Saved3DModels(results))


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(4 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _compress_payload_file(raw_path: Path, compression: str) -> tuple[Path, str, int, int]:
    """Optionally compress raw_path with zstd (or gzip fallback) and return (final_path, used_codec, raw_bytes, compressed_bytes)."""
    raw_bytes = int(raw_path.stat().st_size)
    codec = str(compression or "zstd").lower()
    if codec == "none":
        return raw_path, "none", raw_bytes, raw_bytes

    if shutil.which("zstd"):
        zst_path = raw_path.with_suffix(raw_path.suffix + ".zst")
        tmp_zst = zst_path.with_suffix(".zst.tmp")
        tmp_zst.unlink(missing_ok=True)
        subprocess.run(
            ["zstd", "-3", "-T0", "-q", "-f", str(raw_path), "-o", str(tmp_zst)],
            check=True,
        )
        os.replace(tmp_zst, zst_path)
        raw_path.unlink(missing_ok=True)
        return zst_path, "zstd", raw_bytes, int(zst_path.stat().st_size)

    gz_path = raw_path.with_suffix(raw_path.suffix + ".gz")
    tmp_gz = gz_path.with_suffix(".gz.tmp")
    with raw_path.open("rb") as src, gzip.open(tmp_gz, "wb", compresslevel=3) as dst:
        shutil.copyfileobj(src, dst, length=1024 * 1024)
    os.replace(tmp_gz, gz_path)
    raw_path.unlink(missing_ok=True)
    return gz_path, "gzip", raw_bytes, int(gz_path.stat().st_size)


def _decompress_to_stream_or_file(path: Path, tmp_dir: Path) -> Path:
    name = path.name
    if name.endswith(".zst"):
        out = tmp_dir / name[:-4]
        if shutil.which("zstd"):
            subprocess.run(["zstd", "-d", "-q", "-f", str(path), "-o", str(out)], check=True)
            return out
        raise RuntimeError(f"zstd binary required to decompress {path}")
    if name.endswith(".gz"):
        out = tmp_dir / name[:-3]
        with gzip.open(path, "rb") as src, out.open("wb") as dst:
            shutil.copyfileobj(src, dst, length=1024 * 1024)
        return out
    return path


def _write_checkpoint_meta(
    out_dir: Path,
    *,
    stage: str,
    final_file: Path,
    codec: str,
    raw_bytes: int,
    compressed_bytes: int,
    sha256_hex: str,
) -> dict:
    meta = {
        "stage": stage,
        "filename": final_file.name,
        "remote_path": str(final_file),
        "compression": codec,
        "raw_bytes": raw_bytes,
        "compressed_bytes": compressed_bytes,
        "compression_ratio": round(raw_bytes / max(compressed_bytes, 1), 3),
        "sha256": sha256_hex,
        "created_at": time.time(),
    }
    meta_file = out_dir / f"{stage}.meta.json"
    tmp_meta = meta_file.with_suffix(".json.tmp")
    tmp_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    os.replace(tmp_meta, meta_file)
    return meta


def _cpu_clone_value(v):
    if isinstance(v, torch.Tensor):
        return v.detach().cpu()
    if isinstance(v, dict):
        return {k: _cpu_clone_value(val) for k, val in v.items()}
    if isinstance(v, list):
        return [_cpu_clone_value(x) for x in v]
    if isinstance(v, tuple):
        return tuple(_cpu_clone_value(x) for x in v)
    return v


def _find_checkpoint_file(cache_dir: Path, stage_names: tuple[str, ...]) -> Path | None:
    for base in stage_names:
        for ext in (".pt.zst", ".pt.gz", ".pt"):
            cand = cache_dir / f"{base}{ext}"
            if cand.exists():
                return cand
    return None


def _load_torch_payload(path: Path) -> dict:
    if path.suffix in (".zst", ".gz"):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            raw = _decompress_to_stream_or_file(path, Path(td))
            return torch.load(str(raw), map_location="cpu", weights_only=False)
    return torch.load(str(path), map_location="cpu", weights_only=False)


class OpenMeshSaveIntermediateCache(IO.ComfyNode):
    """Persist intermediate raw mesh, shape latent, and decoded PBR voxel attributes to disk
    so remeshing, UV unwrapping, and PBR baking can be re-run without repeating GPU diffusion."""

    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="OpenMeshSaveIntermediateCache",
            display_name="OpenMesh Save Intermediate Cache",
            category="3d/mesh",
            inputs=[
                IO.Mesh.Input("mesh"),
                IO.Latent.Input("shape_latent"),
                IO.Voxel.Input("voxel_colors"),
                IO.String.Input("cache_dir"),
                IO.String.Input("telemetry_path", default="", optional=True),
                IO.String.Input("compression", default="zstd", optional=True),
            ],
            outputs=[IO.Mesh.Output("mesh")],
        )

    @classmethod
    def execute(
        cls,
        mesh,
        shape_latent,
        voxel_colors,
        cache_dir: str,
        telemetry_path: str = "",
        compression: str = "zstd",
    ):
        if not cache_dir:
            return IO.NodeOutput(mesh)
        out_dir = Path(cache_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        base_name = "stage4_intermediates.pt" if str(compression).lower() != "none" else "intermediates.pt"
        raw_file = out_dir / base_name

        payload = {
            "version": 2,
            "stage": "stage4_intermediates",
            "mesh": {
                "vertices": _cpu_clone_value(mesh.vertices),
                "faces": _cpu_clone_value(mesh.faces),
                "vertex_colors": _cpu_clone_value(getattr(mesh, "vertex_colors", None)),
                "vertex_counts": _cpu_clone_value(getattr(mesh, "vertex_counts", None)),
                "face_counts": _cpu_clone_value(getattr(mesh, "face_counts", None)),
            },
            "shape_latent": {
                k: _cpu_clone_value(v)
                for k, v in shape_latent.items()
                if isinstance(v, (torch.Tensor, int, float, str, bool, list, tuple)) or v is None
            },
            "voxel": {
                "data": _cpu_clone_value(voxel_colors.data),
                "voxel_colors": _cpu_clone_value(getattr(voxel_colors, "voxel_colors", None)),
                "resolution": getattr(voxel_colors, "resolution", None),
            },
        }
        tmp = raw_file.with_suffix(".pt.tmp")
        torch.save(payload, str(tmp))
        os.replace(tmp, raw_file)

        final_file, used_codec, raw_bytes, comp_bytes = _compress_payload_file(raw_file, compression)
        sha_hex = _sha256_file(final_file)
        _write_checkpoint_meta(
            out_dir,
            stage="stage4_intermediates",
            final_file=final_file,
            codec=used_codec,
            raw_bytes=raw_bytes,
            compressed_bytes=comp_bytes,
            sha256_hex=sha_hex,
        )
        _merge_telemetry(
            telemetry_path,
            {
                "intermediate_cache_path": str(final_file),
                "intermediate_cache_bytes": comp_bytes,
                "intermediate_cache_raw_bytes": raw_bytes,
                "intermediate_cache_compression": used_codec,
            },
        )
        return IO.NodeOutput(mesh)


class OpenMeshLoadIntermediateCache(IO.ComfyNode):
    """Load cached intermediate raw mesh and PBR voxel attributes for zero-inference reprocessing."""

    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="OpenMeshLoadIntermediateCache",
            display_name="OpenMesh Load Intermediate Cache",
            category="3d/mesh",
            inputs=[
                IO.String.Input("cache_dir"),
                IO.String.Input("telemetry_path", default="", optional=True),
            ],
            outputs=[
                IO.Mesh.Output("mesh"),
                IO.Voxel.Output("voxel_colors"),
            ],
        )

    @classmethod
    def execute(cls, cache_dir: str, telemetry_path: str = ""):
        cache_file = _find_checkpoint_file(Path(cache_dir), ("stage4_intermediates", "intermediates"))
        if cache_file is None:
            raise FileNotFoundError(f"No Stage 4 intermediate cache in {cache_dir}. Restore the source cache and retry the re-bake.")
        payload = _load_torch_payload(cache_file)
        m = payload["mesh"]
        mesh = Types.MESH(
            vertices=m["vertices"],
            faces=m["faces"],
            vertex_colors=m.get("vertex_colors"),
            vertex_counts=m.get("vertex_counts"),
            face_counts=m.get("face_counts"),
        )
        v = payload["voxel"]
        voxel = Types.VOXEL(
            v["data"],
            voxel_colors=v.get("voxel_colors"),
            resolution=v.get("resolution"),
        )
        _merge_telemetry(
            telemetry_path,
            {
                "loaded_from_intermediate_cache": True,
                "intermediate_cache_path": str(cache_file),
            },
        )
        return IO.NodeOutput(mesh, voxel)


class OpenMeshSaveStageCheckpoint(IO.ComfyNode):
    """Inline passthrough node that saves compressed stage checkpoints (structure voxel or shape latent)
    so interrupted jobs can resume on a fresh worker without repeating completed stages."""

    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="OpenMeshSaveStageCheckpoint",
            display_name="OpenMesh Save Stage Checkpoint",
            category="3d/mesh",
            inputs=[
                IO.String.Input("stage_name"),
                IO.String.Input("checkpoint_dir"),
                IO.String.Input("compression", default="zstd", optional=True),
                IO.Voxel.Input("voxel", optional=True),
                IO.Latent.Input("latent", optional=True),
                IO.String.Input("telemetry_path", default="", optional=True),
            ],
            outputs=[
                IO.Voxel.Output("voxel"),
                IO.Latent.Output("latent"),
            ],
        )

    @classmethod
    def execute(
        cls,
        stage_name: str,
        checkpoint_dir: str,
        compression: str = "zstd",
        voxel=None,
        latent=None,
        telemetry_path: str = "",
    ):
        if checkpoint_dir:
            out_dir = Path(checkpoint_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            raw_file = out_dir / f"{stage_name}.pt"
            payload: dict = {"version": 1, "stage": stage_name}
            if voxel is not None:
                payload["voxel"] = {
                    "data": _cpu_clone_value(voxel.data),
                    "voxel_colors": _cpu_clone_value(getattr(voxel, "voxel_colors", None)),
                    "resolution": getattr(voxel, "resolution", None),
                }
            if latent is not None:
                payload["latent"] = {
                    k: _cpu_clone_value(v)
                    for k, v in latent.items()
                    if isinstance(v, (torch.Tensor, int, float, str, bool, list, tuple)) or v is None
                }
            tmp = raw_file.with_suffix(".pt.tmp")
            torch.save(payload, str(tmp))
            os.replace(tmp, raw_file)
            final_file, used_codec, raw_bytes, comp_bytes = _compress_payload_file(raw_file, compression)
            sha_hex = _sha256_file(final_file)
            _write_checkpoint_meta(
                out_dir,
                stage=stage_name,
                final_file=final_file,
                codec=used_codec,
                raw_bytes=raw_bytes,
                compressed_bytes=comp_bytes,
                sha256_hex=sha_hex,
            )
            _merge_telemetry(
                telemetry_path,
                {
                    f"checkpoint_{stage_name}_bytes": comp_bytes,
                    f"checkpoint_{stage_name}_raw_bytes": raw_bytes,
                    f"checkpoint_{stage_name}_compression": used_codec,
                },
            )
        return IO.NodeOutput(voxel, latent)


class OpenMeshLoadStageCheckpoint(IO.ComfyNode):
    """Load a synced stage checkpoint (stage1_structure, stage2_shape_512, stage3_shape_hr) on resume."""

    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="OpenMeshLoadStageCheckpoint",
            display_name="OpenMesh Load Stage Checkpoint",
            category="3d/mesh",
            inputs=[
                IO.String.Input("stage_name"),
                IO.String.Input("checkpoint_dir"),
                IO.String.Input("telemetry_path", default="", optional=True),
            ],
            outputs=[
                IO.Voxel.Output("voxel"),
                IO.Latent.Output("latent"),
            ],
        )

    @classmethod
    def execute(cls, stage_name: str, checkpoint_dir: str, telemetry_path: str = ""):
        ckpt_file = _find_checkpoint_file(Path(checkpoint_dir), (stage_name,))
        if ckpt_file is None:
            raise FileNotFoundError(f"Stage checkpoint '{stage_name}' not found in {checkpoint_dir}")
        payload = _load_torch_payload(ckpt_file)
        voxel = None
        if "voxel" in payload and payload["voxel"] is not None:
            v = payload["voxel"]
            voxel = Types.VOXEL(
                v["data"],
                voxel_colors=v.get("voxel_colors"),
                resolution=v.get("resolution"),
            )
        latent = payload.get("latent")
        _merge_telemetry(
            telemetry_path,
            {
                "resumed_from_stage": stage_name,
                "resumed_checkpoint_path": str(ckpt_file),
            },
        )
        return IO.NodeOutput(voxel, latent)


class OpenMeshTelemetryExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[IO.ComfyNode]]:
        return [
            OpenMeshUpsampleWithTokenBudget,
            OpenMeshMeshTelemetryTap,
            OpenMeshBakeAlphaFromVoxel,
            OpenMeshSaveGLB,
            OpenMeshSaveIntermediateCache,
            OpenMeshLoadIntermediateCache,
            OpenMeshSaveStageCheckpoint,
            OpenMeshLoadStageCheckpoint,
        ]


async def comfy_entrypoint() -> OpenMeshTelemetryExtension:
    return OpenMeshTelemetryExtension()
