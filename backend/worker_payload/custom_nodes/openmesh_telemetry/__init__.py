from __future__ import annotations

import json
import os
from pathlib import Path
from typing_extensions import override

import comfy.model_management
import torch
from comfy_api.latest import ComfyExtension, IO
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


class OpenMeshTelemetryExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[IO.ComfyNode]]:
        return [
            OpenMeshUpsampleWithTokenBudget,
            OpenMeshMeshTelemetryTap,
        ]


async def comfy_entrypoint() -> OpenMeshTelemetryExtension:
    return OpenMeshTelemetryExtension()
