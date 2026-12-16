# Model and checkpoint licenses

This page records the model files named in `backend/src/config.py`. It is
guidance for distribution review, not a commercial-use certification.

| Repository / material | Files used | Stated terms | Handling |
| --- | --- | --- | --- |
| [Comfy-Org/BiRefNet](https://huggingface.co/Comfy-Org/BiRefNet) | `birefnet.safetensors` | MIT on model card | Preserve MIT notice and verify the linked base-model terms. |
| [Comfy-Org/Pixal3D](https://huggingface.co/Comfy-Org/Pixal3D) | Pixal3D BF16/VAE and DINOv3 NAF encoder | MIT repo label plus separate DINOv3 terms | Do not treat the bundle as MIT-only. |
| [Comfy-Org/TRELLIS.2](https://huggingface.co/Comfy-Org/TRELLIS.2) | TRELLIS.2 BF16/VAE and DINOv3 ViT-L | MIT repo label plus separate DINOv3 terms | Preserve both notices. |
| [Comfy-Org/MoGe](https://huggingface.co/Comfy-Org/MoGe) | `moge_2_vitl_normal_fp16.safetensors` | MIT on model card | Preserve attribution and check the linked original repository. |
| [Comfy-Org/Direct3D-v3](https://huggingface.co/Comfy-Org/Direct3D-v3) | Direct3D v3.1.1 BF16 and DINOv3 ViT-H | MIT for Direct3D; DINOv3 License for encoder | Keep the materials separate in notices. |

## DINOv3 terms

[Meta's DINOv3 License](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md)
is a custom license, not Apache-2.0. It grants a limited, non-exclusive,
worldwide, royalty-free license to use, reproduce, distribute, and modify
DINO Materials, subject to conditions. Distribution or making DINO Materials
or derivatives available to a third party requires the DINOv3 Agreement to
accompany them and requires use under that Agreement. It also includes
publication acknowledgement, trade-control and privacy compliance,
no-reverse-engineering, prohibited end-use, and termination provisions.
Review the complete agreement for every release; do not summarize it as an
unrestricted commercial-use grant.

OpenMesh downloads these checkpoints on demand and does not commit weights to
Git. A release that redistributes the weights, a Docker image containing them,
or derived model materials must include the applicable agreement and satisfy
its conditions. Generated GLBs are not represented here as automatically
licensed by a model; assess the input, model, and output facts for the
intended use.

## Integrity and provenance

The manifest records repository paths, byte sizes, and SHA-256 values for the
BF16 files and excludes known quantized patterns. Hashes establish integrity,
not ownership or redistribution permission. Keep the repository URL, exact
filename, revision, precision, and hash alongside cached or exported assets.

ComfyUI itself is GPL-3.0-or-later and is covered by
[`NOTICE`](../NOTICE) and [`THIRD_PARTY_LICENSES.md`](../THIRD_PARTY_LICENSES.md).
Model-card MIT labels do not change ComfyUI's software license or DINOv3's
custom terms.
