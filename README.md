# OpenMesh Studio

Local image-to-3D web studio powered by Google Colab GPUs (`google-colab-cli`) and native headless ComfyUI (`v0.48.0`, commit `96489a738aa2b10cf8505d63348543d5d9e0595a`).

## Quick Start

```bash
docker compose up -d --build
```

Open **http://localhost:3000** in your browser.

## Daily Workflow

1. **One-Time Setup:** Sign in with Google via the Setup dialog, optionally save a Hugging Face Read token, and click **Prepare & Cache Dependencies** (caches MIT-licensed `BiRefNet` locally for \$0-GPU CPU cutouts).
2. **Upload & Approve Cutout:** Drop one or more reference images. Transparent PNGs preserve their existing alpha; opaque photos run local CPU `BiRefNet`. Inspect and click **Approve & Add to FIFO Queue**.
3. **Connect & Generate:** Select **NVIDIA L4** (default), click **Connect**, and monitor authentic ComfyUI stage and sampling step progress for **Pixal3D** (default) or **TRELLIS.2** (BF16, 1536 geometry, 49,152 token budget, 1M faces, 4K PBR).
4. **Inspect & Download:** Inspect PBR Lit, Clay Geometry, Wireframe, and Albedo/Normal/Roughness/Metallic/AO maps in the Three.js viewport, download the master `.glb`, or export local game/web presets.

## Local Automated Tests (\$0 GPU Cost)

```bash
docker compose run --rm studio pytest backend/tests -v
```
