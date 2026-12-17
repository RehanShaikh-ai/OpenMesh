<div align="center">
  <h1><img src="docs/media/hero.webp" alt="OpenMesh Studio" width="100%"></h1>
  <p><strong>From reference image to textured 3D asset.</strong></p>
  <p>A local-first workbench for game artists. Prepare references on your workstation, generate on Colab, and inspect and export GLBs back in the studio.</p>
  <p>
    <a href="#quick-start"><img src="https://img.shields.io/badge/Studio-V1-73c7b2?style=flat-square&amp;labelColor=18191b" alt="Studio V1"></a>
    <a href="docker-compose.yml"><img src="https://img.shields.io/badge/Run_with-Docker_Compose-adcfc6?style=flat-square&amp;labelColor=18191b&amp;logo=docker&amp;logoColor=adcfc6" alt="Run with Docker Compose"></a>
    <a href="#v1-scope"><img src="https://img.shields.io/badge/Export-glTF_2.0%20%2F%20GLB-f2bb8d?style=flat-square&amp;labelColor=18191b" alt="Export glTF 2.0 / GLB"></a>
    <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-73c7b2?style=flat-square&amp;labelColor=18191b" alt="Apache-2.0 for original OpenMesh code"></a>
  </p>
  <p>
    <a href="#quick-start">Quick start</a> ·
    <a href="#studio-in-action">Studio in action</a> ·
    <a href="#models">Models</a> ·
    <a href="#benchmarks">Benchmarks</a> ·
    <a href="#architecture">Architecture</a> ·
    <a href="#roadmap">Roadmap</a>
  </p>
</div>

## Studio in action

<p><a href="docs/media/studio.webp"><img src="docs/media/studio.webp" alt="Rail station model in the full OpenMesh Studio workspace, with the Create workbench and Refine inspector open" width="100%"></a></p>

### Product tour

[![Animated preview of the OpenMesh Studio product tour](docs/media/studio-preview.webp)](docs/media/studio-showcase.mp4)

[Watch the full product tour](docs/media/studio-showcase.mp4) · 38 seconds · silent

### Reference to 3D

Compare the Water Works Bench cutout with its textured TRELLIS.2 master.

<p><a href="docs/media/reference.webp"><img src="docs/media/reference.webp" alt="Water Works Bench reference image on the left and its textured TRELLIS.2 master on the right" width="100%"></a></p>

### Asset Library

Browse rendered GLB previews, group related versions, and inspect the local creation time and the recorded model, profile, and preset. Each card shows its master GLB size and the storage used by checkpoints owned by that job. Open a topology warning for the details recorded during validation.

<p><img src="docs/media/water-works-library.webp" alt="Library thumbnail rendered from the Water Works Bench TRELLIS.2 master GLB" width="320"></p>

### LookDev and material inspection

Inspect individual PBR maps alongside the rail station’s appearance controls and lighting rigs.

<p><a href="docs/media/lookdev.webp"><img src="docs/media/lookdev.webp" alt="Rail station with the material Maps menu open beside LookDev scene balance and lighting controls" width="100%"></a></p>

### Multiview setup

Review the four canonical reference slots alongside the completed clock-tower plaza.

<p><a href="docs/media/multiview.webp"><img src="docs/media/multiview.webp" alt="Create workbench with Front, Left, Back, and Right references staged beside the completed clock tower model" width="100%"></a></p>

### Compute and diagnostics

Inspect the offline worker pool, budget guardrails, and completion events from the saved multiview run.

<p><a href="docs/media/compute.webp"><img src="docs/media/compute.webp" alt="Compute workspace with three disconnected workers, compute guardrails, and the expanded console showing saved completion events" width="100%"></a></p>

### Mesh optimization and export

The Water Works Bench master is available alongside its simplified Web / Mobile derivative. Studio reports the achieved face count for the derivative. Local primitive fitting is available in Mesh Cleanup and writes a separate GLB.

<p><a href="docs/media/export.webp"><img src="docs/media/export.webp" alt="Export GLB dialog with Meshoptimizer settings, the master download, and the achieved face count for the saved Web / Mobile derivative" width="100%"></a></p>

## V1 scope

- **Prepare.** Preserve transparent PNG alpha, remove backgrounds locally with BiRefNet on CPU, and review cutouts. Bring a single image, folder batch, or canonical views from a turnaround sheet.
- **Generate.** Queue jobs on one to three Colab workers with the Default or Organic profile. Follow live stage progress and resume from locally saved, compatible checkpoints when available.
- **Inspect.** Browse the local Library, inspect PBR, Clay, Wireframe and texture maps, and make non-destructive appearance and orientation adjustments.
- **Export.** Download the original master GLB or create a simplified derivative with 250k, 100k, or 50k face targets. [Export presets](backend/src/assets/export_presets.py)

## Models

| Model | Input | V1 use |
| --- | --- | --- |
| [Pixal3D](https://huggingface.co/Comfy-Org/Pixal3D) | One image | Default image-to-3D pipeline |
| [Pixal3D Multi-View](docs/multiview_architecture.md#1-canonical-camera-alignment-for-pixal3dmultiviewconditioning) | Two to four canonical views | Reconstruct one asset from assigned front, left, back, and right views |
| [TRELLIS.2](https://huggingface.co/Comfy-Org/TRELLIS.2) | One image | Alternate image-to-3D pipeline |

Studio uses BF16 generation checkpoints. [Checkpoint manifest](backend/src/config.py)

## Benchmarks

The Water Works Bench TRELLIS.2 example was measured from its master GLB and Studio job report. The generation used BF16, a 49,152-token budget and a 1,000,000-face target.

| Geometry resolution, requested / achieved | Master triangles | Verified PBR texture size | Master GLB |
| --- | ---: | ---: | ---: |
| 1536 / 1536 | 998,500 | 4096 × 4096 | 89.3 MiB |

These are output measurements for the example above. V1 has no published comparative speed, compute cost, or quality benchmark.

### Hard Surface topology regression

**Under refinement — known topology issues.** V1 disables the Hard Surface profile for generation and cache re-bakes. Saved presets that select it show a warning. Choose Default or Organic to proceed. Historical masters remain available to inspect and export.

Two Pixal3D locomotive re-bakes used the same verified Stage 4 cache, a 768 remesh grid, 4096 × 4096 textures, and a 1,000,000-face target. The saved GLB audits recorded these counts after welding seam vertices.

| Surface profile | Master triangles | Open edges | Non-manifold edges |
| --- | ---: | ---: | ---: |
| Default | 999,892 | 0 | 34 |
| Hard Surface | 1,191,500 | 389,524 | 144,133 |

The TRELLIS.2 locomotive also showed widespread openings with Hard Surface. Its original Hard Surface master had 458,548 open edges. A Default re-bake from its saved Stage 4 cache had zero. These results document the regression on the saved locomotive runs.

## Quick start

**Requirements.** Git, [Docker with Compose](https://docs.docker.com/compose/install/), a desktop browser with WebGL, internet access, and disk space for the image build, local cache and assets. Generation also requires a Google account with access to a Colab GPU runtime. Setup accepts an optional Hugging Face read token.

```sh
git clone https://github.com/RehanShaikh-ai/OpenMeshv2.git
cd OpenMeshv2
docker compose up -d --build
```

1. Open [localhost:3000](http://localhost:3000/). In **Setup**, sign in with Google and choose **Prepare & Cache Dependencies**.
2. In **Create**, add a reference, review the cutout, and approve the job for the queue.
3. In **Compute**, connect a Colab worker when ready to generate. The default GPU choice is NVIDIA L4, subject to Colab availability.
4. Open the finished asset in **Library** and inspect it in the stage. Use **Download Master** from the asset menu for the original GLB, or use **Export** to build a simplified GLB.

Colab runs generation remotely and can consume compute units. Reference preparation, viewing existing assets, and export run locally. Compose persists Studio data in `./data` by default. [Configuration](.env.example)

## Architecture

| Where | What runs there |
| --- | --- |
| Browser | React and TypeScript interface with a Three.js inspection viewport |
| Local Docker container | FastAPI and SQLite, CPU cutout preparation, job orchestration, checkpoints, Library, and GLB exports |
| Colab worker | Generation workflows on headless ComfyUI v0.48.0, managed by the Google Colab CLI |

### Documentation

[Product intent](PRODUCT.md) · [Design system](DESIGN.md) · [Multiview camera and preprocessing notes](docs/multiview_architecture.md) · [Worker workflows](backend/worker_payload/workflow_builder.py)

Run the backend suite in the test image without network access or GPU compute.

```sh
docker build --target test -t openmesh-studio-v1-tests .
docker run --rm --network none openmesh-studio-v1-tests pytest /app/backend/tests -q
```

## Roadmap

V1 is frozen around reference preparation, image-to-3D generation, local inspection, and GLB export. The following are future work.

- Advanced component editing and hybrid procedural refinement
- Blueprint-to-3D, functional interiors, and solid volumes
- Advanced Unreal Engine exports

## Acknowledgements

OpenMesh builds on [ComfyUI](https://github.com/Comfy-Org/ComfyUI/releases/tag/v0.48.0), [Google Colab CLI](https://github.com/googlecolab/google-colab-cli), [Three.js](https://github.com/mrdoob/three.js), and [meshoptimizer](https://github.com/zeux/meshoptimizer). Its multiview preprocessing draws on [comfyui-multiview-kit](https://github.com/nabotz/comfyui-multiview-kit). Thanks to the teams behind the [Pixal3D](https://huggingface.co/Comfy-Org/Pixal3D), [TRELLIS.2](https://huggingface.co/Comfy-Org/TRELLIS.2), and [BiRefNet](https://huggingface.co/Comfy-Org/BiRefNet) models.

Original OpenMesh source is Apache-2.0. The packaged ComfyUI source is [GPL-3.0-or-later](https://github.com/comfyanonymous/ComfyUI/blob/96489a738aa2b10cf8505d63348543d5d9e0595a/LICENSE), and several generation pipelines use [DINOv3 weights under separate custom terms](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md). See [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) and [docs/model-licenses.md](docs/model-licenses.md) before redistributing an image, worker bundle, checkpoint, or generated asset.
