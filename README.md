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

<p><img src="docs/media/studio.webp" alt="Studio reference mode showing the Water Works Bench cutout alongside its textured TRELLIS.2 model" width="100%"></p>

[Watch the short viewport demo](docs/media/viewport-demo.mp4) · [See the GLB export dialog](docs/media/export.webp)

Water Works Bench in Studio’s side-by-side reference mode. The clip orbits the TRELLIS.2 master in PBR and Clay modes.

## V1 scope

- **Prepare.** Preserve transparent PNG alpha, remove backgrounds locally with BiRefNet on CPU, and review cutouts. Bring a single image, folder batch, or canonical views from a turnaround sheet.
- **Generate.** Queue jobs on one to three Colab workers. Follow live stage progress and resume from locally saved, compatible checkpoints when available.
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

## Quick start

**Requirements.** Git, [Docker with Compose](https://docs.docker.com/compose/install/), a desktop browser with WebGL, internet access, and disk space for the image build, local cache and assets. Generation also requires a Google account with access to a Colab GPU runtime. Setup accepts an optional Hugging Face read token.

```sh
git clone https://github.com/RehanShaikh-ai/OpenMesh.git
cd OpenMesh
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
