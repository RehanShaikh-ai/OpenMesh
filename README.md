<div align="center">
  <img src="docs/media/hero.webp" alt="OpenMesh Studio" width="100%">
  <h1>OpenMesh Studio</h1>
  <p><strong>From reference image to textured 3D asset.</strong></p>
  <p>A local-first workbench for game artists. Prepare references locally, generate on Colab, and inspect, refine, and export GLBs in Studio.</p>
  <p><a href="#quick-start">Quick start</a> · <a href="#studio-in-action">Studio showcase</a> · <a href="#models">Models</a> · <a href="#architecture">Architecture</a></p>
</div>

[![Animated OpenMesh Studio launch trailer preview](docs/media/launch/preview.gif)](https://github.com/RehanShaikh-ai/OpenMesh/releases/download/studio-launch/openmesh-launch-silent.mp4)

[Watch the silent launch trailer](https://github.com/RehanShaikh-ai/OpenMesh/releases/download/studio-launch/openmesh-launch-silent.mp4) · 57 seconds · 1080p, 60 fps · [Poster](docs/media/launch/poster.jpg)

## Studio in action

[![OpenMesh Studio with the Water Works Bench loaded, showing the Create workbench, 3D viewport, and Refine inspector](docs/media/launch/studio.webp)](docs/media/launch/studio.webp)

### From reference to 3D

Each comparison pairs the source reference on the left with its corresponding master GLB in the Studio viewport on the right.

| Steam locomotive · Pixal3D | Amethyst geode · Pixal3D |
| --- | --- |
| [![Steam locomotive source reference and textured Studio render](docs/media/launch/locomotive.webp)](docs/media/launch/locomotive.webp) | [![Amethyst geode source reference and textured Studio render](docs/media/launch/geode.webp)](docs/media/launch/geode.webp) |
| **Water Works Bench · TRELLIS.2** | **Sci-fi energy reactor · Pixal3D** |
| [![Industrial waterworks source reference and textured Studio render](docs/media/launch/waterworks.webp)](docs/media/launch/waterworks.webp) | [![Sci-fi reactor source reference and textured Studio render](docs/media/launch/reactor.webp)](docs/media/launch/reactor.webp) |

### Inspect materials and topology

The same Water Works Bench master in PBR, Clay, and Wireframe. Studio also exposes individual texture maps and non-destructive appearance and orientation controls.

[![Matched Water Works Bench viewport views, ordered PBR, Clay, and Wireframe](docs/media/launch/viewport-modes.webp)](docs/media/launch/viewport-modes.webp)

The Library shows rendered GLB previews, related versions, recorded generation settings, and topology warnings. Compute provides worker controls, budget guardrails, and diagnostics. Mesh Cleanup can write a separate GLB using local primitive fitting, while Export reports achieved face counts for simplified derivatives.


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
