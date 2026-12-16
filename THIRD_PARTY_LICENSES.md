# Third-party licenses

Audited 2026-12-16 from the checked-in manifests, Dockerfile, worker payload,
and local imports. This is an inventory and pointer to authoritative terms;
it is not a relicensing notice.

## Distribution boundary

Original OpenMesh source and documentation are Apache-2.0 under `LICENSE`.
The Docker image is not Apache-2.0-only: it downloads and embeds ComfyUI
(`v0.48.0`, commit `96489a738aa2b10cf8505d63348543d5d9e0595a`), whose
upstream license is GPL-3.0-or-later. A released image must preserve ComfyUI's
license, notices, and corresponding-source obligations. No architecture
change was made in this audit.

## Direct Python dependencies

`backend/pyproject.toml` uses lower bounds rather than a lockfile. Exact
wheel metadata used at build time must therefore be captured before release.

| Group | Declared packages | License review |
| --- | --- | --- |
| API/runtime | fastapi, uvicorn, python-multipart, pydantic, pydantic-settings, httpx | Mostly MIT/BSD-family; verify exact metadata |
| Model/runtime | huggingface-hub, hf-transfer, safetensors, transformers, einops, kornia | Apache/MIT-family; verify exact metadata |
| Image/geometry | Pillow, numpy, scipy, trimesh, pyfqmr, pyyaml, psutil, filelock, tqdm | Mixed permissive terms; verify exact metadata |
| Worker/extras | google-colab-cli, keyring, keyrings.alt, aiohttp, yarl, torchsde, sentencepiece, alembic, SQLAlchemy, av, blake3, spandrel, simpleeval | Project-specific; verify exact metadata, including transitive terms |
| Comfy helpers | comfy-aimdo==0.6.2, comfy-kitchen==0.2.43 | Verify package metadata and upstream notices |

The production image also installs CPU PyTorch/torchvision from the PyTorch
index and builds meshoptimizer `v1.3` from source. Their notices and license
texts must be included in any released image. `uv:latest`, base image tags,
the meshoptimizer tag, and Python ranges are not immutable build pins.

## Frontend lockfile

`frontend/package-lock.json` contains 132 resolved packages by its `license`
fields: 121 MIT, 2 BSD-3-Clause, 2 Apache-2.0, 1 CC-BY-4.0, and 6 ISC.
Direct runtime packages resolve to React 18.3.1, React DOM 18.3.1, Three.js
0.171.0, and lucide-react 0.469.0; the lock also resolves meshoptimizer
0.18.1. Preserve notices from the lockfile packages in redistributed builds.

## Integrations and local code

- ComfyUI is downloaded into the image and separately bundled for Colab by
  `backend/src/preparation/worker_bundle.py`; the worker starts it locally on
  `127.0.0.1`. `openmesh_telemetry` and the worker payload are original
  OpenMesh code executed inside that GPL ComfyUI process.
- Google Colab CLI is called as an external `colab` process; its source is not
  bundled here.
- `comfyui-multiview-kit` is cited as research/provenance in the multiview
  docs, but no package or vendored source was found in this checkout.
- User references, checkpoints, caches, and generated GLBs are data, not
  automatically relicensed by OpenMesh. Users remain responsible for input
  rights and applicable model terms.
