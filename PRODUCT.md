# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users

- **Primary users:** 3D creators, indie game developers, technical artists, and creative beginners turning reference photos or turnaround sheets into production-ready PBR `.glb` 3D assets from a local workstation.
- **Operating situation:** Desktop browser (`localhost:3000`) connected to a local studio container, iterating over generated meshes in a full-bleed 3D inspection viewport while orchestrating remote Google Colab GPUs and local CPU post-processing.

## Product Purpose

OpenMesh Studio is a local image-to-3D studio powered by remote Google Colab GPUs (`google-colab-cli`) and native headless ComfyUI (`v0.48.0`, commit `96489a738aa2b10cf8505d63348543d5d9e0595a`). It enables users to prepare transparent cutouts locally on CPU, generate high-fidelity unquantized BF16 3D assets remotely (`Pixal3D`, `Pixal3D Multi-View`, `TRELLIS.2`), inspect PBR materials and geometry in real time, refine materials/orientation/hard-surface geometry non-destructively, and export game- or web-ready `.glb` assets.

## Positioning

- **Zero-GPU local preparation & post-processing:** Background matting (`BiRefNet` on CPU), non-destructive LookDev material tuning, orientation/scale transforms, hard-surface primitive fitting, mesh optimization (`meshoptimizer` / `pyfqmr`), and storage management all run locally at \$0 remote GPU cost.
- **Unquantized BF16 fidelity:** Strictly excludes quantized `int8` checkpoints; preserves full 1536-resolution geometry, 1M faces, and 4K PBR textures in master assets.
- **Resumable multi-worker GPU pool:** Supports 1–3 independent Google Colab workers (`L4`, `A100`, `H100`, `T4`) with model-aware scheduling, optional compute-unit (CU) caps, and compressed `zstd` stage checkpoints (`stage1_structure` through `stage4_intermediates`).

## Operating Context

1. **Setup & Compute:** Authenticate Google Colab and optional Hugging Face read token, cache local `BiRefNet` and `worker_bundle.tar.zst`, and connect 1–3 remote GPU workers.
2. **Create:** Upload single images, 2–4 turnaround/multiview images, or batch folders; review CPU BiRefNet cutout alpha; choose quality preset and model; enqueue FIFO/parallel generation.
3. **Inspect & Refine:** Inspect PBR Lit, Clay, Wireframe, and channel maps (`Albedo`, `Normal`, `Roughness`, `Metallic`, `AO`) in the Three.js viewport; compare against the reference cutout; tune non-destructive LookDev materials, surface overrides, transparency mode, orientation/scale gizmos, or local hard-surface refinement.
4. **Library & Export:** Organize assets in collections, inspect quality/consistency metrics, switch between master and derivative variants, and export master or simplified (`250k`, `100k`, `50k`) `.glb` files.
5. **Storage & Diagnostics:** Monitor live stage telemetry, resume checkpoints, inspect disk usage breakdown, and run safe cleanup/deduplication without risking user assets.

## Capabilities and Constraints

The [V1 scope and future roadmap](README.md#v1-scope) define the release boundary.

- **Must preserve:** All existing 3D viewport interactions, camera state, asset selection, active jobs, reference image comparison, surface picking, LookDev presets/undo/redo, transform gizmos/undo/redo, multiview turnaround slicing, batch folder import, multi-worker pool controls, checkpoint resume, hard-surface refinement, and export presets.
- **Quality & Safety constraints:** No quantization or quality reduction; no unauthorized global Docker pruning; no deletion of user assets, master GLBs, or active job caches.
- **UX constraints:** Prioritize 3D viewport space, progressive disclosure, beginner-friendly terminology, and zero overlapping floating drawer clutter.

## Brand Commitments

- **Product name:** OpenMesh Studio
- **Layout architecture (pinned):** Swiss Architectural Workbench + Creative Interactive Controls — dedicated multi-zone workstation: left-docked collapsible/resizable `Create` workbench, centered persistent `#101112` 3D viewport, right-docked collapsible/resizable `Refine` inspector, full-stage `Library` gallery overlay, 2-column `Compute` and `Settings` workspace overlays, focused `Export` modal dialog, and a full-width collapsible/resizable bottom diagnostics console (`All` + `Worker 1..3`).
- **Typography (pinned):** Locally hosted `Sofia Sans SemiCondensed` for headings/navigation, `Sofia Sans` for UI labels and copy, and `Sometype Mono` (`tabular-nums`) for telemetry, transforms, and diagnostics logs.
- **Palette (pinned):** Graphite & Jade (`#73C7B2` primary, `#F2BB8D` amber accent, `#ADCFC6` light, `#2C4C44` deep, `#101112` viewport, `#18191B` panels, `#232527` elevated, `#131416` inset, `#383B3E` hairlines, `#E8E9E6` text, `#909590` muted text, `#E57A74` error).

## Evidence on Hand

- Full backend FastAPI + SQLite + Three.js React/TypeScript codebase in `backend/` and `frontend/`.
- Existing verified asset data and caches under `data/` (excluded from git via `.gitignore`).
- Automated test suite in `backend/tests/`.

## Product Principles

- **Viewport first:** The 3D asset is the focal point; controls live in one predictable, collapsible right inspector so the canvas stays unobstructed.
- **Clarity over jargon:** Default labels explain what an action achieves in plain language; technical parameters live behind progressive disclosure.
- **Non-destructive by default:** Master `.glb` assets remain untouched; LookDev, transforms, and exports layer cleanly on top.
- **Zero wasted compute or disk:** Run preparation, refinement, and cleanup locally on CPU and deduplicate cached checkpoints and temporary exports automatically.

## Accessibility & Inclusion

- Keyboard-accessible controls with visible `:focus-visible` focus rings, semantic buttons/landmarks, `aria-label` on icon-only buttons, readable 13–14px control typography, ≥4.5:1 text contrast, and `prefers-reduced-motion` support.
