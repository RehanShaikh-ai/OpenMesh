# AGENTS.md — OpenMesh Studio

## 1. Project and sources of truth

OpenMesh is a local-first image-to-3D production studio for game assets, including Amanah. Preserve high-quality generation, low compute waste, recoverability and a beginner-friendly professional UI.

- `README.md` and current manifests: setup, architecture and actual commands.
- `PRODUCT.md` covers product intent. `DESIGN.md` maps the approved visual system and links to the complete editable guide at `.impeccable/design-full.md`. For UI work, read the relevant sections of the full guide before changing design, motion, or accessibility rules. Keep detailed guidance there.
- `frontend/`: React, TypeScript, Vite, Three.js. `backend/src/`: FastAPI, SQLite, runtime orchestration and local asset processing. `backend/worker_payload/`: remote ComfyUI workflows and worker code.
- Docker Compose hosts the local studio; the official Google Colab CLI manages remote GPU workers. Confirm paths, versions and service names against the checkout before acting. Current code outranks stale reports; flag conflicting requirements.

## 2. Execution discipline and context efficiency

- Check Git status, applicable instructions and relevant code before editing. Preserve existing user changes. Search narrowly; do not reread the whole repository or dump large logs, assets or generated files into context.
- Translate the request into observable acceptance criteria. For substantial changes, give a short plan and surface consequential assumptions. If the user requests planning, stop before implementation until approved. For small, reversible decisions, choose a sensible default instead of interrogating the user.
- Make the smallest coherent change that solves the actual problem. Reuse working components, avoid speculative abstractions, unnecessary dependencies, unrelated refactors and unrequested features.
- Reproduce bugs, identify the root cause, fix it and add a focused regression test when practical. Do not repeat an unsuccessful approach without new evidence. Prefer installed schemas, source code and official documentation to guessed APIs or flags.
- Run focused checks first and broader checks when the affected scope warrants them. Summarize large outputs; inspect exact errors. Do not substitute shortcuts for mandatory skill steps or agreed acceptance criteria to save tokens.
- For multi-session work, leave a short handoff in an existing project progress document when needed: completed work, evidence, unresolved issues and next action. Do not maintain duplicate roadmaps or append routine session transcripts to this file.

## 3. Non-negotiable compute, quality and data boundaries

- Never allocate, extend, reconnect to billable compute for testing, or launch paid inference without explicit approval for that test and its budget. Local/mock checks first. Do not bypass provider limits or silently substitute GPUs.
- Normal user generation has no mandatory CU cap. Preserve optional user caps, soft warnings, separate agent verification budgets and idle/queue-completion shutdown. Do not introduce a permanent limit to solve a temporary test concern.
- For parallel workers, maintain atomic job leasing, independent recovery, shared account-level CU accounting without double-counting, and confirmed shutdown of test runtimes. Reconcile remote state before retrying; never blindly duplicate a running job.
- Preserve the working single-image pipeline and approved quality settings. No silent quantization, resolution/token reductions, fallback models or quality-for-speed tradeoffs. Report requested versus achieved settings. Evaluate experimental profiles against an unchanged baseline before promoting them.
- Retain source references, exact generation settings and original master assets; edits and exports should be non-destructive derivatives. Persist verified stage checkpoints locally where supported; remote VM storage alone is not durable. Do not claim resumability beyond actually saved, compatible stages.
- Never delete assets, reset databases, prune Docker volumes/caches globally or interrupt active jobs without explicit approval. Preserve persistent mounts and verify integrity when migrating storage. Clean only verified disposable files within authorized scope.
- Keep credentials, OAuth tokens, HF tokens, private references, databases, model weights, generated assets and caches out of Git and logs. Do not send private assets to external services without permission. Keep local endpoints appropriately restricted. Verify code, checkpoint and dependency licenses before adding models intended for commercial use.

## 4. UI and design rules (when touching the frontend)

- Follow the approved design documentation: Graphite & Jade, meaningful warm accent, established fonts and Vertex Lattice branding. Do not invent a new visual identity or change the entire app to fix one screen.
- Keep the viewport dominant. Preserve contextual left/right panels, dedicated Library/Compute/Settings surfaces, focused export flow and the bottom diagnostics console. Prefer plain language, simple defaults and advanced disclosure over permanent technical controls. Do not add duplicate buttons or panel layers.
- Use shared tokens and components. Preserve readable hierarchy, spacing, keyboard/focus behavior, reduced motion and existing interactions. Check edge-touching controls, overflow, popovers and actual small-window layouts. Keep technical logs readable and copyable.
- Keep brand colors separate from asset illumination. Preserve PBR, alpha handling, normals/tangents, UVs and export semantics when editing rendering or geometry. Verify visual changes on representative existing assets, not just empty screens.

### Impeccable and design skills

- When invoking Impeccable, execute one sub-command at a time. Read its complete reference playbook and all required supporting files. Do not substitute general knowledge for official workflows. Complete mandatory verification and independent reviews where supported. Explicitly disclose skipped steps, unavailable tools and degraded execution. Never claim a playbook was completed if it was only partially followed.
- Use the installed skill's actual `SKILL.md`, context initialization and routing instructions; read `craft-floor.md` before UI edits when required by the installed version. Use the redesign playbook for new visual directions. Respect planning/approval gates. Do not silently chain multiple sub-commands as if they were one invocation.
- For Animate, complete the required normal/reduced-motion captures and independent motion review if supported. A CSS keyframe alone is not proof of visible motion. For other commands, complete their own required checks, not a generic substitute.
- Use Unslop for independent design critique, Interface Design for persistent design memory and Vercel Web Design Guidelines for accessibility as relevant. Verify skill availability before claiming use; keep skill tooling outside production dependencies.
- Inspect actual rendered browser screenshots and interactions. Use a supported browser fallback if needed. Source scans, successful builds and zero detector findings do not establish visual quality. Disclose missing browser/reviewer evidence. No ASCII mockups when visual proposals are requested.

## 5. Verification and deployment

Run from the repository root unless noted. Check current manifests/Compose configuration first; adapt commands to the actual checkout rather than inventing alternatives.

| Check | Known command |
| --- | --- |
| Frontend production build (includes typecheck) | `cd frontend; npm run build` |
| Backend suite (test-enabled container) | `docker exec openmesh-studio pytest /app/backend/tests -q` |
| Rebuild local application (only with no active jobs) | `docker compose up -d --build` |
| Local service | `http://localhost:3000/` and `/api/bootstrap` |
| Docker storage audit (read-only) | `docker system df -v` |

- If the slim production image intentionally omits pytest or ComfyUI validation dependencies, use the repository's test stage or documented test environment; do not reinstall dev tools into production just to run tests.
- Runtime/workflow changes: validate against the pinned ComfyUI node schemas, test failure/recovery paths with mocks, and distinguish mock/schema checks from live GPU inference. For authorized live tests, verify outputs, actual compute usage and runtime shutdown.
- Rendering/exports: check actual GLBs, triangle counts, attributes, materials and visible results with consistent camera/lighting. Use fair quality comparisons at comparable polygon counts; a higher similarity score alone is not enough. Preserve original asset hashes for operations meant to be non-destructive.
- UI changes: exercise affected workflows at desktop and smaller window sizes, including loading, error and empty states as applicable. Verify browser errors and real interactions. Motion changes require motion evidence, not just screenshots of a static frame.
- Do not mark a change deployed just because source tests pass. If local deployment is in scope, rebuild safely and verify the running container. Never rebuild over an active generation without permission.

## 6. Git and completion

- Inspect diffs and stage only relevant files. When committing is requested, use separate meaningful commits for distinct changes, not one giant dump or one commit per file. Do not revert unrelated work, rewrite history or force-push.
- Push to the configured remote only when authorized. Never publish secrets, private assets or local caches. Keep approved design/rule documentation versioned; do not create duplicate copies of these instructions for each agent.
- Finish with a concise report: what changed, tests actually run and outcomes (including skips), visual/live evidence where relevant, remaining limitations and deployment/Git status. Label implemented, mocked, locally verified and live verified distinctly. Do not claim success based on intended actions.
- Treat this file as durable project guidance. Propose concise rule updates after recurring failures or confirmed changes in workflow; do not silently weaken protections or grow it into a generic programming manual.
