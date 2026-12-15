---
version: 2
slug: "frontend-src-app-tsx"
primary_target: "frontend/src/App.tsx"
related_targets:
  - "frontend/src/styles.css"
  - "frontend/src/styles/tokens.css"
  - "frontend/src/components/ui/WorkspaceTopBar.tsx"
  - "frontend/src/components/ui/LeftWorkbench.tsx"
  - "frontend/src/components/ui/RightInspector.tsx"
  - "frontend/src/components/ui/WorkspaceOverlay.tsx"
  - "frontend/src/components/ui/ExportDialog.tsx"
  - "frontend/src/components/ui/DiagnosticsConsole.tsx"
---

## Direction contract

- **MODE:** Operate. Keep dock and workspace transitions brief, with feedback tied to selection and mesh readiness.
- **THESIS:** OpenMesh Studio pairs a Swiss Architectural Workbench with tactile Creative Interactive Controls inside a calibrated Graphite & Jade multi-zone workstation: left-docked `Create`, central `#101112` 3D stage, right-docked `Refine`, stage-preserving overlays (`Library` 4-column gallery, `Compute` and `Settings` 2-column workspaces), focused `Export` modal dialog, and a full-width resizable bottom diagnostics console.
- **OWN-WORLD:** Graphite & Jade dark workbench (`#101112` viewport, `#18191b` panels, `#131416` inset wells, `#232527` elevated controls, `#2a2d30` hover, `#383b3e` hairlines, `#e8e9e6` ink, `#909590` muted ink, `#73c7b2` jade selection/action, `#f2bb8d` amber caution, `#e57a74` error) set in locally hosted `Sofia Sans SemiCondensed`, `Sofia Sans`, and `Sometype Mono`.
- **STORY:** A creator lands in an unobstructed 3D stage with `Create` ready on the left and `Refine` on the right; switches effortlessly to `Library`, `Export`, `Compute`, or `Settings` while preserving WebGL camera/scene state underneath; adjusts LookDev with tactile `ScrubField` wells and 3D-lit sphere swatches; and diagnoses pipeline runs in the full-width bottom `DiagnosticsConsole`.
- **FIRST VIEWPORT:** Full-bleed `100vh` shell (`48px` top bar desktop / `83px` 2-row top bar on `<= 720px` mobile), dominant WebGL stage flanked by collapsible drag-resizable `Create` (`352px`) and `Refine` (`384px`) panels, floating bottom inspection dock (`PBR`, `Clay`, `Wire`, `Maps`, `Alpha`, `Compare`), and collapsible `30px` -> `240px` bottom diagnostics rail.
- **FORM:** Approved hybrid of Proposal 2 (Swiss Architectural Workbench) and Proposal 3 (Creative Interactive Controls), resolving critique findings `F1`–`F29` from `.impeccable/critique/2026-12-15T13-35-58Z__frontend-src-app-tsx.md`.
- **FINISH:** Verified via `npm run build` (`tsc --noEmit && vite build`), `impeccable doctor`, `impeccable detect --json "frontend/src"`, and live Chrome DevTools inspection at `1440x900` and `390x844`.
