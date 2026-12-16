---
name: OpenMesh Studio
description: Swiss Architectural Workbench paired with tactile Creative Interactive Controls in Graphite & Jade.
colors:
  jade-primary: "#73c7b2"
  jade-light: "#adcfc6"
  jade-deep: "#2c4c44"
  amber-accent: "#f2bb8d"
  amber-dark: "#3d2e21"
  graphite-viewport: "#101112"
  graphite-panel: "#18191b"
  graphite-elevated: "#232527"
  graphite-inset: "#131416"
  graphite-hover: "#2a2d30"
  graphite-border: "#383b3e"
  ink-primary: "#e8e9e6"
  ink-secondary: "#c5c9c4"
  ink-muted: "#909590"
  status-error: "#e57a74"
typography:
  heading:
    fontFamily: "\"Sofia Sans SemiCondensed\", sans-serif"
    fontSize: "15px"
    fontWeight: 600
    lineHeight: 1.25
  body:
    fontFamily: "\"Sofia Sans\", sans-serif"
    fontSize: "14px"
    fontWeight: 400
    lineHeight: 1.45
  control:
    fontFamily: "\"Sofia Sans\", sans-serif"
    fontSize: "13px"
    fontWeight: 500
    lineHeight: 1.4
  label-mono:
    fontFamily: "\"Sometype Mono\", monospace"
    fontSize: "12px"
    fontWeight: 400
    lineHeight: 1.4
    fontFeature: "tnum"
rounded:
  xs: "2px"
  sm: "4px"
  md: "6px"
spacing:
  space-1: "4px"
  space-2: "8px"
  space-3: "12px"
  space-4: "16px"
  space-5: "20px"
  space-6: "24px"
components:
  topbar:
    backgroundColor: "{colors.graphite-panel}"
    height: "48px"
  left-workbench:
    backgroundColor: "{colors.graphite-panel}"
    width: "352px"
  right-inspector:
    backgroundColor: "{colors.graphite-panel}"
    width: "384px"
  diagnostics-console:
    backgroundColor: "{colors.graphite-inset}"
    height: "240px"
  button-primary:
    backgroundColor: "{colors.jade-primary}"
    textColor: "#0d1613"
    rounded: "{rounded.xs}"
    height: "34px"
  scrub-field:
    backgroundColor: "{colors.graphite-inset}"
    textColor: "{colors.ink-primary}"
    rounded: "{rounded.xs}"
    height: "34px"
---

# Design System: OpenMesh Studio

## Architecture & Zones

- **Swiss + Creative Hybrid**: Graphite & Jade (`#101112`–`#2a2d30`, `#73c7b2`, `#f2bb8d`, `#e57a74`), `1px` rules (`#383b3e`), crisp `2px`–`6px` radii, and mounted `Viewport3D` preserving camera & active jobs beneath overlays.
- **Brand Identity (`Vertex Lattice`)**: Folded two-plane spatial mesh mark in `#101112`, `#2c4c44`, `#73c7b2`, `#adcfc6`, and `#e8e9e6` packaged as editable SVGs (`frontend/public/icons/openmesh-mark.svg`, `openmesh-icon.svg`), `/favicon.svg`, `/favicon.ico`, `favicon-16x16.png`, `favicon-32x32.png`, `apple-touch-icon.png`, `icon-192.png`, `icon-512.png`, and `/site.webmanifest`.
- **Workspace Bar (`WorkspaceTopBar`, `48px` / `83px` mobile `<= 720px`)**: `Sofia Sans SemiCondensed` tabs (`Create`, `Library`, `Export`, `Compute`, `Settings`), Vertex Lattice brand mark, humanized breadcrumb, GPU chip, `?` shortcuts dialog, and `scaleX` progress bar.
- **Left (`LeftWorkbench`, `352px`) & Right (`RightInspector`, `384px`)**: Independently collapsible, drag-resizable workbenches (`pointercancel`/`blur` hardened, desktop stage width clamped `>= 280px`) for `Create` (cutout, profile, queue) and `Refine` (`Appearance`, `Orientation`, `Mesh Cleanup`), with `Refine` toggled from a compact labeled `.viewport-refine-toggle` at the upper-right viewport edge (or shortcut `2`).
- **Overlays & Export**: `Library` 4-column visual gallery with `⋯` card menu; `Compute` & `Settings` 2-column `.workspace-grid-2` overlays; `ExportDialog` (`680px` modal).
- **Bottom Console (`DiagnosticsConsole`, `30px` -> `240px`)**: Full-width collapsible, resizable console toggled from the bottom-left rail (or shortcut `` ` ``) with `All`/`Worker 1..3` tabs, subsystem filters, search, `Auto-scroll`, `Copy`, and error recovery.

## Color Semantics, Motion & Controls

- **Jade (`#73c7b2`) vs. Amber (`#f2bb8d`)**: Jade is reserved for primary actions, active navigation, and primary creation/export flows. Amber (`#f2bb8d` / `#3d2e21` `--color-accent-dark`) provides restrained secondary-accent feedback for **comparison** (`.compare-split-handle`, `.compare-split-knob`, `.compare-pill-*`, active Compare button), **favorites** (`.lib-fav-btn.active`, Favorites filter pill, default-preset star `.is-fav-active`), **surface selection** (active `Pick 3D Surface` button, `Picked Surface` readout, active surface mask pill), and **selected telemetry** (`.variant-hud-pill`, active telemetry button, mesh telemetry highlight).
- **Purposeful Motion**: Panels, Console, workspaces, and dialogs enter in `260ms` and exit in `160ms` with `--ease-surface`; the loaded GLB reveals in `300ms`. Reduced motion uses `140ms` opacity feedback for these transitions and removes spatial travel. Control color feedback remains short. Dock transitions hold the existing canvas at its proportions until the WebGL resize can run once at the boundary.
- **Local Fonts (`frontend/public/fonts/fonts.css`)**: `Sofia Sans SemiCondensed` headings/nav, `Sofia Sans` UI copy (`13px`–`14px`), `Sometype Mono` (`tabular-nums`, `12px`) for dimensions, transforms, `ScrubField` values, byte metrics, and logs.
- **Tactile Instruments**: Drag-scrubbable `ScrubField` wells, `role="switch"` `StudioToggle` switches, 3D-lit sphere light-rig swatches, interactive `compare-split-handle`, `NotificationStack` alerts, and `DisclosureSection` progressive disclosure.

## Shared Primitives & Accessibility Rules

- **Shared primitives**: `BrandMark` (`frontend/src/components/ui/BrandMark.tsx`, single source for the Vertex Lattice mark in the UI), `useEscapeKey` (`frontend/src/hooks/useEscapeKey.ts`, layered Esc dismissal; workspace overlays yield to `aria-modal` dialogs), `WorkspaceOverlay`, `ExportDialog`, `SegmentedControl`, `ScrubField`, `StudioToggle`, `DisclosureSection`, `EmptyState`, `NotificationStack`. Add new chrome here before writing one-off markup.
- **Focus**: global `:focus-visible` ring on interactive elements; composite fields whose inner input drops its outline (`.lib-search-box`, `.console-search-wrap`, `.xyz-field`) show focus via `:focus-within` (jade border + `2px` ring).
- **Hit areas**: inline text buttons (`.lib-title-btn`, `.export-select-link`, `.lib-version-pill`) are at least `24px` tall; toolbar and nav controls are `30px`+ on desktop and `38px` on mobile.
- **Responsive**: stage chrome responds to its own width (`.viewport-area` is a `viewport` container). At `<= 560px` stage width the Maps/Alpha dock buttons collapse to icons and the dock shows a scroll-edge fade; the top bar wraps to two rows at `<= 720px`; side workbenches become drawers at `<= 960px`.
- **Esc order**: picking mode, then Export dialog, then workspace overlay.
