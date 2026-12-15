---
name: OpenMesh Studio
description: Precision Graphite & Jade 3D asset studio built around a full-bleed inspection viewport and a single unified inspector.
colors:
  jade-primary: "#73c7b2"
  jade-light: "#adcfc6"
  jade-deep: "#2c4c44"
  amber-accent: "#f2bb8d"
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
  title:
    fontFamily: "\"IBM Plex Sans\", -apple-system, BlinkMacSystemFont, \"Segoe UI\", sans-serif"
    fontSize: "15px"
    fontWeight: 600
    lineHeight: 1.25
    letterSpacing: "0em"
  body:
    fontFamily: "\"IBM Plex Sans\", -apple-system, BlinkMacSystemFont, \"Segoe UI\", sans-serif"
    fontSize: "14px"
    fontWeight: 400
    lineHeight: 1.45
    letterSpacing: "0em"
  control:
    fontFamily: "\"IBM Plex Sans\", -apple-system, BlinkMacSystemFont, \"Segoe UI\", sans-serif"
    fontSize: "13px"
    fontWeight: 500
    lineHeight: 1.4
    letterSpacing: "0em"
  label-mono:
    fontFamily: "\"IBM Plex Mono\", ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"
    fontSize: "12px"
    fontWeight: 400
    lineHeight: 1.4
    letterSpacing: "0em"
    fontFeature: "tnum"
rounded:
  sm: "6px"
  md: "8px"
  lg: "10px"
spacing:
  space-1: "4px"
  space-2: "8px"
  space-3: "12px"
  space-4: "16px"
  space-5: "20px"
  space-6: "24px"
  space-8: "32px"
components:
  button-primary:
    backgroundColor: "{colors.jade-primary}"
    textColor: "#0e1714"
    typography: "{typography.control}"
    rounded: "{rounded.sm}"
    padding: "7px 12px"
    height: "34px"
  button-primary-hover:
    backgroundColor: "{colors.jade-light}"
  button-secondary:
    backgroundColor: "{colors.graphite-elevated}"
    textColor: "{colors.ink-primary}"
    typography: "{typography.control}"
    rounded: "{rounded.sm}"
    padding: "7px 12px"
    height: "34px"
  button-secondary-hover:
    backgroundColor: "{colors.graphite-hover}"
  topbar:
    backgroundColor: "{colors.graphite-panel}"
    textColor: "{colors.ink-primary}"
    padding: "0 12px"
    height: "48px"
  topbar-tab-active:
    backgroundColor: "{colors.graphite-elevated}"
    textColor: "{colors.ink-primary}"
    rounded: "{rounded.sm}"
    padding: "0 12px"
    height: "34px"
  segmented-control:
    backgroundColor: "{colors.graphite-inset}"
    textColor: "{colors.ink-muted}"
    rounded: "{rounded.md}"
    padding: "3px"
  input-field:
    backgroundColor: "{colors.graphite-inset}"
    textColor: "{colors.ink-primary}"
    typography: "{typography.control}"
    rounded: "{rounded.sm}"
    padding: "0 10px"
    height: "34px"
  inspector-panel:
    backgroundColor: "{colors.graphite-panel}"
    textColor: "{colors.ink-primary}"
    width: "376px"
---

# Design System: OpenMesh Studio

## Overview

**Creative North Star: "The Optical Bench"**

OpenMesh Studio is built for calm, repeatable 3D inspection and preparation rather than dashboard theater. Like an optical bench in a darkroom, the 3D specimen occupies a deep charcoal field (`#101112`) with calibrated neutral graphite chrome pushed to the perimeter, leaving maximum room for geometry, silhouettes, and PBR surface light response.

Controls stay crisp, legible (`13px`–`14px` body and action scale), and organized into six domain-first sections (`Create`, `Library`, `Refine`, `Export`, `Compute`, `Settings`) inside a single top bar and a single collapsible, resizable right inspector. Jade (`#73c7b2`) marks active state, primary commitment actions, and keyboard focus; warm amber (`#f2bb8d`) marks compute-unit warnings, reference comparison cues, and secondary calibration alerts.

The system rejects decorative consumer-AI tropes: no neon outer glows, no saturated gradient buttons, no stacked hero stat cards, no pill badge clutter, and no competing left/right overlapping drawers.

**Key Characteristics:**
- Neutral three-step Graphite surface hierarchy anchored by a full-bleed `#101112` Three.js viewport.
- Single unified `48px` top workspace bar paired with one `376px` (`300px`–`540px` resizable) right inspector.
- Jade (`#73c7b2`) and warm amber (`#f2bb8d`) semantic accents kept under tight saturation and contrast discipline.
- Progressive disclosure with plain-language headings up front and technical telemetry inside expandable disclosures.
- Zero-jank viewport resizing via synchronous `ResizeObserver` redraws and CSS `prefers-reduced-motion` parity.

## Colors

Restrained neutral graphite planes keep textured PBR meshes optically neutral while jade handles action intent and amber signals compute or pipeline cautions.

### Primary
- **Jade Primary** (`#73c7b2`): Primary CTA fills, active workspace tab underline, `:focus-visible` outlines, active viewport gizmo indicator, and healthy worker/progress telemetry.
- **Jade Light** (`#adcfc6`): Hover fill for primary actions (`button-primary-hover`) and crisp high-luminance highlights.
- **Jade Deep** (`#2c4c44`): Structural tonal anchor for subtle active fills and low-contrast jade backing tracks.

### Secondary
- **Amber Accent** (`#f2bb8d`): Warm secondary caution accent for worker compute-unit warnings, reference comparison split indicators, and diagnostic attention strips.

### Neutral & Semantic
- **Graphite Viewport** (`#101112`): Full-bleed Three.js scene canvas background (`viewport-stage` and WebGL clear color).
- **Graphite Panel** (`#18191b`): Persistent `48px` workspace bar (`studio-topbar`), `376px` right inspector (`right-inspector`), and translucent viewport overlays (`rgba(24, 25, 27, 0.94)`).
- **Graphite Elevated** (`#232527`): Active navigation pills, active segmented tabs, secondary buttons, and hoverable inspector rows.
- **Graphite Inset** (`#131416`): Recessed control wells (`om-segmented` track, `input`, `select`, `topbar-compute-chip`, XYZ numeric boxes).
- **Graphite Hover** (`#2a2d30`): Secondary control hover state (`surface-hover`).
- **Graphite Border** (`#383b3e`): Primary hairline structural borders (`1px`), paired with subtle dividers (`rgba(232, 233, 230, 0.08)`) and active control outlines (`rgba(232, 233, 230, 0.16)`).
- **Ink Primary** (`#e8e9e6`): Primary labels, active headings, and editable field values.
- **Ink Secondary** (`#c5c9c4`): Disclosure triggers, form field labels, and secondary buttons.
- **Ink Muted** (`#909590`): Inactive tabs, technical subtitles, timestamps, and unit suffixes.
- **Status Error** (`#e57a74`): Destructive confirmation actions, failed stage indicators, and offline worker alerts.

### Named Rules
**The Specimen First Rule.** Only the 3D asset, active selection rings, and primary commitment buttons may carry color; surrounding studio chrome must stay within neutral graphite tones (`#101112`–`#2a2d30`).

**The Contrast Over Glow Rule.** Convey active focus and hover states with sharp value shifts and crisp `1px` borders or `2px` outlines—never blurred drop shadows or neon box-shadow blooms.

## Typography

**Display / Body / Label-Mono Fonts:** `"IBM Plex Sans"` paired with `"IBM Plex Mono"` (tabular numerals enabled via `font-variant-numeric: tabular-nums`), prioritizing upright scanability and numeric column alignment over stylized headings.

### Hierarchy
- **Title** (`600`, `15px`, line-height `1.25`, tracking `0em`): Inspector header (`inspector-title`) and empty-state headings.
- **Body** (`400`, `14px`, line-height `1.45`, tracking `0em`): Empty-state guidance, primary prose, and explanatory copy.
- **Control** (`500`, `13px`, line-height `1.4`, tracking `0em`): Navigation tabs, buttons, select menus, form inputs, segmented controls, and disclosure triggers.
- **Label Mono** (`400`, `12px`, line-height `1.4`, `tnum`): Numeric readouts, face/vertex counts, storage byte metrics, elapsed durations, axis coordinates, and diagnostic IDs.

## Layout

OpenMesh Studio follows Direction A: a vertical flex frame containing a single `48px` top bar (`studio-topbar`) above a full-bleed `flex: 1` split workspace housing the Three.js viewport (`#main-viewport`) and a single collapsible, drag-resizable right inspector (`376px` default, `300px` minimum, `540px` maximum, snapped to a `4px` spatial scale with `16px` panel padding and `12px` internal group gaps).

At tablet widths (`<= 960px`), the right inspector switches to an elevated slide-over drawer (`max-width: 92vw`) with backdrop dismissal and `Escape` key support; at mobile widths (`<= 640px`), it expands full-width (`100vw`) while keeping the top bar horizontally scrollable and free of wrapping collisions.

## Elevation & Depth

Surfaces rely primarily on calibrated dark tonal steps (`#101112` viewport -> `#18191b` panel -> `#232527` elevated -> `#131416` inset) separated by `1px` hairlines (`#383b3e`) rather than stacked drop shadows. Shadows are reserved strictly for floating viewport HUD strips, popovers, and modal overlays so controls above the 3D scene stay cleanly separated.

**Shadow Vocabulary**
- **Popover Elevation** (`0 12px 32px rgba(0, 0, 0, 0.56)`): Bottom inspection toolbar (`viewport-dock`), variant HUD pill (`variant-hud-pill`), and floating warning strips (`viewport-warning-strip`).
- **Modal Elevation** (`0 20px 56px rgba(0, 0, 0, 0.65)`): Modal confirmation dialogs and overlay popovers.

## Shapes

All interactive controls share disciplined, utilitarian corner radii on a tight three-tier scale: `6px` (`--radius-sm`) on buttons, inputs, tabs, and icon buttons; `8px` (`--radius-md`) on segmented groups, disclosures, and status strips; and `10px` (`--radius-lg`) on the floating viewport dock and modal containers.

Nested containers avoid heavy double borders: disclosures use subtle top dividers (`rgba(232, 233, 230, 0.08)`) instead of wrapped cards, keeping form density scannable without boxy visual noise.

## Components

- **Workspace Top Bar (`studio-topbar`)**: Single `48px` unified header carrying the studio brand mark, active asset/variant context, six primary section tabs (`Create`, `Library`, `Refine`, `Export`, `Compute`, `Settings`), live compute status chip, and inspector collapse toggle; topped by a subtle `2px` hairline progress bar during active jobs.
- **Right Inspector (`right-inspector`)**: `376px`-wide collapsible workbench with a left `col-resize` drag handle (`300px`–`540px`), `ArrowLeft`/`ArrowRight` keyboard resizing, header title + subtitle, and scrollable content body.
- **Primary & Secondary Buttons (`btn-primary`, `btn-secondary`, `btn-ghost`, `btn-danger`)**: `34px` minimum height (`32px` compact), `7px 12px` padding, `6px` radius, sentence-case `13px` labels. Primary buttons pair Jade `#73c7b2` with high-contrast dark ink `#0e1714` and shift to `#adcfc6` on hover; disabled buttons drop to `0.45` opacity.
- **Segmented Control (`om-segmented`)**: Recessed `#131416` track (`3px` padding, `8px` radius, `1px` `#383b3e` border) housing equal-width `30px` segments (`#232527` elevated fill + subtle border on active).
- **Disclosure Section (`om-disclosure`)**: Lightweight collapsible group separated by a `1px` top hairline (`rgba(232, 233, 230, 0.08)`), `32px`-plus clickable summary trigger with inline chevron icon and muted metadata summary.
- **Form Inputs & XYZ Coordinate Fields (`input`, `export-select`, `xyz-field`)**: `34px` height, `0 10px` padding, `#131416` inset fill, `#383b3e` border, `6px` radius, with explicit `:focus-within` / `:focus-visible` jade outlines.
- **Floating Viewport HUD (`inspection-toolbar`, `variant-hud-pill`)**: Translucent `rgba(24, 25, 27, 0.94)` control strips floating cleanly over the bottom center and top right of the `#101112` viewport with `8px`–`10px` radius and `shadow-popover`.

## Do's and Don'ts

### Do:
- **Do** keep `48px` for `studio-topbar` and house all workspace navigation inside its six domain tabs (`Create`, `Library`, `Refine`, `Export`, `Compute`, `Settings`).
- **Do** reserve `#73c7b2` jade for primary actions, active selections, focus outlines, and healthy indicators, paired with `#0e1714` text on solid fills for accessible contrast.
- **Do** keep control labels at `13px`–`14px` in sentence case and apply `"IBM Plex Mono"` with `tabular-nums` (`12px`) to telemetry, dimensions, and byte counts.
- **Do** hide secondary/expert parameters behind `DisclosureSection` triggers with concise live status summaries.
- **Do** call synchronous viewport re-renders inside `ResizeObserver` when dragging or collapsing the inspector so the 3D canvas never flashes blank.

### Don't:
- **Don't** add glowing box-shadows, rainbow/neon gradients, or backdrop blurs inside static inspector panels.
- **Don't** nest multi-bordered cards inside inspector panels; separate logical groups with `1px` top hairlines (`rgba(232, 233, 230, 0.08)`) and spacing (`12px`–`20px`).
- **Don't** float multiple overlapping left and right drawers over the 3D viewport on desktop.
- **Don't** replace plain-English control labels with wide-tracked uppercase jargon badges or status pill clutter.
- **Don't** quantize textures/geometry or delete user assets/master GLBs in storage optimization workflows.
