# OpenMesh Studio Design System Memory

## Visual Identity & Direction

- **Mode:** Operate (precision 3D asset workstation)
- **Layout:** Direction A — Single unified top workspace bar (`48px`) + persistent full-bleed Three.js viewport (`flex: 1`) + single resizable, collapsible right inspector (`376px` default, `300px–540px` range).
- **Information Architecture:** 6 top-level workspace sections: `Create`, `Library`, `Refine`, `Export`, `Compute`, `Settings`.

## Color Palette — Graphite & Jade

- **Primary (`--color-primary`):** `#73C7B2` (Jade — primary actions, active tab indicator, focus rings, active gizmo/selection)
- **Primary Light (`--color-primary-light`):** `#ADCFC6`
- **Primary Dark (`--color-primary-dark`):** `#2C4C44`
- **Accent (`--color-accent`):** `#F2BB8D` (Warm Amber/Sand — secondary highlights, warnings/CU attention, reference compare cue)
- **Viewport (`--surface-viewport`):** `#101112`
- **Panels (`--surface-panel`):** `#18191B`
- **Elevated (`--surface-elevated`):** `#232527`
- **Input / Inset (`--surface-inset`):** `#121315`
- **Borders (`--border-default` / `--border-subtle`):** `#383B3E` / `rgba(232, 233, 230, 0.08)`
- **Text Primary (`--text-primary`):** `#E8E9E6`
- **Text Muted (`--text-muted`):** `#909590`
- **Semantic Status:** Success `#5CC99B`, Warning `#F2BB8D`, Error `#E86F6A`

## Typography & Scale

- **UI Sans:** `"IBM Plex Sans", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif`
- **Monospace (metrics, telemetry, dimensions, IDs only):** `"IBM Plex Mono", ui-monospace, SFMono-Regular, Menlo, monospace` with `font-variant-numeric: tabular-nums`
- **Readable Control Scale:** `13px`–`14px` for interactive labels, inputs, buttons, and tabs; `12px` minimum for secondary metadata/hints; `15px`–`16px` section headers (`font-weight: 600`). Sentence case everywhere (no wide-tracked uppercase labels).

## Spacing, Radius & Motion

- **Grid:** Strict `4px` base unit (`4, 8, 12, 16, 20, 24`).
- **Density:** Workbench-tight panels (`16px` horizontal padding, `12px` group gaps, `20px` section separation).
- **Radii:** `6px` controls/inputs, `8px` segmented tabs/disclosure headers, `10px` popovers/cards.
- **Borders & Depth:** Flat surface steps + subtle hairlines (`#383B3E` / `8%` alpha). Zero neon glows, zero hue gradients, zero nested multi-bordered boxes.
- **Motion:** `150ms cubic-bezier(0.2, 0.8, 0.2, 1)` on interactive transitions; zero decorative loops; full `prefers-reduced-motion` compliance.
