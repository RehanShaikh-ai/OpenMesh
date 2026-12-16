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

<!-- impeccable:design-map -->
Name: OpenMesh Studio
Colors: primary: jade-primary #73c7b2; secondary: amber-accent #f2bb8d; neutral: graphite-viewport #101112; primary: jade-light #adcfc6; primary: jade-deep #2c4c44; neutral: graphite-panel #18191b (+8 more in the sidecar)
Fonts: Sofia Sans SemiCondensed (heading); Sofia Sans (body, control); Sometype Mono (label-mono)
Type sizes: heading 15px, body 14px, control 13px, label-mono 12px
Spacing: space-1 4px, space-2 8px, space-3 12px, space-4 16px, space-5 20px, space-6 24px
Radius: xs 2px, sm 4px, md 6px
Components (10): Shared primitives, Focus, Hit areas, Responsive, Esc order, Workspace Top Bar, Primary Button, Secondary Button, ScrubField Slider, Bottom Diagnostics Console
Map: frontend/public/icons/openmesh-mark.svg
Map: frontend/public/fonts/fonts.css
Map: frontend/src/components/ui/BrandMark.tsx
Map: frontend/src/hooks/useEscapeKey.ts
Full: .impeccable/design-full.md (read a section when you need its detail)
