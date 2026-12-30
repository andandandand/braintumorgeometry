---
name: NeuroAtlas
description: An offline English-language visual encyclopedia of computational neuro-oncology.
colors:
  ink: "#12304a"
  teal: "#006b70"
  muted: "#476073"
  rust: "#aa451e"
  paper: "#fbfcfb"
  panel: "#f0f5f5"
  line: "#cbd9dc"
  soft: "#dfedeb"
typography:
  body:
    fontFamily: "Inter, Arial, sans-serif"
    fontSize: "1rem"
    fontWeight: 400
    lineHeight: 1.6
  article:
    fontFamily: "Source Serif 4, Georgia, serif"
    fontSize: "1.17rem"
    fontWeight: 400
    lineHeight: 1.63
rounded:
  control: "7px"
  scene: "8px"
  figure: "11px"
---

# From Images to Digital Twins

## Overview

Design each entry as a scientific figure readers can rotate and question. Write in English for clinicians, engineers and students. Start with a definition that works across disciplines. Show what was measured, what the model inferred and what evidence would justify changing care. Keep the entire learning experience available offline and progress local.

## Colors

Use the theme variables in `source/style.css`. Deep blue ink on paper carries the argument. Teal marks links, actions and selected states. Rust draws attention to tumor tissue and important qualifications. Pair tissue colors with labels or leader lines. Check contrast against the rendered scene in light, dark and high-contrast modes, especially where transparent layers overlap.

## Typography

Use Source Serif 4 for titles and article text, Inter for navigation and controls, IBM Plex Mono for identifiers and readouts, and STIX Two Math for equations. Reserve the large teal italic treatment for “Digital Twins” on the opening page. Give each view one primary heading. Keep units beside values and define symbols near their first use.

## Layout

Center the page within 90% of the viewport, capped at 1290 px. On desktop, pair the opening title and search field with the annotated brain. Follow with six linked stages from Observe to Update. In entries, place the figure beside the explanation. At 800 px and below, or in Reading mode, move it below the introductory text. Keep the caption, controls and figure together.

## Elevation & Depth

Separate sections with space and fine rules. Reserve shadows for floating search results and dialogs. Use **rotatable 3D geometry only** for scientific illustrations, comparisons, networks and lab plots. Embed MRI slices as planes in the volume. Keep labels, quantitative readouts and equivalent written explanations accessible outside the canvas. Use matching scales and camera angles when comparing like quantities.

## Shapes

Keep controls and figures gently rounded. Give anatomy recognizable contours. Use nested surfaces to show modeled density thresholds and label the threshold values when quantitative. Avoid decorative geometry that could be mistaken for data.

## Components

- **Entries** pair the definition with an input, process and readout. Follow with a worked example, an interpretive limit and linked evidence.
- **Anatomy** identifies the MNI ICBM 152 population template and synthetic tumor separately. Give each layer a visibility control and a labeled opacity slider with a percentage. Opacity changes visibility only. Keep the clipping axis and slice position distinct from biological parameters.
- **Controls** support drag and arrow-key rotation, wheel or pinch and button zoom, and Home to reset the camera. Provide a keyboard path for every action. Preserve visible focus, native labels, announced selection states and reduced-motion preferences.
- **Labs** distinguish archived results from live calculations. Show inputs, assumptions, units and a short interpretation alongside each plot.

## Do's and Don'ts

Test at 390 px and desktop widths with enlarged text. Check keyboard navigation, camera reset, print and exported views. Verify that a missing graphics capability leaves an accurate explanation. Never imply that a synthetic overlay is a patient scan or a simulated treatment comparison is clinical advice.
