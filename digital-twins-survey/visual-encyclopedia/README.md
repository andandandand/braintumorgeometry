# From Images to Digital Twins
## A Visual Encyclopedia of Computational Neuro-Oncology

**NeuroAtlas 1.0.0 · English · 31 December 2026**

[Download the standalone HTML](https://raw.githubusercontent.com/andandandand/braintumorgeometry/codex/digital-twins-survey/digital-twins-survey/visual-encyclopedia/index.html) · [Read the survey](../manuscript/main.pdf) · [Review test results](documentation/quality-assurance.md)

Save [index.html](index.html) to your computer and open it in a browser with JavaScript enabled. If a browser displays the HTML source, use **Save as** and keep the `.html` extension. The file contains the text, figures, fonts, reference brain, mathematical notation, numerical examples and source records. Reading and interaction work offline. Following an external citation or the link to the survey requires connectivity. In the complete archive, the survey PDF is also available locally.

### A first exploration

1. Rotate the brain on the opening page. Open **Anatomy viewer**, select **Tumor only** and lower the opacity of the enhancing rim to reveal the necrotic core. Return to **All tissues** to place the lesion in its anatomical context.
2. Select **MRI planes**. Move a section through the reference volume and observe where it intersects the synthetic lesion. The T1 images show the original healthy template. They do not contain a simulated tumor signal.
3. Press **/**, search for *radiogenomics* and move the sampling position in the figure. Follow the links to spatial biopsy, molecular conditioning or the laboratory to examine what a paired measurement can establish.
4. Open **Laboratory → Tumor growth**. Compare two simulations with the same baseline volume, then switch from the paper results to the live model. Check the numerical tables for the exact values behind the 3D display.

### Controls

| Intent | Mouse and touch | Keyboard |
| --- | --- | --- |
| Rotate a scientific figure | Drag with a pointer or one finger | Focus the view and use the arrow keys |
| Zoom | Scroll over the figure, pinch or use the zoom buttons | + or − |
| Restore the camera | Use reset | Home |
| Pan the anatomy | Shift-drag or choose pan and drag | Use the orientation and zoom controls to reframe |
| Isolate a tissue | Use the checkbox, preset and opacity controls | Tab to a control, then Space or arrow keys |
| Find a concept | Select the search field | / or Ctrl/Command + K |

The anatomy viewer has **15 separately adjustable layers**. Four show reference anatomy. Five represent the synthetic necrotic, nonenhancing, enhancing, infiltrative and edema compartments. Three show molecular regions, a candidate treatment target and a density field. Three place orthogonal T1 sections in the same 3D frame. The simulated tissue boundaries are deliberately simple. They may extend beyond the reference brain, particularly when the time or threshold changes.

### Contents

| Collection | Scope |
| --- | --- |
| Dictionary | 372 entries in 16 domains, with aliases, examples, limitations, 3D illustrations and evidence links |
| Study records | All 155 selected survey reports, 49 core method summaries, 20 trial links, 12 dataset or analysis resources and 20 supplementary readings |
| Study tools | A 3D relationship graph, 39 curated comparisons, custom pairing, 8 learning paths and 48 interactive equations |
| Laboratory | 12 live experiments and 3 archived survey demonstrations. Methods and verification appear in the [numerics guide](documentation/numerics.md) |
| Practice | 481 distinct prompts, flashcards, path assessments and a personal library |

The [crosswalk](documentation/coverage.csv) distinguishes 193 headwords or aliases found directly in the survey from 179 additional concepts linked through context. Repeated 3D models let readers compare related concepts. They are teaching illustrations, without a separate empirical dataset behind every entry.

### Interpretation, privacy and reuse

The [population template](documentation/ASSETS.md) supplies healthy anatomy. Tumor compartments, fiber paths, molecular associations and planning examples are synthetic. Some 3D displays plot a scalar as height or separate series in depth. Neither axis should be read as anatomical depth unless the caption says so. Read the [scope and evidence checks](documentation/evidence-checks.md) before citing a claim. This AI-assisted educational companion awaits independent clinical and specialist review. It cannot diagnose a condition or determine a treatment.

Use **My library → Export progress** before moving the file, changing browsers or clearing local storage. Do not enter identifying or clinical information. Import merges progress and notes. No account or patient upload is needed. A saved PNG or SVG captures one view. Share the HTML to retain the interactive 3D controls. Entry SVGs contain a raster snapshot and caption, while lab SVGs contain projected vector shapes.

Third-party material retains its own [licenses](licenses/) and [attribution requirements](documentation/ASSETS.md). The reference anatomy credit accompanies exported anatomical views. Keep the notice when reusing the atlas or its derived surfaces.

### Build and maintain

Run the following from this directory within the complete survey tree. The standard build requires Python 3 and Node.js. The release was built with Python 3.14 and Node.js 25. The checked-in assets and MathML compiler make the standard build independent of npm downloads.

```sh
python3 tools/build.py
python3 tools/audit.py --check
node tests/labs-numerics.cjs
```

- Edit clinical records in [clinical.py](knowledge/clinical.py) and run `python3 knowledge/clinical.py` to update their JSON. Edit [methods.json](knowledge/methods.json) and [extensions.json](knowledge/extensions.json) directly. Maintain the corresponding `*-plates.json` source, unique IDs, canonical aliases, survey citation keys and sibling links. Follow the [schema](knowledge/schema.json).
- For intentional changes to the collection size, revise the expected counts in the audit and generator. Add a dedicated scene or reuse an appropriate model in [visuals.js](source/visuals.js). Explain its controls, the physical meaning of each axis and what cannot be inferred. Add a regression test for new behavior.
- Run `python3 tools/audit.py` to refresh the coverage CSV and evidence report after a content change. Rebuild the HTML and follow the [verification guide](documentation/quality-assurance.md). Keep [design guidance](DESIGN.md) and [release notes](CHANGELOG.md) current.
- The [anatomy builder](tools/anatomy.py) is only needed to regenerate the reference meshes. Its network sources, checksums and data conventions are documented in the [asset inventory](documentation/ASSETS.md). The rest of the publication has a separate [survey workflow](../README.md).
