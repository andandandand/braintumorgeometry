# NeuroAtlas 1.0.0 verification

**English edition · 31 December 2026**

Standalone file `index.html` · 10,438,997 bytes

SHA-256 `d3c742f8222777ed0444422ab86357963f35c23e4fee7c7386f1d7f3af48cc17`

## Results

| Check | Result and scope |
| --- | --- |
| [Terminology and evidence](evidence-checks.md) | 372 unique entries across 16 topics. All 155 study records have incoming links. No unresolved term, paper or teaching-plate references. The 481 assessment keys are distinct. |
| [Survey coverage](coverage.csv) | 193 headwords or aliases appear by name. 179 supporting concepts have documented contextual connections. A citation link alone cannot validate a definition. |
| [Offline application](browser-checks.md) | All 15 groups passed in headless Chrome. Every entry produced visible pixels. Checks exercised 372 local graphs, 48 equation cards, 39 comparison choices and 12 labs. No external requests or script errors were observed. |
| [Cross-browser controls](browser-engines.md) | 21 of 21 checks passed across three desktop engines. Pixel comparisons confirmed rotation, zoom and restoration of the starting view. |
| [Anatomical layers](../tests/tissues.cjs) | All 15 could be toggled independently in both rendering paths. Six presets, textured T1 sections, coordinate changes, two-finger pinch input, wheel zoom and camera reset passed with WebGL enabled and disabled. |
| [Laboratory calculations](numerics.md) | All 15 numerical test groups passed. The separate browser suite exercised all 12 live labs, archived outputs, camera controls, CSV, SVG, PNG and JSON, invalid settings and cleanup. |
| [Asset provenance](ASSETS.md) | 22 local file digests cover fonts, third-party bundles, license texts and derived template data. Three source volume hashes are locked in the optional builder. |
| Mobile and accessibility | Chrome laid out 16 routes at 390 × 844 CSS pixels without document overflow. Tests exercised keyboard controls, settings, large type, reduced motion and high contrast. Manual inspection covered selected phone and desktop views in light and dark themes. |

## Reading the checks

The full application test renders each dictionary entry and checks its canvas, labels, links, equation controls and correct-answer handling. Representative views receive additional interaction tests. The browser comparison uses a pixel sample rather than a camera variable. The tissue test sends two simultaneous touch points through Chromium’s input interface. It also checks that the isolated T1 plane contains more than 60 distinct intensity levels in both rendering paths. Static exports capture the current view. An anatomy export adds the MNI credit below the image.

A headless Chrome run at 1360 × 970 pixels took about 2.1 s to load the local file, fonts and first view through SwiftShader. With WebGL disabled the reduced software view took about 0.3 s. Twelve scheduled rotations averaged approximately 70 ms and 21 ms per frame respectively. The lower median synchronous input-handler time over ten local search queries was 0.2 ms in both runs. These are single-run development observations with other checks running, without a hardware performance claim. The input time excludes layout and paint. The graphics paths use different surface detail.

The default renderer uses Three.js with an offscreen WebGL context. A local software renderer can project the same 3D geometry with a reduced brain envelope, approximate lighting, layer ordering, texture mapping and clipping. Transparent surfaces can overlap ambiguously. Reduce opacity, hide other layers or use the clipping control to inspect the interior. An open cut surface does not represent a new anatomical boundary. The figures never convert an illustrative assessment into a patient-level prediction.

## Reproduce

From the visual-encyclopedia directory, run the standard build and local checks. The first three commands use the bundled assets, Python and Node. The fingerprint check here uses the system `shasum` command.

```sh
python3 tools/build.py
python3 tools/audit.py --check
node tests/labs-numerics.cjs
sed -n '/^[0-9a-f]\{64\}  /p' documentation/ASSETS.md | shasum -a 256 -c -
shasum -a 256 index.html
```

For the browser suite, install Chrome and make Playwright 1.62.1 available to Node. The Firefox and WebKit binaries belong to Playwright. Installing them once requires a network connection. Tests use disposable profiles. For the distinction between local navigation and HTTP blocking in WebKit, see [browser engine checks](browser-engines.md).

```sh
export PLAYWRIGHT_BROWSERS_PATH="$PWD/.build/pw"
npx playwright install firefox webkit
ATLAS_ALL_SCENES=1 node tests/integration.cjs --report
node tests/browser-engines.cjs --report
node tests/tissues.cjs
node tests/labs-browser.cjs
node tests/render.cjs index.html home:1440:950 anatomy:1360:970 term/radiogenomics:1300:940 home:390:844:dark
```

Omit `--report` for read-only report checks. Screenshots are written under the ignored `.build` directory. To capture the five specialized anatomy presets from both rendering paths, use `ATLAS_SNAPSHOTS=1 node tests/tissues.cjs`.

## Boundaries of this review

These checks establish software behavior and internal consistency. Independent expert review of the definitions, clinical interpretation, evidence extraction and educational questions remains pending. They do not establish clinical validity, certify accessibility, verify every external destination or test physical phones, tablets, screen readers and every GPU. The survey is a research draft. Its numerical scenarios and the synthetic tumor are for education only.
