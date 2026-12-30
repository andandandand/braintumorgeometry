# Offline browser engine checks

This run opened the assembled HTML as a local file in disposable desktop profiles at 1260 × 910 CSS pixels. Playwright 1.62.1 drove the controls in headless mode. Chrome used SwiftShader. The Playwright WebKit and Firefox builds are distinct from the installed consumer browsers.

**All 21 browser checks passed.**

| Engine | Home | Anatomy | Entry | Compare | Lab | Graph | Offline |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Chrome 159.0.8154.113 | Pass | Pass | Pass | Pass | Pass | Pass | Pass |
| Firefox 153.0 | Pass | Pass | Pass | Pass | Pass | Pass | Pass |
| WebKit 26.5 | Pass | Pass | Pass | Pass | Pass | Pass | Pass |

## Home view pixel changes

The test samples the image buffer on a 112 × 84 grid. A pixel counts as changed when any RGBA channel moves by more than 12 of 255 levels. Each action must change more than 0.2% of pixels. Fewer than 2% may differ between the original and reset views.

| Engine | Drag | Keyboard zoom | Reset from zoom | Reset versus initial |
| --- | ---: | ---: | ---: | ---: |
| Chrome 159.0.8154.113 | 34.05% | 34.55% | 40.08% | 0.00% |
| Firefox 153.0 | 34.31% | 34.48% | 40.06% | 0.00% |
| WebKit 26.5 | 34.01% | 34.29% | 39.90% | 0.00% |

## What was exercised

- In Anatomy, select the MRI planes preset, shift one coordinate by 12 mm, check the reported distance and change axial-plane opacity. Each change must affect sampled pixels.
- On the Fisher–KPP entry, check MathML, adjust the parameter, rotate the model and submit a quiz answer. In Compare, change the shared slider, verify both linked values and the resulting image change, then replace one entry.
- In Lab 1, switch to live calculations, change a parameter and check metrics, zoom and reset. In Graph, rotate, zoom, reset, change opacity, switch between local and global views and follow a neighbor.
- The offline check counts HTTP and HTTPS requests, unhandled page errors and console errors. Each count must be zero.

All engines had HTTP and HTTPS blocked before navigation. Chrome and Firefox also started in offline emulation. In this WebKit build, setting the offline flag before navigation blocks the local file itself. WebKit entered offline emulation immediately after the document loaded and before interaction. This run does not check external citations, hardware-specific graphics performance or real touch devices.

## Reproduce

Run the following commands in the visual-encyclopedia directory with Node.js, Playwright 1.62.1 and Google Chrome installed. If the matching engines are already in the indicated cache, skip the install command. Only installation needs network access.

```sh
export PLAYWRIGHT_BROWSERS_PATH="$PWD/.build/pw"
npx playwright install firefox webkit
node tests/browser-engines.cjs --report
```

Omit `--report` for a read-only run. Set `NODE_PATH` to the directory containing the Playwright package if it is installed outside the project. Each interaction has a 60-second timeout.
