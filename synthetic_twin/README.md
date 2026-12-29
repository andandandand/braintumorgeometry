# Synthetic glioma volume prototype

**[Private placement workflow](PLACEMENT.md)** covers the masked whole-brain solver, interactive volumes, Omniverse rendering and independent archive verification.

**[Open the new coupled simulation, movie and Omniverse stage](EVOLUTION.md)** for all six fields over 57 dates. This page preserves the first checkpoint and its scripted controls.

**29 December 2026 · [Round 8](../docs/glioma-implementation-round-8.md) · [Parameter register v1](../docs/glioma-parameter-register.md)**

[Offline 3D viewer](demo/GliomaLab.html) · [Omniverse stage and captures](demo/Omniverse-phantom.zip) · [Kanban](https://github.com/users/andandandand/projects/20/views/1) · [All 90 decisions](../docs/glioma-simulator-decisions.md)

The DGX Spark computed two fluid trajectories and packaged them with a geometric lesion. Chrome recovered the stored three-hour value exactly. The comparison between M2 and M4 in the viewer is scripted. A separate four-arm, six-field calculation tests the solver on a much smaller grid. This checkpoint establishes a working path from a numerical calculation to a 3D probe. It does not establish tumor growth, a treatment response or a patient forecast.

## Try it in one minute

Download **GliomaLab.html** using GitHub's raw file download button and open the saved file in desktop Chrome with WebGL2 enabled. The example is embedded and works offline. No server, extensions, sign-in or data download are required after saving it.

1. Choose **Brain context** to see the calibration cube, then **Isolate core**. Drag to rotate and scroll to zoom. Click a voxel on a slice to move the crosshair. The two-tone cube is synthetic tissue with a mobility boundary. It has no anatomical MRI detail.
2. Choose **Cut fluid** and move **Clip plane**. Fade individual layers, click a layer name to edit its color and ramp, or use the bullseye to isolate it. A cut can hide the pin while preserving its reading.
3. Choose **Compare day 7**. The linked views show M2 at 0.750 and M4 at 0.875 at the peritumoral pin. Change from M2 day zero is −0.250. The difference M2 minus M4 is −0.125. Swap the arms to get +0.125. These are prescribed display checks.
4. Switch the dataset to **Uniform clearance**, then advance to the last saved date with the right arrow. The computed fluid index drops from 1 to 0.261690 in three hours. Choose **Diffusion and clearance** for a localized pulse that spreads and fades. Only the two saved states are available. The viewer does not interpolate a time course.
5. Use **Save view** and **Restore** to replay a view locally. To exercise a known failure, open the [truncated file](demo/broken.gtv) with **Open bundle**. The previous dataset should remain intact.

![Two linked, clipped fluid volumes at the same pin with scripted day-seven values and orthogonal slices](results/paired.png)

## What ran on the DGX Spark

The host was Linux ARM64 on NVIDIA GB10 with driver 580.173.02. Python 3.12 generated the geometry, solved the 1 mm starting oxygen field and wrote the archive. The NVIDIA PyTorch 25.11 container ran CUDA calculations and CPU reference checks. The [numerical audit](results/numerics.json) records library versions, input history, balances, source hashes and all 13 passing checks. Two executions produced byte-identical numerical reports and both indexed bundles.

| Test | Measured result | Interpretation |
|---|---|---|
| Uniform fluid, 64³ cells, no source | After 96 implicit steps, 0.26168969 in the viewer versus exp(−1.35) = 0.25924026. Relative error 0.945%. | Passed the 1% three-hour target. The errors at 12, 24 and 48 steps were 7.32%, 3.73% and 1.88%. |
| Gaussian fluid pulse, 64³ cells | Maximum absolute error against an independent SciPy transform was 6.25 × 10⁻¹⁷ before export. The pin at (6.5, −4.5, 2.5) mm changed from 0.959189 to 0.055338. | Tests diffusion as well as clearance. For the display export only, 8,036 tiny negative roundoff values were set to zero. The minimum was −5.33 × 10⁻¹⁷. |
| Isolated smooth refinement | Observed spatial order 1.999 and temporal order 1.000. | Passed the 1.8 and 0.9 targets for these isolated mechanisms. Coupled refinement remains open. |
| Coupled regression, 4³ cells, two days | Maximum absolute field difference from CPU float64 was 2.50 × 10⁻⁷. Worst relative balance residual 2.71 × 10⁻⁸ and oxygen residual 2.04 × 10⁻⁷. | The CPU and GPU share coupled code. Closed forms and separate transform and oxygen calculations provide independent mechanism checks. |
| Restart and controls | One rejected step. Field and ledger errors were zero after replay from the in-memory day boundary. Zero state contrast and identity shuffle gave zero discrepancies in the intended arms. | The retry retained the same daily biological event. Impossible matching and unsupported oxygen input were rejected. |

The coupled test uses an 8 mm cube, 2 mm cells, eight physical patches, seed 42 and one paired draw. Its change in exterior viable burden was **1.547, 1.554, 1.588 and 1.568 µL** for M1 through M4. These are test values from a separate miniature problem, with a deliberately fractional exterior mask. M1 uses fixed transfer coefficients, M2 uses local patch states, M3 shuffles them with global matching and M4 matches within baseline groups. On day two the regional correction reversed the preferred transfer direction in seven cells. The maximum imposed mean error was 7.96 × 10⁻⁹. This local effect is distinct from the historical density-threshold reversal. A single tiny calculation cannot resolve the sign of a research contrast.

### Geometry and measurement

The [geometry audit](results/geometry.json) gives an analytic outer volume of 4.691445 mL and 4.691516 mL by 0.125 mm sampling. Initial exterior viable burden was 0.126964 mL on that reference. Projection added 0.027498, 0.006943 and 0.001667 mL at 2, 1 and 0.5 mm. Even with relative mass error below 2.1 × 10⁻⁹, a coarse boundary biased the exterior measurement. Keep that bias distinct from transport across the boundary.

Two checks changed the implementation. Rounding the 1 mm oxygen field to float32 increased its residual from 3.48 × 10⁻¹¹ to 1.01 × 10⁻⁶, just above the limit, so the scientific archive retains float64. Also, 1,312 of 3,376 peritumoral centers had partially filled voxels. The scripted baseline now assigns all 3,376 centers exactly 1 and retains the physical fluid projection in a separate array.

The [manifest](results/manifest.json) indexes 30 distinct compressed arrays. A second copy lives in a Zarr v3 store with 73 inventoried assets. Checks cover every crop sample, the four RAS landmarks, source precision, wrong or swapped transforms, wrong versions, truncation, missing blocks and corruption. See the [format and coordinate contract](CONTRACT.md).

## Browser evidence

The [interaction report](results/browser.json) verifies the signed comparison, stable pin during a cut, layer opacity, cancellation of a stale time change, saved-view replay, incorrect bundle identity and invalid file handling. Eight GPU tests used the production integration loop on a clipped slab with four ray steps and both channel orders. The worst linear color or alpha error was 9.63 × 10⁻⁷ against a limit of 0.005. Opacity refers to a 100 mm path for anatomy and 10 mm for other layers. Display textures use half precision. Measurements and differences use source values.

[Performance measurements](results/performance.json) used offline headless Chrome 159 on Apple M4 Pro via Metal. The synthetic timing volume was 240 × 240 × 155 with a 1280 × 720 drawing buffer, visible anatomy, P, I, N and E, a fixed orbit, 2 mm preview steps during rotation and 1 mm after settling. Each new angle waited for an animation frame and a GPU pixel readback. Counts measure completed draws. Physical monitor presentation was outside the test. All 20 date switches per run used warmed source arrays and textures.

| 15-second orbit | Completed frames | Frame interval p95 | Cached switch p95 | Final refinement | Peak volume textures |
|---|---:|---:|---:|---:|---:|
| Single 1 | 902 | 18.3 ms | 23.3 ms | 176.7 ms | 204.3 MiB |
| Single 2 | 900 | 18.6 ms | 19.4 ms | 170.5 ms | 204.3 MiB |
| Single 3 | 901 | 18.7 ms | 20.9 ms | 180.3 ms | 204.3 MiB |
| Paired, measured separately | 900 | 18.6 ms | 18.3 ms | 179.7 ms | 272.5 MiB |

All three single-view trials met the agreed minimum of 300 frames and limits of 50 ms, 500 ms and 512 MiB. Peak retained CPU arrays were 340.6 MiB. These counts exclude driver overhead and transient buffers. Fresh local navigation through first readback took 117 ms, and cold import of the full-size file took 583 ms. The offline checks recorded zero HTTP or WebSocket requests, no uncaught errors and no entries in local storage, session storage, IndexedDB or Cache Storage. This is a measurement of one configuration.

## Omniverse evidence

**Export passed. Isolated headless rendering passed. Multi-field material failed. Live interaction is unverified.** Extract the [native package](demo/Omniverse-phantom.zip) and open `phantom.usda` with its relative `fields/` directory intact. The stage opens on M2 fluid. All ten OpenVDB grids matched their display inputs after relocation. The nine selectable volumes include the orientation marker and both scripted fluid arms.

| M2 day 0 | M2 day 7 | Day 7 with the input held fixed |
|---|---|---|
| ![Initial fluid](results/native/phantom/day0.png) | ![Updated fluid](results/native/phantom/day7.png) | ![Fixed baseline control](results/native/constant/day7.png) |

On the GB10, headless Omniverse RTX showed 3.046 mean 8-bit RGB levels of change across the scripted dates, compared with 0.283 under a constant input. Both baseline images were identical. The separate multi-field MDL material produced texture warnings and nearly black output. The remote session had no interactive display. See [native commands and limitations](native_README.md), [changing field](results/native/phantom/frames.json) and [control](results/native/constant/frames.json).

## Reproduce

From the repository root on a Spark with the NVIDIA container runtime and the PyTorch 25.11 image available, use an output directory that does not yet exist.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r synthetic_twin/requirements.txt
PYTHON=.venv/bin/python bash synthetic_twin/run_spark.sh out
.venv/bin/python -m synthetic_twin.verify_demo
```

The runner writes generated data to the new output directory. It runs five host tests and nine tests in the numerical worker, then executes the CUDA audit. The worker has no network access. The four [native tests](test_native.py) were verified separately on the Spark using the OpenVDB and USD environments. The demo verifier checks the published files. To run the browser checks, copy the generated `out/` directory to the test machine with Chrome and Node 22. From a matching source checkout use

```bash
node synthetic_twin/check_reader.mjs out/phantom.gtv
npm install --prefix out/test-tools playwright@1.62.1
export NODE_PATH="$PWD/out/test-tools/node_modules"
node synthetic_twin/browser_check.cjs out
node synthetic_twin/browser_check.cjs out --benchmark
```

The interactive viewer itself has no package or server dependencies. Preserve the [scientific inputs and evidence limits](../docs/glioma-parameter-register.md) when reusing the code.

## Review boundary

The synthetic checkpoint ends here. The [board](https://github.com/users/andandandand/projects/20/views/1) tracks live Omniverse controls, larger coupled solves and refinement, the legacy reader and registration checks, the four-arm 57-state profile and later private placement. No private inputs, cohort run or presentation changes were part of this checkpoint.
