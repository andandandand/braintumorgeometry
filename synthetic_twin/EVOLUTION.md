# Glioma evolution on the DGX Spark

**29 December 2026** · [Three-field movie](demo/evolution.mp4) · [Offline 3D viewer](demo/GliomaEvolution.html) · [Omniverse stage](demo/Omniverse-evolution.zip) · [RTX movie](demo/Omniverse-evolution.mp4) · [Kanban](https://github.com/users/andandandand/projects/20/views/1)

The Spark computed 56 days of tumor growth, edema and necrosis in a synthetic 64 mm tissue cube. We saved day 0 and every subsequent day for four models. The local cellular automaton produced **87.4% more viable tumor than at day 0** in the displayed run. Edema reached its minimum on day 14. Necrotic material peaked on day 3, fell until day 40 and then increased.

**The comparison depends on what we measure.** The local model accumulated more viable material outside the starting lesion than the regionally matched control in six of eight paired draws. The difference changed sign in two. All eight showed the same reversal between two density thresholds at the main resolution, but a change in the numerical time step could remove it. These are engineering results on one geometric phantom. No patient scan, BraTS placement, fitted clinical parameter or outcome enters this study.

[![Day 56. The three volume renderings show viable tumor, edema index and necrotic material with their daily trajectories.](results/evolution/evolution-final.png)](demo/evolution.mp4)

## Inspect the evolution

1. Download the [standalone HTML](demo/GliomaEvolution.html) with the GitHub download button and open it locally in Chrome with WebGL 2 enabled. Choose **Tumor P + I**, **Edema** or **Necrosis** and press **Play**. Drag to orbit, scroll to zoom, or clip the volume and click to read a voxel. Layer opacity changes only the display.
2. Select **Compare** to synchronize M2 and M4. Inspect **Change from day 0** or **Model difference** at the same physical position. The day-zero labels stay fixed as the simulated fields change. The [paired view](results/evolution/evolution-pair.png) shows an example.
3. The 31 MiB page embeds nine weekly crops with daily curves for the whole cube. For all 57 full-grid volumes, use **Open bundle** and select `daily.gtv` (581 MiB). The full file is supplied locally and rebuilt by the runner below. The [1080p movie](demo/evolution.mp4) shows every saved M2 day with the camera and per-field opacity held fixed. No in-between states were synthesized.
4. For Omniverse, unzip the [24 MiB stage](demo/Omniverse-evolution.zip), open `Light/Display.usda` in Path Tracing mode and use `/World/Camera`. Scrub 0–56. In `/World/Transfer/Shader`, lower `clip_z` to 2 mm, then adjust `gain_E` and `gain_N` independently. Use the four **view** variants on `/World` to keep camera and rays aligned. The [native guide](coupled_native.md) covers the controls and the optional full OpenVDB stage.

## What changed in the four models

The [six-field formulation](../docs/glioma-solver-round-6.md) lets P divide and I move. Death adds to necrotic occupancy N and clearance removes it. E is a fluid index, O is oxygen availability and V is vascular abundance. The arms share intrinsic division, motility and tissue parameters. Only the imposed rates of switching between P and I differ. The earlier [scalar Fisher–Kolmogorov comparison](../glioma_twin/README.md) is a separate experiment.

| Arm | How the two switching rates are imposed |
|---|---|
| M1 | Deterministic reference with neutral rates of 0.10 per day in both directions. |
| M2 | Local two-state automaton on 4 mm patches. Updates are synchronous once a day using occupancy, oxygen and six face neighbors. |
| M3 | A fixed permutation moves entire M2 patch histories. This preserves daily global mean rates. |
| M4 | The same permutation with each rate rescaled daily within eight baseline groups, formed from two mobility classes and four viable-density bands. |

Matching occurs **before** direct oxygen feedback. It does not force the realized transfers, division or transport to match. The [parameter register](../docs/glioma-parameter-register.md) is provisional. The two-tone host has a mobility boundary at x = 6 mm and no anatomical folds, tissue deformation or mass effect.

### Full-domain measurements

| Arm or date | Viable P + I (mL) | Outside gain (mL) | Edema E (index·mL) | Necrotic N (µL) | ≥ 0.20 (mL) | ≥ 0.30 (mL) |
|---|---:|---:|---:|---:|---:|---:|
| Day 0, all | 1.5450 | 0 | 3.5650 | 92.73 | 2.520 | 1.808 |
| Day 56, M1 | 2.6853 | 0.6715 | 1.7774 | 73.30 | 5.136 | 3.548 |
| Day 56, M2 | 2.8952 | 0.7590 | 1.9779 | 89.47 | 5.730 | 4.131 |
| Day 56, M3 | 2.9472 | 0.7434 | 2.0756 | 118.74 | 5.765 | 4.227 |
| Day 56, M4 | 2.8989 | 0.7548 | 1.9814 | 91.73 | 5.651 | 4.135 |

Viable and necrotic amounts integrate occupancy over voxel volume. The last two columns count whole voxels at or above the indicated P + I thresholds. E integrates a normalized fluid index and has no calibration to MRI edema volume. In M2 it fell to 1.1841 index·mL before recovering to 1.9779, 44.5% below baseline. N ranged from 82.71 to 94.18 µL and ended 3.5% below baseline. [All 228 arm/date measurements](results/evolution/daily.csv) · [Daily balances and model diagnostics](results/evolution/daily.jsonl)

![Daily four-arm trajectories and the M2 minus M4 contrast](results/evolution/trajectories.svg)

### How much did local organization matter?

For each voxel, we multiplied viable occupancy by the fraction outside the fixed day-zero ellipsoid and by voxel volume. We subtracted each arm's own day-zero total, then compared the gains in M2 and M4. The starting external amount was 0.13391 mL on the 1 mm grid. Its [projection bias](results/evolution/geometry.json) of 6.94 µL exceeds the main paired difference, which is why we use shared initial conditions and repeat on finer grids.

- **Displayed draw, seed 42.** M2 ended with slightly less total viable material than M4, yet gained **4.198 µL more outside**. The balance separates this into +4.475 µL from net transport and −0.276 µL from external division less death, rounded independently. The paired difference crossed zero on days 14, 23, 38, 41 and 50.
- **Eight paired draws, seeds 42–49.** The mean outside difference was +4.469 µL, median +3.222 µL and range −1.703 to +13.359 µL. Seven extra draws test sensitivity to randomness on the same host. They supply no evidence about variation between patients.
- **Threshold reversal.** All eight main-grid draws favored M2 at 0.20 and M4 at 0.30. At seed 42 the differences were +79 and −4 µL. The latter is only four voxels. At the same spacing, a half-day coupling interval gave +3 µL at 0.30, an eighth-day interval gave −1 µL and prescribed eighth-day replay gave a tie. Avoid ranking the models from this reversal.
- **Mechanism checks.** Removing neighbors lowered daily patch switching from 9.54% to 6.87% and the outside difference to +3.495 µL. Removing direct oxygen effects gave +5.095 µL. Removing oxygen from the patch update reversed the difference to −4.634 µL. Setting the imposed contrast to zero gave exactly zero. These are single-draw interventions.
- **Control quality.** The largest regional rate error was 1.74 × 10⁻⁸ per day. On average, the permutation changed the patch state over 40.55% of the starting lesion by volume. The correction factors ranged from 0.479 to 2.506 and triggered warnings on eight days. They reversed the nominal phenotype preference on 6,885 of 14,680,064 voxel-days. Regional matching can itself change a local preference.

[23-run comparison](results/evolution/comparisons.csv) · [Sensitivity and refinement](results/evolution/sensitivity.json) · [Compact logs and paired replay](results/evolution/profiles.zip)

## Scale and verification

The [CUDA worker](scale.py) batches four arms on the NVIDIA GB10. The full benchmark grid at 1 mm has 64³ cells per arm, 4,096 times the cell count of the 4³ reference. [Matrix-free operators](scale_ops.py) solve for oxygen with a preconditioned iterative method. O and reductions use float64. P, I, N, E and V use float32. The [daily controls](scale_controls.py) use the same physical 4 mm lattice under grid refinement.

| Measurement | Result |
|---|---|
| Main run, all four arms | 6.527 s inside the worker, including 5.037 s compute and 0.834 s output. Container startup, archive, rendering and verification are separate. |
| Steps | 224 accepted quarter-day steps, zero retries, 84.3 ms median compute per simulated day |
| Peak tensor memory | 246 MiB allocated by PyTorch on CUDA. This excludes the runtime and system memory. |
| Main solver output | 1.68 GB including replay and 228 snapshots. The Zarr v3 copy used 1.15 GB. |
| Independent archive audit | 18.19 s, 1,368 dynamic arrays, 1,410 inventoried files and a maximum recomputed oxygen residual of 9.66 × 10⁻⁸ |
| All 23 runs | Maximum relative balance residual 4.92 × 10⁻⁸ and oxygen residual below 10⁻⁷. The respective acceptance limits were 10⁻⁵ and 10⁻⁶. |

We ran both prescribed-history and fully coupled refinements with 2, 1 and 0.5 mm grids and 0.5, 0.25 and 0.125 day intervals. The [experiment list](evolution_report.py) specifies the combinations. Base replay reproduced every daily arm metric exactly. With 0.5 mm and 0.125 day together, the outside contrast was +4.081 µL with prescribed history and +4.721 µL with regenerated states. All eight base-to-fine and fine-to-joint comparisons met the [numerical criterion](../docs/glioma-solver-round-6.md) and retained their sign. The absolute tolerance alone is 10 µL, larger than the effect. Sign stability here applies to one draw.

This measures the entire synthetic benchmark. A whole MRI-sized simulation remains unprofiled. The 128³ refinement saved metrics and replay only. The previous MRI-sized browser stress test measured display performance.

[Hardware and source hashes](results/evolution/run.json) · [Worker profile](results/evolution/report.json) · [Archive audit](results/evolution/audit.json) · [Storage contract](CONTRACT.md)

## Two independent renderers

**Browser.** Chrome on an Apple M4 Pro read the original arrays offline. The [interaction checks](results/evolution/browser.json) exercised all 57 dates, comparison, clipping, opacity, saved views, invalid imports and cache eviction with no network requests or uncaught errors. The source and texture caches stayed within 96 MiB and 64 MiB respectively. The verifier compared every embedded crop to the full file and checked 324 source readings at three landmarks. Half precision is used only for display textures.

**Omniverse.** The original direct VDB texture binding was incompatible with the standalone ARM64 renderer. The [replacement MDL material](coupled_native.mdl) integrates along a 3D ray through 16-bit slice atlases derived from 343 checked OpenVDB grids. It uses resident textures to prevent stale or coarse frames. This fixes the displayed material while preserving the original numerical fields separately. It does not repair the upstream VDB texture importer.

All seven channels, including the static host, produced isolated signals. Hiding every layer or clipping before the core produced black frames. Quartering N gain reduced its blue-channel integral to 44.8% of its initial value. All 56 consecutive day pairs changed. Replaying day zero and comparing the lightweight and full stages on four dates gave zero pixel difference. **Live Kit desktop interaction remains unverified.** The native material uses paired orthographic camera and ray presets. Use the browser for unrestricted orbit.

[RTX playback](demo/Omniverse-evolution.mp4) · [Oblique capture](results/evolution/native-oblique.png) · [Control measurements](results/evolution/native-controls.json) · [Control images](results/evolution/native-controls.zip) · [Daily captures](results/evolution/native-daily.zip) · [Frame log](results/evolution/native-frames.json)

## Reproduce the results

From the repository root, use Python 3.12. The first check regenerates the comparisons and figure from the published logs and verifies the embedded example without requiring CUDA.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r synthetic_twin/requirements.txt
.venv/bin/python -m synthetic_twin.verify_evolution
```

On the Spark, use Docker with GPU access and the NVIDIA PyTorch 25.11 image. Use a fresh destination. The runner saves daily spatial arrays for the main run and metrics plus replay for the other 22. Its output includes `coupled-out/publish/evolution.zarr`, `daily.gtv`, `weekly.gtv` and `GliomaEvolution.html`.

```bash
PYTHON=.venv/bin/python bash synthetic_twin/run_evolution.sh coupled-out
```

To compare the original daily file byte-for-byte at the weekly crops, run `.venv/bin/python -m synthetic_twin.verify_evolution --daily synthetic_twin/demo/daily.gtv`. Its SHA-256 is `a1dc4fdb738fd146874137d61ee0f5299d83a6735b541ea17e31c4edaea92e39`. Results from other software or hardware builds may differ in floating-point rounding.

For the viewer and movie, move the generated publish directory to a machine with local Chrome, Node 22 and FFmpeg. Use the [native guide](coupled_native.md) for the separate OpenVDB, OpenUSD and OVRTX environments, substituting `coupled-out` for `out` in its input paths.

```bash
npm install --prefix coupled-out/test-tools playwright@1.62.1
export NODE_PATH="$PWD/coupled-out/test-tools/node_modules"
p=coupled-out/publish
node synthetic_twin/evolution_check.cjs "$p/GliomaEvolution.html" "$p/daily.gtv" "$p/browser.json"
node synthetic_twin/evolution_film.cjs "$p/GliomaEvolution.html" "$p/daily.gtv" "$p/film"
```

With Pillow installed, add `--native` to the verification command to remeasure the published captures. We also decoded all 115 shader textures and compared each voxel to the original daily M2 data after the documented display quantization. The weekly check runs by default. Providing `--daily` extends this comparison to every saved day. The full local stage archive is `Omniverse-evolution-full.zip` (223 MiB). Extract it and open `M2/M2.usda` for the hidden reference grids.

The [first checkpoint](README.md) remains available for the scripted controls and source-free fluid tests.
