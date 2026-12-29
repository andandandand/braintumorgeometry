# A private BraTS placement in a generated brain

**29 December 2026** · [Empty offline viewer](demo/PlacementViewer.html) · [Native controls](placement_native.md) · [Numerical benchmark](EVOLUTION.md) · [Kanban](https://github.com/users/andandandand/projects/20/views/1)

The DGX Spark ran the six-field model on a real glioma annotation placed in a generated, skull-stripped T1. The input contributes the baseline geometry of the enhancing region, central core and peritumoral abnormality. The generated brain provides anatomy and the tissue boundary. Subsequent changes come from the model. There is no observed follow-up scan, outcome calibration or treatment simulation.

The [public example](EVOLUTION.md) uses a geometric phantom. The public file picker contains no case or embedded voxel data. The research archive, videos, measurements, images, scene, positions and private report stay on the authorized host.

## Open the private study

Open `index.html` in the owner-only result folder for both movies and the quantitative comparison. The four charts share the same 0–56 day interval. The paired table shows what happens to the ranking when the cutoff changes.

| Goal | Local file and controls |
|---|---|
| Start immediately | Open `Weekly.html` to explore nine saved dates and all 57 daily measurements. |
| Inspect every day | Open `PlacementViewer.html`, choose **Open bundle**, then select `daily.gtv`. Choose **Brain context**, **Cutaway**, **Tumor P + I**, **Edema** or **Necrosis**. Scrub or play, drag to orbit and use the layer controls to change opacity. |
| Compare models | Choose **Compare** for M2 and M4. Inspect the signed difference with the same physical pin and appearance settings. The annotation remains fixed at day zero. |
| Inspect the native volume | Extract `Omniverse.zip`, open `Stage/Placement.usda` in Path Tracing mode and use `/World/Camera`. The [native guide](placement_native.md) describes the Core cut, view presets, tints and opacity. |
| Review the measurements | Read `audit/daily.csv`, `paired.csv`, `summary.json` and the run logs in `main` and `draw-*`. Oxygen and all burden measurements come from source arrays before display quantization. |

## What was verified

- **Placement.** The offline preparation repeated the original seeded training-input selection and rigid placement in the same NV-Generate-MR-Brain T1. The rebuilt brain, mask, diffusion proxy, viability field, three labels, spacing and quality-control sidecar matched exactly. The crop preserved every tissue voxel. The reader retained the RAS transform and applied no second translation. A separate check compared the original four scalar arms and five recorded dates with that host.
- **Physics.** We replaced the rectangular phantom boundary with a six-face tissue graph. Missing faces have zero flux. The solver uses exact local transfers, conservative exclusion transport, implicit fluid diffusion and clearance, and an iterative steady oxygen solve. In an independent CPU calculation, we rebuilt the stencil in dense image coordinates, checked each saved field, tested the two mass balances and verified zero signal outside tissue. The acceptance limits are 10⁻⁶ for oxygen and 10⁻⁵ for the balances.
- **Archive.** We saved all six fields for all four arms from day 0 to day 56. All 228 snapshots and 1,368 dynamic arrays passed readback. The Zarr 3 archive stores each date as a separate chunk over active tissue in C-order ZYX. Fill a zero array with `dense[mask] = store[arm][field][day]` to reconstruct a volume. The archive retains the origin, spacing, mask and static layers. The external inventory detects missing, added or altered files.
- **Browser.** Chromium on the Spark completed both the embedded and local-file checks offline, including direct probe comparisons, clipping, signed differences, cache eviction and rejection of a mismatched saved view. The test used SwiftShader. It establishes functionality and gives no hardware frame-rate guarantee. All 792 weekly and daily field blocks matched the scientific archive.
- **Omniverse.** OVRTX on the Spark rendered the 57 dates with the whole brain and with a cut through the core. Tests exercised seven independent layer gains, opacity, clipping, replay and an oblique view. Two initially stalled captures were rerendered after extra texture warm-up. Both bracketing dates reproduced exactly. The original snapshots were unchanged. All 115 native textures matched their sources at the fixed 16-bit display scale. It requires the five paired camera and ray presets. Live Kit desktop interaction remains unverified.

## How to interpret the experiment

We kept the pilot's stored smoothed viable occupancy, including its tail. The [v1 register](../docs/glioma-parameter-register.md) initializes the P/I split, N, E and V by label. The solver computes O. The original T1 intensity proxy, split at 0.075 mm²/day, selects the two illustrative I mobilities of 0.05 and 0.15 mm²/day. These classes are proxies for tissue differences. They do not measure directional transport along white matter. P divides, I moves, death adds to N, and clearance releases capacity. E is a normalized fluid index and has no direct conversion to MRI edema volume.

M1 is deterministic. A local automaton biases the P-to-I and I-to-P transition rates in M2. A fixed permutation moves entire histories among 4 mm patches containing equal volumes of tissue in M3. M4 uses the same permutation and matches both mean rates inside each of eight baseline mobility and viable-density groups. Matching precedes direct oxygen feedback. We used one initialization and eight paired draws, seeds 42–49. The first draw retains full volumes. The others save daily measurements, configuration, permutation, patch history and replay inputs. The design has one deterministic trajectory and 24 stochastic trajectories. The 57 dates are repeated observations of each trajectory.

The primary contrast is the M2 minus M4 difference in change in viable burden outside the fixed day-zero annotation. We also compare two threshold volumes. The historical [scalar experiment](../glioma_twin/README.md) matched proliferation and diffusion and answers a different question. A result on one composite cannot establish a cohort effect or a prognosis. The tissue support and lesion annotation remain fixed. The study has no brain deformation, patient-specific perfusion, treatment or clinical validation. The separate phantom refinement study does not establish convergence for this geometry.

## Reproduce in a private environment

Use the original generated T1 and locked training-input view on the approved host. Reconstruct the placement separately with [the preparation script](../glioma_twin/prepare.py) in its original isolated environment. The two independent NPZ inputs each require the corresponding `.qc.json` sidecar. Choose fresh output and scratch directories outside the source checkout. The main snapshots require about 25 GiB of scratch space before compression. Budget at least 12 GiB of additional disk space for the lossless archive, viewer bundles and final outputs, plus separate rendering scratch space. Check available space before starting. Run from the repository root with the preloaded NVIDIA PyTorch 25.11 image, Python 3.12 and [host dependencies](requirements.txt).

```bash
umask 077
PYTHON="$HOST_PY" bash synthetic_twin/run_placement.sh "$PILOT" "$REPLAY" "$DEST" "$SCRATCH"
"$HOST_PY" -m synthetic_twin.placement_verify "$DEST" --pilot "$PILOT" --legacy "$SCALAR"
```

The [runner](run_placement.sh) uses a network-disabled CUDA container, with the verified input mounted read-only. The [registration check](placement_input.py), [masked solver](placement_ops.py), [patch logic](placement_controls.py), [worker](placement_run.py), [independent audit](placement_audit.py) and [browser exporter](placement_bundle.py) can also be run separately. Set `SCALAR` to the original four-arm comparison NPZ, or omit both optional flags to skip that separate cross-check.

Use a local installation of Playwright with Node, Chromium and FFmpeg. Set `CHROME_EXECUTABLE` for a non-default Chromium executable. Both scripts keep the browser context offline. The film draws the stored M2 fields at fixed scale, with no interpolation between simulated days.

```bash
node synthetic_twin/placement_check.cjs "$DEST/Weekly.html" - "$DEST/embedded"
node synthetic_twin/placement_check.cjs "$DEST/PlacementViewer.html" "$DEST/daily.gtv" "$DEST/browser"
node synthetic_twin/placement_film.cjs "$DEST/PlacementViewer.html" "$DEST/daily.gtv" "$DEST/film"
```

Use a Linux USD environment for `USD_PY` and the isolated OVRTX/OVStage environment for `RTX_PY`. The native worker requires libseccomp and denies Internet sockets. Keep the rendering cache private. The images, shader, stage and calibration checks are packaged together.

```bash
stage="$SCRATCH/Stage"
proof="$SCRATCH/Evidence"
export XDG_CACHE_HOME="$SCRATCH/renderer-cache"
"$USD_PY" -m synthetic_twin.placement_native build "$stage" --initial "$DEST/initial.npz" --snapshots "$SCRATCH/main/M2"
"$USD_PY" -m synthetic_twin.placement_native check "$stage"
for mode in Controls Placement Core Oblique; do
  "$RTX_PY" -m synthetic_twin.placement_native render "$stage" --mode "$mode" --output "$proof"
done
"$USD_PY" -m synthetic_twin.placement_native audit "$stage" --output "$proof"
"$USD_PY" -m synthetic_twin.placement_native movie "$stage" --output "$proof"
"$USD_PY" -m synthetic_twin.placement_native package "$stage" --output "$proof" --archive "$DEST/Omniverse.zip"
cp "$proof/placement.mp4" "$DEST/placement.mp4"
"$HOST_PY" -m synthetic_twin.placement_verify "$DEST" --native-only
"$HOST_PY" -m synthetic_twin.placement_report "$DEST"
```

The [report generator](placement_report.py) checks for missing or duplicate seeds, mismatched model settings, altered initial conditions and failed balances. It writes the results into the private folder. Keep the entire folder, including screenshots and saved views, out of Git and public web hosting.
