# The same ten gliomas in their original brains

[Study card](https://github.com/users/andandandand/projects/20/views/1?pane=issue&itemId=363604116) · [Generated-brain experiment](README.md#crossed-anatomy-experiment) · [Anatomical assumptions](../docs/glioma-digital-twin.md#what-to-build-from-a-real-brats-case)

The unit of comparison is a lesion. Each of the ten source lesions has one observed location in its original BraTS MRI and one common experimental location across ten generated brains. The question is whether the simulated volumes and model ordering persist when we restore the observed anatomy and location.

## Inputs and assumptions

[Preparation](prepare_native.py) reads only the training partition of the [verified BraTS view](../docs/miccai-2027-cohort.md). It matches the entire cropped, three-label pattern of each synthetic placement to the original annotation after axis permutations and flips. It checks all four MRI channels against their checksums and the segmentation grid. The original annotation must survive an inverse orientation transform exactly. No translation, fitting, scaling or anatomical warping occurs in the native run. Here “original” means the released, preprocessed BraTS image space.

- **Brain geometry.** The domain is the union of nonzero signal in T1, contrast T1, T2 and FLAIR, including the lesion. It is an approximate brain mask that can include CSF. We make no claim of validated white or gray matter segmentation. Both native runs retain the same normalized precontrast T1.
- **Tissue outside the lesion.** Calibrate the [original intensity rule](prepare.py) from positive precontrast T1 outside all three labels, including exclusion of labeled edema. Scale to the 99.5th percentile and clip to [0, 1]. Map the 35th through 75th percentiles linearly to 0.03 through 0.12 mm²/day and clamp at both ends. Use the nonlesional median coefficient at missing T1 voxels within the domain. Outside the mask, the coefficient is zero.
- **Tissue obscured by the lesion.** For the primary run, reflect the diffusion proxy across the left–right center of the aligned image grid. Require positive signal outside the annotation at the reflected site. Otherwise use the median nonlesional coefficient. This simple symmetry assumption does not correct mass effect or establish healthy anatomy. For the sensitivity run, apply the same calibration to the observed T1 signal inside the lesion. The label map, starting field, tissue support, external coefficients, settings and seeds remain fixed.
- **Starting density.** Apply the original label priors and 1.25 mm Gaussian smoothing on the native grid. Verify that every value inside the annotation equals the translated reference. Record any differences where the brain mask trims the low-density tail, the day-zero volumes and the relative offset within the 4 mm automaton lattice.

## Reproduction on a DGX Spark

Use the original pilot runtime, preloaded NVIDIA image and completed crossed study. The runtime's rendering environment needs NumPy, NiBabel, SciPy, Pillow and scikit-image for the private 3D viewer. Run from the repository root. Set the three input paths to the restricted training view, pilot installation and crossed outputs. Pick a private output location with enough storage for both scenarios.

```bash
set -euo pipefail
umask 077
export BRATS_DIR=/absolute/private/path/to/training-input
export TWIN_RUNTIME=/absolute/private/path/to/pilot
export CROSS_DIR=/absolute/private/path/to/cross
job=$(mktemp -d "$HOME/private-results/native.XXXXXXXX")
mkdir "$job/glioma_twin" "$job/glioma_inverse"
cp glioma_twin/*.{py,cu,sh} glioma_twin/native_slices.html glioma_twin/native_renderer.js "$job/glioma_twin/"
cp glioma_inverse/brats_masks.py "$job/glioma_inverse/"
cd "$job"
bash glioma_twin/run_native.sh prepare
bash glioma_twin/run_native.sh native --replay
bash glioma_twin/run_native.sh observed
py="$TWIN_RUNTIME/renderenv/bin/python"
"$py" -m glioma_twin.native_stats --native out/native --synthetic "$CROSS_DIR/anatomy.csv" \
    --reference reference.sha256 --out report
"$py" -m glioma_twin.native_stats --native out/observed --synthetic "$CROSS_DIR/anatomy.csv" \
    --reference reference.sha256 --out sensitivity-report
"$py" -m glioma_twin.native_meshes out/native "$CROSS_DIR" meshes --workers 4
"$py" -m glioma_twin.native_slices out/native "$CROSS_DIR" meshes report sensitivity-report comparison.html

```

The [driver](run_native.sh) mounts the training view read-only in a network-disabled preparation container. The CUDA containers receive prepared cases only. The original solver uses 1 mm spacing, 4 mm patches, a proliferation rate of 0.025/day, contrast 0.5 and days 0, 7, 14, 28 and 56. The deterministic Fisher–Kolmogorov arm runs once. The local automaton and globally and regionally matched shuffles use eight paired draws per lesion, with seeds 42–49 and shuffle seeds 1042–1049. Equal seeds on different grids do not yield identical spatial patterns.

The [batch solver](solve_native.py) checks one optimized result against every saved array and metric of a full-grid replay when requested. Each of the twenty primary and sensitivity archives undergoes the [independent four-arm audit](check_cohort_case.py). Use a new directory for a fresh run. The script refuses to overwrite completed simulations.

## Interpretation

[Analysis](native_stats.py) checks the synthetic CSV digest and compares its 12,800 measurements to the 100 placement audits when given the reference receipt. Average draws within each placement, then all ten generated hosts for a lesion, then the ten paired differences. The 95% percentile intervals resample lesions 20,000 times with seed 2027, conditional on these hosts and draws. These are exploratory comparisons. Neither the 100 placements nor the draws are independent patients.

Day 56 uses density cutoffs 0.10, 0.20, 0.30 and 0.50. The five-time-point series uses 0.20. A reversal means that local minus regionally matched volume is strictly negative at 0.20 and strictly positive at 0.30, using integer voxel totals across draws. The opposite direction and ties have separate counts. Classifying each placement and classifying the mean of ten hosts answer different questions.

For each lesion, `native_band_ml` reports the mean volume in [0.20, 0.30) for the local and regional models and their difference. Subtract the volume at or above 0.30 from the volume at or above 0.20 to isolate this band. `native_draw_counts` classifies each of the eight paired draws separately. `native_omit_one_counts` classifies the eight seven-draw means obtained by leaving out one paired seed at a time. A reversal survives every omission if all eight means retain the expected signs.

The private comparison includes mean changes, intervals, host ranges, case tables, ordering and the tissue sensitivity analysis. The [offline 3D viewer](native_slices.html) opens with the first local draw in the native brain and the first synthetic host. Drag either brain to rotate both at the same scale. Switching cases, days or cutoffs updates both tumors. Optional axial slices appear alongside the corresponding 3D brains only after both render. Gold outlines the axial level in each 3D view. The plane passes through the largest initial native area at 0.20 and the matching level of the translated lesion. The two brains are not registered to each other.

The [surface exporter](native_meshes.py) derives an illustrative outer shell from the largest connected foreground of smoothed T1 at 0.43 and fills holes. Smoothing affects display geometry only. It checks closed triangle winding and every simulated voxel count. The [report builder](native_slices.py) verifies the matching source lesion, the full-volume measurements against both the audits and mesh metadata, and the common 1 mm offset used for surface coordinates. The [renderer](native_renderer.js) uses WebGL 2 with a software fallback. Use a current offline browser with gzip stream support.

Position, tissue estimation, brain boundaries and automaton alignment can all affect this comparison. The ten lesions were originally selected for intact placement in a generated brain. These simulations do not measure clinical growth or validate a patient forecast. Keep all derived images, logs, manifests, per-case results and reports private.

## Daily 3D playback

The [daily exporter](daily.py) replays the first paired draw with the original simulation settings on the same CUDA runtime. The two input directories contain the completed crossed study and the original-brain study. Mount them read-only and use a separate private output directory.

```sh
umask 077
python -m glioma_twin.daily "$CROSS_DIR" "$NATIVE_DIR" "$DAILY_DIR"
```

Day 0 is the initialized density field. Each of the next 56 frames follows one day of simulated growth. The replay uses the original time step, daily patch updates and random seeds. Before writing a case, the exporter checks every voxel against all four archived density fields on days 0, 7, 14, 28 and 56. A mismatch stops the export. To continue an interrupted export with unchanged inputs, use `--resume` in the same output directory.

The synthetic packets always contain all four models. By default, each original brain has a local-model packet for the paired viewer, such as `native-C01.bin`. Add `--all-native-models` to write a separate packet such as `patient-C01.bin` with all four models in the same order as the synthetic packets. The selection IDs stay the same, for example `--all-native-models --only native-C01 native-C02`. Both formats can coexist in one private output directory.

Each packet stores the masks for density at or above 0.20 and 0.30 and the corresponding voxel counts for all 57 days. On the 1 mm grid, divide each count by 1,000 for mL. Between frames, the packet records which voxels changed membership. Rendering can smooth the surface without changing the count.

These are simulated daily states from one draw. The eight-draw study summaries stay unchanged. The packets retain lesion geometry and belong with the restricted study outputs.
