# Glioma growth on DGX Spark

[Project card](https://github.com/users/andandandand/projects/20/views/1?pane=issue&itemId=360749711) · [Scientific rationale](../docs/glioma-digital-twin.md) · [Run script](run_spark.sh)

This experiment asks how a local switch between migration and proliferation changes a simulated glioma. It places one **real BraTS 2023 training annotation** in a **generated T1 brain**, solves the models on the same 3D grid and renders aligned axial cutaways with [Omniverse RTX](https://github.com/NVIDIA-Omniverse/ovrtx). The brain and lesion come from different sources. The resulting composite has no patient-specific timeline or clinical interpretation.

For the complete brain with adjustable transparency, see [Complete 3D surfaces in Omniverse](#complete-3d-surfaces-in-omniverse).

## Original cutaway camera

Select `/World/Camera` in an OpenUSD viewer with a 16∶9 viewport. Inspect time codes **0, 7, 14, 28 and 56**. The scene holds each snapshot until the next sample. The simulation uses days, with seven USD time codes per second. The optional silent video holds each of the five observations for two seconds to make it easy to compare them.

The first panel shows Fisher–Kolmogorov (FK). The second shows FK with a local cellular automaton (CA), seed 42. The third and fourth show the same shuffled CA histories with rates matched globally or regionally. The camera, axial cut, orientation and scale are fixed. The lilac outline marks the whole source annotation, gold marks the day-zero model contour and turquoise marks the current model region at density ≥ 0.20. The raised surface shows only the anterior part above the slice so the contours remain visible. Volumes count all qualifying voxels in 3D. The signed difference compares the local CA with FK for two panels, the global control for three and the regional control for four. A cutoff is a display rule with no calibrated MRI interpretation.

## Reproduce on a Spark

Use the [authorized BraTS training view](../docs/miccai-2027-cohort.md#reproduce-the-checks-privately) and follow its [data-use and citation terms](https://www.synapse.org/Synapse:syn51156910/wiki/627000). The view has `train.json`, `validation.json` and `images/`. The case selector reads only training segmentations. Keep the parent archive, test data and split manifests outside the mount. All generated geometry, fields, metrics, textures, caches, captures and logs must remain private.

The tested environment used Linux ARM64, a GB10, NVIDIA driver 580.173.02, Docker with GPU access, the local `nvcr.io/nvidia/pytorch:25.11-py3` image and `uv`. Git and curl fetch the pinned generator and model weights on first use. Check the [NVIDIA skill](https://github.com/NVIDIA/skills/blob/6082b69f5fc93f713e7a5a59f6a54708e34bb82d/skills/nv-generate-mr-brain/SKILL.md), [generator](https://github.com/NVIDIA-Medtech/NV-Generate-CTMR/tree/da438fec6484cdb6f421f8c7051d954ebefff730) and [model terms](https://huggingface.co/nvidia/NV-Generate-MR-Brain) before use. FFmpeg with libx264 adds the MP4.

```bash
umask 077
export BRATS_DIR=/absolute/private/path/to/training-input
export RUN_PARENT="$HOME/private-results"
mkdir -p "$RUN_PARENT"
bash glioma_twin/run_spark.sh
```

The script prints the new private run directory. It records the image ID and source digests, verifies the wrapper and both checkpoints by SHA-256 and runs generation without access to BraTS. Only the offline preparation container mounts the training view, read-only. The solver runs in CUDA PyTorch. The renderer runs headlessly on the host in a separate Python environment. Cold shader compilation can take several minutes during OVStage attachment. Inspect `generate.log` and `rtx.log` in the run directory.

For another run on the same trusted machine, set `TWIN_RUNTIME` to the absolute path of the original run containing the dependencies, generator and renderer cache. The script creates a fresh output directory and performs generation and simulation again. Keep the runtime private too. Reuse assumes an intact environment and the same base image.

| Private output in `out/` | Contents |
|---|---|
| `generation/*.nii.gz` | Synthetic skull-stripped T1, seed 1234, 256 × 256 × 128 at 0.94 × 0.94 × 1.36 mm |
| `case.npz`, `case.qc.json` | Registered T1, support, diffusivity, translated labels, initial density and placement audit |
| `comparison.npz`, `comparison.json` | Both trajectories, eight-run hybrid mean and population SD fields, individual volume curves and paired metrics |
| `checks.json` | Independent consistency checks and day-56 sensitivity at four cutoffs |
| `omniverse/scene.usdc` and `omniverse/scene_assets/` | Portable stage and its relative textures. Copy the entire directory together. |
| `frames/day-*.png`, `comparison.mp4` | 1920 × 1080 RTX captures and the optional ten-second preview |

## Three-model comparison

The [shuffled control](https://github.com/users/andandandand/projects/20/views/1?pane=issue&itemId=360812224) asks how much the result changes when the same state histories occur elsewhere. After a successful two-model run, use its private output and the existing runtime. This step requires FFmpeg with libx264. It does not need the BraTS archive, source images or generator weights.

```bash
export REFERENCE_RUN=/absolute/private/path/to/the/two-model-run
export TWIN_RUNTIME="$REFERENCE_RUN"  # Or the original installation used by that run
bash glioma_twin/run_control.sh
```

[The runner](run_control.sh) creates a separate private job. It mounts only the prepared case as input to the offline CUDA solve. [The checker](check_control.py) compares the new inputs, deterministic FK trajectory, first local CA trajectory and eight local volume curves with the saved pair, requiring exact equality. All three simulations start from the same density. The checker also verifies bounds, exterior zeros, counts, matched rates, retained volumes and paired differences.

### What the shuffle preserves

- Each local draw (seeds 42–49) receives a distinct spatial permutation (seeds 1042–1049). [The shuffle](shuffle.py) moves 4 mm patch histories only between patches with the same number of tissue voxels. One permutation lasts all 56 days. The local CA continues to evolve against its own field. The control replays those states at their new locations and evolves a separate PDE.
- This preserves the number of migrating patches, the number of migrating tissue voxels, the full temporal histories and the tissue-wide mean proliferation rate each day. The anatomical diffusivity map stays in place. Its association with migration can change, so the control multiplies all its diffusion coefficients each day by the ratio of local to shuffled tissue sums of D. The solver checks the corrected stability bound and the actual coefficient means before advancing.
- Matching applies to the two CA scenarios, over the whole modeled brain. FK retains its original coefficients. Matching whole-brain averages does not ensure the same rates within the lesion, the same density-weighted rates or the same diffusion flux. The permutation disrupts both spatial coordination and the connection between a patch's state and the local tumor density. The experiment cannot separate those effects.

### How to read the private results

The [plot](plot_control.py) uses the mean of the eight individually thresholded volumes per stochastic arm. The Omniverse video and axial density map use only the first pair. For each of the five dates, `checks.json` includes the displayed volumes, density integrals, all three pairwise Dice scores, mean absolute density differences, symmetric differences in mL, and paired volume summaries. The final-day sensitivity table covers cutoffs 0.10, 0.20, 0.30 and 0.50 across all draws. The signed difference always uses local minus shuffled when comparing CA scenarios. Standard deviations use the population convention.

In `comparison.npz`, `daily_rates` stores local and shuffled mean D, local and shuffled mean proliferation and the diffusion correction, in that order. `baseline_region_rates` repeats the four means inside the fixed day-zero density ≥ 0.20 region. `daily_counts` holds the corresponding two migrating patch counts, two migrating voxel counts and number of patches whose state differs. The first axes index paired draw and simulation day, starting at day 1. `last_day_volume_ml` indexes draw, model (FK, local, shuffled) and cutoff. The report can independently recompute the displayed trajectories' metrics. The other seven draws retain summary arrays, so inspecting their full fields requires replay.

## Four-model comparison

The [regional experiment](https://github.com/users/andandandand/projects/20/views/1?pane=issue&itemId=360826840) tests how much closer a spatially shuffled model comes to the local CA when both models have the same daily mean diffusion and proliferation rates within each baseline region.

Keep `REFERENCE_RUN` and `TWIN_RUNTIME` as above. Set `THREE_MODEL_RUN` to the completed three-model directory that contains `out/comparison.npz` with all four sensitivity cutoffs. The runner writes a fresh private job and keeps the previous runs intact.

```bash
export THREE_MODEL_RUN=/absolute/private/path/to/the/three-model-run
bash glioma_twin/run_control.sh
```

Omit `THREE_MODEL_RUN` to run the three-model comparison again. For a case that already has the two earlier archives, the four-model solve only needs the original prepared input. The prior three-model archive serves as a reference during verification.

### Fixed regional definitions

[The matcher](regional.py) assigns each tissue voxel to one of eight groups before advancing the models. The groups cross four bands of initial normalized density with two bands of the baseline diffusion coefficient. Each row has a low-D group (D below 0.075 mm²/day) and a high-D group (D at or above 0.075 mm²/day).

| Initial density | Low-D ID | High-D ID |
|---|---:|---:|
| Below 0.02 | 1 | 2 |
| 0.02 to below 0.20 | 3 | 4 |
| 0.20 to below 0.50 | 5 | 6 |
| 0.50 and above | 7 | 8 |

ID 0 denotes the exterior. These groups can be spatially disconnected. The cutoffs are modeling choices. The generated T1 supplies a brightness-based diffusion proxy without verified tissue classification.

### How the fourth model works

Both controls use **the identical permutation** within each pair. The regional control starts with the raw shuffled rates before the whole-brain correction. For each coefficient, day and group it multiplies the shuffled values by the sum of the local CA coefficients divided by the sum of the raw shuffled coefficients. Density itself is never rescaled. The unweighted tissue-voxel means therefore agree within each group. This also matches the means over all tissue and over the fixed day-zero density ≥ 0.20 region.

The four models evolve separate density fields. Only the local CA updates its state from its own density. Both controls replay the resulting state histories. Daily corrections can change the range of coefficients and introduce jumps at group boundaries. Matching means does not guarantee identical cell-weighted exposure, diffusion fluxes or a matching evolving lesion. This is a controlled comparison of model assumptions.

### Verification and interpretation

[The independent checker](check_regional.py) compares every retained three-model array for exact equality. It reconstructs the eight groups, verifies rate means and scale factors, checks that the shuffle changed states inside the starting lesion in each draw and verifies field bounds and containment. The solver stores the actual coefficient means and the number of tissue voxels with a different binary state per group, day and draw. Full daily coefficient maps are not retained.

The private `checks.json` includes the mean and population SD across eight paired draws and differences with the local CA at each observation. The final-day sensitivity table uses the same four cutoffs across all arms. The six pairwise Dice scores compare **the displayed first draw** at each cutoff. The report also includes density integrals, mean absolute differences and symmetric differences for that draw. [The plot](plot_regional.py) separates mean volume curves from the single-draw axial difference map.

For stability, the regional solver may subdivide a diffusion update if its largest corrected diffusivity exceeds the shared explicit stability bound. The array `regional_subcycles` records this for every draw and day. Proliferation and CA update times stay fixed. For a time-step sensitivity run, repeat the CUDA invocation in [run_control.sh](run_control.sh) with `--regional --time-refinement 2` and a separate output path. This halves the nominal PDE time step for all four arms. Retain the same seeds and daily CA cadence. Compare paired changes against the original results, since the refined arrays should differ from the original three-model reference.

## Ten-case comparison

The [cohort experiment](https://github.com/users/andandandand/projects/20/views/1?pane=issue&itemId=361263107) tests the day-56 volume ordering at cutoffs 0.20 and 0.30. It reuses the original pilot installation and generated T1. Run on the Spark with the same restricted training view and pass the run directory printed by the solver to the renderer.

```bash
umask 077
export TWIN_RUNTIME=/absolute/private/path/to/pilot
export BRATS_DIR=/absolute/private/path/to/training-input
export RUN_PARENT="$HOME/private-results"
mkdir -p "$RUN_PARENT"
bash glioma_twin/run_cohort.sh
bash glioma_twin/render_cohort.sh /absolute/path/to/printed/run
```

The [selector](prepare_cohort.py) reproduces the first eligible training annotation in the original order (seed 2027), verifies that it matches the pilot, excludes it and keeps the next ten distinct eligible lesions. The training manifest enforces unique subjects. The selector checks cropped label geometry for duplicates independently of position. The original size, connectedness, three-label and full containment rules still apply. Placement, extent and label composition can all vary.

The [CUDA runner](run_cohort.sh) uses the four-model configuration above with the same local and permutation seed ranges for every case. Only the offline preparation container sees the read-only training view. Each case has a deterministic FK run and eight paired draws for each of the other three arms. The [case audit](check_cohort_case.py) verifies inputs, rate matching, state changes, the first draw's fields, volume series, endpoint tables and the JSON summary.

For each case, subtract regional-control volume from local CA volume at day 56. Average the eight paired differences. The pilot pattern requires a strictly negative mean at 0.20 and a strictly positive mean at 0.30. The [analysis](cohort_stats.py) uses integer voxel counts and classifies ties, unchanged signs and reverse-direction changes separately.

* `out/cohort.csv` contains day-56 volumes by case, local seed, cutoff and model. FK values repeat for pairing. `out/cohort.json` reports equal-weight case means, between-case sample SDs and percentile intervals from 20,000 paired whole-case bootstrap samples (seed 2027). Intervals condition on the chosen seeds and host brain.
* `band_delta_ml` subtracts the difference at 0.30 from that at 0.20 to measure local minus regional volume within [0.20, 0.30). `omit_one_seed` classifies the eight means after dropping one pair at a time for a lesion. `omit_one_case` classifies ten leave-one-case-out cohort means.
* Each `out/C*/checks.json` contains six pairwise comparisons for the displayed draw, paired endpoint measurements at four cutoffs and the rate audit. `comparison.mp4` uses 0.20 and `threshold-030.mp4` uses 0.30. Both 100-second movies follow the same case order, showing the first draw only.
* Open `out/cohort.usda` in Omniverse. Select `/World/Camera`, then use the `case` and `threshold` variant sets on `/World` to switch among C01–C10 and low020/high030. To relocate the stage, retain the master and all ten `C*/omniverse/` directories together. The [master exporter](cohort_scene.py) checks asset paths and snapshot visibility for all 20 selections. The [renderer](render_cohort.sh) keeps the camera and slice fixed between cutoffs within a case.

Keep all movies, USD assets, tables and slides in private storage. Case codes only indicate selection order.

For an exploratory time-step check, run `bash glioma_twin/refine_cohort.sh /absolute/path/to/printed/run` once. The script selects cases where the absolute mean local minus regional difference is at most 0.05 mL at either 0.20 or 0.30. This tolerance flags results near zero for numerical inspection. It has no clinical meaning. The script repeats all four arms with four nominal PDE steps per day, keeps daily CA updates and seeds fixed and writes verified results under `fine/`. Report these separately. The original estimates from all ten cases define the primary comparison.

## Crossed anatomy experiment

The [anatomy study](https://github.com/users/andandandand/projects/20/views/1?pane=issue&itemId=361380049) holds each lesion's geometry, initial density and grid position fixed across ten synthetic brains. Run from the repository root on the Spark with the private pilot installation, the ten-case run above, the cached NVIDIA image and FFmpeg. Use an empty, private output location with enough space for the prepared cases, field archives and OpenUSD assets.

```bash
umask 077
export TWIN_RUNTIME=/absolute/private/path/to/pilot
export COHORT_RUN=/absolute/private/path/to/ten-case-run
export RUN_PARENT="$HOME/private-results"
mkdir -p "$RUN_PARENT"
bash glioma_twin/run_anatomy.sh
```

The [driver](run_anatomy.sh) copies source into a fresh private directory and records hashes. The generator verifies the original code and weights. B01 reuses the original synthetic T1 (seed 1234). B02–B10 use seeds 1235–1243. The only required BraTS-derived inputs are the previous ten prepared cases. The generator receives no BraTS mount.

1. [Preparation](prepare_anatomy.py) translates each full label map and every nonzero sample of its starting density into the intersection of all ten tissue masks. It minimizes translation length in 4 mm increments to preserve the original CA lattice phase. There is no scaling, rotation, cropping or new smoothing. Each solve uses its host's full support and T1-derived diffusion map. The original host is rerun at the common position. A change from the earlier experiment on B01 can therefore reflect position.
2. The [solver](solve_anatomy.py) runs deterministic FK once and the other three arms for eight paired draws in each of 100 cells. The [CUDA kernel](tissue.cu) omits exterior voxels, uses no-flux neighbors and retains dense CA pooling. The driver checks the first three results against full-grid references, comparing every field, dtype and summary. For a fresh dense-only run, use `bash glioma_twin/solve_hosts.sh --full-grid` after preparation. In an existing job, solved cells are skipped unless requested with `--replay N`. To verify the first N completed cells with the original solver, combine `--full-grid --replay N`.
3. [Postprocessing](post_anatomy.py) audits each case independently. Inspect `checks.json` for regional and global matching errors, changed states and any extra diffusion substeps needed for numerical stability. The shuffled layout can vary with host tissue occupancy even at equal permutation seeds. Regional matching uses four baseline density bands, including the 0.20 boundary, split by baseline diffusivity. These choices constrain interpretation.
4. [Analysis](anatomy_stats.py) writes `cross/anatomy.csv` with 12,800 day-56 volume entries, including repeated deterministic FK for alignment, and `cross/anatomy.json` with cell, host, lesion and pooled results. The primary reversal uses the sign of the eight-draw mean local minus regional volume at 0.20 and 0.30. A zero is a tie. A stable switch requires a lesion to retain a reversal on at least one brain and its absence on another after any one draw is dropped from each cell.
5. In Omniverse open `cross/anatomy.usda` and select `/World/Camera`. On `/World` change the `brain`, `case` and `cutoff` variants. The master validates all 200 selections over days 0, 7, 14, 28 and 56. Relocate it together with all `B*/C*/omniverse/` folders. The [RTX renderer](anatomy_render.py) displays the first paired draw. The [media exporter](anatomy_media.py) checks view captions, writes both endpoint images per cell and encodes both time courses for C01 on every host.

The crossed bootstrap resamples whole brain and lesion labels independently, preserving all paired draws within cells. Intervals describe sensitivity to the selected levels. Permuting brain labels within lesions tests a common host effect on signed differences, with Holm correction across the four cutoffs. The two exploratory binary tests evaluate alignment of counts across lesions and agreement across seeds for a given lesion and host. The latter permutes entire brain rows independently per draw to retain the dependence among lesions. Neither test establishes a causal effect of anatomy. The lesion-by-brain remainder includes finite-seed variation. The reference anatomy was used during selection, so the analysis also reports a B02–B10 subset. All outputs, including geometry, media and measurements, remain private.

### Complete 3D surfaces in Omniverse

The [mesh extractor](volume_meshes.py) and [OpenUSD exporter](volume_usd.py) turn the first paired run into complete 3D surfaces. Set `JOB` to the private study directory that contains `cross/`. Use an environment with NumPy, SciPy, scikit-image and the OpenUSD Python bindings (`pxr`). Choose a new mesh directory for each extraction. Keep the packets, renders and stages private because they retain the source lesion geometry.

```bash
umask 077
python glioma_twin/volume_meshes.py "$JOB/cross" "$JOB/volume-meshes" --workers 4
python glioma_twin/volume_usd.py "$JOB/volume-meshes" "$JOB/glioma-grid.usdc"
python glioma_twin/volume_usd.py "$JOB/volume-meshes" "$JOB/glioma-playback.usdc" --cases C01 --playback
```

Open a stage and select `/World/Camera`. On `/World`, choose `brain`, `lesion`, `model` and `cutoff`. Rotate the view to see where the tumor lies. Change `brainOpacity` from `glass18` to `faint08`, `strong35`, `solid` or `hidden`. Toggle `brats` (source annotation), `dayZero` (thresholded initial condition) and `tumor` (current model surface) independently.

The grid shows day 56 for every pairing. Playback holds the observed surfaces at days 0, 7, 14, 28 and 56 for C01 on every brain. To include every lesion in playback, add `--playback` to extraction and omit `--cases C01` from the last command. For a small first test, pass `--brains B01 --cases C01` to both extraction and export.

The translucent shell approximates the outer surface of a generated T1 image. The extractor thresholds the smoothed image at 0.43, keeps the largest connected component and fills holes. This display geometry has no clinical segmentation validation. The exporter checks endpoint volumes by counting qualifying voxels in the original density grids before smoothing or quantizing the display meshes.

### Compare the two models voxel by voxel

The study combines two sources. [NV-Generate-MR-Brain](https://huggingface.co/nvidia/NV-Generate-MR-Brain) generated the synthetic T1 volumes. Patient MRI annotations in the [BraTS 2023 Adult Glioma training set](https://www.synapse.org/Synapse:syn51156910) supplied lesion shapes and tissue labels. The model assigned the starting densities. Each of the ten lesions occupied a fixed location across the ten synthetic brains. These 100 placements reuse the ten lesions.

Use [voxel_overlap.py](voxel_overlap.py) to compare the local and regional models on day 56 of the first paired run. Run this with NumPy in an authorized private study directory. The output preserves lesion geometry and must stay private.

```bash
umask 077
python glioma_twin/voxel_overlap.py "$JOB/cross/B01/C01" > "$JOB/overlap.json"
```

At each cutoff, 0.20 and 0.30, a model counts the full 1 mm³ voxel if its normalized density meets or exceeds the cutoff. The extractor sets bit 0 for local and bit 1 for regional. Labels 1, 2 and 3 mean local only, regional only and both. It omits voxels below the cutoff in both models. It verifies the complete mask after decoding, each model’s volume and the number of voxels where the models disagree.

For each cutoff, subtract the regional-only count from the local-only count. Shared voxels cancel. Divide the difference by 1,000 for mL. A negative difference at 0.20 followed by a positive one at 0.30 shows a reversal for this pair of simulations. The study-wide count instead uses the paired means over eight runs per placement.

Add `--sweep` to export the voxel changes for an interactive cutoff from 0.20 through 0.30 in steps of 0.000001. Start with the voxels counted by either model at 0.20, in ZYX scan order with X varying fastest. Each entry in `events` is a pair `[tick, code]`. The tick gives the first cutoff in millionths that excludes this voxel from one model. The exporter compares float32 densities and cutoffs, so equality still counts. The zero-based voxel index is `code // 2`. Even codes refer to the local model and odd codes to the regional model.

As the cutoff rises, clear the indicated model bit for every event up to and including the selected tick. Restore those bits when moving down. Apply events at a shared tick together before comparing totals. Keep the event list private with the voxel maps.

Use `--inspect-final-switch` alone or with `--sweep` to locate the last change of leader on this grid.

```bash
umask 077
python glioma_twin/voxel_overlap.py "$JOB/cross/B01/C01" --inspect-final-switch > "$JOB/switch.json"
```

The exporter skips ties when comparing leaders. If the lead never changes, `final_switch` is null. Otherwise, `previous_lead_tick` is the last tick the old leader was ahead and `switch_tick` is the first tick the new leader takes over. The intervening `last_tie_tick` is null for a direct switch. All ticks are in millionths.

The exporter compares the original density grids at `switch_tick - 1` and `switch_tick`. The `changes` list contains each affected voxel once, with its zero-based `xyz` grid coordinates, `local_density`, `regional_density`, and `before` and `after` labels. Label 0 means neither model counts the voxel. A one-voxel difference in totals can involve several changes, so inspect the whole list before attributing the reversal to one voxel.

## Model choices and controls

1. [Preparation](prepare.py) resamples the generated intensity volume to a 1 mm RAS grid. The seeded search takes the first fitting, connected 12–55 mL training annotation with all three labels. It checks the source digest, reorients axes and uses a whole-voxel translation with exact containment. No lesion scaling, clipping or MRI intensity transplantation occurs. Placement follows the approximate relative site and does not establish anatomical correspondence. This selects for moderate, contiguous lesions.
2. Both arms use the same illustrative normalized density. Initial values for necrotic, edematous and enhancing labels are 0.025, 0.18 and 0.80. A 1.25 mm Gaussian smooths interfaces before resetting necrosis and masking exterior voxels. The background anatomy remains fixed. Brightness supplies a scalar diffusion proxy between 0.03 and 0.12 mm²/day. The support includes some fluid spaces. It lacks validated tissue classes, tract directions and mass effect.
3. [The solver](growth.py) advances $\partial_t c = \nabla\cdot(D\nabla c) + \rho c(1-c)$, with baseline $\rho=0.025$ per day. Equal and opposite face fluxes use harmonic means and zero flux through the outer mask. Both arms share the same stability bound, two explicit diffusion substeps per day in this configuration and an exact logistic reaction per substep.
4. The CA updates 4 mm cubic patches synchronously once a day. Occupancy, the six face neighbors and seeded randomness drive switching. Migration multiplies $D$ by 1.5 and $\rho$ by 0.5. Proliferation reverses the factors. Only the PDE moves and grows density. Each patch represents a local regime shared by many cells. The ensemble uses seeds 42–49 and retains the first trajectory plus online summaries.

The Spark run was replayed from generation with the same seeds. The saved comparison arrays matched byte for byte. Setting `--contrast 0 --ensemble 1` on [growth.py](growth.py) also reproduced the baseline exactly on CUDA at every saved time. [The independent checker](verify.py) verifies the inputs, day-zero equality, field bounds, exterior zeros, volume, integral, Dice and mean absolute error. It recomputes ensemble volume statistics from the saved curves. It cannot reconstruct discarded voxel trajectories.

**A larger simulated region cannot establish better prediction.** A predictive comparison would need unseen, dated follow-up images. The eight seeds quantify only simulation variability on one composite. The paired Dice compares simulations. No follow-up ground truth was used.

## Test without BraTS or a GPU

From the repository root, use a Python environment with NumPy, SciPy, NiBabel, PyTorch, scikit-image, Pillow, Matplotlib, usd-core and pytest.

```bash
python -m pytest -q glioma_twin
```

The synthetic tests cover placement and orientation, diffusion conservation, analytic reaction, blocked flux, reproducibility, zero contrast, archive tampering, camera geometry, time samples, relative texture paths and invalid frames. CPU-only runs skip the CUDA parity test. The Spark script runs the solver tests in the NVIDIA container and scene and audit tests in the host environment. OpenUSD export and RTX capture use separate processes to isolate USD libraries.
