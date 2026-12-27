# Five-fold 3D U-Net pilot on BraTS 2023 GLI

This exploratory experiment uses the 20 development subjects from the [mask perturbation study](../brats/README.md). Each subject receives one out-of-fold whole-tumor prediction from each of four losses. These subjects have already informed development. They remain excluded from the [independent study](../../docs/superpowers/plans/2026-12-27-miccai-2027.md).

## Paired design

All arms use the average of foreground soft Dice loss and binary cross-entropy with logits. This is the binary version of Dice + CE.

| Arm | Addition to the shared region loss |
|---|---|
| `base` | None |
| `global` | Equal weights on the soft count and the mean of moments of orders 2 and 3. Compare log descriptors with a unit Huber transition. |
| `aligned` | Mean multiscale L1 difference between corresponding boxes of normalized surface area. |
| `split` | The [unified local split energy](../README.md) comparing how each parent distributes its surface mass among its eight children. |

The three additions use the same gradient-based surface field and five non-root cell sizes of 64, 32, 16, 8 and 4 mm per side. Global counts use a saturation scale of half the squared cell side. An absent interface contributes zero auxiliary loss. The region term remains active. Box sums use float64. This pilot omits the separate boundary and size arm planned for the larger study.

- **Inputs.** Validate all 100 file hashes, unique subjects, finite data, image grids and affines. For each of T1, contrast-enhanced T1, T2 and FLAIR, z-score nonzero values within that scan and clip to ±5. Preserve zero background. Pad odd sides at the high end. Average MRI over 2³ blocks and sample the positive-label union at the higher central index of each block. Cache images in float16.
- **Folds.** Permute the private manifest order with NumPy seed 2027. Hold out successive groups of four. The training stream can select only the other 16 subjects. Each step samples two different subjects, one foreground-centered and one centered at a nonzero normalized FLAIR voxel. Clip the crop origin to fit. Apply independent flips and axial quarter turns. Step seeds reproduce all selections across arms.
- **Network.** A four-stage 3D U-Net with 16, 32, 64 and 128 channels, double 3³ convolutions, GroupNorm, SiLU, max pooling, transposed convolutions and skip concatenation. The pilot uses 64³ patches at 2 mm isotropic spacing. One sigmoid output covers all tumor subregions together.
- **Optimization.** Each fold uses one seed from 17 through 21. AdamW starts at 0.002 with weight decay 0.00001 and cosine decay to 0.0001 over 512 steps, including the first 64 shared region-only updates. Clip gradient norm to 5. Use BF16 autocast for the network. Reload the same model and AdamW state for each branch. On 32 separate training minibatches after warm-up, set each auxiliary weight to 0.1 times the median region logit-gradient norm divided by that auxiliary's median norm. Ramp to this weight over 48 updates. Use the final checkpoint with no selection on held-out scores.
- **Inference.** Cover the entire 2 mm image with 64³ windows at stride 32 and include the last valid start on each axis. Average overlapping probabilities uniformly, interpolate trilinearly back to 1 mm, remove padding and threshold at 0.5. No reference labels enter inference. Keep every predicted component.
- **Scoring.** Average patients equally. Report Dice, surface Dice at 2 mm, HD95, average symmetric surface distance and absolute percentage volume error. Distances use boundary voxel centers. HD95 is the maximum of the two directional percentiles. ASSD pools both directions. Surface Dice approximates area by counting exposed voxel faces. Empty predictions score zero on both Dice measures and 100% volume error. Report undefined distances and denominators separately.

The comparison uses paired case differences, including direct unified-versus-aligned and unified-versus-global contrasts. The 10,000 case-bootstrap replicates give descriptive percentile intervals conditional on these fits. Overlapping training sets, seed variation and retraining uncertainty limit inference. These results cannot establish clinical performance or the best loss for a new cohort.

## Reproduce privately on the Spark

From `split-loss/`, use a fresh, access-restricted output directory outside version control. Set `BRATS_DIR` to the GLI directory containing the private manifest and NIfTIs, `STUDY_OUT` to the output path, `ML` to the host MLflow Python interpreter and `MLFLOW_TRACKING_URI` to the private service. The network-isolated Docker launcher uses the installed NVIDIA PyTorch 25.11 image and mounts NiBabel from a uv environment. The host tracker reads aggregate events. Keep the inputs and results private.

```bash
set -euo pipefail
umask 077
mkdir -p "$STUDY_OUT"
bash cv/launch.sh -m pytest -q -p no:cacheprovider cv
bash cv/launch.sh -m cv.data
"$ML" -B cv/mlflow_run.py init "$STUDY_OUT"
"$ML" -B cv/track.py "$STUDY_OUT" --follow > "$STUDY_OUT/track.log" 2>&1 &
tracker=$!
bash cv/launch.sh -m cv.train > "$STUDY_OUT/train.log" 2>&1
wait "$tracker"
bash cv/launch.sh -m cv.report
bash cv/launch.sh -m cv.curves
bash cv/launch.sh -m cv.audit
"$ML" -B cv/mlflow_run.py finish "$STUDY_OUT" --revision "$(git rev-parse HEAD)"
```

The tracker can replay a completed log without `--follow`. It persists a cursor and child run IDs across restarts. Every 16 updates it records the mean losses, pre-clipping gradient norm, empty-target fraction, ending learning rate and auxiliary weight. Per-arm training time excludes shared warm-up, calibration and scoring. Timings include sampling and optimization. Peak memory is the PyTorch allocation including cached inputs.

The private output retains the preprocessing audit, cache, shared warm-up states, 20 final checkpoints, training logs, 80 binary masks and paired score records. The replay audit checks finite weights and probabilities, exact thresholded masks, scores, fold membership and logs. Only the aggregate summary, comparison chart, training chart, compute summary and verification counts go to the MLflow parent as artifacts. The 20 children carry fold-level metrics and training traces. No case IDs, model weights, MRI data or masks belong in this public repository.

## Inspect wins and failures

After verification, run the following from `split-loss/` with the same environment. These commands reuse the three requested sets of held-out, thresholded masks without retraining. The scripts recheck fold membership, all original scores, both directions of HD95, the detached volume and the exact Dice decomposition.

```bash
umask 077
bash cv/launch.sh -m cv.cases
bash cv/launch.sh -m cv.plate
bash cv/launch.sh -m cv.build_cases
"$ML" -B cv/log_cases.py "$STUDY_OUT" --revision "$(git rev-parse HEAD)"
```

Open `cases/geometry-atlas.html` in the private output directory. It contains selected 2D sections, projections and local aliases, with no external requests. The static `cases/examples.png` highlights four illustrative extremes chosen after viewing the results. Keep both files and `cases/analysis.json` private. Only `cases/aggregate.json` is uploaded as an artifact in a separate MLflow analysis run referencing the training parent.

- **Case grouping.** The sign of the paired Dice change assigns cases to joint wins, joint losses or mixed results. A tie is separate. The atlas sorts within each group by the average of both changes. Selecting disagreement maximizes the area where at least one of the three predictions differs. The distant view maximizes the union of false positives more than 5 mm from reference tissue. If there are none it falls back to disagreement. The largest reference section and the 8 mm slab with the largest summed spread of split contributions are also available. Inspect ±3 adjacent axial slices. The depth projection shows silhouettes and can conceal mismatches along the viewing axis.
- **Error sources.** Use 26-connectivity in 3D. A detached prediction shares no voxel with the reference. All other false positives are attached. For each comparison, hold reference volume fixed and substitute attached extra volume, detached extra volume and missed volume in the Dice formula. Average the marginal score changes across all six substitution orders. The resulting three contributions sum to the exact Dice difference in percentage points. This is arithmetic attribution. The ground-truth-assisted removal of detached components is an error diagnostic only.
- **Local shape.** At each boundary voxel, measure the fraction of voxels inside the mask in a closed Euclidean ball of radius 4 or 8 mm. Compare with the fraction at the nearest opposing boundary voxel using the first array index to resolve ties. Average absolute differences weighted by exposed faces, then average the two directions and both radii. This voxel proxy can miss displacement and differs from the proposed mesh endpoint.
- **Split maps.** Zero-pad the 1 mm masks into a 256³ field starting at (48, 8, 8) in z, y, x order. Normalize surface mass across this field and use the five transitions from 128→64 through 8→4 mm. Repeat with offsets (2, −3, 5) and (−3, 4, −2) mm. The atlas shows the finest parent contributions for the first origin, using a square-root color scale shared within a case. Heat reflects a post hoc discrepancy on hard masks. Training used soft probabilities on 2 mm patches. Heat does not measure gradients or establish a training mechanism.

The four static views illustrate the largest minimum Dice gain among joint wins with less missed tissue and under 0.05 mL detached volume per method, the joint win with the most detached volume in the unified output, the joint loss with the largest Dice fall versus baseline, and the joint loss with the largest minimum HD95 increase. This is a retrospective case study. The selections and thresholds are descriptive.
