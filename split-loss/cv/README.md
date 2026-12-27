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
