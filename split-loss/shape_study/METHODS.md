# How we compared three ways to supervise tumor surfaces

This experiment extends the [native 1 mm boundary study](../boundary/README.md) using the same 20 BraTS 2023 adult glioma development cases. Each reference combines all positive labels into one whole-tumor mask. The [comparison plan](../../docs/superpowers/plans/2026-12-29-surface-comparison.md) specifies the common training procedure and the main measurements.

## Matched training

We trained a fresh 3D U-Net for each of three losses in every fold. A fixed permutation with seed 2027 divides the 20 patients into five groups. Each group serves as the four held-out patients once. Every model sees four MRI sequences at 1 mm spacing. No part of the locked cohort is mounted.

- **Inputs.** The loader verifies all 100 source files against the development manifest. The model sees only the standardized MRI. The label and its signed distance map share the same crop and augmentation. The signed distance uses the full reference scan before cropping.
- **Shared objective.** Add soft Dice loss to the mean of $(p-y)\,\mathrm{clip}(d/20,-1,1)$, where $p$ is the foreground probability, $y$ the binary reference and $d$ the signed distance in mm, positive outside. An empty target crop skips distance supervision. Dice stays active.
- **Within each fold.** Start once with the shared objective for 64 updates. Reload those weights and AdamW state for each method. On 32 separate training batches, set each auxiliary coefficient to 0.1 times the ratio of the median baseline logit-gradient norm to the median auxiliary norm. Ramp it linearly over the next 48 updates. This matches the initial gradient scale. The models then follow their own optimization paths.
- **Budget.** Use seeds 17 through 21 in fold order. Each of 512 updates uses two 64³ crops from different training patients, one tumor-centered and one brain-centered. Match augmentation, sampling, cosine learning-rate schedule and clipping at norm 5. Use BF16 for the network, FP32 for the loss fields and FP64 for area reductions. Use the final checkpoint with no selection on evaluation scores.
- **Prediction.** Average sliding-window probabilities at native resolution. Apply a threshold of 0.5 and retain every component. Reconstruct the entire volume before scoring. Replay every final checkpoint using the four-worker MRI preprocessing path with labels disabled.

## The three terms

**Local surface splits.** The [original split implementation](../README.md#definition-and-implementation-choices) estimates a surface density from the physical gradient of each field. It normalizes by that field's total area and compares how each corresponding parent distributes surface among its eight children. Boxes shrink from 32 to 2 mm in five refinements of a 64 mm crop. The term is insensitive to permutations of children within the finest parents.

**Local curvature.** For either field $f$, let $u=G_2*f$ be its Gaussian smoothing at a standard deviation of 2 mm. Use the signed mean curvature estimate

$$
H(f)=-\frac12\nabla\cdot\left(\frac{\nabla u}{\sqrt{\|\nabla u\|^2+\eta^2}}\right),
\qquad \eta=0.01\,\mathrm{mm}^{-1}.
$$

With positive foreground, an outwardly convex sphere has positive curvature. Compare $H(p)$ and $H(y)$ at matched voxels using smooth L1 with transition $0.05\,\mathrm{mm}^{-1}$. Weight by the unsmoothed reference interface area and divide by its sum. A displaced edge also changes this loss. Distant false positives receive little direct curvature supervision.

**Multiscale roughness.** For Gaussian standard deviations $s=1,2,4$ mm, sum the [smoothed gradient norm](../split_loss.py) of $G_s*f$ to estimate $A_s(f)$. For $s=2,4$, set

$$
r_s(f)=1-\frac{A_s(f)}{\max(A_1(f),10^{-8}\,\mathrm{mm}^2)},\qquad
L_R=\tfrac12\sum_{s\in\{2,4\}}|r_s(p)-r_s(y)|.
$$

We compare the two scales separately to prevent opposite errors from cancelling. This crop-wide statistic cannot locate a protrusion. Very small reference-scale areas can amplify gradients. Size, fragmentation and crop edges can change the ratios.

Both new [losses](losses.py) use separable Gaussian filters truncated at four standard deviations with replicated crop endpoints, and centered differences. Replication avoids a fabricated interface at the cut face but can make a relative area change negative near a crop edge. Pairs with a constant prediction or reference contribute zero. No threshold or mesh extraction enters training.

## Reading the evaluation

- **Overlap and boundary.** Whole-tumor Dice, exposed-face surface Dice within 2 mm, HD95 (larger directional 95th percentile) and average symmetric surface distance use [the existing scoring code](../cv/metrics.py).
- **Local shape.** At each boundary voxel, measure the tumor fraction inside balls of radius 4 and 8 mm. Compare with the nearest opposing boundary voxel using exposed-face weights. Average the absolute discrepancies across both directions and radii. None of the three losses explicitly trains on this [measure](../cv/morphology.py).
- **Roughness.** After thresholding, measure the average absolute error in $100r_2$ and $100r_4$ in percentage points on entire masks with zero background beyond the scan. This [hard-mask score](../boundary/roughness.py) shares scales with the roughness objective, but uses different boundary handling and an unsmoothed gradient norm. Repeat on each mask's largest 26-connected component only as a sensitivity check. Removing smaller components can discard real lesions.
- **Curvature, added after training.** On each complete binary mask, compute the signed curvature at its own boundary voxels with 2 mm Gaussian smoothing and background beyond the image. Compare the values at nearest opposing boundary voxels. Average the exposed-face-weighted absolute errors in both directions. The [curvature diagnostic](curvature_metric.py) measures bending in inverse mm and shares its smoothing scale with curvature training.
- **Uncertainty.** Subtract matched scores per patient before computing means and 95% percentile intervals over 10,000 case resamples with seed 2027. Count improvements, ties within $10^{-12}$ and deteriorations. These exploratory intervals condition on the trained models. They omit retraining variability and correlations induced by overlapping training sets. No multiplicity adjustment or claim of equivalence is intended.

## Reproduce privately

Use the authorized 20-case development input and follow the [BraTS terms](https://www.synapse.org/Synapse:syn51156910/wiki/627000). On the Spark, use the same local NVIDIA PyTorch 25.11 image, uv and NiBabel as the earlier study. Run from the split-loss directory.

~~~sh
umask 077
export BRATS_DIR=/absolute/private/development/GLI
export STUDY_OUT=/absolute/private/fresh-output
export PRIOR_PILOT=/absolute/private/previous-native-pilot
bash shape_study/run.sh
~~~

The previous pilot is optional. Only replay mounts it, read-only, to compare the original manifest, folds and split predictions. To replay the older study itself with its exact training source hashes, use [that revision](https://github.com/andandandand/braintumorgeometry/tree/09c4dea4e4604ae4abefeb5dbd9cc03f3e1b11e4). Keep patient-level files and models private. Run the entire data-free suite with `python -m pytest -q` from the split-loss directory.
