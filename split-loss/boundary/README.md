# Does a local surface loss preserve tumor roughness?

This is a three-arm, five-fold **development pilot** on the 20 previously inspected [BraTS 2023 adult glioma cases](../brats/README.md). All MRI inputs, training, inference and evaluation stay at native 1 mm spacing. This comparison uses fresh models with a Dice and distance baseline. The [earlier pilot](../cv/README.md) used Dice and binary cross-entropy on 2 mm patches. The larger [site-held-out study](../../docs/miccai-2027-cohort.md) is separate. Its locked test cohort is never mounted here.

## Pilot results on the NVIDIA GB10

The unified loss had the lowest mean roughness error, but its advantage over baseline was small and inconsistent. It reduced error for 10 of 20 patients versus baseline and 12 of 20 versus the global descriptors. No prediction was empty.

All 15 focused tests passed on the DGX Spark. MRI-only replay of the 15 final checkpoints reproduced all 60 held-out masks exactly. The audit also checked training and optimizer states, matched warm-ups, loss calibration and fold assignments.

| Training objective | Mean roughness error (pp) ↓ | 2 mm error ↓ | 4 mm error ↓ | Dice ↑ | Surface Dice at 2 mm ↑ | HD95 (mm) ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Dice + boundary | 6.56 | 4.08 | 9.04 | 0.7647 | 0.6226 | 73.88 |
| + Global counts and moments | 6.95 | 4.41 | 9.49 | 0.7632 | 0.6217 | 52.15 |
| + Unified local splits | 6.42 | 4.31 | 8.52 | 0.7841 | 0.6553 | 45.24 |

* **Paired uncertainty.** Unified minus baseline was −0.14 percentage points (descriptive 95% case-bootstrap interval −1.77 to +1.62). Unified minus global was −0.54 points (−2.37 to +1.28). The global method's higher mean error versus baseline was also inconclusive. The unified Dice change from baseline was +0.0194 (−0.0200 to +0.0591).
* **Location and scale.** Baseline had the smallest 2 mm error and unified had the smallest 4 mm error. Mean local ball-occupancy errors were 0.1018, 0.1022 and 0.0989 in table order. The unified minus baseline difference was −0.0030 (−0.0074 to +0.0015).
* **Fragmentation.** All three methods overestimated mean roughness by about three points. Mean detached false-positive volume was 26.27, 23.74 and 20.74 mL. Repeating the analysis on the largest component of each mask gave errors of 5.30, 5.37 and 5.34 points. The small overall lead disappears on that check. These diagnostics cannot isolate the cause of the difference.

These are exploratory results on previously examined patients. The modest training budget, limited field of view, large distance errors and variation between folds argue against a general performance claim.

## Three paired training objectives

Every model segments the union of all positive tumor labels. For a sigmoid probability $p$, binary annotation $y$ and full-scan signed distance $d$ in mm, the shared objective on a patch is

$$
B=1-\frac{2\sum py+10^{-5}}{\sum p+\sum y+10^{-5}}
+\operatorname{mean}\!\left[(p-y)\operatorname{clip}(d/20,-1,1)\right].
$$

Distances use voxel centers and are positive outside. Subtracting $y$ in the second term changes the loss by a constant and leaves its gradient unchanged. Compute distances before cropping, then apply the same transforms to the scan, target and distance. Only the four MRI channels enter the network. A patch with no target foreground has a zero boundary contribution. Dice remains active. No arm uses cross-entropy, separate volume or area penalties, or postprocessing.

| Arm | Objective |
|---|---|
| Baseline | $B$ alone |
| Global | $B$ plus equal-weight soft count and moment losses. The latter averages orders 2 and 3. |
| Unified | $B$ plus the [integrated local surface split discrepancy](../README.md#definition-and-implementation-choices). |

The [batched implementation](../cv/geometry.py) uses the same centered physical gradients and 32, 16, 8, 4 and 2 mm grids for both additions. The global arm uses Huber errors on log descriptors, with occupancy softness 0.5. Both additions are masked when either field has zero interface area. The unified term uses globally normalized masses, exact pairwise integration, stabilized parent weights and equal level weights.

### Fit and predict

* Validate SHA-256, native geometry, finite voxels, unique subjects and label values with the [native loader](../miccai/data.py). Independently standardize nonzero brain voxels in T1, contrast-enhanced T1, T2 and FLAIR, clip to ±5 and cache as float16.
* Reuse the [patient folds](../cv/data.py) from a NumPy permutation with seed 2027. Each fold trains on 16 patients and holds out four. Seeds 17–21 identify the five folds. For each of 512 updates, sample two different training patients, one crop centered on foreground and one on nonzero normalized FLAIR. Apply paired flips and axial quarter turns. The 64³ patch has a 64 mm field of view, limiting context for large tumors.
* Use the [3D U-Net](../cv/model.py) with four resolutions, 16–128 channels, GroupNorm and SiLU. Train with BF16 autocast, float32 loss inputs, float64 box reductions, AdamW, initial learning rate 0.002, cosine decay to 0.0001, weight decay 0.00001 and gradient norm limit 5.
* Train the first 64 steps once with $B$ and reload that model and optimizer for each arm. On 32 separate training-only batches, calibrate each addition to 10% of the median baseline logit-gradient norm using the ratio of medians. Ramp over 48 updates. Use the same step-indexed image stream across arms. Retain the final checkpoint with no selection on held-out scores.
* Run whole-volume sliding-window inference with nominal half-patch stride, adding the last valid window at each edge. Average overlapping probabilities uniformly and threshold at 0.5. Every patient receives one out-of-fold mask per arm. Replay all 15 final checkpoints from MRI alone and require exact agreement with all 60 thresholded masks.

## Measuring roughness independently of box grids

For a binary mask $M$, define $A_s$ as the integrated gradient magnitude of its Gaussian-smoothed indicator at standard deviation $s$ mm. Include background beyond the volume and sufficient padding for the kernel. Use 1 mm as the reference smoothing scale. Compute

$$
R_s=100(1-A_s/A_1),\qquad
E=\tfrac12\left(|R_2^P-R_2^G|+|R_4^P-R_4^G|\right).
$$

The unit of $E$ is percentage points. Lower is closer to the annotation. The scatterplots display $(R_2+R_4)/2$. Signed bias is predicted minus reference mean roughness. The two absolute errors are averaged separately so opposite errors cannot cancel. These are exploratory measures of area lost under smoothing. Size, fragmentation and thin structures also affect them. They cannot establish clinical value or multifractality.

- Keep every component for the main analysis. As a secondary check, repeat the comparison on the largest 26-connected component of each mask separately. This can discard real satellite lesions.
- Also measure nearest-boundary disagreement in local ball occupancy at 4 and 8 mm with [exposed-face weighting](../cv/morphology.py), whole-tumor Dice, surface Dice at 2 mm and HD95. These voxel diagnostics differ from the planned mesh endpoints. Empty predictions receive Dice and surface Dice of zero, local error of one and undefined roughness and distance metrics. Report valid counts.
- Pair scores by held-out patient and bootstrap matched differences 10,000 times with seed 2027. Percentile intervals are descriptive and conditional on these fits. The folds share training patients, and the intervals omit retraining uncertainty.
- The private surface gallery orders patients by reference roughness. The static examples use ranks 5, 10 and 15. The view looks from positive z onto the 0.5 surface after 0.8 mm display smoothing. Color shows local mask fullness under a 4 mm Gaussian. It helps distinguish protrusions from recesses. The full-volume score includes components that the view can obscure or crop.

## Reproduce on the DGX Spark

Use the authorized 20-patient development directory containing its original manifest. Follow the [BraTS use and attribution terms](https://www.synapse.org/Synapse:syn51156910/wiki/627000). Choose a fresh private output directory outside version control. The [existing launcher](../cv/launch.sh) uses the installed NVIDIA PyTorch 25.11 image, NiBabel via uv, offline containers and read-only input mounts. From the split-loss directory, run the following.

~~~sh
set -euo pipefail
umask 077
export BRATS_DIR=/absolute/private/development/GLI
export STUDY_OUT=/absolute/private/fresh-output
mkdir -p "$STUDY_OUT"
bash cv/launch.sh -m pytest -q -p no:cacheprovider boundary
bash cv/launch.sh -m boundary.train | tee "$STUDY_OUT/train.log"
bash cv/launch.sh -m boundary.evaluate
bash cv/launch.sh -m boundary.verify
bash cv/launch.sh -m boundary.visuals
~~~

The evaluator also supports --follow during training. It waits for the completion record of each fit and never influences training. Use the same four-worker MRI preprocessing for replay. In an initial check, main-thread normalization on the Spark changed a normalized float32 voxel value by up to about 10⁻⁶ in a diagnostic scan. After conversion to float16, inference changed two thresholded voxels. The verifier uses the training loader's worker setting with labels disabled and requires exact equality. No threshold or checkpoint was adjusted.

The private output contains model and optimizer states, histories, masks, per-case results, aggregate comparisons, replay verification, two figures and an offline gallery. Keep all identifiers, data, fitted models, per-patient records and derived views in access-controlled storage.
