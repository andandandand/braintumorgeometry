# Which loss preserved whole-tumor shape?

**Local surface splits had the highest mean Dice and lowest mean boundary distance in this 20-patient development study.** Local curvature came closest on Dice. Neither alternative clearly improved the independent measure of local shape. We would retain local splits as the comparator for a larger study.

We trained 15 matched 3D U-Nets on the same BraTS 2023 adult glioma development cases as the [earlier pilot](../boundary/README.md). Each method adds one term to soft Dice and signed boundary distance. The three models in a fold started from the same 64-step warm-up and saw the same patches for 512 total updates. All results below come from held-out, full-volume masks at native 1 mm spacing. All 60 predictions were nonempty.

![Mean scores and paired gains over local splits with descriptive 95% case bootstrap intervals](comparison.png)

## What changed?

The table below gives **alternative minus local splits**. For Dice a negative value means less overlap. For distance or error a positive value means worse agreement. The figure above instead orients every gain so positive is better.

| Paired difference | Curvature, mean [95% interval] | Roughness, mean [95% interval] |
|---|---:|---:|
| Dice | −0.0123 [−0.0344, +0.0093] | −0.0678 [−0.1410, −0.0077] |
| Surface Dice at 2 mm | −0.0313 [−0.0865, +0.0160] | −0.0762 [−0.1660, −0.0044] |
| HD95, mm | +31.10 [+10.01, +54.45] | +32.03 [+11.30, +55.29] |
| Local shape error | +0.0039 [−0.0008, +0.0089] | +0.0043 [−0.0009, +0.0106] |
| Roughness error, percentage points | +0.64 [−1.02, +2.53] | +0.50 [−1.10, +2.30] |
| Curvature error, mm⁻¹, post hoc | −0.00040 [−0.00547, +0.00477] | +0.00004 [−0.00467, +0.00506] |

- **Overlap.** Each new objective improved Dice over splits in 9 of 20 patients. Mean Dice was 0.7841 for splits, 0.7719 for curvature and 0.7163 for roughness. The roughness versus curvature difference was −0.0555 [−0.1118, −0.0103].
- **Local shape.** To assess protrusions and recesses independently, we compared how much of a 4 or 8 mm ball lay inside each mask at corresponding surface points. Both alternatives reduced this error in 8 of 20 patients. In a separate check added after training, curvature supervision reduced mean absolute bending error in 12 of 20 patients. The three mean errors were 0.06833, 0.06793 and 0.06838 mm⁻¹ in the same order. The differences remain uncertain.
- **Fragmentation.** Roughness training produced 52.20 mL of detached false positives on average versus 20.74 mL for splits. The mean paired increase was 31.46 mL, but the paired median was −0.13 mL and 11 of 20 patients improved. Large increases in a subset of cases weighed heavily on the mean. This association does not establish why the networks differed.
- **Roughness.** Using every component, mean errors were 6.42, 7.06 and 6.91 percentage points for splits, curvature and roughness. Keeping only the largest component of each mask gave 5.34, 5.51 and 5.31 points. That sensitivity check can remove genuine satellite lesions. The roughness score shares smoothing scales with the training loss.

These are descriptive 95% percentile intervals over 10,000 paired patient resamples. The study used one seed per fold, overlapping training sets, small crops and previously examined patients. Mean HD95 remained high even with splits. The result does not establish clinical performance, equivalence or generalization to new centers. No data from the locked cohort entered this experiment.

## Follow-up

We also [combined splits with curvature](../combined/README.md) and retrained the split control on these same folds. Both methods used the same initial shape gradient strength.

## Checks and reproducibility

- [Loss definitions, evaluation and private reproduction](METHODS.md) · [PyTorch losses](losses.py) · [Aggregate results](aggregate.json)
- [MRI-only replay](verify.py) reproduced all 60 masks from 15 checkpoints exactly. The manifest, folds and all 20 reference masks matched the previous study. The new split arm reproduced the earlier 20 predictions voxel for voxel. A separate calculation using symmetric differences reproduced all three mean Dice scores.
- The [paired evaluator](evaluate.py) uses the original hard-mask metrics. The [additional curvature diagnostic](curvature_metric.py) measures signed curvature on both surfaces. The aggregate file retains only study counts, means, intervals, bootstrap settings and paired counts. Per-case results, checkpoints, inputs and masks remain private.
- The [Reveal.js presentation source](slides/) uses a rotatable synthetic phantom and aggregate estimates. From the split-loss directory, run `bash shape_study/slides/build.sh /absolute/path/to/new-directory` with the study Python environment and npm. Open the generated index.html. The presentation includes its scripts and fonts for offline use.
