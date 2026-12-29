# Combining local surface splits and signed curvature

This module compares local surface splits alone with splits plus local curvature. Both models retain the same Dice and boundary losses. The comparison targets the same total strength of shape supervision at calibration. It uses the original 20-patient development protocol. All outputs stay in the private run directory.

## How we combined the losses

We followed the [comparison plan](../../docs/superpowers/plans/2026-12-29-combined.md) and the [original experiment](../shape_study/METHODS.md). We trained ten 3D U-Nets on the same 20 BraTS 2023 adult glioma development patients. Each of five folds used 16 patients for training and held out four. We used all four MRI sequences at 1 mm spacing and combined every positive annotation label into one whole-tumor target. The locked cohort stayed out of this study.

Let $B$ be the sum of soft Dice loss and the signed boundary distance term. Let $S$ compare the local distribution of surface area across five grid refinements from 32 to 2 mm. Let $C$ compare signed mean curvature after Gaussian smoothing at 2 mm, using a smooth L1 penalty weighted by reference surface area. The [training code](train.py) implements

$$
L_{\mathrm{split}}=B+w_S S, \qquad
L_{\mathrm{combined}}=B+w_G(S+rC).
$$

For each loss $X$, define $m_X$ as the median Euclidean norm of its gradient with respect to the logits, measured over the same 32 training batches after 64 warm-up updates. Set

$$
r=\frac{m_S}{m_C},\qquad
w_S=0.1\frac{m_B}{m_S},\qquad
w_G=0.1\frac{m_B}{m_{S+rC}}.
$$

This balances the initial strength of the two shape components. We measured the norm of their actual summed gradient on each batch, so reinforcement and cancellation both affect the scale. Both models target the same total shape gradient strength at calibration. The coefficient on splits changes when curvature joins it. The comparison does not test adding curvature while holding the split coefficient constant.

Each pair reloaded the same 64-step model and AdamW state, then used identical training patches, augmentation and schedule. We ramped the coefficients over 48 updates and kept them fixed for the rest of the 512 total steps. Predictions use the final checkpoint, full-volume sliding windows and a 0.5 threshold. We retained every component.

## Verification and reproduction

[MRI-only replay](verify.py) checks warm-ups, training traces, provenance and prediction coverage. It reruns each final checkpoint with labels disabled. When a prior study is mounted it also compares the original split masks voxel by voxel and records the number of discrepancies. [Scoring](evaluate.py) requires a verified replay of all 40 predictions.

The two main measurements are whole-tumor Dice and local occupancy error at 4 and 8 mm. We also evaluate surface Dice, HD95, curvature error on hard boundaries, detached false positives and roughness. The evaluator computes combined minus splits within each patient before aggregating. It gives means, medians, patient win counts and descriptive 95% intervals from 10,000 paired resamples with seed 2027. These intervals omit retraining variability and dependence from shared training patients.

The private output includes evaluation rows in `paired.json`, group statistics in `summary.json` and an [aggregate figure](figure.py) in `comparison.png`. On the figure, positive gains always favor the combination. For errors and distances this reverses the sign of the table’s combined-minus-splits changes.

Run from the split-loss directory with the [existing environment](../shape_study/METHODS.md#reproduce-privately) and authorized development files. The preceding run is only mounted read-only during verification. Omit `PRIOR_PILOT` to skip the historical comparison. To replay the three-arm study with its original source hashes, use [its exact revision](https://github.com/andandandand/braintumorgeometry/tree/6776dfc8a760a9f2581f160aee3eff0d5af88fd6).

~~~sh
umask 077
export BRATS_DIR=/absolute/private/development/GLI
export STUDY_OUT=/absolute/private/new-directory
export PRIOR_PILOT=/absolute/private/previous-three-arm-run
bash combined/run.sh
~~~

Run `python -m pytest -q` for the CPU tests with synthetic inputs. Keep all study outputs, including aggregate measurements, in private storage.
