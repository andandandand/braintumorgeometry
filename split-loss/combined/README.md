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
r=\alpha\frac{m_S}{m_C},\qquad
w_S=0.1\frac{m_B}{m_S},\qquad
w_G=0.1\frac{m_B}{m_{S+rC}}.
$$

The original balanced comparison uses $\alpha=1$. The [weaker curvature experiment](../../docs/superpowers/plans/2026-12-30-weaker-curvature.md) fixes $\alpha=0.25$ before training. This makes the median gradient norm of the scaled curvature contribution one quarter of that of splits on the calibration batches. The absolute coefficient of curvature need not be a quarter of its previous value because we recalibrate the sum. We measured the norm of their actual summed gradient on each batch, so reinforcement and cancellation both affect the scale. Both models target the same total shape gradient strength at calibration. The coefficient on splits changes when curvature joins it. The comparison does not test adding curvature while holding the split coefficient constant.

Each pair reloaded the same 64-step model and AdamW state, then used identical training patches, augmentation and schedule. We ramped the coefficients over 48 updates and kept them fixed for the rest of the 512 total steps. Predictions use the final checkpoint, full-volume sliding windows and a 0.5 threshold. We retained every component.

## Verification and reproduction

[MRI-only replay](verify.py) checks warm-ups, training traces, provenance and prediction coverage. It reruns each final checkpoint with labels disabled. When a prior study is mounted it also compares the original split masks voxel by voxel and records the number of discrepancies. [Scoring](evaluate.py) requires a verified replay of all 40 predictions.

The two main measurements are whole-tumor Dice and local occupancy error at 4 and 8 mm. We also evaluate surface Dice, HD95, curvature error on hard boundaries, detached false positives and roughness. The evaluator computes combined minus splits within each patient before aggregating. It gives means, medians, patient win counts and descriptive 95% intervals from 10,000 paired resamples with seed 2027. These intervals omit retraining variability and dependence from shared training patients.

The private output includes evaluation rows in `paired.json`, group statistics in `summary.json` and an [aggregate figure](figure.py) in `comparison.png`. On the figure, positive gains always favor the combination. For errors and distances this reverses the sign of the table’s combined-minus-splits changes.

Run from the split-loss directory with the [existing environment](../shape_study/METHODS.md#reproduce-privately) and authorized development files. The preceding run is available read-only to evaluation and verification. Training never mounts it. In balanced mode only, omit `PRIOR_PILOT` to skip the historical comparison. To replay the three-arm study with its original source hashes, use [its exact revision](https://github.com/andandandand/braintumorgeometry/tree/6776dfc8a760a9f2581f160aee3eff0d5af88fd6).

~~~sh
umask 077
export BRATS_DIR=/absolute/private/development/GLI
export STUDY_OUT=/absolute/private/new-directory
export PRIOR_PILOT=/absolute/private/previous-three-arm-run
bash combined/run.sh
~~~

## Reproduce the weaker comparison

Use a fresh output directory and set `PRIOR_PILOT` to the completed [balanced two-arm run](https://github.com/andandandand/braintumorgeometry/tree/d7aae8e9e1d6ed19a5dc681f028d07656f64e2a8/split-loss/combined). This run needs the same development manifest, protocol, 20 references, split predictions and paired scores. The earlier three-arm run is not the control for this command.

~~~sh
umask 077
export BRATS_DIR=/absolute/private/development/GLI
export STUDY_OUT=/absolute/private/new-weaker-run
export PRIOR_PILOT=/absolute/private/previous-balanced-run
bash combined/run.sh --weak
~~~

Both arms train again. Before the MRI-only replay, the weaker run checks that all references and all splits-only predictions match the balanced study voxel for voxel. A separate [sensitivity analysis](sensitivity.py) checks score pairing, computes the range of mean changes when omitting one fold at a time without retraining, and directly compares weaker and balanced combinations. Its `sensitivity.json` contains aggregate results only. Interpret this second comparison as exploratory because the earlier results motivated reducing curvature.

Run `python -m pytest -q` for the CPU tests with synthetic inputs. Keep all study outputs, including aggregate measurements, in private storage.
