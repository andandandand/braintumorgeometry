# Recovering the diffusion-to-proliferation ratio from glioma masks

**Adding the geometry losses did not reliably improve ratio recovery in the mask-only ResNet.** The global loss had the lowest mean absolute log error, but its advantage changed direction across seeds. Uncertainty about which tumor densities the two masks represent had a much larger effect.

We ran 36 fits on the DGX Spark using PhysicsNeMo 1.3.0. The [inverse network](inverse.py) follows the five-output design of [Ezhov et al., Figure 2](https://arxiv.org/pdf/2111.04090#page=11). We tested a smaller 3D ResNet and an additional compact model with explicit volume and centroid information. The simulator uses ellipsoidal diffusion informed by BraTS geometry. See the [methods, assumptions and reproduction instructions](METHODS.md).

![The compact model's median error rises from 2.4% to 29.7% when thresholds vary. All three paired intervals overlap zero for the mask-only ResNet.](results/comparison.png)

## Recovery with known parameters

The model estimates $\mu_1=\sqrt{DT}$, $\mu_2=\sqrt{\rho T}$ and three seed coordinates. We evaluate **$q=D/\rho=(\mu_1/\mu_2)^2$ in mm²**. We used 3,088 simulations derived from 772 training shapes. The 436 validation simulations used four independent parameter draws for each of 109 different source subjects. Identical simulations were used across losses and seeds.

### Mask-only ResNet with variable density thresholds

The two masks are the only network input. Each simulation draws an unobserved core cutoff between 0.50 and 0.85 and a whole-tumor cutoff between 0.05 and 0.50. Below, negative changes favor the geometry term. Intervals use a paired bootstrap over source subjects, conditional on three seeds.

| Objective | Mean absolute log error | Median absolute % error | MAE in mm² | Change from MSE, 95% interval |
|---|---:|---:|---:|---:|
| MSE | 0.34622 | 30.33% | 1.477 | — |
| MSE + global | 0.34563 | 30.30% | 1.475 | −0.00060 [−0.00165, +0.00051] |
| MSE + aligned | 0.34634 | 30.62% | 1.484 | +0.00011 [−0.00109, +0.00140] |
| MSE + local split | 0.34653 | 30.55% | 1.484 | +0.00030 [−0.00112, +0.00181] |

The global result was better than MSE in one of three seeds. Across all four objectives, approximately 39% of predictions landed between 0.8 and 1.25 times the true ratio. A constant training-median predictor had mean absolute log error 0.525. Matching the two mask volumes to a fixed-threshold lookup table scored 0.544.

### Sensitivity to mask definitions

The compact model also receives the core centroid, volume-equivalent radii and their difference. Holding this architecture fixed isolates how much the result depends on the observation model. The entries are mean absolute log error.

| Training and evaluation cutoffs | MSE | + global | + aligned | + local split |
|---|---:|---:|---:|---:|
| Fixed 0.70/0.20 throughout | 0.02946 | 0.02939 | 0.02959 | 0.02945 |
| Train at 0.70/0.20, evaluate at 0.80/0.10 | 0.79763 | 0.79703 | 0.79725 | 0.79855 |
| Randomized within the paper's ranges | 0.34273 | 0.34159 | 0.34228 | 0.34208 |

At fixed cutoffs the two volumes constrain the ratio tightly for this simulator. Changing the cutoffs alone can make the very same tumor look more diffuse. Randomizing the cutoffs during training reduced the compact MSE model's error on the 0.80/0.10 check from 0.798 to 0.406.

In the compact model with randomized thresholds, global improved mean absolute log error by **0.33% relative**. Its paired difference was −0.00114 [−0.00212, −0.00021]. This small exploratory effect held across the three seeds here. The other intervals crossed zero. The [aggregate table](results/recovery.csv) includes each seed, loss weights, paired intervals, controls and sensitivity checks. In that table, `fixed` and `variable` denote the compact runs and `plain` the mask-only ResNet.

## What did the real BraTS segmentations show?

We ran the trained models directly on 110 usable validation mask pairs from the [locked BraTS training release](../docs/miccai-2027-cohort.md). The 223 test patients remained sealed. BraTS has no measured $D/\rho$ labels. The following **reconstruction** scores compare a simulated mask to the same observation that provided the input and the ellipsoid's orientation and elongation. They cannot establish accuracy of a patient's inferred growth parameters.

| Mask-only ResNet | Core Dice | Whole-tumor Dice |
|---|---:|---:|
| MSE | 0.6535 | 0.7493 |
| MSE + global | 0.6528 | 0.7510 |
| MSE + aligned | 0.6530 | 0.7516 |
| MSE + local split | 0.6542 | 0.7516 |

The mask-only baseline produced a median ratio of 3.51 mm² across masks and seeds. The compact model with randomized thresholds produced 2.98 mm². This dependence on the model is another reason to treat the values as exploratory. For each mask-only objective, one of 330 real predictions lay outside the solver table. The fixed-threshold compact baseline had 79 of 330 outside. Rendering clips to that table, while the ratio calculation uses raw estimates.

**Practical conclusion.** Keep MSE as the baseline. The evidence here favors addressing uncertainty in the mask-to-density mapping before increasing geometric regularization. A more realistic follow-up would use independent simulations with tissue boundaries and irregular shapes. The simplified ellipsoids leave limited room for a loss designed to capture local surface structure.

All 36 checkpoints passed their saved-state checks. The reported ratios and real Dice means were verified against the private output arrays. Only aggregate results, source code and synthetic tests are published. [Experiment card](https://github.com/users/andandandand/projects/20/views/1?pane=issue&itemId=360614343).
