# Pressure-driven growth of a synthetic meningioma

*28 December 2026 · [Experiment card](https://github.com/users/andandandand/projects/20/views/1?pane=issue&itemId=360553236) · [PhysicsNeMo assessment for glioma](../docs/physicsnemo-glioma-growth.md)*

**Adding diffusion broadened the edge while leaving the integrated tumor fraction almost unchanged.** After three simulated years, the volume inside a 50% contour was 6.1% smaller with diffusion. This matters when comparing segmentation losses. A change in the width of a boundary can change a thresholded mask even if the amount of modeled tumor stays the same.

![Central sections, depth profiles and integrated volumes of a synthetic dural-based lesion](results/comparison.png)

The [dura mater](https://www.cancer.gov/publications/dictionaries/cancer-terms/def/dura-mater) is the tough outermost membrane covering the brain, just inside the skull. [Meningiomas often form along it](https://www.cancer.gov/rare-brain-spine-tumor/tumors/meningioma). In the figure, the top edge of each cross-section represents a small patch of dura. We assume it is flat and impermeable.

The [numerical experiment](simulate.py) starts from a synthetic half ellipsoid. The [DGX Spark experiment](#physicsnemo-on-the-dgx-spark) trains a network on variations of this geometry. The coefficients and times are illustrative. Both experiments use synthetic data only. The velocity describes local expansion in a small patch. The simulation cannot estimate intracranial pressure, skull invasion or displacement of a patient's brain.

## What changed between runs?

| Initial state and year-three comparisons | Integrated volume (mL) | Volume at fraction ≥ 0.5 (mL) | Central edge width (mm) |
|---|---:|---:|---:|
| Initial state at year 0 | 1.512 | 1.454 | 2.11 |
| Growth and pressure-driven advection | 2.405 | 2.391 | 2.30 |
| Growth, pressure-driven advection and diffusion | 2.405 | 2.246 | 4.38 |
| Local logistic growth and diffusion without motion | 1.702 | 1.525 | 4.31 |

The [measurements](results/metrics.csv) come from the full 3D fields. Integrated volume sums tumor fraction times voxel volume. Mask volume counts voxels at or above 0.5. Edge width measures the distance between fractions 0.9 and 0.1 along the central line normal to the dura, with linear interpolation between voxel centers. It describes one profile, so it cannot characterize the whole surface. The thresholds are synthetic and have no established correspondence to MRI enhancement.

## Model and boundaries

[Collin and colleagues](https://doi.org/10.1016/j.cmpb.2020.105829) modeled asymptomatic meningiomas with spatial growth equations. Their [pressure-driven formulation](https://smai2025.math.cnrs.fr/programme/soumission/8625e86a-9e5d-4c48-9b26-fa5e852e5920/presentation.pdf#page=15) motivates the zero-diffusion baseline. We add constant diffusion as a sensitivity experiment. For tumor volume fraction $c$, velocity $\mathbf v$ and scaled pressure potential $p$, the two moving cases solve

$$
\partial_t c + \nabla\cdot(c\mathbf v) = D\Delta c + g(t)c,
\qquad \mathbf v=-\nabla p,
\qquad -\Delta p=g(t)c,
\qquad g(t)=a e^{-bt}.
$$

- **Growth** supplies new volume. The assumed rate starts at $a=0.22$ per year and decays with $b=0.25$ per year.
- **Advection** carries the fraction with local expansion. Since $\nabla\cdot\mathbf v=g(t)c$, the equivalent material equation is $\partial_t c+\mathbf v\cdot\nabla c=D\Delta c+g(t)c(1-c)$. The stationary comparison sets velocity to zero in this material equation. Substituting logistic growth into the conservative equation as well would count saturation twice.
- **Diffusion** mixes the fraction locally. Compare $D=0$ with $D=0.35$ mm²/year to test how this term changes the edge. The positive value is an experimental choice. This comparison provides no evidence of invasion.

The initial half ellipsoid has semiaxes 11, 9 and 7 mm along X, Y and Z. Its smooth transition is specified in [the initializer](simulate.py). Z increases from the dural plane into a 48 × 48 × 24 mm local box. The dura blocks normal flow. The other five faces have zero pressure potential and allow outward transport. Diffusive flux vanishes on all faces. A fully sealed box would contradict the positive integrated velocity divergence. A whole-skull model would need to account for compensating displacement or compression.

## Numerical checks

The [solver](simulate.py) computes face velocities from a cell-centered Poisson solve with sine and cosine transforms. It uses conservative finite volumes, minmod-limited upwinding, centered diffusion and two-stage Runge–Kutta time stepping. It checks the step size and fraction bounds without clipping the solution.

When far-boundary tumor loss is negligible, integrating the moving model gives $V(t)/V(0)=\exp[(a/b)(1-e^{-bt})]$ for $b>0$. Both moving runs agreed with the analytical three-year ratio 1.59093 to within one part per million at 0.5 mm and 24 steps/year. This explains why volume alone gives little information about $D$ here.

At 24 steps/year, refining the spacing from 1 to 0.5 mm changed the year-three width from 3.01 to 2.30 mm without diffusion and from 4.65 to 4.38 mm with diffusion. Halving the time step at 1 mm changed both widths by less than 0.001 mm. The direction of the effect held across grids. The widths still depend on spatial resolution.

## Reproduce the experiment

Run from the repository root in an environment with NumPy, SciPy, Matplotlib and pytest. The full test suite also needs PyTorch for the geometry loss tests. The reference run used an Apple silicon Mac CPU with Python 3.13, NumPy 2.5.5, SciPy 1.18.1, Matplotlib 3.11.2 and pytest 9.2.0. It did not use a DGX Spark or train a neural network.

```sh
python -m pytest -q meningioma
python meningioma/study.py --out meningioma/results
```

The [study script](study.py) writes the table, plot and a local `fields.npz` archive. The archive contains `years`, `spacing_mm` and three float32 arrays named `advection`, `combined` and `diffusion`. Each has shape `[4,48,96,96]` in time, Z, Y, X order. Index 0 is the initial state. The CSV uses the original float64 calculations.

## PhysicsNeMo on the DGX Spark

The [geometry loss comparison](GEOMETRY.md) repeats this baseline with three seeds and explains [how the 3D Dice score is calculated](GEOMETRY.md#how-dice-was-computed).

The [3D Fourier neural operator](https://docs.nvidia.com/physicsnemo/25.11/_modules/physicsnemo/models/fno/fno.html) reproduced the increase in edge width with diffusion, but it predicted a sharper boundary than the solver. On the original synthetic shape at 0.5 mm, the year-three width with diffusion was **3.95 mm for the FNO and 4.38 mm for the solver**. Their 0.5-thresholded masks still scored 0.963 Dice. All six saved fine-grid reference fields from the Spark's CPU matched the Mac results exactly in float32.

![Year-three slices of the numerical and PhysicsNeMo fields with signed errors](results/spark.png)

The [1 mm evaluation](results/spark.json) averages 24 fields from **four held-out geometries**, each with two diffusion settings and three time points. Persistence uses the unchanged initial fraction at every horizon. Relative L2 divides the norm of the field error by the norm of the reference. The volume metric uses the integral of each continuous field.

| Method | Mean Dice at 0.5 | Mean relative L2 | Mean absolute volume error |
|---|---:|---:|---:|
| Persistence | 0.831 | 30.95% | 28.22% |
| PhysicsNeMo FNO | 0.965 | 7.42% | 5.26% |

These are correlated snapshots of a small family of smooth, centered shapes. The model receives the true parameters and initial field. The experiment measures solver approximation. It does not demonstrate inference of growth rates from MRI, independent patient forecasting or faithful brain mechanics.

**Training design.** The Spark CPU [generated](cases.py) 28 geometries with paired $D=0$ and $D=0.35$ runs. Each run used 24 solver steps per year. We reserved the original geometry and three other shapes before training. The GB10 [trained](spark_fno.py) on the other 144 fields. Five input channels encode the initial fraction, $a/0.30$, $b/0.35$, $D/0.35$ and elapsed years divided by three. The FNO produces a correction to the initial log odds, scaled by elapsed time and mapped to a fraction by a sigmoid. The only loss was mean squared error against the simulated fields. The network has no explicit PDE or flux constraint.

**Execution.** NVIDIA PhysicsNeMo 1.3.0 ran in the cached NVIDIA PyTorch 25.11 container with CUDA 13.0. PhysicsNeMo 2.0 attempted to import a distributed tensor module absent from that PyTorch build. The 623,117-parameter model used batch size four and 600 AdamW updates. Two fresh runs took 20.24 and 9.84 seconds for the training loop alone. Peak PyTorch allocation was 448 MiB. The checkpoints and prediction archives were byte-identical across runs. A [fresh process](spark_replay.py) reloaded the checkpoint, reproduced all 24 outputs exactly and [tested the original shape at 0.5 mm](results/replay.json) without retraining.

**Reproduce on a Spark.** From the repository root, run `bash meningioma/run_spark.sh` with Docker GPU access, the cached `nvcr.io/nvidia/pytorch:25.11-py3` image and uv available. Set `UV` to the uv executable if needed. The [launcher](run_spark.sh) installs wheels in a new directory, then runs the three stages with networking disabled. It prints the workspace path. Use its output directory as `OUT` and run `python meningioma/spark_figure.py "$OUT" "$OUT/spark.png"` to render the figure. The checkpoint, inputs and predictions stay outside version control.

### Extending the model

NVIDIA's [inverse PINN example](https://github.com/NVIDIA/physicsnemo/blob/867625f64bb75387c1b102adc1763f1326fd4a91/examples/cfd/inverse_pinns/train_inverse_pinn.py#L69-L94) illustrates an advection–diffusion residual for steady, incompressible 2D flow. Here the velocity has nonzero divergence. Include time dependence and the correct source term. The [3D Gray–Scott example](https://github.com/NVIDIA/physicsnemo/blob/867625f64bb75387c1b102adc1763f1326fd4a91/examples/cfd/gray_scott_rnn/README.md) shows how to organize initial states and target sequences.

For a patient study, use dated meningioma images with a delineated tumor and dural attachment. Keep edema separate and account for treatment. Following the [published longitudinal design](https://pubmed.ncbi.nlm.nih.gov/33348072/), fit the first two scans with population information and reserve a third for evaluation. Compare with persistence and a volume-only growth model. Validate predicted tissue motion against independent anatomical landmarks. The [existing glioma cohort](../docs/miccai-2027-cohort.md) cannot answer this question.
