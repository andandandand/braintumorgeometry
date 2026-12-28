# Inverse glioma pilot on DGX Spark

The [results](README.md) compare how accurately each training objective recovers a known diffusion-to-proliferation ratio. [Learn-Morph-Infer, Figures 1 and 2](https://arxiv.org/pdf/2111.04090#page=5) motivates the five outputs. This is a reduced model with a shared, dimensionless diffusion shape per simulation. It omits atlas registration, tissue barriers, mechanical deformation and treatment. Its scalar diffusion scale describes a homogeneous anisotropic medium. It cannot be interpreted as a measured white-matter diffusion coefficient.

## Which data enter the model?

[The locked BraTS 2023 adult glioma cohort](../docs/miccai-2027-cohort.md) provides segmented tumor geometry. The source is the [BraTS GLI training release](https://www.synapse.org/Synapse:syn51514132). The [organizers describe the enhancing-tumor label change](https://www.synapse.org/Synapse%3Asyn27046444/discussion/threadId%3D10197). The [reader](brats_masks.py) checks file hashes and 1 mm grids, then pools the native annotations in a fixed 192 mm cube to 64³ cells. Tumor core (TC) combines labels 1 and 3. Whole tumor (WT) includes 1, 2 and 3. These masks approximate the paper's two observations. The network never sees raw MR intensities. A pooled cell enters a binary mask when at least 14 of its 27 original voxels carry the label.

| Partition | Checked | Cropped tumor | Empty pooled TC | Real masks retained | Simulation sources | Simulations |
|---|---:|---:|---:|---:|---:|---:|
| Training | 779 | 1 | 2 | 776 | 772 | 3,088 |
| Validation | 111 | 0 | 1 | 110 | 109 | 436 |

We confirmed no overlapping subjects, sites or segmentation file hashes across these partitions. The 223 locked test patients remained outside the container. Training uses simulations derived from training shapes. Real validation masks are passed directly through each trained model as a separate reconstruction check. No real patient has a reference ratio here.

## How we generated known ratios

For each source, we use the TC centroid as the seed location and derive orientation and elongation from the WT covariance. We normalize its eigenvalues by their geometric mean, clip centered log eigenvalues to ±0.7, then normalize again. This gives a positive definite shape matrix $A$ of determinant one. It preserves volume under the transformation from a sphere to an ellipsoid. Individual irregularities and multifocal structure are lost. The model equation is

$$
\partial_t c = \nabla\cdot(D A\nabla c) + \rho c(1-c), \qquad
q = D/\rho = (\mu_1/\mu_2)^2.
$$

Here $\mu_1=\sqrt{DT}$ in mm and $\mu_2=\sqrt{\rho T}$ is dimensionless. The infiltration length $\sqrt q$ is measured in mm and the requested ratio $q$ is in mm². We can evaluate the ratio without setting a speed, age or absolute rate. The [paper's time rescaling](https://arxiv.org/pdf/2111.04090#page=11) explains why one scan cannot establish these three separately.

The [solver](fisher.py) uses the ellipsoidal radius $r^2=(x-x_0)^\top A^{-1}(x-x_0)$, $s=r/\sqrt q$ and $\tau=\rho t$. In these coordinates the 3D equation reduces to $c_\tau=c_{ss}+2c_s/s+c(1-c)$. We start with a Gaussian of width 2 mm in $r$, impose no flux at the center and outer radius $s=60$, and use spherical finite volumes and two-stage Runge–Kutta time stepping. We interpolate threshold radii and render them on the 3D grid.

- [Parameter draws](trials.py) sample $\sqrt q$ log-uniformly from 1.1 to 4.4 mm and $\rho T$ uniformly from 8.5 to 14.5. We retain the first four of 256 candidates with a 0.8 radius of at least 7 mm and a 0.1 radius below 55 mm that fit inside the box with a 2 mm margin. Five sources could not accommodate four trials. The fit rule selects against large tumors near the edge, so the final ratio distribution depends on location.
- The training table uses 41 length values and 61 times with radial step 0.10. The independently integrated validation table uses 65 lengths and 97 times with step 0.075. Both cover 1–5 mm and $\rho T$ from 6 to 18. Across the four standard contours the tables differed by 0.0015 mm on average and at most 0.013 mm on the held-out draws. This checks discretization within the model.
- The fixed observations use density cutoffs 0.70 for TC and 0.20 for WT. A sensitivity check uses 0.80 and 0.10 on exactly the same tumors. The [variable protocol](variable.py) instead draws a cutoff pair for each simulation from the [paper's ranges](https://arxiv.org/pdf/2111.04090#page=12), uniform on 0.50–0.85 and 0.05–0.50. We interpolate over 33 density levels. Two training contours and zero validation contours extend beyond the box under the randomized protocol. The networks never receive the cutoff values.

## What was trained?

[PhysicsNeMo 1.3.0](https://pypi.org/project/nvidia-physicsnemo/1.3.0/) ran in NVIDIA PyTorch 25.11 with CUDA 13.0 on the Spark's GB10. Both [encoders](inverse.py) use PhysicsNeMo's 3D convolutional and residual blocks. The combined observation is $(2\,TC+WT)/3$. Both regress scaled log $\mu_1$, scaled log $\mu_2$ and three scaled XYZ seed coordinates, then invert that normalization.

- **Mask-only ResNet.** The closest version to Figure 2 takes the 64³ combined mask directly. A stride-two 7³ convolution precedes four residual blocks of four 3³ convolutions, with three max pools, global average pooling and a linear readout. We use 16 channels, batch normalization and 116,949 parameters. The paper used 128³ inputs, 64 channels and a much larger simulated cohort.
- **Compact comparison.** This variant pools the input to 32³ and uses a stride-two 5³ convolution and four two-convolution blocks. A PhysicsNeMo multilayer perceptron combines those features with both volume-equivalent radii and their difference. We predict a residual relative to the TC centroid. The 63,461-parameter model tests how informative simple mask summaries are. Only compare losses within each configuration.

For each of three seeds, 100 MSE updates establish a common checkpoint. The four arms start from identical model, optimizer and scheduler state and use the same remaining 500 minibatches of 12. [AdamW training](train_inverse.py) uses a cosine schedule from 0.002 to 0.00005. We freeze batch statistics while measuring training-only median gradient norms across 16 batches. The weight of each auxiliary term scales its output gradient norm to 10% of the baseline median and ramps up over 50 steps.

The [existing geometry terms](../split-loss/cv/geometry.py) compare global surface statistics, aligned box masses or local surface splits. A differentiable interpolation of the forward table turns predicted parameters into two soft reference-level contours at 0.70 and 0.20, with sigmoid scale 2.1 mm on a 32³ grid. The geometry terms supervise those contours against the simulator's canonical contours using the known shape matrix during training. This is additional simulator supervision. They never compare unstructured vectors of five parameters as if they were images.

## How to interpret the checks

- **Primary error** is the mean of $|\log(\hat q/q)|$. It treats a twofold overestimate and a twofold underestimate equally. The median absolute percentage error is $100\,\mathrm{median}(|\hat q/q-1|)$. We pool predictions across the three seeds. No seed is selected on validation.
- **Paired comparison** takes the difference in absolute log error for each loss and MSE, averages over the four draws and three seeds per source, then resamples 109 source subjects 10,000 times for a percentile interval. Intervals describe source variability conditional on these seeds. They omit site-level and new-training uncertainty and are exploratory.
- **Controls** include assigning the training median ratio to every simulation and looking up the closest pair of equivalent radii in the fixed-threshold training table. In this ellipsoidal model these two volumes are particularly informative. The lookup also quantifies what happens when the assumed observation thresholds are wrong.
- **Real masks** have unknown ratios. The [evaluation](evaluate.py) uses the predicted seed and parameters together with the observed WT shape matrix to reconstruct canonical masks. This reuses the input geometry. Dice compares the full 3D binary reconstruction with the same input mask. Predictions outside the lookup table are clamped for rendering only. Reported ratios remain unclamped. A separate sensitivity check changes the pooled occupancy rule from 14 to 9 voxels out of 27 and recomputes the predicted ratio.

## Reproduce privately

Use the authorized read-only training view in the [cohort audit](../docs/miccai-2027-cohort.md), the cached NVIDIA PyTorch image, Docker GPU access, the project's cached NiBabel wheel and the [pinned PhysicsNeMo dependency directory](../meningioma/run_spark.sh). Follow the [BraTS data-use, citation and acknowledgment requirements](https://www.synapse.org/Synapse:syn51156910/wiki/627000). Keep the entire private job and all checkpoints outside version control.

```sh
export BRATS_DIR=/absolute/private/path/to/training-input
export NEMO_DEPS=/absolute/private/path/to/deps
bash glioma_inverse/run_spark.sh
```

The [launcher](run_spark.sh) prints a new private workspace. Only the preprocessing stage mounts the training view. Offline GPU stages run sequentially. Set `OUT` to the new workspace's `out` subdirectory. With NumPy and Matplotlib installed, run `python glioma_inverse/inverse_report.py "$OUT" glioma_inverse/results` to export the aggregate CSV and figure. The [statistical code](aggregate.py) checks alignment of simulated truth across fits. The real case ordering comes from the same saved array for all models.

For CPU tests, install the [project dependencies](../split-loss/requirements.txt) and NiBabel, then run `python -m pytest -q glioma_inverse meningioma split-loss`. The tests use artificial inputs. The GPU fitting and checkpoint evaluations require PhysicsNeMo.
