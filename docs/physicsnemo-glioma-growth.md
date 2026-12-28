# Simulating 3D glioma growth with NVIDIA PhysicsNeMo

*28 December 2026 · [Project card](https://github.com/users/andandandand/projects/20/views/1?pane=issue&itemId=360536140) · Research feasibility assessment*

**Use a numerical solver for the first simulation. Train a PhysicsNeMo model to reproduce it when you need many runs.** A useful first question for this project is whether two segmentations with the same Dice score yield different simulated growth when one misses a protrusion beside a ventricle. The experiment can start with synthetic anatomy and known growth parameters.

The [locked BraTS study](miccai-2027-cohort.md) keeps one visit per patient. It cannot establish how fast a specific tumor grows. Keep that study and its test set separate. This assessment covers untreated, infiltrating glioma in fixed anatomy. It reports no training run, speedup or clinical validation.

I used NVIDIA's [PhysicsNeMo discovery skill](https://github.com/NVIDIA/skills/blob/main/skills/physicsnemo-discover/SKILL.md) to check the [example catalog](https://github.com/NVIDIA/physicsnemo/blob/867625f64bb75387c1b102adc1763f1326fd4a91/examples/README.md). It contains no ready-made glioma growth workflow. The proposed network is a surrogate, a fast approximation of the solver that must be tested against it.

## Generate a reference trajectory

Use the [Fisher–Kolmogorov model in Ezhov et al., §2](https://arxiv.org/pdf/2111.04090#page=7). Let $c(x,t)$ be tumor cell density as a fraction of carrying capacity, between zero and one. Within a tissue mask $M$, solve

$$
\frac{\partial c}{\partial t}=\nabla\cdot(D(x)\nabla c)+\rho c(1-c),
\qquad c(x,0)=c_0(x),\qquad \mathbf n\cdot D\nabla c=0\ \text{on }\partial M.
$$

The first term spreads cells through tissue. The second grows the local population until it saturates. The boundary condition prevents cells from crossing the edge of the tissue mask. Specify $D(x)=D_w p_w(x)+D_g p_g(x)$ in mm²/day from white and gray matter fractions, and $\rho$ in day⁻¹. Treat faster spread in white matter and exclusion of cerebrospinal fluid (CSF) as assumptions to test. This model omits tissue displacement, necrosis and treatment.

1. **Start with anatomy.** Use the [GliomaSolver tutorial, section 1](https://www.gliomasolver.org/tutorial.html) with its synthetic white matter, gray matter and CSF volumes. In the [example launch script](https://github.com/JanaLipkova/GliomaSolver/blob/master/Simulations/TumorGrowth/run.sh), set `PatFileName` to the anatomy directory, use `model=RD` and place the normalized seed coordinates inside tissue. The example uses $D_w=0.0013$ cm²/day (0.13 mm²/day), $D_g=0.1D_w$ and $\rho=0.025$ day⁻¹. These are demonstration settings.
2. **Make comparable volumes.** Set `vtk=1` and `dumpfreq=7` for weekly output. Keep the solver's internal steps small enough for stability. Once a lesion has formed, take one snapshot as $c_0$ and collect the fields 7, 14 and 28 days later. Verify actual output times. Sample the fields on a common Cartesian grid, record spacing and the physical transform, and check that resampling preserves barriers. Vary anatomy, seed position, diffusivity and proliferation across runs.
3. **Check the reference first.** With growth off, integrated density should be conserved. With diffusion off, compare each voxel with the analytic logistic curve. A seeded compartment must never populate a disconnected, unseeded compartment. Check sensitivity to finer spatial and temporal resolution before treating a trajectory as a reference.

## Train a model to predict one volume at a requested time

Start with a fixed physical grid and **five input channels**. Stack the initial density $c_0$, tissue mask $M$, diffusivity map $D(x)$, proliferation rate $\rho$ and elapsed time $t$. Broadcast the last two scalars over the volume. The target is the solver's continuous $c(x,t)$. With this design, query each time from the same initial state so an early prediction error cannot feed into every later volume.

| PhysicsNeMo option | Role in this experiment |
|---|---|
| [FNO](https://github.com/NVIDIA/physicsnemo/blob/867625f64bb75387c1b102adc1763f1326fd4a91/physicsnemo/models/fno/fno.py#L60-L155) | Set `dimension=3`, `in_channels=5` and `out_channels=1`. The Fourier neural operator maps `[B,5,Z,Y,X]` to `[B,1,Z,Y,X]`. Time is a conditioning value. All three spatial axes remain available. |
| [UNet](https://github.com/NVIDIA/physicsnemo/blob/867625f64bb75387c1b102adc1763f1326fd4a91/physicsnemo/models/unet/unet.py#L710-L796) | Train a 3D U-Net with the same inputs, targets and splits. This tests whether Fourier layers help near thin tissue barriers. |
| [One2ManyRNN](https://github.com/NVIDIA/physicsnemo/blob/867625f64bb75387c1b102adc1763f1326fd4a91/physicsnemo/models/rnn/rnn_one2many.py#L58-L90) | For a fixed schedule, predict a sequence from one frame. The stock model preserves channel count. Adapt the output or select the density channel when conditioning on static maps. |
| [DPOTNet3D](https://github.com/NVIDIA/physicsnemo/blob/867625f64bb75387c1b102adc1763f1326fd4a91/physicsnemo/models/dpot/dpot3d.py#L434-L499) | A later option for sequences with several input frames. It uses separate time and channel axes in `[B,X,Y,Z,T,C]` order. |

**Choose storage independently.** Use [NumpyReader](https://github.com/NVIDIA/physicsnemo/blob/867625f64bb75387c1b102adc1763f1326fd4a91/physicsnemo/datapipes/readers/numpy.py) for small NPZ samples or [HDF5Reader](https://github.com/NVIDIA/physicsnemo/blob/867625f64bb75387c1b102adc1763f1326fd4a91/physicsnemo/datapipes/readers/hdf5.py) for indexed simulations. For NIfTI, adapt the [project loader](../split-loss/miccai/data.py) using the [Reader interface](https://github.com/NVIDIA/physicsnemo/blob/867625f64bb75387c1b102adc1763f1326fd4a91/physicsnemo/datapipes/readers/base.py). Preserve the XYZ affine and ZYX tensor convention. The loader's nonzero MRI support cannot distinguish white matter, gray matter and CSF. Those maps need a separate, checked tissue segmentation or registered atlas.

**Fit density first.** Minimize mean squared density error inside tissue and enforce zero output outside. Include the initial time and measure out-of-range predictions. Then test whether adding a PDE residual improves results. Estimate the time derivative from nearby queries in days. Compute diffusion from fluxes across voxel faces in physical units, setting flux to zero across excluded faces. NVIDIA's [uniform-grid gradient](https://github.com/NVIDIA/physicsnemo/blob/867625f64bb75387c1b102adc1763f1326fd4a91/physicsnemo/nn/functional/derivatives/uniform_grid_gradient/uniform_grid_gradient.py#L30-L51) wraps around the grid. Padding and masking alone still allow a network to transfer density across a ventricle. Repeat the disconnected-compartment test on its predictions.

**Profile one GPU first.** Try a whole synthetic brain on a 128³ grid at batch size one. Avoid cutting a brain into independent patches that create artificial walls. Use a separate environment compatible with the [reviewed revision](https://github.com/NVIDIA/physicsnemo/blob/867625f64bb75387c1b102adc1763f1326fd4a91/pyproject.toml#L5-L30). It specifies Python 3.11–3.14 and PyTorch ≥2.13. Consider [ShardTensor](https://github.com/NVIDIA/skills/blob/main/skills/physicsnemo-shard-tensor/SKILL.md) only if a single volume exceeds one device's memory. Verify outputs and gradients against a smaller single-device run before scaling.

## What would count as success?

### Can the network reproduce the solver?

Keep all times and seeds for each anatomy in one split. On unseen anatomies, compare the FNO and U-Net with the solver and an unchanged initial field. Report relative density error, integrated density error, leakage across barriers and runtime per trajectory at the same resolution. Include data generation and training costs when estimating how many queries justify the surrogate. Retain the solver if the network misses barriers or fails to beat persistence.

### Does the location of a segmentation error matter?

Threshold a simulated density field to produce a synthetic mask. Make two versions with the same volume and Dice score, one with an error near a ventricle and one with an error in open tissue. Map all three masks to smooth initial fields with the same signed-distance profile and zero density outside tissue. Fix anatomy and growth rates.

**This experiment requires a solver that accepts a voxelwise initial field.** The tutorial exposes seed coordinates. Extend the initializer or use a masked finite-volume solver. Include similar initial fields in training before testing the surrogate on these shapes.

Run the solver on all three fields, then repeat with the surrogate. At each horizon measure how each perturbation changes contour position in mm, volume and the project's [local surface discrepancies](morphological-loss-terms.md) relative to the unperturbed run. Repeat across thresholds. Use the existing [roughness metric](../split-loss/boundary/roughness.py) only on 1 mm isotropic binary volumes.

### What would support a patient forecast?

The [whole-tumor model](../split-loss/miccai/README.md) estimates the probability of an MRI label. [MRI–histology evidence](https://www.mdpi.com/2379-139X/7/4/55) challenges a fixed density threshold for the edema boundary. With fixed anatomy and seed, doubling both $D$ and $\rho$ and halving elapsed time gives the same modeled endpoint. Even perfect recovery of that endpoint leaves the [absolute growth speed unresolved](https://arxiv.org/pdf/2111.04090#page=10).

For an individualized test, define how density maps to visible MRI regions, fit two dated, registered pretreatment scans and reserve a third for evaluation. Hold out entire patients. Compare with persistence and simple radial expansion. [LUMIERE](https://pmc.ncbi.nlm.nih.gov/articles/PMC9755255/) contains longitudinal treated cases and requires a separate study accounting for interventions.

## Suggested reading order

1. [Weidner et al., MIDL 2026](https://proceedings.mlr.press/v315/weidner26a.html) demonstrate fitting a 3D growth model through a differentiable surrogate trained on simulations. Parameter fitting and future-scan prediction are separate tests.
2. [NVIDIA's 3D Gray–Scott example](https://github.com/NVIDIA/physicsnemo/blob/867625f64bb75387c1b102adc1763f1326fd4a91/examples/cfd/gray_scott_rnn/gray_scott_rnn.py) uses a custom PyTorch HDF5 dataset and a single-GPU recurrent network. Reuse its initial-frame and target-sequence layout. Supply glioma trajectories in place of its two chemical fields.
3. [NVIDIA's physics-informed Darcy example](https://github.com/NVIDIA/physicsnemo/blob/867625f64bb75387c1b102adc1763f1326fd4a91/examples/cfd/darcy_physics_informed/darcy_physics_informed_fno.py) combines an FNO, custom HDF5 loader and residual loss on one device. Replace its steady 2D equation, unit-square spacing and boundary handling with the transient 3D model above.
