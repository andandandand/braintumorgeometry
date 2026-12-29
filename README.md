# Brain tumor geometry

Can a segmentation loss detect when a tumor boundary changes shape in one region while its overall surface statistics stay the same? This project compares global box counts and surface moments with a loss that measures how surface area is divided inside each region as a 3D grid gets finer.

The [synthetic study](split-loss/README.md) includes a mirrored pair that the global measurements cannot distinguish and a second pair that exposes a limitation of the local loss. The [BraTS perturbation study](split-loss/brats/README.md) tests the descriptors on licensed whole-tumor annotations. Clinical performance remains untested.

![Synthetic surfaces, local discrepancies and optimization paths](split-loss/results/mirror-study.png)

## Explore the work

- [Run the six-field solver in a generated brain](synthetic_twin/PLACEMENT.md) with an authorized BraTS training annotation. The [offline viewer](synthetic_twin/demo/PlacementViewer.html) opens locally supplied research bundles. The case data and derived images stay on the Spark.
- [Watch 56 days of simulated glioma evolution](synthetic_twin/EVOLUTION.md) and explore viable tumor, edema and necrosis in 3D. The DGX Spark ran four coupled models on the same synthetic lesion.
- Open the [synthetic 3D volume prototype](synthetic_twin/README.md) to inspect a cut through the lesion, compare scripted arms and measure computed fluid clearance.
- Review the [90 glioma simulator decisions](docs/glioma-simulator-decisions.md), [shared terminology](GLOSSARY.md), [volume viewer](docs/glioma-viewer-round-5.md), [six-field solver](docs/glioma-solver-round-6.md), [synthetic benchmark](docs/glioma-benchmarks-round-7.md) and [implementation decisions](docs/glioma-implementation-round-8.md).
- Run the [DGX Spark glioma simulation](glioma_twin/README.md) to compare Fisher–Kolmogorov growth, a local cellular automaton and [two controls with global or regional rate matching](glioma_twin/README.md#four-model-comparison) in Omniverse RTX.
- Read the [glioma digital twin assessment](docs/glioma-digital-twin.md) for a synthetic growth experiment, a hybrid cellular automaton and PDE proposal, and a test of what a later MRI could establish.
- See the [BraTS glioma inverse-model study](glioma_inverse/README.md) for a DGX Spark comparison of diffusion-to-proliferation ratio recovery with three geometry losses.
- See the [synthetic meningioma experiment](meningioma/README.md) and [DGX Spark results](meningioma/README.md#physicsnemo-on-the-dgx-spark) for pressure-driven growth, diffusion and a 3D neural surrogate.
- Compare [geometry losses in PhysicsNeMo](meningioma/GEOMETRY.md) and see how a high Dice score can coexist with an overly sharp tumor boundary.
- See the [native 1 mm BraTS U-Net comparison](split-loss/boundary/README.md) for the Dice and boundary baseline, both geometry additions and the surface roughness evaluation.
- Follow the [MICCAI 2027 experimental plan and submission timeline](docs/superpowers/plans/2026-12-27-miccai-2027.md) or open the [Kanban board](https://github.com/users/andandandand/projects/20/views/1).
- Read the [literature review](novelty-review.md) for prior methods and proposed comparisons.
- Compare [2027 conference deadlines and Q1 journal options](venue-selection.md) for the surface split study.
- Download [Differentiable box counting](Differentiable-box-counting.html) or the [slice explorer](split-loss/results/tumor-splits.html) and open the HTML file in a browser.
- See the [PyTorch implementation](split-loss/split_loss.py), [experiment outputs](split-loss/results/) and [reproduction instructions](split-loss/README.md#reproduce).

## Run the tests

From the repository root, use a Python environment with the dependencies in [requirements.txt](split-loss/requirements.txt).

```sh
python -m pip install -r split-loss/requirements.txt
python -m pytest -q split-loss
```

The tests can run on CPU. No patient data or trained model is required.
