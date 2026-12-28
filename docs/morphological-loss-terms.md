# Which shape errors should the tumor segmentation loss penalize?

*28 December 2026 · [Study plan](superpowers/plans/2026-12-27-miccai-2027.md#training-matrix) · [Native-resolution pilot](../split-loss/boundary/README.md)*

For the whole-tumor mask, **match the shape of each annotation**. A blanket penalty on surface area rewards smoothing, even when the annotation has a real protrusion. Requiring a single connected object can erase a second focus. MRI studies document both [irregular surfaces](https://pubmed.ncbi.nlm.nih.gov/29924716/) and [multifocal glioblastomas](https://pmc.ncbi.nlm.nih.gov/articles/PMC7048517/).

## What belongs in the comparison?

The [planned study](superpowers/plans/2026-12-27-miccai-2027.md#training-matrix) starts with equal parts soft Dice loss and binary cross-entropy. Add boundary distance, volume and surface area to make a common baseline. Then compare **one multiscale term at a time**. The main question is whether local splits add value over simply matching the amount of surface in each corresponding box.

$$
L=\tfrac12(L_{\rm Dice}+L_{\rm BCE})+\lambda_d L_{\rm boundary}
+\lambda_V L_V+\lambda_A L_A+\lambda_m L_{\rm multiscale}.
$$

Set $\lambda_m=0$ for the common baseline. In separate runs use global counts and moments, aligned area matching, or local splits for $L_{\rm multiscale}$. Calibrate weights on training batches using gradient norms. The plan uses 48, 24, 12, 6 and 3 mm boxes within a 96 mm crop.

| Error | Term to use | Status in this project |
|---|---|---|
| The boundary extends too far or stops too early | Weight voxel errors by distance to the annotated boundary, capped at 20 mm. | [Implemented in the pilot](../split-loss/boundary/train.py), adapted from [Kervadec et al.](https://proceedings.mlr.press/v102/kervadec19a.html) |
| Too much or too little foreground | Match soft volume in mm³. | Planned baseline penalty |
| Too much or too little interface at a given size | Match the integral of the physical gradient magnitude in mm². | [Area estimator implemented](../split-loss/split_loss.py), separate penalty planned |
| Wrong overall spread or concentration of surface area | Compare soft counts of occupied boxes and moments of normalized box areas at orders 2 and 3. Rearranging the boxes preserves these statistics. | [Global loss implemented](../split-loss/cv/geometry.py) |
| A lobe is in the wrong place | Compare normalized surface area in **corresponding** boxes by absolute difference across scales. | [Aligned loss implemented](../split-loss/cv/geometry.py) |
| A lobe has the wrong local structure | Compare how surface area divides among eight finer boxes inside each matched parent. Permuting children inside a finest-level parent can escape this loss. | [Local split loss and counterexample](../split-loss/README.md) |

For probability field $p$, binary annotation $y$ and physical voxel volume $\Delta V$, use $V(f)=\Delta V\sum_v f_v$ and the [smoothed gradient norm](../split-loss/README.md#definition-and-implementation-choices) for $A(f)$. For $Q=V$ or $A$, the planned penalty is

$$
L_Q=\left|\log\frac{Q(p)+\epsilon_Q}{Q(y)+\epsilon_Q}\right|,
\qquad \epsilon_V=1\,\mathrm{mm}^3,\quad\epsilon_A=1\,\mathrm{mm}^2.
$$

On a training crop these quantities describe only the visible portion. Use the same physical spacing and crop for both fields. Keep region supervision active when an interface is absent and skip undefined normalized terms. [Fang et al.](https://link.springer.com/article/10.1007/s00138-023-01407-0) tested differentiable size and shape losses on other organs. Their results leave the benefit for glioma open.

**Why location matters.** In the [mirrored-lobe example](../split-loss/README.md#what-the-spark-measured), the lobes switch sides while the global counts and moments stay the same to numerical precision. Local splits detect the change. In a second example, swapping ridges inside the finest parent boxes leaves the split loss near zero. Aligned area matching detects that swap. Both effects appear in the [saved measurements](../split-loss/results/report.json).

## What should stay separate?

- **Surface factor and roughness.** The [pilot's surface factor](../split-loss/boundary/roughness.py) $A_1/(36\pi V^2)^{1/3}$ uses the raw mask volume and the area after 1 mm Gaussian smoothing. Keep it and the fractional area lost at 2 and 4 mm smoothing as independent checks on thresholded predictions. [Brain tumor interface studies](https://www.frontiersin.org/journals/physiology/articles/10.3389/fphys.2022.878391/full) motivate multiscale measurements. Matching a few finite scales does not establish fractal behavior.
- **Protrusions and indentations.** For a future experiment, average the probability in a ball around each annotated boundary voxel. Compare that average with the foreground fraction of the annotation in the same ball, using 4 and 8 mm radii. This differentiable variant of the [local occupancy diagnostic](../split-loss/cv/morphology.py) also responds to displacement. It would need a separate evaluation measure if used for training.
- **Elongation or displacement.** If the masks have the wrong overall extent or orientation, test the discrepancy between foreground centroids and covariance matrices in physical coordinates. This extends [shape moment supervision](https://proceedings.mlr.press/v143/kervadec21a.html). Cropping can truncate the axes.
- **Missing foci or extra islands.** If these dominate the errors, test [lesion-wise Dice weighting](https://arxiv.org/abs/2205.08209) for missed small lesions or [3D Betti matching](https://arxiv.org/abs/2407.04683) for component errors relative to the annotation. First check [detached false-positive volume and missed components](../split-loss/cv/morphology.py) separately.

The [20-case development pilot](../split-loss/boundary/README.md) used Dice and boundary distance alone as its baseline. Adding local splits changed mean roughness error by −0.14 percentage points, with a descriptive 95% paired bootstrap interval from −1.77 to +1.62. The pilot did not compare splits with aligned area matching at native resolution. That comparison remains open.
