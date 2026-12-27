# Local surface splits for 3D segmentation

A PyTorch implementation of the loss in *Differentiable box counting*. The experiment asks whether corresponding regions split their surface area in the same way when a 3D grid is refined. All inputs are synthetic probability fields. No scans, trained network, or external data are required.

![Mirror control, projected parent contributions, and one-parameter optimization](results/mirror-study.png)

## What the Spark measured

The run used an NVIDIA DGX Spark with a GB10, PyTorch 2.10.0a0+b558c986e8.nv25.11 and CUDA 13.0. All 15 tests passed. Each field has 96³ voxels at 1 mm spacing. The fixed grid starts at 96 mm and successively halves to 48, 24, 12, 6 and 3 mm. The three losses have different numerical scales. Compare their ability to distinguish cases and the direction of their gradients.

| Synthetic pair | Dice at 0.5 | Soft count loss | Moment loss | Local split loss |
|---|---:|---:|---:|---:|
| Identical fields | 1.0000 | 0 | 0 | ≈ 0 |
| Mirrored lobes, seed 0 | 0.8864 | 0 | ≈ 0 | 0.142348 |
| Equal-area caps | 0.9963 | 0 | 0 | 0.005224 |
| Ridges swapped within final parents | 0.9970 | 0 | 0 | ≈ 0 |
| Lobes removed, seed 0 | 0.9067 | 0.015899 | 0.028834 | 0.138783 |
| Radial contraction by 3 mm, seed 0 | 0.8036 | 0.027305 | 0.059897 | 0.257540 |

Here ≈ 0 means below 10⁻¹². The same 24 lobulated shapes, with seeds 0–23, were tested against their reflections and against the underlying smooth ellipsoid. Every mask had one connected foreground component under six-neighbor connectivity.

* **Reflection** permutes the box areas at every level. The largest absolute difference between corresponding sorted masses was 1.82 × 10⁻¹² mm² across all seeds and scales. Both global losses stayed below 5 × 10⁻³¹. The local split loss ranged from 0.08537 to 0.22365 with median 0.18393. The Dice range was 0.8303–0.9281. These designed symmetries establish a mathematical distinction. They do not measure clinical performance.
* **Equal-area caps** provide the strongest local control. Translation of a cap over a flat part of the surface preserves the total area in every aligned 24 mm parent. The global multisets at 12 mm also agree. Exactly two parents have measurable 24 → 12 mm contributions. In one field a cap crosses a child boundary, changing how the surface area is divided. The unaveraged level loss is 0.00040382. Finer grids contribute to the full 0.005224.
* **Terminal ridges** expose a blind spot. Swapping the two x halves of each affected 6 mm parent permutes its 3 mm children. The finest aligned masses differ, but each local split curve stays the same.
* **Removing lobes** changes the global area distribution. All three losses responded on all 24 cases. A matched global statistic is the special case that reveals the spatial distinction.

### Gradient experiment

The seed-0 mirror has a voxel-gradient L2 norm of 0 for soft counts, 9.79 × 10⁻¹⁹ for moments, and 0.003795 for the split loss. For a separate optimization check we supplied both the mirror and the reference and fit just one parameter,

$$P_\alpha=(1-\alpha)P_{\rm mirror}+\alpha G,\qquad 0\leq\alpha\leq1.$$

With projected Adam, start 0.1, learning rate 0.06 and 25 steps, the equal-weight sum of the two global losses reached the mirror at step 2. The local loss reached the reference at step 17. Both global descriptors are invariant under reflection, so their losses agree at $\alpha$ and $1-\alpha$. Only the local objective distinguishes the endpoints in this example. This test supplies the correct endpoint by construction. It cannot establish convergence from arbitrary initializations or improved network training.

## Use in a training loop

The module itself needs only PyTorch. Pass aligned foreground probabilities and a mask of the same shape. Apply sigmoid to binary logits or select foreground probabilities after a multi-class softmax. Each channel is normalized independently.

~~~python
import torch
from split_loss import SurfaceSplitLoss

geometry = SurfaceSplitLoss(levels=5, spacing=(1., 1., 1.))
prob = logits.sigmoid()                    # [B, C, D, H, W]
split = geometry(prob, target)
loss = base_loss + lambda_split * split
loss.backward()

# Optional inspection, with one spatial array per parent scale.
with torch.no_grad():
    maps = geometry.maps(prob, target)
~~~

Set the base objective and choose the geometry weight on validation data. Keep region, boundary and size supervision. The split term replaces the two global geometry penalties in this ablation. With reduction="none" the result is [B,C]. The default averages all sample-channel pairs, including any zeroed pairs. If either interface is completely flat, the conditional comparison is undefined and contributes zero, so a separate foreground/area term must drive recovery.

All spatial dimensions must be divisible by 2 raised to the number of levels. The tensor extent is the common root. Non-cubic physical domains yield rectangular boxes. Spacing is in z, y, x order. Keep the physical field of view, position and spacing aligned. Image edges use replicated values, so the edge of a cropped region is not treated as an artificial foreground boundary.

## Definition and implementation choices

For either probability field $f$ we compute a single soft-interface map using centered finite differences with physical voxel spacing and $\delta=10^{-4}$ mm⁻¹,

$$a_v=\Delta V\bigl(\sqrt{\|\nabla_h f_v\|^2+\delta^2}-\delta\bigr).$$

Sum the area into the finest boxes, aggregate each eight children into one parent and normalize every mass by its own field's total area. For raw box area $m_j$ and normalized area $\mu_j=m_j/\sum_i m_i$, the global baselines use

$$N_\ell=\sum_j (1-e^{-m_j/(0.5\ell^2)}), \qquad Z_q=\sum_j\mu_j^q,\quad q\in\{2,3\}.$$

We take Huber penalties on differences of natural logs with transition 1, averaged over the same five non-root scales and, for moments, both orders. These baseline functions assume nonempty fields. A permutation of areas leaves every additive statistic of the masses unchanged, including the entire occupancy curve and all positive moments.

For each aligned parent $B$, form the change in the occupancy curve's derivative,

$$u_B(t)=\sum_{c\subset B}\mu_c e^{-t\mu_c}-\mu_B e^{-t\mu_B}.$$

At a level with $n_k$ parents, use $b_B=((\mu_B^P+\mu_B^G)/2+\epsilon/n_k)/(1+\epsilon)$ with $\epsilon=10^{-6}$. The term is

$$L_{\rm split}=\frac1K\sum_{k=0}^{K-1}\sum_{B\in\mathcal B_k}\frac{1}{b_B}
\int_0^\infty [u_B^P(t)-u_B^G(t)]^2\,\frac{dt}{t}.$$

The signed combination contains 18 exponentials with coefficients $d_i$ and rates $x_i$. Conservation gives $\sum_i d_i=0$. The integral simplifies to $-\sum_{i,j}d_i d_j\log(x_i+x_j)$. The code rescales all rates within each pair of corresponding parents by a common factor, guards zero arguments before the log, uses float64 for reductions and removes negative roundoff. Set eps=0 for the exact unsmoothed example. Tests compare against independent log-grid integration, analytical values, autograd and finite differences.

The sums over parents telescope into global changes before squaring. Squaring locally stops opposite regional discrepancies from cancelling. Aligned fine-grid area losses can also detect displaced structures. The comparison here does not establish a unique advantage over simpler spatial losses. The split descriptor depends on grid origin, ignores global area scaling and is invariant to permutation within terminal siblings. Centered differences can miss alternating single-voxel patterns. The dense pair kernel costs 18² entries per parent, so memory rises eightfold per added level at the fine end. A future study should compare shifted grids and aligned pooling, then evaluate held-out roughness, Dice and surface distances.

## Reproduce

On the Spark, from this directory, run the following command. It uses the pre-existing NVIDIA container, disables container networking, mounts only this experiment directory, and regenerates the outputs.

~~~sh
bash run_dgx.sh
~~~

Alternatively, use an environment with PyTorch, NumPy, SciPy, matplotlib and pytest. The commands below run the CPU version, which may take longer. Replace cpu with cuda for a CUDA environment.

~~~sh
python -m pytest -q
python experiment.py --device cpu --seeds 24
python figure.py
python build_explorer.py
~~~

The study script uses float64. Display fields are exported as float32 and parent maps as float64. The viewer threshold is 0.5. Its right-hand grid shows full 3D parent contributions in the slab containing the selected axial slice. The color scale uses the peak across the full selected level, and the reported scalar losses use all five levels. The static figure instead sums the finest parent map through depth and shows its percentage of that level's loss. Display smoothing is restricted to the two 3D surfaces.

| Output | Contents |
|---|---|
| [Figure](results/mirror-study.png) | 3D surfaces, projected local error and optimization paths |
| [Slice explorer](results/tumor-splits.html) | Six synthetic comparisons with 96 slices and five scales |
| [Study report](results/report.json) | Raw statistics, per-level loss, aligned L1 differences, gradients and hardware |
| [Seed sweep](results/sweep.csv) | 24 paired reflections and 24 smoothed comparisons |
| [Loss landscape](results/path.csv) | Raw losses at 51 positions on the blend path |
| [Optimization trace](results/optimization.csv) | Coefficients and derivatives at each step |
| [Saved arrays](results/fields.npz) | Soft fields and local maps for all six examples |
| [Run log](results/run.log) | Test summary and Spark output |
