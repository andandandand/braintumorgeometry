# Geometry losses and tumor boundary width in PhysicsNeMo

**Global surface statistics gave the smallest width error of the three existing geometry losses.** At 0.5 mm, adding the global loss to mean squared error (MSE) reduced mean absolute radial width error from 0.359 to 0.340 mm. A new loss targeting transition width reached 0.334 mm. The corresponding centerline improvements were only 0.004 and 0.008 mm. All five models averaged about 0.98 Dice.

![The original model crosses the 50 percent threshold close to the solver but drops faster. All four additions reduce radial width error, while two increase centerline error.](results/geometry/comparison.png)

## How Dice was computed

For each held-out 3D volume, the [scoring function](spark_fno.py) compares the predicted tumor fraction with the numerical solver at the same time and spacing. A voxel belongs to the predicted mask $P$ if its fraction is **at least 0.5**. The identical rule gives the solver mask $R$. The score is

$$
\mathrm{Dice}(P,R)=\frac{2|P\cap R|}{|P|+|R|}=\frac{2\,TP}{2\,TP+FP+FN}.
$$

For the original shape at year 3 with diffusion, seed 2027 and 0.5 mm spacing, the MSE model labeled **19,359 voxels** as tumor. The reference had **17,964**. Every reference voxel was in the prediction, which contained 1,395 additional voxels.

$$
\mathrm{Dice}=\frac{2\times17{,}964}{19{,}359+17{,}964}=0.962624.
$$

Each score uses the entire physical half volume. Background voxels correctly excluded from both masks contribute nothing. Voxel volume cancels because the two masks use the same grid. We averaged the per-volume scores with equal weight. The [original 1 mm mean](results/spark.json) of **0.964847** used one seed and 24 fields. The new 1 mm baseline of **0.979586** includes the other two seeds. We keep the grids separate.

Dice was an evaluation metric. Training used continuous fields. Two fields with exactly the same 0.5 mask can have Dice 1 even if one falls from 0.9 to 0.1 over twice the distance. The [field table](results/geometry/fields.csv) includes `pred_voxels`, `ref_voxels` and `overlap_voxels` for every score.

## Width errors across all held-out shapes

Each cell averages 24 fields per seed across three matched seeds. The 24 fields come from four held-out shapes, two diffusion settings and three annual snapshots. We measured **mean absolute error (MAE) in mm** relative to the solver on each grid. Smaller is better for width error and relative L2.

| Training objective | 1 mm center MAE | 1 mm radial MAE | 0.5 mm center MAE | 0.5 mm radial MAE | 0.5 mm Dice | 0.5 mm relative L2 |
|---|---:|---:|---:|---:|---:|---:|
| MSE | 0.364 | 0.329 | 0.360 | 0.359 | 0.9801 | 5.61% |
| MSE + global | 0.361 | 0.311 | 0.356 | 0.340 | 0.9799 | 5.49% |
| MSE + aligned | 0.368 | 0.318 | 0.366 | 0.345 | 0.9803 | 5.47% |
| MSE + local split | 0.377 | 0.321 | 0.372 | 0.349 | 0.9800 | 5.54% |
| MSE + width control | 0.360 | 0.306 | 0.352 | 0.334 | 0.9800 | 5.49% |

The [centerline](spark_replay.py) is the original column nearest the central axis perpendicular to the dura. Width is the distance from the 0.9 crossing to the 0.1 crossing, interpolated linearly. The [radial check](ray_width.py) samples 128 approximately equal solid angles from the center of the dural face. It uses trilinear interpolation at intervals of at most a quarter voxel and averages absolute errors over corresponding rays before averaging fields. These directions can be oblique to the local surface. The two measurements answer different questions. All 720 centerlines and 92,160 paired rays had unique crossings at both levels.

All four additions reduced radial MAE in each seed on both grids. At 0.5 mm the relative reduction ranged from 4.4% to 6.4% across seeds for global and from 5.5% to 7.8% for the width control. The local split loss reduced pooled radial MAE by 2.6% but **increased centerline MAE by 3.4%**. The aligned loss gave the lowest relative L2 and the highest mean Dice. Differences in Dice were below 0.0005 across models on this grid.

### Does this fix the sharp edge with diffusion?

Only partly. At 0.5 mm, the MSE model gave radial widths that were on average **0.399 mm too narrow with diffusion** and **0.236 mm too wide without diffusion**. These errors can cancel in a signed average. With diffusion, global reduced radial MAE from 0.470 to 0.448 mm and the width control reached 0.442 mm. Centerline MAE with diffusion changed from 0.487 to 0.490 and 0.486 mm, respectively. See [results by diffusion setting](results/geometry/summary.csv).

The original example illustrates why the two metrics can move in opposite directions. The table gives year-three centerline widths for the original shape and seed on the 0.5 mm grid. The global loss moved the diffusive width closer to the solver while including more extra voxels above 0.5, which lowered Dice.

| Model | Width without diffusion | Width with diffusion | Dice with diffusion |
|---|---:|---:|---:|
| Numerical solver | 2.296 mm | 4.378 mm | — |
| MSE | 2.053 mm | 3.953 mm | 0.9626 |
| MSE + global | 2.031 mm | 4.055 mm | 0.9589 |
| MSE + aligned | 2.044 mm | 3.985 mm | 0.9617 |
| MSE + local split | 2.024 mm | 3.973 mm | 0.9608 |
| MSE + width control | 2.029 mm | 4.065 mm | 0.9608 |

## What changed in training

The [DGX Spark baseline](README.md#physicsnemo-on-the-dgx-spark) used a 3D Fourier neural operator in PhysicsNeMo 1.3.0 on an NVIDIA GB10. We kept the same 144 training fields, 1 mm grid, model, batch size of four and 600 AdamW updates. We evaluated the same checkpoints at 0.5 mm without retraining. The solver regenerated the finer inputs and targets at that spacing.

- **Global, aligned and local split** use the project's [existing objectives](../split-loss/cv/geometry.py) unchanged. They compare multiscale surface statistics, normalized surface area in matched boxes, or the division of surface area among child boxes. Only these losses mirror both continuous fields across the impermeable dural plane to make 48³ cubes. The four box sizes are 24, 12, 6 and 3 mm.
- **Width control** is an additional experiment. On the original 1 mm grid it compares the volume of the transition region, weighted by $4c(1-c)$, divided by [smoothed gradient area](../split-loss/split_loss.py). It penalizes the squared difference between the logs of the predicted and reference ratios. This proxy uses the whole volume and never fits the measured ray crossings directly.
- **Matched training** used seeds 2027, 2028 and 2029. Each run began with 64 MSE updates. For each seed the [training code](geometry_fno.py) scaled each auxiliary term to 10% of the median MSE gradient norm at the network output using 32 training-only batches, then ramped its weight over 48 updates. The [run records](results/geometry/runs.csv) verify identical warm-up parameters and batch order within each seed. The MSE timing includes shared calibration.

These are correlated synthetic snapshots from four smooth, centered test shapes. The solver width itself depends on grid spacing. The small differences here measure agreement with that solver and have no established clinical meaning. We used no patient data.

## Reproduce or audit

To check every Dice score from its counts and regenerate the summary and figure from the published CSV files, run the following from the repository root with NumPy and Matplotlib installed.

```sh
python meningioma/geometry_figure.py meningioma/results/geometry
```

For a full run, follow the [Spark setup](README.md#physicsnemo-on-the-dgx-spark) and run `bash meningioma/run_spark.sh` once. Set `BASE` to the workspace it prints. Run `bash meningioma/run_geometry.sh "$BASE"` on the Spark. The [launcher](run_geometry.sh) mounts the baseline read-only and writes to a new workspace. Set `OUT` to the new workspace's `out` directory and run `python meningioma/geometry_figure.py "$OUT"` to render the comparison. Run `python -m pytest -q meningioma` with the [test dependencies](../split-loss/requirements.txt).

The [evaluator](geometry_eval.py) checks exact replay of all 15 native-grid predictions and agreement with the original six fine-grid fields for the baseline. A clean repeat of the launcher produced byte-identical checkpoints, predictions on both grids, field scores and [year-three profiles](results/geometry/profiles.csv). The profiles are central columns on the fine grid. Checkpoints and full 3D arrays stay outside version control.
