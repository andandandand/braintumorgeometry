# Full-resolution MRI pipeline verification

27 December 2026 · [M06](https://github.com/users/andandandand/projects/20/views/1?pane=issue&itemId=358819908) · [Study plan](../../docs/superpowers/plans/2026-12-27-miccai-2027.md) · [Cohort audit](../../docs/miccai-2027-cohort.md)

The DGX Spark completed six development jobs. All used the 20 previously inspected patients, who are excluded from the locked comparison. The pipeline preserved 1 mm spacing throughout. The three locked partitions contributed no scans to these runs.

| Check | Observed on NVIDIA GB10 |
|---|---|
| Two fixed, unaugmented 96³ patches | Mean Dice 0.9513, minimum 0.9508 after 260 updates. Both passed the 0.95 threshold. Reloading the checkpoint reproduced both summary values. |
| Separate-process restart | Twelve continuous updates and six plus six resumed updates matched exactly. All 24 crops, transformations, losses, gradient norms, learning rates, model and optimizer tensors, scheduler and random states agreed. |
| Native reconstruction | All 20 development scans returned to 240 × 240 × 155 with their original affine. Each scan used 48 windows. |
| Withheld labels | A new container with only 80 MRI files and a stripped manifest reproduced all 20 probability maps, thresholded masks and spatial transforms byte for byte. |
| Resource use | Peak PyTorch allocation was 2.27 GiB during training and 1.17 GiB during reconstruction. The two complete inference passes took 82.8 and 79.9 seconds including input and initialization. |

Mean whole-volume Dice from the two-patch checkpoint was 0.5117 across the 20 development scans, including the two patch sources. This is a reconstruction diagnostic. It cannot establish generalization, compare losses or determine the M08 training budget. The separate [five-fold pilot](../cv/README.md) used 2 mm inputs and a different network.

## Pipeline

- Check SHA-256 on the compressed NIfTIs, decode in memory, and verify shape, finite values, 1 mm spacing, and agreement of the physical grids. Preserve the native XYZ affine and convert arrays to ZYX for the network. Standardize each of T1 native, T1 post-contrast, T2 and FLAIR over that channel's nonzero voxels. All positive labels form the whole-tumor target.
- Each update draws two distinct patients. Sample one tumor-centered patch and one brain-centered patch. Apply paired flips and axial quarter turns. Seed the stream by study seed and absolute update index, independently of the loss. For the memorization check only, use the first unaugmented pair with tumor present in both patches. Check at step one and every ten updates, with a cap of 800.
- The 3D U-Net has widths 32, 64, 128 and 256, affine instance normalization, SiLU and a single logit. Non-overlapping block maxima preserve the value and first-maximum gradient of stride-two max pooling with deterministic CUDA backward. The region objective averages soft Dice loss and binary cross entropy. Use BF16 autocast, float32 loss calculations, seed 17, AdamW at 0.0003 with weight decay 0.00001, gradient norm limit 5 and a 20,000-step cosine horizon.
- Save the next update index, model, optimizer, scheduler, CPU and CUDA random states, NumPy and Python random states, source and manifest fingerprints, and configuration. Write checkpoints atomically. Reject incompatible restarts. The interrupted run ends normally after writing step six. A fresh container restores it and starts at step seven.
- At inference, pad the high face to fit half-window strides. Average sigmoid probabilities across windows, remove padding and threshold at 0.50. Keep every component. Reconstruct the native mask before opening the reference for scoring. The second pass has a fresh output directory and no references. Compare SHA-256 digests of the full probability arrays, masks and affines privately.

## Reproduce on the Spark

From the repository's split-loss directory, set `DEV` to the absolute path of the authorized 20-case pilot with its original manifest and `WORK` to a new private job directory on the same filesystem. The launcher uses the local NVIDIA PyTorch 25.11 image and a cached NiBabel installation from uv. All model containers run offline with read-only inputs. Use a host Python with the MLflow client and the private tracking URI for publication.

```sh
umask 077
bash miccai/run_checks.sh
python -m miccai.track "$WORK/run" --revision "$(git rev-parse HEAD)"
```

The tracker uploads aggregate metrics, training curves and a sanitized JSON artifact. It reads all parameters, histories, statuses and artifact bytes back from MLflow. Checkpoints, identifiers, private manifests, crop traces, prediction hashes and logs stay on the storage host. The private receipt records checksums for replay.

For later training, mount only the restricted training-input view described in the cohort audit. The loader accepts train and validation manifests and rejects test access. Use a fresh output directory for each launch. To resume an existing training run, set `M06_CHECKPOINT` to its checkpoint and pass `--resume /model/state.pt` to the train stage. The label-guided sampler rejects validation data. No main-study training or model selection is part of M06.
