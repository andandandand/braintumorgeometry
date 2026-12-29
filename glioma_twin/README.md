# Glioma growth on DGX Spark

[Project card](https://github.com/users/andandandand/projects/20/views/1?pane=issue&itemId=360749711) · [Scientific rationale](../docs/glioma-digital-twin.md) · [Run script](run_spark.sh)

This experiment asks how a local switch between migration and proliferation changes a simulated glioma. It places one **real BraTS 2023 training annotation** in a **generated T1 brain**, solves two 3D models on the same grid and renders a paired axial cutaway with [Omniverse RTX](https://github.com/NVIDIA-Omniverse/ovrtx). The brain and lesion come from different sources. The resulting composite has no patient-specific timeline or clinical interpretation.

## What the camera shows

Select `/World/Camera` in an OpenUSD viewer with a 16∶9 viewport. Inspect time codes **0, 7, 14, 28 and 56**. The scene holds each snapshot until the next sample. The simulation uses days, with seven USD time codes per second. The optional silent video holds each of the five observations for two seconds to make it easy to compare them.

The left panel shows Fisher–Kolmogorov (FK). The right shows FK with one stochastic cellular automaton (CA) realization, seed 42. The camera, axial cut, orientation and scale are fixed. The lilac outline marks the whole source annotation, gold marks the day-zero model contour and turquoise marks the current model region at density ≥ 0.20. The raised surface shows only the anterior part above the slice so the contours remain visible. Each volume and the signed hybrid-minus-FK difference use **all** voxels in 3D. A cutoff is a display rule. It has no calibrated MRI interpretation.

## Reproduce on a Spark

Use the [authorized BraTS training view](../docs/miccai-2027-cohort.md#reproduce-the-checks-privately) and follow its [data-use and citation terms](https://www.synapse.org/Synapse:syn51156910/wiki/627000). The view has `train.json`, `validation.json` and `images/`. The case selector reads only training segmentations. Keep the parent archive, test data and split manifests outside the mount. All generated geometry, fields, metrics, textures, caches, captures and logs must remain private.

The tested environment used Linux ARM64, a GB10, NVIDIA driver 580.173.02, Docker with GPU access, the local `nvcr.io/nvidia/pytorch:25.11-py3` image and `uv`. Git and curl fetch the pinned generator and model weights on first use. Check the [NVIDIA skill](https://github.com/NVIDIA/skills/blob/6082b69f5fc93f713e7a5a59f6a54708e34bb82d/skills/nv-generate-mr-brain/SKILL.md), [generator](https://github.com/NVIDIA-Medtech/NV-Generate-CTMR/tree/da438fec6484cdb6f421f8c7051d954ebefff730) and [model terms](https://huggingface.co/nvidia/NV-Generate-MR-Brain) before use. FFmpeg with libx264 adds the MP4.

```bash
umask 077
export BRATS_DIR=/absolute/private/path/to/training-input
export RUN_PARENT="$HOME/private-results"
mkdir -p "$RUN_PARENT"
bash glioma_twin/run_spark.sh
```

The script prints the new private run directory. It records the image ID and source digests, verifies the wrapper and both checkpoints by SHA-256 and runs generation without access to BraTS. Only the offline preparation container mounts the training view, read-only. The solver runs in CUDA PyTorch. The renderer runs headlessly on the host in a separate Python environment. Cold shader compilation can take several minutes during OVStage attachment. Inspect `generate.log` and `rtx.log` in the run directory.

For another run on the same trusted machine, set `TWIN_RUNTIME` to the absolute path of the original run containing the dependencies, generator and renderer cache. The script creates a fresh output directory and performs generation and simulation again. Keep the runtime private too. Reuse assumes an intact environment and the same base image.

| Private output in `out/` | Contents |
|---|---|
| `generation/*.nii.gz` | Synthetic skull-stripped T1, seed 1234, 256 × 256 × 128 at 0.94 × 0.94 × 1.36 mm |
| `case.npz`, `case.qc.json` | Registered T1, support, diffusivity, translated labels, initial density and placement audit |
| `comparison.npz`, `comparison.json` | Both trajectories, eight-run hybrid mean and population SD fields, individual volume curves and paired metrics |
| `checks.json` | Independent consistency checks and day-56 sensitivity at four cutoffs |
| `omniverse/scene.usdc` and `omniverse/scene_assets/` | Portable stage and its relative textures. Copy the entire directory together. |
| `frames/day-*.png`, `comparison.mp4` | 1920 × 1080 RTX captures and the optional ten-second preview |

## Model choices and controls

1. [Preparation](prepare.py) resamples the generated intensity volume to a 1 mm RAS grid. The seeded search takes the first fitting, connected 12–55 mL training annotation with all three labels. It checks the source digest, reorients axes and uses a whole-voxel translation with exact containment. No lesion scaling, clipping or MRI intensity transplantation occurs. Placement follows the approximate relative site and does not establish anatomical correspondence. This selects for moderate, contiguous lesions.
2. Both arms use the same illustrative normalized density. Initial values for necrotic, edematous and enhancing labels are 0.025, 0.18 and 0.80. A 1.25 mm Gaussian smooths interfaces before resetting necrosis and masking exterior voxels. The background anatomy remains fixed. Brightness supplies a scalar diffusion proxy between 0.03 and 0.12 mm²/day. The support includes some fluid spaces. It lacks validated tissue classes, tract directions and mass effect.
3. [The solver](growth.py) advances $\partial_t c = \nabla\cdot(D\nabla c) + \rho c(1-c)$, with baseline $\rho=0.025$ per day. Equal and opposite face fluxes use harmonic means and zero flux through the outer mask. Both arms share the same stability bound, two explicit diffusion substeps per day in this configuration and an exact logistic reaction per substep.
4. The CA updates 4 mm cubic patches synchronously once a day. Occupancy, the six face neighbors and seeded randomness drive switching. Migration multiplies $D$ by 1.5 and $\rho$ by 0.5. Proliferation reverses the factors. Only the PDE moves and grows density. Each patch represents a local regime shared by many cells. The ensemble uses seeds 42–49 and retains the first trajectory plus online summaries.

The Spark run was replayed from generation with the same seeds. The saved comparison arrays matched byte for byte. Setting `--contrast 0 --ensemble 1` on [growth.py](growth.py) also reproduced the baseline exactly on CUDA at every saved time. [The independent checker](verify.py) verifies the inputs, day-zero equality, field bounds, exterior zeros, volume, integral, Dice and mean absolute error. It recomputes ensemble volume statistics from the saved curves. It cannot reconstruct discarded voxel trajectories.

**A larger simulated region cannot establish better prediction.** The switching rule can change average rates as well as local shape. A stronger control would preserve the daily mix of states while randomizing their locations. A predictive comparison would also need unseen, dated follow-up images. The eight seeds quantify only variability from this automaton on one composite. The paired Dice compares two simulations. No clinical ground truth was used.

## Test without BraTS or a GPU

From the repository root, use a Python environment with NumPy, SciPy, NiBabel, PyTorch, scikit-image, Pillow, Matplotlib, usd-core and pytest.

```bash
python -m pytest -q glioma_twin
```

The synthetic tests cover placement and orientation, diffusion conservation, analytic reaction, blocked flux, reproducibility, zero contrast, archive tampering, camera geometry, time samples, relative texture paths and invalid frames. CPU-only runs skip the CUDA parity test. The Spark script runs the solver tests in the NVIDIA container and scene and audit tests in the host environment. OpenUSD export and RTX capture use separate processes to isolate USD libraries.
