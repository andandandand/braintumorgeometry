# MICCAI M02 · BraTS access and GPU check

*27 December 2026 · [Study plan](superpowers/plans/2026-12-27-miccai-2027.md) · [M02](https://github.com/users/andandandand/projects/20/views/1?pane=issue&itemId=358819904)*

**The labeled adult glioma archive is accessible and a synthetic 3D U-Net step fits the DGX Spark.** Full staging, image quality control and the patient split are still pending. This check covers BraTS 2023 adult glioma (GLI) only.

## What was checked

Synapse reported download permission for both version 1 archives. Authenticated byte-range reads verified the ZIP directories. The table counts nonempty entries by case and modality. No new MRI payloads were downloaded. Sizes after extraction retain NIfTI gzip compression.

| Official archive | Four-channel cases | Segmentations | ZIP | Extracted |
|---|---:|---:|---:|---:|
| [Training](https://www.synapse.org/Synapse:syn51514132) | 1,251 | 1,251 | 12.27 GiB | 12.47 GiB |
| [Blinded validation](https://www.synapse.org/Synapse:syn51514110) | 219 | 0 | 2.20 GiB | 2.23 GiB |

Each case has T1 native, contrast-enhanced T1, T2 and FLAIR entries. Neither index contained duplicate case-modality entries. The index establishes presence and size. File integrity and spatial correspondence still require verification after staging. Derive the internal holdout from the labeled archive. The challenge validation archive has no reference masks for the paired analysis.

The [development study](../split-loss/brats/README.md) already has 20 complete five-file sets on the Spark. All 100 files matched the local SHA-256 manifest and the training ZIP directory by name, length and CRC. NiBabel found identical effective affine matrices within each case despite differences in header codes. All 100 headers had 240 × 240 × 155 voxels at 1 mm isotropic spacing. For splitting, remove all visits belonging to the development subjects before choosing one scan per remaining subject.

## Compute check

The installed NVIDIA PyTorch 25.11 container ran offline on one GB10 with CUDA 13.0. Two synthetic four-channel 96³ patches passed through a four-stage 3D U-Net (32, 64, 128 and 256 channels) with instance normalization, BF16 autocast, Dice, binary cross-entropy and the five-level [surface split loss](../split-loss/split_loss.py). Three AdamW steps completed with finite loss and checked gradients. Peak PyTorch allocation was **2.03 GiB** and peak reservation was **2.72 GiB**. No weights were saved.

This checks basic compatibility and memory at the proposed patch size. It omits real input loading, the additional boundary and size terms, whole-volume validation and checkpointing. Use M08 for the training budget. On the Spark, [CPU and GPU share memory](https://docs.nvidia.com/dgx/dgx-spark-porting-guide/1.0.0/optimization.html). CUDA free memory alone excludes much of the reclaimable OS cache.

## Before locking M02

- [ ] Confirm the [data-use and attribution requirements](https://www.synapse.org/Synapse:syn51156910/wiki/627000), local approvals and storage allocation. Keep credentials and temporary download links private.
- [ ] Stage the labeled archive in approved private storage. Retain compressed NIfTIs and limit scratch space. A full dense float32 cache of four channels at the pilot dimensions would require about 166 GiB for 1,251 cases before labels or checkpoints.
- [ ] Verify checksums, finite image data, label values, shapes, spacing and effective affines for every eligible case. Resolve duplicate scans, subject grouping and availability of center metadata. Verify all development visits are excluded.
- [ ] Save private manifest and split hashes, exclusion counts and a sealed test set. Check the planned patient and site separation before starting the main experiment.
