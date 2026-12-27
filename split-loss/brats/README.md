# BraTS whole-tumor perturbation study

This study evaluates segmentation losses on controlled changes to 20 annotated 3D tumors. No network is trained. The study measures which errors a descriptor distinguishes and where it assigns a penalty. A larger penalty has no inherent clinical meaning.

The [full training cohort and split audit](../../docs/miccai-2027-cohort.md) covers the separate MICCAI study. It excludes all visits of these 20 development patients.

## Study design

Use the [BraTS 2023 adult glioma training archive](https://www.synapse.org/Synapse:syn51514132) through an authorized Synapse account. Follow the [access, attribution and citation terms](https://www.synapse.org/Synapse:syn51156910/wiki/627000). The study uses only ground-truth segmentations, with all nonzero labels combined as whole tumor. There are no images, masks, patient-specific measurements or access credentials in the repository.

The source cohort was selected by sorting the available case IDs, keeping the first scan per subject, and sampling 20 distinct subjects with Python's random.Random(2023). The input manifest must contain a cases array. Each record has a case_id and files array. The segmentation entry has modality set to seg plus a relative path and sha256. Confirm authorization before obtaining these files.

Reorient to canonical axes without interpolation. Center the reference bounding box once in a zero-filled 192 mm cube with 1 mm voxels. All variants share that transform. Compute six nested refinements from 96 to 3 mm. Repeat after shifting **both** fields by (3, -5, 7) mm in z, y, x order. Check that the shift loses no foreground. The second grid tests sensitivity to alignment, with no change in pairwise overlap.

There are 24 comparisons per subject per grid.

- The six controls are identity, left-right reflection, erosion by 2 mm, erosion followed by reflection, dilation by 2 mm and Gaussian smoothing with 2 mm standard deviation followed by a 0.5 threshold. The morphological radius is Euclidean.
- Nine translations use 1, 2 and 4 mm along each axis.
- Each translation has a focal counterpart. Choose opposing surface anchors along the same axis. Add a bump near one anchor and remove a dent near the other. Rank candidates within 12 mm of the surface by squared distance to the anchor plus twice the squared distance to the opposite class. The number added and removed equals the translation's false positive and false negative counts. These edits match volume and Dice exactly. Matching these statistics does not constrain surface area, maximum displacement or topology.

The global losses average unit-transition Huber penalties on log soft counts and log normalized moments of orders 2 and 3. The same six area grids feed the [local split implementation](../split_loss.py) and an aligned control, the mean over levels of L1 distances between corresponding globally normalized area vectors. The split term sums discrepancies within each level, then averages over levels. All methods use the same centered finite differences. No raw loss magnitudes are compared across different methods.

The reflection test checks a specific invariance. A centered reflection permutes all box masses, so global descriptors coincide up to rounding. Aligned pooling is also spatially sensitive. The second grid breaks the exact symmetry. The paired focal test asks how often a localized edit produces a larger score than the matched shift. A tie within 1e-12 gets half weight. Average the 18 observations within a subject, then bootstrap 20 subjects with replacement 10,000 times for percentile intervals. Never treat the 360 paired readings as independent subjects. Localization measures the fraction of the finest level's penalty assigned to 6 mm boxes containing at least one changed voxel. These maps do not measure gradient magnitude.

## Run on a DGX Spark

Use an installed NVIDIA PyTorch 25.11 container and uv for NiBabel. Run from the split-loss directory with absolute paths to the licensed data and a private output directory. Set UV if the executable is outside PATH. The GPU container is offline, with source and original data mounted read-only. ReportLab and MLflow are optional host-side dependencies.

~~~sh
export BRATS_DIR=/absolute/path/to/GLI
export STUDY_OUT=/absolute/private/path/to/study
bash brats/run.sh run
bash brats/run.sh report
python brats/atlas.py "$STUDY_OUT"
python brats/log_mlflow.py "$STUDY_OUT" --uri "$MLFLOW_TRACKING_URI" --revision "$(git rev-parse HEAD)"
~~~

The report creates aggregate summary tables, a cohort plot, and a private figure per subject. Each figure fixes the axial slice for each pair at the maximum combined number of changed voxels. Both maps in a pair share the same scale. The displayed example is the subject closest to the median centered mirror split loss. The PDF contains an overview, methods, attribution and all 20 examples.

The MLflow logger uses a four-file allowlist for aggregate summaries, cohort figure and environment information. It reads metrics and artifact checksums back from the specified server. Keep the case-level CSV, packed masks, individual panels and PDF in private storage. Use a new output directory for each independent run.
