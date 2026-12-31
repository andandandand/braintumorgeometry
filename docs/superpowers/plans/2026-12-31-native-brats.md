# Native BraTS comparison implementation plan

**Goal** — Run the ten matched training lesions in their own anatomy and compare them to the frozen ten-host experiment.

**Design** — Preserve observed coordinates on the 1 mm image grid. Reuse the four-arm CUDA solver and independent NumPy audit. The [native anatomy proposal](../../glioma-digital-twin.md#what-to-build-from-a-real-brats-case) motivates a sensitivity check on unknown tissue within the lesion.

**Constraints** — Use only the read-only training view. Keep all identifiers, images, measurements, archives and rendered reports private. Keep all ten cases, their order, and existing model and seed settings.

## Preparation and review

- [x] Test lossless orientation, physical grid checks, exact lesion matching, missing support, exclusion of abnormal signal, and unavailable contralateral tissue in `glioma_twin/test_prepare_native.py`. Implement `prepare_native.py` and check its day-zero densities against the translated reference.
- [x] Test and run `solve_native.py` via `run_native.sh`. Compare one optimized run against the dense reference. Audit all archives, first-draw fields, daily rate matching and endpoint counts with `check_cohort_case.py`.
- [x] Run a sensitivity check changing only the T1-based diffusion proxy inside the original whole lesion. Keep geometry, density, masks, calibration, models and draws fixed.
- [x] Test `native_stats.py` for completeness and matched aggregation. Compare each lesion to its ten-host mean and range at day 56. Resample ten lesions as pairs, hold the hosts and draws fixed, and count local-minus-regional reversals using exact voxel totals.
- [x] Generate the offline comparison with `native_report.py`. Verify displayed values against archived outputs. Review both preprocessing choices and document limitations before publishing code alone.
- [x] Lead with both 3D brains and tumors, and keep each optional axial slice alongside its 3D view. Verify linked controls and all 200 simulated volumes.
