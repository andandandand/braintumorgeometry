# BraTS 2023 adult glioma cohort

27 December 2026 · [M02](https://github.com/users/andandandand/projects/20/views/1?pane=issue&itemId=358819904) · [Study design](superpowers/plans/2026-12-27-miccai-2027.md) · [Access and compute checks](miccai-2027-access.md)

**The locked cohort contains 1,113 patients across 23 institutions.** The three partitions share no patients or institutions. None of the six institutions represented in the pilot appears in the test set.

| Partition | Patients | Institutions | Compressed files |
|---|---:|---:|---:|
| Training | 779 | 5 | 3,895 |
| Validation | 111 | 5 | 555 |
| Test | 223 | 13 | 1,115 |
| Total | 1,113 | 23 | 5,565 |

### Audit results

- The archive size and MD5 matched Synapse. All 1,251 scans from 1,133 patients had four MRI channels and a segmentation. All 6,255 files passed the automated checks below. No uncompressed NIfTIs were written.
- All 100 files used in development matched their counterparts in the archive. We excluded all 22 visits of those 20 patients, then 116 later visits of other patients. No scan failed QC and no two subjects shared an exact MRI channel.
- A second run reproduced the lock byte for byte. An independent verifier rehashed all 6,255 stored files and checked the assignment, exclusions and institution boundaries. An offline container mounted exactly 4,450 training and validation files read-only, with no test or development scans.
- The site split produced larger median whole-tumor volumes in validation and test than in training. We retained the original allocation. Report the distribution shift and account for clustering by site when interpreting results.

## Cohort definition

Use only the [labeled GLI training archive](https://www.synapse.org/Synapse:syn51514132), version 1. The challenge validation set has no public reference labels. Both the internal validation and test cohorts therefore come from the training release.

The [organizers describe the final three digits](https://www.synapse.org/Synapse:syn51156910/discussion/threadId=10209) as an acquisition time point. Group visits by the preceding identifier. Join the [official mapping](https://www.synapse.org/Synapse:syn51615438) on its BraTS2023 column and use the originating institution in column H. Require one match per scan and a consistent site across each patient's visits.

Exclude every visit of the 20 patients used in the [perturbation study](../split-loss/brats/README.md) and [U-Net pilot](../split-loss/cv/README.md). Check for exact voxel duplicates after decoding, including across subjects and visits. Quarantine subjects with identical four-channel scans under different identifiers. Keep the lowest numbered eligible time point for each remaining patient. The independent audit rejects even a single MRI channel duplicated across cohorts.

Assign whole sites to minimize the sum of squared deviations from 70%, 10% and 20% of eligible patients. Use seed 2027 for ties. Require at least three sites each for validation and test. Bar all sites represented in the pilot from test. Use patient counts alone to allocate sites. Inspect tumor size distributions once after assignment and keep the allocation fixed. The resulting test is an internal holdout by institution.

## Reproduce the checks privately

Use an authorized account and follow the [data-use, acknowledgment and citation terms](https://www.synapse.org/Synapse:syn51156910/wiki/627000). Keep the original ZIP, site mapping, images, identifiers, per-case outputs, private logs and all manifests outside public version control. The staging run used Python 3.13.15, NumPy 2.2.6 and NiBabel 5.5.0.

In an owner-only directory, save the two authenticated Synapse downloads as `training.zip` and `site-mapping.xlsx`. Compare each with the corresponding Synapse file metadata. Save the archive metadata in `source.json` with `entity` set to `syn51514132`, integer `version` 1, integer `size` in bytes and the original `md5` from Synapse. Keep the unchanged development manifest separately. Never include a token or download URL in the metadata.

From the repository root, set `ROOT` to that private directory and `PILOT` to the private development manifest. Run staging and inspect the aggregate report before locking.

```sh
umask 077
python split-loss/brats/stage_training.py --root "$ROOT" --workers 8
cat "$ROOT/qc.json"
```

Staging verifies the archive size and MD5, ZIP entry CRCs and gzip streams. It preserves the original compressed bytes and decodes each volume in memory. It checks all five files for finite values, 240 × 240 × 155 dimensions, 1 mm spacing and agreement of the physical grids within 0.01 mm at the corners. It flags conflicting coded transforms, missing signal, repeated channels, empty masks and labels outside 0–3. These are automated integrity and geometry checks. They cannot establish annotation accuracy or rule out every registration error.

```sh
python split-loss/brats/lock_splits.py --manifest "$ROOT/manifest.json" \
  --development "$PILOT" --out "$ROOT/splits"
python split-loss/brats/verify_cohort.py --root "$ROOT" \
  --development "$PILOT" --training-view
sha256sum "$ROOT/splits/lock.json"
```

Rerun the lock command to compare every output byte with the original. The verifier independently checks the cohort selection and pilot hashes, walks the image tree, rehashes the compressed files and verifies the train and validation hard links. Save the lock digest in a separate private receipt. Treat any difference as an audit failure.

Mount **only** `$ROOT/training-input` read-only for model development. The view contains training and validation manifests and their compressed files. Keep the archive, test data, exclusions and full manifest outside that mount. The owner of the storage account still has access to the parent directory. Record any independent handoff and the applicable institutional determination privately.
