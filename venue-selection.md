# Where to submit the local surface split loss

*Venue search · 27 December 2026*

**Aim for MICCAI 2027 as a methods paper.** If the evidence by February is still limited to controlled changes in masks, I would choose a **MIDL 2027 short paper** for feedback and keep developing the full study for **Medical Image Analysis**. The deciding question is whether training with local surface splits preserves tumor geometry better than a much simpler comparison of surface area in corresponding boxes.

## What makes the submission competitive

The [synthetic study](split-loss/README.md) shows why location matters. Across 24 reflected shapes, global counts and moments stayed effectively unchanged, while local splits detected every reflection. But [the saved measurements](split-loss/results/report.json) also show that a simple [aligned L1 comparison](split-loss/phantoms.py) detects the seed-0 reflection **and** the swapped ridges that local splits miss. On the ridge pair, aligned L1 at 3 mm is 0.0626 and the split loss is below 10⁻¹². The useful distinction is which errors each detects. Their magnitudes have different scales.

Two MICCAI 2026 papers illustrate the audience. [HadBalance](https://papers.miccai.org/miccai-2026/0441-Paper0859.html) studies differentiable geometric priors for segmentation. [HiEDL](https://papers.miccai.org/miccai-2026/0457-Paper6475.html) isolates a boundary loss in 3D tumor segmentation and evaluates both overlap and surface agreement. The [2027 guidelines, §1](https://conferences.miccai.org/2027/en/PAPER-SUBMISSION-GUIDELINES.html) allow small proofs of concept for methodologically innovative work. The following is my suggested decision rule for this project.

1. **Train one 3D model on MRI.** Use patient-disjoint BraTS splits and the same training and tuning budgets. Compare a strong region and boundary baseline alone, then add global counts and moments, aligned multiscale surface L1, or local splits in separate runs. Use the same physical grids for each comparison. Perturbing reference masks tests the descriptor but cannot show a training benefit.
2. **Measure geometry independently.** Before testing, select a primary measure such as error in local roughness on thresholded meshes at held-out scales. Report paired patient-level intervals, surface Dice at a justified tolerance, HD95 in mm and a prespecified acceptable Dice loss. Test sensitivity to grid origin and report training time and peak memory. See the [prior-work review](novelty-review.md) for additional controls.
3. **Decide in early February.** If the split loss improves the independent measurement over aligned L1 without unacceptable overlap loss, lead with that result. If it ties or loses, the paired success and failure cases still support a short paper on what spatial losses can distinguish. Reserve growth claims for longitudinal validation.

## MICCAI 2027 dates and obligations

The [Society call](https://miccai.org/2026/12/01/call-for-papers-for-miccai-2027/) lists image segmentation and opens submissions on **4 January**. The [author guidelines, §§2–7](https://conferences.miccai.org/2027/en/PAPER-SUBMISSION-GUIDELINES.html) specify the following deadlines.

| Deadline at 23:59 Pacific | Berlin time | Action |
|---|---|---|
| 11 February 2027 | 12 February, 08:59 CET | Register the mandatory intention to submit with a real title, abstract, authors, conflicts and subject areas. File the reviewer application if needed. |
| 25 February 2027 | 26 February, 08:59 CET | Submit the full paper and any permitted supplement. The designated reviewer must have accepted the invitation and have reviewer access. |
| 26 February 2027 | 27 February, 08:59 CET | Finish reviewer profiles in CMT and the Toronto Paper Matching System. |

Identify a qualified coauthor to review early and check §4 for exemptions. Select medical image computing with brain, MRI and segmentation topics. Fit the proof, ablations and results into eight pages plus up to two reference pages. The supplement cannot carry extra proofs or results. If sharing code during double-blind review, anonymize both the link and the repository.

**Plan one submission at a time.** MICCAI prohibits substantially similar submissions elsewhere during review from 25 February to 11 June. Separately, §5 counts peer-reviewed work accepted for publication that exceeds three pages **including references** as prior publication. A three-page MIDL short paper plus references could qualify even outside formal proceedings. For a later journal extension, cite the conference paper, identify the new work and check the journal and Springer terms.

## Other conference options

| Venue | Submission status | When to choose it |
|---|---|---|
| [MIDL 2027](https://2027.midl.io/call-for-papers) | [Short-paper deadline pending](https://2027.midl.io/important-dates). Three pages excluding references, no appendices, [outside PMLR](https://2027.midl.io/author-instructions). Full papers closed 11 December 2026. | Best early feedback. The call welcomes limited validation and negative results. Pair the reflection and ridge cases with a small training experiment if available. |
| [IEEE ICIP 2027](https://2027.ieeeicip.org/call-for-papers/) | [31 March 2027, 23:59 anywhere on Earth](https://2027.ieeeicip.org/important-dates/). Five technical pages plus an optional references page. | Later full-paper alternative **if skipping MICCAI**. Emphasize multiresolution 3D processing and robustness to voxel spacing. The deadline precedes MICCAI decisions. |
| [IEEE ISBI 2027](https://biomedicalimaging.org/2027/) | One-page poster abstract by 1 February 2027, 23:59 US Eastern. The regular track closed 2 November 2026. | Early discussion with biomedical imaging researchers. The [call](https://confcats-event-sessions.s3.us-east-1.amazonaws.com/isbi27/isbi27-cfp_web-05.pdf) specifies no archival poster publication and bars concurrent review. |
| [ShapeMI at MICCAI](https://shapemi.github.io/) | Only the 2026 call was verified. | Best specialist workshop to watch for 2027. The grid dependence and failure cases suit its focus on shape analysis. |
| [IPMI 2027](https://2027.ipmi-conf.org/) | Full submissions closed 14 December 2026. | Strong mathematical fit for the invariance analysis, unavailable this cycle. |

## Q1 journals for the segmentation study

All three are Q1 in the same [2025 SCImago category, Radiological and Ultrasound Technology](https://www.scimagojr.com/journalrank.php?category=3614). Ranks are out of 67 journals. These are SJR quartiles. An institution that requires Clarivate JCR should verify that edition separately.

| Journal | SJR rank | Best version of the paper |
|---|---:|---|
| [Medical Image Analysis](https://www.sciencedirect.com/science/journal/13618415/publish/guide-for-authors) | 2 | **First choice.** Add an independent cohort and assess whether geometry measurements remain reproducible across readers or sites. [CF-Loss](https://pubmed.ncbi.nlm.nih.gov/38320370/) is a close precedent for testing the measurements derived from a segmentation. Prepare the required Statement of Significance. |
| [IEEE Transactions on Medical Imaging](https://ieeetmi.org/key-criteria-for-publication/) | 3 | Choose for a general technical advance with a precise characterization of invariances, efficiency and transfer to a second task. For a conference extension, follow the [author instructions, §1.6](https://ieeetmi.org/authors-instructions/) and [overlap checklist](https://ieeetmi.org/submission-checklist/). |
| [Computerized Medical Imaging and Graphics](https://www.scimagojr.com/journalsearch.php?q=23607&tip=sid) | 10 | Choose for a focused, well-validated brain MRI study. [LCBTS-Net](https://pubmed.ncbi.nlm.nih.gov/41734696/) is a recent 3D brain tumor segmentation example. |

**Separate option for a review of tumor interface physics.** [Physics of Life Reviews](https://www.sciencedirect.com/journal/physics-of-life-reviews/publish/guide-for-authors) generally commissions reviews but accepts proposals of about 1,000–2,000 words. Its [2025 SJR ranking](https://www.scimagojr.com/journalsearch.php?clean=0&q=13017&tip=sid) is Q1 in Agricultural and Biological Sciences (miscellaneous). A strong proposal would examine which growth-model predictions can actually be distinguished from image-derived boundary measurements.
