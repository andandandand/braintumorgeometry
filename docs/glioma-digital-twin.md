# Can a glioma digital twin predict the next scan?

*29 December 2026 · [Project card](https://github.com/users/andandandand/projects/20/views/1?pane=issue&itemId=360715832) · Feasibility assessment and synthetic experiment*

**Build a research simulator of glioma in a particular brain. Reserve the term “predictive twin” for a model that updates from dated observations and improves forecasts on unseen visits.** The anatomy and visible lesion can be patient-specific now. The infiltration field, growth rate and local cell behavior remain hypotheses. A functional model of the entire brain, treatment selection and surgical planning fall outside the evidence.

The most informative demo would let a researcher fit several explanations to the same MRI, advance them together, then reveal a later scan. **Which regions of new abnormality did the models anticipate, and where were they confidently wrong?** Omniverse can make those differences visible. The scientific question is whether a local cellular automaton improves that forecast beyond simpler dynamics and measurement uncertainty.

## A result that changes the design

I ran the project's [spherical Fisher–Kolmogorov solver](../glioma_inverse/fisher.py) on a synthetic 2 mm Gaussian seed. The three rows below give **exactly the same modeled density field today**, even if every voxel could be measured perfectly. At the same density cutoff of 0.20, today's radius is 31.56 mm in each case.

| Scenario | Diffusivity D (mm²/day) | Proliferation ρ (1/day) | Assumed age (days) | Radius after 28 days | Change in enclosed volume |
|---|---:|---:|---:|---:|---:|
| Slow | 0.05 | 0.0125 | 800 | 32.83 mm | +12.5% |
| Middle | 0.10 | 0.0250 | 400 | 34.09 mm | +26.0% |
| Fast | 0.20 | 0.0500 | 200 | 36.64 mm | +56.4% |

![Three growth rates produce the same initial sphere. The middle trajectory appears to grow by 56.3% if the follow-up cutoff falls to 0.10 and shrink by 8.9% if it rises to 0.40.](glioma-scenarios.png)

**Two different ambiguities interact.** For the autonomous equation on fixed anatomy, multiplying both $D(x)$ and $\rho$ by $a>0$ and dividing age by $a$ preserves the current solution from a fixed seed. A future interval of 28 days then advances the original dynamics by $28a$ days. All three scenarios share $D/\rho=4$ mm² and $\rho T=10$. Even knowing the ratio exactly leaves the clock unresolved. See [Ezhov et al.](https://arxiv.org/abs/2111.04090) and the [project derivation](../glioma_inverse/METHODS.md).

Now hold the middle trajectory fixed. Lowering only the follow-up cutoff to 0.10 gives **+56.3%**, almost indistinguishable by volume from the fast scenario. Increasing it to 0.40 gives **−8.9%** despite ongoing growth. These are deliberately varied measurement rules, with no claim that clinical thresholds shift by this amount. Enclosed volume differs from integrated cell density.

There is a practical warning in the [DGX Spark inverse study](../glioma_inverse/README.md#sensitivity-to-mask-definitions). With the same compact network and synthetic tumors, changing test cutoffs from 0.70/0.20 to 0.80/0.10 increased mean absolute log error in $D/\rho$ from 0.0295 to 0.7976. Those were known-parameter simulations. The 110 real BraTS mask pairs supported reconstruction only. A [registered MRI–histology case](https://www.mdpi.com/2379-139X/7/4/55) also challenged the assumption that a FLAIR edema boundary follows a constant cell density. One case cannot supply a population calibration.

## What to build from a real BraTS case

1. **Keep the observed brain.** Use the co-registered precontrast T1, contrast T1, T2 and FLAIR volumes and original tumor subregions from the [BraTS 2023 training partition](miccai-2027-cohort.md). Preserve the full physical grid, multifocal lesions and small extensions. The existing ellipsoid fit discards those details. Our lock retained one visit for each of 1,113 patients, including 779 for training. Leave the 223 test patients sealed. Neither the excluded visit numbers nor the masks establish elapsed untreated time.
2. **Estimate the tissue the model needs.** Construct white matter, gray matter, ventricular and other cerebrospinal fluid (CSF) maps. Inspect their alignment around the lesion, where displaced or obscured tissue makes the anatomy least certain. Compare several plausible completions under the lesion, for example a lesion-masked atlas registration and [local inpainting](https://arxiv.org/abs/2305.08992). Label these as estimates. Conventional BraTS sequences do not supply individual fiber directions, so add tract anisotropy only with suitable diffusion data or as an explicit atlas sensitivity test.
3. **Represent uncertainty in the initial tumor.** Generate candidate viable-density fields in tissue with different infiltration lengths and soft observation rules. An enhancing rim, necrotic center and surrounding FLAIR signal are different observations. For example, permit low viability in necrosis and an edema contribution to FLAIR. Retain several candidates consistent with the masks. Never assign all whole-tumor voxels unit viability or require zero infiltration immediately outside them.
4. **Update from evidence.** Sample growth parameters from shared development-cohort priors. Propagate each candidate to the next dated visit. Weight candidates by agreement with the newly observed regions under the same prespecified observation model, then resample. Use region-level errors and measured annotation variability to avoid treating millions of adjacent voxels as independent evidence. If every candidate misses, flag model failure. Keep the forecast made before the update for scoring.

## Which dynamics deserve the extra complexity?

Use a conservative 3D finite-volume reference in fixed brain tissue $\Omega$. Let $c\in[0,1]$ be viable tumor density relative to carrying capacity. For local state $s$, solve

$$
\partial_t c=\nabla\cdot(D_s(x)\nabla c)+\rho_s c(1-c),
\qquad \mathbf n\cdot D_s\nabla c=0 \quad\text{on }\partial\Omega.
$$

| Candidate | Mechanism | What would justify it? |
|---|---|---|
| Tissue-dependent Fisher–KPP | One state. Vary diffusion by tissue, with shared fluxes between adjacent tissue voxels and no flux through excluded faces. | Establish how much directional growth follows from anatomy alone. Treat CSF exclusion and the white-to-gray diffusion ratio as assumptions. |
| **Two-state cellular automaton coupled to the PDE** | Each small tissue patch can favor migration (higher $D$, lower $\rho$) or proliferation (the reverse). Nearby states and local density influence switching. | Local persistence or clustering of growth may improve prediction of where the margin advances. Test whether random switching adds information beyond deterministic rules. |
| Cell-resolved automaton with nutrient PDEs | Individual cells move, divide or die. Continuous fields supply oxygen or other signals. | Consider for a separate experiment with microscopy or other independent measurements of these processes. Routine MRI cannot identify these rules at single-cell scale. |

**Give the PDE sole responsibility for moving and growing viable mass in the hybrid.** On each fixed physical patch, compute a switching rate $k_s$ from the previous density and fraction of tissue neighbors in the opposite state. For a frozen rate over $h$ days use a switch probability $1-\exp(-k_s h)$. Draw synchronously into a second buffer, then advance the PDE with those coefficients. A switch leaves $c$ unchanged. Keep switching parameters shared across patients initially. An MRI voxel represents a population. Rendering a cell at each lattice site would imply a resolution the data lack.

Fixed anatomy omits mass effect. A growing lesion can displace a ventricle, which can look like invasion in a stationary grid. Flag cases with large deformation and report their results separately. Add tissue mechanics only if serial displacement landmarks can constrain and test it. The [meningioma pressure experiment](../meningioma/README.md) used an open local domain and cannot be transferred directly to an enclosed brain.

This is a testable hypothesis with precedents. [Gevertz and Torquato](https://pubmed.ncbi.nlm.nih.gov/16938311/) coupled a brain tumor automaton to reaction–diffusion fields for angiogenesis. [Pham et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC3623708/) modeled migration and proliferation with continuous populations. Compare the stochastic model to both a deterministic switching rule and static random coefficients matched for spatial variation. A win over plain Fisher–KPP alone could simply reflect added heterogeneity. Even a forecast improvement would require independent cellular observations to establish the biological mechanism.

**Run a geometry experiment first.** On training brains, make equal-volume, equal-Dice errors at a narrow tissue passage near a ventricle and in open white matter. Repeat with several tissue maps, initializations, cutoffs and random seeds. At 7, 14 and 28 simulated days, measure the change in density beyond the passage, front displacement in mm and [local surface discrepancies](morphological-loss-terms.md). Compare the effect of error location with the spread due to each assumption. If the effect disappears under plausible registration or observation errors, report that limit before adding a new loss. This experiment measures simulator sensitivity.

## Where the NVIDIA tools fit

I checked [NVIDIA’s skills catalog](https://github.com/NVIDIA/skills) and the linked source revisions. The skills describe workflows. The following components would still need integration and testing.

| Component | Role and boundary |
|---|---|
| [MONAI](https://monai.readthedocs.io/en/stable/transforms.html#orientationd) and [nv-segment-ctmr](https://github.com/NVIDIA/skills/blob/6082b69f5fc93f713e7a5a59f6a54708e34bb82d/skills/nv-segment-ctmr/SKILL.md) | Use affine-aware preprocessing and nearest-neighbor resampling for categorical labels. The optional [brain model](https://huggingface.co/nvidia/NV-Segment-CTMR) expects skull-stripped, normalized standard T1 and has noncommercial academic weight terms. Review its anatomical labels under tumor distortion. Retain BraTS tumor annotations. |
| [NVIDIA Warp](https://nvidia.github.io/warp/latest/user_guide/programming_model.html) | Candidate CUDA kernels for masked face fluxes and stochastic neighborhood updates. Following [warp-eval](https://github.com/NVIDIA/skills/blob/6082b69f5fc93f713e7a5a59f6a54708e34bb82d/skills/warp-eval/SKILL.md), benchmark only once a representative 3D reference exists. Include compilation, transfers, synchronization, memory and full ensemble time. Speedup is unknown. |
| [PhysicsNeMo](https://github.com/NVIDIA/skills/blob/6082b69f5fc93f713e7a5a59f6a54708e34bb82d/skills/physicsnemo-discover/SKILL.md) | Learn a fast approximation for many repeated queries. Start with the deterministic PDE. For the hybrid, predict distributions or ensemble summaries and validate them against independent random seeds. A mean field can erase rare extensions. |
| [MONAI Physio](https://project-monai.github.io/monai-physio/api/usd/vtk_conversion.html) and [Omniverse Kit](https://docs.omniverse.nvidia.com/materials-and-rendering/latest/rtx_scientific_index.html) | Export ordered VTK surfaces as time-sampled OpenUSD. Use OpenVDB-backed USD volumes with RTX Scientific (IndeX) for continuous fields and slices. Calculate metrics on the original arrays. |

### A specific role for NV-Generate-MR-Brain

The linked [nv-generate-mr-brain skill](https://github.com/NVIDIA/skills/blob/main/skills/nv-generate-mr-brain/SKILL.md) generates synthetic **image-only** NIfTI volumes. The [pinned wrapper](https://github.com/NVIDIA/skills/blob/6082b69f5fc93f713e7a5a59f6a54708e34bb82d/skills/nv-generate-mr-brain/scripts/run_mr_brain.py) exposes controls such as modality, dimensions, spacing, seed and sampling settings. Its [upstream MR inference path](https://github.com/NVIDIA-Medtech/NV-Generate-CTMR/blob/da438fec6484cdb6f421f8c7051d954ebefff730/docs/inference.md) has no input for a baseline patient volume, simulated tumor concentration or tumor mask. The listed contrasts omit post-gadolinium T1. A fixed seed does not guarantee anatomical registration between contrasts or visits.

**Use it once per synthetic anatomy.** Generate a skull-stripped T1, review and segment it, freeze the anatomy, then vary tumor location and growth rules on that fixed domain. Display the tumor fields as overlays. This can test the viewer and solver without exposing a patient. A public example should use procedural tumors and reviewed synthetic anatomy only. In the private real-data experiment, preserve the actual BraTS anatomy. A real tumor mask transplanted into a generated brain loses its original relationship to ventricles and tissue pathways.

**Test whether the patient's own anatomy earns its place.** In a private longitudinal study, keep the same initial lesion and compare propagation on the patient's estimated tissue maps, a registered population atlas and several generated anatomies registered to the same frame. Match lesion location and approximate distance to CSF, reject anatomically impossible placements and report rejection rates. Keep the forecast horizon, growth priors and scoring space fixed. A tie would weaken the case for detailed personalization. A win only against synthetic brains could reflect generator artifacts, which is why the atlas control matters.

**If the aim is simulated follow-up MRI**, a separate conditional image model must preserve observed anatomy while responding to the evolving fields. [TumorFlow](https://papers.miccai.org/miccai-2026/paper/4612_paper.pdf#page=8) already combines Fisher–Kolmogorov, tissue maps, a MAISI autoencoder and longitudinal MRI synthesis. In the real LUMIERE examples on page 8 the authors fit concentration independently at each visit. That tests synthesis given information from those visits. A stronger experiment would withhold the target visit entirely. Score the underlying forecast first, then test whether the renderer invents lesions, suppresses new foci or changes uninvolved anatomy. Generated scans must never become observations in the update loop.

### What the Omniverse demo should show

Start with cached time points. Link three views by slice position, camera and elapsed days. Show the observed MRI with label outlines, the PDE and hybrid predictions with a common color scale, and a disagreement map. Let the researcher switch between uncertainties from segmentation, tissue maps, rates and automaton randomness. Show the fraction of simulations reaching each voxel as *scenario frequency* until calibration has been demonstrated. Save the forecast, then reveal the actual next scan and mark missed and falsely predicted regions.

Keep the numerical solver independent of the viewer. If interactive recomputation becomes useful, [NVIDIA’s viewer integration guide](https://github.com/NVIDIA/skills/blob/6082b69f5fc93f713e7a5a59f6a54708e34bb82d/skills/omniverse-realtime-viewer/references/realtime-sim-integration/README.md) suggests a worker that publishes completed states and a viewer that retains the last valid frame. Discard old results after the case or settings change. The display frame rate must never set biological time.

Test left/right, lengths, voxel centers and irregular visit intervals with an asymmetric phantom. [MONAI Physio transforms LPS millimeters to a Y-up frame in meters](https://project-monai.github.io/monai-physio/api/usd/vtk_to_usd_lib.html). Apply the same mapping once to meshes, volumes and landmarks. Check [Kit and driver support](https://docs.omniverse.nvidia.com/dev-guide/latest/common/technical-requirements.html) and the volume extension on the chosen machine before committing to a deployment. Retain a slice viewer for independent verification. Keep patient scans, meshes, OpenVDB files, USD assets, screenshots and logs in the authorized private environment.

## What would count as a successful twin?

**Untreated growth.** Seek existing, dated presurgical scans without intervening antitumor therapy. With two scans, a model with frozen population parameters can forecast the second from the first. Fitting the interval consumes that test. For a patient-specific update, assimilate the second and reserve a third. [Feucht et al.](https://doi.org/10.1093/noajnl/vdae053) found only 13 of 749 screened patients with at least three eligible preoperative MRIs. Never delay care to collect a trajectory.

**A feasible, separate test under treatment.** [CFB-GBM v4](https://www.cancerimagingarchive.net/collection/cfb-gbm/) contains 264 treated glioblastoma patients. The [data paper](https://www.melba-journal.org/pdf/2026:038.pdf#page=5) describes postoperative imaging before chemoradiotherapy and follow-ups near months four and six. A [published analysis](https://www.mdpi.com/2072-6694/18/23/3905) retained 107 triplets under its criteria, with automated contours at both follow-ups. Recount eligible cases, report who lacks follow-up and obtain independent blinded human contours for both follow-ups in a subset. The cohort includes only deceased patients.

**The imaging inputs change.** Table 3 lists zero baseline scans in the standard T1 category, with T1-GE listed separately. Use the same reviewed lesion-masked atlas workflow based on available T1-Gd and FLAIR for all models instead of silently substituting contrast T1 into the NVIDIA brain model. The gross tumor volume (GTV) target combines enhancing and necrotic regions. It excludes the surrounding edema included in BraTS whole tumor.

The untreated PDE cannot represent treatment response. For this test, reset the domain at surgery, model the cavity, add a shared treatment-dependent loss term and allow for transient treatment-related MRI changes. Use only treatment history and plans known at prediction time. Document missing dose, steroid and intervention information. Examine the [first 12 weeks after radiotherapy](https://pubmed.ncbi.nlm.nih.gov/37774317/) separately because pseudoprogression can resemble growth. If treatment timing is too incomplete, restrict the claim to forecasting an MRI label under observed care. Neither outcome identifies the effect of changing therapy.

1. **Freeze the test.** Split by patient before fitting. Use outer patient folds with all tuning inside the development folds, then seek a separate site. Initialize at visit one, update at visit two and save the predicted trajectory before revealing visit three. Score at its actual elapsed time. Only for scoring, align the target to a frozen earlier frame using stable anatomy. Avoid deforming away true expansion. Exclude future scans from all forecast inputs and preprocessing.
2. **Measure the value of the update and the automaton separately.** Compare against last-mask persistence, time-adjusted radial extrapolation, a model initialized from the latest scan alone, tissue-aware PDE, deterministic switching, static heterogeneity and the hybrid. Give comparable models identical historical inputs, observation rules and fitting budgets.
3. **Score newly visible regions.** Pass each draw through the frozen MRI observation model and average the predicted visit-three GTV membership probabilities. Use the squared difference from the observed binary label, averaged per patient within an outer band around the visit-two GTV. This is a Brier score. Fix the band in millimeters on development cases. For empty visit-two masks, report new foci across the brain separately. Also report missed distant foci, absolute error in volume change (mL), surface distance where defined, interval coverage and width, and failures. Whole-mask Dice can reward copying the last lesion.
4. **Drop the automaton if it adds no reproducible value.** Select the strongest simpler comparator inside each development fold. Set a minimum improvement from repeat-contour and registration variability before testing. Require the paired patient-bootstrap interval for improvement over that comparator to clear the margin without worsening calibration or distant misses. Repeat with new random seeds. If inconclusive, retain the simpler model and report the uncertainty.

[Hormuth et al.](https://pubmed.ncbi.nlm.nih.gov/40716653/) used serial MRI during chemoradiation in 21 patients to separate calibration from later forecasts. For a different question, [PREDICT-GBM](https://pmc.ncbi.nlm.nih.gov/articles/PMC13558737/) benchmarks coverage of later recurrence at matched target volume in 243 patients. That spatial ranking test cannot establish when untreated growth occurs. [BraTS 2024 post-treatment GLI](https://arxiv.org/abs/2405.18368) can help segment postoperative anatomy. Keep each endpoint and its labels separate.

## Engineering checks before spending GPU time

- **Reference solver.** With growth off, verify conservation and zero leakage into disconnected compartments. With diffusion off, match the analytic logistic curve. Check bounds without clipping. Equal state coefficients must recover the PDE baseline. Rotate the anatomy, refine space and time, and hold the automaton patch size fixed in millimeters to expose lattice artifacts.
- **Compute budget.** One float32 field on the 240 × 240 × 155 grid occupies about 34 MiB. Saving 64 realizations at 29 times already takes about 62 GiB for one scalar. Stream summaries and save selected trajectories. This arithmetic excludes network activations and solver buffers. Benchmark one device before considering distributed training.
- **Surrogate.** Compare unseen anatomies, front positions, integrated density, barrier leakage and uncertainty calibration. Include training and generation costs in the break-even calculation. In the [separate synthetic meningioma experiment](../meningioma/README.md#physicsnemo-on-the-dgx-spark), a 0.963 Dice still concealed an edge width of 3.95 versus 4.38 mm. That Spark container ran PhysicsNeMo 1.3.0. Test newer libraries in isolation.

### Reproduce the synthetic numbers

Run from the repository root with NumPy and PyTorch. The solver uses dimensionless length $r/\sqrt{D/\rho}$ and time $\rho t$. Halving the radial step from 0.05 to 0.025 changed the four tabulated radii at cutoff 0.20 by less than 0.001 mm. This checks numerical stability in the spherical example only. No patient data, GPU training or Omniverse session were used for this calculation.

```python
from glioma_inverse.fisher import contours

for h in (0.05, 0.025):
    r = contours([2.0], [10.0, 10.35, 10.70, 11.40],
                 h=h, levels=(0.10, 0.20, 0.30, 0.40))[0]
    change = 100 * ((r / r[0, 1])**3 - 1)
    print(h, r[:, 1], change[1:, 1], change[2, :])
```

### PhysicsNeMo reading order

1. Compare a [3D Fourier neural operator](https://github.com/NVIDIA/physicsnemo/blob/867625f64bb75387c1b102adc1763f1326fd4a91/physicsnemo/models/fno/fno.py#L60-L155) and [3D U-Net](https://github.com/NVIDIA/physicsnemo/blob/867625f64bb75387c1b102adc1763f1326fd4a91/physicsnemo/models/unet/unet.py#L710-L796) on the same initial field, tissue maps, rates and elapsed time. Query each horizon directly. [Weidner et al.](https://proceedings.mlr.press/v315/weidner26a.html) demonstrate how such a differentiable approximation can accelerate inversion.
2. Choose storage independently. [NumpyReader](https://github.com/NVIDIA/physicsnemo/blob/867625f64bb75387c1b102adc1763f1326fd4a91/physicsnemo/datapipes/readers/numpy.py) suits small NPZ fixtures. [HDF5Reader](https://github.com/NVIDIA/physicsnemo/blob/867625f64bb75387c1b102adc1763f1326fd4a91/physicsnemo/datapipes/readers/hdf5.py) supports indexed simulation arrays.
3. For regular sequences, the [3D Gray–Scott example](https://github.com/NVIDIA/physicsnemo/blob/867625f64bb75387c1b102adc1763f1326fd4a91/examples/cfd/gray_scott_rnn/gray_scott_rnn.py) uses a recurrent model and custom HDF5 dataset on one GPU. Reuse its organization. The [brain anomaly example](https://github.com/NVIDIA/physicsnemo/blob/867625f64bb75387c1b102adc1763f1326fd4a91/examples/healthcare/brain_anomaly_detection/README.md) solves a different problem in 2D acoustics.
