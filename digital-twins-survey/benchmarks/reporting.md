# Reporting a brain tumor digital twin

Use one checklist per intended decision. Record **reported**, **missing** or **inapplicable** for each domain, with an evidence location and a reason for each exception. These proposed checks have not undergone consensus validation or clinical qualification. They do not produce an overall score.

[Benchmark tasks](tasks.csv) contains one row per question in the manuscript. Each primary metric is an example to select or replace before inspecting outcomes. Use the same definition and units in every comparison. The vertical bar separates entries within a CSV cell. A falsifying case illustrates a way the claim could fail.

## Fifteen reporting domains

| No. | Domain | Question for the study team | Verification hook |
|---|---|---|---|
| 1 | Clinical objective | Who will use the prediction, when, and which action or endpoint could change? | Match an eligibility rule, decision time, horizon, comparator and minimum useful difference to a dated protocol. |
| 2 | Observations | Which images, clinical events and treatments were actually known at the landmark? | Compare acquisition and result-availability times with the prediction log. Mask everything returned later and rerun. |
| 3 | Anatomy | In which physical frame are tissue, barriers, the cavity and critical structures represented? | Check landmarks, orientation and spacing in millimeters, then repeat scoring with an alternative transform or contour. |
| 4 | Biology | Which cell populations and microenvironmental processes have independent support? | Link each latent component to a measurement or remove it and repeat the held-out comparison. |
| 5 | Molecular data | Which assay, sampled region, quality measure and result date informed the model? Was the value measured or inferred from images? | Trace a specimen to its reported result. Repeat the imaging-only, measured-assay and image-derived proxy comparisons in the same eligible people. |
| 6 | Mathematical model | What are the state variables, units, dynamics, treatment effects and observation rules? | Supply equations, initialization, boundary conditions and a limiting case with an expected solution. |
| 7 | Personalization | Which parameters or states change per person and per visit? Which remain population estimates? | Replay one update from a saved prior. Verify the archived prediction predates disclosure of the next observation. |
| 8 | Identifiability | Which combinations can the available measurements distinguish? | Show competing fits, profile likelihoods or posterior dependence. Vary priors and test recovery under an alternative generator. |
| 9 | Numerical methods | How are the equations solved, approximated and checked? | Refine the grid and time step, vary tolerances, compare surrogates with the reference solver and retain convergence failures. |
| 10 | Uncertainty | Which measurement, process, parameter and model uncertainties reach the final decision? | Check empirical interval coverage together with width by horizon and site. Report how often joint draws reverse a plan ranking. |
| 11 | Validation | Which people, institutions, visits and labels remained independent through pretraining and testing? | Audit split manifests, cross-collection overlap, thresholds, missingness and patient-level denominators. Mark unresolved overlap as unknown. |
| 12 | Treatment and causal assumptions | What separates the planned and delivered courses? What supports inference for an alternative action? | Align eligibility, assignment and follow-up. Document deviations, action support, confounders, censoring and sensitivity to unmeasured differences. |
| 13 | Computational cost | Can the whole process finish before the decision? | Time ingestion through clinical review on specified hardware. Record memory, uncertainty draws, failed runs, retries and late results. |
| 14 | Reproducibility | Can an independent team replay the same analysis without disclosing patient information? | Supply versioned code, environment, seed, split logic and synthetic inputs with expected outputs. Keep identifiable data and crosswalks under access controls. |
| 15 | Clinical safety | When must the system abstain and who reviews an unsafe or deteriorating prediction? | Test a missing scan, incompatible update and infeasible plan. Log fallback, overrides, site drift, adverse outcomes and responsibility for suspension. |

## Matched evaluation record

For B1–B5, retain one row per eligible unit, origin, horizon, model and metric. Keep the roster even when a model fails. Use opaque local identifiers and release only governed aggregates or synthetic examples.

```csv
task_id,unit_id,site,split,origin_day,horizon_days,tolerance_days,model_id,version,inputs_as_of_day,exposure_id,reference_id,metric,unit,value,status,reason
```

1. **Lock eligibility.** Use elapsed days from a common clinical anchor. Choose the target visit within the tolerance by a rule fixed before fitting. Use zero horizon for same-time reconstruction. Keep all visits, lesions and samples from each person in one split. For B2 group repeated noise draws by simulated patient.
2. **Freeze the comparison.** Hold eligible cases, origin, target, treatment information and compute budget fixed. Vary only the input or method being tested. In B3 and B5, score the saved forecast before updating it. Label analyses conditioned on a later delivered treatment separately.
3. **Pair and summarize.** Match rows across methods by task, unit, origin, horizon, reference, exposure and metric. For a loss, subtract the candidate value from the comparator value. Reverse that subtraction for a higher-is-better metric. Average differences over eligible origins within each person, then weight people equally within each horizon. Report the paired denominator, a patient-clustered interval and the prespecified useful difference. Stratify by site and imaging history.
4. **Account for missing predictions.** Use status values `scored`, `abstained`, `failed` or `missing_reference`. Leave the metric value empty when unscored and give a reason. Show each method's coverage on the entire eligible roster and test sensitivity to the fallback used for missed decisions. Report performance in people without assays separately where possible.

**B6 requires a comparative design.** Use one record per participant with separate fields for allocation unit, assigned arm, actual actions, deviations, outcome time, event type, harms and last follow-up. Compare outcomes across arms, accounting for the allocation unit. Keep overrides and failures in the assigned-policy analysis. In an observational emulation, specify the target trial and adjustment strategy, report unsupported actions and restrict conclusions to supported contrasts. A simulated outcome under the other action cannot fill an unobserved clinical outcome.
