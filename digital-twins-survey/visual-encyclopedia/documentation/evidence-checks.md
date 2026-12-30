# NeuroAtlas evidence and terminology audit

The audit verified **372 entries across 16 domains** against the 16 numbered sections of the survey. The [entry-level crosswalk](coverage.csv) records the exact wording found or the contextual route used for every headword. Counts below describe the current local source files.

## Where the terminology appears

| Route into the survey | Entries |
|---|---:|
| Label in assigned section | 143 |
| Label in another section | 50 |
| Context via selected phrase in assigned section | 27 |
| Context via citation in assigned section | 132 |
| Context via related term in assigned section | 16 |
| Context via selected phrase elsewhere | 4 |
| Context via citation elsewhere | 0 |

A label is the entry name or one of its listed aliases. The search keeps headings, table text and captions from the numbered LaTeX sections in manuscript order. It drops citation commands, link addresses, labels, displayed equations and inline mathematics. It compares contiguous whole words after normalizing Unicode, spacing and punctuation. Short capitalized abbreviations retain case. Single-character symbols are excluded. The search does not stem plurals or infer synonyms.

The assigned section is an editorial reading destination. The `reverse_lookups` column lists the selected text and section mapped to each concept. A name match can refer to another sense of the same word. A contextual route means a selected phrase, cited study or related entry connects the concept to the article even when its precise name is absent. A shared citation establishes a navigable connection only. It does not establish that the paper defines the concept or supports every statement in an entry.

## Domain coverage

| Domain | Entries | Named anywhere | Context only | Authored quizzes | Equation cards |
|---|---:|---:|---:|---:|---:|
| Neuroanatomy & physiology | 20 | 7 | 13 | 7 | 0 |
| Tumor biology | 25 | 16 | 9 | 8 | 0 |
| Molecular biology & genomics | 26 | 17 | 9 | 8 | 0 |
| MRI & medical imaging | 26 | 13 | 13 | 8 | 0 |
| Image analysis & segmentation | 20 | 10 | 10 | 6 | 4 |
| Radiomics & radiogenomics | 21 | 14 | 7 | 7 | 5 |
| Computational geometry | 21 | 5 | 16 | 6 | 6 |
| Mathematical tumor models | 25 | 8 | 17 | 6 | 10 |
| Numerical methods | 18 | 5 | 13 | 6 | 3 |
| Inverse problems | 17 | 10 | 7 | 5 | 3 |
| Probability & uncertainty | 31 | 14 | 17 | 9 | 7 |
| Machine learning | 27 | 11 | 16 | 8 | 0 |
| Digital twins & assimilation | 23 | 14 | 9 | 11 | 5 |
| Treatment planning | 26 | 21 | 5 | 8 | 3 |
| Clinical evaluation | 26 | 16 | 10 | 12 | 2 |
| Datasets & infrastructure | 20 | 12 | 8 | 6 | 0 |

## Reading from the manuscript back to the glossary

The reverse check tests 102 selected phrases against the section text and checks that each destination exists. Study names sometimes lead to an explanatory concept, such as the adaptive radiotherapy entry for UNITED. The first count includes every headword with a matching label in that section, even when the glossary assigns the main explanation to a different section. An entry can therefore count in several rows.

| Survey section | Labels found | Assigned entries | Selected text checked |
|---|---:|---:|---|
| 1. Introduction | 8 | 5 | digital twin, infiltration, radiogenomics |
| 2. Review design and evidence selection | 11 | 0 | diffuse gliomas, midline glioma, brain metastasis, confounding |
| 3. From an individual image to a predictive model | 13 | 11 | patient-specific anatomy, updated twin, tested forecast, treatment comparison, state on the patient |
| 4. Anatomy, tumor geometry and the observation process | 27 | 72 | ADC, RANO, pseudoprogression, registration, white matter, threshold crossing |
| 5. Computational models of growth and response | 45 | 52 | reaction-diffusion, SIBIA, finite-volume, adjoint, DeepONet, MONAI, FEniCSx, PhysicsNeMo, TumorTwin, Learn-Morph-Infer |
| 6. What molecular observations add to an imaging model | 57 | 62 | MGMT, IDH1, 1p/19q, Ki-67, EGFR, PDGFRA, TERT, CDKN2A, 2HG, pseudotime, RTOG 9402, lineage tracing, astrocytomas, Ivy atlas |
| 7. Identifiability and the value of an additional observation | 15 | 26 | structural ambiguity, practical ambiguity, likelihood ridge, model discrepancy, frozen predictor, positive constant scalar coefficients |
| 8. Assimilation, forecasting and tests of model complexity | 14 | 12 | sequential Monte Carlo, ensemble Kalman, forecast horizon |
| 9. Treatment planning and the evidence for changing care | 69 | 54 | PREDICT-GBM, UNITED, SPECTRO GLIO, INDIGO, temozolomide, days gained, concordance correlation, tumor-treating fields, U-Net |
| 10. Which datasets can test a predictive twin? | 15 | 22 | BraTS, RHUH-GBM, UPenn-GBM, GLASS, LUMIERE, RTDOSE, pretraining provenance, reserve at least one institution, patient-level resampling |
| 11. Benchmarks tied to the intended decision | 14 | 29 | estimand, continuous ranked probability score, net benefit, parameter recovery, censoring, new institution, Hide a dated visit, geometric expansion, reasons for returning |
| 12. What can an additional observation resolve? | 19 | 18 | forward Euler, Dice, negative control, threshold, bootstrap, percentage error, signed distance, finite volumes, zero flux, harmonic means, coverage of central, Monte Carlo |
| 13. A reference architecture for testing treatment policies | 10 | 4 | off-policy evaluation, counterfactual, treatment consistency, sensitivity analysis |
| 14. Clinical translation and open research problems | 6 | 5 | archive forecasts, turnaround time, quality of life |
| 15. Discussion | 5 | 0 | registration uncertainty, cohort reuse, assay |
| 16. Conclusions | 2 | 0 | growth speed, feasible policies |

## Source and navigation checks

- The 155 distinct study keys in the extraction file, bibliography and main-text citations agree. All 155 BibTeX DOI fields match the extraction file and the DOI links. The 49 core method records and 20 trial links resolve to the evidence file. Those links cover 16 distinct registry numbers.
- The entries use 155 distinct survey keys in 846 reading links. Every survey record has at least one entry link.
- The 20 additional readings link to 70 distinct entries. Their normalized titles and explicit DOI links were compared with the survey records. A different URL or title can still point to the same publication.
- All 12 catalogue names resolve to distinct resource entries. All six benchmark task identifiers and the 17 classification codes L1–L5, M0–M4 and E0–E6 were checked against their manuscript sections.
- 1027 directed related-entry links, 39 comparisons, 25 named relations and 8 reading paths have valid destinations. The tool also checks 5 term IDs in recognized literal interface routes.
- All 372 teaching plates have a matching entry and four nonempty fields. The 48 equation cards contain symbol definitions, worked steps, a limitation and a question. The term and equation lab links agree for all equation cards.
- 121 authored concept questions and 251 definition-matching prompts combine with 25 visual questions, 48 equation exercises and 36 lab predictions. All 481 prompts have unique progress keys. Each lab has three predictions. Each generated quiz has at least two eligible distractors.

## Editorial review flags

No normalized name or alias is shared by distinct entries.

Within-entry spelling variants reduce to the same search label for bbb, flair, mu-glioma-post. These variants lead to the same entry.

## Reproduction and limits

Run `python3 tools/audit.py` from the encyclopedia directory to regenerate the two reports. Run `python3 tools/audit.py --check` to validate without writing and detect stale reports. The [knowledge schema](../knowledge/schema.json) describes term arrays and supporting record types. The standard-library audit enforces this schema’s keyword subset and checks links across files.

This is an offline consistency check. It does not retrieve the linked articles, check current website availability, validate numerical or clinical conclusions, render equations, inspect the compiled HTML, or grade the scientific plausibility of distractors. Its selected reverse lookups cover key topics across the survey and cannot establish exhaustive coverage of every phrase or abbreviation. Independent scientific review remains necessary.
