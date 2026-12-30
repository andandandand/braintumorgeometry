# Glossary coverage audit

The review compared the 180 clinical and 167 methods entries with all 16 numbered sections of the survey, including the equations, benchmark table and three synthetic experiments. Existing headwords, aliases and definitions were checked before adding a term. The audit prioritized concepts that change how a reader interprets a measurement, forecast or treatment comparison. For example, the existing atlas entry already mentioned multiple templates, but the reason for repeating the inverse fit on different starting anatomies deserved a separate explanation.

The [extension file](../knowledge/extensions.json) adds 25 entries across 11 domains. Together the three files hold 372 distinct headwords across 16 domains. Thirteen of the new entries include a question with feedback and eleven have a mathematical expression.

## Findings by survey section

| Sections | What the original entries covered | What the audit added |
|---|---|---|
| 1–3 · Scope, review and framework | Patient-specific anatomy, simulation, updating, forecasting, policy evaluation and the five molecular roles | Evaluation design codes E0–E6 and why study design alone cannot establish benefit |
| 4–5 · Imaging, geometry and models | Acquisition, masks, registration, tissue motion, growth laws, numerical methods and learned solvers | Point spread function, deformation Jacobian, multiatlas inversion and governing equation residual |
| 6 · Molecular observations | Markers, regional assays, cell states, molecular conditioning and double-counting | Biopsy sampling kernel, lineage tracing, hierarchical population model and cross-fitting |
| 7–8 · Inverse problems and updating | Rate ambiguity, uncertainty, temporal holdout and sequential estimation | Multimodal posterior, forecast innovation and a persistence forecast |
| 9 · Treatment | Surgery, radiation, systemic therapy, outcomes and recurrence coverage | Forecasts conditional on future size, planning under uncertainty and concordance correlation |
| 10–11 · Cohorts and benchmarks | Cohort linkage, statistical units, benchmarks and individual metrics | Estimand, proper scoring rule and ablation study |
| 12 · Synthetic tests | Solver verification, parameter recovery, intervals and paired comparisons | Numerical quadrature, mean absolute percentage error and the reversed-link negative control |
| 13–14 · Policies and translation | Clinical endpoints, possible alternative treatments, abstention and evaluation in care | Target trial emulation, treatment positivity, off-policy evaluation and prospective silent evaluation |
| 15–16 · Interpretation and conclusions | The final synthesis reuses concepts from the preceding sections. | Cross-references lead to the sections that first explain each concept. |

## Checks and boundaries

* All 372 identifiers are unique. All related-entry links resolve and every cited key occurs in the survey’s 155-record evidence file. The additions reuse existing visual categories. Their names and aliases do not exactly duplicate another entry’s name or alias after case folding.
* Each added record includes a definition, technical explanation, example, limitation, section and related terms. Numerical examples in the new entries were checked against Section 12 or derived directly from the stated formula. The source keys supply related readings. Survey-specific codes, proposed comparisons and constructed examples are the authors’ synthesis and should be read alongside the indicated section.
* The audit concerns concept coverage within this survey. It does not establish completeness across neuro-oncology or validate each clinical statement independently. It preserves the survey’s focus on adult diffuse glioma. Pediatric tumors, metastases and meningioma have less detailed coverage.
* Closely related implementation details remain within larger entries. For example, proper orthogonal decomposition appears under reduced-order models, and decision-curve analysis appears under clinical utility. Particle-filter diagnostics, scanner-specific acquisition physics and treatment-device engineering would require more specialized readings. The illustrations are teaching examples and carry no patient-level validation.
* This was an AI-assisted editorial pass. Independent clinical, statistical and specialist review remains outstanding.
