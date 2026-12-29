# Glioma simulator design record

**Accepted through Round 8 on 29 December 2026.** The project owner confirmed Q1–Q90. The [viewer specification](glioma-viewer-round-5.md), [six-field solver](glioma-solver-round-6.md) and [benchmark](glioma-benchmarks-round-7.md) record the selected options and alternatives. [Round 8](glioma-implementation-round-8.md) defines the first synthetic prototype. Its [results](../synthetic_twin/README.md) are recorded separately. Design approval does not establish implementation, biological calibration or clinical validation.

[Glossary](../GLOSSARY.md) · [Existing simulator](../glioma_twin/README.md) · [Research assessment](glioma-digital-twin.md) · [Documentation card](https://github.com/users/andandandand/projects/20/views/1?pane=issue&itemId=361465797)

## What we are trying to learn

The [coupled synthetic benchmark](../synthetic_twin/EVOLUTION.md) now reports 57 dates, four arms, eight paired draws and separate grid and time-step checks. It includes an interactive volume viewer and the native RTX material tests.

Does local cellular organization change the accumulation of viable tumor beyond the original lesion when the control has matched kinetic rates? Compare the local and regionally matched models within each paired draw. Use the same physical coordinates, initial conditions, observation schedule and measurement definitions. Treat prediction of later patient MRI as a separate validation question.

**Existing evidence.** The [ten-case workflow](../glioma_twin/README.md#ten-case-comparison) evolves one density per arm. It retains the first paired trajectories at days 0, 7, 14, 28 and 56, plus ensemble summaries. The [separate crossed-anatomy study](https://github.com/andandandand/braintumorgeometry/blob/b390a67975ef568793d2fc6581d54b84c6d21e30/glioma_twin/README.md#crossed-anatomy-experiment) used the original model family. Its placement method provides a precedent for the rigid comparison. Both studies use static source labels. A changing density contour cannot establish evolving edema, necrosis, oxygen or vascularization.

## Decision tree

| Branch | Accepted foundation | Consequence |
|---|---|---|
| Biology | Q1–2, Q6–9, Q15–19, Q50–53, Q56–57, Q66–71 | Six interacting fields on fixed anatomy first. The automaton biases phenotype transfer. Mechanics follows later. |
| Experiment | Q10–11, Q20–22, Q29–31, Q34, Q54–55, Q72–73 | Preserve both model families. Match imposed rates, test the neighborhood contribution separately and account for shared lesions and hosts. |
| Evidence | Q5, Q27–28, Q32–33, Q48–49, Q58–60, Q65, Q74–76, Q79–80, Q86–88 | Verify the viewer and solver independently. Establish parameter recovery and biological plausibility before evaluating independent forecasts. |
| Visualization | Q3–4, Q12–14, Q23–26, Q35–40, Q43–47, Q63–64, Q77, Q83–85, Q89 | Distinguish absolute state, change over time and differences between arms. Keep display settings independent of measurements. |
| Access and delivery | Q41–42, Q61–62, Q78, Q81–82, Q90 | Use a shared phantom and manifest, selective archives, local research bundles and independent viewer and solver reviews. |

Decision codes retain the original interview numbering. Q60 sets numerical acceptance targets. The [synthetic parameter register, version 1](glioma-parameter-register.md), fixes the reference test settings. Patient-specific priors and biological validation criteria still require separate evidence.

## Round 1 — Purpose and scope

| Decision | Accepted choice | Rationale and implications |
|---|---|---|
| Q1 · C | Evolve interacting biological fields. | Keep day-zero BraTS regions available as a reference. Q6 expands the initial five-field proposal to six. |
| Q2 · C | Fix the host initially, then introduce biomechanical deformation. | Isolate growth, transport and switching before adding displacement and mass effect. |
| Q3 · Both | Provide Omniverse and browser volume rendering. | Share the same registered simulation. Both environments need interactive opacity, rotation, clipping and time navigation. |
| Q4 · C | Support exploration, comparison and spatial difference modes. | Inspect one brain, compare four models in synchronized views, or examine a signed difference. Allow camera, time, clipping and appearance to be linked. |
| Q5 · B | Build a reproducible mechanistic research simulator. | Require conservation checks and sensitivity analysis. Patient-specific prediction requires separate evidence from later scans. |

## Round 2 — Biological mechanisms and visualization

**Q6 · B — Six fields.** Each field has a separate channel. The generated T1 and the original annotation are additional reference layers. The colors are starting presets and remain editable.

| Symbol | Field | Initial display convention | Model role |
|---|---|---|---|
| P | Proliferating tumor | Red | Growth and phenotype transitions |
| I | Infiltrating tumor | Orange | Migration and phenotype transitions |
| N | Necrotic occupancy | Purple | Cell death and subsequent material clearance |
| E | Edema | Yellow | Fluid accumulation, transport and reabsorption |
| O | Oxygen availability | Blue gradient | Supply, diffusion and consumption |
| V | Vascular abundance | Pink | Angiogenesis and vascular degradation |

| Decision | Accepted choice | Rationale and implications |
|---|---|---|
| Q7 · C | Combine oxygen, density, neighboring states and randomness in switching. | Allow independent ablations. The migration and proliferation phenotypes can interconvert. Cell death is irreversible. |
| Q8 · B | Model edema with a source, diffusion and clearance. | Edema can spread or recede independently of the visible tumor. Pressure-mediated transport belongs to the mechanics extension. |
| Q9 · C | Couple a cellular automaton (CA) to population partial differential equations (PDEs). | The CA modulates local transitions. The PDEs advance densities. Count division, transport, phenotype exchange and death once each. |
| Q10 · B | Retain the original family and add a multicompartment family. | Preserve the comparison with the single-density baseline and distinguish a change of biology from a change of control. |
| Q11 · C | Cross ten distinct glioma geometries with ten generated brains. | Measure sensitivity to host anatomy and lesion geometry separately. The same lesion or host appears in many placements. |
| Q12 · C | Provide ray-cast volume rendering, optional isosurfaces and synchronized axial, sagittal and coronal slices. | Use the slices to verify internal relationships when volumes overlap or occlude each other. |
| Q13 · C | Provide independent transfer functions, histograms, nonlinear opacity curves and presets. | Offer simple controls first. Presets cover anatomical context, GrowCut, tumor core, invasion, edema, hypoxia and model differences. |
| Q14 · A | Retain daily observations from day 0 to 56 inclusive for selected visualization runs. | Provide 57 states, forward and reverse playback, speed control, scrubbing and synchronized time. Store daily summaries for the remaining draws. |

### Two model families

| Arm | Existing single-density model | Accepted six-field design |
|---|---|---|
| M1 | Fisher–Kolmogorov | Deterministic coupled PDEs |
| M2 | Local CA plus PDE | Local CA biases the two phenotype transfer rates |
| M3 | Shuffled histories, globally matched | Shuffled histories with imposed transfer rates matched across tissue |
| M4 | Shuffled histories, regionally matched | Same shuffle with imposed transfer rates matched within baseline groups |

Both families use the same permutation for the two controls within each pair. The eight groups cross four bands of initial density with two bands of baseline diffusivity. These groups can be disconnected. The original scalar comparison matches diffusion and proliferation. The six-field comparison matches both imposed phenotype transition coefficients before biological feedback. Q54 and Q60 define the checks.

## Round 3 — Initialization, controls and computation

| Decision | Accepted choice | Rationale and implications |
|---|---|---|
| Q15 · C | Sample probabilistic initial conditions around a deterministic reference. | Treat enhancing, necrotic and peritumoral labels as evidence about overlapping fields. Vary initialization separately from CA randomness. |
| Q16 · B | Permit coexistence with a tissue occupancy constraint. | Use nonnegative fractions with P + I + N ≤ 1 and residual capacity H = 1 − P − I − N. Give E, O and V their own scales and units. |
| Q17 · B | Solve a quasi-steady oxygen reaction–diffusion equation. | Recompute supply and consumption as biology changes. Check the approximation against a transient solution on smaller domains. |
| Q18 · B | Use one vascular abundance field with distinct perfusion and permeability functions. | More vessels need not deliver more oxygen. Model oxygen delivery and leakage into edema separately. |
| Q19 · A + B | Use passive edema in the reference experiment and enable edema-dependent migration separately. | Measure the added feedback without confusing it with the effect of spatial CA organization. |
| Q20 · D | Compare matching before and after biological feedback in separate experiments. | Pre-feedback matching is primary. Post-feedback matching is a sensitivity test where feasible. Report residual mismatch and infeasible matches. |
| Q21 · C | Combine integrated burdens, threshold sensitivity and geometric measurements. | Report viable, proliferating, infiltrating, necrotic, total tumor occupancy and edema integrals with units. Only fractional occupancy integrals are equivalent volumes. |
| Q22 · D | Run rigid transplantation first and deformable registration separately. | Preserve shape in the primary experiment. Record displacement, containment, position, distortion and failed placements. Deformation changes morphology. |
| Q23 · B | Verify a numerical reference before training neural surrogates. | Extend CUDA PyTorch finite volumes. Evaluate Warp kernels and CUDA Graphs where profiling warrants them. Reserve PhysicsNeMo for inverse studies and validated acceleration. |
| Q24 · C | Maintain a multiresolution archive and reproducible replay. | Preserve selected full-precision trajectories, daily summaries, seeds, initialization, versions and checkpoints. Quantize display derivatives separately and check their errors. |
| Q25 · Hybrid | Start with browser-side rendering and retain a high-fidelity Omniverse path. | The browser can explore precomputed fields independently of a running Spark. Remote streaming requires a later access and deployment decision. |
| Q26 · C | Develop the renderer and biological solver in parallel, then integrate them in stages. | Early viewing can use existing arrays while each new mechanism is verified. |

### Candidate mechanism and numerical checks

The accepted mechanisms constrain the equations without fixing their coefficients. One candidate edema equation is

$$
\partial_t E=\nabla\cdot(D_E\nabla E)+S_E(P,I,O,V)-\lambda_E E.
$$

A candidate oxygen balance is

$$
0=\nabla\cdot(D_O\nabla O)+s_V F(V,P,I,N)(O_b-O)
- (q_P P+q_I I)\frac{O}{K_O+O}.
$$

Here F represents effective perfusion. A separate leakage function contributes to the edema source. Changing oxygen can affect phenotype switching and death. Test whether a suspected hypoxia effect survives disabling each feedback path.

For example, transferring a fraction from P to I changes neither P + I nor total occupancy. Death transfers occupancy into N. Clearance can then release capacity. Test these balances with transport disabled, then check no-flux conservation, positivity, spatial and temporal refinement, and a manufactured solution. Evaluate splitting, implicit treatment of stiff terms and adaptive substeps against these checks.

### Delivery milestones

| Milestone | Expected evidence |
|---|---|
| 1 · Viewer | Interactive rendering of existing 3D density fields with clearly static BraTS overlays. |
| 2 · Solver | Six-field reference with verified balances, bounds and numerical convergence. |
| 3 · Integration | One lesion, one host and four multicompartment arms with 57 daily states for selected draws. |
| 4 · Replication | Ten lesions on one host with sensitivity and uncertainty analyses. |
| 5 · Crossed study | Ten lesions across ten hosts with placement audits and crossed inference. |

Milestones refer to the new platform. A single-density study at the same scale does not fulfill a six-field milestone. With one fixed initialization and parameter set per placement, eight paired CA draws and a deterministic M1, one full crossing costs 100 × (1 + 3 × 8) = 2,500 trajectories for one family and configuration. Recompute M1 whenever its inputs change. Extra feedback controls, initialization draws and registration methods increase the count.

## Round 4 — Calibration, evidence and user experience

| Decision | Accepted choice | Rationale and implications |
|---|---|---|
| Q27 · D | Use literature-informed distributions and selective inverse calibration. | Record units, provenance, range, distribution and status for each parameter. Distinguish measured, inferred, assumed and experimentally varied values. |
| Q28 · D | Screen sensitivity, test recovery and then calibrate identifiable quantities. | Use Morris screening, targeted Sobol analysis, noisy synthetic recovery under different observation rules and selective Bayesian inference. Influence alone does not establish identifiability. |
| Q29 · C | Separate uncertainty sources before studying selected interactions. | Distinguish initialization, parameters, CA draws, anatomy, observation mapping, numerical error and model structure. Assess numerical convergence separately. |
| Q30 · H1 | Test the effect of spatial organization on invasion under kinetic matching. | H2 tests geometry beyond size. H3 tests the host effect. H4 concerns longitudinal prediction and H5 inverse recovery with geometry. Keep H4 and H5 as separate research questions. |
| Q31 · B | Measure change in external viable burden from day 0 to day 56. | Compare M2 minus M4 within each pair. Track total viable burden, front displacement, cumulative outward flux and the earlier cutoff reversal separately. |
| Q32 · B | Complete numerical checks, synthetic parameter recovery and biological plausibility studies, then prepare independent longitudinal validation. | Separate calibration scans from forecast targets, compare with simpler baselines and handle treated trajectories in a separate study. |
| Q33 · D | Start with an interpretable MRI observation model and evaluate generative methods later. | Keep observed MRI, inferred initial fields, simulated fields and synthetic image appearances visually distinct. |
| Q34 · C | Prespecify a small geometry panel and retain other descriptors for exploration. | Use surface-to-volume ratio, sphericity, multiscale surface complexity, curvature dispersion and registered front displacement. |
| Q35 · C | Provide a dedicated private viewer integrated with the presentation. | Support reproducible links and embedded views that recover the intended case, anatomy, model, time and visualization settings within authorized access. |
| Q36 · C | Provide composite and isolated volumes, anatomy context, clipping planes, local cutaways, projections, surfaces, differences and a 3D probe. | The probe links physical position with field values, model differences and time courses. The GrowCut preset uses translucent anatomy around independently colored layers. |
| Q37 · C | Show individual trajectories, ensemble distributions, voxelwise uncertainty and time curves. | Report the number and source of draws. Label exceedance frequencies as simulation summaries. A mean field may resemble no individual realization. |
| Q38 · D | Progress from precomputed playback to queued Spark solves and then validated surrogate inference. | Show the origin of each result. Changing an appearance control must never start a biological solve. |

### Fixed endpoint and interpretation

Let Ω be the modeled tissue and Ω₀ the original whole-tumor annotation in its placed coordinates. Hold Ω₀ fixed across the four paired arms. With fractional occupancy and physical voxel volume in mL,

$$
B_{\mathrm{out}}(t)=\int_{\Omega\setminus\Omega_0}(P+I)\,dV,
\qquad \Delta B_{\mathrm{out}}=B_{\mathrm{out}}(56)-B_{\mathrm{out}}(0).
$$

The primary paired contrast is $\Delta B_{\mathrm{out}}^{M2}-\Delta B_{\mathrm{out}}^{M4}$ under pre-feedback matching. Positive values mean greater external accumulation under local organization. Initial infiltration can extend beyond Ω₀, which is why the baseline term matters. Record cumulative outward crossings separately from signed net transport. For a closed host with a fixed annotation boundary, the change in external viable burden equals outward transport minus inward transport plus external proliferation minus external death. Phenotype switches cancel in this balance.

For the secondary reversal analysis, count day-56 volume with P + I at or above each cutoff. Check that the normalization is comparable to the prior single-density experiment. Compute M2 minus M4 within each draw and average within each placement before rounding. The original pattern requires a strictly negative mean at 0.20 and a strictly positive mean at 0.30. Report ties, opposite reversals and unchanged ordering separately. Analyze shared lesion and host effects explicitly. The placements are dependent, and repeated draws are simulation replicates.

For a cutoff τ, report the fraction of specified draws with P + I ≥ τ at a voxel and time. Show the denominator and what was resampled. Eight CA realizations with a fixed initialization describe only CA variability. The old archives do not retain all draws as voxel fields.

### Validation and geometry safeguards

1. **Numerical verification.** Test the equations and integration rules before interpreting biological mechanisms.
2. **Synthetic recovery.** Hide known parameters and perturb noise and the mapping to apparent MRI boundaries. The [inverse experiment](../glioma_inverse/README.md#sensitivity-to-mask-definitions) illustrates how cutoffs can affect recovery.
3. **Biological plausibility.** Check simulated morphologies against relevant annotations and compare aggregate behavior with published ranges. Explore lacunarity, topology and directional invasion. Compare volume-matched spheres, ellipsoids, lobulated, multifocal and cavitated lesions with BraTS geometries. Vary smoothing, cutoff and resolution. [Synthetic counterexamples](../split-loss/README.md) motivate keeping spatially aligned measures.
4. **Independent forecasting.** With frozen population parameters, a second dated scan can test a forecast from the first. If the second scan calibrates the individual model, reserve a third. Compare against persistence, radial extrapolation and deterministic PDEs. Keep later scans out of preprocessing and estimation. The [validation plan](glioma-digital-twin.md#what-would-count-as-a-successful-twin) distinguishes untreated and treatment-associated trajectories.

## Round 5 — First interactive volume viewer

The [full Round 5 record](glioma-viewer-round-5.md) retains the rejected options, editable color and opacity defaults, and acceptance tests. These decisions define the first release. The four-view comparison and subsequent daily six-field playback remain in scope.

| Decision | Accepted choice | Rationale and implications |
|---|---|---|
| Q39 · B | Qualify the viewer on an asymmetric phantom and one authorized private placement. | Check known landmarks first. Inspect all four original arms, the first paired draw and all five saved days on real geometry. |
| Q40 · B | Start with one large brain and an optional synchronized pair. | Default to local CA and the regional control. Link time, camera, clipping and appearance. Label the signed M2 minus M4 difference and disable subtraction on unregistered grids. |
| Q41 · A | Import a private bundle locally in a self-contained viewer. | Keep imported data off the network. A public demo contains only a generated phantom. Presentation access alone gives no access to the private arrays. |
| Q42 · B | Use one versioned manifest across the solver and both viewers. | Adapt existing NPZ archives. Retain full-precision measurements, physical coordinates and provenance. Use chunked storage for new runs and separate display derivatives. |
| Q43 · A | Prove desktop WebGL2 ray casting and test native OpenUSD volumes on the Spark in parallel. | Require interactivity and editable transfer functions. Report the native test separately. Existing surface renders cannot establish native volume support. |
| Q44 · B | Control color and opacity independently for every layer. | Combine contributions at each sample before compositing along the ray. Support isolation and clipping. Test layer-order independence and opacity stability under changes in sampling distance. |
| Q45 · B | Select an exact slice or clipping plane, or adjust the depth of a free-space selection. | Pin the physical location in all three slices and across linked views and time. Fading anatomy must leave the pin fixed. |
| Q46 · A | Snap historical runs to days 0, 7, 14, 28 and 56. | Label static day-zero annotations separately. Keep the 57 daily states for selected future six-field runs. Never infer missing biological fields from display opacity. |
| Q47 · A | Target ordinary desktop and laptop browsers. | Begin with 512 MiB of resident volume textures, at least 20 frames/s during rotation at 1280 × 720 in single view, and at most 500 ms for a cached time change. These targets await measurement. |
| Q48 · B | Verify geometry, source measurements, view replay, privacy and performance. | Check counts at 0.20 and 0.30 against the displayed draw, the sign of differences, independent transparency, physical alignment and network behavior. |
| Q49 · B | Verify the six-field solver before a private integrated demonstration. | Require equation checks, conservation, oxygen balance, occupancy and positivity bounds, spatial and temporal refinement, and a reproducible synthetic run. Keep forecast validation separate. |

## Round 6 — Six-field reference and integration

The [Round 6 specification](glioma-solver-round-6.md) records the equations, units, numerical targets, alternatives and storage estimates. The reference model is a testable hypothesis. Its parameters have not been fitted to a patient.

| Decision | Accepted choice | Rationale and implications |
|---|---|---|
| Q50 · B | Anchor initial viable occupancy to the previous scalar density. | Split the reference between P and I, allocate N from remaining capacity and test correlated initialization alternatives. Share inputs across paired arms. |
| Q51 · B | Let P divide and I migrate. | Keep necrotic material immobile. Test departures from strict Go or Grow separately. |
| Q52 · B | Let the CA bias only P-to-I and I-to-P transfer coefficients. | Use common intrinsic division and motility laws. Count each population transfer once. The neutral CA must recover deterministic M1. |
| Q53 · A | Retain synchronous daily switches on 4 mm patches with six face neighbors. | Use oxygen, crowding, neighboring states and seeded randomness. Test 2 and 8 mm patches and half-day updates separately from PDE refinement. |
| Q54 · C | Match imposed coefficients by physical volume over fixed baseline groups. | M3 matches globally and M4 within the eight groups. Log exposure, correction factors, disruption and infeasible matches. Preserve the separate post-feedback sensitivity experiment. |
| Q55 · B | Repeat the paired comparison with the neighbor term disabled. | Shuffling also disturbs alignment with local cues. Compare the two M2 minus M4 contrasts to assess the contribution of the neighbor term. |
| Q56 · B | Couple oxygen, vascular response and fluid leakage. | Separate perfusion from permeability. Require a stable healthy state, supply in each oxygen component and zero exterior flux. Keep edema feedback off in the primary experiment. |
| Q57 · A | Use smooth oxygen-dependent death and first-order necrotic clearance. | Transfer deaths into N, audit capacity released by clearance and include a zero-clearance check. |
| Q58 · B | Maintain a unit-checked parameter register. | Use supported bounded distributions and explicit stress scenarios for weakly constrained assumptions. Keep net scalar rates distinct from phenotype-specific rates. |
| Q59 · B | Use conservative, capacity-limited fluxes and balanced reactions. | Subdivide or retry invalid steps. Account for signed transport across the original annotation and solve oxygen to a residual tolerance. |
| Q60 · B | Apply separate numerical tests and flag unresolved signs. | Check balances, occupancy, matching, oxygen and convergence. For the primary contrast use 0.01 mL plus 1% of the absolute finer contrast. Retain the historical strict-sign test separately. |
| Q61 · B | Profile a synthetic four-arm, 57-state Spark pilot, then archive selectively. | After verification keep one complete private comparison, stream summaries for other draws and verify replay before scaling up. |
| Q62 · B | Restore a private view from local settings and a verified local bundle. | Verify host transforms and placement. If registration is uncertain, restrict inspection to index space. Keep the presentation link generic. |
| Q63 · A | Test 16-bit display textures, lossless labels and progressive previews. | Preserve source precision for measurements and differences. Make reduced display resolution visible. |
| Q64 · B | Evaluate browser and native volume rendering independently. | A verified browser milestone can ship first. Omniverse remains open until editable native volumes pass a separate test. |

## Round 7 — Synthetic reference and experimental checks

The [Round 7 record](glioma-benchmarks-round-7.md) includes the mathematical definitions, alternative choices and required tests. The [parameter register](glioma-parameter-register.md) separates assumed inputs from published examples. The reference values are accepted for verification only.

| Decision | Accepted choice | Rationale and implications |
|---|---|---|
| Q65 · B | Freeze a versioned synthetic benchmark and keep a separate evidence table. | Check units, measurement process and biological interpretation before using any value as a prior. Never tune for the sign of a result. |
| Q66 · B | Initialize by region and repeat with a uniform infiltrating share of 50%. | Use 25% infiltrating in the enhancing region and 75% in the peritumoral region. Allocate 85% of remaining capacity to N in the core. Preserve the baseline viable density. |
| Q67 · B | Use explicit synthetic kinetics in days and millimeters. | Start with division at 0.04/day, neutral transfers at 0.10/day each, mobility of 0.05 and 0.15 mm²/day and a 28-day necrotic half-life. Test each mechanism separately. |
| Q68 · A | Express steady oxygen using a diffusion length and two consumption-to-supply ratios. | Use 2 mm, 1 and 0.5 respectively. Common scaling leaves the steady solution invariant. Investigate the absolute time scale with transients. |
| Q69 · B | Test normalized vascular and fluid dynamics plus a separate fast-fluid stress case. | Check the first three hours with subdaily refinement. Require decreasing error and less than 1% relative error at the finest clearance step. |
| Q70 · B | Use the same direct oxygen response in every arm and an additional response at patch level in the CA. | Start with contrast and direct gain of 0.5. Remove each response path separately. Match inputs before feedback and report effective rates and actual transfer. |
| Q71 · A | Initialize seeded 50/50 patch states and switch synchronously before each daily advance. | Save day zero first. Substeps, retries and restarts preserve the chosen biological event. Day 56 has no subsequent switch. |
| Q72 · C | Check theoretical correction bounds, local preference reversals and actual shuffle disruption. | Flag disruption below 5% or factors outside 0.5–2. Retain warnings. Failed matches and out-of-bound factors block matched claims. |
| Q73 · A | Remove the neighbor term using common random inputs and report switch frequency. | The contrast includes any change in switching frequency. A claim at fixed frequency requires another control. |
| Q74 · B | Use a first-order split reference with bounded transfers, conservative transport and implicit edema. | Check oxygen by component. Start with 50 nonlinear iterations and six step halvings as failure limits. Compare a small float64 reference with Spark float32 and float64 reductions. |
| Q75 · B | Share an asymmetric 64 mm phantom across both viewers and the solver. | Include analytic, manufactured, failure and restart tests. Refine on 2, 1 and 0.5 mm grids and 0.5, 0.25 and 0.125 day maximum intervals. Separate prescribed-history tests from coupled reruns. |
| Q76 · B | Isolate a failed pair, finish independent diagnostics and block the affected comparison and wider rollout. | Stop all work that depends on a failed shared input. Record expected and completed counts. Never substitute a seed. |
| Q77 · B | Link appearance across time and arms by default and distinguish three display modes. | Show absolute state, change from the same arm's day zero or M2 minus M4. Label signed ranges and warn when scales are unlocked. |
| Q78 · B | Start with the shared phantom and manifest, then develop and review viewer and solver in parallel. | Profile a full-size synthetic comparison before the private six-field pilot. Review the browser and native volume results independently. |

## Round 8 — First synthetic prototype

The [implementation specification](glioma-implementation-round-8.md) includes the alternatives, formulas, exact landmarks and test tolerances. The [prototype report](../synthetic_twin/README.md) describes the measured scope of this checkpoint.

| Decision | Accepted choice | Rationale and implications |
|---|---|---|
| Q79 · B | Share one 64 mm phantom and an asymmetric crop. | Locate the same four landmarks in world coordinates, both grids, slices and the stage. Never solve a new problem on the crop. |
| Q80 · C | Use a fixed fine-grid reference for exterior coverage. | Project conservatively and report boundary bias separately from conservation error. Preserve historical binary endpoints. |
| Q81 · B | Use a versioned manifest and Zarr v3 scientific arrays. | Inventory every required chunk, preserve source precision and describe absent fields and legacy coverage explicitly. |
| Q82 · A | Distribute a self-contained offline viewer that reads a selected indexed file by range. | Bound and verify each block. Save settings explicitly and reject incompatible views. |
| Q83 · B | Interpret anatomy opacity over 100 mm and biological opacity over 10 mm. | Combine extinction before compositing and check step and channel-order invariance against a uniform slab. |
| Q84 · B | Open on a stationary lesion with linked slices, clipping and layer isolation. | Keep the pin fixed during camera and appearance changes. Use scripted values to check change and signed differences. |
| Q85 · B | Test portable OpenUSD volumes and relative OpenVDB files on the Spark. | Report relocation, actual volume rendering and live manipulation separately. |
| Q86 · A | Use exact frozen-input local substeps. | Balance actual increments in the approved split order. The coupled integration still has discretization error. |
| Q87 · B | Record physical patches, common random inputs, permutations, groups and accepted steps. | Separate replay from mechanistic changes. Preserve baseline groups when changing mobility. |
| Q88 · B | Add independent mechanism tests and deliberate failure cases. | Verify closed forms, convergence, component oxygen support, invalid inputs and rollback. |
| Q89 · C | Measure single-view performance on a full-size synthetic volume. | Fix the camera path, drawing buffer and quality. Report paired operation, cold import and refinement separately. |
| Q90 · B | Stop for review after the first synthetic end-to-end demonstration. | Include a computed trajectory and independent reference, offline interactions, failure fixtures and a separate native outcome. Full 57-state profiling and private placement follow later. |

## Architectural decisions

- [Keep biology, imaging and appearance separate](adr/0001-separate-biology-from-imaging.md)
- [Separate the two feedback controls](adr/0002-separate-feedback-controls.md)
- [Share one numerical reference across viewers](adr/0003-share-a-numerical-reference.md)
- [Keep the first viewer's research volumes local](adr/0004-keep-private-volumes-local.md)
- [Let the automaton bias phenotype transfer](adr/0005-bias-phenotype-transfer.md)
- [Keep the biological clock independent of numerical retries](adr/0006-separate-the-two-clocks.md)

Keep all source data, derived case volumes, measurements, images, access credentials and private viewer links out of public commits. This document contains design choices and references to public methods only.
