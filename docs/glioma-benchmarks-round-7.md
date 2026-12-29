# Round 7 — From accepted mechanisms to a testable reference

**Accepted on 29 December 2026.** The project owner selected the options marked **Accepted** for Q65–Q78. See the [complete decision record](glioma-simulator-decisions.md) and [synthetic parameter register, version 1](glioma-parameter-register.md) for the numerical inputs, sources, conversions and stress cases. These settings are for verification. See [Round 8](glioma-implementation-round-8.md) for the approved checks and the [prototype report](../synthetic_twin/README.md) for the scope of the small-domain run. Patient calibration remains unverified.

The critical test is whether the same starting lesion and imposed rate means produce different external viable burdens when patch histories are rearranged. A plausible movie could hide a moving baseline, a missed mass transfer, an overly large matching correction or a display artifact. The following decisions establish how to distinguish these causes.

| Accepted branch | Accepted decisions | Required evidence |
|---|---|---|
| Initialization and dynamics, Q50–52 and Q56–58 | Q65–69 | Reproducible reference inputs with explicit evidence limits |
| Patch behavior and controls, Q52–55 | Q70–73 | Transfer law, event order, matching audit and interpretation of neighbor effects |
| Capacity, verification and pilot, Q59–61 | Q74–76 | Passing numerical examples, refinement results and a measured Spark budget |
| Viewer and independent delivery, Q39–49 and Q62–64 | Q77–78 | A registered, inspectable comparison and separate browser and Omniverse results |

## What goes into the benchmark?

### Q65 — What evidence should qualify a number for use?

- **A** · Delay the synthetic benchmark until every parameter has a matching empirical distribution.
- **B · Accepted** · Freeze a named synthetic test set, keep published examples in a separate evidence table and promote values into biological priors only after checking their meaning and units.
- **C** · Run several synthetic parameter sets with equal status and no reference configuration.

The [source table](glioma-parameter-register.md#what-the-sources-establish) distinguishes net MRI volume growth, phenotype-specific division, patch switching and fluid movement. Every run must carry the register version. A synthetic pass establishes numerical behavior only. Freeze the reference parameter set before inspecting whether it produces a threshold reversal.

### Q66 — How much phenotype structure should be imposed at day zero?

- **A** · Start with a uniform 50% infiltrating share of viable occupancy everywhere.
- **B · Accepted** · Use the [region-dependent synthetic split](glioma-parameter-register.md#initial-state--q66) and repeat with a uniform 50% split to expose sensitivity to that assumption.
- **C** · Start from a smooth distance-to-core gradient without using region-specific shares.

The reference assigns 25% of viable occupancy to I in the enhancing region and 75% in the peritumoral region. In the necrotic core, assign 85% of remaining capacity to N. These percentages are design inputs. For instance, a core voxel with $C_0=0.025$ has $N_0=0.82875$ and $H_0=0.14625$. Check that all four arms share exactly the same fields, including any tail outside the fixed annotation. Report the day-zero external burden before subtracting it.

### Q67 — Which population kinetics should define the reference test?

- **A** · Use dimensionless unit rates for every mechanism and convert time afterward.
- **B · Accepted** · Use the [synthetic day-scale rates](glioma-parameter-register.md#population-dynamics-and-switching--q67-q70q72) with distinct exchange, division, motility, death and clearance tests.
- **C** · Tune each rate to approximate the old scalar trajectory on a synthetic lesion before testing the four arms.

Reference inputs include 0.04/day for division, 0.10/day in each neutral transfer direction, I mobility of 0.05 or 0.15 mm²/day and a 28-day necrotic half-life. The nominal division coefficient describes a fully oxygenated, uncrowded P population. It does not predict the doubling time of an MRI lesion. Compare the old scalar solution separately, without tuning away the effects of the new mechanisms.

### Q68 — What can the oxygen equation actually identify?

- **A · Accepted** · Specify a diffusion length and two consumption-to-supply ratios. Reserve the absolute time scale for separate transient tests.
- **B** · Fix absolute supply from an independently specified external source and express the other inputs in physical time units.
- **C** · Use several literature-based absolute coefficient sets as separate scenarios and report equivalence classes.

Divide the [accepted oxygen equation](glioma-solver-round-6.md#q56--how-should-oxygen-vascular-abundance-and-edema-interact) by uniform positive supply scale $s_O$. For spatially constant $D_O$ the resulting equation is

$$
0=\ell_O^2\nabla^2 O+F(1-O)-(u_P P+u_I I)\frac{O}{K_O+O},
\quad \ell_O^2=D_O/s_O,\quad u_X=q_X/s_O.
$$

Multiplying all four dimensional coefficients by ten must leave the steady solution unchanged. This exposes one exact ambiguity. It does not prove that the three ratios are independently recoverable from MRI. Start with $\ell_O=2$ mm, $u_P=1$, $u_I=0.5$ for verification. Compare the steady approximation against transients with different relaxation times before using it for inference.

### Q69 — How hard should we stress vascular and edema dynamics?

- **A** · Start only with deliberately slow changes on the daily output schedule.
- **B · Accepted** · Run a normalized reference and a separate fast-fluid stress case from the literature. Measure transient behavior at subdaily times in the tests.
- **C** · Use the fast-fluid literature setting as the sole reference.

The [register](glioma-parameter-register.md#oxygen-vessels-and-fluid--q68q69) separates tissue perfusion, oxygen delivery and leakage. For the passive edema experiment, compare tumor fields with and without fluid production while preserving all other inputs and clocks. They should agree within the verified numerical error. Varying the edema source must still change E. A solver could satisfy a daily output schedule while missing the whole early transient.

For the fast-fluid clearance check, use a uniform, source-free pulse. The exact fraction remaining after three hours is $\exp(-10.8\times3/24)=0.25924$. A single three-hour backward Euler step retains 0.42553. Test 15, 7.5, 3.75 and 1.875 minute steps over those three hours. Require decreasing error and less than 1% relative error at the finest setting. This short test is independent of the longer coupling schedule in Q75. Record the substeps needed for accuracy even when a larger step is stable.

## How should cells and patch histories interact?

### Q70 — How should local oxygen cues affect phenotype transfer?

- **A** · Let oxygen influence switching only through patch states, while retaining direct oxygen effects on growth and death.
- **B · Accepted** · Give every arm the same direct response to oxygen and give the CA a separate patch-level response. Disable each route in turn to measure overlap.
- **C** · Add a separate direct crowding response as well as both oxygen routes.

Let $s=+1$ denote a migration-favoring patch and $s=-1$ a proliferation-favoring patch. With the smooth oxygen cue $z(O)$ from the register, the reference M2 rates are

$$
a=a_0(1+\epsilon s)(1+\gamma z),\qquad
b=b_0(1-\epsilon s)(1-\gamma z).
$$

Start with $\epsilon=\gamma=0.5$. M1 sets $\epsilon=0$ and retains the direct response. M3 and M4 match the two terms $a_0(1+\epsilon s)$ and $b_0(1-\epsilon s)$ on permuted histories before applying the oxygen response from their own fields. Record the two imposed coefficients, effective coefficients and actual transfers $aP,bI$ separately. A coefficient match cannot force equal transferred amounts when P and I differ.

### Q71 — When does the automaton draw a new state?

- **A · Accepted** · Start with seeded 50/50 patch states. Evaluate cues from the current fields, switch synchronously before each daily advance and reuse that decision throughout all substeps and retries.
- **B** · Draw the initial state from the initial oxygen field and hold it for the first day before switching.
- **C** · Initialize all patches in the proliferation-favoring state and update at the end of each day.

The [old solver](../glioma_twin/growth.py) draws an initial state and updates before advancing day one. For the new reference, save the physical day-zero fields first. Use the already solved oxygen at the start of each interval. For each active patch compute mean viable fraction $\bar C$, available fraction $\bar H$ and mean oxygen cue $\bar z$ over its tissue voxels. Let $n_+$ and $n_-$ be fractions of valid neighbors in the indicated state. Set both neighbor terms to zero for an isolated patch.

$$
\begin{aligned}
k_{-\to+}&=0.035+0.10\bar C+0.10\bar z+0.10 n_+,\\
k_{+\to-}&=0.035+0.10\bar H+0.10(1-\bar z)+0.10 n_-.
\end{aligned}
$$

Rates are in day⁻¹. Use the hazard of the current state and probability $1-\exp(-k\Delta t)$ for at most one flip per biological interval. Use separate reproducible random streams for initialization, patch updates and permutation. No switch occurs at day 56 after the final output. A failed PDE step may not redraw a more favorable biological event. Checkpoint the phase of the daily clock.

### Q72 — When should a matched comparison be flagged or rejected?

- **A** · Reject every corrected local value outside the uncorrected two-state range.
- **B** · Require only the accepted group-mean tolerances and numerical stability.
- **C · Accepted** · Verify analytic bounds on the corrections and corrected inputs, measure actual disruption and report weak or extreme comparisons separately.

For positive uniform base rates and state multipliers in $[1-\epsilon,1+\epsilon]$, the ratio of target to raw group means lies in $[1/R,R]$ with $R=(1+\epsilon)/(1-\epsilon)$. With contrast 0.5 this gives a factor between 1/3 and 3. Individual corrected multipliers can range from 1/6 to 4.5. These are mathematical limits, not biological evidence. A regional correction can change the local ordering of the two imposed coefficients. Record the frequency of such changes and the fractions outside the original range.

**A counterexample worth testing.** Suppose a region has 10% migration-favoring tissue before shuffling and 90% afterward. At contrast 0.5 the two imposed mean multipliers change from 0.6 and 1.4 to 1.4 and 0.6. M4 applies factors of 3/7 and 7/3. At a migration-favoring location the multipliers therefore change from 1.5 and 0.5 to about 0.643 and 1.167. With equal base rates, the local preference reverses even though both regional means match exactly. This is a constructed arithmetic example, distinct from the original day-56 volume reversal.

Require the M3 factor to be one where volume-preserving shuffling guarantees that property. Independently recompute the Q60 means before feedback. For each draw report the tissue-volume-and-time fraction of changed states inside the fixed annotation. Flag zero disruption as uninformative for this diagnostic. Issue a warning below 5% or for a correction outside 0.5–2. A warning does not exclude a draw from the primary comparison. A bound violation beyond tolerance, infeasible match or failed mean check blocks a matched claim. Preserve all failures without searching for another seed.

### Q73 — Should the neighborhood ablation include a frequency control?

- **A · Accepted** · Run the agreed pure removal first, retain identical random inputs and report the resulting change in overall switching frequency.
- **B** · Add a spatially uniform replacement that matches mean switching probability at every update.
- **C** · Add a separate control matching the realized number of switches in each direction every day.

For paired external-burden changes compute the difference between the M2 minus M4 contrast with neighbors and the corresponding contrast without neighbors. Regenerate the local history and its control in each condition. Retain the same starting fields, permutation, parameters and random uniforms. Pure removal measures the total modeled effect of the neighbor term, including changes in switch frequency. To claim an effect of spatial coordination at fixed frequency would require another control.

## What must pass before the first private comparison?

### Q74 — How should the reference solver advance and recover from failure?

- **A** · Start with a fully explicit split scheme and use the smallest stable step for every evolving field.
- **B · Accepted** · Use a transparent first-order split reference, bounded local transfers, stable transport substeps, a converged oxygen solve and implicit edema diffusion and clearance.
- **C** · Begin with a higher-order predictor and corrector for all coupled processes.

For B, start each coupling interval from converged oxygen. Hold patch states fixed on their biological clock. Advance conservative movement, local transfer, growth, death, clearance and vascular response in a documented order. Use updated populations and vessels with the start-of-step oxygen cue for the edema source. Advance edema and solve oxygen at the new state before recording any output. Compare the reverse split order on synthetic examples. The accepted reference is first order in time.

Use an independent float64 calculation on small domains, then check float32 fields with float64 reductions on the Spark. Measure the Euclidean norm of the discrete oxygen residual relative to the sum of delivery-capacity and consumption-capacity norms defined in Q60. Check each connected tissue component. A healthy component with no consumers still has nonzero delivery capacity. A zero denominator is invalid.

As initial safeguards, allow up to 50 nonlinear oxygen iterations per solve and six step halvings on failed advances. Revert all fields, flux totals and clocks on retry. Do not retry an invalid initial component or input. Preserve the last valid checkpoint and diagnostics if retries fail. An iteration cap is a failure limit. Only meeting the residual and balance checks establishes convergence.

### Q75 — Which synthetic examples should establish correctness?

- **A** · Use separate analytic and refinement problems, followed by the accepted full-size Spark demonstration.
- **B · Accepted** · Add a small asymmetric three-dimensional problem shared across the solver, browser and Omniverse so each can be checked against the same coordinates.
- **C** · Require two independently implemented full three-dimensional solvers to agree before integrating either viewer.

| Test | Result to verify independently |
|---|---|
| Closed exchange | With constant $a,b$ and other processes off, $P(t)=P_*+(P_0-P_*)e^{-(a+b)t}$ where $P_*=bC/(a+b)$ and $I=C-P$. For $a=b=0$, preserve both fields. |
| Birth, death and clearance | Check isolated logistic growth. With clearance off, the gain in N equals viable loss from death. With only clearance on, N halves at day 28 under the reference setting. |
| Two adjacent cells | Equal occupancy and capacity give zero net flux. Reverse the gradient to reverse the sign. Fill the destination to block incoming material. Check the external balance separately. |
| Oxygen | With homogeneous $P=0.2$, $I=N=0$, $V=0.4$, $\alpha=1$, $u_P=1$ and $K_O=0.1$, the exact solution is $O=0.5$. Supply and consumption are each $1/6$ in scaled units. Test a disconnected unsupported component as an expected failure. |
| Fluid | For zero leakage and uniform E, check $E(t)=E_0 e^{-\lambda_E t}$. With a localized pulse and no leakage, the integrated excess obeys the same decay under closed boundaries. |
| Matched controls | Zero state contrast recovers M1. Identity permutation gives zero paired difference. A nontrivial balanced shuffle preserves global means. Reproduce the Q72 group example. Separately inject a zero raw mean with a positive target and require rejection. Valid positive base rates and contrast below one cannot produce that failure in a nonempty group. |
| Reproducibility | Restart across a daily update and force a rejected step. Compare with a clean replay using exactly the accepted substeps. Require identical biological draws and clock phase, with matching fields and flux totals at the specified precision. |

Use a 64 mm cube with an off-center layered lesion, a distinct left-side landmark, two mobility classes and a fixed annotation boundary. Define the geometry in physical coordinates. For the smooth manufactured problem prescribe a known time-varying solution and derive its forcing independently. Use a separate sharp-interface case. Verify nominal second-order centered diffusion on the smooth problem in isolation. Check first-order temporal convergence of the split solver.

Compare 2, 1 and 0.5 mm grids and maximum coupling intervals of 0.5, 0.25 and 0.125 day. Vary one axis at a time and verify the other error is negligible. Record actual substeps. Align the 4 mm lattice in world coordinates. Conservatively resample initial occupancy, use common physical baseline boundaries and account for boundary discretization.

For the PDE-only test, freeze the physical group map, permutation, patch histories and imposed coefficient fields. Project the same prescribed fields onto each grid. Reclassifying groups from resampled densities or rematching rates could change the problem during refinement. In the separate coupled test, recompute the groups, CA histories and matching on each grid with paired random inputs and report any change in disruption. Apply the [Q60 criteria](glioma-solver-round-6.md#q60--how-much-numerical-error-is-acceptable).

### Q76 — What should a failed draw do to the Spark pilot?

- **A** · Stop every outstanding job on the first failure.
- **B · Accepted** · Isolate the failed pair, finish independent diagnostics and block the affected comparison and wider rollout until the failure is resolved.
- **C** · Record incomplete combinations and allow a clearly exploratory partial analysis before resolving every failure.

Use one synthetic full-size placement and all four arms for the first 57-state profile. Measure the complete path including storage and replay. After the small tests and profile pass, repeat one authorized private placement with a fixed initialization, one deterministic run and eight paired stochastic draws per other arm. Retain full trajectories for the first four-arm comparison and the agreed summaries for the remaining draws. Report the expected and completed counts. A missing model must never be treated as zero. Never silently replace a seed.

A failure of a shared prerequisite such as registration, corrupted common input or a broken numerical reference stops all dependent work. A private run also requires local access checks and a verified transform. Set the cohort compute and archive budgets only after the profile. Eight draws here describe simulation variability, without establishing sufficient precision for a cohort claim.

## What should the first integrated viewer demonstrate?

### Q77 — How should the viewer distinguish growth from a change in opacity?

- **A** · Start on independently optimized views of each date, with an explicit scale indicator.
- **B · Accepted** · Lock the scale and transfer functions across dates and paired arms by default. Allow an explicit change-from-baseline mode and a separate model-difference mode.
- **C** · Start with a baseline-outline overlay and use change maps only on demand.

Provide three explicit quantities for any available field $X$. Absolute state is $X_m(t)$. Within-arm change is $X_m(t)-X_m(0)$. Paired difference is $X_{M2}(t)-X_{M4}(t)$. Use a labeled, symmetric, zero-centered range for signed maps. A quantitative change or difference uses the source arrays before display conversion. Distinguish the fixed whole-tumor annotation from every evolving field.

The test starts with equal day-zero fields and zero paired difference. Rotate, clip, change opacity and pin a physical location. The pin and full-domain measurements must remain fixed. Swapping the pair flips the difference sign. Show linked slices, time courses and the current value at the pin. Unlocking an individual display range shows a conspicuous warning until relinked. The old single-density archive cannot supply a temporal edema or necrosis map.

### Q78 — What should be the first reviewable implementation milestone?

- **A** · Prioritize an interactive replay of the legacy density with fixed overlays while the solver proceeds independently.
- **B · Accepted** · Specify the shared phantom and data manifest first. Develop viewer and solver in parallel against that reference and review their evidence separately.
- **C** · Prioritize the synthetic six-field computation and present the first combined review only after it passes the numerical checks.

| Accepted sequence | Evidence to bring to review |
|---|---|
| Shared starting point | A synthetic manifest, orientation landmarks, source-precision expected values and an intentionally invalid bundle |
| Viewer work | Browser volume interaction, local-only import and saved-view restore. Separate native Spark volume test with editable opacity. Authorized historical placement after registration checks. |
| Solver work | Independent small-domain results, rate audits, failure tests, manufactured solution and refinement report |
| Integration | A full-size synthetic four-arm profile, archived daily replay and identical quantitative readouts across supported viewers |
| Private evaluation | One authorized placement after Q49 verification, the Q55 ablation and a measured proposal for scaling |

This sequence permits the browser milestone to pass independently, as agreed in Q64. The native requirement remains open until verified. A failed rendering backend must never be recorded as a successful volume test.

## What follows from this round?

[Round 8](glioma-implementation-round-8.md) addresses the physical phantom, local file exchange, independent checks and first review boundary. Production settings depend on measurements on the Spark and browser. Biological interpretation requires separate parameter recovery and validation studies.
