# Round 6 — What should drive the six-field simulation?

**Accepted on 29 December 2026.** The project owner selected the options marked **Accepted** for Q50–Q64. The [decision record](glioma-simulator-decisions.md) covers Q1–Q90, including the [Round 7 benchmark](glioma-benchmarks-round-7.md). This design still requires implementation and experimental verification. The [viewer specification](glioma-viewer-round-5.md) and [glossary](../GLOSSARY.md) define the first milestone and its terminology.

The primary experiment asks whether local organization changes the accumulation of viable tumor outside the fixed day-zero annotation. Its paired endpoint is the day-56 change in external viable burden in M2 minus the corresponding change in M4. A single density cannot distinguish death from migration. The new model should make each contribution auditable.

| Accepted foundation | Accepted choices | Consequence |
|---|---|---|
| Six fields and fixed anatomy, Q6–9 and Q15–19 | Q50–53, Q56–57 | Determine how an evolving image can arise from conserved transfers, movement, growth and loss. |
| Two model families and matched controls, Q10, Q20 and Q30–31 | Q54–55 | Define what a difference between two arms can establish. |
| Parameter uncertainty and independent verification, Q27–29, Q32 and Q49 | Q58–60 | Specify the evidence needed before private integration. |
| Selective replay and local rendering, Q24–26 and Q39–48 | Q61–64 | Bound computation, storage and display costs while protecting the volume data. |

The selected options define the reference design. Equations give its working mathematical form. Biological calibration, numerical convergence and predictive validation are pending. Other options remain available for sensitivity studies.

## What evolves inside a voxel?

### Q50 — How should the initial lesion map to six fields?

- **A** · Use label-specific priors with a joint occupancy constraint, without anchoring to the existing density. Solve oxygen from the resulting initial fields.
- **B · Accepted** · Anchor the reference viable burden to the legacy starting density. Split it into two phenotypes and sample spatially coherent alternatives around that reference.
- **C** · Infer a pre-scan growth history before initializing the first experiment.

The [existing initialization](../glioma_twin/prepare.py) uses a smoothed scalar prior and a small tail beyond the annotation. For a comparable reference, let $C_0=c_0$, $I_0=rC_0$, $P_0=(1-r)C_0$ and $N_0=n(1-C_0)$, where $r,n$ lie in $[0,1]$. Use the necrotic annotation to inform $n$ and the peritumoral abnormality to inform both $r$ and the initial fluid excess. Initialize vascular abundance around a host reference and solve the oxygen equation. A low viable prior in a necrotic area does not imply a known necrotic fraction.

Use the same initialization across the four arms in a paired draw. In sensitivity runs vary viable burden, phenotype shares, interface widths and fluid excess with correlated spatial perturbations. Keep the original whole-tumor annotation fixed for the endpoint. Report how strongly the comparison changes when the legacy anchor is relaxed.

### Q51 — How strictly should growth and movement be separated?

- **A** · Permit both viable populations to divide and move at distinct rates from the start.
- **B · Accepted** · Let P divide and I move in the first reference. Test residual proliferation of I and movement of P separately.
- **C** · Let all viable cells move at the same rate and distinguish the populations only by division and switching.

The strict split is a falsifiable simplification motivated by a [go-or-grow cellular automaton study](https://academic.oup.com/imammb/article-abstract/29/1/49/753882). Here $P,I,N$ are occupancy fractions, $C=P+I$ and $H=1-C-N$ is remaining capacity. With $a$ and $b$ denoting the P-to-I and I-to-P transition rates, a candidate balance is

$$
\begin{aligned}
\partial_t P &= \rho\,g(O)PH-aP+bI-d_P(O)P,\\
\partial_t I &= -\nabla\cdot J_I+aP-bI-d_I(O)I,\\
\partial_t N &= d_P(O)P+d_I(O)I-\lambda_N N.
\end{aligned}
$$

Use a saturating growth response $g$ and immobile necrotic material. Exchange terms cancel in the viable sum. Death transfers occupancy into N. Only removal of N releases this occupied capacity. Count each process once. The coupled deterministic arm is a new reference. Retain the scalar Fisher–Kolmogorov solver as a separate comparator.

### Q52 — What does the automaton change directly?

- **A** · Change the division and diffusion coefficients as in the original scalar experiment.
- **B · Accepted** · Bias only the two phenotype transition rates. Keep the intrinsic division and motility laws common across arms.
- **C** · Change both transition rates and phenotype-specific division and diffusion.

In the reference model write $a=a_0 m_a(s) f_a(O,C)$ and $b=b_0 m_b(s) f_b(O,C)$. The local patch state $s$ favors one direction and disfavors the other. The positive multipliers equal one in deterministic M1. M2 uses the local state. M3 and M4 replay its permuted histories. The PDE alone transfers occupancy. Verify that setting the multipliers to one recovers M1 with all other stochasticity disabled.

This changes the interpretation of matching. In the six-field family the controls match the two imposed transition coefficients before the response functions act. Effective population movement and division can differ through the changing P and I fractions. Keep the original diffusion-and-proliferation comparison identifiable as a separate experiment.

### Q53 — At what spatial and temporal scale should local decisions occur?

- **A · Accepted** · Retain 4 mm patches, six face neighbors and one synchronous update per day. Test 2 and 8 mm patches and a half-day update separately.
- **B** · Use one state per simulation voxel and update at every numerical step.
- **C** · Start with asynchronous events in continuous time.

Use a seeded two-state process. For a patch in state $s$, candidate switching probability over a biological interval $\Delta t$ is $1-\exp(-k_s\Delta t)$, with nonnegative hazard $k_s$ in day⁻¹. Crowding, low oxygen and the fraction of neighbors favoring migration promote the migratory state. Recovery, free capacity and neighbors favoring proliferation promote the opposite state. Use tissue-weighted patch averages and valid neighbors only. An isolated patch has zero neighbor contribution.

As in the [original solver](../glioma_twin/growth.py), the state can exist in an empty tissue patch as a local tendency. A switch in an empty patch creates no cells. Keep the biological clock, patch origin and random streams fixed when refining the PDE. Test direct oxygen responses and oxygen-driven patch switching separately to detect overlapping feedback.

## What does the control actually isolate?

### Q54 — How should we define a successful match?

- **A** · Use fixed baseline groups and weight imposed rates by the current viable-cell distribution in each arm.
- **B** · Use physical voxel-volume weights and redefine the regional groups as the lesion grows.
- **C · Accepted** · Match each externally imposed coefficient over fixed baseline tissue groups using physical voxel volumes. Audit the realized rates and cellular exposure separately.

The three alternatives specify both the group rule and the weighting rule. For C, keep the [original eight groups](../glioma_twin/regional.py) for continuity, crossing baseline viable density bands split at 0.02, 0.20 and 0.50 with baseline diffusivity split at 0.075 mm²/day. Freeze the groups across arms within an initialization. M3 matches over all tissue. M4 matches in each nonempty group. Both use the same fixed permutation of patch histories within a pair. Preserve the tissue volume of each permuted patch and record the actual permutation, since seeds alone need not give the same layout on different hosts.

Under Q52-B, if the base rates are spatially uniform and the multipliers depend only on patch state, this permutation already preserves both global input means. Require M3's correction factors to equal one within numerical tolerance in that case. M4 can still require corrections within groups. Record changed states inside the lesion and the actual correction factors even when the means agree.

For each imposed rate and update, scale the raw shuffled mean to the local target. Two zeros need no correction. A zero denominator with a positive target, an out-of-range correction or a failed tolerance makes the match infeasible. Record the failure and its group. Never silently cap a rate, drop a pair or label an unmatched run as matched. Test alternative group boundaries that do not coincide with a reported analysis cutoff. Keep post-feedback matching as the separate sensitivity experiment agreed in Q20.

### Q55 — What evidence would support a claim about neighboring cells?

- **A** · Limit conclusions to local versus shuffled histories and leave neighbor effects unresolved.
- **B · Accepted** · Add a paired sensitivity experiment with the neighbor term disabled while retaining the other local cues.
- **C** · Require a full factorial analysis of neighborhood, density and oxygen effects before the first comparison.

Shuffling disrupts both spatial coordination and alignment with local oxygen and density. A difference between M2 and M4 alone cannot isolate neighbor interaction. For the sensitivity test, generate new local histories without the neighbor term, rerun the corresponding matched control and compare the two M2-minus-M4 contrasts using common random inputs. Record changes in overall switching frequency. This measures sensitivity to the neighbor term and its downstream effects. It is an additional experiment, outside the four primary arms.

## How do the other compartments respond?

### Q56 — How should oxygen, vascular abundance and edema interact?

- **A** · Prescribe vascular changes from a time schedule independently of the tumor.
- **B · Accepted** · Let hypoxic viable tissue promote a bounded vascular response. Separate oxygen delivery from fluid leakage and preserve a healthy reference state.
- **C** · Resolve individual vessel segments and perfusion networks before the first run.

[Swanson and colleagues](https://pmc.ncbi.nlm.nih.gov/articles/PMC3398690/) modeled interactions among glioma populations, vascular growth and necrosis. [A separate edema model](https://www.frontiersin.org/journals/oncology/articles/10.3389/fonc.2013.00066/full) describes fluid leakage, spread and reabsorption. Our reduced equations are hypotheses. Neither paper validates these particular fields or coefficients.

Use normalized available oxygen $O$ and vascular abundance $V$ in $[0,1]$, a strictly positive baseline $V_b$ in tissue and nonnegative excess fluid $E$ on a declared relative scale. One possible closure with positive constants is

$$
\begin{aligned}
0 &= \nabla\cdot(D_O\nabla O)+s_O F(1-O)
 -(q_P P+q_I I)\frac{O}{K_O+O},\\
F &= \frac{V}{1+\alpha C+\beta N},\\
\partial_t V &= k_b(V_b-V)+k_a C(1-O)(1-V)-k_v NV,\\
\partial_t E &= \nabla\cdot(D_E\nabla E)+k_e VC[1+\chi(1-O)]-\lambda_E E.
\end{aligned}
$$

Use zero normal flux for oxygen and edema at every exterior tissue face. Require positive oxygen supply somewhere in each connected diffusion component. Reject an unanchored component before solving. With neither supply nor consumption, every constant oxygen level on an isolated component would have zero residual.

These are tumor-associated changes relative to a healthy reference. Baseline host metabolism is absorbed into that reference. With no tumor or necrotic material, $V=V_b$, $O=1$ and $E=0$ must stay unchanged. A source-free edema pulse should decay. In the primary experiment changing E alone cannot change tumor growth. Test the migration feedback from Q19 separately. Do not report the integral of a relative edema index as measured fluid volume.

### Q57 — How should necrosis develop and clear?

- **A · Accepted** · Use a smooth oxygen-dependent death rate and first-order clearance of necrotic occupancy. Test zero clearance as a limit.
- **B** · Require a cumulative deprivation history before death, adding an internal memory variable.
- **C** · Convert all viable occupancy below a hard oxygen threshold at an update.

For example, use $d_X(O)=d_{X,\max}/[1+(O/K_d)^p]$ for $X$ equal to P or I. This is a rate, so a brief oxygen dip need not kill an entire voxel. Use a stronger stress level for death than for reversible phenotype switching. Verify the integrated loss of viable occupancy against the gain in N plus its clearance. This formulation cannot represent a fixed deprivation delay. A persistent delay in reference data would motivate option B.

## What counts as a trustworthy calculation?

### Q58 — How should parameter uncertainty enter the pilot?

- **A** · Use one nominal parameter vector and vary one coefficient at a time.
- **B · Accepted** · Build a unit-checked parameter register. Use a small set of bounded distributions for supported quantities and named stress scenarios for weakly constrained assumptions.
- **C** · Assign all unknowns broad independent priors and fit them jointly to the initial annotation.

Each entry needs its symbol, mechanism, units, reference value, admissible interval, provenance, uncertainty type and correlations. Express time in days and distance in mm. Keep a versioned conversion from source units. Positive kinetic scales can use truncated log-normal distributions when evidence supports a multiplicative range. Use beta distributions for uncertain fractions on a bounded interval and a joint distribution for fractions that share capacity. Treat a zero-rate mechanism as an explicit scenario when appropriate. Keep uncertain model structures separate from parameter draws.

The [historical solver](../glioma_twin/README.md#model-choices-and-controls) uses 0.025/day for net scalar growth and 0.03–0.12 mm²/day for a brightness-based diffusion proxy. Applying those numbers directly to a dividing fraction with explicit death or a moving subpopulation changes their meaning. Use the old values to check the scalar comparator only. Set new numerical ranges after checking source definitions. Do not present an arbitrary range as a population distribution.

### Q59 — Which discretization should protect limited tissue capacity?

- **A** · Diffuse each viable population independently, then redistribute excess occupancy locally.
- **B · Accepted** · Exchange material conservatively across cell faces, limiting movement by available space. Use bounded reaction updates and solve oxygen to a residual tolerance.
- **C** · Begin with a monolithic implicit solve for all fields with inequality constraints.

For cell centers $i,j$ separated by $h$, a candidate outward face flux for a mobile fraction $X$ is

$$
J_{i\to j}=\frac{D_{ij}}{h}(X_i H_j-X_j H_i).
$$

Use the same face value with opposite signs in the two cells, include physical face areas and cell volumes, and close exterior faces. Take the harmonic mean of the local mobility coefficients. If the destination is full, its incoming component vanishes. This exclusion law changes the transport model in crowded regions. Compare it with ordinary diffusion on a dilute phantom. When X is the sole occupant and $H=1-X$, the expression reduces to the usual discrete diffusion flux.

Orient each annotation-boundary face from inside to outside. With $J$ the sum of accepted viable fluxes at that face, integrate $\max(J,0)$ and $\max(-J,0)$ separately over physical area and time. Their difference gives net outward transport. Equal and opposite exchanges on a face give zero net flux and zero outward contribution. Using the first term of the exchange formula alone would incorrectly count motion at equilibrium.

Subdivide the update so simultaneous outgoing transfers cannot exceed the available source material or incoming transfers exceed free space. Integrate local exchange and death with nonnegative, balanced transfers. Solve oxygen at the initial state and at each coupling update. Use an implicit edema step if explicit stability would dominate cost. Check coupling order by refinement. Reject a failing step and retry with a smaller interval. Log retries and any violation before correction. Post-step clipping can conceal mass loss.

### Q60 — How much numerical error is acceptable?

- **A** · Accept any calculation with plausible images, bounded values and stable volume ordering.
- **B · Accepted** · Set separate synthetic thresholds for balances, bounds, matching, oxygen and endpoint convergence. Flag unresolved signs before interpreting comparisons.
- **C** · Require bitwise identity across hardware, precisions, time steps and spatial grids.

The following engineering targets are accepted for a synthetic pilot. Record any revisions before examining private outcomes. They have no clinical interpretation and have not yet been measured.

| Test | Required evidence |
|---|---|
| Balance | For a closed synthetic domain, compare the change in total occupancy with integrated division minus clearance. Normalize absolute residual by the larger of initial occupancy, total absolute source and sink integrals, and one voxel of capacity. Require at most $10^{-8}$ in a short float64 reference test and $10^{-5}$ for the float32 replay with float64 reductions. |
| External burden | Independently recompute the change outside the fixed annotation. Require agreement with net outward transport plus exterior division minus exterior death using the same precision targets and the corresponding exterior scale including transport. Test equilibrium and reversal of flow across the boundary. |
| Bounds | Require finite states. In float32 flag any negative normalized field below $-10^{-6}$ or occupancy, O or V above $1+10^{-6}$. E has no upper fraction bound. Log all excursions. |
| Rate matching | For each imposed mean, require absolute error at most $10^{-8}$ in the coefficient's working units plus $10^{-6}$ times the absolute target. Apply the zero-target and feasibility rules in Q54. |
| Oxygen | Require the discrete equation residual norm divided by the summed norms of the delivery-capacity and consumption-capacity terms to be at most $10^{-6}$. Check component supply before normalization and reject a zero scale. Verify the integrated source and sink balance and compare with a transient reference on small domains. |
| Accuracy | Check a manufactured smooth solution on at least three grids and three time steps, refining one axis of error at a time. Require decreasing error and agreement with the declared discretization order on the smooth test. Check a sharp-interface phantom separately. |
| Primary endpoint | For the paired M2 minus M4 contrast, seek a difference between the two finest settings no larger than 0.01 mL plus 1% of the absolute finer contrast under both spatial and temporal refinement. Inspect the two arm changes separately for cancellation. |

Use converged synthetic solutions and fixed physical patch histories to assess PDE error. Then rerun the coupled stochastic model with paired streams to measure changes in switching and endpoint distributions. A seed alone cannot lock histories when the updated fields feed back into switching. Mark a contrast numerically unresolved if its sign changes under refinement or its magnitude is no larger than the observed refinement change. Preserve the strict historical 0.20/0.30 reversal count and report stability flags next to it.

### Q61 — How large should the first Spark run and archive be?

- **A** · Save all six full-precision fields every day for every realization.
- **B · Accepted** · Profile one synthetic placement across four arms for 57 states. After verification, retain one private four-arm example in full and stream daily summaries for the other draws.
- **C** · Save only summary metrics and regenerate all visualization trajectories on demand.

On an illustrative 240 × 240 × 155 grid, the uncompressed float32 field payload is $240\times240\times155\times6\times57\times4$ bytes per trajectory. The actual grid, auxiliary arrays, compression and checkpoint frequency will change the storage requirement.

| Scope | Trajectories | Raw field payload |
|---|---:|---:|
| One arm | 1 | 11.4 GiB |
| One saved example in all four arms | 4 | 45.5 GiB |
| One placement, one deterministic run and eight draws in each other arm | 25 | 284.4 GiB |
| One saved example per arm in all 100 placements | 400 | 4.89 TB |
| Entire crossing with one fixed initialization and parameter vector per placement | 2,500 | 30.53 TB |

First measure wall time per simulated day, oxygen iterations, peak memory, storage throughput, checkpoint size, archive size and replay time. Separate cold setup and steady-state timing. Preserve parameters, grid, versions, seed streams, permutation and restart information. Use a deterministic short replay to verify what can be reconstructed. Stream the full-precision endpoint and uncertainty summaries needed for all draws, including any prespecified voxelwise exceedance counts. Do not estimate uncertainty from only the displayed draw.

The [original crossed study](https://github.com/andandandand/braintumorgeometry/blob/b390a67975ef568793d2fc6581d54b84c6d21e30/glioma_twin/README.md#crossed-anatomy-experiment) used one evolving density. It provides no six-field runtime measurement. Set a wall-time and disk budget from the pilot before expanding the study. Include extra initialization, feedback and ablation runs in that forecast.

## How will a researcher inspect the result?

### Q62 — How should a private presentation reopen a view?

- **A** · Provide instructions for restoring the camera and layers manually.
- **B · Accepted** · Save a small local view recipe. The researcher opens the matching local data bundle and restores the recipe after the viewer verifies the data version.
- **C** · Export a separate self-contained private copy of the data for each saved view.

Keep the presentation link generic. The local recipe can retain a bundle fingerprint, opaque selection keys, arm order, time, draw, camera, cut planes, opacity curves and probe. Keep identifiers, coordinates, paths, credentials, arrays and fingerprints out of public links and network requests. Treat recipes containing spatial information as private. If the bundle does not match, refuse restoration and show the discrepancy. Confirm the application makes no outgoing requests with a bundle loaded.

The [pilot](../glioma_twin/prepare.py) writes arrays in ZYX order and places the XYZ-to-RAS transform in its quality-control sidecar. The [ten-case preparation](../glioma_twin/prepare_cohort.py) copies the pilot anatomy but omits that transform from its own sidecars. Verify the host image, mask, spacing and array order against the original pilot before reusing its transform. For another host, recover its own transform from the corresponding source image and verify the resampled host against the stored arrays. Confirm the label placement in that frame. Do not apply a recorded translation twice.

If verification fails, permit labeled index-space inspection only. Disable physical probes and unverified spatial comparisons. The asymmetric phantom tests viewer orientation independently and cannot establish registration for a private bundle.

### Q63 — What detail may the viewer sacrifice under memory pressure?

- **A · Accepted** · Keep quantitative values at source precision. Use tested 16-bit continuous display textures, lossless categorical labels and a coarse preview during motion when needed.
- **B** · Retain full-precision display textures at all times and reduce the number of simultaneous channels.
- **C** · Require full-resolution textures for every channel and disable paired mode on devices that exceed the budget.

On the example grid two arms, two dates and six 16-bit channels consume about 409 MiB before anatomy, labels and temporary allocations. Start with one visible date per arm, share static layers, evict hidden data and measure whether prefetch fits the 512 MiB texture budget. Benchmark chunk sizes on the actual device. Show a preview badge until refinement finishes. Test thin structures and low-density tails. Compute cutoff counts, probe values and signed differences from the reference data before display quantization. Never infer a small signed difference by subtracting rounded textures.

### Q64 — What if native interactive volumes fail on the Spark?

- **A** · Hold both viewers until native volume interaction works on that machine.
- **B · Accepted** · Report the native test separately. Release a verified browser milestone independently and retain Omniverse as an open requirement. Test a compatible authorized renderer with the same phantom if needed.
- **C** · Require successful native rendering on another authorized machine before releasing the browser milestone.

Require editable opacity, camera rotation, a cut through nested structures and correct saved times in the native test. Record the runtime, device, stage, transfer function and outcome. A rendered movie or animated mesh does not meet the accepted volume requirement. No transfer of private data to another machine is implied by a synthetic compatibility test.

## What follows from this round?

[Round 7](glioma-benchmarks-round-7.md) separates synthetic benchmark inputs from biological evidence, specifies how to test the switching and matching rules and sets the initial implementation sequence. [Round 8](glioma-implementation-round-8.md) specifies the first implementation and its acceptance tests. Actual Spark timings, storage measurements and display tests will determine production settings.
