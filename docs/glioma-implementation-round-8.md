# Round 8 — What must the first working comparison prove?

**Open for review, 29 December 2026.** Q79–Q90 are proposals. The [accepted record](glioma-simulator-decisions.md) ends at Q78. The [version 1 parameter register](glioma-parameter-register.md) is frozen for synthetic verification. No implementation, measured performance or private run is claimed here.

The first review should let a researcher reveal the core, pin an exact point in the surrounding fluid, advance time and distinguish a change within one model from a difference between two models. A separate numerical report should establish how much confidence to place in the values. The shared example needs known answers before the coupled simulator produces plausible pictures.

| Accepted foundation | Open decisions | What the reviewer should be able to check |
|---|---|---|
| Q42, Q45, Q50, Q59, Q66, Q75 | Q79–80 | One physical location and one fixed lesion boundary survive cropping and grid changes. |
| Q41–44, Q62–64 | Q81–83 | A local bundle loads safely, missing data stay visible as missing and the opacity control has a reproducible meaning. |
| Q39–40, Q43–48, Q77 | Q84–85, Q89 | A person can inspect the interior, recover known values and distinguish browser evidence from native volume evidence. |
| Q52–55, Q60, Q68–76 | Q86–88 | The numerical reference conserves the intended quantities and isolates one mechanism at a time. |
| Q26, Q49, Q61, Q78 | Q90 | A first development pass has a clear stopping point before scaling to research data. |

Each recommendation defines an independent choice. Worked examples describe how the recommendations fit together. Selecting a different option may change the corresponding example.

## Can we trust the geometry?

### Q79 — Which physical object should both viewers and the solver share?

- **A** · Use the agreed off-center lesion and left-side landmark in the full 64 mm cube only.
- **B · Recommended** · Use one mathematical lesion, its full cube and a translated crop with unequal axis lengths. Publish exact landmark coordinates for both views.
- **C** · Add an oblique, anisotropic grid and full resampling tests to the first review as well.

Use the cube $[-32,32)^3$ in right, anterior, superior (RAS) millimeters. The synthetic tissue fills the cube. Center three nested ellipsoids at $(6,-4,2)$ mm. Their X, Y, Z radii are (14, 10, 8), (9, 7, 5) and (4, 3, 2) mm. Include points on a surface in its enclosed ellipsoid. Assign the innermost matching region first, from core to enhancing shell to peritumoral shell. The outer ellipsoid defines the fixed baseline. Its continuous volume is approximately 4.69145 mL. Report voxelized volume separately.

Assign low mobility and a static anatomy intensity of 0.4 for $x<6$ mm. Use high mobility and intensity 0.8 elsewhere in the cube. These two tones test the anatomy layer and imply no MRI tissue classification. Anchor the 4 mm patch lattice to the cube's lower corner.

Add a calibration marker in $[-25,-21)\times[9,13)\times[13,17)$ mm as an overlay only. It must leave the biology, tissue mask, class map and measurements unchanged. The asymmetric crop is a view of the same samples. Never solve a different boundary-value problem on the crop.

Store arrays in Z, Y, X order with zero-based indices. Map X, Y, Z voxel centers to physical coordinates through an explicit affine. At 1 mm spacing the cropped array has shape (32, 40, 48) and its first center is $(-25.5,-17.5,-11.5)$ mm. Use a Z-up stage with one unit per mm. Preserve the world transform independently of camera centering.

| Landmark | Full index Z, Y, X | Crop index Z, Y, X | RAS and stage X, Y, Z in mm |
|---|---|---|---|
| Left marker | 46, 42, 8 | 26, 28, 2 | −23.5, 10.5, 14.5 |
| Core | 34, 27, 38 | 14, 13, 32 | 6.5, −4.5, 2.5 |
| Enhancing shell | 34, 27, 44 | 14, 13, 38 | 12.5, −4.5, 2.5 |
| Peritumoral shell | 34, 27, 49 | 14, 13, 43 | 17.5, −4.5, 2.5 |

These are checks against analytic geometry. Verify a round trip through the manifest and stage to within 0.001 mm and recover the same voxel on linked slices. A negative test swaps two axes without updating the transform. The landmark check must fail. The [existing surface scene](../glioma_twin/scene.py) uses a camera-centered composition that should not define scientific coordinates.

### Q80 — How should partial boundary voxels enter the invasion endpoint?

- **A** · Use binary voxel-center membership on each grid and report the resulting boundary error.
- **B** · Use one very fine binary reference mask and evaluate all projected solutions on that reference grid.
- **C · Recommended** · Use fixed physical coverage fractions for the synthetic refinement tests. Keep native binary labels for historical measurements and test their sensitivity separately.

Generate one high-resolution physical reference for the synthetic lesion. For center sampling, the outer ellipsoid occupies 4.691625 mL at 0.25 mm and 4.691515625 mL at 0.125 mm. Require the finer result and the change between levels each to be within 0.01% of the analytic volume. Halve the spacing again if necessary. Use the finer accepted reference for projection.

Apply the [legacy initialization rule](../glioma_twin/prepare.py) in physical units, smoothing the scalar prior with a Gaussian of standard deviation 1.25 mm before resetting the core to 0.025. Apply the accepted regional shares, then average the resulting occupancies and initial fluid index conservatively onto each grid. Recompute oxygen from the projected state. Keep categorical display labels separate from fractional measurement weights.

Let $w_i$ be the fraction of tissue in cell $i$ outside the original annotation and $v_i$ its tissue volume in mL. Define $B_{\rm out}=\sum_i w_i(P_i+I_i)v_i$. For a signed transfer $T_{ij}$ in mL from cell $i$ to $j$, the contribution to external burden is

$$
\Delta B_{\rm out}^{\rm transport}=\sum_{\text{faces }i,j}(w_j-w_i)T_{ij}.
$$

Count each face once, using the accepted transfer after any substeps. Weight division and death by the same exterior fractions. A 0.2 µL transfer from a cell with $w_i=0.25$ to one with $w_j=0.75$ contributes 0.1 µL externally. With binary weights this reduces to the original boundary sum. Report the weighted balance as a discrete approximation. It does not resolve individual cell crossings within a partially covered voxel.

Check initial external viable burden independently by integrating on the fine reference before projection. Multiplying mean exterior coverage by mean concentration can differ from averaging their product. Report that projection error in mL for each grid, separately from the conservation residual and day-56 refinement error. Passing conservation cannot establish correct localization.

## What goes into the viewer?

### Q81 — Which storage layout should anchor the first release?

- **A** · Use chunked HDF5 for the scientific archive and a separate exporter for each viewer.
- **B · Recommended** · Use a versioned JSON manifest and Zarr v3 for new scientific arrays. Generate viewer-specific derivatives and adapt legacy NPZ archives without changing their meaning.
- **C** · Store independent per-field, per-date binary tiles and maintain a project-specific storage specification.

Keep the manifest independent of the chosen container. Require the data version, model family, arm, draw, observation kind, saved days, grid shape, affine, axis order, crop offset, units, field type, precision, coverage, provenance, reference settings and asset checksums. Identify an individual trajectory, ensemble statistic, fixed annotation and summary-only result separately. A summary cannot satisfy a voxel request. A modeled zero has a different meaning from an unavailable value.

For B, start with one array per field and realization, ordered time, Z, Y, X, chunked one date by up to 64 × 64 × 64 voxels. Static layers occur once. Preserve source precision, little-endian numeric bytes and lossless categorical labels. Use an uncompressed reference fixture first, then compare lossless compression and smaller chunks using actual measurements. Keep a required-chunk inventory so a missing required chunk never becomes an implicit fill value. Explicitly record intentional all-fill chunks. See the [Zarr core specification](https://zarr-specs.readthedocs.io/en/latest/v3/core/index.html).

On import, reject contradictory transforms, mismatched array sizes, invalid versions and failed checksums for affected views. For a legacy archive with missing or unverified physical metadata, permit explicitly labeled index-only inspection under Q62 and disable physical probes and spatial comparisons. A missing optional field disables its own control. A missing required field prevents the dependent comparison. Reproduce the [legacy saved draw](../glioma_twin/growth.py) without inventing fields for discarded realizations.

### Q82 — How should the private viewer open a large local bundle?

- **A · Recommended** · Distribute a self-contained HTML viewer and a separately selected indexed data file. Read only the ranges needed for the current view.
- **B** · Distribute a self-contained viewer with a directory picker for the chunk tree.
- **C** · Package the viewer as a desktop application with an embedded browser and a local reader.

For A, keep executable code in the viewer. The selected file contains only a bounded manifest and indexed blocks. Use local byte ranges via the [File API](https://www.w3.org/TR/FileAPI/). Store source-precision or lossless measurement blocks separately from display textures so a user can probe the original value. Validate lengths and offsets before allocation, bound decoded sizes and verify integrity before using a block. Never load the entire archive to select one day. A file with display derivatives alone must explicitly disable source-precision probing.

Require a cold start offline, no network requests from the viewer, no automatic persistence of imported data and no embedded third-party scripts. Keep saved views local and explicit. Test an invalid bundle, a bundle with a missing block, cancellation during a time change and restoration with the wrong data version. The presentation may link to the generic viewer. It must not reveal the private volume, its path or its identifiers.

### Q83 — What should an opacity of 8% actually mean?

- **A** · Interpret every slider over the same 1 mm path and adjust the presets if necessary.
- **B · Recommended** · Keep the agreed percentages. Interpret anatomy over 100 mm and biological channels over 10 mm at the top of each transfer curve.
- **C** · Use a common 10 mm reference for all channels, including anatomy.

At maximum intensity, 8% opacity per millimeter would absorb about 99.87% of the light along an 80 mm path. With an 8% reference over 100 mm the same path absorbs about 6.45%. This distinction determines whether the brain hides a deep lesion.

For channel $k$, let $A_k$ be the slider as a fraction, $L_k$ the reference path in mm and $f_k(v)$ the editable transfer curve in $[0,1]$. Combine extinction at each spatial sample before front-to-back compositing.

$$
\sigma_k=-\log(1-A_k)f_k(v)/L_k,\quad
\alpha(\Delta s)=1-\exp(-\Delta s\sum_k\sigma_k),\quad
c=\frac{\sum_k \sigma_k c_k}{\sum_k\sigma_k}.
$$

Use linear colors. Zero total extinction is transparent. Treat 100% as a documented finite approximation, for example 0.99999, and avoid a logarithm of zero. Begin with clamped linear ramps from zero to one at normalized anatomy 1, P 0.8, I 0.2, N 0.8 and E 1. Oxygen and vascular abundance start disabled, as in Q44. Preserve custom curves and reference paths in the saved view.

Test a homogeneous slab at steps of 0.25, 0.5, 1 and 2 mm. Include partial steps at clipping boundaries. Require absolute error at most 0.005 in final alpha and each premultiplied linear color channel against the analytic result before tone mapping. Reversing the channel list must meet the same tolerance. This convention stabilizes display opacity. It does not convert an MRI intensity into a tissue fraction.

### Q84 — What should someone be able to see in the first minute?

- **A** · Open a single rotating volume with manual controls and let the researcher find the lesion.
- **B · Recommended** · Open a stationary, lesion-centered view with faint anatomy, an obvious clipping handle, layer isolation, linked slices and a time control. Offer a guided comparison that remains fully interactive.
- **C** · Start directly in paired M2 and M4 view with linked cuts and a difference map.

Start with the familiar [GrowCut-inspired colors](glioma-viewer-round-5.md#q44--what-should-a-voxel-containing-several-visible-layers-look-like). Offer a short path through brain context, core isolation, a clipped fluid layer and the paired comparison. Keep the case, field, model, day, draw and data origin visible. A stored annotation remains marked as fixed while time advances. Provide keyboard stepping, reset, labels independent of color and a visible indication when appearance is unlinked.

Use an explicitly labeled **scripted display test** before solver output exists. For all 1 mm sample centers in the peritumoral shell set the fluid index to 1 in both test arms on day 0. On day 7 set the shell to 0.75 in M2 and 0.875 in M4. Leave the other samples unchanged. At the peritumoral landmark the probe must report −0.25 for M2 change from baseline and −0.125 for M2 minus M4. Reversing the pair gives +0.125. Fading the brain, moving the camera and clipping away the selected point must leave its stored coordinate and measurements unchanged. Show when the pin is outside the visible cut. These values are test inputs, never research results.

### Q85 — What will count as an Omniverse volume result?

- **A** · Use a renderer-specific native volume implementation first and add portable volume exchange afterward.
- **B · Recommended** · Export OpenUSD volumes with relative OpenVDB field assets and test an editable native volume material on the Spark. Report export, rendering and interaction as distinct outcomes.
- **C** · Require two native rendering paths to pass the same checks before reporting a native milestone.

Use [OpenUSD field assets](https://openusd.org/release/api/class_usd_vol_open_v_d_b_asset.html) with the verified index-to-world mapping and actual saved dates. Test [NVIDIA RTX Scientific and IndeX settings](https://docs.omniverse.nvidia.com/materials-and-rendering/latest/rtx_scientific_index.html) if that runtime is available. These APIs document candidates. The installed ARM64 renderer still needs a direct compatibility test.

Move the stage with its relative assets, reopen it, toggle two fields independently, change opacity without regenerating geometry, expose an interior landmark with a cut, rotate and switch between two saved dates. Record runtime versions, material, transform, device and outcome. A valid stage alone establishes export. A headless image alone establishes a render. Only live manipulation establishes interaction. Preserve the independent browser milestone if native interaction is unavailable.

## Can we reproduce and explain the numbers?

### Q86 — How should each local biological update be calculated?

- **A · Recommended** · Use exact solutions for the individual local processes with frozen inputs and record each actual increment.
- **B** · Use a common adaptive positive explicit integrator for the local processes.
- **C** · Solve the coupled local reaction system implicitly after each transport update.

Preserve the accepted first-order split in [Q74](glioma-benchmarks-round-7.md#q74--how-should-the-reference-solver-advance-and-recover-from-failure). At the beginning of a coupling interval take the converged oxygen and the current daily patch state. Hold the oxygen cue and matched coefficients fixed through that interval. After transport, use each substep's output as the next substep's input.

| Process | Reference calculation |
|---|---|
| Phenotype exchange | Use the analytic Q75 solution at fixed $a,b$ and conserve $P+I$. If both rates vanish, leave P and I unchanged. For directional transfer totals integrate $aP(t)$ and $bI(t)$ over the substep. |
| Birth | With $K=1-I-N$ and $r=\rho g(O)$, solve $\dot P=rP(K-P)$ by $P'=KP/[P+(K-P)e^{-rK\Delta t}]$ for $K>0$ and $P>0$. With no capacity or no P there is no birth. |
| Death and clearance | Multiply each viable fraction by its survival factor $\exp(-d_X\Delta t)$ and add the exact losses to N. Then multiply the updated N by $\exp(-\lambda_N\Delta t)$. |
| Vascular response | At the updated $C,N$ and frozen oxygen, set $A=k_b V_b+k_a C(1-O)$ and $B=k_b+k_a C(1-O)+k_vN$. Use $V'=A/B+(V-A/B)e^{-B\Delta t}$ for positive B. If $B=0$, V is unchanged. |
| Fluid and oxygen | Use the updated cells and vessels with the interval's starting oxygen for the leakage source. Advance fluid implicitly and recompute oxygen before recording the new state. |

Use the realized changes for the global and exterior balances. A starting rate multiplied by the entire step can misstate the change. These exact substeps do not make the complete split solution exact. Test the order and refinement from Q75 and discard rejected-step contributions.

### Q87 — What must be preserved to isolate each experimental change?

- **A** · Retain the required permutation, group map, seeds and restart records and regenerate patch draws in the original environment.
- **B · Recommended** · Save the physical patch grid, independent random inputs or an exactly reproducible keyed stream, the actual permutation, frozen group map and accepted update history.
- **C** · Save every intermediate field and every random draw for every step and realization.

The [historical matcher](../glioma_twin/regional.py) builds groups from its supplied diffusivity. Keep a distinct baseline grouping map in the new family. A homogeneous mobility control at 0.10 mm²/day would otherwise move every voxel above the 0.075 boundary. Assert that the baseline group identities are unchanged when changing transport alone. Empty groups are unavailable and have no matching statistic.

Preserve the [destination-to-source permutation](../glioma_twin/shuffle.py) and key random inputs by placement, initialization, paired draw, physical patch, biological interval and purpose. Exclude the arm from keys that should be common. In a numerical replay hold histories and imposed maps fixed. In a mechanistic ablation reuse the uniforms but regenerate the changed histories and their controls.

| Intervention | Remove | Retain |
|---|---|---|
| Direct oxygen effect on transfer off | Set $\gamma=0$ in both transfer rates. | Both oxygen terms in the patch hazards and oxygen effects on other mechanisms |
| Patch oxygen effect off | Remove both $\bar z$ and $1-\bar z$ terms from their respective hazards. | The direct response, density and neighbor terms. Substituting $\bar z=0$ would still drive the reverse switch. |
| Neighbor effect off | Remove both neighbor contributions without frequency retuning. | Shared uniforms and all other cues. Report the change in overall switching frequency. |
| Zero CA contrast | Set $\epsilon=0$ for every stochastic arm. | The deterministic oxygen and transport laws. All fields should agree with M1 within tolerance. |

### Q88 — How strict should the independent verification be?

- **A** · Use the approved independent small-domain reference, Q60 thresholds and Q75 tests without additional verification cases.
- **B · Recommended** · Add an independent calculation for each isolated mechanism and a small set of deliberately invalid inputs. Require both the expected passes and the expected failures.
- **C** · Require two independent full solver implementations and agreement on every synthetic case.

Retain all [Q60 thresholds](glioma-solver-round-6.md#q60--how-much-numerical-error-is-acceptable) and [Q75 examples](glioma-benchmarks-round-7.md#q75--which-synthetic-examples-should-establish-correctness). Proposed additional conditions follow.

| Check | Proposed passing result |
|---|---|
| Closed-form local updates | On bounded one-step examples, absolute errors at most $10^{-10}$ in float64 and $2\times10^{-6}$ in float32. Test zero-rate limits and full capacity. |
| Fluid diffusion | Start a positive constant plus a cosine mode on a regular no-flux interval, extruded into 3D. Require absolute errors in both mean and amplitude of at most $10^{-9}$ for float64 and $5\times10^{-6}$ for float32 after one implicit step. Then refine toward the continuous solution. |
| Oxygen | Apply the relative residual limit of $10^{-6}$ separately to every connected component. A small unsupported component must fail even when the full-domain norm is small. |
| Smooth convergence | For a nonstationary prescribed solution, require observed order at least 1.8 for isolated centered spatial diffusion and 0.9 for first-order time splitting on the finest two refinement levels. Confirm decreasing errors over all three levels. |
| Rollback and invalid data | Force a retry at a daily boundary. Compare with clean replay on the accepted substeps. Separately reject a broken axis transform, missing required block, impossible rate target and unsupported oxygen component. |

For the fluid test take cell centers $x_j=(j+1/2)h$ on $[0,L]$, $L=nh$, zero source, uniform $D_E$ and an initial field $1+0.25\cos(\pi x_j/L)$. The no-flux discrete mode has positive decay constant $\mu_h=4D_E\sin^2(\pi/(2n))/h^2+\lambda_E$. One backward Euler step scales its amplitude by $1/(1+\mu_h\Delta t)$, while the mean scales by $1/(1+\lambda_E\Delta t)$. A spatially uniform pulse alone cannot detect an incorrect diffusion stencil.

At fixed physical times, compute each field's root mean squared error weighted by tissue volume. For refinement by two, estimate order as $\log_2(e_{\rm coarse}/e_{\rm fine})$. Use cases with a known nonzero leading error. If errors reach the precision floor, report the observed floor and repeat with coarser levels or higher precision. A zero denominator cannot establish convergence order. Do not apply smooth-order requirements to discontinuous tissue boundaries.

## When should the first development pass stop?

### Q89 — When has the browser met the performance target?

- **A** · Evaluate the median on the 64 mm phantom and publish larger-volume measurements separately.
- **B** · Require the single-view thresholds for full-resolution paired mode on every tested device.
- **C · Recommended** · Check the agreed single-view targets at a stated quality on a representative full-size synthetic volume. Report paired mode and cold loads separately.

The small phantom establishes correctness. Use a second, entirely synthetic 240 × 240 × 155 test volume for performance, with fixed content, camera path, visible layers and quality settings. Log device, operating system, browser, GPU, actual drawing-buffer size, resident volume textures, decoded CPU memory and cache state. Replay three 15-second rotations and at least 20 cached time changes per run following warm-up.

At 1280 × 720, require at least 300 distinct frames in every 15-second rotation including all stalls, and a 95th percentile frame interval of at most 50 ms. In each run require the 95th percentile of cached changes to show the correct requested frame in at most 500 ms, and peak resident volume textures at most 512 MiB. Report time to the final refined frame separately, identify every preview and include a full-quality still check. Do not move an expensive load outside the measured interval by labeling an uncached observation cached. Run one fresh offline launch and separately report cold import time. A measured pass applies only to the stated test configuration.

### Q90 — How much implementation should be included before the first review?

- **A** · Stop after the manifest, mathematical geometry and independently calculated expected values are reviewable.
- **B · Recommended** · Stop at an end-to-end synthetic demonstration with an offline browser viewer, independent numerical checks and a separately recorded native volume outcome.
- **C** · Continue through the full four-arm, 57-state synthetic Spark profile before the first review.

Under B, the first review would include a generated phantom and crop, a bundle with a known failure, scripted display checks, interactive transparency and clipping, saved-view replay and a separate outcome for each backend. Require at least one computed small-domain solution to pass through the same manifest into the browser. At a saved time compare the source-precision probe with an independent analytical value, such as the source-free fluid decay from Q69. Include the commands, data and parameter versions, numerical report and performance status. Label unavailable or unmeasured checks explicitly. A scripted change cannot stand in for a solver trajectory.

This is a **development checkpoint**. It cannot satisfy Q39's eventual private-placement requirement, the Q49 numerical acceptance gate or the full Spark profile. The [approved delivery sequence](glioma-benchmarks-round-7.md#q78--what-should-be-the-first-reviewable-implementation-milestone) still applies. No private inputs, presentation changes, cohort runs or release claims are part of the proposed first pass.

## What remains after this round?

If the proposed scope is accepted, the next useful evidence should come from a working synthetic example. Choose final chunk sizes, compression, native backend configuration and the full-study budget from measurements. Revisit design only where implementation exposes a failed assumption or an unresolved trade-off. Keep biological calibration and longitudinal validation as separate research milestones.
