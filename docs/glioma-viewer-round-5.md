# Round 5 — The first interactive volume viewer

**Accepted on 29 December 2026.** The project owner selected the options marked **Accepted** for Q39–Q49. Other options are preserved for context. See the [complete design record](glioma-simulator-decisions.md), [glossary](../GLOSSARY.md) and [six-field solver specification](glioma-solver-round-6.md). These are release requirements. Implementation and measured results are pending.

The first milestone must let an investigator rotate a brain, look through it, hide a compartment and inspect how a simulation changed. The central constraint is that the [current solver](../glioma_twin/growth.py) saves one evolving density per arm. The [current renderer](../glioma_twin/scene.py) builds cutaways and surfaces. A genuine volume viewer needs the original three-dimensional arrays. A movie alone cannot support arbitrary views or a physical voxel probe.

The current data can demonstrate **temporal change in model density** and **spatial relationships to fixed annotations**. The first six-field integration will permit independent biological trajectories. These two capabilities need separate acceptance tests.

## What should the first release show?

### Q39 — Which reference cases should qualify the viewer?

- **A** · Start with an asymmetric synthetic phantom only.
- **B · Accepted** · Qualify on the phantom and one authorized private placement with all four original arms, the first paired draw and all five saved days.
- **C** · Require the complete ten-lesion, ten-host collection at first release.

The phantom gives known answers for orientation and opacity. One real geometry tests nested and partially overlapping structures. A second private case with different placement or a different model ordering would be a useful regression check before cohort rollout. Keep the phantom reproducible without research data.

### Q40 — How many live views belong on the initial screen?

- **A** · One brain with a model selector.
- **B · Accepted** · A large single-brain view and an optional linked pair. Default the pair to local CA and the regional control, with a signed difference view.
- **C** · Require four simultaneous full-resolution volumes immediately.

The pair addresses the primary scientific contrast while retaining enough screen space to see a small lesion. Keep time, camera, clipping and transfer functions linked by default. Display the subtraction order and units. Disable pointwise differences on incompatible grids. The accepted four-view mode remains in scope for the platform.

### Q41 — What can the browser receive?

- **A · Accepted** · Load a selected private bundle locally. A public test build uses only a generated phantom. Keep the research build self-contained, free of third-party scripts and unable to transmit imported content.
- **B** · Deliver authorized volume chunks from an authenticated private service after checking the data-use terms and the audience.
- **C** · Keep source voxels on the Spark and stream rendered frames to authorized viewers.

Access to presentation videos does not establish access to reusable voxel arrays. A browser receiving voxels can retain them. If a viewer is allowed to see frames only, file access should remain disabled. Saved views should contain no patient identifiers, local paths, embedded credentials or raw arrays.

## How should rendering and data exchange work?

### Q42 — What connects the solver, browser and Omniverse?

- **A** · Give each viewer a separate importer for the historical archives.
- **B · Accepted** · Adapt existing NPZ archives to one versioned manifest. Use chunked reference storage for new runs and derive browser and Omniverse representations from it.
- **C** · Choose a renderer-native file as the sole scientific archive.

The manifest describes axes, physical spacing, orientation, voxel-center convention, coordinate transform, crop origin, units, field type, actual time samples, model family, arm, draw, provenance, validity mask and checksums. Missing information must remain explicit. Verify cross-volume registration before enabling linked physical measurements. A shared array shape alone cannot establish registration.

Candidate formats include [Zarr for chunked arrays](https://zarr-specs.readthedocs.io/en/latest/v3/core/index.html) and [OpenUSD volume fields](https://openusd.org/release/api/class_usd_vol_volume.html) with OpenVDB data where appropriate. Preserve original precision for scientific measurements. Use nearest-neighbor sampling for categorical labels and interpolated sampling only for continuous fields.

### Q43 — Which rendering path should we prove first?

- **A · Accepted** · Prove desktop browser ray casting with WebGL2 3D textures. In parallel, test a small OpenUSD volume with editable transfer functions on the actual Spark.
- **B** · Require WebGPU as the first browser backend.
- **C** · Require both browser backends and full native Omniverse parity before any viewer release.

The [WebGL2 3D texture API](https://developer.mozilla.org/en-US/docs/Web/API/WebGL2RenderingContext/texImage3D) and [NVIDIA RTX Scientific documentation](https://docs.omniverse.nvidia.com/materials-and-rendering/latest/rtx_scientific_index.html) describe candidate capabilities. The existing Spark surface renders do not verify volume support in the installed ARM64 runtime. Record a separate result for the native smoke test. A mesh, screenshot or movie cannot pass it.

### Q44 — What should a voxel containing several visible layers look like?

- **A** · Give one compartment priority and suppress the rest at that voxel.
- **B · Accepted** · Give each visible channel an independent color and opacity curve. Combine optical contributions within a sample before compositing along the ray. Offer one-click isolation and clipping.
- **C** · Require separate views for all overlapping fields.

Use the [GrowCut reference](https://github.com/andandandand/evolution-rules-of-deterministic-ca-for-multichannel-brain/blob/master/3D-GrowCutSegmentation.png) as a starting appearance. Keep the brain faint and the pathology legible. Test that changing the order of the layer list does not change the mixture. Correct opacity for ray step length so quality changes do not make a structure disappear. The mixture is a display convention, not a measure of cellular composition.

The agreed GrowCut preset starts with the following editable settings. Percentages describe opacity controls at a reference sampling distance. They have no biological units. Treat the first saved annotation and an evolving model channel as distinct layers even when they use similar colors.

| Layer | Color | Starting opacity |
|---|---|---|
| Brain anatomy | White | 8% |
| Proliferating tumor | Red | 85% |
| Infiltrating tumor | Orange | 45% |
| Necrotic occupancy | Purple | 90% |
| Edema | Yellow | 25% |
| Oxygen availability | Blue gradient | Off |
| Vascular abundance | Pink | Off |

The six-field preset applies when the solver supplies these channels. For the original runs, show the single density and explicitly labeled fixed masks. Do not assign the evolving density to a proliferating or infiltrating channel.

### Q45 — Which depth should a click select?

- **A** · Always select the first sample that crosses a display-opacity threshold.
- **B · Accepted** · Use the active slice or clipping plane for exact picking. For a free-space click, offer the strongest contribution and an adjustable depth cursor. Pin the resulting physical coordinate.
- **C** · Restrict scientific probing to orthogonal slices.

The same ray may pass through brain, edema and necrosis. The probe should show a crosshair in all three slices, physical and voxel coordinates, field values, units, time course and model difference when defined. After selection, fading a layer must not move the pin. Explicitly identify approximated readings when only display data are present.

### Q46 — How should the timeline handle gaps and fixed labels?

- **A · Accepted** · Snap to days 0, 7, 14, 28 and 56 for legacy runs. Show the actual day, draw and model. Keep the annotation layers visibly labeled as fixed day-zero references.
- **B** · Also offer a clearly marked interpolated preview between saved dates, with quantitative readouts limited to saved observations.
- **C** · Require a daily replay of the original models before showing any temporal comparison.

Independent opacity controls apply to brain, model density, enhancing-region annotation, peritumoral abnormality and necrotic-core annotation. Keep unavailable channels absent or disabled. Hiding or clipping a layer cannot change a whole-brain measurement. Preserve the daily schedule for future six-field runs.

## What evidence should we require?

### Q47 — What performance target should guide GPU memory management?

- **A · Accepted** · Prioritize an ordinary desktop or laptop browser. Begin with a configurable 512 MiB budget for resident volume textures, 20 frames/s during rotation at a 1280 × 720 single-view viewport and a 500 ms target for a cached time change.
- **B** · Prioritize workstation fidelity, allowing larger allocations and slower interaction.
- **C** · Require phone, tablet and desktop parity from day one.

These are agreed targets awaiting measurement. Record the machine, browser, viewport, rendering quality, warmed-cache timings and cold-load latency. Measure paired mode separately. On an illustrative 240 × 240 × 155 grid one float32 scalar occupies about 34 MiB. Six fields for two arms and two times already cost about 817 MiB before anatomy, labels or scratch storage. Share static layers, stream only visible fields, evict old time steps and refine after motion. Display a lower-resolution indicator whenever applicable.

### Q48 — What must pass before we call the viewer reproducible?

- **A** · Visual inspection and a playback demonstration.
- **B · Accepted** · Require a replayable view, quantitative agreement with the source, privacy checks and recorded performance on the reference device.
- **C** · Also require identical pixel output across all GPU vendors and viewers.

The acceptance suite includes the following checks.

| Test | Passing behavior |
|---|---|
| Known geometry | Match a left/right asymmetric phantom, known landmarks, voxel centers, physical scale and slice intersections. |
| True volume rendering | Rotate and clip a nested phantom to reveal interior structures. Independently hide each channel. Changing ray step size keeps opacity within a documented tolerance. |
| Numerical fidelity | Reproduce threshold counts from the original arrays at 0.20 and 0.30. Compare against the corresponding displayed draw in the independent report. Keep full precision metrics separate from display quantization. |
| Linked comparison | Identical inputs produce zero difference. Swapping the pair flips its sign. A grid mismatch disables subtraction until a validated transform is available. |
| State and time | Restore the data version, placement, arm, draw, day, camera, clipping, transfer functions and probe. Reject incompatible versions and discard late results from an earlier selection. |
| Privacy | Verify the chosen access boundary, including direct asset requests. Inspect the network log for unintended transmission and confirm private data stay out of public artifacts. |
| Performance | Record frame-time distribution, cached and cold time changes, peak texture allocation and recovery from memory pressure. |

### Q49 — When can the solver advance to the first integrated demonstration?

- **A** · Integrate as soon as the six channels produce plausible images.
- **B · Accepted** · Require independent equation checks, conservation and boundedness tests, refinement and a reproducible synthetic run before the first private six-field comparison.
- **C** · Require full longitudinal predictive validation before any mechanistic demonstration.

Test phenotype transfer with transport off, death and clearance accounting, no-flux boundaries, oxygen balance and edema clearance. Compare against a manufactured solution and a refined grid and time step. A no-contrast configuration should recover the corresponding deterministic equations when all other stochastic effects are disabled. Log the full configuration and seed streams. Set numerical tolerances before inspecting cohort results. Forecast validation remains a separate requirement for patient-specific claims.

## What follows from this round

The local bundle separates permission to inspect individual voxels from permission to view a presentation. If only a movie is available, the viewer cannot recover arbitrary slices or measurements. The accepted first milestone calls for a real browser volume and a separate native volume test. Each needs its own pass or failure record.

[Round 6](glioma-solver-round-6.md) specifies six-field dynamics, numerical tests, selective archiving, local view restoration and the independent release of a verified browser milestone. [Round 7](glioma-benchmarks-round-7.md) sets the shared benchmark and distinguishes absolute state, change from baseline and paired difference. [Round 8](glioma-implementation-round-8.md) defines the synthetic prototype and its checks.
