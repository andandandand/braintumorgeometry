# Coupled evolution and native volume rendering

**Goal** — Run the [agreed synthetic benchmark](../../glioma-benchmarks-round-7.md) for all 57 dates, visualize measured state changes and check the native material against controls.

**Architecture** — Project the shared physical phantom onto three grids. Use a matrix-free oxygen solve and a daily, physically anchored patch clock. Save all four trajectories on the main grid. Stream full-domain summaries, then derive an offline browser bundle and native volumes from those same snapshots.

**Scope** — The 64 mm phantom, provisional [register v1](../../glioma-parameter-register.md), one primary paired draw and four arms. The historical scripted viewer remains reproducible. No data from private placements.

- [x] Verify projection on 2, 1 and 0.5 mm grids, analytic volume, conservation and marker exclusion in `synthetic_twin/test_evolution.py`.
- [x] Test `synthetic_twin/scale.py` against the small reference. Run a short Spark trial, then save the four 1 mm trajectories for days 0 through 56.
- [x] Verify archive completeness, replay and balance. Compare intervals and grids, separating prescribed controls from coupled reruns. Mark numerically ambiguous signs explicitly.
- [x] Validate an indexed bundle with changing P, I, N, E, O and V. Check clipped and paired views, saved dates, playback and measurements in Chrome against the source files.
- [x] Diagnose the original Omniverse failure and test the replacement on the GPU with temporal and channel controls. Record limitations independently of browser results.
- [x] Attach the report, scripts and synthetic artifacts to the public project, verify the commit and update the Kanban cards.


## Results

The [report and reproduction guide](../../../synthetic_twin/EVOLUTION.md) links the 23 measured Spark profiles, offline viewer, two movies and portable Omniverse stage. Seven additional draws check the sensitivity of the primary comparison to the seed. The external difference was positive on six of eight draws. Changing the time step removed the high-threshold reversal in the main example.

The headless native checks cover 57 dates, seven channel isolates, clipping, opacity and four full-stage comparisons. The live desktop task remains in review on the [Kanban](https://github.com/users/andandandand/projects/20/views/1). Use the four camera presets in Omniverse and the WebGL viewer for free orbit.
