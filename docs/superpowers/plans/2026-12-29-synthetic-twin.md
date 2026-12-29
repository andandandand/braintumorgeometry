# Synthetic volume prototype implementation plan

**Goal** — Pass an independently checked synthetic computation through an inspectable offline viewer on the first review branch.
**Architecture** — A Python producer writes Zarr and an indexed bundle. A standalone WebGL2 viewer and an OpenUSD exporter consume the same synthetic fields. The reference checks execute on CPU and CUDA.
**Stack** — Python, NumPy, SciPy, PyTorch, Zarr v3, WebGL2, OpenVDB and OpenUSD.
**Specification** — [Round 8](../../glioma-implementation-round-8.md), [benchmark](../../glioma-benchmarks-round-7.md) and [register v1](../../glioma-parameter-register.md).

## Global constraints

Only generated data, versioned inputs, 64 mm cube, fixed RAS coordinates, seven channels with separate static anatomy. Distinguish scripted fields and computed results. No private inputs, external dependencies in the viewer or implied clinical claims. The full 57-state study follows review.

## Review focus

Axis order and crop transforms, hidden downloads, corrupted blocks, phantom versus numerical provenance, and distinguishing a stage from a live native test.

## Work items

- [x] Record Q79–Q90 on the documentation branch and board. Check all 90 codes.
- [x] Test landmarks, volume, projection and flux in synthetic_twin/test_phantom.py. Implement phantom.py and verify the analytical checks.
- [x] Test and implement synthetic_twin/numerics.py. Use a float64 reference and a CUDA run, record the implicit fluid solution, retries and matched-control checks.
- [x] Write synthetic_twin/archive.py and reader.js after testing data and integrity invariants. Export an indexed bundle, Zarr arrays, a negative fixture and a self-contained offline build.
- [x] Implement synthetic_twin/viewer.html with WebGL2 volume compositing. Test camera, clip, linked slices, opacity, local restore, scripted and computed probe values.
- [x] Implement synthetic_twin/native.py and a native Spark test. Report relocation, rendering and interaction separately. Multi-field material failed and live interaction remains on the board.
- [x] Run the synthetic bundle, GPU tests, browser performance and privacy checks. Document measured results, exceptions and follow-ups, then verify the public commit and board links.

[Results and reproduction instructions](../../../synthetic_twin/README.md) · [Project board](https://github.com/users/andandandand/projects/20/views/1)
