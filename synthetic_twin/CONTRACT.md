# Synthetic archive and display formats

## Private placement · schema 2

The [private pipeline](PLACEMENT.md) uses the GTV1 schema 2 directory and precision rules below with its own reader. It requires the complete cropped host on a 160³, 1 mm isotropic RAS grid, the verified first voxel center, and three in-region landmarks. Cropping removes only empty margins. Both daily and weekly views cover the same physical extent. The picker contains no source data. The optional embedded version contains the full selected private volume series. The WebGL cache limits are 768 MiB for decoded arrays and 256 MiB for display textures, exclusive of the source file, transient buffers and page.

The private Zarr 3 archive stores each dynamic field as day by active tissue index in C-order ZYX. The fixed mask and spatial transform restore dense fields. This layout is distinct from the dense synthetic store below. The per-file SHA-256 inventory is stored outside the Zarr tree. See the [independent verifier](placement_verify.py).

## Coupled trajectories · schema 2

The [computed trajectory](EVOLUTION.md) retains the GTV1 header described below. Schema 2 requires static anatomy and day-zero labels plus P, I, N, E, O and V for each requested arm and saved date. The paired M2 and M4 bundles store float64 O, float32 P, I, N, E, V and anatomy, and uint8 labels. Each field maps to a checked, independently compressed array. Identical blocks may share offsets through the same block ID. The [reader](evolution_reader.js) rejects unsupported geometry, times, types, references or lengths and verifies a block before exposing its data.

The daily bundle spans 64³ voxels. The weekly bundle spans 36 × 40 × 44 voxels in ZYX starting at full index (16, 8, 16) in XYZ. Both use a 1 mm isotropic RAS grid and carry all 57 daily full-domain metric values for each arm. The [viewer](evolution.html) budgets 96 MiB for decoded arrays and 64 MiB for display textures. These limits exclude the compressed source, transient buffers, page and browser overhead. The [audited Zarr v3 store](evolution_audit.py) retains all four arms in TZYX order.

## First checkpoint · schema 1

Version 1 uses the [synthetic parameter register](../docs/glioma-parameter-register.md). The only supported grids in this prototype are axis-aligned, isotropic and sampled at 1 mm. Volumes are C-contiguous Z, Y, X arrays. The affine maps zero-based X, Y, Z indices to RAS millimeters at voxel centers. The 64³ cube starts at (−31.5, −31.5, −31.5) mm. The (32, 40, 48) crop starts at full index (6, 14, 20) in XYZ. Both are views of the same solution. The shell pin is at (17.5, −4.5, 2.5) mm, index (49, 27, 34) in the full grid or (43, 13, 14) in the crop.

## Producer

- `full.npz` holds anatomy, P, I, N, V, O, the projected baseline fluid `projectedE`, fractional interior coverage and separate label and marker arrays. The scripted display uses E at day 0 and E2 and E4 at day 7. Only the scripted values at the centers of peritumoral voxels are prescribed. The physical fluid projection is retained independently.
- `computed.npz` contains two source-free fluid tests. `fluid` starts uniformly at 1. `pulse` starts as a Gaussian centered at (6, −4, 2) mm with spatial standard deviation 3 mm. Both use a no-flux boundary and 96 backward Euler steps over 0.125 day. Days 0 and 0.125 are saved. The viewer's anatomy is context only. No other fields are inferred for these runs.
- `simulation.zarr` is a Zarr v3 group. The JSON manifest is also in the root attributes. Static arrays use ZYX. Each arm's dynamic array uses time, Z, Y, X, with a single date per chunk and up to 64 samples along each spatial axis. The reference store writes every chunk uncompressed, including all-fill chunks. Validate `inventory.json` with `verify_store` before reading to detect absent files or changed content. Assets are synthetic. Hashes check integrity and provide no sender authentication.
- Measurements use little-endian float32, except for the stored float64 oxygen solve. Labels and the calibration marker are independent uint8 volumes. The viewer combines them on a separate display copy. Label 0 is background, 1 core, 2 peritumoral and 3 enhancing. Display value 4 marks the left calibration cube. Each voxel contributes to exterior viable burden in proportion to one minus its interior coverage.

## Indexed file

A GTV1 file starts with the four ASCII bytes GTV1, a little-endian uint32 manifest length, a 32-byte SHA-256 digest of the manifest and UTF-8 JSON. Offsets start after that JSON. Each independently gzipped block stores one spatial array. Each dataset maps field, arm index and saved date index to a zero-based block ID. Identical arrays share blocks. The reader bounds the directory, shapes, offsets and decoded lengths and checks both compressed and source hashes. A missing required array fails the dependent view. The fixture reader supports time-varying E only. A future general six-field reader must extend the format and cache policy.

The offline HTML includes its JavaScript and the small synthetic example. Selecting a file uses local byte ranges. The separate 240 × 240 × 155 synthetic performance volume is generated as `stress.gtv`. Signed differences and probe values are computed from decoded source arrays before converting display data to half-float textures. View JSON stores settings and the manifest digest, never the source volume. Restore requires a matching digest and version. Keep views local.

This checkpoint does not implement legacy NPZ import, oblique registration, a private data loader or a full 57-date cache. The older density experiments retain their own [interface and interpretation](../glioma_twin/README.md).
