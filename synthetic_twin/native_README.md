# Reproduce the synthetic OpenVDB check

Use only the generated `full.npz` phantom. This example encodes scripted fluid values for two display tests. It contains no fitted tumor trajectory. The OpenUSD and OpenVDB steps can run in different interpreters to accommodate different NumPy builds. The headless NVIDIA render runs in a separate process.

Set `VDB_PY` to an interpreter with NumPy and `openvdb` or `pyopenvdb`, `USD_PY` to one with NumPy and `usd-core`, and `RTX_PY` to the [Spark rendering environment](../glioma_twin/run_spark.sh). Use fresh output directories. From the repository root run

```bash
src=out/full.npz
"$VDB_PY" -m synthetic_twin.native grids out/native --source "$src"
"$USD_PY" -m synthetic_twin.native stage out/native
"$USD_PY" -m synthetic_twin.native_rtx "$src" out/native
mv out/native out/relocated
"$VDB_PY" -m synthetic_twin.native check-grids out/relocated --source "$src"
"$USD_PY" -m synthetic_twin.native check-stage out/relocated
"$RTX_PY" -m synthetic_twin.native_render out/relocated/phantom.usda out/portable_frames
"$RTX_PY" -m synthetic_twin.native_render out/relocated/constant.usda out/constant_frames
"$RTX_PY" -m synthetic_twin.native_render out/relocated/rtx.usda out/rtx_frames
```

`phantom.usda` has independently selectable UsdVol fields for brain, P, I, N, O, V, M2_E and M4_E plus a calibration marker. The marker is hidden initially and has no biological meaning. The relative assets in `fields/` must travel with the stage. Each VDB holds a single float32 fog-density grid. O is a display conversion of the higher-precision solution. The grid transform places voxel centers in RAS millimeters. The stage is Z-up with one stage unit per mm. The date codes are 0 and 7. The probe at XYZ index (49, 27, 34) corresponds to (17.5, −4.5, 2.5) mm. Its scripted fluid value changes from 1 to 0.75 in M2 and 0.875 in M4.

`rtx.usda` is a separate [non-uniform volume](https://nvidia-omniverse.github.io/ovrtx/0.7.0/sensors/cameras/render_modes.html) compatibility probe. It binds the runtime's [OmniVolumeDensity material](https://docs.omniverse.nvidia.com/kit/docs/omni.vdb/latest/source/extensions/omni.vdb.neuralvdb/docs/tutorials/basics.html) to the active bounds of brain, N and M2 fluid. Its density scales are experimental renderer inputs. They do not reproduce the browser's optical model. A rendered box, blank capture or frame counter cannot establish that the renderer sampled the VDB.

## Spark observations

The Linux ARM64 GB10 run used OpenVDB 10.0.1, OpenUSD 26.11, OVRTX 0.7.0.1794596436 and OVStage 0.4.0.1794520352. All ten grids were read back after relocation and matched the float32 display inputs exactly. All nine UsdVol field bindings resolved, including both fluid dates.

The portable stage opens with M2 fluid isolated. Several overlapping fields occluded the lesion under the default grayscale transfer function. The headless renderer produced a visible nested volume at each saved date. The control layer `constant.usda` holds the same day-zero fluid grid at both dates. At 512 × 512 the two day-zero captures were identical. Mean absolute change per 8-bit RGB channel from day 0 to day 7 was 3.046 for the scripted change and 0.283 in the constant control. These values include renderer variability. They establish a visible response to the selected asset, without validating color, opacity or subvoxel image alignment.

An earlier asynchronous run encountered an internal renderer assertion. The supplied probe uses synchronous mode with geometry streaming disabled. The separate `rtx.usda` material test produced incompatible texture warnings and nearly black images. It failed the multi-field material check.

No display was available for live interaction. For live review, reopen the relocated stage in a compatible Omniverse runtime. Rotate the camera, clip into the interior, toggle two fields independently, change the volume density without rebuilding assets and switch dates. Confirm the expected location and change. Record the runtime, device, material, and separate export, rendering and interaction observations.
