# M2 synthetic evolution in Omniverse

### Open the comparison

Extract the entire archive and open **Display.usda** in an NVIDIA MDL-capable Omniverse renderer. Use the authored camera `/World/Camera` and the Path Tracing render mode. The full archive adds **M2.usda** with the corresponding OpenVDB fields under the initially hidden `/World/Reference`. The two stages use the same material for viewing. Each integer time code from 0 to 56 selects one saved day from a single synthetic coupled-model realization.

1. Choose the `view` variant on `/World` to switch between Axial, Coronal, Sagittal and Oblique. The included `oblique.usda` selects Oblique directly. Each preset pairs the orthographic camera with its integration direction. Free orbit can desynchronize them. On the tested OVRTX build, MDL's direction function returned zero in the emission context.
2. On `/World/Transfer/Shader`, set a `gain_*` value to zero to hide that channel. Set a nonnegative value to change extinction per millimeter. Edit `tint_*` to change its linear color. The channels are brain, proliferating P, infiltrating I, necrotic N, edema index E, oxygen O and vascular abundance V. O and V start hidden. A gain of 0.02 shows either one.
3. Lower `clip_z` from 32 to 2 mm to expose the core. Return to 32 to restore the full view. The cut is in world Z regardless of camera.
4. To inspect the raw reference grids in the full stage, hide `/World/Domain` and reveal `/World/Reference` and the desired child volumes. The renderer's default VDB shading can obscure overlapping grids. Keep quantitative probes and calculations on the source arrays.

The two-tone cube is the benchmark's synthetic anatomy. These are model outputs on the test geometry and have no patient-specific interpretation. Dates in `controls.usda` in the full package are test ordinals only.

### What changed

The earlier `OmniVolumeDensity` attempt produced an incompatible texture warning when it bound VDB assets as MDL textures on this ARM64 runtime. An [IndeX](https://docs.omniverse.nvidia.com/materials-and-rendering/latest/rtx_scientific_index.html) colormap trial also left the standalone render grayscale. This release uses a custom MDL ray integrator. Direct MDL VDB texture import remains incompatible in that test.

The producer writes 343 float32 OpenVDB grids, including one static anatomy. It rereads every grid, checks the values and landmark, then packs the restored arrays into 115 losslessly compressed RGB16 PNG textures. The display conversion quantizes each component to 16 bits over [0,1] and rounds tiny numerical excursions back into range. O is converted from float64 for VDB display. The source remains authoritative. Each 8 × 8 tile grid holds 64 axial slices. The domain box defines ray entry. The shader interpolates the 3D fields and integrates color and transmittance in 1 mm steps inside the box. An overlapping sample mixes by extinction before compositing. A zero-gain channel contributes neither color nor attenuation.

On the Spark, use regular resident textures for the test. With streaming enabled some captures initially used coarse mip levels or stale textures. The supplied OVRTX script sets `texture_streaming_mode="disable"`. A warning that a regular resource was created is expected. Live desktop editing was not tested over the headless SSH connection.

### What passed on the DGX Spark

The GB10 run used OpenVDB 10.0.1, OpenUSD 26.11, OVRTX 0.7.0.1794596436 and OVStage 0.4.0.1794520352. All 57 dates resolved after moving the export. All seven fields produced a signal in isolation. The all-hidden and before-core controls produced black images. The baseline necrotic occupancy projected to pixel (298.17, 283.95) in the 512 × 512 viewport, matching the expected location within 0.01 pixel.

| Headless check | Measured result |
|---|---|
| Held baseline and return to baseline | Both had zero mean absolute RGB difference |
| Remove N or E from the composite | Mean absolute RGB differences of 0.300 and 1.727 on a 0–255 scale |
| Day 7 and day 56 against baseline | Mean absolute RGB differences of 1.734 and 3.834 |
| Quarter N gain, cut through core, cut before core | 44.8%, 69.3% and 0% of the isolated N blue-channel sum |
| Full versus lightweight stage at days 0, 7, 28, 56 | Pixel-identical in axial view |
| Sequential lightweight replay of all 57 dates | Every adjacent pair differed, with mean absolute RGB changes of 0.070 to 0.605 |
| Camera and ray rotated together | Oblique render changed on all four tested dates |

These checks verify a response to data and controls. The material output includes tone mapping, so an image intensity does not measure an occupancy or fluid volume.

### Reproduce from the source repository

Use an OpenVDB Python interpreter for `VDB_PY`, a usd-core interpreter for `USD_PY` and a separate [OVRTX environment](../glioma_twin/run_spark.sh) for `RTX_PY`. The commands below assume the 57 computed M2 snapshots already exist. Use fresh output directories.

```bash
"$VDB_PY" -m synthetic_twin.coupled_native fields build --initial out/initial/initial-1.npz --snapshots out/coupled/M2
"$USD_PY" -m synthetic_twin.coupled_native stage build
"$USD_PY" -m synthetic_twin.coupled_native_render author build
mv build M2
"$USD_PY" -m synthetic_twin.coupled_native check M2
mkdir Light
cp -R M2/Display.usda M2/oblique.usda M2/coupled_native.mdl M2/textures Light/
"$USD_PY" -m synthetic_twin.coupled_native check Light
"$RTX_PY" -m synthetic_twin.coupled_native_render controls M2 proof/controls
"$RTX_PY" -m synthetic_twin.coupled_native_render display Light proof/display
"$RTX_PY" -m synthetic_twin.coupled_native_render oblique Light proof/oblique
"$RTX_PY" -m synthetic_twin.coupled_native_render render M2 proof/render
"$RTX_PY" -m synthetic_twin.coupled_native_render display Light all-days --days $(seq 0 56)
"$RTX_PY" -m synthetic_twin.coupled_native_check proof --daily all-days
```
