# Private native volume replay

This package contains a research simulation initialized from a real tumor annotation on generated brain anatomy. Keep the entire folder in the approved private environment, including any screenshots, asset caches or derivative files. It contains neither a clinical forecast nor a reconstructed patient's brain. The color channels describe modeled quantities. They do not predict follow-up MRI appearance.

## Inspect the evolution

1. Extract the entire archive into a private directory on the authorized host. Open `Stage/Placement.usda` in a compatible NVIDIA Omniverse path-tracing renderer. Keep the neighboring shader and texture folders in place. Select `/World/Camera`.
2. Select integer times from the stage timeline. Time 0 is the simulated starting state. Each later saved date is a model output. `Stage/Core.usda` opens a magnified view cut through the baseline lesion. `Stage/Oblique.usda` opens an angled view.
3. Choose Axial, Coronal, Sagittal, Oblique or Core in the `view` variant set on `/World`. Every preset sets a matched orthographic camera and shader ray. Arbitrary viewport orbit can desynchronize them. Use the paired presets for reliable comparisons.
4. Select `/World/Transfer/Shader`. Lower `clip_z` to remove tissue above a plane in RAS millimeters. The Core preset sets this plane from the initial core annotation. Changing the cut cannot change the measured burden. Clear any manual clip override before switching presets.
5. Set any `gain_*` value to zero to hide a field, or restore a positive value to increase its extinction per millimeter. Edit `tint_*` for its linear color. Oxygen and vascular abundance start hidden. Try 0.009 for their gain when inspecting either one alone.

| Field | Initial appearance | Meaning |
|---|---|---|
| brain | Faint white | Normalized generated anatomy inside the host mask |
| P | Red | Proliferating occupancy |
| I | Orange | Infiltrating occupancy |
| N | Purple | Necrotic occupancy |
| E | Yellow | Relative edema index |
| O | Hidden, blue | Normalized oxygen |
| V | Hidden, pink | Vascular abundance |

## Interpret the checks

The material integrates the 3D fields along a ray in 1 mm steps. The box provides the ray entry point. Color and extinction mix at each sample before front-to-back compositing. Two losslessly compressed RGB16 textures per date encode quantized 3D fields in axial tiles. The shader uses the same fluid scale for every date. The normalized anatomy is shared. Use the original solver arrays for scientific measurements.

`Evidence/placement.mp4`, when present, compares the full anatomy with the cut view using the same clock. `Evidence/Placement` and `Evidence/Core` contain the rendered dates. `Evidence/verification.json` reports the held-input, clipping, channel removal, opacity and date checks. `Stage/Controls.usda` is a diagnostic sequence whose time codes refer to tests, not biological days.

The checks were performed by a headless renderer. They do not establish live GUI interaction. The tested process disabled Internet sockets and used local assets with texture streaming disabled. Keep compatible network isolation and local caches when opening these assets elsewhere on the approved host.

The renderer checks changing daily sequences for stuck frames or unusually large image jumps. If detected, it reloads the affected interval from the saved simulation arrays in a fresh renderer with 64 warm-up passes. Replacement requires an uninterrupted sequence and pixel-identical images on both sides. A mismatch fails the check. The affected dates are recorded under `warm_up_retry` in the corresponding `frames.json`. This changes only the captures. The solver is never rerun and no date is interpolated.
