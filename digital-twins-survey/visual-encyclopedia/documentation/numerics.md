# Computational labs and numerical verification

All inputs are synthetic. Each lab shows its assumptions, working equation, a short algorithm, a diagnostic and an example of a failure or limitation. Research mode opens this section automatically. Neither a simulation nor agreement with a mathematical reference establishes patient-level accuracy.

## Two sources of results

The **Paper results** tabs read the archived numerical tables embedded during the build. They do no parameter fitting, interpolation or patient-data processing. Display values are rounded. The downloadable CSV retains source precision.

* **Lab 1** reads `clock.csv` and uses `verification.csv` to report the one-dimensional refinement check. With a 0.25-day reference step, the two matched three-dimensional baselines measure 5.992 mL. Their 40-day forecasts measure 19.840 and 51.504 mL.
* **Lab 3** selects the three clean rows or groups the remaining 96 rows of `threshold.csv` by cutoff. Each noise draw is shared across three cutoffs. The selector numbers draws 1 through 32 and the archive numbers them 0 through 31. The mean is taken separately for each reported endpoint. The reference area is 606 mm².
* **Lab 8** reads `summary.csv` for seven paired strategies under four conditions and `contrasts.csv` for the difference between G and F. The reference mean absolute volume errors are 13.90% for F and 10.08% for G. Proxy bias raises G to 14.76%. The paired 95% intervals cover resampling uncertainty in the simulated comparison. They differ from the 90% model intervals used for coverage. The reference quadrature and prior-support checks come from `quadrature.csv` and `support.csv`.

The [survey experiment guide](../../experiments/README.md) documents the Python code, PCG64 seeds, data definitions and commands to regenerate these tables. Rebuild the encyclopedia after changing them.

**Explore model** runs smaller independent examples in JavaScript. Lab 1 uses a homogeneous plane. Lab 3 compares masks at observation time. Lab 8 conditions a single Gaussian log-speed multiplier with a known starting radius. These changes let learners isolate an assumption and see its effect immediately. The live results have different estimands or geometry from the corresponding paper results.

## Reading the 3D views

Both plots share a perspective camera. Drag either plot, use the four arrow buttons or focus the plot and press the arrow keys to orbit. Zoom from 60% to 300% with the wheel, two-finger pinch, buttons or + and − keys. **Reset view** and Home restore the original angle, magnification and opacity. Changing the view leaves all model values and the noise realization unchanged. The SVG and PNG exports use the current camera.

The renderer constructs coordinates from the numerical arrays. It rotates the geometry in space, applies the perspective factor 7/(7 − d), where d is signed depth in the normalized scene, and sorts translucent faces from back to front by their mean camera depth. No screenshot or pre-rendered texture supplies the surface. The two horizontal axes span the physical plane or the comparison dimensions, and the vertical axis identifies the quantity plotted.

* In a spatial field, height represents the local signal, density, displacement, Jacobian or dose. The fit landscape instead uses a dimensionless score that decreases as squared error rises. The two mask layers and the two contour layers separate observations for comparison. Their spacing has no physical meaning.
* A colored ribbon follows a measured or computed curve. Its depth separates named series, and its translucent extension helps locate the curve against the reference plane. Bar height gives the archived summary or mixture fraction. A prism’s thickness has no statistical meaning.
* Dose contours follow the interpolated surface at the outlines of the target, recurrence and nearby structure. The biopsy cylinder shows the sampling footprint across the displayed fraction range. These surfaces illustrate planar calculations. They do not reconstruct a three-dimensional patient anatomy or a delivered dose distribution.
* For responsiveness, field surfaces connect every second cell center at rest and every fourth during camera movement. Binary masks and threshold edges use all cells. Surface interpolation, perspective and transparency can hide local extremes or partially obscure intersecting faces. Some overlapping tick labels are suppressed, especially near an edge-on view. The camera never changes the calculation grid or reported metrics.

**Read numerical data** provides three paginated text tables, one for the underlying model and one for the samples used by each plot. These tables retain the full numerical arrays even when a displayed surface is coarser. **Data CSV** exports all rows of the model table. Consult the values directly when judging small differences or checking an obscured location.

## Numerical conventions

Planar spatial fields use 65 × 65 cell centers at 1 mm spacing. Areas sum 1 mm² cells. The growth and diffusion solvers omit flux across exterior edges. For a symmetric planar tensor with entries Dxx, Dyy and Dxy, let c = |Dxy|, a = Dxx − c and b = Dyy − c. The two face directions carry weights a and b. The diagonal pair with the sign of Dxy carries c. The available ratios keep all three weights nonnegative. With lengths in millimeters, the forward Euler step in days is at most 0.25 and satisfies Δt [2(a + b + c) + ρ] ≤ 1. This bound preserves normalized cell fractions in [0,1] for the logistic step with diffusion. The displayed maps use quantized colors. Signed Jacobian values at or below zero have a separate color and those at or above eight saturate. Exports preserve the actual data.

Labs 3 and 12 use seed 31 by default. Each uniform draw updates the 32-bit state to (1664525 × state + 1013904223) modulo 2³² and maps it to (state + 0.5)/2³². A Box–Muller transform uses two fresh uniforms per normal draw. Keeping the seed fixed pairs observations across slider changes. The seed control changes only the live simulation. The other ten live models are deterministic without random draws.

## Verification matrix

The numerical test reads the same functions that drive the browser. Tolerances below are absolute. Assertions on exact discrete outcomes use equality.

| Lab | Independent reference or identity | Limit or failure check |
|---|---|---|
| 1 · Growth | Mass conservation within 10⁻⁸ and central logistic solution within 0.003 | No rates preserve the seed. Fraction stays bounded at high rates. |
| 2 · Tensor diffusion | At 45°, computed covariance matches Σ₀ + 2Dt within 0.02 mm² | Isotropic rotation invariance and initial variance 9 mm² |
| 3 · Observation | Unblurred, noiseless threshold at 0.50 gives Dice 1 | Raising the threshold creates nested masks. Reusing the seed preserves noise. |
| 4 · Curvature | Circle of radius 15 mm has curvature 1/15 mm⁻¹ and perimeter 30π mm | Smoothing a lobed contour reduces its perimeter. |
| 5 · Displacement | Analytic determinant agrees with centered differences within 10⁻⁷ | Zero expansion gives identity. Narrow high displacement can fold. |
| 6 · Identifiability | Four scale–age pairs with aT = 60 days give zero loss within 10⁻¹⁰ mm² | A second date separates the nonreference rates. |
| 7 · Quadrature | The 901-point normalized grid agrees with conjugate mean 0.184 and SD 0.024 mm/day within 10⁻⁶ | Very noisy evidence leaves the prior mean unchanged within 10⁻⁵. |
| 8 · Proxy | The Gaussian precision formula gives the posterior mean directly | Reversing the link reverses the mean at fixed SD. A zero link restores the prior. |
| 9 · Sampling | Homogeneous tissue gives identical local and whole-lesion fractions | Left and right samples separate. A miss returns missing data. |
| 10 · Radiation | A single 2 Gy test fraction gives exp(−0.72) at α = 0.3 Gy⁻¹ and β = 0.03 Gy⁻² | Zero dose gives survival one. With β = 0 only total dose matters. |
| 11 · Margins | Integer shifts preserve sampled disk area and a zero shift preserves overlap | An offset and an undersized disk can both miss part of the recurrence. |
| 12 · Updating | Two equal-variance readings of 10 and 14 mm give mean 12 mm and variance 2 mm² at zero drift and process noise | Changing an unseen future observation leaves the estimate and forecast unchanged. |

## Run the checks

From the `visual-encyclopedia` directory, run the numerical checks with Node.js. The browser check additionally needs Playwright available to Node and an installed Chrome browser. These testing dependencies are unnecessary for opening the HTML.

```sh
node --check source/labs.js
node tests/labs-numerics.cjs
node tests/labs-browser.cjs
```

The numerical suite also checks exported values at minimum, default and maximum controls, all 32 archived noise replicates, all four conditions and four secondary endpoints in lab 8, and rejection of invalid parameters. Geometry checks verify that a near segment projects wider than a far one, that doubling magnification doubles projected distances, and that changing the view updates the paths without changing model values. The checks include both panels of every live and archived experiment. The offline Chrome test mounts each lab in isolation, changes settings by keyboard, checks stepping where applicable, verifies chart markup and checks layout at 355 and 900 pixels. It exercises pointer dragging, wheel and two-contact pinch zoom, keyboard and button controls, opacity, data-table paging, saved camera settings, invalid input, CSV/SVG/PNG downloads and cleanup, and fails on HTTP requests or uncaught page errors. Both suites passed with Node.js 22.16.0 and headless Chrome. These checks cover selected reference cases and browser behavior. They do not measure clinical calibration or convergence of every live example.

## Saved experiments

`AtlasLab.mount(element, number, options)` returns a disposal function with a `getState()` method. Settings files contain `schema` equal to `atlas-lab/1`, a lab number and a `state` object with the mode, controls and optional camera parameters. Older settings without a camera receive the default view. The loader accepts files up to 32 KiB and validates the control names, choices, slider ranges and increments. Loading a rejected file leaves the current calculation unchanged. Save the settings alongside the CSV and the two-panel SVG or 2520 × 1770 PNG to preserve the inputs and presentation. Blank CSV cells denote undefined or unobserved values. No upload or external service is involved.
