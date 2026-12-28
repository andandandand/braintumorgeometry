# Beyond Dice

This 11-slide [Reveal.js](https://revealjs.com/) talk covers pressure-driven growth in a synthetic meningioma, the 3D PhysicsNeMo surrogate, how we computed Dice and the effect of geometry losses on boundary width. The final slides distinguish the [inverse glioma model](https://arxiv.org/pdf/2111.04090#page=11) from the work we ran on DGX Spark.

## Present

From the repository root, run `python3 -m http.server 8000 --bind 127.0.0.1 --directory meningioma/presentation` and open [the local deck](http://127.0.0.1:8000/). The server exposes just the presentation folder. All runtime assets are included.

| Action | Key or gesture |
|---|---|
| Move between slides | Left and right keys or a horizontal swipe |
| Choose a slide | O or Overview |
| Toggle fullscreen | F |
| Open speaker notes | S |
| Jump to the first or last slide | Home or End |

For a single offline file, run `python3 meningioma/presentation_offline.py Beyond-Dice.html`. Open the resulting HTML in a browser. In this version, S shows notes directly on the slide to support local file security restrictions.

## Read the results

- The [simulation](../README.md) defines the smooth initial condition, growth parameters and solver. The half ellipsoid in the talk uses that same analytic initial condition. The cover is an AI-generated illustration.
- The [study](../GEOMETRY.md) explains the five objectives, paired training and scoring. [The download](assets/fields.csv) matches the [original field scores](../results/geometry/fields.csv). The results chart uses [the summary table](../results/geometry/summary.csv).
- The slice data contain only synthetic central sections at 0.5 mm. The colors use 8-bit fractions. The width chart uses the original floating-point centerlines. The example uses seed 2027, shape 0 and year 3 with diffusion. Scores use whole volumes.
- Reveal.js 6.0.2 is included under its [MIT license](vendor/reveal/LICENSE). The [font directory](vendor/fonts/) includes the licenses for Manrope, IBM Plex Mono and Instrument Serif.
