# Synthetic growth experiments

Run these commands from the survey directory. The script uses CPU arrays and
generates every input in memory. It reads no images, hospital records or assay
results. No external service or GPU is needed once dependencies are installed.

```sh
uv run --no-project --python 3.13 --with-requirements experiments/requirements.txt python -m unittest discover -s tests -p test_experiments.py -v
uv run --no-project --python 3.13 --with-requirements experiments/requirements.txt python experiments/simulate.py
```

With a prepared Python environment, the two commands beginning with `python`
also work directly. The recorded run used CPython 3.13.2, NumPy 2.5.5,
SciPy 1.18.1 and Matplotlib 3.11.2. The figure code specifies no timestamp.
Font rendering and floating-point roundoff can vary by platform.

## Outputs

* `verification.csv` compares the one-dimensional finite-volume solution
  with the exact travelling front at 20 days. The domain spans −60 to 60 mm.
  Refining the spatial step by two reduces the time step by four.
* `clock.csv` compares three-dimensional baseline and future concentrations
  with and without matching integration steps. Volumes count cells with
  fraction ≥0.5. The finer solution is plotted in `../figures/exp-clock.pdf`.
* `threshold.csv` stores all 99 two-dimensional forecasts, including each
  paired noise realization, used for `../figures/exp-threshold.pdf`. Area bias
  is signed, in percent. The full-field future supplies the common target.
* `summary.csv` gives the means for each arm and condition. The columns
  `speed` and `volume` are mean absolute percentage errors. The column
  `width` gives mean 90% interval width on the natural log-speed scale.
  `cover` and `forecast_cover` are the percentages of true log-speed
  multipliers and latent future radii inside their central 90% intervals.
  `dice` is the mean overlap of concentric spheres. In this geometry it
  measures the same discrepancy as a transform of the two volumes.
* `contrasts.csv` gives paired differences of means (first arm minus
  second), and 2.5th and 97.5th percentiles over 2,000 bootstrap samples.
  Each draw resamples an entire simulated case across all arms. Changes
  in percentages are percentage points. The resulting intervals describe
  finite simulation error within a given model. The reference contrasts
  and selected sensitivity results appear in `../figures/exp-ablation.pdf`.
* `support.csv` changes the bounds rather than the spacing. It compares the bounded estimate in A and B with the analytical mean speed under an untruncated lognormal prior.
* `quadrature.csv` checks the maximum absolute difference in an arm mean
  across the seven reference arms when refining the posterior grid from
  501 to 1,001 equally spaced points on [−2.5, 2.5].

## Reproduction details

The labels A through G denote a weak prior, a population prior, an informative
proxy, a noisier proxy, a reversed proxy relation, two radii, and two radii plus
the informative proxy. Every arm receives the current radius. The two-radius
arms also receive a measurement from 28 days earlier. The target lies 56 days
after the current measurement. Only the scoring code reads the target.

The base seed is 70831. The 2D experiment uses seed 70832. Posterior experiments
use 2,048 independent cases per condition, with common random numbers for
reference, doubled radius noise and biased proxy inputs. A separate seed,
70834, supplies the unseen future-speed perturbation. Bootstrap indices use
seed 70833. All random streams use NumPy's default PCG64 generator.
`sample_cohort`, `posterior` and `score_cohort` expose the latent draws, fitted
distributions and per-case metrics for further inspection.

The anatomical masks and 0.5 cell-fraction contours are geometric constructions.
The proxy is an independent measurement conditional on the latent log speed.
It has no fitted correspondence to a mutation, methylation state, scanner
intensity, treatment effect or clinical endpoint. No treatment is simulated.
