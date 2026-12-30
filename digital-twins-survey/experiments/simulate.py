"""Reproducible synthetic tumour growth experiments. No clinical inputs or downloads."""
from __future__ import annotations

import csv
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.ndimage import distance_transform_edt, gaussian_filter
from scipy.special import expit, ndtr

HERE = Path(__file__).resolve().parent
SEED = 70831
N = 2048
V0 = 5 * np.sqrt(.08 * .05 / 6)  # speed of the exact 1-D front (mm/day)
ARMS = "ABCDEFG"
PAIRS = ("B-A", "C-B", "D-B", "E-B", "F-B", "G-F", "C-F", "E-C")


def write(name, rows):
    with (HERE / name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f"{v:.10g}" if isinstance(v, (float, np.floating)) else v
                             for k, v in row.items()})


def laplacian(d, h):
    """Face fluxes with harmonic conductivity and no flux through zero-D interfaces."""
    indices = np.arange(d.size).reshape(d.shape)
    rows, cols, data = [], [], []
    for axis in range(d.ndim):
        a = (slice(None),) * axis + (slice(1, None),)
        b = (slice(None),) * axis + (slice(None, -1),)
        ok = (d[a] > 0) & (d[b] > 0)
        da, db = d[a][ok], d[b][ok]
        rows.append(indices[a][ok])
        cols.append(indices[b][ok])
        data.append(2 * da * db / ((da + db) * h**2))
    edge = sparse.csr_matrix((np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))),
                             shape=(d.size, d.size))
    edge += edge.T
    return edge - sparse.diags(np.asarray(edge.sum(axis=1)).ravel())


def evolve(initial, d, rho, days, h, dt, operator=None):
    """Cell-centred finite volumes, forward Euler, zero exterior and reflecting borders."""
    steps = int(round(days/dt))
    if not np.isclose(steps * dt, days) or dt * (rho + 2*d.ndim*d.max()/h**2) > 1:
        raise ValueError("Choose integral steps satisfying the positivity bound.")
    if operator is None:
        operator = laplacian(d, h)
    u = initial.astype(float).ravel().copy()
    for _ in range(steps):
        u += dt * (operator @ u + rho*u*(1-u))
    return u.reshape(initial.shape)


def front_verification():
    rows = []
    for h in (1., .5, .25, .125):
        dt, days = .5*h*h, 20.
        x = np.arange(-60+h/2, 60., h)
        def exact(t):
            return expit(-(x - V0*t)/np.sqrt(6*.08/.05))**2
        y = evolve(exact(0), np.full_like(x, .08), .05, days, h, dt)
        e = np.sqrt(np.mean((y-exact(days))**2))
        rows.append(dict(h_mm=h, dt_days=dt, rms=e,
                         order=np.log2(rows[-1]["rms"]/e) if rows else ""))
    return rows


def tissue(ndim):
    """A two-material domain with two insulating cavities. Last axis is left to right."""
    h = 2 if ndim == 3 else 1
    z, y, x = np.mgrid[-34:35:h, -42:43:h, -48:49:h] if ndim == 3 else (
        0., *np.mgrid[-42:43:h, -48:49:h])
    envelope = (x/47)**2 + (y/41)**2 + (z/33)**2
    holes = ((np.abs(x)-5-.055*y)/2.8)**2 + ((y-3)/10)**2 + (z/7)**2 < 1
    support = (envelope <= 1) & ~holes
    white = ((x/38)**2 + ((y+2*np.sin(x/6))/28)**2 + (z/23)**2 < 1) & (
        (y < 6 + .4*x) | (x > -20) | (z < -3))
    d = np.where(support, np.where(white, .2, .055), 0.)
    u = np.exp(-.5 * (((x+17)/5)**2 + (y/4)**2 + (z/4.5)**2)) * support
    return u, d


def solve_clock():
    u, d = tissue(3)
    op = laplacian(d, 2)
    rows, images = [], []
    for dt in (.5, .25):
        a = evolve(u, d, .05, 60, 2, dt, op)
        b_fixed = evolve(u, 2*d, .10, 30, 2, dt, 2*op)
        b = evolve(u, 2*d, .10, 30, 2, dt/2, 2*op)
        p = evolve(a, d, .05, 40, 2, dt, op)
        q = evolve(b, 2*d, .10, 40, 2, dt/2, 2*op)
        def volume(field):
            return np.count_nonzero(field >= .5)*8/1000  # mL
        def rms(field):
            return np.sqrt(np.mean(field[d > 0]**2))
        rows.append(dict(dt_slow_days=dt, fixed_dt_baseline_rms=rms(a-b_fixed),
                         matched_dt_baseline_rms=rms(a-b), forecast_rms=rms(p-q),
                         base_slow_ml=volume(a), base_fast_ml=volume(b),
                         future_slow_ml=volume(p), future_fast_ml=volume(q)))
        images.append((a, b, p, q))
    return rows, (d, *images[-1])


def segment(image, d, cutoff):
    mask = (image >= cutoff) & (d > 0)
    # Half a cell from the last included centre to the piecewise-constant boundary.
    signed = distance_transform_edt(mask) - distance_transform_edt(~mask)
    signed -= .5*np.sign(signed)
    return expit(signed/1.6) * (d > 0)


def solve_threshold():
    u, d = tissue(2)
    op = laplacian(d, 1)
    def forward(y):
        return evolve(y, d, .05, 40, 1, .5, op)
    image = forward(u)
    future = forward(image)
    target = future >= .50
    rng = np.random.default_rng(SEED+1)
    rows, predictions = [], []
    for sd in (0., .06):
        for i in range(32 if sd else 1):
            noise = gaussian_filter(rng.normal(size=image.shape), 1.0)
            noise = sd * (noise - noise[d > 0].mean()) / noise[d > 0].std()
            for cutoff in (.30, .50, .70):
                pred = forward(segment(image + noise, d, cutoff))
                label = pred >= .5
                if not sd:
                    predictions.append(pred)
                rows.append(dict(noise_sd=sd, replicate=i, cutoff=cutoff,
                                 target_mm2=target.sum(), prediction_mm2=label.sum(),
                                 bias_pct=100*(label.sum()/target.sum()-1),
                                 dice=2*(target & label).sum()/(target.sum()+label.sum())))
    return rows, (d, image, future, *predictions)


def sample_cohort(n, seed, sigma=.5, drift=0., shift=0.):
    """Independent latent log-clock and radius, paired inputs for all arms."""
    rng = np.random.default_rng(seed)
    x, radius, e0, e1, eps, accel = rng.standard_normal((6, n))
    x *= .35
    radius = 20 + 1.5*radius
    speed = V0*np.exp(x)
    return dict(x=x, sigma=sigma, y0=radius+sigma*e0, y1=radius-28*speed+sigma*e1,
                z=x+shift+.18*eps, z_noisy=x+shift+.60*eps,
                truth=radius+56*speed*np.exp(drift*accel))


def posterior(c, arm, ngrid=501):
    """Grid over x. Given x the nuisance radius has a Gaussian posterior."""
    n = len(c["y0"])
    sigma = c["sigma"]
    x = np.linspace(-2.5, 2.5, ngrid)[None, :]
    speed = V0*np.exp(x)
    sd = .9 if arm == "A" else .35
    ll = np.broadcast_to(-.5*(x/sd)**2, (n, ngrid)).copy()
    var = 1/(1/1.5**2 + 1/sigma**2)
    mu = var*(20/1.5**2 + c["y0"][:,None]/sigma**2)
    if arm in "FG":
        # p(y_{-28} | y_0, x) after integrating out the true starting radius.
        shifted = c["y1"][:,None]+28*speed
        ll -= .5*(shifted-mu)**2/(sigma**2+var)
        newvar = 1/(1/var + 1/sigma**2)
        mu = newvar*(mu/var + shifted/sigma**2)
        var = newvar
    if arm in "CDEG":
        z = c["z_noisy"] if arm == "D" else c["z"]
        signed = -x if arm == "E" else x
        ll -= .5*((z[:,None]-signed)/(.60 if arm == "D" else .18))**2
    prob = np.exp(ll-ll.max(axis=1, keepdims=True))
    prob /= prob.sum(axis=1, keepdims=True)
    cdf = prob.cumsum(axis=1)
    def quantile(q):
        i = (cdf < q).sum(axis=1)
        j = np.arange(n)
        return x[0,i] + (x[0,1]-x[0,0]) * (.5-(cdf[j,i]-q)/prob[j,i])
    low, high = quantile(.05), quantile(.95)
    return dict(speed=(prob*speed).sum(axis=1), lower=low, upper=high,
                width=high-low, forecast=(prob*(mu+56*speed)).sum(axis=1),
                weights=prob, centres=mu+56*speed, spread=np.sqrt(var))


def score_cohort(c, ngrid=501):
    scores = {}
    for arm in ARMS:
        p = posterior(c, arm, ngrid)
        ratio = (p["forecast"]/c["truth"])**3
        # Score the true latent future radius only after fitting. This is equivalent
        # to testing its inclusion in the mixture's equal-tailed 90% interval.
        quantile = (p["weights"]*ndtr((c["truth"][:,None]-p["centres"])/p["spread"])).sum(axis=1)
        scores[arm] = dict(speed=100*abs(p["speed"]/(V0*np.exp(c["x"]))-1),
                           width=p["width"], cover=100*((p["lower"] <= c["x"]) &
                                                      (c["x"] <= p["upper"])),
                           forecast_cover=100*((quantile >= .05) & (quantile <= .95)),
                           volume=100*abs(ratio-1), dice=2*np.minimum(ratio, 1)/(1+ratio))
    return scores


def contrasts(scores, seed=SEED+2, draws=2000):
    """Use the same bootstrap draws for every between-arm contrast and endpoint."""
    n = len(scores["B"]["volume"])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0,n,(draws,n), dtype=np.int32)
    rows = []
    for pair in PAIRS:
        for metric in scores["B"]:
            diff = scores[pair[0]][metric] - scores[pair[2]][metric]
            low, high = np.percentile(diff[idx].mean(axis=1), [2.5,97.5])
            rows.append(dict(pair=pair, metric=metric, delta=diff.mean(), lower=low, upper=high))
    return rows


def prior_support(data):
    """Check prior support separately from fixed-bound quadrature refinement."""
    s = data["sigma"]
    mean_r = (20/1.5**2+data["y0"]/s**2)/(1/1.5**2+1/s**2)
    for arm,sd in (("A",.9),("B",.35)):
        bounded = posterior(data,arm)["speed"][0]
        analytic = V0*np.exp(sd**2/2)
        for label,speed in [("bounded_grid",bounded),("unbounded",analytic)]:
            mpe = 100*np.abs(((mean_r+56*speed)/data["truth"])**3-1)
            yield dict(arm=arm, prior=label, mean_speed_mm_day=speed, volume_mape=mpe.mean())


def main():
    from plot import clocks, thresholds, inference
    checks = front_verification()
    write("verification.csv", checks)
    clock_rows, fields = solve_clock()
    write("clock.csv", clock_rows)
    clocks(fields)
    rows, images = solve_threshold()
    write("threshold.csv", rows)
    thresholds(rows,images)
    configs = (("reference", SEED, {}), ("radius_noise", SEED, dict(sigma=1.)),
               ("proxy_bias", SEED, dict(shift=.25)), ("future_drift", SEED+3, dict(drift=.25)))
    summary, effects = [], []
    for name, seed, args in configs:
        data = sample_cohort(N, seed, **args)
        scores = score_cohort(data)
        for k, vals in scores.items():
            summary.append(dict(config=name, n=N, arm=k, **{m:a.mean() for m,a in vals.items()}))
        effects.extend(dict(config=name, **row) for row in contrasts(scores))
        if name == "reference":
            write("support.csv", list(prior_support(data)))
            dense = score_cohort(data, ngrid=1001)
            write("quadrature.csv", [dict(metric=m, max_abs_mean_change=max(
                abs(scores[k][m].mean()-dense[k][m].mean()) for k in ARMS))
                for m in scores["A"]])
    write("summary.csv", summary)
    write("contrasts.csv", effects)
    inference(summary,effects)
    print(f"Completed {N} synthetic realizations per configuration, seed {SEED}.")


if __name__ == "__main__":
    main()
