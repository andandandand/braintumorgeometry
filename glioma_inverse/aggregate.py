"""Write an aggregate-only summary.json beside twelve private <seed>-<arm>.npz files.

Each file supplies q_true, q_pred, q_shift [subject, 4], real_q [case] in
mm² and real_dice [case, 2] in core, whole order. Rows must be aligned by
the producer. Identical truth arrays are checked, but cannot detect swaps
between subjects with the same four parameters. No subject IDs are needed.

Descriptives pool individual predictions across seeds. Log errors use natural
logs, bias is predicted minus true log q, and the factor hit rate is inclusive.
The real_q_iqr_mm2 field holds the 25th and 75th percentiles. Paired differences
are arm minus MSE, so negative values favor the geometry term. Bootstrap
intervals describe variation across source subjects conditional on these seeds.
"""
import argparse
import json
from pathlib import Path

import numpy as np


SEEDS = (2027, 2028, 2029)
ARMS = ("mse", "global", "aligned", "split")
TRIALS = 4
BOOTSTRAP_DRAWS = 10_000
BOOTSTRAP_SEED = 2027


def _read(path):
    with np.load(path, allow_pickle=False) as data:
        arrays = {}
        for key in ("q_true", "q_pred", "q_shift", "real_q", "real_dice"):
            if key not in data:
                raise ValueError(f"{path.name} missing {key}")
            a = data[key]
            if a.dtype.kind not in "iuf" or not a.size or not np.isfinite(a).all():
                raise ValueError(f"{path.name} invalid {key}")
            if key == "real_dice":
                if a.min() < 0 or a.max() > 1:
                    raise ValueError(f"{path.name} Dice outside [0,1]")
            elif a.min() <= 0:
                raise ValueError(f"{path.name} nonpositive {key}")
            arrays[key] = a.astype(np.float64, copy=False)

    q, real = arrays["q_true"], arrays["real_q"]
    if (q.ndim != 2 or q.shape[1] != TRIALS or arrays["q_pred"].shape != q.shape
            or arrays["q_shift"].shape != q.shape):
        raise ValueError(f"{path.name} expected [N,{TRIALS}] for simulated ratios")
    if real.ndim != 1 or arrays["real_dice"].shape != (real.size, 2):
        raise ValueError(f"{path.name} expected [M] real ratios and [M,2] Dice")
    return arrays


def _describe(runs, truth):
    pred, shift, real, dice = (np.stack([run[key] for run in runs])
                               for key in ("q_pred", "q_shift", "real_q", "real_dice"))
    log_bias = np.log(pred) - np.log(truth)
    error = np.abs(log_bias)
    ratio = pred / truth
    stats = dict(
        mae_log=float(error.mean()),
        median_ape_pct=float(100*np.median(np.abs(ratio - 1))),
        within_1_25=float(((ratio >= 1/1.25) & (ratio <= 1.25)).mean()),
        mae_mm2=float(np.abs(pred - truth).mean()),
        median_log_bias=float(np.median(log_bias)),
        shift_mae_log=float(np.abs(np.log(shift) - np.log(truth)).mean()),
        real_q_median_mm2=float(np.median(real)),
        real_q_iqr_mm2=np.percentile(real, [25, 75]).tolist(),
        real_dice_core=float(dice[..., 0].mean()),
        real_dice_whole=float(dice[..., 1].mean()),
        mae_log_by_seed={str(seed): float(e.mean()) for seed, e in zip(SEEDS, error)},
    )
    return stats, error.mean(axis=(0, 2))  # Keep one mean per source subject.


def _paired(delta):
    # Repeat the same subject draws in each arm. Batches bound peak memory.
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    sample_means = np.empty(BOOTSTRAP_DRAWS)
    for start in range(0, BOOTSTRAP_DRAWS, 500):
        batch = sample_means[start:start+500]
        batch[:] = rng.choice(delta, size=(batch.size, delta.size)).mean(axis=1)
    return dict(delta_mae_log=float(delta.mean()),
                ci95=np.percentile(sample_means, [2.5, 97.5]).tolist(),
                subject_win_fraction=float((delta < 0).mean()))


def aggregate(folder: Path) -> dict:
    """Validate all runs, write summary.json and return its JSON-compatible contents."""
    truth = None
    arms = {}
    for arm in ARMS:
        runs = []
        for seed in SEEDS:
            path = folder / f"{seed}-{arm}.npz"
            run = _read(path)
            if truth is None:
                truth = run["q_true"]
                n_real = run["real_q"].size
            if not np.array_equal(run["q_true"], truth) or run["real_q"].size != n_real:
                raise ValueError(f"{path.name} unmatched truth or case count")
            runs.append(run)
        arms[arm], errors = _describe(runs, truth)
        if arm == "mse":
            baseline = errors
        else:
            arms[arm]["vs_mse"] = _paired(errors - baseline)
    bootstrap = dict(unit="source_subject", method="paired_percentile",
                     draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED)
    report = dict(n_subjects=len(truth), trials_per_subject=TRIALS, n_real=n_real,
                  seeds=list(SEEDS), bootstrap=bootstrap, arms=arms)
    (folder / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    aggregate(parser.parse_args().folder)
