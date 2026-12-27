"""Aggregate private out-of-fold scores via python -m cv.report [root]."""
import argparse
import json
from pathlib import Path

import numpy as np

from cv.data import folds


ARMS = ("base", "global", "aligned", "split")
METRICS = ("dice", "surface_dice_2mm", "hd95_mm", "assd_mm", "volume_error_pct", "empty")
HIGHER = {"dice", "surface_dice_2mm"}
DISTANCES = {"hd95_mm", "assd_mm"}
BOOTSTRAPS, SEED, TOL = 10_000, 2027, 1e-12


def _validate(row, source):
    """Reject invalid inputs before any summaries are written."""
    if not isinstance(row, dict) or type(row.get("index")) is not int:
        raise ValueError(f"{source} requires integer case indices")
    empty = row.get("empty")
    if type(empty) is not int or empty not in (0, 1):
        raise ValueError(f"{source} requires a binary empty flag")
    for metric in METRICS:
        if metric not in row:
            raise ValueError(f"{source} is missing {metric}")
        v = row[metric]
        if empty and metric in DISTANCES:
            valid = v is None
        else:
            valid = type(v) in (float, int) and np.isfinite(v) and v >= 0
            if metric in HIGHER:
                valid = valid and v <= 1
        if not valid:
            raise ValueError(f"{source} contains invalid {metric}")
    if empty and (row["dice"] or row["surface_dice_2mm"] or row["volume_error_pct"] != 100):
        raise ValueError(f"{source} contains inconsistent empty scores")


def _read_arm(root, arm, splits):
    """Sort each fold by the same held-out indices before pairing arms."""
    values = []
    for fold, (_, expected) in enumerate(splits, 1):
        source = f"f{fold}_{arm}"
        rows = json.loads((root / source / "scores.json").read_text())
        if not isinstance(rows, list):
            raise ValueError(f"{source} requires a list of scores")
        for row in rows:
            _validate(row, source)
        if sorted(row["index"] for row in rows) != sorted(expected):
            raise ValueError(f"{source} does not match the held-out indices")
        rows.sort(key=lambda r: r["index"])
        values.append([[row[k] for k in METRICS] for row in rows])
    # Undefined distances become NaN internally and never appear in JSON.
    return np.asarray(values, dtype=float)


def _describe(values, direction=None):
    """Summarize [fold, case] scores or already paired differences."""
    valid = np.isfinite(values)
    sample = values[valid]
    n = sample.size
    counts = valid.sum(axis=1).tolist()
    fold_means = [float(np.nanmean(row)) if count >= 2 else None
                  for row, count in zip(values, counts)]
    stats = dict(n=n, missing=values.size-n, mean=None, sd=None, ci95=None,
                 fold_n=counts, fold_means=fold_means)
    if n >= 2:
        draws = np.random.default_rng(SEED).choice(sample, size=(BOOTSTRAPS, n))
        stats.update(mean=float(sample.mean()), sd=float(sample.std(ddof=1)),
                     ci95=np.quantile(draws.mean(axis=1), [.025, .975]).tolist())
    if direction is not None:
        gain = direction * sample
        stats.update(wins=int((gain > TOL).sum()), ties=int((abs(gain) <= TOL).sum()),
                     losses=int((gain < -TOL).sum()))
    return stats


def summarize(root: Path) -> dict:
    splits = folds()
    scores = {arm: _read_arm(root, arm, splits) for arm in ARMS}
    out = {
        "cases": sum(len(hold) for _, hold in splits),
        "folds": len(splits),
        "bootstrap": {
            "seed": SEED, "replicates": BOOTSTRAPS,
            "description": (
                "Descriptive 95% percentile intervals for means, conditional on these fits. "
                "Resample valid cases or matched case differences with replacement. "
                "Training variation and dependence from overlapping training sets are unmodeled."
            ),
        },
        "notes": (
            "SD is the sample standard deviation. Fold arrays follow folds 1 to 5. "
            "Means and intervals require at least two observations. "
            "vs_base uses arm minus base. split_minus uses unified minus the named comparator. "
            "Distances omit empty predictions and "
            "paired distances require both predictions. Wins favor higher Dice scores "
            "and lower distances, absolute volume error or empty rate."
        ),
        "tie_tolerance": TOL,
        "empty_predictions": {},
        "arms": {},
        "vs_base": {},
    }
    for arm, a in scores.items():
        out["empty_predictions"][arm] = int(a[..., METRICS.index("empty")].sum())
        out["arms"][arm] = {k: _describe(a[..., j]) for j, k in enumerate(METRICS)}
        if arm != "base":
            diff = a - scores["base"]
            out["vs_base"][arm] = {
                k: _describe(diff[..., j], 1 if k in HIGHER else -1)
                for j, k in enumerate(METRICS)
            }
    out["split_minus"] = {
        comparator: {k: _describe((scores["split"]-scores[comparator])[..., j],
                                 1 if k in HIGHER else -1)
                     for j, k in enumerate(METRICS)}
        for comparator in ("aligned", "global")
    }
    return out


def _plot(s, path):
    """Render only aggregates. Each metric has its own centered difference axis."""
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    fig = Figure(figsize=(13, 10.8), dpi=150, facecolor="white")
    FigureCanvasAgg(fig)
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 1000), ylim=(830, 0))
    ax.set_axis_off()
    ink, muted, rule = "#172F43", "#496473", "#D7E1E7"
    methods = {"global": ("Count + moments", "#3165A8"), "aligned": ("Aligned pooling", "#A74F12"),
               "split": ("Unified split", "#007566")}

    def label(x, y, text, size=10, color=ink, bold=False, align="left"):
        ax.text(x, y, text, fontsize=size, color=color, va="center", ha=align,
                fontweight="bold" if bold else "normal")

    label(30, 31, "Whole-tumor segmentation", 22, bold=True)
    label(970, 31, "BraTS   /   Exploratory pilot", 12, muted, True, "right")
    label(30, 62, f'{s["cases"]} cases per arm across {s["folds"]} folds. '
          "Each dot shows the mean paired difference from Dice + CE alone.", 11, muted)
    for x, title, align in [(30, "Method", "left"), (240, "Mean  (n)", "right"),
                            (425, "Method minus baseline", "center"),
                            (600, "Difference  [95% interval]", "left"),
                            (970, "Wins / pairs", "right")]:
        label(x, 96, title, 10, muted, True, align)

    metrics = [
        ("dice", "Dice", 4), ("surface_dice_2mm", "Surface Dice at 2 mm", 4),
        ("hd95_mm", "HD95 (mm)", 2), ("assd_mm", "ASSD (mm)", 2),
        ("volume_error_pct", "Absolute volume error (%)", 2),
    ]
    for j, (metric, title, decimals) in enumerate(metrics):
        top = 120 + 120*j
        ax.axhspan(top-12, top+12, color="#EEF3F6", linewidth=0)
        label(30, top, title, 11, bold=True)
        base = s["arms"]["base"][metric]
        base_mean = "—" if base["mean"] is None else f'{base["mean"]:.{decimals}f}'
        label(600, top, f'Baseline   {base_mean}   (n = {base["n"]})', 10, muted)
        label(970, top, "Higher is better" if metric in HIGHER else "Lower is better",
              10, muted, align="right")
        label(425, top, "0", 9, muted, align="center")
        ax.vlines(425, top + 12, top + 104, colors="#9FB2BF", lw=1.1)
        pairs = {arm: s["vs_base"][arm][metric] for arm in methods}
        extent = max([1e-9] + [abs(v) for p in pairs.values() for v in (p["ci95"] or [])])
        for i, (arm, (name, color)) in enumerate(methods.items()):
            y = top + 30 + 28*i
            p = pairs[arm]
            unpaired = s["arms"][arm][metric]
            avg = unpaired["mean"]
            value = "—" if avg is None else f"{avg:.{decimals}f}"
            label(30, y, name, 10.5, color, True)
            label(240, y, f'{value}  ({unpaired["n"]})', 10.5, align="right")
            label(970, y, f'{p["wins"]} / {p["n"]}', 10.5, align="right")
            if p["mean"] is None:
                label(600, y, "Insufficient pairs", color=muted)
                continue
            lo, hi = p["ci95"]
            x1, x2, center = 425 + 132 * np.array([lo, hi, p["mean"]]) / extent
            ax.hlines(y, 283, 567, color=rule, lw=.6, zorder=0)
            ax.hlines(y, x1, x2, color=color, lw=2.1)
            ax.plot(center, y, "o", ms=8, color=color, mec="white", mew=1)
            label(600, y, f'{p["mean"]:+.{decimals}f}   [{lo:+.{decimals}f}, {hi:+.{decimals}f}]')
    ax.hlines(709, 30, 970, color=rule)
    counts = s["empty_predictions"]
    label(30, 732, "Empty predictions", 10.5, bold=True)
    label(222, 732, "      ".join(f"{name}  {counts[k]}" for k, name in
          [("base", "Baseline"), *[(k, v[0]) for k, v in methods.items()]]), 10.5)
    label(30, 760, "Distances exclude empty predictions. Wins count strict improvements "
          "among valid pairs. Each metric uses its own scale.", 10, muted)
    label(30, 783, "Descriptive 95% case bootstrap intervals are conditional on these fits. "
          "They exclude uncertainty from retraining.", 10, muted)
    label(30, 806, "Dice scores use a 0–1 scale. Differences in absolute volume error "
          "are in percentage points.", 10, muted)
    fig.savefig(path)


def build_report(root: Path):
    summary = summarize(root)
    dest = root / "report"
    dest.mkdir(exist_ok=True, mode=0o700)
    _plot(summary, dest / "paired.png")
    (dest / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, default=Path("/out"))
    build_report(parser.parse_args().root)
