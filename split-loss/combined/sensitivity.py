"""Aggregate paired sensitivity checks after the weak and balanced evaluations.

All changes use the original units and weak-minus-comparator sign. Lower errors
are wins. The omission range drops one held-out fold at a time without retraining.
"""
import json
from pathlib import Path

import numpy as np

from combined.evaluate import _aggregate, summarize
from combined.verify import _check_fraction
from cv.data import folds
from cv.report import HIGHER, TOL

METRICS = ("dice", "local_error", "surface_dice_2mm", "hd95_mm",
           "curvature_error", "rough_error", "detached_fp_ml")


def _read(folder):
    rows = json.loads((folder / "paired.json").read_text())
    saved = json.loads((folder / "summary.json").read_text())
    # The evaluator checks the complete set of (fold, arm, patient) keys,
    # including uniqueness, score validity and the treatment of empty masks.
    if summarize(rows) != saved:
        raise ValueError("Saved summary disagrees with paired scores")
    return {(r["fold"], r["index"], r["arm"]): r for r in rows}


def _scores(rows, arm):
    return np.array([[[rows[k, i, arm][m] for m in METRICS] for i in hold]
                     for k, (_, hold) in enumerate(folds(), 1)], dtype=float)


def _mean(values):
    # A singleton mean would disclose an individual change.
    return float(values.mean()) if values.size >= 2 else None


def _sensitivity(diff, direction):
    valid = np.isfinite(diff)
    changes = diff[valid]
    wins = changes[direction * changes > TOL]
    losses = changes[direction * changes < -TOL]
    remaining = [_mean(diff[valid & (np.arange(len(diff))[:, None] != k)])
                 for k in range(len(diff))]
    limits = None if None in remaining else [min(remaining), max(remaining)]
    return dict(n=changes.size, wins=wins.size, losses=losses.size,
                ties=changes.size - wins.size - losses.size,
                leave_one_fold_out_range=limits,
                mean_among_wins=_mean(wins), mean_among_losses=_mean(losses))


def run(root=Path("/out"), prior=Path("/prior")):
    for folder, fraction in ((root, .25), (prior, 1.)):
        _check_fraction(json.loads((folder / "config.json").read_text()), fraction)
    current, previous = _read(root), _read(prior)
    if any(current[key] != previous[key] for key in current if key[2] == "split"):
        raise ValueError("The two runs differ in their matched split control scores")

    weak = _scores(current, "combined")
    vs_split = weak - _scores(current, "split")
    vs_balanced = weak - _scores(previous, "combined")
    result = {"n": len(current) // 2, "weak_minus_split": {}, "weak_minus_balanced": {}}
    for j, metric in enumerate(METRICS):
        direction = 1 if metric in HIGHER else -1
        result["weak_minus_split"][metric] = _sensitivity(vs_split[..., j], direction)
        result["weak_minus_balanced"][metric] = _aggregate(vs_balanced[..., j], direction)
    (root / "sensitivity.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
