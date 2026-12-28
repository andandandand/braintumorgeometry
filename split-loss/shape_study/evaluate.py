"""Score paired out-of-fold masks from the native 1 mm shape experiment."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time

import numpy as np

from boundary.evaluate import METRICS as PILOT_METRICS, paired_metrics, read_mask
from boundary.roughness import roughness, roughness_error
from boundary.visuals import largest
from cv.data import folds
from cv.report import BOOTSTRAPS, HIGHER, SEED, TOL, _describe, _validate

ARMS = ("split", "curvature", "roughness")
METRICS = (*PILOT_METRICS, "core_error")
DESCRIPTIVE = {"roughness", "ref_roughness", "rough_bias", "pred_count"}


def score_masks(pred, target):
    """Keep all components for primary scoring. Repeat roughness on each largest component."""
    scores = paired_metrics(pred, target)
    scores["core_error"] = roughness_error(roughness(largest(pred)), roughness(largest(target)))
    # Newer NumPy releases return scalar objects for some count-derived metrics.
    return {k: v.item() if isinstance(v, np.generic) else v for k, v in scores.items()}


def summarize(rows):
    """Match cases before bootstrapping. Undefined metrics drop out per contrast."""
    splits = folds()
    keys = {(k, arm, i) for k, (_, hold) in enumerate(splits, 1)
            for i in hold for arm in ARMS}
    by_key = {(r["fold"], r["arm"], r["index"]): r for r in rows}
    if set(by_key) != keys or len(rows) != len(keys):
        raise ValueError("Expected each of 20 patients once per arm, in the assigned fold")
    for row in rows:
        _validate(row, row["arm"])

    out = dict(n=sum(len(hold) for _, hold in splits), folds=len(splits), arms={}, empty={},
               bootstrap=dict(seed=SEED, replicates=BOOTSTRAPS), tie_tolerance=TOL)
    scores = {}
    for arm in ARMS:
        a = np.array([[[by_key[k, arm, i][m] for m in METRICS] for i in hold]
                      for k, (_, hold) in enumerate(splits, 1)], dtype=float)
        scores[arm] = a
        out["empty"][arm] = int(a[..., METRICS.index("empty")].sum())
        out["arms"][arm] = {m: _describe(a[..., j]) for j, m in enumerate(METRICS)}
    for first, second in (("curvature", "split"), ("roughness", "split"),
                          ("roughness", "curvature")):
        diff = scores[first] - scores[second]
        comparison = {}
        for j, m in enumerate(METRICS):
            direction = None if m in DESCRIPTIVE else (1 if m in HIGHER else -1)
            comparison[m] = _describe(diff[..., j], direction)
        out[f"{first}_minus_{second}"] = comparison
    return out


def _score_fit(root, fold, arm, train, hold, follow):
    dest = root / f"f{fold}_{arm}"
    path = dest / "fit.json"
    if follow:
        deadline = time.monotonic() + 3600
        while not path.exists() and time.monotonic() < deadline:
            time.sleep(3)
    fit = json.loads(path.read_text())
    if (fit["train"], fit["held_out"], fit["fold"], fit["arm"], fit["seed"]) != (
            train, hold, fold, arm, 16 + fold):
        raise ValueError("Unexpected fold assignments, arm or seed")
    if {p.name for p in dest.glob("pred_*.npz")} != {f"pred_{i:02d}.npz" for i in hold}:
        raise ValueError("Unexpected set of held-out masks")

    def score(i):
        target = np.load(root / f"target_{i:02d}.npy")
        pred = read_mask(root, fold, arm, i)
        return dict(index=i, arm=arm, fold=fold, **score_masks(pred, target))

    with ThreadPoolExecutor(4) as pool:
        rows = list(pool.map(score, hold))
    (dest / "scores.json").write_text(json.dumps(rows, indent=2, allow_nan=False))
    return rows


def run(root, follow=False):
    """Write all outputs under the private study directory."""
    rows = []
    for fold, (train, hold) in enumerate(folds(), 1):
        for arm in ARMS:
            rows.extend(_score_fit(root, fold, arm, train, hold, follow))
            print("Scored", len(rows), "of 60 held-out masks", flush=True)
    stats = summarize(rows)
    (root / "paired.json").write_text(json.dumps(rows, indent=2, allow_nan=False))
    (root / "summary.json").write_text(json.dumps(stats, indent=2, allow_nan=False))
    print("Empty predictions", stats["empty"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--follow", action="store_true", help="Wait for each completed fit")
    run(Path("/out"), cli.parse_args().follow)
