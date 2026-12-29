"""Patient-paired whole-tumor comparison after MRI-only checkpoint replay."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np

from boundary.evaluate import read_mask
from cv.data import folds
from cv.report import HIGHER, _describe, _validate
from shape_study.curvature_metric import curvature_error, features
from shape_study.evaluate import DESCRIPTIVE, METRICS as SHAPE_METRICS, score_masks

ARMS = ("split", "combined")
METRICS = (*SHAPE_METRICS, "curvature_error")
UNDEFINED_IF_EMPTY = {"hd95_mm", "assd_mm", "rough_error", "rough_bias", "roughness",
                      "error_2mm", "error_4mm", "surface_factor_error", "core_error",
                      "curvature_error"}


def _aggregate(values, direction=None):
    """Release only cohort statistics. Bootstrap valid patients or paired changes."""
    stats = _describe(values, direction)
    result = {k: stats[k] for k in ("n", "missing", "mean", "sd", "ci95",
                                     "wins", "ties", "losses") if k in stats}
    result["median"] = float(np.nanmedian(values)) if stats["n"] >= 2 else None
    return result


def summarize(rows):
    splits = folds()
    keys = {(k, a, i) for k, (_, hold) in enumerate(splits, 1) for a in ARMS for i in hold}
    paired = {(r["fold"], r["arm"], r["index"]): r for r in rows}
    if set(paired) != keys or len(rows) != len(keys):
        raise ValueError("Expected one score per held-out patient and arm in the correct fold")
    for row in rows:
        _validate(row, row["arm"])
        for metric in METRICS:
            value = row.get(metric)
            missing = row["empty"] and metric in UNDEFINED_IF_EMPTY
            if (metric not in row or (value is None) != bool(missing)
                    or (value is not None and not np.isfinite(value))):
                raise ValueError(f"Invalid {metric} in paired scores")

    values = {}
    out = {"n": len(keys) // len(ARMS), "empty": {}, "arms": {}, "combined_minus_split": {}}
    for arm in ARMS:
        a = np.array([[[paired[k, arm, i][m] for m in METRICS] for i in hold]
                      for k, (_, hold) in enumerate(splits, 1)], dtype=float)
        values[arm] = a
        out["empty"][arm] = int(a[..., METRICS.index("empty")].sum())
        out["arms"][arm] = {m: _aggregate(a[..., j]) for j, m in enumerate(METRICS)}
    # Subtract first so each interval and median uses only complete patient pairs.
    difference = values["combined"] - values["split"]
    for j, metric in enumerate(METRICS):
        direction = None if metric in DESCRIPTIVE else (1 if metric in HIGHER else -1)
        out["combined_minus_split"][metric] = _aggregate(difference[..., j], direction)
    return out


def _check_inputs(root):
    audit = json.loads((root / "verification.json").read_text())
    if (audit.get("held_out_patients") != 20 or audit.get("checkpoints") != 10
            or audit.get("replayed_masks") != 40 or audit.get("exact_mask_match") is not True):
        raise ValueError("Require successful replay of 10 checkpoints and 40 held-out masks")
    if {p.name for p in root.glob("target_*.npy")} != {f"target_{i:02d}.npy" for i in range(20)}:
        raise ValueError("Unexpected set of reference masks")
    for k, (train, hold) in enumerate(folds(), 1):
        for arm in ARMS:
            dest = root / f"f{k}_{arm}"
            fit = json.loads((dest / "fit.json").read_text())
            if (fit["train"], fit["held_out"], fit["fold"], fit["arm"], fit["seed"]) != (
                    train, hold, k, arm, 16 + k):
                raise ValueError("Unexpected held-out assignments, arm or seed")
            if {p.name for p in dest.glob("pred_*.npz")} != {f"pred_{i:02d}.npz" for i in hold}:
                raise ValueError("Unexpected prediction set")
    return tuple(audit["native_shape"])


def run(root):
    """Compute each reference curvature once and keep individual results private."""
    shape = _check_inputs(root)

    def score(key):
        fold, i = key
        target = np.load(root / f"target_{i:02d}.npy")
        if target.shape != shape:
            raise ValueError("Reference grid differs from replay grid")
        ref = features(target)
        pair = []
        for arm in ARMS:
            pred = read_mask(root, fold, arm, i)
            metrics = score_masks(pred, target)
            metrics["curvature_error"] = curvature_error(pred, target, reference=ref)
            pair.append(dict(fold=fold, index=i, arm=arm, **metrics))
        return pair

    keys = [(k, i) for k, (_, hold) in enumerate(folds(), 1) for i in hold]
    with ThreadPoolExecutor(4) as pool:
        rows = [row for pair in pool.map(score, keys) for row in pair]
    stats = summarize(rows)
    (root / "paired.json").write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
    (root / "summary.json").write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n")
    print("Scored", stats["n"], "matched patients. Empty masks", stats["empty"], flush=True)


if __name__ == "__main__":
    run(Path("/out"))
