"""Audit saved scenario arrays and aggregate metrics independently with NumPy."""
import argparse
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

import numpy as np


class AuditError(ValueError):
    """Only fixed diagnostic text is safe to show in CLI logs."""


def _check(ok, message):
    if not ok:
        raise AuditError(message)


def _contours(a, b, cutoff, ml):
    left, right = a >= cutoff, b >= cutoff
    n, m = np.count_nonzero(left), np.count_nonzero(right)
    overlap = np.count_nonzero(left & right)
    return dict(fk_volume_ml=n * ml, hybrid_volume_ml=m * ml,
                dice=2 * overlap / (n + m) if n + m else 1.)


def verify(case, run):
    days = [0, 7, 14, 28, 56]
    meta = json.loads(Path(run).with_suffix(".json").read_text())
    with np.load(case, allow_pickle=False) as source, np.load(run, allow_pickle=False) as saved:
        required = {"brain", "mask", "labels", "c0", "diffusion", "spacing"}
        _check(required <= set(source.files) <= set(saved.files), "Missing inputs")
        mask, initial = source["mask"], source["c0"]
        _check(mask.dtype == bool and mask.ndim == 3 and mask.any(), "Invalid tissue mask")
        for name in source.files:
            a, b = source[name], saved[name]
            _check(a.dtype == b.dtype and np.array_equal(a, b), "Changed input")
            if name in required - {"spacing"}:
                _check(a.shape == mask.shape and np.isfinite(a).all(), "Invalid input grid")
        spacing = float(source["spacing"])
        _check(0 < spacing == meta["spacing_mm"] and math.isfinite(spacing), "Invalid spacing")
        _check(np.array_equal(saved["days"], days) and len(meta["frames"]) == len(days),
               "Unexpected frame schedule")
        _check(meta["cutoff"] == .2, "Unexpected contour cutoff")
        bounds = {}
        for name in ("fk", "hybrid", "hybrid_mean", "hybrid_std"):
            field = saved[name]
            _check(field.shape == (len(days), *mask.shape) and field.dtype == np.float32,
                   "Invalid trajectory grid")
            lo, hi = float(field.min()), float(field.max())
            _check(0 <= lo <= hi <= 1, "Nonfinite or out-of-range field")
            _check(all(not frame[~mask].any() for frame in field), "Density outside tissue")
            _check(not field[0].any() if name == "hybrid_std" else np.array_equal(field[0], initial),
                   "Initial field mismatch")
            bounds[name] = [lo, hi]
            if name == "fk":
                fk = field
            elif name == "hybrid":
                ca = field
        draws = saved["ensemble_volumes_ml"]
    ml = spacing**3 / 1000
    _check(meta["ensemble"] >= 1 and draws.shape == (meta["ensemble"], len(days))
           and 0 <= draws.min() <= draws.max() <= mask.sum() * ml, "Invalid ensemble volumes")
    for i, (day, a, b, row) in enumerate(zip(days, fk, ca, meta["frames"])):
        volumes = draws[:, i]
        values = _contours(a, b, .2, ml)
        _check(volumes[0] == values["hybrid_volume_ml"] and (i or not np.ptp(volumes)),
               "Ensemble volume mismatch")
        values.update(day=day, fk_integral_ml=ml * np.sum(a, dtype=np.float64),
                      hybrid_integral_ml=ml * np.sum(b, dtype=np.float64),
                      mae=np.sum(np.abs(a - b), dtype=np.float64) / mask.sum(),
                      ensemble_volume_mean_ml=volumes.mean(),
                      ensemble_volume_std_ml=volumes.std())
        for key, value in values.items():
            _check(math.isclose(row[key], value, rel_tol=1e-8, abs_tol=1e-10),
                   f"Metric mismatch at day {day} for {key}")
    cuts = [dict(cutoff=t, **_contours(fk[-1], ca[-1], t, ml)) for t in (.1, .2, .3, .5)]
    return dict(verified=True, days=days, bounds=bounds, leakage_voxels=0,
                tissue_voxels=int(mask.sum()), day56_cutoffs=cuts)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("case", "run", "out"):
        cli.add_argument("--" + name, type=Path, required=True)
    args = cli.parse_args(argv)
    try:
        protected = (args.case, args.run, args.run.with_suffix(".json"))
        _check(args.out.resolve() not in {p.resolve() for p in protected}, "Output aliases input")
        report = verify(args.case, args.run)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile("w", dir=args.out.parent, delete=False) as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
        Path(stream.name).replace(args.out)
    except AuditError as exc:
        cli.exit(1, f"Verification failed. {exc}\n")
    except (OSError, ValueError, TypeError, KeyError, BadZipFile):
        cli.exit(1, "Verification failed. Check the archives, sidecar and output directory.\n")


if __name__ == "__main__":
    main()
