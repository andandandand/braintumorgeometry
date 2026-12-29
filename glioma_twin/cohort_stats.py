"""Private day-56 four-arm summaries. Only cases are resampled, never voxels or seeds."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

import numpy as np


CASES = tuple(f"C{i:02d}" for i in range(1, 11))
CUTS = (.10, .20, .30, .50)
MODELS = ("fk", "local", "global", "regional")
DRAWS = 8
REPLICATES = 20_000
RNG_SEED = 2027


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _read(folder):
    """Audit the small endpoint tables without unpacking any 4D fields."""
    meta = folder / "comparison.json"
    config = json.loads(meta.read_text()) if meta.is_file() else {}
    seed = config.get("seed", 42)  # growth.py default when there is no sidecar.
    _require(type(seed) is int and config.get("ensemble", DRAWS) == DRAWS
             and config.get("regional", True) is True, "Invalid run options")
    with np.load(folder / "comparison.npz", allow_pickle=False) as archive:
        _require(np.array_equal(archive["days"], [0, 7, 14, 28, 56])
                 and np.array_equal(archive["cutoffs"], CUTS), "Wrong times or cutoffs")
        labels = archive["labels"]
        _require(labels.ndim == 3 and labels.dtype == np.uint8 and 0 < labels.max() <= 3,
                 "Invalid source labels")
        bounds = tuple(slice(a.min(), a.max()+1) for a in np.nonzero(labels))
        cropped = labels[bounds]
        # Catch repeated lesion geometry even at a different placement. Keep
        # this check in memory only. Subject uniqueness belongs to the manifest.
        identity = (cropped.shape, hashlib.sha256(cropped.tobytes()).digest())
        spacing = float(archive["spacing"].item())
        _require(0 < spacing < np.inf, "Invalid spacing")
        ml = spacing**3 / 1000
        first, fourth = archive["last_day_volume_ml"], archive["regional_last_day_ml"]
        _require(first.shape == (DRAWS, 3, 4) and fourth.shape == (DRAWS, 4),
                 "Invalid endpoints")
        volumes = np.concatenate((first, fourth[:, None]), axis=1)
        _require(0 <= volumes.min() <= volumes.max() <= labels.size*ml
                 and (np.diff(volumes, axis=2) <= 0).all()
                 and not np.ptp(volumes[:, 0], axis=0).any(), "Invalid volumes")
        for i, arm in enumerate(("ensemble", "randomized", "regional"), 1):
            curve = archive[arm+"_volumes_ml"]
            _require(curve.shape == (DRAWS, 5) and np.isfinite(curve).all()
                     and np.array_equal(curve[:, -1], volumes[:, i, 1]),
                     "Volume curve and day-56 table disagree")
        # Use integer voxel counts to distinguish exact cancellation from a
        # tiny but genuine difference of a single voxel in one draw.
        counts = np.rint(volumes / ml).astype(np.int64)
        _require(np.allclose(volumes/ml, counts, rtol=0, atol=1e-6), "Fractional voxel count")
    settings = (seed, ml, *(config.get(k) for k in (
        "shuffle_seed", "rho", "contrast", "patch_mm", "time_refinement", "device")))
    return identity, seed, "seed" in config, counts, ml, settings


def _classify(row):
    a, b = row[1:3]
    if a == 0 or b == 0:
        return "tie"
    if a < 0 < b:
        return "expected"
    if b < 0 < a:
        return "opposite"
    return "same"


def _tally(categories):
    counts = Counter(categories)
    return {k: counts[k] for k in ("expected", "opposite", "tie", "same")}


def _stats(values, bootstrap):
    # One row per case, one column per cutoff. Use the same sampled indices
    # for every model and threshold to preserve their paired dependence.
    intervals = np.quantile(values[bootstrap].mean(axis=1), [.025, .975], axis=0)
    return [dict(mean=float(v.mean()), sd=float(v.std(ddof=1)),
                 min=float(v.min()), max=float(v.max()), ci95=ci.tolist())
            for v, ci in zip(values.T, intervals.T)]


def summarize(root):
    cases, identities, by_seed, rows = [], set(), {}, []
    totals = []
    common = None
    for case in CASES:
        try:
            identity, seed, recorded, counts, ml, settings = _read(root / case)
        except (OSError, KeyError, TypeError, AttributeError, BadZipFile, ValueError):
            raise ValueError(f"{case} has missing or inconsistent four-arm outputs") from None
        if common is None:
            common = settings
        _require(settings == common, "Mixed solver settings or seed schedules")
        _require(identity not in identities, "Duplicate lesion in cohort")
        identities.add(identity)
        delta = counts[:, 1] - counts[:, 3]
        totals.append(delta.sum(axis=0))
        means = counts.mean(axis=0) * ml
        cases.append(dict(case=case, seed=seed, seed_source="sidecar" if recorded else "solver_default",
                          volume_ml=dict(zip(MODELS, means.tolist())),
                          delta_ml=(delta.mean(axis=0)*ml).tolist(),
                          band_delta_ml=float((delta[:, 1] - delta[:, 2]).mean()*ml),
                          omit_one_seed=_tally(map(_classify, totals[-1] - delta)),
                          reversal=_classify(delta.sum(axis=0)),
                          draw_counts=_tally(map(_classify, delta))))
        for j, draw in enumerate(counts):
            by_seed.setdefault(str(seed+j), []).append(_classify(delta[j]))
            for k, cutoff in enumerate(CUTS):
                for i, model in enumerate(MODELS):
                    rows.append((case, seed+j, f"{cutoff:.2f}", model, float(draw[i, k]*ml)))
    n = len(cases)
    bootstrap = np.random.default_rng(RNG_SEED).integers(n, size=(REPLICATES, n))
    totals = np.stack(totals)
    bands = np.array([c["band_delta_ml"] for c in cases])
    summary = dict(n_cases=n, n_draws=DRAWS, day=56, cutoffs=CUTS, cases=cases,
                   volume_ml={m: _stats(np.array([c["volume_ml"][m] for c in cases]), bootstrap)
                              for m in MODELS},
                   delta_ml=_stats(np.array([c["delta_ml"] for c in cases]), bootstrap),
                   band_delta_ml=_stats(bands[:, None], bootstrap)[0],
                   omit_one_case=_tally(map(_classify, totals.sum(axis=0) - totals)),
                   case_counts=_tally(c["reversal"] for c in cases),
                   draw_counts=_tally(category for group in by_seed.values() for category in group),
                   counts_by_seed={seed: _tally(group) for seed, group in by_seed.items()},
                   bootstrap=dict(unit="whole case", seed=RNG_SEED, replicates=REPLICATES,
                                  method="percentile 95%, paired seeds held fixed"),
                   interpretation="Local minus regional, expected negative at 0.20 then positive "
                   "at 0.30. A zero at either cutoff is a tie. Equal case weights, sample SD "
                   "across case means. CSV repeats deterministic FK for alignment. "
                   "The seed indexes the local CA draw shared by the controls. "
                   "Band delta measures local minus regional volume in [0.20, 0.30). "
                   "Omission counts classify means after removing one pair or one case at a time.")
    return summary, rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args(argv)
    summary, rows = summarize(args.root)
    for name in ("cohort.csv", "cohort.json"):
        with NamedTemporaryFile("w", dir=args.root, delete=False, newline="") as stream:
            tmp = Path(stream.name)
            try:
                if name.endswith(".csv"):
                    writer = csv.writer(stream)
                    writer.writerow(["case", "seed", "cutoff", "model", "volume_ml"])
                    writer.writerows(rows)
                else:
                    json.dump(summary, stream, indent=2, allow_nan=False)
                    stream.write("\n")
                stream.close()
                tmp.replace(args.root / name)
            finally:
                tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
