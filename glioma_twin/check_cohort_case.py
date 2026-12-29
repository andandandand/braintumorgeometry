"""Verify one four-arm archive against its original case, without earlier runs."""
import argparse
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

import numpy as np

if __package__:
    from . import check_control as global_audit, check_regional as regional
else:
    import check_control as global_audit
    import check_regional as regional


DAYS, CUTS, ARMS, N = regional.DAYS, regional.CUTS, regional.ARMS, regional.N
_check = regional._check


def _load(case, run):
    required = regional.REFERENCE | regional.ADDITIONS | {"regional_subcycles"}
    with np.load(case, allow_pickle=False) as source, np.load(run, allow_pickle=False) as result:
        _check(regional.INPUTS - {"days"} <= set(source.files)
               and set(source.files) | required <= set(result.files), "Missing required arrays")
        mask = source["mask"]
        _check(mask.dtype == bool and mask.ndim == 3 and mask.any(), "Invalid mask")
        data = {}
        for key in source.files:
            initial, saved = source[key], result[key]
            _check(initial.dtype == saved.dtype and np.array_equal(initial, saved), "Case mismatch")
            if key in regional.INPUTS - {"spacing", "days"}:
                _check(initial.shape == mask.shape and np.isfinite(initial).all()
                       and initial.min() >= 0, "Invalid input grid")
            if key in ("mask", "c0", "diffusion", "spacing"):
                data[key] = initial
        # Read each compressed trajectory once, discarding the two large auxiliary
        # arrays after verifying their support and initial states.
        for key in ("hybrid_mean", "hybrid_std", *ARMS):
            a = result[key]
            _check(a.shape == (len(DAYS), *mask.shape) and a.dtype == np.float32
                   and 0 <= a.min() and a.max() <= 1, "Invalid trajectory")
            _check(not a[0].any() if key == "hybrid_std" else np.array_equal(a[0], data["c0"]),
                   "Initial density mismatch")
            _check(all(not image[~mask].any() for image in a), "Density outside tissue")
            if key in ARMS:
                data[key] = a
            del a
        for key in required - data.keys() - {"brain", "labels", "hybrid_mean", "hybrid_std"}:
            data[key] = result[key]
    return data


def _audit_summary(path, frames, spacing):
    """Check optional growth.py JSON against independent measurements."""
    if not path.exists():
        return
    info = json.loads(path.read_text())
    _check(info.get("ensemble") == N and info.get("cutoff") == .2 and info.get("regional") is True
           and info.get("spacing_mm") == spacing and len(info.get("frames", [])) == len(DAYS),
           "Invalid simulation summary")
    for row, saved in zip(frames, info["frames"]):
        pair = row["pairs"]["hybrid_minus_fk"]
        expected = dict(day=row["day"], dice=pair["dice"], mae=pair["mae"])
        for arm in ARMS:
            expected[arm + "_volume_ml"] = row["volume_ml"][arm]
        for arm in ("fk", "hybrid"):
            expected[arm + "_integral_ml"] = row["integral_ml"][arm]
        for arm, prefix in (("hybrid", "ensemble_volume"), ("randomized", "randomized"),
                            ("regional", "regional")):
            for stat in ("mean", "std"):
                expected[f"{prefix}_{stat}_ml"] = row["ensemble_volume_ml"][arm][stat]
        expected["paired_difference_mean_ml"] = row["paired_hybrid_minus_randomized_ml"]["mean"]
        expected["local_minus_regional_mean_ml"] = row["paired_hybrid_minus_regional_ml"]["mean"]
        _check(all(k in saved and math.isclose(saved[k], v, rel_tol=1e-8, abs_tol=1e-10)
                   for k, v in expected.items()), "Simulation summary mismatch")


def check(case, run):
    data = _load(case, run)
    _check(np.array_equal(data["days"], DAYS) and np.array_equal(data["cutoffs"], CUTS),
           "Unexpected schedule or cutoffs")
    spacing = float(data["spacing"])
    _check(np.isfinite(spacing) and spacing > 0, "Invalid voxel spacing")
    ml, tissue = spacing**3 / 1000, int(data["mask"].sum())
    global_match = global_audit._matching(data["daily_rates"], data["daily_counts"], N, DAYS[-1], tissue)
    matching = regional._matching(data)
    cycles = data["regional_subcycles"]
    _check(cycles.shape == (N, DAYS[-1]) and cycles.dtype.kind in "iu" and cycles.min() >= 1,
           "Invalid diffusion subcycles")
    matching.update(global_shuffle=global_match, subcycled_draw_days=int(np.count_nonzero(cycles > 1)),
                    max_subcycles=int(cycles.max()))

    original, fourth = data["last_day_volume_ml"], data["regional_last_day_ml"]
    _check(original.shape == (N, 3, len(CUTS)) and fourth.shape == (N, len(CUTS)),
           "Invalid cutoff dimensions")
    last = np.concatenate((original, fourth[:, None]), axis=1)
    _check(0 <= last.min() <= last.max() <= tissue * ml and (np.diff(last, axis=2) <= 0).all()
           and not np.ptp(last[:, 0], axis=0).any(), "Invalid thresholded volumes")
    fk = np.array([np.count_nonzero(a >= np.float32(.2)) for a in data["fk"]]) * ml
    series = dict(fk=np.broadcast_to(fk, (N, len(DAYS))), hybrid=data["ensemble_volumes_ml"],
                  randomized=data["randomized_volumes_ml"], regional=data["regional_volumes_ml"])
    for j, arm in enumerate(ARMS):
        v = series[arm]
        _check(v.shape == (N, len(DAYS)) and 0 <= v.min() <= v.max() <= tissue * ml
               and not np.ptp(v[:, 0]) and np.array_equal(v[:, -1], last[:, j, 1]),
               "Inconsistent ensemble volume series")
    frames = []
    for i, day in enumerate(DAYS):
        fields = {k: data[k][i] for k in ARMS}
        samples = {k: series[k][:, i] for k in ARMS}
        frames.append(dict(day=day, **regional._row(fields, samples, .2, ml, tissue)))
    _audit_summary(Path(run).with_suffix(".json"), frames, spacing)
    cuts = []
    for i, cutoff in enumerate(CUTS):
        samples = {k: last[:, j, i] for j, k in enumerate(ARMS)}
        row = regional._row(fields, samples, cutoff, ml, tissue, continuous=False)
        row.update(cutoff=cutoff, draw_volumes_ml={k: v.tolist() for k, v in samples.items()})
        cuts.append(row)
    return dict(verified=True, cutoff=.2, draws=N, matching=matching, frames=frames, last_day_cutoffs=cuts)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("case", "comparison", "checks"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args(argv)
    try:
        protected = (args.case, args.comparison, args.comparison.with_suffix(".json"))
        _check(args.checks.resolve() not in {p.resolve() for p in protected}, "Output aliases input")
        report = check(args.case, args.comparison)
        args.checks.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile("w", dir=args.checks.parent, delete=False) as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
        Path(stream.name).replace(args.checks)
    except (regional.AuditError, global_audit.ControlError) as exc:
        cli.exit(1, f"Case verification failed. {exc}\n")
    except (OSError, ValueError, TypeError, KeyError, AttributeError, BadZipFile):
        cli.exit(1, "Case verification failed. Check archives, summary and output directory.\n")


if __name__ == "__main__":
    main()
