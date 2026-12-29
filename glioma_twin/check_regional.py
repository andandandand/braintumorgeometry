"""Independent NumPy audit of the eight-draw, four-arm regional control."""
import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

import numpy as np


DAYS = (0, 7, 14, 28, 56)
CUTS = (.1, .2, .3, .5)
N = 8
ARMS = ("fk", "hybrid", "randomized", "regional")
PAIRS = (("hybrid", "fk"), ("randomized", "fk"), ("hybrid", "randomized"),
         ("regional", "fk"), ("hybrid", "regional"), ("regional", "randomized"))
INPUTS = {"brain", "mask", "labels", "c0", "diffusion", "spacing", "days"}
REFERENCE = INPUTS | {"fk", "hybrid", "hybrid_mean", "hybrid_std", "ensemble_volumes_ml",
                      "randomized", "randomized_volumes_ml", "daily_rates", "daily_counts",
                      "baseline_region_rates", "cutoffs", "last_day_volume_ml"}
ADDITIONS = {"regional", "regional_volumes_ml", "regional_last_day_ml",
             "region_ids", "region_rates", "region_factors", "region_changed"}


class AuditError(ValueError):
    """Fixed diagnostics without input paths or case identifiers."""


def _check(condition, message):
    if not condition:
        raise AuditError(message)


def _load(reference, run):
    # Compare one original array at a time. Discard large ancillary fields.
    data = {}
    with np.load(reference, allow_pickle=False) as before, np.load(run, allow_pickle=False) as after:
        _check(REFERENCE <= set(before.files) and set(before.files) | ADDITIONS <= set(after.files),
               "Missing comparison arrays")
        for key in before.files:
            old, new = before[key], after[key]
            _check(old.dtype == new.dtype and np.array_equal(old, new), "Reference changed")
            if key in REFERENCE - {"hybrid_mean", "hybrid_std", "brain", "labels"}:
                data[key] = new
            del old, new
        data.update({key: after[key] for key in ADDITIONS})
    return data


def _close(a, b):
    return np.allclose(a, b, atol=1e-8, rtol=1e-6)


def _matching(data):
    mask, d, c, ids = (data[k] for k in ("mask", "diffusion", "c0", "region_ids"))
    _check(d.shape == c.shape == mask.shape and d.dtype == c.dtype == np.float32
           and np.isfinite(d).all() and d.min() >= 0, "Invalid reference fields")
    # Keep cutoffs in float32 so boundary decisions match the CUDA fields.
    band = sum((c >= np.float32(t)).astype(np.int8) for t in (.02, .2, .5))
    expected = (1 + 2 * band + (d >= np.float32(.075))) * mask
    _check(ids.dtype.kind in "iu" and np.array_equal(ids, expected), "Incorrect baseline strata")
    sizes = np.bincount(expected.ravel(), minlength=9)[1:]
    lesion = sizes[4:].sum()
    _check(lesion > 0, "No initial lesion")
    rates, factors, changed = (data[k] for k in ("region_rates", "region_factors", "region_changed"))
    shape = (N, DAYS[-1], 8)
    _check(rates.shape == shape + (6,) and rates.dtype == np.float64 and np.isfinite(rates).all()
           and rates.min() >= 0 and not rates[:, :, sizes == 0].any(), "Invalid regional rates")
    _check(factors.shape == shape + (2,) and factors.dtype == np.float64 and np.isfinite(factors).all()
           and factors.min() > 0 and (factors[:, :, sizes == 0] == 1).all(), "Invalid regional factors")
    _check(changed.shape == shape and changed.dtype.kind in "iu" and (changed >= 0).all()
           and (changed <= sizes).all(), "Invalid changed-voxel counts")
    daily, baseline, counts = (data[k] for k in ("daily_rates", "baseline_region_rates", "daily_counts"))
    _check(daily.shape == counts.shape == shape[:2] + (5,) and baseline.shape == shape[:2] + (4,)
           and np.isfinite(daily).all() and (daily[..., 4] > 0).all(), "Invalid global records")
    moved = changed.sum(axis=2)
    _check(not (moved % 2).any() and np.all(moved >= counts[..., 4])
           and np.array_equal(counts[..., (0, 2)], counts[..., (1, 3)]), "Inconsistent shuffle counts")
    lesion_days = changed[..., 4:].sum(axis=(1, 2))
    _check((lesion_days > 0).all(), "A draw never shuffled the initial lesion")
    fractions = lesion_days / (lesion * DAYS[-1])

    # The original archive independently measured tissue and lesion means.
    old = rates[..., (0, 1, 3, 4)]
    _check(_close(np.average(old, axis=2, weights=sizes), daily[..., :4])
           and _close(np.average(old[:, :, 4:], axis=2, weights=sizes[4:]), baseline),
           "Strata do not recover the original whole-tissue and lesion means")
    ld, gd, rd, lr, gr, rr = np.moveaxis(rates, -1, 0)
    _check(_close(rd, ld) and _close(rr, lr), "Unmatched stratum means")
    # Global D includes one scale. Regional factors apply to the unscaled shuffle.
    _check(_close(gd / daily[..., 4, None] * factors[..., 0], rd)
           and _close(gr * factors[..., 1], rr), "Inconsistent scaling of the shared shuffle")
    used = factors[:, :, sizes > 0]
    return dict(region_voxels=sizes.tolist(), lesion_voxels=int(lesion),
                lesion_changed_fraction=float(fractions.mean()),
                lesion_changed_fraction_by_draw=fractions.tolist(),
                max_abs_d_error=float(np.abs(rd - ld).max()),
                max_abs_rho_error=float(np.abs(rr - lr).max()),
                global_max_abs_region_d_error=float(np.abs(gd - ld).max()),
                global_max_abs_region_rho_error=float(np.abs(gr - lr).max()),
                d_scale_range=[float(used[..., 0].min()), float(used[..., 0].max())],
                rho_scale_range=[float(used[..., 1].min()), float(used[..., 1].max())])


def _stats(values):
    return dict(mean=float(values.mean()), std=float(values.std()))


def _row(fields, volumes, cutoff, ml, tissue, continuous=True):
    inside = {k: a >= np.float32(cutoff) for k, a in fields.items()}
    sizes = {k: int(np.count_nonzero(a)) for k, a in inside.items()}
    measured = {k: n * ml for k, n in sizes.items()}
    _check(all(np.isclose(volumes[k][0], v, rtol=1e-7, atol=1e-10) for k, v in measured.items()),
           "Draw zero volume disagrees with saved trajectory")
    row = dict(volume_ml=measured, ensemble_volume_ml={k: _stats(v) for k, v in volumes.items()},
               pairs={})
    if continuous:
        integral = {k: float(a.sum(dtype=np.float64) * ml) for k, a in fields.items()}
        row["integral_ml"] = integral
    for a, b in PAIRS:
        count = sizes[a] + sizes[b]
        shared = int(np.count_nonzero(inside[a] & inside[b]))
        pair = dict(volume_ml=(sizes[a] - sizes[b]) * ml, dice=2 * shared / count if count else 1.,
                    symmetric_difference_ml=(count - 2 * shared) * ml)
        if continuous:
            pair.update(integral_ml=integral[a] - integral[b],
                        mae=float(np.abs(fields[a] - fields[b]).sum(dtype=np.float64) / tissue))
        row["pairs"][a + "_minus_" + b] = pair
    for other in ("randomized", "regional"):
        diff = volumes["hybrid"] - volumes[other]
        row[f"paired_hybrid_minus_{other}_ml"] = dict(**_stats(diff), min=float(diff.min()),
                                                    max=float(diff.max()), negative=int((diff < 0).sum()))
    return row


def check(reference, run):
    data = _load(reference, run)
    mask = data["mask"]
    _check(mask.dtype == bool and mask.ndim == 3 and mask.any(), "Invalid mask")
    _check(np.array_equal(data["days"], DAYS) and np.array_equal(data["cutoffs"], CUTS),
           "Unexpected schedule or cutoffs")
    spacing = float(data["spacing"])
    _check(np.isfinite(spacing) and spacing > 0, "Invalid spacing")
    ml, tissue = spacing**3 / 1000, int(mask.sum())
    for arm in ARMS:
        a = data[arm]
        _check(a.shape == (len(DAYS), *mask.shape) and a.dtype == np.float32
               and np.array_equal(a[0], data["c0"]), "Frame or initial condition mismatch")
        _check(0 <= a.min() and a.max() <= 1 and all(not x[~mask].any() for x in a),
               "Invalid density or leakage")
    matching = _matching(data)
    original, fourth = data["last_day_volume_ml"], data["regional_last_day_ml"]
    _check(original.shape == (N, 3, len(CUTS)) and fourth.shape == (N, len(CUTS)),
           "Invalid cutoff dimensions")
    last = np.concatenate((original, fourth[:, None]), axis=1)
    _check(0 <= last.min() <= last.max() <= tissue * ml and (np.diff(last, axis=2) <= 0).all()
           and not np.ptp(last[:, 0], axis=0).any(), "Invalid thresholded volumes")
    volumes = {"fk": np.broadcast_to(np.count_nonzero(data["fk"] >= np.float32(.2),
                                                     axis=(1, 2, 3)) * ml, (N, len(DAYS))),
               "hybrid": data["ensemble_volumes_ml"], "randomized": data["randomized_volumes_ml"],
               "regional": data["regional_volumes_ml"]}
    for j, arm in enumerate(ARMS):
        v = volumes[arm]
        _check(v.shape == (N, len(DAYS)) and 0 <= v.min() <= v.max() <= tissue * ml
               and not np.ptp(v[:, 0]) and np.array_equal(v[:, -1], last[:, j, 1]),
               "Inconsistent ensemble volume series")
    frames = []
    for i, day in enumerate(DAYS):
        fields = {k: data[k][i] for k in ARMS}
        samples = {k: v[:, i] for k, v in volumes.items()}
        frames.append(dict(day=day, **_row(fields, samples, .2, ml, tissue)))
    cuts = []
    for i, cutoff in enumerate(CUTS):
        samples = {k: last[:, j, i] for j, k in enumerate(ARMS)}
        cuts.append(dict(cutoff=cutoff, **_row(fields, samples, cutoff, ml, tissue, continuous=False)))
    return dict(verified=True, cutoff=.2, draws=N, matching=matching, frames=frames, last_day_cutoffs=cuts)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("reference", "input", "out"):
        cli.add_argument("--" + key, type=Path, required=True)
    args = cli.parse_args(argv)
    try:
        _check(args.out.resolve() not in {args.reference.resolve(), args.input.resolve()}, "Output aliases input")
        report = check(args.reference, args.input)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile("w", dir=args.out.parent, delete=False) as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
        Path(stream.name).replace(args.out)
    except AuditError as exc:
        cli.exit(1, f"Regional verification failed. {exc}\n")
    except (OSError, ValueError, TypeError, KeyError, BadZipFile):
        cli.exit(1, "Regional verification failed. Check archives and output directory.\n")


if __name__ == "__main__":
    main()
