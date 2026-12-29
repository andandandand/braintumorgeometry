"""Audit a shuffled patch control against the original two-arm NumPy archive."""
import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

import numpy as np


class ControlError(ValueError):
    """Diagnostics that contain neither filenames nor input metadata."""


def _require(ok, message):
    if not ok:
        raise ControlError(message)


def _matching(rates, counts, draws, days, tissue):
    shape = (draws, days, 5)
    _require(rates.shape == counts.shape == shape, "Expected one rate and count record per draw-day")
    _require(np.isfinite(rates).all() and (rates >= 0).all(), "Invalid daily rates")
    d, shuffled_d, rho, shuffled_rho, scale = rates.transpose(2, 0, 1)
    _require((scale > 0).all(), "Invalid diffusion scale")
    for a, b in ((d, shuffled_d), (rho, shuffled_rho)):
        _require(np.allclose(b, a, rtol=1e-6, atol=1e-8), "Unmatched daily mean rates")
    _require(np.isfinite(counts).all() and (counts >= 0).all() and (counts <= tissue).all()
             and np.equal(counts, np.floor(counts)).all(), "Invalid patch or voxel counts")
    patches, shuffled_patches, voxels, shuffled_voxels, moved = counts.astype(np.int64).transpose(2, 0, 1)
    _require(np.array_equal(patches, shuffled_patches) and np.array_equal(voxels, shuffled_voxels),
             "Changing number of migratory patches or voxels")
    # Each changed pair exchanges one migrating and one non-migrating patch.
    _require((patches <= voxels).all() and np.array_equal(patches == 0, voxels == 0)
             and not (moved % 2).any() and (moved <= 2 * np.minimum(patches, tissue - voxels)).all(),
             "Inconsistent Hamming counts")
    _require((moved > 0).any(axis=1).all(), "A draw was never shuffled")
    return dict(draw_days=int(moved.size), changed_draw_days=int(np.count_nonzero(moved)),
                changed_patches_min=int(moved.min()), changed_patches_mean=float(moved.mean()),
                changed_patches_max=int(moved.max()), d_scale_range=[float(scale.min()), float(scale.max())],
                max_abs_d_error=float(np.abs(d - shuffled_d).max()),
                max_abs_rho_error=float(np.abs(rho - shuffled_rho).max()))


def _contours(fields, threshold, ml):
    inside = {k: a >= threshold for k, a in fields.items()}
    sizes = {k: int(np.count_nonzero(a)) for k, a in inside.items()}
    pairs = {}
    for a, b in (("hybrid", "fk"), ("randomized", "fk"), ("hybrid", "randomized")):
        total = sizes[a] + sizes[b]
        shared = int(np.count_nonzero(inside[a] & inside[b]))
        pairs[a + "_minus_" + b] = dict(
            dice=2 * shared / total if total else 1., symmetric_difference_ml=(total - 2 * shared) * ml,
            volume_ml=(sizes[a] - sizes[b]) * ml)
    return dict(volume_ml={k: count * ml for k, count in sizes.items()}, pairs=pairs)


def _stats(values):
    return dict(mean=float(values.mean()), std=float(values.std()))


def check(reference, run):
    inputs = ("brain", "mask", "labels", "c0", "diffusion", "spacing", "days")
    names = ("fk", "hybrid", "randomized")
    with np.load(reference, allow_pickle=False) as before, np.load(run, allow_pickle=False) as after:
        required = {*inputs, "fk", "hybrid", "ensemble_volumes_ml"}
        _require(required <= set(before.files) and required.union(
            {"randomized", "randomized_volumes_ml", "daily_rates", "daily_counts",
             "baseline_region_rates", "cutoffs", "last_day_volume_ml"}) <= set(after.files),
            "Missing required arrays")
        for key in (*inputs, "fk", "hybrid", "ensemble_volumes_ml"):
            old, new = before[key], after[key]
            _require(old.dtype == new.dtype and np.array_equal(old, new), f"Reference mismatch in {key}")
        del old, new
        mask, days, c0 = after["mask"], after["days"], after["c0"]
        _require(mask.dtype == bool and mask.ndim == 3 and mask.any(), "Invalid mask")
        tissue = int(mask.sum())
        _require(days.ndim == 1 and len(days) > 1 and np.issubdtype(days.dtype, np.integer)
                 and days[0] == 0 and np.all(days[1:] > days[:-1]), "Invalid frame days")
        spacing = float(after["spacing"])
        _require(np.isfinite(spacing) and spacing > 0, "Invalid voxel spacing")
        ml = spacing**3 / 1000
        for key in ("brain", "diffusion", "labels"):
            a = after[key]
            _require(a.shape == mask.shape and np.isfinite(a).all() and a.min() >= 0, "Invalid input grid")
        trajectories = {name: after[name] for name in names}
        for a in trajectories.values():
            _require(a.shape == (len(days), *mask.shape) and a.dtype == np.float32
                     and np.array_equal(a[0], c0), "Invalid trajectory grid or initial conditions")
            _require(0 <= a.min() and a.max() <= 1 and all(not x[~mask].any() for x in a),
                     "Out-of-bounds density or leakage")
        local, shuffled = after["ensemble_volumes_ml"], after["randomized_volumes_ml"]
        _require(local.ndim == 2 and local.shape == shuffled.shape and local.shape[0] > 0
                 and local.shape[1] == len(days), "Invalid ensemble dimensions")
        for volumes in (local, shuffled):
            _require(0 <= volumes.min() and volumes.max() <= ml * tissue and not np.ptp(volumes[:, 0]),
                     "Invalid ensemble volume or initial conditions")
        rates = after["daily_rates"]
        matching = _matching(rates, after["daily_counts"], len(local), int(days[-1]), tissue)
        region = after["baseline_region_rates"]
        _require(region.shape == rates.shape[:2] + (4,) and np.isfinite(region).all()
                 and region.min() >= 0 and np.any(c0 >= .2), "Invalid baseline region")
        for label, values in (("tissue_mean", rates[..., :4]), ("baseline_region_mean", region)):
            keys = ("local_d", "shuffled_d", "local_rho", "shuffled_rho")
            matching[label] = dict(zip(keys, values.mean((0, 1)).tolist()))
        summary = after["last_day_volume_ml"]
        _require(np.array_equal(after["cutoffs"], [.1, .2, .3, .5])
                 and summary.shape == (len(local), 3, 4)
                 and 0 <= summary.min() <= summary.max() <= ml * tissue
                 and (np.diff(summary, axis=-1) <= 0).all()
                 and not np.ptp(summary[:, 0], axis=0).any()
                 and np.array_equal(summary[:, 1, 1], local[:, -1])
                 and np.array_equal(summary[:, 2, 1], shuffled[:, -1]), "Invalid cutoff summary")

    frames = []
    for i, day in enumerate(days):
        fields = {k: a[i] for k, a in trajectories.items()}
        row = _contours(fields, .2, ml)
        integral = {k: float(a.sum(dtype=np.float64) * ml) for k, a in fields.items()}
        for name, pair in row["pairs"].items():
            a, b = name.split("_minus_")
            pair.update(integral_ml=integral[a] - integral[b],
                        mae=float(np.abs(fields[a] - fields[b]).sum(dtype=np.float64) / tissue))
        samples = {"hybrid": local[:, i], "randomized": shuffled[:, i]}
        for k, values in samples.items():
            _require(np.isclose(values[0], row["volume_ml"][k], rtol=1e-7, atol=1e-10),
                     f"Displayed {k} volume differs from draw zero")
        diff = local[:, i] - shuffled[:, i]
        row.update(day=int(day), integral_ml=integral,
                   ensemble_volume_ml={k: _stats(v) for k, v in samples.items()},
                   paired_hybrid_minus_randomized_ml=dict(**_stats(diff), min=float(diff.min()),
                                                         max=float(diff.max())))
        frames.append(row)
    cuts = [dict(cutoff=t, **_contours(fields, t, ml)) for t in (.1, .2, .3, .5)]
    for j, row in enumerate(cuts):
        _require(all(np.isclose(summary[0, i, j], row["volume_ml"][k], rtol=1e-7, atol=1e-10)
                     for i, k in enumerate(names)), "Displayed cutoff volume mismatch")
        delta = summary[:, 1, j] - summary[:, 2, j]
        row["paired_hybrid_minus_randomized_ml"] = dict(
            **_stats(delta), min=float(delta.min()), max=float(delta.max()),
            negative=int(np.count_nonzero(delta < 0)))
        row["ensemble_volume_ml"] = {name: _stats(summary[:, i, j]) for i, name in enumerate(names)}
    return dict(verified=True, cutoff=.2, draws=len(local), matching=matching, frames=frames,
                last_day_cutoffs=cuts)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("reference", "input", "out"):
        cli.add_argument("--" + key, type=Path, required=True)
    args = cli.parse_args(argv)
    try:
        _require(args.out.resolve() not in {args.reference.resolve(), args.input.resolve()},
                 "Output aliases input")
        report = check(args.reference, args.input)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile("w", dir=args.out.parent, delete=False) as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
        Path(stream.name).replace(args.out)
    except ControlError as exc:
        cli.exit(1, f"Control verification failed. {exc}\n")
    except (OSError, ValueError, TypeError, KeyError, BadZipFile):
        cli.exit(1, "Control verification failed. Check input archives and output directory.\n")


if __name__ == "__main__":
    main()
