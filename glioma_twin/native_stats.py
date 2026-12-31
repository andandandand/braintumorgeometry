"""Pair each native day-56 simulation with the same lesion in ten synthetic hosts."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .anatomy_stats import (
    ARMS, BOOT_SEED, BOOTSTRAPS, BRAINS, CUTS, DRAWS, LESIONS, ML, MODELS,
    _classify, _load, _read, _require, _tally,
)


SEED = 42
ENDPOINTS = (*MODELS, "local_minus_regional")


def _native(root):
    """Require the original 1 mm experiment settings and audited lesion assignments."""
    volumes, seen, methods = [], set(), set()
    for case in LESIONS:
        folder = root / case
        try:
            stat = (folder / "checks.json").stat()
            identity = (stat.st_dev, stat.st_ino)
            _require(identity not in seen, "Duplicate case file")
            seen.add(identity)
            # The original anatomy reader validates day 56, cutoffs, arm order,
            # ensemble size, FK replication, integer voxels and 1 mm spacing.
            counts, settings = _read(folder)
            _require(settings == (SEED, 1042, .025, .5, 4, 1), "Unexpected solver settings")
            qc = json.loads((folder / "case.qc.json").read_text())
            config = json.loads((folder / "comparison.json").read_text())
            _require(qc["case"] == case and qc["split"] == "train" and qc["coverage"] == 1
                     and qc["position"] == "native" and qc["method"] in ("native", "observed"),
                     "Unexpected lesion or method")
            methods.add(qc["method"])
            baseline, final = config["frames"][0], config["frames"][-1]
            _require(config["cutoff"] == .2 and baseline["day"] == 0
                     and 0 < qc["native_day0_ml"] <= 10000 and 0 < qc["reference_day0_ml"] <= 10000
                     and all(math.isclose(qc["native_day0_ml"], baseline[arm+"_volume_ml"],
                                          abs_tol=1e-9, rel_tol=0) for arm in ARMS),
                     "Unexpected case or baseline")
            _require(final["day"] == 56 and all(
                math.isclose(counts[0, m, 1]*ML, final[arm+"_volume_ml"], abs_tol=1e-9, rel_tol=0)
                for m, arm in enumerate(ARMS)), "Day-56 audit and simulation disagree")
            volumes.append(counts)
        except (OSError, KeyError, TypeError, IndexError, ValueError, OverflowError, AttributeError):
            raise ValueError(f"{case} has missing or inconsistent native records") from None
    _require(len(methods) == 1, "Mixed native tissue methods")
    return np.stack(volumes), methods.pop()


def _synthetic(path):
    """Read the exact, fully crossed anatomy_stats export in arbitrary row order."""
    shape = (len(BRAINS), len(LESIONS), DRAWS, len(MODELS), len(CUTS))
    counts = np.full(shape, -1, dtype=np.int64)
    labels = np.empty(shape[:3], dtype=object)
    with path.open(newline="") as stream:
        reader = csv.reader(stream)
        _require(next(reader, None) == ["brain", "case", "draw", "seed", "cutoff", "model",
                                        "volume_ml", "draw_reversal"], "Expected anatomy.csv in mL")
        for line, row in enumerate(reader, 2):
            try:
                brain, case, draw, seed, cutoff, model, value, reversal = row
                b, i, d = BRAINS.index(brain), LESIONS.index(case), int(draw)-1
                m, k = MODELS.index(model), CUTS.index(float(cutoff))
                _require(0 <= d < DRAWS and int(seed) == SEED+d, "Wrong draw or seed")
                _require(counts[b, i, d, m, k] == -1, "Duplicate observation")
                ml = float(value)
                _require(0 <= ml <= 10000 and abs(ml/ML-round(ml/ML)) <= 1e-6,
                         "Expected whole voxels in mL")
                counts[b, i, d, m, k] = round(ml/ML)
                _require(labels[b, i, d] in (None, reversal), "Mixed draw classifications")
                labels[b, i, d] = reversal
            except (ValueError, OverflowError):
                raise ValueError(f"Invalid synthetic observation on line {line}") from None
    _require(counts.min() >= 0, "Incomplete synthetic design")
    _require((np.diff(counts, axis=-1) <= 0).all() and not np.ptp(counts[..., 0, :], axis=2).any(),
             "Nonmonotone volumes or varying synthetic FK")
    _require(np.array_equal(labels, _classify(counts[..., 1, :] - counts[..., 3, :])),
             "Incorrect synthetic draw classifications")
    return counts


def verify_reference(path, receipt=None):
    """Verify every synthetic measurement against the 100 placement audits."""
    if receipt is not None:
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        _require(receipt.read_text().split() == [actual, "anatomy.csv"],
                 "Unexpected synthetic reference digest")
    counts, settings = _load(path.parent)
    _require(settings == (SEED, 1042, .025, .5, 4, 1), "Unexpected synthetic settings")
    _require(np.array_equal(counts, _synthetic(path)), "Synthetic CSV and audits disagree")


def trajectory(native, cross):
    """Matched schedule at the one cutoff measured at all five times."""
    days = (0, 7, 14, 28, 56)

    def series(folder):
        data = json.loads((folder / "checks.json").read_text())
        frames = data["frames"]
        _require(data["verified"] is True and data["cutoff"] == .2
                 and tuple(row["day"] for row in frames) == days, "Inconsistent series")
        values = np.array([[row["ensemble_volume_ml"][a]["mean"] for a in ARMS]
                           for row in frames], dtype=float)
        _require(0 <= values.min() <= values.max() <= 10000, "Invalid trajectory")
        return values

    patients = np.stack([series(native/c) for c in LESIONS])
    hosts = np.stack([[series(cross/b/c) for c in LESIONS] for b in BRAINS]).mean(axis=0)
    return [dict(day=day, model=model, cutoff=.2, native_ml=float(patients[:, t, m].mean()),
                 synthetic_ml=float(hosts[:, t, m].mean()),
                 change_ml=float((patients[:, t, m]-hosts[:, t, m]).mean()))
            for t, day in enumerate(days) for m, model in enumerate(MODELS)]


def _totals(counts):
    """Retain integer voxel totals across draws for exact tie and range checks."""
    arms = counts.sum(axis=-3)
    gap = arms[..., 1:2, :] - arms[..., 3:4, :]
    return np.concatenate([arms, gap], axis=-2)


def _native_reversal_details(counts):
    """Band means and seed checks for one lesion, using integer voxel counts."""
    local, regional = counts[:, 1, :], counts[:, 3, :]
    gaps = local - regional
    omitted = gaps.sum(axis=0) - gaps
    low, high = CUTS.index(.20), CUTS.index(.30)
    band = {name: float((values[:, low] - values[:, high]).sum()*ML/len(counts))
            for name, values in (("local", local), ("regional", regional),
                                 ("local_minus_regional", gaps))}
    return dict(native_band_ml=band, native_draw_counts=_tally(_classify(gaps)),
                native_omit_one_counts=_tally(_classify(omitted)))


def summarize(native, synthetic):
    counts, method = _native(Path(native))
    patients = _totals(counts)
    hosts = _totals(_synthetic(Path(synthetic)))
    n, h = len(LESIONS), len(BRAINS)
    host_totals = hosts.sum(axis=0)
    changes = h*patients - host_totals
    lower, upper = hosts.min(axis=0), hosts.max(axis=0)
    positions = np.select([patients < lower, patients > upper], ["below", "above"], default="within")
    # A single set of bootstrap multiplicities keeps both conditions, all arms
    # and all cutoffs together. The ten host placements are fixed within lesion.
    indices = np.random.default_rng(BOOT_SEED).integers(n, size=(BOOTSTRAPS, n))
    ci = np.quantile(changes[indices].sum(axis=1), [.025, .975], axis=0) * (ML/(n*h*DRAWS))

    native_sign = _classify(patients[:, -1])
    host_sign = _classify(hosts[:, :, -1])
    average_sign = _classify(host_totals[:, -1])
    cases = [dict(case=case, native=str(native_sign[i]), synthetic_mean=str(average_sign[i]),
                  host_counts=_tally(host_sign[:, i]), **_native_reversal_details(counts[i]))
             for i, case in enumerate(LESIONS)]
    reversal = dict(native_counts=_tally(native_sign), placement_counts=_tally(host_sign),
                    synthetic_mean_counts=_tally(average_sign), cases=cases)

    endpoints, rows = [], []
    for m, model in enumerate(ENDPOINTS):
        for k, cut in enumerate(CUTS):
            pos = positions[:, m, k]
            below, above = int((pos == "below").sum()), int((pos == "above").sum())
            endpoints.append(dict(
                model=model, cutoff=cut, native_ml=float(patients[:, m, k].sum()*ML/(n*DRAWS)),
                synthetic_ml=float(host_totals[:, m, k].sum()*ML/(n*h*DRAWS)),
                change_ml=float(changes[:, m, k].sum()*ML/(n*h*DRAWS)),
                change_ci95_ml=ci[:, m, k].tolist(), below_hosts=below, above_hosts=above,
                outside_hosts=below+above))
            for i, case in enumerate(cases):
                rows.append(dict(
                    case=case["case"], model=model, cutoff=f"{cut:.2f}",
                    native_ml=float(patients[i, m, k]*ML/DRAWS),
                    synthetic_ml=float(host_totals[i, m, k]*ML/(h*DRAWS)),
                    change_ml=float(changes[i, m, k]*ML/(h*DRAWS)),
                    host_min_ml=float(lower[i, m, k]*ML/DRAWS),
                    host_max_ml=float(upper[i, m, k]*ML/DRAWS),
                    host_range_position=str(pos[i]), native_reversal=case["native"],
                    expected_hosts=case["host_counts"]["expected"]))

    report = dict(day=56, method=method, n_lesions=n, n_hosts=h, n_draws=DRAWS, cutoffs=CUTS,
                  endpoints=endpoints, reversal=reversal,
                  bootstrap=dict(unit="lesion", seed=BOOT_SEED, replicates=BOOTSTRAPS,
                                 method="Paired percentile 95% intervals for mean changes. "
                                        "Resample ten lesions with replacement, holding hosts "
                                        "and draws fixed within each lesion."),
                  interpretation="Change is native minus synthetic in mL. Average draws within "
                                 "each placement, then hosts within lesion, then lesions equally. "
                                 "The host range includes both endpoints. Expected means local "
                                 "minus regional is negative at 0.20 and positive at 0.30. "
                                 "Zero at either cutoff is a tie. Placement counts classify "
                                 "individual hosts before averaging across hosts.")
    return report, rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("native", "synthetic", "out"):
        parser.add_argument("--"+name, required=True, type=Path)
    parser.add_argument("--reference", type=Path, help="Verify original digest and all host audits")
    args = parser.parse_args(argv)
    if args.reference:
        verify_reference(args.synthetic, args.reference)
    report, rows = summarize(args.native, args.synthetic)
    if args.reference:
        report["trajectory"] = trajectory(args.native, args.synthetic.parent)
        for last in report["trajectory"][-len(MODELS):]:
            endpoint, = [e for e in report["endpoints"]
                         if e["cutoff"] == .2 and e["model"] == last["model"]]
            _require(all(abs(last[k]-endpoint[k]) < 1e-9
                         for k in ("native_ml", "synthetic_ml", "change_ml")),
                     "Time course disagrees with day 56")
    args.out.mkdir(mode=0o700, parents=True, exist_ok=True)
    for filename in ("paired.csv", "summary.json"):
        target = args.out / filename
        _require(target.resolve() != args.synthetic.resolve(), "Output aliases input")
        with NamedTemporaryFile("w", dir=args.out, delete=False, newline="") as stream:
            tmp = Path(stream.name)
            try:
                if filename.endswith(".csv"):
                    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
                else:
                    json.dump(report, stream, indent=2, allow_nan=False)
                    stream.write("\n")
                stream.close()
                tmp.replace(target)
            finally:
                tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
