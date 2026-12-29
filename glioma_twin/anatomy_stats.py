"""Summarize private day-56 checks in a balanced brain by lesion experiment.

The unit for a volume comparison is the matched draw. For anatomical effects
it is the mean within a crossing. Resampling keeps the two crossed axes intact.
"""
import argparse
import csv
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


BRAINS = tuple(f"B{i:02d}" for i in range(1, 11))
LESIONS = tuple(f"C{i:02d}" for i in range(1, 11))
ARMS = ("fk", "hybrid", "randomized", "regional")
MODELS = ("fk", "local", "global", "regional")
CUTS = (.10, .20, .30, .50)
DRAWS, BOOTSTRAPS, SHUFFLES = 8, 20_000, 19_999
BOOT_SEED, PERM_SEED = 2027, 2028
ML = .001  # One voxel on the 1 mm isotropic reconstruction grid.


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _read(folder):
    doc = json.loads((folder / "checks.json").read_text())
    cuts = doc["last_day_cutoffs"]
    _require(doc["verified"] is True and doc["draws"] == DRAWS and doc["cutoff"] == .2
             and [row["day"] for row in doc["frames"]] == [0, 7, 14, 28, 56]
             and tuple(row["cutoff"] for row in cuts) == CUTS, "Unexpected audit or schedule")
    volumes = np.array([[row["draw_volumes_ml"][k] for k in ARMS] for row in cuts], float)
    _require(volumes.shape == (4, 4, DRAWS) and 0 <= volumes.min() <= volumes.max() <= 10000
             and (np.diff(volumes, axis=0) <= 0).all() and not np.ptp(volumes[:, 0], axis=1).any(),
             "Invalid volumes")
    for row, values in zip(cuts, volumes):
        for arm, draws in zip(ARMS, values):
            _require(np.isclose(row["volume_ml"][arm], draws[0], atol=1e-9, rtol=0),
                     "First draw mismatch")
            if "ensemble_volume_ml" in row:
                stats = row["ensemble_volume_ml"][arm]
                _require(np.allclose([stats["mean"], stats["std"]], [draws.mean(), draws.std()],
                                     atol=1e-9, rtol=0), "Ensemble mismatch")
    # Exact signs, even when simulated volumes almost cancel across eight draws.
    counts = np.rint(volumes / ML).astype(np.int64)
    _require(np.allclose(volumes/ML, counts, rtol=0, atol=1e-6), "Expected whole voxels")
    sidecar = folder / "comparison.json"
    settings = None
    if sidecar.exists():
        cfg = json.loads(sidecar.read_text())
        _require(type(cfg["seed"]) is int and type(cfg["shuffle_seed"]) is int
                 and cfg["regional"] is True and cfg["ensemble"] == DRAWS
                 and cfg["spacing_mm"] == 1, "Invalid run options")
        settings = tuple(cfg.get(k) for k in ("seed", "shuffle_seed", "rho", "contrast",
                                              "patch_mm", "time_refinement"))
    return counts.transpose(2, 1, 0), settings


def _load(root):
    grid = np.empty((len(BRAINS), len(LESIONS), DRAWS, 4, 4), dtype=np.int64)
    configurations = set()
    files = set()
    for i, brain in enumerate(BRAINS):
        for j, case in enumerate(LESIONS):
            folder = root / brain / case
            try:
                stat = (folder / "checks.json").stat()
                files.add((stat.st_dev, stat.st_ino))
                grid[i, j], settings = _read(folder)
                configurations.add(settings)
            except (OSError, KeyError, TypeError, ValueError, OverflowError, AttributeError):
                raise ValueError(f"{brain}/{case} has missing or inconsistent checks") from None
    _require(len(files) == len(BRAINS)*len(LESIONS), "Duplicate cell files")
    _require(len(configurations) == 1, "Mixed solver settings or incomplete seed metadata")
    return grid, configurations.pop()


def _classify(gaps):
    a, b = gaps[..., 1], gaps[..., 2]
    return np.select([(a == 0) | (b == 0), (a < 0) & (b > 0), (a > 0) & (b < 0)],
                     ["tie", "expected", "opposite"], default="same")


def _tally(categories):
    return {k: int(np.count_nonzero(categories == k)) for k in ("expected", "opposite", "tie", "same")}


def _volumes(arm_means):
    return dict(zip(MODELS, arm_means.tolist()))


def _describe(values):
    """Paired two-way bootstrap, resampling labels along each axis independently."""
    nb, nl, _ = values.shape
    rng = np.random.default_rng(BOOT_SEED)
    b = rng.multinomial(nb, np.full(nb, 1/nb), size=BOOTSTRAPS)
    l = rng.multinomial(nl, np.full(nl, 1/nl), size=BOOTSTRAPS)
    # Each entry receives its brain multiplicity times its lesion multiplicity.
    # Shared random weights preserve all endpoints, matched draws and contrasts.
    w = (b[:, :, None] * l[:, None, :]).reshape(BOOTSTRAPS, nb*nl)
    x = values.reshape(nb*nl, -1)
    # Centering keeps a constant endpoint at exactly zero spread.
    centered = x - x[0]
    intervals = x[0] + np.quantile((w @ centered) / (nb*nl), [.025, .975], axis=0)
    return [dict(mean=float(v[0]+(v-v[0]).mean()), sd=float((v-v[0]).std(ddof=1)),
                 min=float(v.min()), max=float(v.max()), ci95=ci.tolist())
            for v, ci in zip(x.T, intervals.T)]


def _permutation(totals):
    """Upper-tail brain SS test conditional on each lesion's observed cell values."""
    nb, nl, k = totals.shape
    # With grand totals fixed the sum of squared brain totals ranks permutations
    # identically to brain SS. Integer arithmetic includes ties exactly.
    observed = np.sum(totals.sum(axis=1)**2, axis=0)
    exceed = np.zeros(k, dtype=np.int64)
    rng = np.random.default_rng(PERM_SEED)
    for start in range(0, SHUFFLES, 500):
        size = min(500, SHUFFLES-start)
        ids = np.broadcast_to(np.arange(nb)[None, :, None], (size, nb, nl))
        # A separate permutation per lesion. Keep all endpoints and draws together.
        index = rng.permuted(ids, axis=1)
        shuffled = totals[index, np.arange(nl)].sum(axis=2)
        exceed += np.count_nonzero(np.sum(shuffled**2, axis=1) >= observed, axis=0)
    p = (exceed+1) / (SHUFFLES+1)
    order = np.argsort(p)
    holm = np.empty_like(p)
    holm[order] = np.minimum(1, np.maximum.accumulate(p[order]*np.arange(k, 0, -1)))
    return exceed, p, holm


def _effects(gaps):
    """Partition cell-mean SS only. Seed dispersion is a separate diagnostic."""
    nb, nl, nd, _ = gaps.shape
    totals = gaps.sum(axis=2)
    grand = totals.sum(axis=(0, 1))
    # Center before converting to mL so a constant response has exactly zero SS.
    factor = ML / (nb * nl * nd)
    centered = totals * (nb * nl) - grand
    brain = totals.sum(axis=1, keepdims=True)*nb - grand
    lesion = totals.sum(axis=0, keepdims=True)*nl - grand
    residual = centered - brain - lesion

    def ss(x):
        return np.square(x*factor).sum(axis=(0, 1))

    parts = dict(brain=nl*ss(brain), lesion=nb*ss(lesion), interaction_residual=ss(residual))
    total = ss(centered)
    _require(np.allclose(sum(parts.values()), total), "Unbalanced decomposition")
    within = np.sqrt((parts["brain"] + parts["interaction_residual"]) / (nb*nl))
    seed_sd = np.sqrt(gaps.var(axis=2, ddof=1).mean(axis=(0, 1))) * ML
    exceed, p, holm = _permutation(totals)
    result = []
    for i, cutoff in enumerate(CUTS):
        amounts = {name: float(x[i]) for name, x in parts.items()}
        shares = {name: value/float(total[i]) if total[i] else 0. for name, value in amounts.items()}
        result.append(dict(cutoff=cutoff, ss_ml2=dict(**amounts, total=float(total[i])),
                           share=shares, share_defined=bool(total[i]),
                           within_lesion_rms_ml=float(within[i]), within_cell_seed_sd_ml=float(seed_sd[i]),
                           exceedances=int(exceed[i]), p=float(p[i]), p_holm=float(holm[i])))
    return result


def _host_reversal(signs, draws, loo):
    """Distinguish common shifts in reversal counts from lesion-specific patterns."""
    hit = (signs == "expected")
    nb,nl,nd = draws.shape
    _, aligned, _ = _permutation(hit.astype(np.int64)[...,None])
    n = hit.sum(axis=0)
    mixed = (n>0) & (n<nb)
    held = (hit & (loo=="expected").all(axis=2)).any(axis=0)
    absent = (~hit & (loo!="expected").all(axis=2)).any(axis=0)

    # Test whether a lesion's pattern over hosts recurs for different seeds.
    # Under the null, independently relabel the brain rows of each draw's
    # entire matrix. This preserves lesion dependence and row totals in a draw.
    data = (draws=="expected").transpose(2,0,1).astype(np.int32)
    pairs = nd*(nd-1)//2
    total = pairs*nb*nl
    # For r successes among nd seeds, there are r*(nd-r) discordant pairs.
    def agreement(counts):
        return total - (counts*(nd-counts)).sum(axis=(-2,-1))
    observed = int(agreement(data.sum(axis=0)))
    exceed = null_sum = 0
    rng = np.random.default_rng(PERM_SEED+1)
    for start in range(0,SHUFFLES,250):
        batch = min(250, SHUFFLES-start)
        order = rng.permuted(np.broadcast_to(np.arange(nb),(batch,nd,nb)),axis=2)
        sim = agreement(data[np.arange(nd)[:,None],order].sum(axis=1))
        exceed += int((sim >= observed).sum())
        null_sum += int(sim.sum())
    return dict(paired_switch_lesions=int(mixed.sum()),
                deletion_stable_switch_lesions=int((held & absent).sum()),
                stable_switch_cases=[name for name,ok in zip(LESIONS,held & absent) if ok],
                switch_pairs=int((n*(nb-n)).sum()), total_pairs=nl*nb*(nb-1)//2,
                aligned_count_p=float(aligned[0]), agreement=observed/total,
                null_agreement=null_sum/(total*SHUFFLES),
                excess_agreement=(observed-null_sum/SHUFFLES)/total,
                repeatability_p=(exceed+1)/(SHUFFLES+1), repeatability_seed=PERM_SEED+1,
                method="Each unordered brain pair within a lesion is a descriptive comparison. "
                       "The count test independently permutes host labels within each lesion to "
                       "test whether particular brains have consistently higher reversal counts. "
                       "The repeatability test asks whether the binary reversal for a given lesion "
                       "agrees across seed pairs more often with the same host than under "
                       "independent host relabeling per seed, preserving all lesions together. "
                       "These two exploratory permutation diagnostics assume exchangeability "
                       "under their respective nulls. Their p values are unadjusted.")


def _group(arm_means, gaps, robust, axis_name, label):
    totals = gaps.sum(axis=1)
    means = totals * (ML / DRAWS)
    axis = "across_brain" if axis_name == "case" else "across_lesion"
    return {axis_name: label, "volume_ml": _volumes(arm_means.mean(axis=0)),
            "delta_ml": (totals.mean(axis=0)*(ML/DRAWS)).tolist(),
            "cell_counts": _tally(_classify(totals)), "draw_counts": _tally(_classify(gaps)),
            "reversal": str(_classify(totals.sum(axis=0))), "robust_expected": int(robust.sum()),
            axis+"_min_ml": means.min(axis=0).tolist(), axis+"_max_ml": means.max(axis=0).tolist(),
            axis+"_range_ml": np.ptp(means, axis=0).tolist(),
            axis+"_sd_ml": (totals.std(axis=0, ddof=1)*(ML/DRAWS)).tolist()}


def _summary(arms, gaps, robust):
    nb, nl, nd, _ = gaps.shape
    totals = gaps.sum(axis=2)
    signs = _classify(totals)
    means = totals * (ML/nd)
    margins = np.minimum(-means[..., 1], means[..., 2])
    band = (totals[..., 1] - totals[..., 2]) * (ML/nd)
    fields = np.concatenate((arms.reshape(nb, nl, 16), means,
                             np.stack([band, signs == "expected", robust, margins], axis=-1)), axis=-1)
    stats = _describe(fields)
    return dict(n_brains=nb, n_lesions=nl, n_draws=nd, n_cells=nb*nl,
                cell_counts=_tally(signs), draw_counts=_tally(_classify(gaps)),
                robust_expected=int(robust.sum()), brain_counts=_tally(_classify(totals.sum(axis=1))),
                lesion_counts=_tally(_classify(totals.sum(axis=0))),
                reversal=str(_classify(totals.sum(axis=(0, 1)))),
                volume_ml={name: stats[i*4:i*4+4] for i, name in enumerate(MODELS)},
                delta_ml=stats[16:20], band_delta_ml=stats[20], expected_fraction=stats[21],
                robust_fraction=stats[22], margin_ml=stats[23])


def summarize(root):
    counts, settings = _load(Path(root))
    nd = counts.shape[2]
    gaps = counts[..., 1, :] - counts[..., 3, :]  # local CA minus regional
    totals = gaps.sum(axis=2)
    means = totals * (ML/nd)
    arms = counts.mean(axis=2)*ML
    draws, signs = _classify(gaps), _classify(totals)
    omitted = totals[:, :, None, :] - gaps
    loo = _classify(omitted)
    robust = (signs == "expected") & (loo == "expected").all(axis=2)
    margins = np.minimum(-means[..., 1], means[..., 2])
    worst = np.minimum(-omitted[..., 1], omitted[..., 2]).min(axis=2) * (ML/(nd-1))
    band = (totals[..., 1] - totals[..., 2]) * (ML/nd)
    cells, rows = [], []
    for i, brain in enumerate(BRAINS):
        for j, case in enumerate(LESIONS):
            cells.append(dict(brain=brain, case=case, volume_ml=_volumes(arms[i, j]),
                              delta_ml=means[i, j].tolist(), band_delta_ml=float(band[i, j]),
                              margin_ml=float(margins[i, j]), worst_omit_margin_ml=float(worst[i, j]),
                              margins_ml={"0.20": float(-means[i, j, 1]), "0.30": float(means[i, j, 2])},
                              reversal=str(signs[i, j]), draw_counts=_tally(draws[i, j]),
                              omit_one_seed=_tally(loo[i, j]), robust_expected=bool(robust[i, j])))
            for d, draw in enumerate(counts[i, j]):
                for k, cut in enumerate(CUTS):
                    for m, model in enumerate(MODELS):
                        rows.append((brain, case, d+1, settings[0]+d if settings else "",
                                     f"{cut:.2f}", model, f"{draw[m, k]*ML:.3f}", str(draws[i, j, d])))
    brains = [_group(arms[i], gaps[i], robust[i], "brain", name) for i, name in enumerate(BRAINS)]
    lesions = [_group(arms[:, j], gaps[:, j], robust[:, j], "case", name)
               for j, name in enumerate(LESIONS)]
    omitted_draws = [dict(draw=d+1, seed=settings[0]+d if settings else None,
                          cell_counts=_tally(loo[:, :, d]), draw_counts=_tally(draws[:, :, d]),
                          reversal=str(_classify(omitted[:, :, d].sum(axis=(0, 1)))))
                     for d in range(nd)]
    # B01 was already inspected during development. Exclude its anatomy in a
    # separate summary while preserving the ten lesion identities and all draws.
    report = dict(**_summary(arms, gaps, robust), day=56, cutoffs=CUTS,
                  seed=settings[0] if settings else None, shuffle_seed=settings[1] if settings else None,
                  cells=cells, brains=brains, lesions=lesions, omit_by_draw=omitted_draws,
                  effects=_effects(gaps), host_reversal=_host_reversal(signs,draws,loo),
                  new_brains=_summary(arms[1:], gaps[1:], robust[1:]))
    report["new_brains"]["included"] = BRAINS[1:]
    report["bootstrap"] = dict(
        replicates=BOOTSTRAPS, seed=BOOT_SEED,
        method="Resample brain and lesion labels independently with replacement. Take the full "
               "crossing of sampled labels, keeping paired draws fixed. Percentile 95% intervals "
               "describe sensitivity to these selected levels. SD is across cell summaries. "
               "The B02 to B10 sensitivity analysis excludes the reference anatomy and reuses "
               "the same lesions, placements and draws.")
    report["permutation"] = dict(
        shuffles=SHUFFLES, seed=PERM_SEED,
        null="Brain labels are independently exchangeable within each lesion. The test asks whether "
             "the same brains consistently shift the signed gap across lesions.",
        method="Hold each cell's draws and cutoffs together. Upper-tail brain SS p = "
               "(1 + shuffles at least as large as observed) / (1 + shuffles). Holm across four cutoffs.",
        limits="Shared seeds, tissue maps and placement can affect alignment or exchangeability. "
               "This diagnostic cannot isolate anatomy causally or exclude lesion-specific effects.")
    report["interpretation"] = (
        "Local minus regional volumes in mL. Expected means negative at 0.20 then positive at 0.30. "
        "Zero at either cutoff counts as a tie. The smaller of the two directional margins is the "
        "signed margin. Robust cells stay expected after each single draw omission. Band differences "
        "cover [0.20, 0.30). Brain and lesion counts classify means over the other axis. "
        "SS partitions variation across cell means. The interaction remainder includes finite-draw "
        "noise. Within-lesion RMS includes both brain and remainder SS divided by 100 before taking "
        "the square root. Seed SD pools within-cell sample variances separately. FK repeats only "
        "for alignment in the CSV. Draw numbers are one-based. Missing seed metadata leaves seeds blank.")
    return report, rows


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    root = cli.parse_args(argv).root
    summary, rows = summarize(root)
    for name in ("anatomy.csv", "anatomy.json"):
        with NamedTemporaryFile("w", dir=root, delete=False, newline="") as stream:
            tmp = Path(stream.name)
            try:
                if name.endswith(".csv"):
                    writer = csv.writer(stream)
                    writer.writerow(["brain", "case", "draw", "seed", "cutoff", "model",
                                     "volume_ml", "draw_reversal"])
                    writer.writerows(rows)
                else:
                    json.dump(summary, stream, indent=2, allow_nan=False)
                    stream.write("\n")
                stream.close()
                tmp.replace(root / name)
            finally:
                tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
