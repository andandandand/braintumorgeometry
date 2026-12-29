"""Synthetic, independently counted four-arm summaries. No MRI input needed."""
import csv
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest


@pytest.fixture
def cohort(tmp_path):
    for i in range(1, 11):
        case = tmp_path / f"C{i:02d}"
        case.mkdir()
        labels = np.zeros((20, 20, 20), dtype="u1")
        labels[1:4, 1:5, 1:1+i] = 3
        local = np.tile([5000, 4000, 3000, 1000], (8, 1))
        global_arm = local - 250
        fk = local + 100*i
        regional = local.copy()
        # Both signed differences must be computed within draw, before averaging.
        pair = np.tile((-2, 2) if i <= 5 else (2, -2), (8, 1))
        if i == 1:
            pair[0] = (2, -2)
        if i == 8:
            pair[:] = (2, 2)
        if i == 9:
            pair[:] = (0, 2)
        if i == 10:
            pair[:4] = (-2, 2)  # Exact cancellation across draws.
        regional[:, 1:3] -= pair
        data = dict(labels=labels, spacing=1., days=[0, 7, 14, 28, 56], cutoffs=[.1, .2, .3, .5],
                    last_day_volume_ml=np.stack((fk, local, global_arm), axis=1)*.001,
                    regional_last_day_ml=regional*.001)
        for key, arm in (("ensemble", local), ("randomized", global_arm), ("regional", regional)):
            data[key+"_volumes_ml"] = np.column_stack((np.ones((8, 4)), arm[:, 1]*.001))
        np.savez(case / "comparison.npz", **data)
        (case / "comparison.json").write_text(json.dumps(dict(seed=77, ensemble=8, regional=True)))
    return tmp_path


def test_case_means_and_paired_draws_are_distinct_units(cohort):
    from glioma_twin.cohort_stats import main
    main([str(cohort)])
    result = json.loads((cohort / "cohort.json").read_text())
    assert (result["n_cases"], result["n_draws"], result["day"]) == (10, 8, 56)
    assert result["cutoffs"] == [.1, .2, .3, .5]
    assert result["case_counts"] == dict(expected=5, opposite=2, same=1, tie=2)
    assert result["draw_counts"] == dict(expected=43, opposite=21, same=8, tie=8)
    assert result["counts_by_seed"]["77"] == dict(expected=5, opposite=3, same=1, tie=1)
    assert result["cases"][0]["draw_counts"]["expected"] == 7
    assert result["cases"][0]["delta_ml"] == pytest.approx([0, -.0015, .0015, 0])
    assert result["cases"][9]["reversal"] == "tie"
    assert result["cases"][9]["delta_ml"] == [0, 0, 0, 0]
    assert result["cases"][0]["volume_ml"]["global"] == [4.75, 3.75, 2.75, .75]
    assert result["volume_ml"]["fk"][1]["mean"] == pytest.approx(4.55)
    differences = np.array([-1.5, -2, -2, -2, -2, 2, 2, 2, 0, 0]) / 1000
    stats = result["delta_ml"][1]
    assert stats["mean"] == pytest.approx(differences.mean())
    assert stats["sd"] == pytest.approx(differences.std(ddof=1))
    assert stats["min"] == pytest.approx(-.002) and stats["max"] == pytest.approx(.002)
    # Resampling 80 draws as independent observations would give a much narrower interval.
    assert stats["ci95"][0] < -.0012 and stats["ci95"][1] > .0005
    assert result["delta_ml"][0]["ci95"] == [0., 0.]


def test_private_long_form_csv_and_reproducibility(cohort):
    cmd = [sys.executable, str(Path(__file__).with_name("cohort_stats.py")), str(cohort)]
    subprocess.run(cmd, check=True)
    csv_path, doc = cohort / "cohort.csv", cohort / "cohort.json"
    with csv_path.open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 1280
    assert len({(r["case"], r["seed"], r["model"], r["cutoff"]) for r in rows}) == 1280
    assert {r["model"] for r in rows} == {"fk", "local", "global", "regional"}
    assert {int(r["seed"]) for r in rows} == set(range(77, 85))
    assert any(r["case"] == "C01" and r["model"] == "regional" and r["seed"] == "77"
               and float(r["cutoff"]) == .2 and float(r["volume_ml"]) == 3.998 for r in rows)
    first = doc.read_bytes()
    subprocess.run(cmd, check=True)
    assert doc.read_bytes() == first
    assert all(f.stat().st_mode & 0o777 == 0o600 for f in (csv_path, doc))


@pytest.mark.parametrize("defect", ["missing", "duplicate", "cutoff", "draws", "nan",
                                     "nonmonotone", "inconsistent", "fractional", "fk"])
def test_incomplete_or_corrupt_cases_do_not_produce_summary(cohort, defect):
    from glioma_twin.cohort_stats import main
    target = cohort / "C10" / "comparison.npz"
    with np.load(target) as src:
        data = dict(src)
    if defect == "duplicate":
        data["labels"][:] = 0
        data["labels"][5:8, 6:10, 2:3] = 3  # C01 translated.
    elif defect == "cutoff":
        data["cutoffs"][2] = .31
    elif defect == "draws":
        data["regional_last_day_ml"] = data["regional_last_day_ml"][:-1]
    elif defect == "nan":
        data["last_day_volume_ml"][1, 1, 0] = np.nan
    elif defect == "nonmonotone":
        data["regional_last_day_ml"][3, 3] = 6.
    elif defect == "inconsistent":
        data["ensemble_volumes_ml"][0, -1] += .1
    elif defect == "fractional":
        data["last_day_volume_ml"][5, 1, 3] += .0001
    elif defect == "fk":
        data["last_day_volume_ml"][1, 0, 2] += .001
    if defect == "missing":
        target.rename(target.with_suffix(".missing"))
    else:
        np.savez(target, **data)
    with pytest.raises(ValueError):
        main([str(cohort)])
    assert not (cohort / "cohort.json").exists() and not (cohort / "cohort.csv").exists()


def test_seed_sensitivity_and_intermediate_density_band(cohort):
    from glioma_twin.cohort_stats import summarize
    report, _ = summarize(cohort)
    # First case still matches after deleting any one draw. Last case is
    # a tie across all draws, but changes direction when any draw is removed.
    assert report["cases"][0]["omit_one_seed"]["expected"] == 8
    assert report["cases"][9]["omit_one_seed"] == dict(expected=4, opposite=4, same=0, tie=0)
    assert report["cases"][0]["band_delta_ml"] == pytest.approx(-.003)
    assert report["band_delta_ml"]["mean"] == pytest.approx(
        report["delta_ml"][1]["mean"] - report["delta_ml"][2]["mean"])
    assert report["omit_one_case"]["expected"] == 10


def test_reject_inconsistent_paired_settings(cohort):
    from glioma_twin.cohort_stats import summarize
    f = cohort / "C09" / "comparison.json"
    cfg = json.loads(f.read_text())
    for key in ("seed", "rho", "contrast", "patch_mm", "time_refinement", "shuffle_seed"):
        f.write_text(json.dumps({**cfg, key: 999}))
        with pytest.raises(ValueError, match="settings"):
            summarize(cohort)
