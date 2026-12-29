"""Hand-calculated two-draw control. No scanner images or simulator code."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest


@pytest.fixture
def control(tmp_path):
    reference, result = tmp_path / "patient-12345.npz", tmp_path / "control.npz"
    c = np.array([[[0, .25, .5, .75], [0, 0, 0, 0]]], np.float32)
    mask = np.array([[[True] * 4, [True, True, False, False]]])
    fk = np.stack([c, c])
    local, shuffled = fk.copy(), fk.copy()
    fk[1].flat[:6] = [.125, .25, .375, .5, .75, 0]
    local[1].flat[:6] = [.25, .5, .625, .375, .125, .25]
    shuffled[1].flat[:6] = [.125, .0625, .25, .5, .75, 0]
    # Six tissue voxels, each 8 microliters. Second draw retains only its volumes.
    data = dict(brain=mask.astype("f"), labels=(c > 0).astype("u1"), mask=mask, c0=c,
                diffusion=mask.astype("f")*.12, spacing=np.float32(2), days=[0, 2],
                fk=fk, hybrid=local, ensemble_volumes_ml=np.array([[.024, .040], [.024, .024]]))
    np.savez(reference, **data)
    data.update(randomized=shuffled, cutoffs=np.array([.1, .2, .3, .5]),
                last_day_volume_ml=np.array([[[5,4,3,2],[6,5,3,2],[4,3,2,2]],
                                             [[5,4,3,2],[4,3,2,1],[5,4,3,2]]])*.008,
                baseline_region_rates=np.tile([.09, .065, .024, .031], (2, 2, 1)),
                randomized_volumes_ml=np.array([[.024, .024], [.024, .032]]),
                daily_rates=np.tile([.10, .10000004, .020, .020, 1.01], (2, 2, 1)),
                daily_counts=np.tile([1, 1, 2, 2, 2], (2, 2, 1)))
    data["daily_rates"][1, 1, -1] = .98
    return reference, result, data


def test_cli_checks_all_pairs_and_keeps_draws_paired(control):
    source, result, data = control
    np.savez(result, **data)
    target = source.parent / "report.json"
    proc = subprocess.run([sys.executable, str(Path(__file__).with_name("check_control.py")),
                           "--reference", str(source), "--input", str(result), "--out", str(target)],
                          capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    assert target.stat().st_mode & 0o077 == 0
    assert "12345" not in proc.stdout + proc.stderr + target.read_text()
    report = json.loads(target.read_text())
    assert report["verified"] and report["matching"]["draw_days"] == 4
    assert report["matching"]["d_scale_range"] == [.98, 1.01]
    assert report["matching"]["max_abs_d_error"] == pytest.approx(4e-8)
    base, last = report["frames"]
    assert all(p["dice"] == 1 for p in base["pairs"].values())
    assert last["day"] == 2
    assert last["volume_ml"] == pytest.approx(dict(fk=.032, hybrid=.040, randomized=.024))
    assert last["integral_ml"] == pytest.approx(dict(fk=.016, hybrid=.017, randomized=.0135))
    assert last["pairs"]["hybrid_minus_randomized"] == pytest.approx(dict(
        volume_ml=.016, integral_ml=.0035, dice=.5, mae=1.9375/6, symmetric_difference_ml=.032))
    assert last["pairs"]["hybrid_minus_fk"]["dice"] == pytest.approx(6/9)
    assert last["pairs"]["randomized_minus_fk"]["volume_ml"] == pytest.approx(-.008)
    assert last["paired_hybrid_minus_randomized_ml"] == pytest.approx(
        dict(mean=.004, std=.012, min=-.008, max=.016))
    arms = last["ensemble_volume_ml"]
    assert arms["hybrid"] == pytest.approx(dict(mean=.032, std=.008))
    assert arms["randomized"] == pytest.approx(dict(mean=.028, std=.004))
    cuts = report["last_day_cutoffs"]
    assert [r["cutoff"] for r in cuts] == [.1, .2, .3, .5]
    assert [r["volume_ml"]["hybrid"] for r in cuts] == pytest.approx([.048, .04, .024, .016])
    assert cuts[-1]["pairs"]["hybrid_minus_randomized"]["dice"] == 0
    assert cuts[1]["paired_hybrid_minus_randomized_ml"]["mean"] == pytest.approx(.004)
    assert cuts[1]["paired_hybrid_minus_randomized_ml"]["negative"] == 1
    assert report["matching"]["baseline_region_mean"]["local_d"] == pytest.approx(.09)


@pytest.mark.parametrize("index", [(0, 0, 0), (0, 1, 2), (1, 2, 1)])
def test_rejects_bad_cutoff_summaries(control, index):
    from glioma_twin.check_control import check

    source, result, data = control
    data["last_day_volume_ml"][index] += .008
    np.savez(result, **data)
    with pytest.raises(ValueError):
        check(source, result)


@pytest.mark.parametrize("problem", [
    "brain", "c0", "diffusion", "mask", "labels", "spacing", "days", "fk", "hybrid",
    "ensemble_volumes_ml", "rates_shape", "nonfinite", "d", "rho", "scale", "counts_shape",
    "patches", "tissue", "identity", "odd", "impossible", "bounds", "leak", "start", "volumes",
    "draw_order", "volume_outside", "day_zero"])
def test_tampering_is_rejected(control, problem):
    from glioma_twin.check_control import check

    source, result, data = control
    if problem in ("brain", "c0", "diffusion", "mask", "labels", "fk", "hybrid",
                   "ensemble_volumes_ml"):
        data[problem].flat[-1] = 1 - data[problem].flat[-1]
    elif problem == "days":
        data["days"][-1] = 3
    elif problem == "spacing":
        data["spacing"] = np.float32(1)
    elif problem in ("rates_shape", "counts_shape"):
        key = "daily_" + problem.split("_")[0]
        data[key] = data[key][:, :-1]
    elif problem in ("nonfinite", "d", "rho", "scale"):
        i, v = {"nonfinite": (0, np.nan), "d": (1, .11), "rho": (3, .02 + 1e-6),
                "scale": (4, 0)}[problem]
        data["daily_rates"][1, 1, i] = v
    elif problem in ("patches", "tissue", "odd", "impossible"):
        i, v = {"patches": (1, 2), "tissue": (3, 3), "odd": (4, 1), "impossible": (4, 4)}[problem]
        data["daily_counts"][1, 1, i] = v
    elif problem == "identity":
        data["daily_counts"][1, :, 4] = 0
    elif problem in ("bounds", "leak", "start"):
        t, j, v = {"bounds": (1, 0, -1), "leak": (1, 7, .001), "start": (0, 0, .1)}[problem]
        data["randomized"][t].flat[j] = v
    elif problem == "volumes":
        data["randomized_volumes_ml"] = np.zeros((2, 1))
    else:
        i, j, v = {"draw_order": (0, 1, .016), "volume_outside": (1, 1, .056),
                   "day_zero": (1, 0, .016)}[problem]
        data["randomized_volumes_ml"][i, j] = v
    np.savez(result, **data)
    with pytest.raises(ValueError):
        check(source, result)
