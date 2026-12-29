"""Small synthetic four-arm audit with independent hand-counted contours."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest


@pytest.fixture
def control(tmp_path):
    reference, result = tmp_path / "source-12345.npz", tmp_path / "new.npz"
    # Seven tissue voxels, each 8 microliters. Exact bin edges exercise >=.
    c0 = np.array([[[0, .019, .02, .10], [.20, .39, .50, 0]]], dtype="f")
    ids = np.array([[[1, 2, 3, 4], [5, 6, 7, 0]]], dtype="i")
    mask = ids > 0
    d = np.array([[[.03, .075, .03, .075], [.03, .075, .03, 0]]], dtype="f")

    def trajectory(last):
        a = np.repeat(c0[None], 5, axis=0)
        a[-1].flat[:6] = last
        a[-1].flat[6] = 0
        return a

    fk = trajectory([.125, .25, .375, .5, .75, 0])
    local = trajectory([.25, .5, .625, .375, .125, .25])
    shuffled = trajectory([.125, .0625, .25, .5, .75, 0])
    regional = trajectory([0, .3125, .375, .5, .75, 0])
    final = np.tile([[[5, 4, 3, 2], [6, 5, 3, 2], [4, 3, 2, 2]],
                     [[5, 4, 3, 2], [4, 3, 2, 1], [5, 4, 3, 2]]], (4, 1, 1)) * .008
    last = np.tile([[4, 4, 4, 2], [5, 5, 3, 1]], (4, 1)) * .008

    def volumes(end):
        return np.column_stack([np.full((8, 4), .024), end])

    # The migrating voxel moves from stratum 6 to 1. The global control
    # compensates with one D multiplier. Regional factors undo the local changes.
    ld = np.array([.015, .0375, .015, .0375, .015, .1125, .015, 0])
    raw = np.array([.045, .0375, .015, .0375, .015, .0375, .015, 0])
    scale = ld.sum() / raw.sum()
    lr = np.array([.03, .03, .03, .03, .03, .01, .03, 0])
    gr = np.array([.01, .03, .03, .03, .03, .03, .03, 0])
    rates = np.column_stack([ld, raw * scale, ld, lr, gr, lr])
    global_rates = [ld.sum()/7, ld.sum()/7, lr.sum()/7, lr.sum()/7, scale]
    data = dict(brain=mask.astype("f"), labels=(c0 >= .20).astype("u1"), mask=mask, c0=c0,
                diffusion=d, spacing=np.float32(2), days=np.array([0, 7, 14, 28, 56]),
                fk=fk, hybrid=local, randomized=shuffled,
                hybrid_mean=local.copy(), hybrid_std=np.zeros_like(local),
                ensemble_volumes_ml=volumes(final[:, 1, 1]),
                randomized_volumes_ml=volumes(final[:, 2, 1]),
                daily_rates=np.tile(global_rates, (8, 56, 1)),
                daily_counts=np.tile([1, 1, 1, 1, 2], (8, 56, 1)),
                baseline_region_rates=np.tile(rates[4:7].mean(0)[[0, 1, 3, 4]], (8, 56, 1)),
                cutoffs=np.array([.1, .2, .3, .5]), last_day_volume_ml=final)
    np.savez(reference, **data)
    factors = np.ones((8, 56, 8, 2))
    factors[:, :, 0] = [1/3, 3]
    factors[:, :, 5] = [3, 1/3]
    data.update(regional=regional, regional_volumes_ml=volumes(last[:, 1]),
                regional_last_day_ml=last, region_ids=ids,
                region_rates=np.tile(rates, (8, 56, 1, 1)), region_factors=factors,
                region_changed=np.tile([1, 0, 0, 0, 0, 1, 0, 0], (8, 56, 1)))
    return reference, result, data


def test_private_four_arm_report(control):
    source, result, data = control
    np.savez(result, **data)
    target = source.parent / "checks.json"
    proc = subprocess.run([sys.executable, str(Path(__file__).with_name("check_regional.py")),
                           "--reference", str(source), "--input", str(result), "--out", str(target)],
                          capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    assert target.stat().st_mode & 0o077 == 0
    assert "source-12345" not in proc.stdout + proc.stderr + target.read_text()
    report = json.loads(target.read_text())
    assert report["verified"] and report["draws"] == 8
    audit = report["matching"]
    assert audit["region_voxels"] == [1, 1, 1, 1, 1, 1, 1, 0]
    assert audit["lesion_changed_fraction"] == pytest.approx(1/3)
    assert audit["max_abs_d_error"] == audit["max_abs_rho_error"] == 0
    assert len(report["frames"]) == 5
    first, last = report["frames"][0], report["frames"][-1]
    assert all(p["dice"] == 1 for p in first["pairs"].values())
    assert last["volume_ml"] == pytest.approx(dict(fk=.032, hybrid=.040, randomized=.024, regional=.032))
    assert last["integral_ml"]["regional"] == pytest.approx(.0155)
    assert len(last["pairs"]) == 6
    assert last["pairs"]["hybrid_minus_regional"] == pytest.approx(dict(
        volume_ml=.008, integral_ml=.0015, dice=6/9, mae=1.6875/7, symmetric_difference_ml=.024))
    assert last["pairs"]["regional_minus_fk"]["dice"] == 1
    assert last["ensemble_volume_ml"]["regional"] == pytest.approx(dict(mean=.036, std=.004))
    assert last["paired_hybrid_minus_randomized_ml"]["mean"] == pytest.approx(.004)
    assert last["paired_hybrid_minus_regional_ml"] == pytest.approx(
        dict(mean=-.004, std=.012, min=-.016, max=.008, negative=4))
    cuts = report["last_day_cutoffs"]
    assert [r["cutoff"] for r in cuts] == [.1, .2, .3, .5]
    assert [r["volume_ml"]["regional"] for r in cuts] == pytest.approx([.032, .032, .032, .016])
    assert cuts[2]["paired_hybrid_minus_regional_ml"]["mean"] == pytest.approx(-.008)


@pytest.mark.parametrize("problem", [
    "hybrid_std", "last_day_volume_ml", "randomized", "baseline_region_rates", "field_nan",
    "leak", "start", "wrong_id", "id_outside", "changed_outside", "regional_d", "regional_rho",
    "global_d", "raw_factor", "bad_factor", "empty_factor", "empty_rate", "no_lesion_shuffle",
    "rate_shape", "volume_shape", "cutoff_mismatch", "volume_mismatch",
    "draw_order", "initial_volume", "negative", "nonmonotone", "missing"])
def test_tampering_is_rejected(control, problem):
    from glioma_twin.check_regional import check

    source, result, data = control
    if problem in ("hybrid_std", "last_day_volume_ml", "randomized", "baseline_region_rates"):
        data[problem].flat[-1] += .001
    elif problem in ("field_nan", "leak", "start"):
        t, j, v = {"field_nan": (2, 2, np.nan), "leak": (4, 7, .001), "start": (0, 0, .1)}[problem]
        data["regional"][t].flat[j] = v
    elif problem in ("wrong_id", "id_outside"):
        data["region_ids"].flat[7 if problem == "id_outside" else 4] = 3
    elif problem == "changed_outside":
        data["region_changed"][0, 0, 7] = 1
    elif problem in ("regional_d", "regional_rho", "global_d", "empty_rate"):
        column = {"regional_d": 2, "regional_rho": 5, "global_d": 1, "empty_rate": 3}[problem]
        data["region_rates"][2, 3, 7 if problem == "empty_rate" else 5, column] += .0001
    elif problem in ("raw_factor", "bad_factor", "empty_factor"):
        data["region_factors"][0, 2, 7 if problem == "empty_factor" else 0, 1] = (
            np.nan if problem == "bad_factor" else .45)
    elif problem == "no_lesion_shuffle":
        data["region_changed"][1, :, 5] = 0
        data["region_changed"][1, :, 2] = 1
    elif problem == "rate_shape":
        data["region_rates"] = data["region_rates"][:, :-1]
    elif problem == "volume_shape":
        data["regional_last_day_ml"] = data["regional_last_day_ml"][:-1]
    elif problem == "volume_mismatch":
        data["regional_volumes_ml"][1, -1] = .024
    elif problem == "draw_order":
        data["regional_volumes_ml"][0, 2] = .032
    elif problem == "initial_volume":
        data["regional_volumes_ml"][4, 0] = .016
    elif problem == "missing":
        del data["regional"]
    else:
        i, j, v = {"negative": (1, 3, -.01), "nonmonotone": (1, 3, .040),
                   "cutoff_mismatch": (0, 3, .008)}[problem]
        data["regional_last_day_ml"][i, j] = v
    np.savez(result, **data)
    with pytest.raises(ValueError):
        check(source, result)
