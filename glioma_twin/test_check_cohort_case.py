"""Per-case verification using the hand-counted four-arm synthetic fixture."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from glioma_twin.test_check_regional import control  # Shared synthetic pytest fixture.


@pytest.fixture
def case(control):
    source, result, data = control
    # Retain only the starting case. No previous simulation can be consulted.
    np.savez(source, **{k: data[k] for k in ("brain", "mask", "labels", "c0", "spacing", "diffusion")})
    data["regional_subcycles"] = np.ones((8, 56), dtype=np.int64)
    data["regional_subcycles"][3, 5] = 2
    return source, result, data


def test_independent_case_report_and_paired_draws(case):
    source, result, data = case
    np.savez(result, **data)
    target = source.parent / "checks.json"
    proc = subprocess.run([sys.executable, str(Path(__file__).with_name("check_cohort_case.py")),
                           str(source), str(result), str(target)], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    assert target.stat().st_mode & 0o077 == 0
    assert "source-12345" not in proc.stdout + proc.stderr + target.read_text()
    report = json.loads(target.read_text())
    assert report["verified"] and report["draws"] == 8
    assert report["matching"]["global_shuffle"]["draw_days"] == 448
    assert report["matching"]["lesion_changed_fraction"] == pytest.approx(1/3)
    assert report["matching"]["subcycled_draw_days"] == 1
    assert [row["day"] for row in report["frames"]] == [0, 7, 14, 28, 56]
    last = report["frames"][-1]
    assert len(last["pairs"]) == 6 and last["volume_ml"]["hybrid"] == .040
    assert last["paired_hybrid_minus_regional_ml"]["mean"] == pytest.approx(-.004)
    cuts = report["last_day_cutoffs"]
    assert [row["cutoff"] for row in cuts] == [.1, .2, .3, .5]
    assert cuts[1]["draw_volumes_ml"]["hybrid"] == pytest.approx([.040, .024]*4)
    assert cuts[1]["draw_volumes_ml"]["regional"] == pytest.approx([.032, .040]*4)
    assert cuts[3]["draw_volumes_ml"]["randomized"] == pytest.approx([.016]*8)


@pytest.mark.parametrize("defect", [
    "brain", "labels", "spacing", "c0", "diffusion", "mask", "days", "fk", "hybrid", "regional",
    "randomized", "hybrid_std", "hybrid_mean", "daily_rates", "daily_counts", "baseline_region_rates",
    "region_factors", "region_rates", "region_changed", "region_ids", "regional_subcycles",
    "last_day_volume_ml", "regional_last_day_ml", "randomized_volumes_ml", "regional_volumes_ml",
    "ensemble_volumes_ml", "cutoffs", "missing", "sidecar"])
def test_case_audit_rejects_mismatch_or_corruption(case, defect):
    from glioma_twin.check_cohort_case import check

    source, result, data = case
    if defect == "missing":
        del data["fk"]
    elif defect == "sidecar":
        result.with_suffix(".json").write_text(json.dumps({"ensemble": 42, "frames": []}))
    elif defect in ("brain", "labels", "mask", "c0", "diffusion"):
        data[defect].flat[0] = 1 - int(data[defect].flat[0])
    elif defect == "spacing":
        data["spacing"] = np.float32(1)
    elif defect in ("fk", "hybrid", "regional", "randomized", "hybrid_mean", "hybrid_std"):
        data[defect][1].flat[-1] = .01
    elif defect in ("days", "cutoffs"):
        data[defect][2] = 0
    elif defect in ("last_day_volume_ml", "regional_last_day_ml"):
        data[defect].flat[0] += .008
    elif defect.endswith("_volumes_ml"):
        data[defect][0, 1] = .008
    elif defect == "regional_subcycles":
        data[defect][0, 0] = 0
    elif defect == "region_changed":
        data[defect][2, :, :] = 0
    else:
        data[defect].flat[0] += 1
    np.savez(result, **data)
    with pytest.raises(ValueError):
        check(source, result)
