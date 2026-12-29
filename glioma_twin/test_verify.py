"""Small hand-calculated fixtures independent of the growth implementation."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest


@pytest.fixture
def fixture(tmp_path):
    source, result = tmp_path / "patient-12345.npz", tmp_path / "sim.npz"
    c = np.array([[[0, 0, .25, .5, .75, 0]]], np.float32)
    mask = np.array([[[True, True, True, True, True, False]]])
    case = dict(brain=mask.astype("f"), labels=(c > 0).astype("u1"), mask=mask,
                c0=c, diffusion=mask.astype("f") * .1, spacing=np.float32(2))
    np.savez(source, **case)
    fk = np.repeat(c[None], 5, axis=0)
    ca = fk.copy()
    fk[-1, 0, 0, :3] = [.125, .25, .375]
    ca[-1, 0, 0, :3] = [.0625, .125, .25]
    days = [0, 7, 14, 28, 56]
    draws = np.array([[.024] * 5, [.024] * 4 + [.032]])
    data = dict(case, days=days, fk=fk, hybrid=ca, hybrid_mean=(fk + ca) / 2,
                hybrid_std=(fk - ca) / 2, ensemble_volumes_ml=draws)
    # Each voxel occupies 8 μL. All but the last visit are identical.
    frames = [dict(day=t, fk_volume_ml=.024, hybrid_volume_ml=.024, fk_integral_ml=.012,
                   hybrid_integral_ml=.012, dice=1., mae=0., ensemble_volume_mean_ml=.024,
                   ensemble_volume_std_ml=0.) for t in days]
    frames[-1].update(fk_volume_ml=.032, fk_integral_ml=.016, hybrid_integral_ml=.0135,
                      dice=6/7, mae=.0625, ensemble_volume_mean_ml=.028,
                      ensemble_volume_std_ml=.004)
    info = dict(cutoff=.2, spacing_mm=2., ensemble=2, frames=frames, note="patient-12345")
    return source, result, data, info


def test_private_report_has_independent_day56_cutoffs(fixture):
    source, result, data, info = fixture
    np.savez(result, **data)
    result.with_suffix(".json").write_text(json.dumps(info))
    out = source.parent / "audit.json"
    proc = subprocess.run([sys.executable, str(Path(__file__).with_name("verify.py")),
                           "--case", str(source), "--run", str(result), "--out", str(out)],
                          text=True, capture_output=True)
    assert proc.returncode == 0, proc.stderr
    assert "12345" not in proc.stdout + proc.stderr + out.read_text()
    assert out.stat().st_mode & 0o077 == 0
    report = json.loads(out.read_text())
    assert report["verified"] and report["leakage_voxels"] == 0
    rows = report["day56_cutoffs"]
    assert [r["cutoff"] for r in rows] == [.1, .2, .3, .5]
    assert [r["fk_volume_ml"] for r in rows] == pytest.approx([.040, .032, .024, .016])
    assert [r["hybrid_volume_ml"] for r in rows] == pytest.approx([.032, .024, .016, .016])
    assert rows[-1]["dice"] == 1.


@pytest.mark.parametrize("problem", ["brain", "c0", "outside", "nan", "bounds", "days",
                                    "volume", "integral", "mae", "dice", "std", "draws"])
def test_corrupt_run_is_rejected(fixture, problem):
    from glioma_twin.verify import verify

    source, result, data, info = fixture
    if problem == "brain":
        data["brain"][0, 0, 0] = .5
    elif problem == "c0":
        data["hybrid"][0, 0, 0, 1:3] = [.25, 0]
    elif problem == "outside":
        data["hybrid_mean"][-1, 0, 0, -1] = .01
    elif problem == "nan":
        data["hybrid_std"][2, 0, 0, 2] = np.nan
    elif problem == "bounds":
        data["hybrid_mean"][1, 0, 0, 2] = 1.1
    elif problem == "days":
        data["days"][1] = 8
    elif problem == "draws":
        data["ensemble_volumes_ml"][:, -1] = [.032, .024]
    else:
        key = dict(volume="fk_volume_ml", integral="hybrid_integral_ml", mae="mae",
                   dice="dice", std="ensemble_volume_std_ml")[problem]
        info["frames"][2][key] += .001
    np.savez(result, **data)
    result.with_suffix(".json").write_text(json.dumps(info))
    with pytest.raises(ValueError):
        verify(source, result)
