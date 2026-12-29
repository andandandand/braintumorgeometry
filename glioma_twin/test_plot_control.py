"""Synthetic controls with a deliberately unrepresentative first draw."""
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image
import pytest


def _case():
    c0 = np.zeros((5, 25, 30), dtype="f")
    c0[3, 10:12, 12:14] = .2
    fk = np.repeat(c0[None], 5, axis=0)
    fk[-1, 3, 12, 12:14] = .6
    hybrid, control = fk.copy(), fk.copy()
    hybrid[-1, 3, 10, 15] = .8
    control[-1, 3, 10, 18] = .4
    # The largest follow-up slice is deliberately not the displayed baseline slice.
    hybrid[-1, 1, 8:11, 5:8] = .5
    draws = np.full((8, 5), .032)
    randomized = draws.copy()
    draws[:, -1] = [.128] + [.064] * 7
    randomized[:, -1] = [.056] + [.072] * 7
    return dict(c0=c0, brain=np.ones_like(c0)*.5, spacing=2., days=[0, 7, 14, 28, 56],
                fk=fk, hybrid=hybrid, randomized=control, ensemble_volumes_ml=draws,
                randomized_volumes_ml=randomized)


def test_plot_uses_3d_volumes_but_baseline_slice_and_signed_first_pair(tmp_path):
    from glioma_twin.plot_control import summarize
    source = tmp_path / "source.npz"
    np.savez(source, **_case())
    stats = summarize(source)
    np.testing.assert_allclose(stats["fk_ml"], [.032, .032, .032, .032, .048])
    assert stats["hybrid_ml"][-1] == pytest.approx(.072)
    assert stats["randomized_ml"][-1] == pytest.approx(.070)
    np.testing.assert_allclose(stats["paired_ml"][:, -1], [.072] + [-.008] * 7)
    assert stats["z"] == 3
    assert stats["delta"][10, 15] == pytest.approx(.8)
    assert stats["delta"][10, 18] == pytest.approx(-.4)


def test_plot_cli_outputs_private_png_with_all_text_inside(tmp_path):
    source = tmp_path / "source.npz"
    target = tmp_path / "private" / "plot.png"
    np.savez(source, **_case())
    result = subprocess.run([sys.executable, str(Path(__file__).with_name("plot_control.py")),
                             "--input", str(source), "--out", str(target)],
                            text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    assert target.stat().st_mode & 0o777 == 0o600
    with Image.open(target) as img:
        assert img.format == "PNG" and img.size == (1920, 1080)
        pixels = np.asarray(img.convert("RGB"))
    assert pixels.std() > 15
    for edge in (pixels[:8], pixels[-8:], pixels[:, :8], pixels[:, -8:]):
        assert np.all(edge == pixels[0, 0])


@pytest.mark.parametrize("defect", ["unpaired", "nonfinite", "wrong_day", "wrong_draw"])
def test_refuse_misleading_comparisons(tmp_path, defect):
    from glioma_twin.plot_control import summarize
    case = _case()
    if defect == "unpaired":
        case["randomized_volumes_ml"] = case["randomized_volumes_ml"][:-1]
    if defect == "nonfinite":
        case["ensemble_volumes_ml"][1, -1] = np.nan
    if defect == "wrong_day":
        case["days"][-1] = 55
    if defect == "wrong_draw":
        case["randomized_volumes_ml"] = case["randomized_volumes_ml"][::-1]
    source = tmp_path / "bad.npz"
    np.savez(source, **case)
    with pytest.raises(ValueError):
        summarize(source)
