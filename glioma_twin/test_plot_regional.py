"""Synthetic four-arm fixtures with opposite signs in the two paired contrasts."""
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image
import pytest

from glioma_twin.test_plot_control import _case


def _four_arms():
    case = _case()
    regional = case["fk"].copy()
    regional[-1, 3, 10, 15] = .3
    regional[-1, 3, 11, 17] = .7
    draws = case["ensemble_volumes_ml"].copy()
    draws[:, -1] = [.064] + [.080] * 7
    return dict(case, regional=regional, regional_volumes_ml=draws)


def test_paired_contrasts_and_signed_regional_map_use_correct_draw(tmp_path):
    from glioma_twin.plot_regional import summarize
    source = tmp_path / "four.npz"
    np.savez(source, **_four_arms())
    stats = summarize(source)
    np.testing.assert_allclose([stats[k][-1] for k in
                                ("fk_ml", "hybrid_ml", "randomized_ml", "regional_ml")],
                               [.048, .072, .070, .078])
    np.testing.assert_allclose(stats["paired_ml"][:, -1], [.072] + [-.008] * 7)
    np.testing.assert_allclose(stats["paired_regional_ml"][:, -1], [.064] + [-.016] * 7)
    assert stats["z"] == 3
    assert stats["delta"][10, 15] == pytest.approx(.5)
    assert stats["delta"][11, 17] == pytest.approx(-.7)
    assert stats["delta"][10, 18] == 0  # Global shuffle differs here.


def test_private_png_and_all_four_curves(tmp_path):
    from glioma_twin.plot_regional import figure, summarize
    source = tmp_path / "four.npz"
    out = tmp_path / "output" / "plot.png"
    np.savez(source, **_four_arms())
    fig = figure(summarize(source))
    fig.canvas.draw()
    np.testing.assert_allclose([line.get_ydata()[-1] for line in fig.axes[0].lines],
                               [.048, .072, .070, .078])
    boxes = [text.get_window_extent(fig.canvas.get_renderer()) for text in fig.texts]
    for i, box in enumerate(boxes):
        assert fig.bbox.contains(box.x0, box.y0) and fig.bbox.contains(box.x1, box.y1)
        assert not any(box.overlaps(other) for other in boxes[:i])
    subprocess.run([sys.executable, str(Path(__file__).with_name("plot_regional.py")),
                    "--input", str(source), "--out", str(out)], check=True)
    assert out.stat().st_mode & 0o777 == 0o600
    with Image.open(out) as img:
        assert img.format == "PNG" and img.size == (1920, 1080)
        pixels = np.asarray(img.convert("RGB"))
    assert pixels.std() > 15
    for edge in (pixels[:8], pixels[-8:], pixels[:, :8], pixels[:, -8:]):
        assert np.all(edge == pixels[0, 0])


@pytest.mark.parametrize("defect", ["unpaired", "bad_draw", "nonfinite", "wrong_grid", "baseline"])
def test_refuse_invalid_regional_comparison(tmp_path, defect):
    from glioma_twin.plot_regional import summarize
    case = _four_arms()
    if defect == "unpaired":
        case["regional_volumes_ml"] = case["regional_volumes_ml"][:-1]
    elif defect == "bad_draw":
        case["regional_volumes_ml"] = case["regional_volumes_ml"][::-1]
    elif defect == "nonfinite":
        case["regional_volumes_ml"][4, 1] = np.nan
    elif defect == "wrong_grid":
        case["regional"] = case["regional"][:, :-1]
    else:
        case["regional"][0, 0, 0, 0] = .05
    source = tmp_path / "invalid.npz"
    np.savez(source, **case)
    with pytest.raises(ValueError):
        summarize(source)
