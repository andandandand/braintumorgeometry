"""Aggregate chart checks with synthetic summary statistics."""
import pytest

from shape_study import figure


def test_gain_keeps_overlap_and_reverses_both_distance_endpoints():
    stats = {"mean": -.03, "ci95": [-.08, .01], "n": 17}
    assert figure.gain(stats, "dice") == (-.03, -.08, .01)
    assert figure.gain(stats, "hd95_mm") == (.03, -.01, .08)
    assert figure.gain(stats, "local_error") == (.03, -.01, .08)
    assert figure.gain(stats, "rough_error") == (.03, -.01, .08)


def test_absent_pairs_have_no_estimate_and_bad_intervals_fail():
    assert figure.gain({"mean": None, "ci95": None, "n": 1}, "dice") is None
    for interval in ([.2, -.2], [float("nan"), .1]):
        with pytest.raises(ValueError):
            figure.gain({"mean": 0., "ci95": interval, "n": 20}, "dice")


def test_only_allowed_statistics_reach_the_chart(tmp_path):
    keys = ("dice", "surface_dice_2mm", "hd95_mm", "local_error",
            "rough_error", "detached_fp_ml")
    summary = {"n": 20, "folds": 5, "arms": {}, "notes": "private-tag"}
    for arm in ("split", "curvature", "roughness"):
        summary["arms"][arm] = {k: {"mean": .5} for k in keys}
        if arm != "split":
            summary[arm + "_minus_split"] = {
                k: {"n": 20, "mean": .01, "ci95": [-.03, .04],
                    "fold_means": ["private-tag"]} for k in keys
            }
    summary["curvature_minus_split"]["hd95_mm"] = {"n": 1, "mean": None, "ci95": None}
    summary["arms"]["curvature"]["hd95_mm"]["mean"] = None
    fig = figure.draw(summary)
    labels = [t.get_text() for t in fig.texts]
    assert all("private-tag" not in label for label in labels)
    assert "1" in labels and "20" in labels and "—" in labels
    out = tmp_path / "figure.png"
    fig.savefig(out)
    assert out.read_bytes().startswith(b"\x89PNG")
