"""Tests for the public split versus combined comparison with invented inputs."""
import pytest


@pytest.fixture
def summary():
    keys = ("dice", "surface_dice_2mm", "hd95_mm", "local_error",
            "curvature_error", "rough_error", "detached_fp_ml")
    s = {"n": 20, "folds": 5, "arms": {}, "notes": "private-tag"}
    for arm, value in (("split", .4001), ("combined", .4101)):
        s["arms"][arm] = {k: {"mean": value} for k in keys}
    s["combined_minus_split"] = {
        k: {"n": 20, "wins": 11, "mean": .01, "ci95": [-.01, .04],
            "fold_means": ["private-tag"]} for k in keys
    }
    return s


def test_sign_units_and_reversal_of_paired_interval(summary):
    from combined.figure import draw
    summary["combined_minus_split"]["curvature_error"].update(
        mean=-.000015, ci95=[-.000032, .000004])
    fig = draw(summary)
    labels = [t.get_text() for t in fig.texts]
    # Overlap rises by .01, but an increase in HD95 is harmful.
    assert "+0.0100" in labels and "[−0.0100, +0.0400]" in labels
    assert "−0.01" in labels and "[−0.04, +0.01]" in labels
    assert "+0.000015" in labels and "[−0.000004, +0.000032]" in labels
    assert "0.4001" in labels and "0.4101" in labels
    assert labels.count("11 / 20") == 7
    assert not any("private-tag" in t for t in labels)


def test_missing_pairs_use_valid_denominator_and_no_false_zero(summary, tmp_path):
    from combined.figure import draw
    summary["combined_minus_split"]["local_error"].update(n=17, wins=12)
    summary["combined_minus_split"]["hd95_mm"].update(n=1, wins=0, mean=None, ci95=None)
    summary["arms"]["combined"]["hd95_mm"]["mean"] = None
    fig = draw(summary)
    labels = [t.get_text() for t in fig.texts]
    assert "12 / 17" in labels and "0 / 1" in labels
    assert labels.count("—") == 2
    output = tmp_path / "combined.png"
    fig.savefig(output)
    assert output.read_bytes().startswith(b"\x89PNG")


def test_inconsistent_win_count_cannot_be_published(summary):
    from combined.figure import draw
    summary["combined_minus_split"]["local_error"].update(wins=19, n=18)
    with pytest.raises(ValueError):
        draw(summary)
