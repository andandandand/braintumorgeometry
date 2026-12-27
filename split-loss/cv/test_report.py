"""Synthetic out-of-fold predictions only."""
import json

import numpy as np
import pytest

from cv.data import folds
from cv.report import build_report, summarize


@pytest.fixture
def scores(tmp_path):
    for fold, (_, held_out) in enumerate(folds(), 1):
        for arm, shift in (("base", 0), ("global", -0.02), ("aligned", 0), ("split", 0.01)):
            path = tmp_path / f"f{fold}_{arm}"
            path.mkdir()
            rows = [
                dict(index=i, dice=.70 + i/100 + shift, surface_dice_2mm=.65 + shift,
                     hd95_mm=12 + i - 100*shift, assd_mm=3 - shift,
                     volume_error_pct=25 - 10*shift, empty=0, private_note="NEVER_EXPORT")
                for i in held_out
            ]
            (path / "scores.json").write_text(json.dumps(rows[::-1] if arm == "split" else rows))
    return tmp_path


def miss(row):
    row.update(dice=0., surface_dice_2mm=0., hd95_mm=None, assd_mm=None,
               volume_error_pct=100., empty=1)


def test_paired_aggregation_and_artifacts(scores):
    build_report(scores)
    dest = scores / "report"
    assert {p.name for p in dest.iterdir()} == {"summary.json", "paired.png"}
    assert (dest / "paired.png").read_bytes().startswith(b"\x89PNG")
    raw = (dest / "summary.json").read_text()
    assert not any(token in raw for token in ("index", "private_note", "NEVER_EXPORT"))
    s = json.loads(raw)
    assert s == summarize(scores)
    assert s["cases"] == 20 and s["folds"] == 5
    assert "conditional" in s["bootstrap"]["description"]
    base = s["arms"]["base"]["dice"]
    assert base["mean"] == pytest.approx(.795)
    assert base["sd"] == pytest.approx(np.arange(20).std(ddof=1)/100)
    assert base["fold_means"] == pytest.approx([.7 + np.mean(h)/100 for _, h in folds()])
    paired = s["vs_base"]["split"]
    assert paired["dice"]["ci95"] == pytest.approx([.01, .01])
    assert paired["dice"]["wins"] == paired["hd95_mm"]["wins"] == 20
    assert paired["hd95_mm"]["mean"] == pytest.approx(-1)
    assert s["vs_base"]["aligned"]["dice"]["ties"] == 20
    assert s["vs_base"]["global"]["assd_mm"]["losses"] == 20
    assert s["split_minus"]["aligned"]["dice"]["mean"] == pytest.approx(.01)
    assert s["split_minus"]["global"]["hd95_mm"]["mean"] == pytest.approx(-3.)
    assert s["split_minus"]["global"]["hd95_mm"]["wins"] == 20


def test_distance_denominators_and_suppressed_singletons(scores):
    for arm in ("base", "split", "aligned"):
        for j in range(1, 6):
            path = scores / f"f{j}_{arm}" / "scores.json"
            rows = json.loads(path.read_text())
            if arm == "aligned":
                for row in rows:
                    miss(row)
            elif j == 1:
                # The two arms have reversed row orders and disjoint misses.
                for row in rows[:2 if arm == "base" else 1]:
                    miss(row)
            path.write_text(json.dumps(rows))
    build_report(scores)
    s = json.loads((scores / "report/summary.json").read_text())
    assert s["empty_predictions"] == {"base": 2, "global": 0, "aligned": 20, "split": 1}
    pair = s["vs_base"]["split"]["hd95_mm"]
    assert pair["missing"] == 3 and pair["n"] == pair["wins"] == 17
    assert pair["fold_n"] == [1, 4, 4, 4, 4]
    assert pair["fold_means"] == [None, -1, -1, -1, -1]
    assert s["vs_base"]["split"]["dice"]["n"] == 20
    absent = s["vs_base"]["aligned"]["assd_mm"]
    assert absent["n"] == 0 and absent["mean"] is None and absent["ci95"] is None


@pytest.mark.parametrize("error", ["duplicate", "omitted", "wrong_fold", "nonfinite", "null", "empty"])
def test_invalid_scores_cannot_generate_a_report(scores, error):
    path = scores / "f2_global/scores.json"
    rows = json.loads(path.read_text())
    if error == "duplicate":
        rows[0] = rows[1]
    elif error == "omitted":
        rows.pop()
    elif error == "wrong_fold":
        rows[0]["index"] = folds()[0][1][0]
    elif error == "nonfinite":
        rows[0]["dice"] = float("nan")
    elif error == "null":
        rows[0]["hd95_mm"] = None
    else:
        rows[0]["empty"] = 1
    path.write_text(json.dumps(rows))
    with pytest.raises(ValueError, match="f2_global"):
        build_report(scores)
    assert not (scores / "report").exists()
