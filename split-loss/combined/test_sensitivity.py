"""Invented paired scores for the weak versus balanced comparison."""
import json

import numpy as np
import pytest

from combined.evaluate import METRICS, UNDEFINED_IF_EMPTY, summarize
from cv.data import folds


def _rows(weak):
    rows = []
    for k, (_, hold) in enumerate(folds(), 1):
        for i in hold:
            for arm in ("combined", "split"):
                row = dict.fromkeys(METRICS, 0.)
                row.update(fold=k, arm=arm, index=i, empty=0, extra="PRIVATE")
                # Per-fold signed changes in 1/32 units are -2, -1, 0, 1, 2.
                delta = k - 3 - int(not weak) if arm == "combined" else 0
                row["dice"] = (i + 6 + delta) / 32
                row["local_error"] = (i + 6 + delta) / 32
                row["hd95_mm"] = 10 + k + delta
                rows.append(row)
    np.random.default_rng(42 if weak else 99).shuffle(rows)
    return rows


def _save(folder, rows):
    folder.mkdir(exist_ok=True)
    metadata = {"curvature_fraction": .25} if folder.name == "weak" else {}
    (folder / "config.json").write_text(json.dumps(metadata))
    (folder / "paired.json").write_text(json.dumps(rows, allow_nan=False))
    (folder / "summary.json").write_text(json.dumps(summarize(rows), allow_nan=False))


def test_signed_changes_omission_range_and_matched_prior(tmp_path):
    from combined.sensitivity import run

    root, prior = tmp_path / "weak", tmp_path / "balanced"
    _save(root, _rows(True))
    _save(prior, _rows(False))
    result = run(root, prior)
    assert result == json.loads((root / "sensitivity.json").read_text())
    assert result["n"] == 20
    assert set(result["weak_minus_split"]) == set(result["weak_minus_balanced"]) == {
        "dice", "surface_dice_2mm", "local_error", "rough_error", "hd95_mm",
        "curvature_error", "detached_fp_ml"}
    dice = result["weak_minus_split"]["dice"]
    assert dice["leave_one_fold_out_range"] == [-.5/32, .5/32]
    assert dice["wins"] == dice["losses"] == 8 and dice["ties"] == 4
    assert dice["mean_among_wins"] == 1.5/32
    assert dice["mean_among_losses"] == -1.5/32
    assert result["weak_minus_split"]["local_error"]["mean_among_wins"] == -1.5/32
    assert result["weak_minus_split"]["rough_error"]["mean_among_wins"] is None
    balanced = result["weak_minus_balanced"]
    assert balanced["dice"]["mean"] == 1/32 and balanced["dice"]["wins"] == 20
    assert balanced["dice"]["ci95"] == [1/32, 1/32]
    assert balanced["local_error"]["losses"] == 20
    assert balanced["rough_error"]["ties"] == 20
    for private in ('"index"', '"fold"', '"fold_means"', '"fold_n"', 'PRIVATE'):
        assert private not in json.dumps(result)


def test_empty_masks_use_pairwise_denominators(tmp_path):
    from combined.sensitivity import run

    root, prior = tmp_path / "weak", tmp_path / "balanced"
    for folder, weak, missing in ((root, True, 1), (prior, False, 2)):
        rows = _rows(weak)
        r = next(r for r in rows if r["arm"] == "combined" and r["index"] == missing)
        r.update(empty=1, dice=0., volume_error_pct=100., local_error=1.)
        r.update(dict.fromkeys(UNDEFINED_IF_EMPTY))
        _save(folder, rows)
    result = run(root, prior)
    assert result["weak_minus_split"]["hd95_mm"]["n"] == 19
    assert result["weak_minus_balanced"]["hd95_mm"]["n"] == 18
    assert result["weak_minus_balanced"]["hd95_mm"]["losses"] == 18
    assert result["weak_minus_balanced"]["dice"]["n"] == 20


def test_reject_stale_summary_changed_control_and_wrong_pairing(tmp_path):
    from combined.sensitivity import run

    root, prior = tmp_path / "weak", tmp_path / "balanced"
    _save(root, _rows(True))
    rows = _rows(False)
    _save(prior, rows)
    # A stale summary must not be trusted even when the controls match.
    path = prior / "summary.json"
    saved = json.loads(path.read_text())
    saved["arms"]["combined"]["dice"]["mean"] = .001
    path.write_text(json.dumps(saved))
    with pytest.raises(ValueError, match="summary"):
        run(root, prior)
    # Use a non-reported metric to make sure *all* control scores are checked.
    next(r for r in rows if r["arm"] == "split")["assd_mm"] += .001
    _save(prior, rows)
    with pytest.raises(ValueError, match="split"):
        run(root, prior)
    for bad in (rows[:-1], rows[1:] + [rows[1]], rows[1:] + [dict(rows[0], fold=0)]):
        (prior / "paired.json").write_text(json.dumps(bad))
        with pytest.raises(ValueError, match="fold"):
            run(root, prior)
    assert not (root / "sensitivity.json").exists()


def test_reversed_strengths_are_rejected_even_with_identical_controls(tmp_path):
    from combined.sensitivity import run

    root, prior = tmp_path / "weak", tmp_path / "balanced"
    _save(root, _rows(True))
    _save(prior, _rows(False))
    with pytest.raises(ValueError, match="fraction"):
        run(prior, root)
    with pytest.raises(ValueError, match="fraction"):
        run(root, root)
