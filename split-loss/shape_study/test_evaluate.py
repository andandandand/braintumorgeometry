"""Data-free checks for the native 1 mm three-loss comparison."""
import json

import numpy as np
import pytest

from cv.data import folds


def _mask():
    mask = np.zeros((16, 16, 16), bool)
    mask[4:12, 4:12, 4:12] = True
    return mask


def _rows():
    from shape_study.evaluate import score_masks

    common = score_masks(_mask(), _mask())
    rows = []
    for fold, (_, hold) in enumerate(folds(), 1):
        for i in hold:
            for j, arm in enumerate(("split", "curvature", "roughness")):
                row = dict(index=i, fold=fold, arm=arm, **common)
                # The case effect is larger than the arm effect. Only matching
                # by patient can yield a point interval in the shuffled rows.
                row["local_error"] = (i + 2 - j) / 32
                row["dice"] = (i + 2 + j) / 32
                row["rough_error"] = float(i + j)
                rows.append(row)
    np.random.default_rng(42).shuffle(rows)
    return rows


def test_paired_contrasts_and_win_directions():
    from shape_study.evaluate import summarize

    stats = summarize(_rows())
    assert stats["n"] == 20
    assert stats["empty"] == {"split": 0, "curvature": 0, "roughness": 0}
    for key, gap in (("curvature_minus_split", 1), ("roughness_minus_split", 2),
                     ("roughness_minus_curvature", 1)):
        diff = stats[key]
        assert diff["local_error"]["ci95"] == [-gap / 32] * 2
        assert diff["local_error"]["wins"] == 20
        assert diff["dice"]["mean"] == gap / 32
        assert diff["dice"]["wins"] == 20
        assert diff["rough_error"]["mean"] == gap
        assert diff["rough_error"]["losses"] == 20
        assert diff["surface_dice_2mm"]["ties"] == 20
        assert "wins" not in diff["rough_bias"]


def test_reject_missing_duplicate_or_wrong_fold():
    from shape_study.evaluate import summarize

    rows = _rows()
    for bad in (rows[:-1], rows + [rows[0]], rows[1:] + [rows[1]],
                rows[1:] + [dict(rows[0], fold=0)]):
        with pytest.raises(ValueError):
            summarize(bad)


def test_largest_component_only_for_sensitivity_check():
    from shape_study.evaluate import score_masks

    pred, target = _mask(), _mask()
    pred[0:2, 0:2, 0:2] = True
    target[-1, -1, -1] = True
    metrics = score_masks(pred, target)
    assert metrics["rough_error"] > 0
    assert metrics["local_error"] > 0
    assert metrics["core_error"] == 0
    assert metrics["detached_fp_ml"] == .008


def test_full_pipeline_preserves_empty_cases_and_rejects_bad_assignment(tmp_path):
    from shape_study.evaluate import run

    mask = _mask()
    for fold, (train, hold) in enumerate(folds(), 1):
        for i in hold:
            np.save(tmp_path / f"target_{i:02d}.npy", mask)
        for arm in ("split", "curvature", "roughness"):
            dest = tmp_path / f"f{fold}_{arm}"
            dest.mkdir()
            fit = dict(fold=fold, train=train, held_out=hold, arm=arm, seed=16 + fold)
            (dest / "fit.json").write_text(json.dumps(fit))
            for i in hold:
                empty = (arm, i) in {("curvature", 1), ("roughness", 2)}
                np.savez_compressed(dest / f"pred_{i:02d}.npz", mask=mask & (not empty))
    run(tmp_path, follow=True)
    stats = json.loads((tmp_path / "summary.json").read_text())
    rows = json.loads((tmp_path / "paired.json").read_text())
    assert len(rows) == 60 and stats["empty"]["roughness"] == 1
    assert all(r["core_error"] is None for r in rows if r["empty"])
    assert stats["arms"]["curvature"]["hd95_mm"]["n"] == 19
    diff = stats["roughness_minus_curvature"]
    assert diff["rough_error"]["n"] == diff["core_error"]["n"] == 18
    assert diff["dice"]["n"] == diff["local_error"]["n"] == 20
    assert diff["dice"]["wins"] == diff["dice"]["losses"] == 1
    assert '"index"' not in json.dumps(stats)
    dest = tmp_path / "f1_split" / "fit.json"
    fit = json.loads(dest.read_text())
    np.savez_compressed(dest.parent / "pred_99.npz", mask=mask)
    with pytest.raises(ValueError, match="held-out masks"):
        run(tmp_path)
    (dest.parent / "pred_99.npz").unlink()
    fit["train"].append(fit["held_out"][0])
    dest.write_text(json.dumps(fit))
    with pytest.raises(ValueError):
        run(tmp_path)
