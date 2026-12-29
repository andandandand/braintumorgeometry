"""Patient matching, signed differences and aggregate-only release checks."""
import json

import numpy as np
import pytest

from cv.data import folds
from shape_study.evaluate import score_masks


def _mask():
    mask = np.zeros((12, 12, 12), bool)
    mask[2:10, 2:10, 2:10] = True
    return mask


def _rows():
    common = score_masks(_mask(), _mask())
    rows = []
    for fold, (_, hold) in enumerate(folds(), 1):
        for i in hold:
            for arm in ("split", "combined"):
                row = dict(common, fold=fold, arm=arm, index=i, extra="PRIVATE")
                j = int(arm == "combined")
                row["dice"] = (i + 1 + j) / 32
                row["local_error"] = (i + 2 - j) / 32
                # Eleven +1 changes and nine -2 changes. Pairing matters
                # for both the median and the win count.
                row["curvature_error"] = i + 2 + j * (1 if i < 11 else -2)
                rows.append(row)
    np.random.default_rng(42).shuffle(rows)
    return rows


def test_paired_statistics_match_by_patient_and_keep_only_aggregates():
    from combined.evaluate import summarize

    rows = _rows()
    result = summarize(rows)
    assert result == summarize(rows[::-1])
    assert set(result) == {"n", "empty", "arms", "combined_minus_split"}
    assert result["n"] == 20
    diff = result["combined_minus_split"]
    assert diff["dice"]["ci95"] == [1/32, 1/32]
    assert diff["dice"]["wins"] == diff["local_error"]["wins"] == 20
    assert diff["local_error"]["ci95"] == [-1/32, -1/32]
    assert diff["surface_dice_2mm"]["ties"] == 20
    assert "wins" not in diff["rough_bias"]
    curvature = diff["curvature_error"]
    assert curvature["median"] == 1
    assert curvature["mean"] == pytest.approx(-.35)
    assert curvature["wins"] == 9 and curvature["losses"] == 11
    # In this sample the median paired change differs from the difference of medians.
    arms = result["arms"]
    assert (arms["combined"]["curvature_error"]["median"] -
            arms["split"]["curvature_error"]["median"]) != 1
    for metrics in [*arms.values(), diff]:
        for stats in metrics.values():
            assert set(stats) <= {"n", "missing", "mean", "median", "sd", "ci95",
                                  "wins", "ties", "losses"}
    assert "PRIVATE" not in json.dumps(result, allow_nan=False)


def test_wrong_or_missing_case_invalidates_the_comparison():
    from combined.evaluate import summarize

    rows = _rows()
    for bad in (rows[:-1], rows + [rows[0]], rows[1:] + [rows[1]],
                rows[1:] + [dict(rows[0], fold=0)],
                rows[1:] + [dict(rows[0], curvature_error=None)],
                rows[1:] + [dict(rows[0], local_error=float("nan"))]):
        with pytest.raises(ValueError):
            summarize(bad)


def _make_run(root):
    mask = _mask()
    receipt = dict(held_out_patients=20, checkpoints=10, replayed_masks=40,
                   native_shape=list(mask.shape), exact_mask_match=True)
    (root / "verification.json").write_text(json.dumps(receipt))
    for k, (train, hold) in enumerate(folds(), 1):
        for i in hold:
            np.save(root / f"target_{i:02d}.npy", mask)
        for arm in ("split", "combined"):
            dest = root / f"f{k}_{arm}"
            dest.mkdir()
            fit = dict(fold=k, arm=arm, held_out=hold, train=train, seed=16 + k)
            (dest / "fit.json").write_text(json.dumps(fit))
            for i in hold:
                pred = mask.copy()
                if arm == "split":
                    pred[:4] = False
                if (arm, i) in {("split", 7), ("combined", 3)}:
                    pred[:] = False
                np.savez(dest / f"pred_{i:02d}.npz", mask=pred)


def test_verified_end_to_end_and_missing_pairs(tmp_path):
    from combined.evaluate import run

    _make_run(tmp_path)
    run(tmp_path)
    rows = json.loads((tmp_path / "paired.json").read_text())
    assert len(rows) == 40
    result = json.loads((tmp_path / "summary.json").read_text())
    assert result["empty"] == {"split": 1, "combined": 1}
    diff = result["combined_minus_split"]
    for k in ("rough_error", "core_error", "curvature_error", "hd95_mm", "assd_mm"):
        assert diff[k]["n"] == 18
    assert diff["curvature_error"]["wins"] == 18
    assert diff["dice"]["n"] == diff["local_error"]["n"] == 20
    assert result["arms"]["combined"]["curvature_error"]["mean"] == 0
    assert all(r["curvature_error"] is None for r in rows if r["empty"])


def test_wrong_verification_fit_or_mask_set_prevents_release(tmp_path):
    from combined.evaluate import run

    _make_run(tmp_path)
    record = tmp_path / "verification.json"
    receipt = json.loads(record.read_text())
    for bad in (dict(checkpoints=9), dict(replayed_masks=39), dict(exact_mask_match=False)):
        record.write_text(json.dumps(dict(receipt, **bad)))
        with pytest.raises(ValueError):
            run(tmp_path)
    record.write_text(json.dumps(receipt))
    dest = tmp_path / "f1_combined"
    record = dest / "fit.json"
    fit = json.loads(record.read_text())
    record.write_text(json.dumps(dict(fit, held_out=fit["held_out"][::-1])))
    with pytest.raises(ValueError):
        run(tmp_path)
    record.write_text(json.dumps(fit))
    np.savez(dest / "pred_99.npz", mask=_mask())
    with pytest.raises(ValueError):
        run(tmp_path)
    assert not (tmp_path / "summary.json").exists()
