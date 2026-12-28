"""Integrity checks for the three geometry arms. No scans or GPU required."""
import hashlib
import json

import numpy as np
import pytest

from cv.data import folds
from shape_study import verify


def test_rejects_mismatched_traces_and_inactive_losses():
    traces = {}
    for i, name in enumerate(("split", "curvature", "roughness"), 1):
        trace = np.zeros((512, 4))
        trace[:, 0] = .25
        trace[:, 2] = .1
        trace[64:, 1] = i / 10
        traces[name] = trace
    verify.validate_traces(traces)
    for row, col, value in [(0, 0, .4), (63, 1, .1), (102, 3, .5), (500, 2, np.nan)]:
        bad = traces["roughness"].copy()
        bad[row, col] = value
        with pytest.raises(ValueError):
            verify.validate_traces({**traces, "roughness": bad})
    for arm in traces:
        bad = traces[arm].copy()
        bad[:, 1] = 0.
        with pytest.raises(ValueError):
            verify.validate_traces({**traces, arm: bad})
    with pytest.raises(ValueError):
        verify.validate_traces({"split": traces["split"]})


def test_fit_rejects_wrong_calibration_or_subjects():
    train, hold = folds()[0]
    med = dict(base=2., split=.25, curvature=.5, roughness=.125)
    fit = dict(fold=1, seed=17, arm="curvature", train=train, held_out=hold,
               weight=.4, median_norms=med)
    assert verify.validate_fit(fit, 1, "curvature", train, hold, None) == med
    for changes in [dict(held_out=train), dict(arm="split"), dict(seed=18), dict(weight=.2),
                    dict(median_norms={**med, "roughness": 0.}),
                    dict(median_norms={**med, "split": .3})]:
        with pytest.raises(ValueError):
            verify.validate_fit({**fit, **changes}, 1, "curvature", train, hold, med)


def test_checks_inputs_and_training_sources(tmp_path):
    files = ("boundary/train.py", "cv/train.py", "cv/model.py", "cv/geometry.py",
             "cv/data.py", "miccai/data.py", "split_loss.py", "shape_study/train.py",
             "shape_study/losses.py")
    source = {}
    for name in files:
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(b"synthetic")
        source[name] = hashlib.sha256(b"synthetic").hexdigest()
    cfg = dict(arms=["split", "curvature", "roughness"], steps=512, warm=64,
               ramp=48, calibration_batches=32, gradient_ratio=.1, spacing_mm=1,
               patch=64, levels=5, threshold=.5, seed_start=17, manifest_hash="expected",
               folds=[list(pair) for pair in folds()], source=source)
    verify.validate_config(cfg, "expected", tmp_path)
    for changes in [dict(manifest_hash="wrong"), dict(folds=cfg["folds"][::-1]),
                    dict(ramp=32), dict(steps=511), dict(source={})]:
        with pytest.raises(ValueError):
            verify.validate_config({**cfg, **changes}, "expected", tmp_path)
    (tmp_path / "shape_study/losses.py").write_bytes(b"changed")
    with pytest.raises(ValueError):
        verify.validate_config(cfg, "expected", tmp_path)


def test_historical_split_disagreement_is_counted_but_unmatched_cohorts_fail(tmp_path):
    new, old = tmp_path / "new", tmp_path / "old"
    cfg = dict(manifest_hash="expected", folds=[list(pair) for pair in folds()])
    assert verify.compare_prior(new, old, cfg) is None
    for root in (new, old):
        for k, (_, hold) in enumerate(folds(), 1):
            folder = root / f"f{k}_split"
            folder.mkdir(parents=True)
            for i in hold:
                mask = np.zeros((3, 4, 5), bool)
                if root == old and i == 7:
                    mask[1, 0, :2] = True
                np.savez(folder / f"pred_{i:02d}.npz", mask=mask)
    for changes in [dict(manifest_hash="wrong"), dict(folds=cfg["folds"][::-1])]:
        (old / "config.json").write_text(json.dumps({**cfg, **changes}))
        with pytest.raises(ValueError):
            verify.compare_prior(new, old, cfg)
    (old / "config.json").write_text(json.dumps(cfg))
    assert verify.compare_prior(new, old, cfg) == {
        "masks": 20, "exact_matches": 19, "changed_voxels": 2}
