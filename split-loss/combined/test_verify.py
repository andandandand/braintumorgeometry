"""Data-free checks for split versus gradient-balanced split plus curvature."""
import hashlib
import json

import numpy as np
import pytest

from cv.data import folds
from shape_study import verify
from combined.verify import STUDY


def test_audit_checks_combined_and_split_with_four_calibration_norms():
    traces = {}
    train, hold = folds()[0]
    med = dict(base=2., split=.25, curvature=.5, combined=.125)
    for arm, weight in (("split", .8), ("combined", 1.6)):
        h = np.zeros((512, 4))
        h[:, 2] = .1
        h[64:, 1] = .3
        traces[arm] = h
        fit = dict(fold=1, seed=17, arm=arm, train=train, held_out=hold,
                   weight=weight, median_norms=med)
        assert verify.validate_fit(fit, 1, arm, train, hold, med, study=STUDY) == med
        for changes in (dict(weight=weight / 2),
                        dict(median_norms=dict(base=2., split=.25, combined=.125)),
                        dict(median_norms={**med, "curvature": 0.})):
            with pytest.raises(ValueError):
                verify.validate_fit({**fit, **changes}, 1, arm, train, hold, None, study=STUDY)
    verify.validate_traces(traces, study=STUDY)
    with pytest.raises(ValueError):
        verify.validate_traces(traces)  # Original three-arm audit remains strict.
    traces["combined"][16, 0] = .45
    with pytest.raises(ValueError, match="warm-ups"):
        verify.validate_traces(traces, study=STUDY)


def test_combined_provenance_and_prior_protocol(tmp_path):
    files = ("boundary/train.py", "cv/train.py", "cv/model.py", "cv/geometry.py",
             "cv/data.py", "miccai/data.py", "split_loss.py", "shape_study/train.py",
             "shape_study/losses.py", "combined/train.py")
    source = {}
    for name in files:
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(b"synthetic")
        source[name] = hashlib.sha256(b"synthetic").hexdigest()
    cfg = dict(arms=["split", "combined"], steps=512, warm=64, ramp=48, calibration_batches=32,
               gradient_ratio=.1, spacing_mm=1, patch=64, levels=5, threshold=.5, seed_start=17,
               manifest_hash="expected", folds=[list(pair) for pair in folds()], source=source)
    verify.validate_config(cfg, "expected", tmp_path, study=STUDY)
    source.pop("combined/train.py")
    with pytest.raises(ValueError, match="provenance"):
        verify.validate_config(cfg, "expected", tmp_path, study=STUDY)
    old = {**cfg, "arms": ["split", "curvature", "roughness"]}
    prior = tmp_path / "prior"
    prior.mkdir()
    for change in (dict(arms=["base", "global", "split"]), dict(steps=64),
                   dict(manifest_hash="wrong"), dict(folds=cfg["folds"][::-1])):
        (prior / "config.json").write_text(json.dumps({**old, **change}))
        with pytest.raises(ValueError):
            verify.compare_prior(tmp_path, prior, cfg, study=STUDY)
    (prior / "config.json").write_text(json.dumps(old))
    for root in (tmp_path, prior):
        for k, (_, hold) in enumerate(folds(), 1):
            folder = root / f"f{k}_split"
            folder.mkdir()
            for i in hold:
                mask = np.zeros((2, 2, 2), bool)
                if root == prior and i == 5:
                    mask[0, 0, 0] = True
                np.savez(folder / f"pred_{i:02d}.npz", mask=mask)
    assert verify.compare_prior(tmp_path, prior, cfg, study=STUDY) == {
        "masks": 20, "exact_matches": 19, "changed_voxels": 1}


def test_replay_rejects_mislabelled_curvature_fractions(tmp_path):
    from combined import verify as combined

    root, prior = tmp_path / "run", tmp_path / "prior"
    root.mkdir()
    for fraction in (None, 1., .25, .75):
        cfg = {} if fraction is None else dict(curvature_fraction=fraction)
        (root / "config.json").write_text(json.dumps(cfg))
        if fraction in (None, 1.):
            assert combined.preflight(root, prior, weak=False) == STUDY
        else:
            with pytest.raises(ValueError, match="fraction"):
                combined.preflight(root, prior, weak=False)
        with pytest.raises(ValueError, match="prior" if fraction == .25 else "fraction"):
            combined.preflight(root, prior, weak=True)


def test_weak_requires_original_balanced_protocol_and_identical_controls(tmp_path):
    from combined import verify as combined

    root, prior = tmp_path / "weak", tmp_path / "balanced"
    cfg = dict(arms=["split", "combined"], steps=512, warm=64, ramp=48, calibration_batches=32,
               gradient_ratio=.1, spacing_mm=1, patch=64, levels=5, threshold=.5, seed_start=17,
               manifest_hash="expected", folds=[list(pair) for pair in folds()])
    mask = np.zeros((2, 3, 4), dtype=bool)
    for path in (root, prior):
        for k, (_, hold) in enumerate(folds(), 1):
            folder = path / f"f{k}_split"
            folder.mkdir(parents=True)
            for i in hold:
                np.save(path / f"target_{i:02d}.npy", mask)
                np.savez(folder / f"pred_{i:02d}.npz", mask=mask)
    (root / "config.json").write_text(json.dumps({**cfg, "curvature_fraction": .25}))

    def check():
        return combined.preflight(root, prior, weak=True, native=mask.shape)

    for change in (dict(curvature_fraction=.25), dict(curvature_fraction=True),
                   dict(arms=["split", "curvature", "roughness"]), dict(steps=64),
                   dict(manifest_hash="wrong"), dict(folds=cfg["folds"][::-1])):
        (prior / "config.json").write_text(json.dumps({**cfg, **change}))
        with pytest.raises(ValueError):
            check()
    (prior / "config.json").write_text(json.dumps(cfg))
    assert check().prior_arms == ("split", "combined")
    (prior / "config.json").write_text(json.dumps({**cfg, "curvature_fraction": 1.}))
    assert check().prior_arms == ("split", "combined")

    changed = mask.copy()
    changed[1, 2, 3] = True
    np.save(prior / "target_19.npy", changed)
    with pytest.raises(ValueError, match="reference"):
        check()
    np.save(prior / "target_19.npy", mask)
    last = folds()[-1][1][-1]
    np.savez(prior / "f5_split" / f"pred_{last:02d}.npz", mask=changed)
    with pytest.raises(ValueError, match="split"):
        check()
