import numpy as np
import pytest

from boundary.verify import validate_traces, verify_mask


def test_rejects_mismatched_training_histories():
    base = np.zeros((512, 4))
    base[:, 0] = .25
    base[:, 2] = .1
    traces = {arm: base.copy() for arm in ("base", "global", "split")}
    traces["global"][64:, 1] = .3
    traces["split"][64:, 1] = .2
    validate_traces(traces)
    for row, col, value in [(0, 0, .3), (300, 3, .5), (400, 2, np.nan)]:
        broken = traces["global"].copy()
        broken[row, col] = value
        with pytest.raises(ValueError):
            validate_traces({**traces, "global": broken})
    with pytest.raises(ValueError):
        validate_traces({"base": base})
    with pytest.raises(ValueError):
        validate_traces({**traces, "split": traces["split"][:-1]})


def test_replay_rejects_single_voxel_mismatch_and_wrong_dtype():
    saved = np.zeros((3, 5, 6), bool)
    prob = np.zeros_like(saved, dtype=np.float32)
    prob[1, 2, 3] = .5
    with pytest.raises(ValueError):
        verify_mask(prob, saved, saved.shape)
    saved[1, 2, 3] = True
    verify_mask(prob, saved, saved.shape)
    with pytest.raises(ValueError):
        verify_mask(prob, saved.astype(np.uint8), saved.shape)
    prob[2, 4, 5] = np.nan
    with pytest.raises(ValueError):
        verify_mask(prob, saved, saved.shape)
