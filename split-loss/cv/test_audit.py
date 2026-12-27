import pytest
from cv.audit import validate_events
from cv.train import ARMS


def log():
    for fold in range(1, 6):
        for arm in ARMS:
            key = dict(arm=arm, fold=fold)
            yield dict(event="start", **key, params=dict(seed=fold+16, weight=int(arm != "base")))
            for step in range(16, 513, 16):
                yield dict(event="step", **key, step=step,
                           metrics=dict(region_loss=1., empty_target_fraction=.1,
                                        aux_weight=float(arm != "base")*min(1, max(0, (step-64)/48))))
            yield dict(event="end", **key, step=512, metrics=dict(dice=0.8))
    yield dict(event="complete")


def test_match():
    series, results = validate_events(list(log()))
    assert len(series) == 20 and len(results) == 20


def test_reject_incomplete():
    with pytest.raises(ValueError):
        validate_events(list(log())[:-2])


def test_reject_unmatched_crops():
    rows = list(log())
    rows[10]["metrics"]["empty_target_fraction"] = .9
    with pytest.raises(ValueError):
        validate_events(rows)


def test_reject_invalid_values():
    rows = list(log())
    rows[15]["metrics"]["region_loss"] = float("nan")
    with pytest.raises(ValueError):
        validate_events(rows)
