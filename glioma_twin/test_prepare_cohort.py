"""Small synthetic fixtures for the held-out cohort selector."""
import numpy as np
import pytest


def test_exclude_pilot_duplicates_and_failed_placements(monkeypatch):
    from glioma_twin import prepare_cohort as pc
    root = object()
    source = [1, 0, 1, 2, 3, 4]
    records = [{} for _ in source]
    for i, v in zip(np.random.default_rng(2027).permutation(len(source)), source):
        records[i] = {"seg": v}
    monkeypatch.setattr(pc, "_manifest", lambda r, s: records if r is root and s == "train" else [])
    monkeypatch.setattr(pc, "_read", lambda r, seg: (seg, None))
    monkeypatch.setattr(pc, "_candidate", lambda s, _: (np.array([[[s]]]),) if s else None)
    monkeypatch.setattr(pc, "_place", lambda m, a: (a, [0]*3) if a.item() != 2 else None)
    pilot = np.array([[[1]]])
    results = list(pc.select(root, None, pilot, 2))
    assert [a.item() for a, _ in results] == [3, 4]
    with pytest.raises(ValueError, match="pilot"):
        list(pc.select(root, None, pilot + 1, 1))
    with pytest.raises(ValueError, match="distinct"):
        list(pc.select(root, None, pilot, 3))
