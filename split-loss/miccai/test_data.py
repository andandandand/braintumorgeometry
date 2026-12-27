"""Synthetic NIfTIs only. No cluster, patient records or GPU required."""
import hashlib
import json

import numpy as np
import pytest
import torch

nib = pytest.importorskip("nibabel")
from miccai import data


SHAPE = (15, 13, 11)
AFFINE = np.array([[0, -1, 0, 40], [1, 0, 0, -32], [0, 0, -1, 12], [0, 0, 0, 1.]])


def save(root, entry, array, affine=AFFINE):
    p = root / entry["path"]
    nib.save(nib.Nifti1Image(array, affine), p)
    entry["sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "SHAPE", SHAPE)
    monkeypatch.setattr(data, "DEVELOPMENT_SIZE", 3)
    cases = []
    for i in range(3):
        case = f"synthetic-{i}-000"
        files = []
        for j, mod in enumerate(("t1n", "t1c", "t2w", "t2f", "seg")):
            array = np.zeros(SHAPE, np.float32)
            if mod == "seg":
                array[2, 4, 6] = 3
                array[3, 5, 6] = 2
                array[5, 5, 6] = 1
            else:
                array[1:-1, 1:-1, 1:-1] = 2 + i
                array[2 + j, 4, 6] = 9 + i
            entry = dict(path=f"{case}-{mod}.nii.gz", modality=mod)
            save(tmp_path, entry, array)
            files.append(entry)
        cases.append(dict(case_id=case, files=files))
    (tmp_path / "manifest.json").write_text(json.dumps(dict(cases=cases)))
    return tmp_path, cases


def test_native_landmark_and_scan_local_normalization(inputs):
    root, cases = inputs
    c = data.Cohort(root)
    assert len(c) == len(cases)
    assert c.manifest_sha256 == hashlib.sha256((root / "manifest.json").read_bytes()).hexdigest()
    scan = c.get(0)
    assert scan.image.shape == (4, *SHAPE[::-1]) and scan.image.dtype == torch.float32
    assert scan.label.shape == (1, *SHAPE[::-1]) and scan.label.dtype == torch.float32
    assert scan.label.sum() == 3 and scan.brain.dtype == torch.bool
    assert scan.brain.sum() == 13 * 11 * 9
    assert not scan.image[:, ~scan.brain].any()
    for j, channel in enumerate(scan.image):
        assert abs(float(channel[scan.brain].mean())) < 1e-5
        assert abs(float(channel[scan.brain].std(unbiased=False)) - 1) < 1e-5
        assert channel[6, 4, 2 + j] == channel.max()
    image = data.to_native(scan.label[0] > 0, scan.affine)
    assert image.shape == SHAPE and image.get_fdata()[2, 4, 6] == 1
    assert np.array_equal(image.affine, AFFINE)
    assert np.array_equal(image.affine @ [2, 4, 6, 1], [36, -30, 6, 1])


def test_inference_without_mask_even_after_labeled_read(inputs):
    root, cases = inputs
    loaded = data.Cohort(root)
    reference = loaded.get(0)
    for case in cases:
        (root / case["files"].pop()["path"]).unlink()
    for cohort in (loaded, data.Cohort(root)):
        scan = cohort.get(0, labels=False)
        assert scan.label is None and torch.equal(scan.image, reference.image)
    (root / "manifest.json").write_text(json.dumps(dict(cases=cases)))
    fresh = data.Cohort(root)
    assert torch.equal(fresh.get(0, labels=False).image, reference.image)
    with pytest.raises(ValueError):
        fresh.get(0)


@pytest.mark.parametrize("bad", ["sha", "affine", "shape", "nan", "label", "escape", "duplicate"])
def test_reject_bad_inputs(inputs, bad):
    root, cases = inputs
    entry = cases[0]["files"][1]
    affine = AFFINE.copy()
    if bad == "sha":
        entry["sha256"] = "0" * 64
    if bad in ("affine", "shape", "nan", "label"):
        a = np.arange(np.prod(SHAPE), dtype=np.float32).reshape(SHAPE)
        if bad == "affine":
            affine[1, 3] += 0.1
        if bad == "shape":
            a = a[:-1]
        if bad == "nan":
            a[0, 0, 0] = np.nan
        if bad == "label":
            entry = cases[0]["files"][-1]
        save(root, entry, a, affine)
    if bad == "escape":
        entry["path"] = "../outside.nii.gz"
    if bad == "duplicate":
        cases[1]["case_id"] = "synthetic-0-001"
    (root / "manifest.json").write_text(json.dumps(dict(cases=cases)))
    with pytest.raises(ValueError):
        data.Cohort(root).get(0)


def test_stream_is_paired_random_access_and_preserves_landmark(inputs):
    root, _ = inputs
    c = data.Cohort(root, cache_size=1)
    traces = []
    for step in (0, 1, 2):
        x, y, trace = data.batch(c, 17, step, patch=8)
        assert x.shape == (2, 4, 8, 8, 8) and y.shape == (2, 1, 8, 8, 8)
        assert trace[0]["index"] != trace[1]["index"]
        assert y[0, 0].flatten()[x[0, 0].argmax()] == 1
        assert c.get(trace[1]["index"]).brain[tuple(trace[1]["center"])]
        traces.append(json.dumps(trace))
    assert len(set(traces)) == 3
    other = data.Cohort(root)
    for step in (2, 0, 1):
        x, y, trace = data.batch(other, 17, step, patch=8)
        assert json.dumps(trace) == traces[step]
        a, b, raw = data.batch(c, 17, step, patch=8, augment=False)
        for i, patch in enumerate(raw):
            assert patch["origin"] == trace[i]["origin"]
            s = tuple(slice(k, k + 8) for k in patch["origin"])
            scan = c.get(patch["index"])
            assert torch.equal(a[i], scan.image[(slice(None),) + s])
            assert torch.equal(b[i], scan.label[(slice(None),) + s])


def test_training_only_sampling_and_split_guard(inputs):
    root, cases = inputs
    for name in ("validation", "train"):
        (root / f"{name}.json").write_text(json.dumps(dict(split=name, cases=cases)))
    with pytest.raises(ValueError):
        data.Cohort(root, "test")
    val = data.Cohort(root, "validation")
    assert val.get(0, labels=False).label is None
    with pytest.raises(ValueError):
        data.batch(val, 17, 0, patch=8)
    (root / "train.json").write_text(json.dumps(dict(split="test", cases=cases)))
    with pytest.raises(ValueError):
        data.Cohort(root, "train")
    (root / "test.json").write_text("{}")
    with pytest.raises(ValueError):
        data.Cohort(root)
