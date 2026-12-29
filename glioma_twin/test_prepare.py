"""Entirely synthetic NIfTI fixtures, including a mock locked training view."""
import hashlib
import json

import nibabel as nib
import numpy as np
import pytest

from glioma_inverse import brats_masks


@pytest.fixture
def paths(tmp_path, monkeypatch):
    # LAS, 2 mm between slices. The brighter half is on the physical right.
    x, y, z = np.ogrid[:96, :104, :42]
    sphere = ((x - 48)**2 + (y - 52)**2 + (2*z - 42)**2 < 38**2)
    a = np.random.default_rng(42).normal(2, 0.3, sphere.shape)
    a += sphere * np.where(x < 48, 100, 60)
    a[5, 5, 5] = 5000  # Isolated outlier should not create a second brain.
    brain = tmp_path / "generated.nii.gz"
    nib.save(nib.Nifti1Image(a.astype("f4"), np.diag([-1, 1, 2, 1])), brain)
    monkeypatch.setattr(brats_masks, "SHAPE", (55, 56, 50))
    seg = np.zeros(brats_masks.SHAPE, np.uint8)
    seg[10:34, 12:36, 10:34] = 2
    seg[12:22, 16:32, 14:29] = 3
    seg[14:19, 20:28, 17:26] = 1
    case = "BraTS-GLI-12345-000"
    directory = tmp_path / "images" / case
    directory.mkdir(parents=True)
    path = directory / "seg.nii.gz"
    nib.save(nib.Nifti1Image(seg, np.diag([-1, 1, 1, 1])), path)
    files = [dict(modality=m) for m in brats_masks.MRI]  # No patient MRIs.
    files.append(dict(modality="seg", path=str(path.relative_to(tmp_path)),
                      sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    (tmp_path / "train.json").write_text(json.dumps(
        dict(seed=2027, split="train", cases=[dict(case_id=case, files=files)])))
    return brain, tmp_path, tmp_path / "initial.npz", path, seg


def test_private_end_to_end_preserves_physical_labels(paths, capsys):
    from glioma_twin.prepare import main
    brain, root, out, _, seg = paths
    main(["--brain", str(brain), "--brats", str(root), "--out", str(out)])
    with np.load(out) as result:
        assert result["spacing"].shape == () and result["spacing"] == 1
        image, mask, d, c, labels = (result[k] for k in
                                    ("brain", "mask", "diffusion", "c0", "labels"))
    assert image.shape == mask.shape == d.shape == c.shape == labels.shape == (83, 104, 96)
    assert mask.dtype == bool and labels.dtype == np.uint8
    assert image.dtype == d.dtype == c.dtype == np.float32
    assert 0 <= image.min() < image.max() <= 1
    assert image[42, 52, 60] > image[42, 52, 32] > 0
    assert d[42, 52, 60] == pytest.approx(0.12, abs=0.005)
    assert d[42, 52, 32] == pytest.approx(0.03, abs=0.005)
    assert not mask[10, 5, 90] and 200_000 < mask.sum() < 260_000
    assert all(not np.any(v[~mask]) for v in (image, labels, c, d))
    assert np.all(d[mask] > 0) and 0 <= c.min() < c.max() <= 1
    assert c[labels == 1].mean() < c[labels == 2].mean() < c[labels == 3].mean()
    assert np.ptp(c[labels == 2]) > 0
    z, y, x = np.argwhere(labels).min(0)
    expected = seg[10:34, 12:36, 10:34][::-1].T
    np.testing.assert_array_equal(labels[z:z+24, y:y+24, x:x+24], expected)
    assert np.count_nonzero(labels) == 24**3
    sidecar = out.with_suffix(".qc.json")
    qc = json.loads(sidecar.read_text())
    assert qc["coverage"] == 1 and qc["split"] == "train"
    assert "12345" not in sidecar.read_text() + "".join(capsys.readouterr())
    assert all(p.stat().st_mode & 0o077 == 0 for p in (out, sidecar))


@pytest.mark.parametrize("problem", ["tamper", "test_mount", "flat_brain", "nan",
                                     "disconnected", "fractional", "too_small"])
def test_rejects_bad_inputs_without_leaking_or_writing(paths, problem):
    from glioma_twin.prepare import prepare
    brain, root, out, path, seg = paths
    if problem == "tamper":
        path.write_bytes(b"bad")
    elif problem == "test_mount":
        (root / "test.json").touch()
    elif problem in ("flat_brain", "nan", "too_small"):
        a = np.zeros((64, 64, 64), np.float32)
        if problem == "nan":
            a[0] = np.nan
        if problem == "too_small":
            # More than enough total volume, but no translation fits a 24 mm cube.
            a[22:42, 12:52, 12:52] = np.linspace(20, 80, 40)
        nib.save(nib.Nifti1Image(a, np.eye(4)), brain)
    else:
        seg = seg.astype("f4")
        seg[4, 4, 4] = 2 if problem == "disconnected" else 0.5
        nib.save(nib.Nifti1Image(seg, np.eye(4)), path)
        manifest = root / "train.json"
        doc = json.loads(manifest.read_text())
        doc["cases"][0]["files"][-1]["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        manifest.write_text(json.dumps(doc))
    with pytest.raises(ValueError) as err:
        prepare(brain, root, out)
    if problem == "too_small":
        assert "fits" in str(err.value)
    assert "12345" not in str(err.value)
    assert not out.exists() and not out.with_suffix(".qc.json").exists()
