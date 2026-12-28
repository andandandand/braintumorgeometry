"""Synthetic fixtures only. No private cohort is needed for these tests."""
import gzip
import hashlib
import json

import numpy as np
import pytest

import brats_masks as bm


def test_native_crop_spacing_axis_order_and_volume():
    seg = np.zeros((155, 240, 240), np.uint8)
    seg[0:3, 24:27, 24:27] = 2
    seg[3, 30, 33] = 1
    seg[4, 31, 34] = 3
    case = bm.preprocess(seg)
    assert case.tc.shape == case.wt.shape == (64, 64, 64)
    assert case.tc.dtype == case.wt.dtype == np.float32
    assert case.wt[6, 0, 0] == 1
    assert case.tc[7, 2, 3] == pytest.approx(2/27)
    assert np.all(case.tc <= case.wt)
    assert case.tc.sum() * 27 == pytest.approx(2)
    assert case.wt.sum() * 27 == pytest.approx(29)
    assert not case.truncated
    assert case.brain is case.brain_fraction is None


@pytest.fixture
def view(tmp_path, monkeypatch):
    nib = pytest.importorskip("nibabel")
    monkeypatch.setattr(bm, "SHAPE", (18, 18, 9))
    monkeypatch.setattr(bm, "SIZE", 4)
    rows = []

    def write(split="train", *, offset=0, modalities=False, shift=0):
        case_id = f"BraTS-GLI-{len(rows):05d}-000"
        folder = tmp_path / "images" / case_id
        folder.mkdir(parents=True)
        files = []
        for channel in (*bm.MRI, "seg"):
            path = folder / f"{channel}.nii.gz"
            if channel == "seg" or modalities:
                data = np.zeros(bm.SHAPE, np.uint8)
                affine = np.eye(4)
                if channel == "seg":
                    data[3+offset, 5, 2] = 1
                    data[7:7+len(rows), 7, 7] = 2
                else:
                    affine[0, 3] = shift
                    data[5, 5, 2:4] = [1, 2]
                    data[6+bm.MRI.index(channel), 6, 2] = 3
                blob = gzip.compress(nib.Nifti1Image(data, affine).to_bytes())
                path.write_bytes(blob)
                digest = hashlib.sha256(blob).hexdigest()
            else:
                digest = "f"*64  # Absent on disk. A mask-only run must not open it.
            files.append(dict(modality=channel, path=str(path.relative_to(tmp_path)),
                              sha256=digest))
        rows.append(dict(case_id=case_id, files=files, errors=[]))
        manifest = tmp_path / f"{split}.json"
        manifest.write_text(json.dumps(dict(split=split, seed=2027, cases=rows)))
        return manifest

    return write


def test_default_loads_only_segmentations_and_flags_truncation(view, tmp_path, capsys):
    view(offset=-1)
    view()
    view()
    cases = list(bm.iter_masks(tmp_path))
    assert len(cases) == 3
    order = np.random.default_rng(2027).permutation(3)
    assert [c.truncated for c in cases] == [i == 0 for i in order]
    assert [round(c.wt.sum()*27) for c in cases] == [[0, 2, 3][i] for i in order]
    first, = bm.iter_masks(tmp_path, limit=1)
    assert np.array_equal(first.wt, cases[0].wt)
    assert "BraTS" not in repr(first)
    assert capsys.readouterr() == ("", "")


def test_optional_mri_support_and_grid_alignment(view, tmp_path):
    view(split="validation", modalities=True)
    case, = bm.iter_masks(tmp_path, "validation", include_brain=True)
    assert case.brain_fraction.sum()*27 == pytest.approx(6)
    assert np.array_equal(case.brain, case.brain_fraction > 0)
    view(split="validation", modalities=True, shift=0.1)
    with pytest.raises(ValueError, match="grid"):
        list(bm.iter_masks(tmp_path, "validation", include_brain=True))


@pytest.mark.parametrize("defect", ["test", "bad_header", "duplicate", "bad_channel",
                                    "escape", "checksum", "missing", "extra_manifest"])
def test_refuse_unsafe_or_invalid_input_without_private_errors(view, tmp_path, defect):
    manifest = view()
    doc = json.loads(manifest.read_text())
    row = doc["cases"][0]
    seg = row["files"][-1]
    if defect == "bad_header":
        doc["split"] = "test"
    elif defect == "duplicate":
        doc["cases"].append(row)
    elif defect == "bad_channel":
        row["files"][0]["modality"] = "seg"
    elif defect == "escape":
        seg["path"] = "../outside.nii.gz"
    elif defect == "checksum":
        seg["sha256"] = "0"*64
    elif defect == "missing":
        (tmp_path / seg["path"]).unlink()
    elif defect == "extra_manifest":
        (tmp_path / "test.json").touch()
    manifest.write_text(json.dumps(doc))
    with pytest.raises(ValueError) as err:
        list(bm.iter_masks(tmp_path, "test" if defect == "test" else "train"))
    assert str(tmp_path) not in str(err.value)
    assert row["case_id"] not in str(err.value)


@pytest.mark.parametrize("bad", [0, -1, 0.5, 4, np.nan])
def test_invalid_annotations(view, bad):
    a = np.zeros(bm.SHAPE[::-1], np.float32)
    a[3, 5, 4] = bad
    with pytest.raises(ValueError):
        bm.preprocess(a)
