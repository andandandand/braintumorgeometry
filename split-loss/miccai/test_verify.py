"""A masked path, changed probability or changed crop must invalidate the audit."""
import hashlib
import json
import pytest

from miccai import views, verify


def test_restricted_view(tmp_path):
    src, dst = tmp_path / "source", tmp_path / "images"
    src.mkdir()
    files = []
    for m in ("t1c", "t1n", "t2w", "t2f", "seg"):
        path = src / (m + ".nii.gz")
        path.write_bytes(m.encode())
        files.append(dict(modality=m, path=path.name, sha256=hashlib.sha256(m.encode()).hexdigest()))
    (src / "manifest.json").write_text(json.dumps(dict(cases=[
        dict(case_id="synthetic", files=files, tumor_voxels=100)])))
    views.prepare(src, dst, size=1)
    assert len(list(dst.rglob("*.nii.gz"))) == 4
    meta = (dst / "manifest.json").read_text()
    assert "seg" not in meta and "tumor_voxels" not in meta
    files[0]["path"] = "../a.nii.gz"
    (src / "manifest.json").write_text(json.dumps(dict(cases=[
        dict(case_id="synthetic", files=files)])))
    with pytest.raises(ValueError):
        views.prepare(src, tmp_path / "other", size=1)


def test_refuse_shifted_curve_or_trace():
    def event(i):
        return dict(step=i, ts=i, metrics=dict(region_loss=1. / i))
    ref = [event(i) for i in range(1, 5)]
    replay = [dict(e, ts=e["ts"] + 50) for e in ref]
    verify.match_streams(ref, replay, [1, 2, 3, 4], [1, 2, 3, 4])
    with pytest.raises(ValueError):
        verify.match_streams(ref, replay, [1, 2, 3, 4], [1, 2, 4, 3])
    replay[2] = event(2)
    with pytest.raises(ValueError):
        verify.match_streams(ref, replay, [1]*4, [1]*4)
