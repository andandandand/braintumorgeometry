"""Synthetic private-packet fixtures, including an MRI that touches a grid edge."""
import gzip
import json
import struct

import numpy as np
import pytest

from glioma_twin.native_meshes import export


def fixture(tmp_path, mismatch=False):
    dims = (25, 30, 34)
    z, y, x = np.indices(dims)
    mask = (z-10)**2 + (y-15)**2 + (x-17)**2 <= 12**2
    for i, root in enumerate(("native", "cross/B01")):
        folder = tmp_path / root / "C01"
        folder.mkdir(parents=True)
        labels = np.zeros(dims, "u1")
        labels[8:14, 12:18, 12+i:18+i] = 3
        if mismatch and i:
            labels[8, 12, 13] = 1
        c = np.stack([(labels > 0) * (.44 + .05*j) for j in range(5)]).astype("f4")
        c[:, 7, 12:18, 12+i:18+i] = .25
        np.savez(folder / "comparison.npz", mask=mask, brain=mask.astype("f4"),
                 labels=labels, spacing=1, days=[0,7,14,28,56], hybrid=c, c0=c[0])


def decode(path):
    raw = gzip.decompress(path.read_bytes())
    i, keys = 0, {}
    while i < len(raw):
        model, day, cut, nv, nf = struct.unpack_from("<5I", raw, i)
        i += 20
        points = np.frombuffer(raw, "<u2", 3*nv, i).reshape(-1, 3)/128
        i += 6*nv
        if nv >= 65536:
            i = (i+3) & ~3
        delta = np.frombuffer(raw, "<u4" if nv >= 65536 else "<u2", 3*nf, i)
        indices = np.cumsum(delta, dtype=delta.dtype)
        assert indices.max() < nv and nf > 0
        i = (i + delta.nbytes + 3) & ~3
        key = f"{model}:{day}:{cut}"
        assert key not in keys
        keys[key] = points
    assert i == len(raw)
    return keys


def test_export(tmp_path):
    fixture(tmp_path)
    out = tmp_path / "meshes"
    export(tmp_path/"native", tmp_path/"cross", out, cases=("C01",))
    meta = json.loads((out/"metadata.json").read_text())
    assert set(meta) == {"brain-C01", "brain-B01", "native-C01", "generated-C01"}
    for stem, info in meta.items():
        file = out / (stem + ".gz")
        assert not file.stat().st_mode & 0o077
        blocks = decode(file)
        assert set(blocks) == info["counts"].keys()
        if stem.startswith("brain"):
            assert list(blocks) == ["0:0:0"]
            assert 0 < blocks["0:0:0"][:, 2].min() < 1
        else:
            assert len(blocks) == 11 and info["counts"]["1:0:0"] == 216
            for day in (0, 7, 14, 28, 56):
                assert info["counts"][f"4:{day}:20"] == 252
                assert info["counts"][f"4:{day}:30"] == 216
            np.testing.assert_allclose(blocks["1:0:0"].mean(0), info["center"], atol=.01)


def test_mismatched_label_regions(tmp_path):
    fixture(tmp_path, mismatch=True)
    out = tmp_path / "meshes"
    with pytest.raises(ValueError, match="lesion"):
        export(tmp_path/"native", tmp_path/"cross", out, cases=("C01",))
    assert not out.exists()


def test_parallel_shared_shell_validation(tmp_path):
    fixture(tmp_path)
    for root in ("native", "cross/B01"):
        folder = tmp_path / root
        (folder/"C02").mkdir()
        with np.load(folder/"C01/comparison.npz") as archive:
            data = dict(archive)
        if root == "cross/B01":
            data["brain"][10, 15, 17] = .6
        np.savez(folder/"C02/comparison.npz", **data)
    out = tmp_path / "meshes"
    with pytest.raises(ValueError, match="Shared generated host"):
        export(tmp_path/"native", tmp_path/"cross", out, workers=2, cases=("C01", "C02"))
    assert not out.exists()
