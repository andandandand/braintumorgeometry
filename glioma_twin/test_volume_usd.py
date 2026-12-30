"""Private-data-free checks of the transparent, complete 3D OpenUSD workflow."""
import gzip
import struct

import numpy as np
import pytest

pytest.importorskip("pxr")

if __package__:
    from . import volume_usd as scene
else:
    import volume_usd as scene


def _record(kind, day=0, cutoff=0, shift=0, large=False):
    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], "f")
    if large:
        vertices = np.resize(vertices, (65537, 3))
    vertices = ((vertices + shift) * 128).astype("<u2")
    first = len(vertices) - 1 if large else 0
    faces = np.array([[first, 2, 1], [first, 1, 3], [first, 3, 2], [1, 2, 3]],
                     dtype="<u4" if large else "<u2")
    indices = faces.ravel().copy()
    indices[1:] = indices[1:] - indices[:-1]
    packet = struct.pack("<5I", kind, day, cutoff, len(vertices), len(faces)) + vertices.tobytes()
    if large:
        packet += bytes(-len(packet) % 4)
    packet += indices.tobytes()
    return packet + bytes(-len(packet) % 4)


def _fixture(root):
    for i, b in enumerate(("B01", "B02")):
        (root / f"{b}.bin").write_bytes(gzip.compress(_record(0, shift=i)))
        for j, c in enumerate(("C01", "C02")):
            refs = _record(1, shift=j) + b"".join(_record(2, 0, k, shift=k) for k in (20, 30))
            (root / f"{c}.bin").write_bytes(gzip.compress(refs))
            values = b"".join(_record(m, t, k, shift=m + t + k + 5*i + 10*j)
                              for m in (3, 4, 5, 6) for t in (7, 14, 28, 56) for k in (20, 30))
            (root / f"{b}-{c}.bin").write_bytes(gzip.compress(values))


@pytest.mark.parametrize("playback", [False, True])
def test_export(tmp_path, playback):
    _fixture(tmp_path)
    dest = tmp_path / "study.usdc"
    result = scene.export(tmp_path, dest, ["B01", "B02"], ["C01", "C02"], playback)
    assert result["views"] == 32
    assert result["frames"] == (160 if playback else 32)
    assert dest.stat().st_mode & 0o077 == 0
    stage = scene.Usd.Stage.Open(str(dest))
    assert stage.GetDefaultPrim().GetVariantSet("brainOpacity").GetVariantSelection() == "glass18"
    assert all(prim.GetName() != "Slice" for prim in stage.Traverse())
    (tmp_path / "C01.bin").write_bytes(gzip.compress(b"bad"))
    previous = dest.read_bytes()
    with pytest.raises(ValueError, match="header"):
        scene.export(tmp_path, dest, ["B01"], ["C01"], playback)
    assert dest.read_bytes() == previous


def test_large_indices_and_alignment(tmp_path):
    pack = tmp_path / "B01.bin"
    pack.write_bytes(gzip.compress(_record(0, large=True) + _record(1)))
    data = scene.read_meshes(pack)
    assert data[0, 0, 0][1].max() == 65536
    assert data[1, 0, 0][1].max() == 3
    pack.write_bytes(gzip.compress(_record(0) * 2))
    with pytest.raises(ValueError, match="Invalid mesh record"):
        scene.read_meshes(pack)
