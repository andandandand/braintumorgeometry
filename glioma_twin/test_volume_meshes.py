"""Private-data-free integration checks for the 3D geometry pipeline."""
import gzip
import json
import struct

import numpy as np
import pytest

pytest.importorskip("scipy")
pytest.importorskip("skimage")

if __package__:
    from . import volume_meshes as meshes
else:
    import volume_meshes as meshes


def _fixture(root, brain="B01", case="C01", center=15, bad_count=False):
    cell = root / brain / case
    cell.mkdir(parents=True)
    z, y, x = np.indices((28, 32, 36))
    mask = ((x - 18) / 16)**2 + ((y - 16) / 14)**2 + ((z - 14) / 12)**2 <= 1
    distance = np.sqrt((x - center)**2 + (y - 12)**2 + (z - 10)**2)
    labels = ((distance < 4) & mask).astype("u1")
    field = np.stack([np.clip(1 - distance / (4 + t * .5), 0, 1) * mask
                      for t in range(5)]).astype("f")
    cutoffs = np.array([.1, .2, .3, .5])
    volume = [np.count_nonzero(field[-1] >= np.float32(v)) / 1000 for v in cutoffs]
    if bad_count:
        volume[1] += .001
    np.savez_compressed(cell / "comparison.npz", brain=mask.astype("f"), mask=mask,
                        labels=labels, c0=field[0], days=np.array(meshes.DAYS),
                        spacing=1., cutoffs=cutoffs, last_day_volume_ml=np.array([[volume]*3]),
                        regional_last_day_ml=np.array([volume]),
                        **{name: field for name in meshes.FIELDS})
    return field


def test_surface_output_and_canonical_axes(tmp_path):
    source, dest = tmp_path / "source", tmp_path / "output"
    field = _fixture(source)
    _fixture(source, case="C02", center=17)
    assert meshes.export(source, dest, ["B01"], ["C01", "C02"]) == dict(placements=2, packets=5)
    assert not dest.stat().st_mode & 0o077
    assert all(not path.stat().st_mode & 0o077 for path in dest.iterdir())
    metadata = json.loads((dest / "metadata.json").read_text())
    assert metadata["C01"]["center"] == [15, 12, 10]
    assert metadata["B01"]["shape"] == [36, 32, 28]
    assert len(metadata["B01-C01"]["counts"]) == 10
    assert len(metadata["B01-C02"]["counts"]) == 4
    for i, day in enumerate(meshes.DAYS):
        for k in (20, 30):
            expected = int((field[i] >= np.float32(k / 100)).sum())
            assert metadata["B01-C01"]["counts"][f"{day}:{k}"] == [expected] * 4
    raw = gzip.decompress((dest / "C01.bin").read_bytes())
    model, day, cutoff, nv, nf = struct.unpack_from("<5I", raw)
    assert (model, day, cutoff) == (1, 0, 0)
    points = np.frombuffer(raw, "<u2", 3 * nv, 20).reshape(-1, 3) / 128
    np.testing.assert_allclose((points.min(0) + points.max(0)) / 2, [15, 12, 10])
    delta = np.frombuffer(raw, "<u2", 3 * nf, 20 + nv*6)
    faces = np.cumsum(delta, dtype="<u2").reshape(-1, 3)
    a, b, c = points[faces].transpose(1, 0, 2)
    assert (a * np.cross(b, c)).sum() > 0
    with pytest.raises(ValueError, match="new mesh directory"):
        meshes.export(source, dest, ["B01"], ["C01"])


def test_archive_checks_do_not_publish_partial_packets(tmp_path):
    source, dest = tmp_path / "source", tmp_path / "output"
    _fixture(source)
    _fixture(source, brain="B02", center=16)
    with pytest.raises(ValueError, match="shared input"):
        meshes.export(source, dest, ["B01", "B02"], ["C01"])
    assert not dest.exists()
    _fixture(source, case="C02", bad_count=True)
    with pytest.raises(ValueError, match="volume mismatch"):
        meshes.export(source, dest, ["B01"], ["C02"])
    assert not dest.exists()
    with pytest.raises(ValueError, match="Invalid brain"):
        meshes.export(source, dest, ["../other"], ["C01"])


def test_volume_usd_interoperability(tmp_path):
    pytest.importorskip("pxr")
    if __package__:
        from . import volume_usd
    else:
        import volume_usd
    source, dest = tmp_path / "source", tmp_path / "output"
    _fixture(source, case="C02")
    meshes.export(source, dest, ["B01"], ["C02"], playback=True)
    samples = volume_usd.read_meshes(dest / "B01-C02.bin")
    assert set(samples) == {(m, d, k) for m in (3, 4, 5, 6)
                            for d in (7, 14, 28, 56) for k in (20, 30)}
    result = volume_usd.export(dest, tmp_path / "example.usdc", ["B01"], ["C02"], playback=True)
    assert (result["views"], result["frames"]) == (8, 40)
