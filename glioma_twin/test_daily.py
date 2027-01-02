"""Daily packet tests with a small synthetic grid and an independent decoder."""
import gzip
import io
import json
import struct
import sys

import numpy as np
import pytest

from glioma_twin import daily
from glioma_twin.growth import DAYS, simulate


def decode(raw, arms):
    source = io.BytesIO(raw)
    magic, x, y, z, nx, ny, nz = struct.unpack("<4s3i3I", source.read(28))
    assert magic == b"DAY1"
    n = nx * ny * nz
    tracks = {}
    for model in arms:
        for cut in (.20, .30):
            frames = []
            bits = np.zeros(n, dtype=bool)
            for _ in range(57):
                count, = struct.unpack("<I", source.read(4))
                payload = np.frombuffer(source.read((n + 7) // 8), np.uint8)
                delta = np.unpackbits(payload, bitorder="little")
                assert not delta[n:].any()
                bits ^= delta[:n].astype(bool)
                assert count == bits.sum()
                frames.append(bits.copy().reshape(nz, ny, nx))
            tracks[model, cut] = np.stack(frames)
    assert source.read() == b""
    return (z, y, x), tracks


def fixture(folder):
    folder.mkdir(parents=True)
    mask = np.ones((8, 9, 12), dtype=bool)
    mask[0, :2] = False
    c0 = np.zeros(mask.shape, np.float32)
    c0[2:6, 2:6, 2:6] = .8
    c0[1, 0, 0] = .20
    c0[-1, -1, -1] = .30
    d = np.full_like(c0, .08)
    d[:, :, 6:] = .06
    params = dict(c0=c0, mask=mask, diffusion=d, spacing=1.)
    np.savez(folder / "case.npz", **params)
    ref = simulate(**params, **daily.PARAMS, ensemble=2, tissue_only=True)
    np.savez(folder / "comparison.npz", **ref)
    (folder / "comparison.json").write_text(json.dumps(dict(**daily.PARAMS, spacing_mm=1.)))
    return params, ref


def test_replay_round_trip_and_cli(tmp_path, monkeypatch):
    folder = tmp_path / "cross" / "B03" / "C02"
    params, ref = fixture(folder)
    exact = simulate(**params, **daily.PARAMS, ensemble=1, tissue_only=True,
                     days=tuple(range(57)))
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["daily", str(tmp_path / "cross"), str(tmp_path / "native"),
                                     str(out), "--device", "cpu", "--only", "B03-C02"])
    daily.main()
    path = out / "B03-C02.bin"
    assert not (path.stat().st_mode & 0o077)
    assert not (out.stat().st_mode & 0o077)
    initial = path.read_bytes()
    origin, tracks = decode(gzip.decompress(initial), daily.MODELS)
    for (arm, level), masks in tracks.items():
        saved = ref[arm]
        np.testing.assert_array_equal(saved, exact[arm][list(DAYS)])
        z, y, x = np.nonzero(masks.any(axis=0))
        assert np.min([z.min(), y.min(), x.min()]) >= 1
        assert np.all(np.array([z.max(), y.max(), x.max()]) < np.array(masks.shape[1:]) - 1)
        expected = exact[arm] >= np.float32(level)
        actual = np.asarray(np.nonzero(masks))
        actual[1:] += np.asarray(origin)[:, None]
        np.testing.assert_array_equal(actual, np.asarray(np.nonzero(expected)))
    with pytest.raises(FileExistsError):
        daily.main()
    monkeypatch.setattr(sys, "argv", sys.argv + ["--resume"])
    daily.main()
    assert path.read_bytes() == initial


def test_uneven_grid_boundary_and_ties():
    mask = np.ones((1, 2, 7), dtype=bool)
    vectors = np.zeros((57, mask.size), np.float32)
    vectors[0, 0] = .2
    vectors[33, -1] = .3
    vectors[:, 2] = np.nextafter(np.float32(.20), np.float32(0))
    stream = io.BytesIO()
    daily.encode(stream, mask, {"hybrid": vectors}, ("hybrid",))
    origin, tracks = decode(stream.getvalue(), ("hybrid",))
    assert origin == (-1, -1, -1)
    assert tracks["hybrid", .2].sum() == 2
    assert tracks["hybrid", .3].sum() == 1
    assert tracks["hybrid", .3][33, 1, 2, 7]
    assert tracks["hybrid", .2][0, 1, 1, 1]


def test_native_local_only_checks_all_arms_and_preserves_input(tmp_path):
    folder = tmp_path / "native" / "C01"
    fixture(folder)
    mask, vectors = daily.replay(folder, "cpu")
    daily.save(folder, tmp_path / "native-C01.bin", mask, vectors, True)
    origin, tracks = decode(gzip.decompress((tmp_path / "native-C01.bin").read_bytes()),
                            ("hybrid",))
    assert len(tracks) == 2
    assert tracks["hybrid", .2][0].sum() == 66
    vectors["regional"][14, 0] += .001
    with pytest.raises(ValueError, match="regional at day 14"):
        daily.save(folder, tmp_path / "bad.bin", mask, vectors, True)
    assert not (tmp_path / "bad.bin").exists()
    (folder / "comparison.json").write_text("{}")
    with pytest.raises(ValueError, match="incompatible archived settings"):
        daily.replay(folder, "cpu")


def test_native_all_models_keeps_paired_packet_and_uses_same_case_id(tmp_path, monkeypatch):
    fixture(tmp_path / "native" / "C01")
    fixture(tmp_path / "cross" / "B03" / "C02")
    out = tmp_path / "out"
    args = ["daily", str(tmp_path / "cross"), str(tmp_path / "native"), str(out),
            "--device", "cpu", "--only", "native-C01"]
    monkeypatch.setattr(sys, "argv", args)
    daily.main()
    paired = out / "native-C01.bin"
    original = paired.read_bytes()
    decode(gzip.decompress(original), ("hybrid",))
    monkeypatch.setattr(sys, "argv", args + ["B03-C02", "--all-native-models", "--resume"])
    daily.main()
    assert paired.read_bytes() == original
    full = (out / "patient-C01.bin").read_bytes()
    assert full == (out / "B03-C02.bin").read_bytes()
    decode(gzip.decompress(full), daily.MODELS)


def test_job_order_and_invalid_sparse_mode(tmp_path):
    queue = list(daily.jobs(tmp_path / "cross", tmp_path / "native"))
    assert [job[0] for job in queue[:11]] == [f"native-C{i:02d}" for i in range(1, 11)] + ["B03-C02"]
    assert len(queue) == len({job[0] for job in queue}) == 110
    with pytest.raises(ValueError, match="tissue_only"):
        simulate(None, None, None, 1., retain_tissue_vectors=True)
