"""Portable synthetic VDB tests. OpenVDB and USD can run in separate interpreters."""

import shutil

import numpy as np
import pytest

from synthetic_twin import native


def test_oxygen_display_cast_only():
    data = {"O": np.full((64,) * 3, 0.1, dtype=np.float64)}
    assert native.read_source(data, "O").dtype == np.float32
    assert data["O"].dtype == np.float64
    with pytest.raises(ValueError):
        native.read_source({"E": data["O"]}, "E")


def test_vdb_roundtrip_and_landmark(tmp_path):
    try:
        native.openvdb()
    except ImportError:
        pytest.skip("OpenVDB bindings unavailable")
    src = tmp_path / "full.npz"
    fields = {key: np.zeros((64, 64, 64), dtype="f") for key in native.KEYS}
    fields["marker"] = np.zeros((64, 64, 64), dtype="u1")
    fields["marker"][45:49, 41:45, 7:11] = 1
    for key, value in zip(("E", "E2", "E4"), (1, .75, .875)):
        fields[key][34, 27, 49] = value
    np.savez(src, **fields)
    native.write_grids(src, tmp_path)
    assert native.check_grids(src, tmp_path)["E2"] == .75
    fields["E2"][20, 2, 1] = .25
    np.savez(src, **fields)
    with pytest.raises(ValueError, match="E2"):
        native.check_grids(src, tmp_path)


def test_stage_relocation(tmp_path):
    pytest.importorskip("pxr.UsdVol")
    # Path resolution only. The independent grid check reads real VDB content.
    root = tmp_path / "initial"
    (root / "fields").mkdir(parents=True)
    for key in native.KEYS:
        (root / "fields" / f"{key}.vdb").touch()
    native.write_stage(root)
    moved = tmp_path / "moved"
    shutil.move(root, moved)
    assert native.check_stage(moved)["days"] == [0, 7]
    (moved / "fields/E2.vdb").rename(moved / "fields/absent.vdb")
    with pytest.raises(ValueError, match="E2"):
        native.check_stage(moved)


def test_mdl_volume_texture_inputs(tmp_path):
    Usd = pytest.importorskip("pxr.Usd")
    from synthetic_twin.native_rtx import write_probe

    field = np.zeros((64,) * 3, dtype="f")
    field[29:39, 21:35, 29:47] = .5
    src = tmp_path / "source.npz"
    np.savez(src, E=field, E2=field * .75)
    write_probe(src, tmp_path, ["M2_E"])
    stage = Usd.Stage.Open(str(tmp_path / "rtx.usda"))
    box = stage.GetPrimAtPath("/World/M2_E")
    assert tuple(box.GetAttribute("xformOp:translate").Get()) == (6, -4, 2)
    assert tuple(box.GetAttribute("xformOp:scale").Get()) == (18, 14, 10)
    assert box.GetAttribute("primvars:isVolume").Get()
    shader = stage.GetPrimAtPath("/World/M2_E/Material/Shader")
    paths = shader.GetAttribute("inputs:volume_density_texture")
    assert [paths.Get(t).path for t in (0, 7)] == ["fields/E.vdb", "fields/E2.vdb"]
