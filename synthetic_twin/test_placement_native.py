"""Public tests use constructed arrays only."""
import struct
import zlib

import numpy as np
import pytest

from synthetic_twin import placement_native as pn


def test_atlas_160_last_row_and_left_right(tmp_path):
    rgb = np.zeros((160,160,160,3), np.float32)
    points = [(0,0,0), (1,52,119), (16,103,7), (159,159,159)]
    for i, p in enumerate(points):
        rgb[p] = (.1+.1*i, .4, .9)
    target = tmp_path / "atlas.png"
    pn.atlas(target, rgb)
    raw = target.read_bytes()
    assert struct.unpack(">IIBB",raw[16:26]) == (2560,1600,16,2)
    length = struct.unpack(">I",raw[33:37])[0]
    scanlines = np.frombuffer(zlib.decompress(raw[41:41+length]),np.uint8).reshape(1600,-1)
    image = scanlines[:,1:].copy().view(">u2").reshape(1600,2560,3)
    for z,y,x in points:
        decoded = image[160*(z//16)+159-y, 160*(z%16)+x]/65535
        np.testing.assert_allclose(decoded,rgb[z,y,x],atol=.51/65535)
    rgb[3,3,3] = 4.
    with pytest.raises(ValueError):
        pn.atlas(tmp_path / "bad.png",rgb)


def test_offset_geometry_and_portable_material(tmp_path):
    pytest.importorskip("pxr.Usd")
    from pxr import Usd
    path = tmp_path / "stage"
    (path/"textures").mkdir(parents=True)
    for name in ("brain", "PIN000", "EOV000", "PIN056", "EOV056"):
        (path/"textures"/(name+".png")).touch()
    origin = np.array([-85., -74., -50.])
    labels = np.zeros((160,)*3, "u1")
    labels[66:70, 52:62, 90:96] = 1
    geom = pn.geometry(origin, labels)
    assert np.allclose(geom["center"], [-5.5, 5.5, 29.5])
    assert np.allclose(geom["target"], [7.5, -17.5, 17.5])
    pn.author(path, geom, (0,56))
    moved = path.rename(tmp_path/"moved")
    pn.verify(moved)
    stage = Usd.Stage.Open(str(moved / "Core.usda"))
    assert stage.GetAttributeAtPath(pn.SHADER+"clip_z").Get() == 17.5
    assert stage.GetPrimAtPath("/World").GetVariantSet("view").GetVariantSelection() == "Core"
    (moved/"textures/PIN056.png").rename(moved/"removed.png")
    with pytest.raises(ValueError):
        pn.verify(moved)


def test_missing_alignment_rejected():
    with pytest.raises(ValueError):
        pn.geometry(np.array([1, np.nan, 3]), np.ones((160,)*3,"u1"))
    with pytest.raises(ValueError):
        pn.geometry(np.zeros(3), np.zeros((160,)*3,"u1"))


def test_native_projection_is_sensitive_to_reflection():
    n = np.zeros((160,)*3, "f")
    n[63:75, 58:62, 98:102] = .45
    expected = np.zeros((512,512))
    expected[310:322, 310:322] = 100
    center = pn.baseline_centroid(n)
    assert np.max(np.abs(center-pn.projected_centroid(expected,512))) < 2
    assert np.max(np.abs(center-pn.projected_centroid(expected[:,::-1],512))) > 50
    assert np.max(np.abs(center-pn.projected_centroid(expected[::-1],512))) > 50


def test_stale_texture_window_and_retry(tmp_path):
    image = pytest.importorskip("PIL.Image")
    import json
    directory = tmp_path / "Evidence" / "Placement"
    directory.mkdir(parents=True)
    schedule = [(i,f"day{i:03}") for i in range(5)]

    def write_frames(target,values):
        target.mkdir(parents=True,exist_ok=True)
        for i,v in enumerate(values):
            image.fromarray(np.full((8,8,3),v,np.uint8)).save(target/f"day{i:03}.png")
        stats = {"frames":{name:{"time":i} for i,name in schedule}}
        (target/"frames.json").write_text(json.dumps(stats))

    write_frames(directory,[10,210,210,13,14])
    assert pn.bad_window(directory,schedule)==(0,3)

    def recapture(target,selected):
        assert selected == schedule[:4]
        write_frames(target,[10,11,12,13])

    pn.stabilize(directory,schedule,recapture)
    assert pn.bad_window(directory,schedule) is None
    assert json.loads((directory/"frames.json").read_text())["warm_up_retry"]["dates"]==[1,2]
    write_frames(directory,[10,210,210,13,14])
    with pytest.raises(ValueError,match="bracket"):
        pn.stabilize(directory,schedule,lambda t,_:write_frames(t,[9,11,12,13]))
