"""Portable checks for the native seven-channel display derivatives."""
import struct
import zlib

import numpy as np
import pytest

from synthetic_twin import coupled_native as cn


def test_atlas_axes_and_quantization(tmp_path):
    z, y, x = np.indices((64,) * 3)
    sample = np.stack((z, y, x), axis=-1).astype("f") / 63
    path = tmp_path / "atlas.png"
    cn.write_atlas(path, sample)
    data = path.read_bytes()
    assert data[24:26] == bytes((16, 2))  # 16-bit RGB PNG
    n = struct.unpack(">I", data[33:37])[0]
    rows = np.frombuffer(zlib.decompress(data[41:41+n]), np.uint8).reshape(512, -1)
    assert np.all(rows[:, 0] == 0)
    image = rows[:, 1:].copy().view(">u2").reshape(512, 512, 3) / 65535
    for i, j, k in [(0, 7, 22), (14, 23, 9), (34, 27, 49), (63, 63, 63)]:
        np.testing.assert_allclose(image[(i//8)*64 + 63-j, (i%8)*64+k],
                                   sample[i, j, k], atol=0.5/65535)


def test_refuse_invalid_fields(tmp_path):
    with pytest.raises(ValueError):
        cn.write_atlas(tmp_path / "bad.png", np.full((64,64,64,3), 1.1))


def test_relocated_stage_and_light_display(tmp_path):
    pytest.importorskip("pxr.Usd")
    from pxr import Usd
    from synthetic_twin.coupled_native_render import author
    days = (0, 7)
    root = tmp_path / "source"
    (root/"fields").mkdir(parents=True)
    (root/"textures").mkdir()
    for k in ("brain", *(f"{k}{d:03}" for k in "PINEOV" for d in days)):
        (root/f"fields/{k}.vdb").touch()
    for k in ("brain", *(f"{k}{d:03}" for k in ("PIN", "EOV") for d in days)):
        (root/f"textures/{k}.png").touch()
    cn.make_stage(root, days)
    moved = root.rename(tmp_path/"moved")
    assert cn.check_stage(moved, days) == {"Display.usda": 6, "M2.usda": 19}
    author(moved)
    s = Usd.Stage.Open(str(moved / "oblique.usda"))
    assert s.GetPrimAtPath("/World").GetVariantSet("view").GetVariantSelection() == "Oblique"
    (moved/"textures/PIN007.png").rename(moved/"removed.png")
    with pytest.raises(ValueError, match="PIN007"):
        cn.check_stage(moved, days)
