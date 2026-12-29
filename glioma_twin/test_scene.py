"""Portable scientific scene checks using an asymmetric, entirely synthetic brain."""
from pathlib import Path
import os
import subprocess
import sys

import numpy as np
from pxr import Usd, UsdGeom, UsdRender, UsdShade


def _fixture(directory, days=(0, 7, 14, 28, 56)):
    z, y, x = np.indices((19, 27, 35))
    mask = ((z-9)/8)**2 + ((y-13)/12)**2 + ((x-17)/16)**2 < 1
    r = np.sqrt((z-10)**2 + (y-16)**2 + (x-23)**2)
    c0 = (r < 3.5).astype("f")
    fk = np.array([r < 3.5 + i/2 for i in range(len(days))], dtype="f") * mask
    path = directory / "synthetic.npz"
    np.savez(path, mask=mask, brain=mask*.8, labels=c0.astype("u1"), c0=c0,
             spacing=1.5, days=days, fk=fk, hybrid=np.repeat(c0[None], len(days), axis=0))
    return path


def test_portable_scene_preserves_physical_orientation_and_held_snapshots(tmp_path):
    target = tmp_path / "bundle" / "compare.usdc"
    result = subprocess.run([sys.executable, str(Path(__file__).with_name("scene.py")),
                             "--input", str(_fixture(tmp_path)), "--out", str(target)],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    if os.name == "posix":
        assert all(p.stat().st_mode & 0o077 == 0 for p in target.parent.rglob("*"))
    target.parent.rename(tmp_path / "moved")
    stage = Usd.Stage.Open(str(tmp_path / "moved" / target.name))
    assert UsdGeom.GetStageMetersPerUnit(stage) == .001
    assert stage.GetStartTimeCode() == 0 and stage.GetEndTimeCode() == 56
    cam = UsdGeom.Camera.Get(stage, "/World/Camera")
    assert cam.GetProjectionAttr().Get() == "orthographic"
    assert np.isclose(cam.GetHorizontalApertureAttr().Get() /
                      cam.GetVerticalApertureAttr().Get(), 16/9)
    product = UsdRender.Product.Get(stage, "/Render/Camera")
    assert product and product.GetCameraRel().GetTargets() == [cam.GetPath()]
    assert tuple(product.GetResolutionAttr().Get()) == (1920, 1080)
    for surface in ("Front", "Anatomy"):
        material = UsdShade.Shader.Get(stage, f"/World/Looks/{surface}/Surface")
        # A soft emissive floor keeps shadowed cut faces visible on a dark stage.
        assert min(material.GetInput("emissiveColor").Get()) > 0
    channels = product.GetOrderedVarsRel().GetTargets()
    assert [str(p) for p in channels] == ["/Render/Camera/LdrColor"]
    assert UsdRender.Var.Get(stage, channels[0]).GetSourceNameAttr().Get() == "LdrColor"
    textures = [UsdShade.Shader(p).GetInput("file").Get() for p in stage.Traverse()
                if p.IsA(UsdShade.Shader) and UsdShade.Shader(p).GetInput("file")]
    assert textures and all(not Path(t.path).is_absolute() and Path(t.resolvedPath).is_file()
                            for t in textures)
    # A cached field must never blend into an unrelated triangulation.
    frames = stage.GetPrimAtPath("/World/Snapshots").GetChildren()
    for t, day in [(0, 0), (6.99, 0), (7, 7), (15, 14), (55.9, 28), (56, 56)]:
        visible = [p.GetName() for p in frames if UsdGeom.Imageable(p).ComputeVisibility(t) != "invisible"]
        assert visible == [f"Day{day}"]
    def surface(day, model):
        obj = UsdGeom.Mesh.Get(stage, f"/World/Snapshots/Day{day}/{model}/Tumor")
        return np.array(obj.GetPointsAttr().Get())
    p = surface(0, "Fisher")
    # x=23 relative to x=17 at 1.5 mm. The array's right-hand lesion is on the right.
    assert np.isclose((p[:, 0].min()+p[:, 0].max())/2, 9.0)
    assert np.ptp(surface(56, "Fisher")[:, 0]) > np.ptp(p[:, 0])
    np.testing.assert_array_equal(surface(56, "Hybrid"), p)


def test_rejects_ambiguous_time_axis(tmp_path):
    from glioma_twin.scene import export_scene
    import pytest
    with pytest.raises(ValueError, match="days"):
        export_scene(_fixture(tmp_path, (0, 7, 7)), tmp_path / "bad.usdc")
