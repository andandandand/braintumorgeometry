"""Portable scientific scene checks using an asymmetric, entirely synthetic brain."""
from pathlib import Path
import os
import subprocess
import sys

import numpy as np
import pytest
from PIL import Image, ImageDraw
from pxr import Usd, UsdGeom, UsdRender, UsdShade


def _fixture(directory, days=(0, 7, 14, 28, 56), *, randomized=False, regional=False):
    z, y, x = np.indices((19, 27, 35))
    mask = ((z-9)/8)**2 + ((y-13)/12)**2 + ((x-17)/16)**2 < 1
    r = np.sqrt((z-10)**2 + (y-16)**2 + (x-23)**2)
    c0 = (r < 3.5).astype("f")
    fk = np.array([r < 3.5 + i/2 for i in range(len(days))], dtype="f") * mask
    optional = {}
    if randomized:
        optional["randomized"] = np.array([r < 3.5 - i/4 for i in range(len(days))], dtype="f")
    if regional:
        optional["regional"] = np.array([r < 3.5 + i/4 for i in range(len(days))], dtype="f")
    path = directory / "synthetic.npz"
    np.savez(path, mask=mask, brain=mask*.8, labels=c0.astype("u1"), c0=c0,
             spacing=1.5, days=days, fk=fk, hybrid=np.repeat(c0[None], len(days), axis=0), **optional)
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
    assert not stage.GetPrimAtPath("/World/Snapshots/Day56/Randomized")


@pytest.mark.parametrize("regional, centers, max_width", [
    (False, (320, 960, 1600), 530),
    (True, (240, 720, 1200, 1680), 390),
])
def test_controls_share_scale_orientation_and_distinct_trajectories(tmp_path, regional, centers, max_width):
    from glioma_twin.scene import export_scene

    source = _fixture(tmp_path, randomized=True, regional=regional)
    target = tmp_path / "compare.usdc"
    export_scene(source, target)
    stage = Usd.Stage.Open(str(target))
    cam = UsdGeom.Camera.Get(stage, "/World/Camera")
    width = UsdRender.Product.Get(stage, "/Render/Camera").GetResolutionAttr().Get()[0]
    px_per_mm = 10*width/cam.GetHorizontalApertureAttr().Get()
    panels = ("Fisher", "Hybrid", "Randomized") + (("Regional",) if regional else ())
    assert [p.GetName() for p in stage.GetPrimAtPath("/World/Anatomy").GetChildren()] == list(panels)
    initial, final = [], []
    for model, x_center in zip(panels, centers):
        base = UsdGeom.Xform.Get(stage, f"/World/Anatomy/{model}")
        assert base
        at = np.array(base.GetLocalTransformation())
        assert np.isclose(width/2 + at[3, 0]*px_per_mm, x_center)
        # Rigidly align every section with the corresponding anatomy.
        np.testing.assert_allclose(at[:3, :3].T @ at[:3, :3], np.eye(3), atol=1e-6)
        for day, measured in [(0, initial), (56, final)]:
            path = f"/World/Snapshots/Day{day}/{model}"
            np.testing.assert_allclose(UsdGeom.Xform.Get(stage, path).GetLocalTransformation(), at)
            slab = np.array(UsdGeom.Mesh.Get(stage, path+"/Slice").GetPointsAttr().Get())
            assert np.ptp(slab[:, 0]) * px_per_mm < max_width
            tumor = np.array(UsdGeom.Mesh.Get(stage, path+"/Tumor").GetPointsAttr().Get())
            measured.append(np.ptp(tumor[:, 0]))
    assert len(set(initial)) == 1
    assert final[0] > final[1] > final[2]  # Expanded, held fixed and shrunk.
    if regional:
        assert final[0] > final[3] > final[1]
    # Inspect the scale in the actual caption independently of the camera.
    with Image.open(tmp_path / "compare_assets" / "Caption56.png") as img:
        ticks = np.all(np.asarray(img)[942:955, 1630:] > 210, axis=(0, 2))
    assert abs(np.ptp(np.flatnonzero(ticks))-2 - (20 if regional else 5)*px_per_mm) <= 1


def test_four_panel_labels_explain_matching_and_compare_local_with_regional(monkeypatch):
    from glioma_twin.scene import _plate

    labels = []
    draw_text = ImageDraw.ImageDraw.text
    def record(draw, xy, text, *args, **kwargs):
        labels.append(text)
        return draw_text(draw, xy, text, *args, **kwargs)
    monkeypatch.setattr(ImageDraw.ImageDraw, "text", record)
    plate = _plate([0, 56], 1, [67.26, 71.22, 71.89, 70.99], 2.5)
    assert plate.size == (1920, 1080)
    for title in ("Day 56", "Fisher–Kolmogorov", "FK + local CA", "Global rate match",
                  "Regional rate match", "67.3 mL", "71.2 mL", "71.9 mL", "71.0 mL"):
        assert title in labels
    assert any("same shuffled" in s and "8 regions" in s for s in labels)
    assert any("Local − regional" in s and "+0.23 mL" in s for s in labels)


def test_regional_requires_global_control(tmp_path):
    from glioma_twin.scene import export_scene

    with pytest.raises(ValueError, match="randomized"):
        export_scene(_fixture(tmp_path, regional=True), tmp_path / "bad.usdc")


def test_rejects_ambiguous_time_axis(tmp_path):
    from glioma_twin.scene import export_scene
    with pytest.raises(ValueError, match="days"):
        export_scene(_fixture(tmp_path, (0, 7, 7)), tmp_path / "bad.usdc")


def test_cohort_cutoff_controls_surface_texture_label_and_count(tmp_path, monkeypatch):
    from glioma_twin import scene

    labels = []
    draw_text = ImageDraw.ImageDraw.text
    def record(draw, xy, text, *args, **kwargs):
        labels.append(text)
        return draw_text(draw, xy, text, *args, **kwargs)
    monkeypatch.setattr(ImageDraw.ImageDraw, "text", record)
    source = _fixture(tmp_path, randomized=True, regional=True)
    with np.load(source) as src:
        fields = {k: src[k] for k in src.files}
    fields["hybrid"] *= .25
    np.savez(source, **fields)
    for cutoff, name in ((.20, "lo"), (.30, "hi")):
        target = tmp_path / (name + ".usdc")
        labels.clear()
        scene.export_scene(source, target, level=cutoff, case="C07")
        stage = Usd.Stage.Open(str(target))
        assert bool(stage.GetPrimAtPath("/World/Snapshots/Day56/Hybrid/Tumor")) == (cutoff == .20)
        assert f"Density ≥ {cutoff:.2f}" in labels and any("C07" in s for s in labels)
        assert ("0.0 mL" in labels) == (cutoff == .30)
    a, b = [np.array(Image.open(tmp_path / (s+"_assets") / "Hybrid56.png")) for s in ("lo","hi")]
    assert not np.array_equal(a,b)
    with pytest.raises(ValueError):
        scene.export_scene(source, target, level=.2, case="private identifier")
