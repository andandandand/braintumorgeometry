"""Small procedurally generated cross-over scenes. No case files or GPU required."""
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from PIL import Image, ImageDraw
from pxr import Usd, UsdGeom, UsdShade
import pytest

from glioma_twin.test_scene import _fixture


def _cell(root, brain, case):
    folder = root / brain / case
    folder.mkdir(parents=True)
    with np.load(_fixture(folder, randomized=True, regional=True)) as src:
        data = dict(src)
    data["hybrid"][-1] *= .25
    np.savez(folder / "comparison.npz", **data)
    return folder


def test_single_cell_cli_is_private_and_contains_both_thresholds(tmp_path):
    folder = _cell(tmp_path, "B09", "C03")
    result = subprocess.run([sys.executable, str(Path(__file__).with_name("anatomy_scene.py")),
                             "export", str(tmp_path), "B09", "C03"], text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    views = folder / "omniverse"
    assert len(list(views.rglob("*.png"))) == 50
    assert all(p.stat().st_mode & 0o077 == 0 for p in views.rglob("*"))
    for name in ("comparison", "threshold-030"):
        stage = Usd.Stage.Open(str(views / f"{name}.usdc"))
        world = stage.GetDefaultPrim()
        assert world.GetAttribute("comparison:brain").Get() == "B09"
        assert world.GetAttribute("comparison:case").Get() == "C03"
        assert bool(stage.GetPrimAtPath("/World/Snapshots/Day56/Hybrid/Tumor")) == (name == "comparison")


def test_crossed_master_and_visible_labels(tmp_path, monkeypatch):
    from glioma_twin import anatomy_scene as scene

    labels = []
    draw = ImageDraw.ImageDraw.text
    def track(self, xy, text, *args, **kwargs):
        if "B0" in text:
            labels.append(text)
        return draw(self, xy, text, *args, **kwargs)
    monkeypatch.setattr(ImageDraw.ImageDraw, "text", track)
    brains, cases = ("B01", "B02"), ("C01", "C10")
    root = tmp_path / "source-private"
    for brain in brains:
        for case in cases:
            _cell(root, brain, case)
            scene.export(root, brain, case)
            assert all(brain in line and case in line for line in labels[-10:])
    assert len(labels) == 40
    report = scene.compose(root, brains=brains, cases=cases)
    assert (report["variants"], report["snapshots"], report["textures"]) == (8, 40, 200)
    root = root.rename(tmp_path / "moved")
    master = root / "anatomy.usda"
    assert "source-private" not in master.read_text() and master.stat().st_mode & 0o077 == 0
    stage = Usd.Stage.Open(str(master))
    assert stage.GetTimeCodesPerSecond() == 7 and stage.GetEndTimeCode() == 56
    assert stage.GetMetadata("renderSettingsPrimPath") == "/Render/Settings"
    world = stage.GetDefaultPrim()
    names = ("brain", "case", "cutoff")
    def selections():
        return tuple(world.GetVariantSet(n).GetVariantSelection() for n in names)
    assert selections() == ("B01", "C01", "low020")
    for which, value, expected in [
        ("cutoff", "high030", ("B01", "C01", "high030")),
        ("case", "C10", ("B01", "C10", "high030")),
        ("brain", "B02", ("B02", "C10", "high030")),
        ("cutoff", "low020", ("B02", "C10", "low020")),
        ("brain", "B01", ("B01", "C10", "low020")),
    ]:
        assert world.GetVariantSet(which).SetVariantSelection(value)
        assert selections() == expected
        brain, case, cutoff = expected
        folder = "comparison_assets" if cutoff == "low020" else "threshold-030_assets"
        tex = UsdShade.Shader.Get(stage, "/World/Looks/Caption28/Texture").GetInput("file").Get()
        assert Path(tex.resolvedPath) == root/brain/case/"omniverse"/folder/"Caption28.png"
        assert UsdGeom.Imageable(stage.GetPrimAtPath("/World/Snapshots/Day28")).ComputeVisibility(49) == "inherited"


def test_reject_crossed_sources_and_missing_views_before_publication(tmp_path):
    from glioma_twin import anatomy_scene as scene

    with pytest.raises(ValueError):
        scene.export(tmp_path, "raw-name", "C01")
    folder = _cell(tmp_path, "B01", "C01")
    scene.export(tmp_path, "B01", "C01")
    with pytest.raises(ValueError, match="B02"):
        scene.compose(tmp_path, brains=("B01", "B02"), cases=("C01",))
    shutil.copytree(folder / "omniverse", tmp_path/"B02"/"C01"/"omniverse")
    with pytest.raises(ValueError, match="B02"):
        scene.compose(tmp_path, brains=("B01", "B02"), cases=("C01",))
    assert not (tmp_path/"anatomy.usda").exists()


def test_renderer_reuses_runtime_updates_time_and_resumes(tmp_path, monkeypatch):
    from glioma_twin import anatomy_render as render

    cell = tmp_path/"B04"/"C02"
    (cell/"omniverse").mkdir(parents=True)
    for name in ["comparison", "threshold-030"]:
        (cell/"omniverse"/(name+".usdc")).touch()
    renderer, stage, population = Mock(), Mock(), Mock()
    runtime = SimpleNamespace(Renderer=Mock(return_value=renderer), RendererConfig=Mock())
    stages = SimpleNamespace(Stage=Mock(return_value=stage), Scope=Mock(), population=population)
    monkeypatch.setitem(sys.modules, "ovrtx", runtime)
    monkeypatch.setitem(sys.modules, "ovstage", stages)
    rgb = np.zeros((1080, 1920, 3), "u1")
    rgb[150:500] = 100
    monkeypatch.setattr(render, "capture", Mock(return_value=rgb))
    args = [str(tmp_path), "--brains", "B04", "--cases", "C02", "--days", "7", "56", "--passes", "3"]
    render.main(args)
    assert runtime.Renderer.call_count == 1 and renderer.destroy.call_count == 1
    assert renderer.attach_ovstage.call_count == renderer.detach_ovstage.call_count == stage.destroy.call_count == 2
    assert [c.kwargs["time"] for c in population.open_usd.call_args_list] == [1, 1]
    assert [c.kwargs["time"] for c in population.update_from_usd_time.call_args_list] == [8, 8]
    assert [call.args[2] for call in render.capture.call_args_list] == [3]*4
    pngs = list(cell.glob("frames-*/day-*.png"))
    assert len(pngs) == 4 and all(p.stat().st_mode & 0o077 == 0 for p in pngs)
    render.main(args+["--resume"])
    assert runtime.Renderer.call_count == 1
    bad = cell/"frames-threshold-030"/"day-56.png"
    bad.write_bytes(b"partial")
    render.main(args+["--resume"])
    assert runtime.Renderer.call_count == 2 and render.capture.call_count == 5
    assert population.open_usd.call_args.kwargs["time"] == 8
    with Image.open(bad) as frame:
        assert frame.size == (1920, 1080)


def test_cropping_preserves_interpolation_on_cut_and_domain_boundaries():
    from glioma_twin.scene import _cut_surface, _surface

    z, y, x = np.indices((19, 31, 27))
    # A smooth lesion cropped through two interior planes touches the right edge.
    field = np.exp(-((z-10)**2 + (y-12)**2 + (x-25)**2)/16).astype("f")
    cut = field.copy()
    cut[:9] = 0
    cut[:, :11] = 0
    origin = np.array([13, 15, 9])
    for level in (.20, .30):
        expected = _surface(cut, level, origin, 1.5)
        actual = _cut_surface(field, 9, 11, level, origin, 1.5)
        for a, b in zip(actual, expected):
            np.testing.assert_allclose(a, b, atol=1e-5)


def test_fresh_renderer_uses_one_subprocess_per_selected_stage(tmp_path, monkeypatch):
    from glioma_twin import anatomy_render as render

    cell = tmp_path/"B10"/"C10"/"omniverse"
    cell.mkdir(parents=True)
    for name in ("comparison", "threshold-030"):
        (cell/(name+".usdc")).touch()
    spawn = Mock()
    monkeypatch.setattr(render.subprocess, "run", spawn)
    render.main([str(tmp_path), "--brains", "B10", "--cases", "C10", "--fresh-renderer"])
    assert spawn.call_count == 2
    for call, cutoff in zip(spawn.call_args_list, ("020", "030")):
        command = call.args[0]
        assert "--fresh-renderer" not in command and call.kwargs["check"]
        assert command[command.index("--cutoffs")+1] == cutoff and command[-2:] == ["--days", "56"]
