"""Portable variant tests using miniature four-panel scenes and synthetic data."""
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
from pxr import Sdf, Usd, UsdGeom, UsdRender, UsdShade
import pytest

from glioma_twin.scene import export_scene
from glioma_twin.test_scene import _fixture


@pytest.fixture(scope="module")
def template(tmp_path_factory):
    directory = tmp_path_factory.mktemp("synthetic")
    source = _fixture(directory, randomized=True, regional=True)
    with np.load(source) as src:
        fields = dict(src)
    fields["hybrid"] *= .25  # The 0.30 variant has no hybrid tumor mesh.
    np.savez(source, **fields)
    out = directory / "views"
    for level, stem in ((.20, "comparison"), (.30, "threshold-030")):
        export_scene(source, out / f"{stem}.usdc", level=level, case="C01")
    return out


@pytest.fixture
def bundle(template, tmp_path):
    root = tmp_path / "source-12345"
    for i in range(1, 11):
        shutil.copytree(template, root / f"C{i:02d}" / "omniverse")
    return root


def test_portable_master_switches_case_and_threshold_independently(bundle):
    proc = subprocess.run([sys.executable, str(Path(__file__).with_name("cohort_scene.py")), str(bundle)],
                          text=True, capture_output=True)
    assert proc.returncode == 0, proc.stderr
    counts = json.loads(proc.stdout)
    assert counts["variants"] == 20 and counts["textures"] == 500
    assert counts["snapshots"] == 100
    moved = bundle.rename(bundle.parent / "moved")
    master = moved / "cohort.usda"
    assert master.stat().st_mode & 0o077 == 0
    assert "source-12345" not in master.read_text() + proc.stdout
    stage = Usd.Stage.Open(str(master))
    assert stage.GetStartTimeCode() == 0 and stage.GetEndTimeCode() == 56
    assert stage.GetFramesPerSecond() == stage.GetTimeCodesPerSecond() == 7
    assert UsdGeom.GetStageMetersPerUnit(stage) == .001 and UsdGeom.GetStageUpAxis(stage) == "Z"
    world = stage.GetDefaultPrim()
    assert world.GetPath() == "/World"
    cases, cut = world.GetVariantSet("case"), world.GetVariantSet("threshold")
    assert (cases.GetVariantSelection(), cut.GetVariantSelection()) == ("C01", "low020")
    assert cases.GetVariantNames() == [f"C{i:02d}" for i in range(1, 11)]
    assert set(cut.GetVariantNames()) == {"low020", "high030"}
    product = UsdRender.Product.Get(stage, "/Render/Camera")
    assert product.GetCameraRel().GetTargets() == [Sdf.Path("/World/Camera")]
    assert product.GetOrderedVarsRel().GetTargets() == [Sdf.Path("/Render/Camera/LdrColor")]
    assert stage.GetMetadata("renderSettingsPrimPath") == "/Render/Settings"
    # Change one selection at a time. The other and the held day must survive.
    for which, value, code, stem in [
        (cut, "high030", "C01", "threshold-030"), (cases, "C10", "C10", "threshold-030"),
        (cut, "low020", "C10", "comparison"), (cases, "C04", "C04", "comparison")]:
        assert which.SetVariantSelection(value)
        day = "/World/Snapshots/Day28"
        assert UsdGeom.Imageable(stage.GetPrimAtPath(day)).ComputeVisibility(35) == "inherited"
        assert bool(stage.GetPrimAtPath(day + "/Hybrid/Tumor")) == (stem == "comparison")
        texture = UsdShade.Shader.Get(stage, "/World/Looks/Caption28/Texture").GetInput("file").Get()
        assert Path(texture.resolvedPath) == moved / code / "omniverse" / (stem + "_assets") / "Caption28.png"


@pytest.mark.parametrize("defect", ["missing_scene", "missing_texture", "crossed", "visibility"])
def test_any_bad_selection_prevents_publishing(bundle, defect):
    from glioma_twin.cohort_scene import compose

    folder = bundle / "C09" / "omniverse"
    path = folder / "threshold-030.usdc"
    if defect == "missing_scene":
        path.unlink()
    elif defect == "missing_texture":
        (folder / "threshold-030_assets" / "Regional56.png").unlink()
    else:
        stage = Usd.Stage.Open(str(path))
        if defect == "crossed":
            # A different valid file is a more subtle error than a missing file.
            texture = UsdShade.Shader.Get(stage, "/World/Looks/Caption14/Texture")
            texture.GetInput("file").Set(Sdf.AssetPath("./comparison_assets/Caption14.png"))
        else:
            UsdGeom.Xform.Get(stage, "/World/Snapshots/Day7").GetVisibilityAttr().Set("inherited", 14)
        stage.GetRootLayer().Save()
    with pytest.raises(ValueError):
        compose(bundle)
    assert not (bundle / "cohort.usda").exists()
