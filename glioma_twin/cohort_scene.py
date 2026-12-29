"""Compose all private four-panel views. Run as python cohort_scene.py ROOT."""
import argparse
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from pxr import Gf, Sdf, Usd, UsdGeom, UsdRender, UsdShade

try:
    from pxr import UsdValidation
except ImportError:  # Older usd-core distributions lack the validation module.
    UsdValidation = None


CASES = tuple(f"C{i:02d}" for i in range(1, 11))
THRESHOLDS = {"low020": "comparison", "high030": "threshold-030"}
DAYS = (0, 7, 14, 28, 56)
MODELS = ("Fisher", "Hybrid", "Randomized", "Regional")


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _author(path):
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(stage, .001)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(56)
    stage.SetFramesPerSecond(7)
    stage.SetTimeCodesPerSecond(7)
    world = UsdGeom.Xform.Define(stage, "/World").GetPrim()
    stage.SetDefaultPrim(world)

    # Each choice references a complete /World. Set the threshold selection
    # outside every case variant so switching cases preserves the current cutoff.
    cases = world.GetVariantSets().AddVariantSet("case")
    for code in CASES:
        cases.AddVariant(code)
        cases.SetVariantSelection(code)
        with cases.GetVariantEditContext():
            thresholds = world.GetVariantSets().AddVariantSet("threshold")
            for name, stem in THRESHOLDS.items():
                thresholds.AddVariant(name)
                thresholds.SetVariantSelection(name)
                with thresholds.GetVariantEditContext():
                    world.GetReferences().AddReference(f"./{code}/omniverse/{stem}.usdc", "/World")
            thresholds.ClearVariantSelection()
    cases.SetVariantSelection("C01")
    world.GetVariantSet("threshold").SetVariantSelection("low020")

    # A /World reference does not import the source file's sibling /Render.
    # This shared product stays bound to whichever camera is currently selected.
    UsdGeom.Scope.Define(stage, "/Render")
    product = UsdRender.Product.Define(stage, "/Render/Camera")
    product.CreateCameraRel().SetTargets(["/World/Camera"])
    product.CreateResolutionAttr(Gf.Vec2i(1920, 1080))
    color = UsdRender.Var.Define(stage, "/Render/Camera/LdrColor")
    color.CreateSourceNameAttr("LdrColor")
    product.CreateOrderedVarsRel().SetTargets([color.GetPath()])
    settings = UsdRender.Settings.Define(stage, "/Render/Settings")
    settings.CreateProductsRel().SetTargets([product.GetPath()])
    settings.CreateCameraRel().SetTargets(["/World/Camera"])
    settings.CreateResolutionAttr(Gf.Vec2i(1920, 1080))
    stage.SetMetadata("renderSettingsPrimPath", "/Render/Settings")
    stage.GetRootLayer().Save()


def _validate_view(stage, source):
    layers = {Path(layer.realPath).resolve() for layer in stage.GetUsedLayers()
              if layer.realPath and layer != stage.GetRootLayer()}
    _require(layers == {source} and not stage.GetCompositionErrors(), "Wrong external layer")
    camera = UsdGeom.Camera.Get(stage, "/World/Camera")
    product = UsdRender.Product.Get(stage, "/Render/Camera")
    _require(camera and camera.GetProjectionAttr().Get() == "orthographic" and product
             and product.GetCameraRel().GetTargets() == [camera.GetPath()]
             and tuple(product.GetResolutionAttr().Get()) == (1920, 1080), "Invalid render camera")
    snapshots = stage.GetPrimAtPath("/World/Snapshots")
    _require(snapshots and {p.GetName() for p in snapshots.GetChildren()} == {f"Day{d}" for d in DAYS},
             "Missing or unexpected snapshots")
    frames = snapshots.GetChildren()
    for i, day in enumerate(DAYS):
        # A visual must remain held throughout its interval, including right before the next sample.
        times = (day, DAYS[i+1] - .01) if i+1 < len(DAYS) else (day,)
        for t in times:
            visible = [p.GetName() for p in frames if UsdGeom.Imageable(p).ComputeVisibility(t) != "invisible"]
            _require(visible == [f"Day{day}"], "Incorrect snapshot visibility")
        for model in ("Caption", *MODELS):
            child = "Legend" if model == "Caption" else model + "/Slice"
            mesh = UsdGeom.Mesh.Get(stage, f"/World/Snapshots/Day{day}/{child}")
            mat = f"/World/Looks/{model}{day}"
            _require(mesh and mesh.GetPrim().GetRelationship("material:binding").GetTargets() == [Sdf.Path(mat)],
                     "Unexpected snapshot material")
            shader = UsdShade.Shader.Get(stage, mat + "/Texture")
            value = shader and shader.GetInput("file").Get()
            expected = source.parent / (source.stem + "_assets") / f"{model}{day}.png"
            _require(value and not Path(value.path).is_absolute() and value.resolvedPath
                     and Path(value.resolvedPath).resolve() == expected and expected.is_file()
                     and expected.stat().st_size > 0, "Missing or misdirected snapshot texture")


def validate(path):
    """Test every selection in the session layer without changing the saved defaults."""
    path = Path(path).resolve()
    stage = Usd.Stage.Open(str(path))
    world = stage.GetDefaultPrim()
    _require(world and world.GetPath() == "/World" and stage.GetStartTimeCode() == 0
             and stage.GetEndTimeCode() == 56 and stage.GetTimeCodesPerSecond() == 7
             and stage.GetFramesPerSecond() == 7, "Invalid cohort timeline")
    cases, thresholds = world.GetVariantSet("case"), world.GetVariantSet("threshold")
    _require(cases.GetVariantSelection() == "C01" and thresholds.GetVariantSelection() == "low020"
             and set(cases.GetVariantNames()) == set(CASES), "Invalid cohort defaults")
    context = None
    if UsdValidation is not None:
        context = UsdValidation.ValidationContext(
            keywords=["UsdCoreValidators", "UsdGeomValidators", "UsdShadeValidators", "UsdLuxValidators"])
    views = 0
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        for code in CASES:
            prior = thresholds.GetVariantSelection()
            cases.SetVariantSelection(code)
            _require(set(thresholds.GetVariantNames()) == set(THRESHOLDS)
                     and thresholds.GetVariantSelection() == prior, "Case change reset threshold")
            for name, stem in THRESHOLDS.items():
                thresholds.SetVariantSelection(name)
                src = path.parent / code / "omniverse" / (stem + ".usdc")
                try:
                    _validate_view(stage, src)
                    if context is not None:
                        errors = [e.GetName() for e in context.Validate(stage)
                                  if e.GetType() == UsdValidation.ValidationErrorType.Error]
                        _require(not errors, "OpenUSD validation errors " + ", ".join(sorted(set(errors))))
                except ValueError as exc:
                    raise ValueError(f"{code} {name} — {exc}") from exc
                views += 1
    return dict(variants=views, snapshots=views * len(DAYS), textures=views * len(DAYS) * (1 + len(MODELS)),
                usd_validation=context is not None)


def compose(root):
    root = Path(root).resolve()
    for code in CASES:
        for stem in THRESHOLDS.values():
            source = root / code / "omniverse" / (stem + ".usdc")
            _require(source.is_file() and source.resolve() == source, f"Missing or aliased {code} {stem}")
    # Anchor all relative paths beside the final master. Publish only after all
    # selections pass, preserving an earlier master if any source is incomplete.
    with NamedTemporaryFile(dir=root, suffix=".usda", delete=False) as handle:
        temp = Path(handle.name)
    try:
        _author(temp)
        temp.chmod(0o600)
        report = validate(temp)
        temp.replace(root / "cohort.usda")
        return report
    finally:
        temp.unlink(missing_ok=True)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    try:
        print(json.dumps(compose(parser.parse_args().root)))
    except ValueError as exc:
        parser.exit(1, f"Cohort composition failed. {exc}\n")
