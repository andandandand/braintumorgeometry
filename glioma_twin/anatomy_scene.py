"""Private 10 × 10 OpenUSD grid. Run export ROOT B01 C01 per cell, then master ROOT.

Each input is ROOT/B##/C##/comparison.npz. The master has relative references
to the two sibling views in each cell's omniverse/ folder. Move them together.
"""
import argparse
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from pxr import Gf, Sdf, Usd, UsdGeom, UsdRender

if __package__:
    from . import cohort_scene as cohort
else:
    import cohort_scene as cohort

BRAINS = tuple(f"B{i:02d}" for i in range(1, 11))
CASES = cohort.CASES
LEVELS = {"low020": .20, "high030": .30}


def export(root, brain, case):
    """Export both cutoffs with the same anatomy, camera, scale and slice."""
    if __package__:
        from .scene import _export_views
    else:
        from scene import _export_views

    if brain not in BRAINS or case not in CASES:
        raise ValueError("Expected anonymous brain B01–B10 and case C01–C10")
    cell = Path(root) / brain / case
    targets = [(cell / "omniverse" / (stem + ".usdc"), LEVELS[name])
               for name, stem in cohort.THRESHOLDS.items()]
    _export_views(cell / "comparison.npz", targets, brain_code=brain, case=case)
    return dict(brain=brain, case=case, variants=len(targets))


def _variants(prim, name, choices):
    variants = Sdf.VariantSetSpec(prim, name)
    prim.variantSetNameList.Prepend(name)
    for code in choices:
        yield code, Sdf.VariantSpec(variants, code).primSpec


def _author(path, brains, cases):
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(stage, .001)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(56)
    stage.SetFramesPerSecond(7)
    stage.SetTimeCodesPerSecond(7)
    world = UsdGeom.Xform.Define(stage, "/World").GetPrim()
    stage.SetDefaultPrim(world)
    # Author the tree as one change, avoiding hundreds of intermediate loads.
    # All three selections must be outside the nested variants to remain independent.
    spec = stage.GetRootLayer().GetPrimAtPath("/World")
    with Sdf.ChangeBlock():
        for brain, b in _variants(spec, "brain", brains):
            for case, c in _variants(b, "case", cases):
                for name, leaf in _variants(c, "cutoff", LEVELS):
                    stem = cohort.THRESHOLDS[name]
                    ref = f"./{brain}/{case}/omniverse/{stem}.usdc"
                    leaf.referenceList.Prepend(Sdf.Reference(ref, "/World"))
        spec.variantSelections.update(dict(brain=brains[0], case=cases[0], cutoff="low020"))

    # The /World references omit the source stages' sibling render products.
    UsdGeom.Scope.Define(stage, "/Render")
    product = UsdRender.Product.Define(stage, "/Render/Camera")
    color = UsdRender.Var.Define(stage, "/Render/Camera/LdrColor")
    color.CreateSourceNameAttr("LdrColor")
    product.CreateOrderedVarsRel().SetTargets([color.GetPath()])
    settings = UsdRender.Settings.Define(stage, "/Render/Settings")
    settings.CreateProductsRel().SetTargets([product.GetPath()])
    for item in (product, settings):
        item.CreateCameraRel().SetTargets(["/World/Camera"])
        item.CreateResolutionAttr(Gf.Vec2i(1920, 1080))
    stage.SetMetadata("renderSettingsPrimPath", "/Render/Settings")
    stage.GetRootLayer().Save()


def validate(path, *, brains=BRAINS, cases=CASES):
    """Exercise every selection in the session layer without changing the saved stage."""
    path = Path(path).resolve()
    stage = Usd.Stage.Open(str(path))
    world = stage.GetDefaultPrim()
    require = cohort._require
    require(world and world.GetPath() == "/World" and stage.GetStartTimeCode() == 0
            and stage.GetEndTimeCode() == 56 and stage.GetTimeCodesPerSecond() == 7
            and stage.GetFramesPerSecond() == 7, "Invalid grid timeline")
    variants = [world.GetVariantSet(n) for n in ("brain", "case", "cutoff")]
    def selected():
        return tuple(v.GetVariantSelection() for v in variants)
    require(selected() == (brains[0], cases[0], "low020")
            and set(variants[0].GetVariantNames()) == set(brains), "Invalid grid defaults")
    validators = cohort.UsdValidation
    context = None
    if validators is not None:
        context = validators.ValidationContext(
            keywords=["UsdCoreValidators", "UsdGeomValidators", "UsdShadeValidators", "UsdLuxValidators"])
    views = 0
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        for brain in brains:
            previous = selected()
            variants[0].SetVariantSelection(brain)
            require(selected() == (brain, *previous[1:]) and set(variants[1].GetVariantNames()) == set(cases),
                    f"Invalid cases or reset selections for {brain}")
            for case in cases:
                prior = selected()[2]
                variants[1].SetVariantSelection(case)
                require(selected() == (brain, case, prior) and set(variants[2].GetVariantNames()) == set(LEVELS),
                        f"Invalid cutoffs or reset selection for {brain} {case}")
                for name, stem in cohort.THRESHOLDS.items():
                    variants[2].SetVariantSelection(name)
                    source = path.parent / brain / case / "omniverse" / (stem + ".usdc")
                    try:
                        require(selected() == (brain, case, name), "Selection reset")
                        cohort._validate_view(stage, source)
                        identity = tuple(world.GetAttribute("comparison:" + key).Get()
                                         for key in ("brain", "case", "cutoff"))
                        require(identity == (brain, case, LEVELS[name]), "Mislabeled view")
                        if context is not None:
                            errors = {e.GetName() for e in context.Validate(stage)
                                      if e.GetType() == validators.ValidationErrorType.Error}
                            require(not errors, "OpenUSD validation errors " + ", ".join(sorted(errors)))
                    except ValueError as exc:
                        raise ValueError(f"{brain} {case} {name} — {exc}") from exc
                    views += 1
    return dict(variants=views, snapshots=views*len(cohort.DAYS),
                textures=views*len(cohort.DAYS)*(1+len(cohort.MODELS)), usd_validation=context is not None)


def compose(root, *, brains=BRAINS, cases=CASES):
    root = Path(root).resolve()
    for brain in brains:
        for case in cases:
            for stem in cohort.THRESHOLDS.values():
                source = root / brain / case / "omniverse" / (stem + ".usdc")
                if not source.is_file() or source.resolve() != source:
                    raise ValueError(f"Missing or aliased view for {brain} {case} {stem}")
    with NamedTemporaryFile(dir=root, suffix=".usda", delete=False) as handle:
        temp = Path(handle.name)
    try:
        _author(temp, brains, cases)
        temp.chmod(0o600)
        report = validate(temp, brains=brains, cases=cases)
        temp.replace(root / "anatomy.usda")
        return report
    finally:
        temp.unlink(missing_ok=True)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    view = commands.add_parser("export", help="Export both cutoffs from one comparison.npz")
    view.add_argument("root", type=Path)
    view.add_argument("brain", choices=BRAINS)
    view.add_argument("case", choices=CASES)
    commands.add_parser("master", help="Compose and validate the full grid").add_argument("root", type=Path)
    args = parser.parse_args()
    try:
        report = export(args.root, args.brain, args.case) if args.command == "export" else compose(args.root)
        print(json.dumps(report))
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Anatomy scene failed. {exc}\n")
