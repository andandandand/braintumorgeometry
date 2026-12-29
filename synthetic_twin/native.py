"""Export a scripted synthetic phantom and verify the relocated VDB and USD assets.

Run 'grids' and 'check-grids' with OpenVDB Python bindings. Run 'stage' and
'check-stage' with usd-core. Keeping the two processes separate supports
distribution OpenVDB builds compiled against a different NumPy ABI.
"""

import argparse
import json
from pathlib import Path

import numpy as np

KEYS = ("brain", "P", "I", "N", "E", "O", "V", "E2", "E4", "marker")
# Named timelines are distinct so both arms can be inspected without re-export.
TIMELINES = {key: (key, key) for key in ("brain", "P", "I", "N", "O", "V", "marker")}
TIMELINES.update(M2_E=("E", "E2"), M4_E=("E", "E4"))
DAYS = (0, 7)
PROBE = (49, 27, 34)  # XYZ, zero-based
CENTER = (-31.5,) * 3


def openvdb():
    try:
        import openvdb as vdb
    except ImportError:
        import pyopenvdb as vdb
    return vdb


def read_source(data, name):
    field = data[name]
    valid_types = ("<f4", "<f8") if name == "O" else ("<f4",)
    if name == "marker":
        valid_types = ("|u1",)
    if field.shape != (64,) * 3 or field.dtype.str not in valid_types or not np.isfinite(field).all():
        raise ValueError(f"{name}: expected a finite 64³ phantom with the declared precision")
    # VDB is a display derivative. Retain the source oxygen solve at full precision.
    return field.astype(np.float32, copy=False)


def write_grids(src, out):
    vdb = openvdb()
    (out / "fields").mkdir(exist_ok=True, parents=True)
    matrix = np.eye(4)
    matrix[3, :3] = CENTER  # OpenVDB uses row vectors. Do not repeat this in USD.
    with np.load(src, allow_pickle=False) as data:
        for key in KEYS:
            grid = vdb.FloatGrid()
            grid.name = "density"
            grid.gridClass = vdb.GridClass.FOG_VOLUME
            grid.transform = vdb.createLinearTransform(matrix.tolist())
            grid.copyFromArray(np.ascontiguousarray(read_source(data, key).transpose(2, 1, 0)))
            vdb.write(str(out / "fields" / f"{key}.vdb"), grids=[grid])
    return check_grids(src, out)


def check_grids(src, out):
    vdb = openvdb()
    probe = {}
    with np.load(src, allow_pickle=False) as data:
        for key in KEYS:
            grid = vdb.read(str(out / "fields" / f"{key}.vdb"), "density")
            values = np.empty((64,) * 3, np.float32)
            grid.copyToArray(values)
            if not np.array_equal(values.transpose(2, 1, 0), read_source(data, key)):
                raise ValueError(f"{key}: VDB round trip changed values")
            if key == "marker" and (grid.getConstAccessor().getValue((8, 42, 46)) != 1
                                    or np.count_nonzero(values) != 64):
                raise ValueError("Invalid left-side marker")
            for point in (PROBE, (8, 42, 46), (38, 27, 34), (44, 27, 34), (0, 0, 0)):
                xyz = grid.transform.indexToWorld(point)
                if not np.allclose(xyz, np.add(point, CENTER), atol=.001, rtol=0):
                    raise ValueError(f"{key}: invalid world position {xyz}")
            probe[key] = grid.getConstAccessor().getValue(PROBE)
    if [probe[k] for k in ("E", "E2", "E4")] != [1, .75, .875]:
        raise ValueError("Scripted fluid probe does not match the shared phantom")
    return probe


def configure_stage(scene_path):
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdRender

    stage = Usd.Stage.CreateNew(str(scene_path.resolve()))
    UsdGeom.SetStageMetersPerUnit(stage, .001)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(7)
    stage.SetTimeCodesPerSecond(1)
    stage.SetFramesPerSecond(1)
    stage.GetRootLayer().documentation = (
        "Synthetic scripted display test in RAS mm. Inspect times 0 and 7 only. "
        "E is a relative fluid index. No modeled trajectory or patient inputs."
    )
    camera = UsdGeom.Camera.Define(stage, "/World/Camera")
    camera.CreateProjectionAttr("orthographic")
    camera.CreateHorizontalApertureAttr(720)
    camera.CreateVerticalApertureAttr(720)
    camera.CreateClippingRangeAttr(Gf.Vec2f(.1, 500))
    camera.AddTranslateOp().Set((0, 0, 100))
    light = UsdLux.DistantLight.Define(stage, "/World/Key")
    light.CreateIntensityAttr(2200)
    light.CreateAngleAttr(12)
    light.AddRotateXYZOp().Set((-25, 30, 0))
    UsdGeom.Scope.Define(stage, "/Render")
    product = UsdRender.Product.Define(stage, "/Render/Camera")
    product.CreateCameraRel().SetTargets([camera.GetPath()])
    product.CreateResolutionAttr(Gf.Vec2i(512, 512))
    color = UsdRender.Var.Define(stage, "/Render/Camera/LdrColor")
    color.CreateSourceNameAttr("LdrColor")
    product.CreateOrderedVarsRel().SetTargets([color.GetPath()])
    prim = product.GetPrim()
    types = Sdf.ValueTypeNames
    prim.CreateAttribute("omni:rtx:rendermode", types.Token).Set("PathTracing")
    prim.CreateAttribute("omni:rtx:pt:ptvol:enabled", types.Bool).Set(True)
    prim.CreateAttribute("omni:rtx:pt:samplesPerPixel", types.UInt).Set(32)
    return stage


def set_files(attr, keys):
    from pxr import Sdf
    attr.Set(Sdf.AssetPath(f"fields/{keys[0]}.vdb"))
    if keys[0] != keys[1]:
        for day, key in zip(DAYS, keys):
            attr.Set(Sdf.AssetPath(f"fields/{key}.vdb"), day)


def write_stage(root):
    from pxr import UsdVol

    stage = configure_stage(root / "phantom.usda")
    for name, keys in TIMELINES.items():
        path = "/World/" + name
        volume = UsdVol.Volume.Define(stage, path)
        volume.CreateExtentAttr([(-32,) * 3, (32,) * 3])
        # OVRTX's default grayscale transfer function can occlude overlapping
        # channels. Start with one visible channel and retain independent layers.
        if name != "M2_E":
            volume.CreateVisibilityAttr("invisible")
        field = UsdVol.OpenVDBAsset.Define(stage, path + "/density")
        field.CreateFieldNameAttr("density")
        field.CreateFieldClassAttr("fogVolume")
        field.CreateFieldDataTypeAttr("float")
        set_files(field.CreateFilePathAttr(), keys)
        volume.CreateFieldRelationship("density", field.GetPath())
    stage.GetRootLayer().Save()
    # Matched negative control for headless rendering. Keep the same stage,
    # camera and visibility but hold the day-0 asset fixed at both dates.
    from pxr import Sdf, Usd
    control = Usd.Stage.CreateNew(str((root / "constant.usda").resolve()))
    control.GetRootLayer().subLayerPaths = ["phantom.usda"]
    control.GetRootLayer().documentation = "Negative control with constant baseline fluid."
    control.GetAttributeAtPath("/World/M2_E/density.filePath").Set(Sdf.AssetPath("fields/E.vdb"))
    control.GetRootLayer().Save()
    return check_stage(root)


def check_stage(root):
    from pxr import Gf, Usd, UsdGeom, UsdVol

    stage = Usd.Stage.Open(str((root / "phantom.usda").resolve()))
    if (UsdGeom.GetStageMetersPerUnit(stage) != .001 or UsdGeom.GetStageUpAxis(stage) != "Z"
            or (stage.GetStartTimeCode(), stage.GetEndTimeCode()) != DAYS
            or stage.GetTimeCodesPerSecond() != 1):
        raise ValueError("Invalid stage units, orientation or time mapping")
    for name, keys in TIMELINES.items():
        vol = UsdVol.Volume.Get(stage, "/World/" + name)
        field = UsdVol.OpenVDBAsset.Get(stage, vol.GetFieldPath("density"))
        if not field or field.GetFieldNameAttr().Get() != "density":
            raise ValueError(f"Missing density field for {name}")
        attr = field.GetFilePathAttr()
        if keys[0] != keys[1] and attr.GetTimeSamples() != list(DAYS):
            raise ValueError(f"Missing date for {name}")
        for day, key in zip(DAYS, keys):
            file = attr.Get(day)
            want = (root / "fields" / f"{key}.vdb").resolve()
            if (not file or Path(file.path).is_absolute() or not want.is_file()
                    or Path(file.resolvedPath) != want):
                raise ValueError(f"Unresolved or incorrect asset for {key}")
            if field.ComputeLocalToWorldTransform(day) != Gf.Matrix4d(1):
                raise ValueError(f"Duplicate transform for {name}")
    constant = Usd.Stage.Open(str((root / "constant.usda").resolve()))
    attr = constant.GetAttributeAtPath("/World/M2_E/density.filePath")
    if not attr or any(attr.Get(day).path != "fields/E.vdb" for day in DAYS):
        raise ValueError("Constant fluid render control is not constant")
    return {"days": list(DAYS), "volumes": list(TIMELINES), "usd": Usd.GetVersion()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("grids", "check-grids", "stage", "check-stage"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--source", type=Path)
    args = parser.parse_args()
    if args.action.endswith("grids"):
        if not args.source:
            parser.error("--source full.npz is required for the grid steps")
        fn = write_grids if args.action == "grids" else check_grids
        result = fn(args.source, args.directory)
    else:
        fn = write_stage if args.action == "stage" else check_stage
        result = fn(args.directory)
    print(json.dumps({args.action: result}, indent=2))


if __name__ == "__main__":
    main()
