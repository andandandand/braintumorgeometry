"""Generate real OpenVDBs and a native RTX transfer function for the M2 experiment."""
import argparse
import json
from pathlib import Path
import shutil
import struct
import zlib

import numpy as np

if __package__:
    from .native import configure_stage, openvdb
else:
    from native import configure_stage, openvdb

DAYS = tuple(range(57))
GROUPS = ("PIN", "EOV")
KEYS = ("brain", *"PINEOV")
# Peak extinction per mm and linear display tint. O and V are opt-in.
LOOK = {
    "brain": (.000834, (.86, .9, 1.)),
    "P": (.19, (1., .022, .025)),
    "I": (.060, (1., .26, .028)),
    "N": (.23, (.5, .062, 1.)),
    "E": (.029, (1., .78, .008)),
    "O": (0., (.015, .27, 1.)),
    "V": (0., (1., .12, .5)),
}


def write_atlas(path, rgb):
    """RGB16 PNG with one 64x64 tile per axial slice. Use a bottom-left UV origin."""
    if (rgb.shape != (64, 64, 64, 3) or not np.isfinite(rgb).all()
            or rgb.min() < -1e-6 or rgb.max() > 1+1e-6):
        raise ValueError("Invalid 64³ normalized display inputs")
    values = np.rint(np.clip(rgb.astype(np.float64), 0, 1) * 65535).astype(">u2")
    tiles = values[:, ::-1].reshape(8, 8, 64, 64, 3)
    image = tiles.transpose(0, 2, 1, 3, 4).reshape(512, 512, 3)
    rows = b"".join(b"\0" + row.tobytes() for row in image)

    def chunk(tag, payload):
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", zlib.crc32(tag+payload))

    header = struct.pack(">IIBBBBB", 512, 512, 16, 2, 0, 0, 0)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) +
                     chunk(b"IDAT", zlib.compress(rows, 5)) + chunk(b"IEND", b""))


def export_fields(root, initial, snapshots, days=DAYS):
    """Reopen each float grid and derive the GPU texture from the readback."""
    vdb = openvdb()
    (root / "fields").mkdir(exist_ok=True, parents=True)
    (root / "textures").mkdir(exist_ok=True)
    matrix = np.eye(4)
    matrix[3, :3] = (-31.5,) * 3

    def grid(name, values):
        if values.shape != (64,) * 3 or not np.isfinite(values).all():
            raise ValueError(f"{name}: require a finite 64³ array")
        file = root / "fields" / f"{name}.vdb"
        field = vdb.FloatGrid()
        field.name = "density"
        field.gridClass = vdb.GridClass.FOG_VOLUME
        field.transform = vdb.createLinearTransform(matrix.tolist())
        xyz = np.ascontiguousarray(values.transpose(2, 1, 0), dtype=np.float32)
        field.copyFromArray(xyz)
        vdb.write(str(file), grids=[field])
        reloaded = vdb.read(str(file), "density")
        back = np.empty_like(xyz)
        reloaded.copyToArray(back)
        if not np.array_equal(back, xyz) or reloaded.transform.indexToWorld((49, 27, 34)) != (17.5, -4.5, 2.5):
            raise ValueError(f"{name}: field or coordinate mismatch")
        return back.transpose(2, 1, 0)

    with np.load(initial, allow_pickle=False) as data:
        anatomy = grid("brain", data["brain"])
        write_atlas(root/"textures/brain.png", np.stack([anatomy]*3, -1))
    for day in days:
        with np.load(snapshots / f"day{day:03}.npz", allow_pickle=False) as data:
            for group in GROUPS:
                channels = [grid(f"{k}{day:03}", data[k]) for k in group]
                write_atlas(root / f"textures/{group}{day:03}.png", np.stack(channels, -1))
        print(f"Verified day {day}", flush=True)
    stats = dict(days=list(days), grids=1+len(days)*6, atlases=1+len(days)*2,
                 field_precision="float32", atlas_encoding="RGB16_UNORM",
                 grid="ZYX 64^3, XYZ first center -31.5 mm RAS, 1 mm spacing",
                 field_source="Synthetic M2, one paired draw", measured_from="source snapshots")
    (root / "fields.json").write_text(json.dumps(stats, indent=2) + "\n")


VIEWS = {"Axial": (0,0,1), "Coronal": (0,-1,0), "Sagittal": (1,0,0), "Oblique": (.65,-.5,1)}


def make_stage(root, days=DAYS):
    from pxr import Gf, Sdf, UsdGeom, UsdShade, UsdVol

    target = root / "coupled_native.mdl"
    shutil.copyfile(Path(__file__).with_suffix(".mdl"), target)
    stage = configure_stage(root / "M2.usda")
    stage.SetEndTimeCode(days[-1])
    stage.GetRootLayer().documentation = (
        "Synthetic M2 coupled evolution. Each time code corresponds to a simulated day. "
        "Use the authored camera. MDL integrates the density along a parallel ray in RAS mm. "
        "The hidden reference fields are the original, uncolored OpenVDB display grids."
    )
    stage.GetAttributeAtPath("/Render/Camera.omni:rtx:pt:samplesPerPixel").Set(1)
    stage.GetAttributeAtPath("/World/Key.inputs:intensity").Set(0.)
    types = Sdf.ValueTypeNames

    def files(attr, filename):
        attr.Set(Sdf.AssetPath(filename(days[0])))
        for d in days:
            attr.Set(Sdf.AssetPath(filename(d)), d)

    reference = UsdGeom.Xform.Define(stage, "/World/Reference")
    reference.CreateVisibilityAttr("invisible")
    for k in KEYS:
        path = "/World/Reference/" + k
        volume = UsdVol.Volume.Define(stage, path)
        volume.CreateExtentAttr([(-32,) * 3, (32,) * 3])
        field = UsdVol.OpenVDBAsset.Define(stage, path + "/density")
        field.CreateFieldNameAttr("density")
        field.CreateFieldClassAttr("fogVolume")
        field.CreateFieldDataTypeAttr("float")
        attr = field.CreateFilePathAttr()
        if k == "brain":
            attr.Set(Sdf.AssetPath("fields/brain.vdb"))
        else:
            files(attr, lambda day: f"fields/{k}{day:03}.vdb")
        volume.CreateFieldRelationship("density", field.GetPath())

    # The box defines ray entry only. Every pixel integrates the 3D fields.
    domain = UsdGeom.Cube.Define(stage, "/World/Domain")
    domain.CreateSizeAttr(64)
    domain.CreateExtentAttr([(-32,) * 3, (32,) * 3])
    material = UsdShade.Material.Define(stage, "/World/Transfer")
    shader = UsdShade.Shader.Define(stage, "/World/Transfer/Shader")
    shader.SetSourceAsset(Sdf.AssetPath("./coupled_native.mdl"), "mdl")
    shader.SetSourceAssetSubIdentifier("Coupled", "mdl")
    material.CreateSurfaceOutput("mdl").ConnectToSource(shader.CreateOutput("out", types.Token))
    UsdShade.MaterialBindingAPI.Apply(domain.GetPrim()).Bind(material)
    for k, (gain, tint) in LOOK.items():
        shader.CreateInput("gain_" + k, types.Float).Set(gain)
        shader.CreateInput("tint_" + k, types.Color3f).Set(tint)
    shader.CreateInput("clip_z", types.Float).Set(32.)
    ray = shader.CreateInput("ray", types.Float3)
    camera = UsdGeom.Camera.Get(stage, "/World/Camera")
    camera.ClearXformOpOrder()
    camera.GetPrim().RemoveProperty("xformOp:translate")
    transform = camera.AddTransformOp()
    # Emissive MDL execution on the tested OVRTX build provides no incoming
    # ray direction. Author a matched orthographic camera and ray in each view.
    views = stage.GetDefaultPrim().GetVariantSets().AddVariantSet("view")
    for label, direction in VIEWS.items():
        views.AddVariant(label)
        views.SetVariantSelection(label)
        with views.GetVariantEditContext():
            eye = Gf.Vec3d(*direction).GetNormalized()
            up = Gf.Vec3d(0, 1, 0) if label == "Axial" else Gf.Vec3d(0, 0, 1)
            transform.Set(Gf.Matrix4d().SetLookAt(eye * 100, Gf.Vec3d(0), up).GetInverse())
            ray.Set(Gf.Vec3f(-eye))
    views.SetVariantSelection("Axial")
    for group in (*GROUPS, "anatomy"):
        attr = shader.CreateInput(group.lower(), types.Asset).GetAttr()
        attr.SetColorSpace("raw")
        if group == "anatomy":
            attr.Set(Sdf.AssetPath("textures/brain.png"))
        else:
            files(attr, lambda day: f"textures/{group}{day:03}.png")
    stage.GetRootLayer().Save()
    # This second layer stands alone without the optional reference grids.
    stage.RemovePrim("/World/Reference")
    stage.GetRootLayer().Export(str(root / "Display.usda"))


def check_stage(root, days=DAYS):
    from pxr import Gf, Usd, UsdGeom, UsdVol

    totals = {}
    for file in ("Display.usda", "M2.usda"):
        if file == "M2.usda" and not (root/file).exists():
            continue
        scene = Usd.Stage.Open(str((root/file).resolve()))
        if (UsdGeom.GetStageMetersPerUnit(scene) != .001 or UsdGeom.GetStageUpAxis(scene) != "Z"
                or scene.GetStartTimeCode() != days[0] or scene.GetEndTimeCode() != days[-1]
                or scene.GetTimeCodesPerSecond() != 1):
            raise ValueError(f"{file}: geometry or clock mismatch")
        views = scene.GetDefaultPrim().GetVariantSets().GetVariantSet("view")
        shader = scene.GetPrimAtPath("/World/Transfer/Shader")
        for label in VIEWS:
            if not views.SetVariantSelection(label):
                raise ValueError(f"{file}: missing camera variant")
            matrix = UsdGeom.Camera.Get(scene, "/World/Camera").ComputeLocalToWorldTransform(0)
            forward = matrix.TransformDir(Gf.Vec3d(0,0,-1))
            if not np.allclose(forward, shader.GetAttribute("inputs:ray").Get(), atol=1e-6):
                raise ValueError(f"{file}: {label} ray and camera disagree")
        views.SetVariantSelection("Axial")
        assets = set()

        def verify(attr, expected, time=0):
            asset = attr.Get(time)
            if (not asset or Path(asset.path) != Path(expected)
                    or Path(asset.resolvedPath) != (root / expected).resolve()
                    or not (root / expected).is_file()):
                raise ValueError(f"{file}: missing or misbound {expected}")
            assets.add(expected)

        verify(shader.GetAttribute("info:mdl:sourceAsset"), "coupled_native.mdl")
        verify(shader.GetAttribute("inputs:anatomy"), "textures/brain.png")
        for group in GROUPS:
            a = shader.GetAttribute("inputs:"+group.lower())
            if a.GetTimeSamples() != list(days):
                raise ValueError(f"{file}: {group} missing saved time")
            for d in days:
                verify(a, f"textures/{group}{d:03}.png", d)
        if file == "Display.usda":
            if scene.GetPrimAtPath("/World/Reference"):
                raise ValueError("Light display still requires a VDB")
        else:
            for k in KEYS:
                vol = UsdVol.Volume.Get(scene, "/World/Reference/"+k)
                field = UsdVol.OpenVDBAsset.Get(scene, vol.GetFieldPath("density"))
                for d in days:
                    suffix = "" if k == "brain" else f"{d:03}"
                    verify(field.GetFilePathAttr(), f"fields/{k}{suffix}.vdb", d)
        totals[file] = len(assets)
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("fields", "stage", "check"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--initial", type=Path)
    parser.add_argument("--snapshots", type=Path)
    args = parser.parse_args()
    if args.step == "fields":
        if not args.initial or not args.snapshots:
            parser.error("--initial and --snapshots are required")
        export_fields(args.root, args.initial, args.snapshots)
    elif args.step == "stage":
        make_stage(args.root)
    else:
        print(json.dumps(check_stage(args.root), indent=2))


if __name__ == "__main__":
    main()
