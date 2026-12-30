"""Export complete RAS surface bundles as portable, self-contained OpenUSD.

Usage: python volume_usd.py MESH_DIRECTORY OUTPUT.usdc [--playback]
       [--brains B01 B02 ...] [--cases C01 C02 ...]

Input files are private compressed triangular surface packs. B##.bin is the
brain, C##.bin the annotation and both initial surfaces, B##-C##.bin the
simulation results. A gzip stream contains consecutive little-endian records:
five uint32 values (model, day, cutoff in percent, vertex count, face count),
XYZ uint16 coordinates in 1/128 mm, then flattened, delta-coded triangle
indices. Indices are uint16 below 65,536 vertices and aligned uint32 above.
Pad every record to a four-byte boundary. The export never slices geometry.
Keep derived stages private under the same terms as the source masks.
"""
import argparse
import gzip
import json
import os
from pathlib import Path
import struct
from tempfile import NamedTemporaryFile

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdRender, UsdShade, Vt

try:
    from pxr import UsdValidation
except ImportError:
    UsdValidation = None

BRAINS = tuple(f"B{i:02d}" for i in range(1, 11))
CASES = tuple(f"C{i:02d}" for i in range(1, 11))
CUTOFFS = {"low020": 20, "high030": 30}
MODELS = {"fisher": 3, "local": 4, "global": 5, "regional": 6}
DAYS = (0, 7, 14, 28, 56)
ROOT = "/World/Specimen"
COLORS = {
    "Brain": (.38, .56, .76),
    "Annotation": (.65, .34, 1.0),
    "Initial": (1.0, .51, .08),
    "Current": (.045, .78, .62),
}
# Visibility and opacity are separate so a hidden surface never occludes a pick.
CONTROLS = {
    "brainOpacity": ("Brain", "glass18",
                     {"hidden": 0, "faint08": .08, "glass18": .18, "strong35": .35, "solid": 1}),
    "brats": ("Annotation", "hidden", {"hidden": 0, "glass": .27, "solid": 1}),
    "dayZero": ("Initial", "hidden", {"hidden": 0, "glass": .38, "solid": 1}),
    "tumor": ("Current", "solid", {"hidden": 0, "glass": .32, "solid": 1}),
}
HEADER = struct.Struct("<5I")


def _require(test, detail):
    if not test:
        raise ValueError(detail)


def read_meshes(path):
    """Decode a packed asset and check indices before indexing any arrays."""
    with gzip.open(path, "rb") as stream:
        raw = stream.read()
    pos = 0
    meshes = {}
    while pos < len(raw):
        _require(pos + HEADER.size <= len(raw), f"Truncated header in {path.name}")
        model, day, cutoff, nv, nf = HEADER.unpack_from(raw, pos)
        pos += HEADER.size
        key = (model, day, cutoff)
        _require(key not in meshes and nv >= 4 and nf >= 4, f"Invalid mesh record {key}")
        index_type = "<u2" if nv < 65536 else "<u4"
        start = pos + 6 * nv
        if nv >= 65536:
            start = (start + 3) & ~3
        end = start + 3 * nf * np.dtype(index_type).itemsize
        _require(end <= len(raw), f"Truncated geometry in {path.name}")
        points = np.frombuffer(raw, "<u2", 3 * nv, pos).astype("f").reshape(-1, 3) / 128
        delta = np.frombuffer(raw, index_type, 3 * nf, start)
        indices = np.cumsum(delta, dtype=delta.dtype)
        _require(indices.max() < nv, f"Out-of-range face in {path.name}")
        meshes[key] = (points, indices.astype("i").reshape(-1, 3))
        pos = (end + 3) & ~3
    _require(meshes and pos == len(raw), f"Empty or unaligned mesh file {path.name}")
    return meshes


def _attributes(asset):
    """Return USD arrays once per unique surface, including smooth vertex normals."""
    points, faces = asset
    a, b, c = points[faces].transpose(1, 0, 2)
    face_normals = np.cross(b - a, c - a)
    # Some RAS exports reverse triangle winding when they swap Z and X.
    signed = (face_normals * (a - points.mean(0))).sum(dtype=np.float64)
    _require(abs(signed) > 1e-6, "Expected a three-dimensional mesh")
    if signed < 0:
        faces = np.ascontiguousarray(faces[:, ::-1])
        face_normals *= -1
    normals = np.zeros_like(points)
    for vertex in faces.T:
        np.add.at(normals, vertex, face_normals)
    length = np.linalg.norm(normals, axis=1)
    normals[length == 0] = (0, 0, 1)
    normals /= np.where(length > 0, length, 1)[:, None]
    types = Sdf.ValueTypeNames
    return {
        "points": (types.Point3fArray, Vt.Vec3fArray.FromNumpy(points)),
        "extent": (types.Float3Array, Vt.Vec3fArray.FromNumpy(
            np.asarray([points.min(0), points.max(0)], dtype="f"))),
        "faceVertexCounts": (types.IntArray, Vt.IntArray.FromNumpy(np.full(len(faces), 3, "i"))),
        "faceVertexIndices": (types.IntArray, Vt.IntArray.FromNumpy(faces.ravel())),
        "normals": (types.Normal3fArray, Vt.Vec3fArray.FromNumpy(normals)),
    }


def _variant(prim, name, options):
    variants = Sdf.VariantSetSpec(prim, name)
    prim.variantSetNameList.Prepend(name)
    for code in options:
        yield code, Sdf.VariantSpec(variants, code).primSpec


def _write(parent, relative, attrs):
    spec = Sdf.CreatePrimInLayer(parent.layer, parent.path.AppendPath(relative))
    for name, (kind, value) in attrs.items():
        Sdf.AttributeSpec(spec, name, kind).default = value


def _surface(stage, role, animated):
    """Use a Preview Surface and display primvars for non-material viewers."""
    path = "/World/Looks/" + role
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    t = Sdf.ValueTypeNames
    shader.CreateInput("diffuseColor", t.Color3f).Set(Gf.Vec3f(*COLORS[role]))
    shader.CreateInput("roughness", t.Float).Set(.57)
    shader.CreateInput("metallic", t.Float).Set(0.)
    # This is an anatomical locator. Refraction through cortical folds would
    # shift the apparent tumor position and can even hide parts of its surface.
    shader.CreateInput("ior", t.Float).Set(1.0)
    shader.CreateInput("opacityThreshold", t.Float).Set(0.)
    emission = Gf.Vec3f(.005, .009, .014) if role == "Brain" else Gf.Vec3f(*COLORS[role]) * .29
    shader.CreateInput("emissiveColor", t.Color3f).Set(emission)
    mat.CreateSurfaceOutput().ConnectToSource(shader.CreateOutput("surface", t.Token))
    node = UsdGeom.Xform.Define(stage, ROOT + "/" + role)
    UsdShade.MaterialBindingAPI.Apply(node.GetPrim()).Bind(mat)
    variants, default, values = next((name, d, v) for name, (key, d, v) in CONTROLS.items()
                                     if key == role)
    control = stage.GetDefaultPrim().GetVariantSets().AddVariantSet(variants)
    for code, opacity in values.items():
        control.AddVariant(code)
        control.SetVariantSelection(code)
        with control.GetVariantEditContext():
            node.CreateVisibilityAttr().Set("inherited" if opacity else "invisible")
            shader.CreateInput("opacity", t.Float).Set(float(opacity))
            UsdGeom.PrimvarsAPI(node).CreatePrimvar("displayOpacity", t.FloatArray, "constant").Set(
                Vt.FloatArray([float(opacity)]))
    control.SetVariantSelection(default)
    frame_sequence = role == "Current" and animated
    days = DAYS if frame_sequence else (56,)
    for day in days:
        leaf = f"Day{day:02d}" if frame_sequence else "Mesh"
        mesh = UsdGeom.Mesh.Define(stage, node.GetPath().AppendChild(leaf))
        mesh.CreateDisplayColorAttr([Gf.Vec3f(*COLORS[role])])
        mesh.CreateSubdivisionSchemeAttr("none")
        mesh.CreateDoubleSidedAttr(False)
        mesh.SetNormalsInterpolation("vertex")
        if frame_sequence:
            visible = mesh.CreateVisibilityAttr()
            visible.Set("inherited" if day == 56 else "invisible")
            for sample in DAYS:
                visible.Set("inherited" if day == sample else "invisible", sample)


def _setup(stage, playback):
    UsdGeom.SetStageMetersPerUnit(stage, .001)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    if playback:
        stage.SetStartTimeCode(0)
        stage.SetEndTimeCode(56)
        stage.SetTimeCodesPerSecond(7)
        stage.SetFramesPerSecond(7)
    world = UsdGeom.Xform.Define(stage, "/World").GetPrim()
    stage.SetDefaultPrim(world)
    world.SetDocumentation("Full-volume RAS geometry, millimeters. Simulated research example, run 1.")
    UsdGeom.Xform.Define(stage, ROOT).AddTranslateOp()
    UsdGeom.Scope.Define(stage, "/World/Looks")
    for role in COLORS:
        _surface(stage, role, playback)
    camera = UsdGeom.Camera.Define(stage, "/World/Camera")
    camera.CreateProjectionAttr().Set("orthographic")
    camera.CreateHorizontalApertureAttr().Set(2270.)
    camera.CreateVerticalApertureAttr().Set(2270.)
    camera.CreateClippingRangeAttr().Set(Gf.Vec2f(1, 1500))
    eye = Gf.Vec3d(140, -250, 400)
    view = Gf.Matrix4d().SetLookAt(eye, Gf.Vec3d(0), Gf.Vec3d(0, 0, 1))
    camera.AddTransformOp().Set(view.GetInverse())
    for name, angle, power in (("Key", (35, 38, 0), 1150), ("Fill", (-45, -50, 0), 570)):
        light = UsdLux.DistantLight.Define(stage, "/World/" + name)
        light.CreateAngleAttr().Set(9.)
        light.CreateIntensityAttr().Set(power)
        light.AddRotateXYZOp().Set(Gf.Vec3f(*angle))
    UsdGeom.Scope.Define(stage, "/Render")
    settings = UsdRender.Settings.Define(stage, "/Render/Settings")
    product = UsdRender.Product.Define(stage, "/Render/Camera")
    color = UsdRender.Var.Define(stage, "/Render/Camera/LdrColor")
    color.CreateSourceNameAttr("LdrColor")
    product.CreateOrderedVarsRel().SetTargets([color.GetPath()])
    settings.CreateProductsRel().SetTargets([product.GetPath()])
    for item in (settings, product):
        item.CreateResolutionAttr().Set(Gf.Vec2i(1280, 1280))
        item.CreateCameraRel().SetTargets([camera.GetPath()])
    stage.SetMetadata("renderSettingsPrimPath", "/Render/Settings")


def _author(directory, filename, brains, cases, playback):
    stage = Usd.Stage.CreateNew(str(filename))
    _setup(stage, playback)
    world = stage.GetRootLayer().GetPrimAtPath("/World")
    references = {
        case: {key: _attributes(mesh) for key, mesh in read_meshes(directory / f"{case}.bin").items()}
        for case in cases
    }
    # Keep a single file with no external assets. The crate writer deduplicates
    # identical geometry arrays used by multiple selections.
    with Sdf.ChangeBlock():
        for brain, host in _variant(world, "brain", brains):
            shell = read_meshes(directory / f"{brain}.bin")[0, 0, 0]
            center = (shell[0].min(0) + shell[0].max(0)) / 2
            _write(host, "Specimen", {"xformOp:translate": (
                Sdf.ValueTypeNames.Double3, Gf.Vec3d(*(-center).tolist()))})
            _write(host, "Specimen/Brain/Mesh", _attributes(shell))
            for case, lesion in _variant(host, "lesion", cases):
                refs = references[case]
                _write(lesion, "Specimen/Annotation/Mesh", refs[1, 0, 0])
                samples = read_meshes(directory / f"{brain}-{case}.bin")
                for cutoff, level in _variant(lesion, "cutoff", CUTOFFS):
                    threshold = CUTOFFS[cutoff]
                    initial = refs[2, 0, threshold]
                    _write(level, "Specimen/Initial/Mesh", initial)
                    if playback:
                        _write(level, "Specimen/Current/Day00", initial)
                    for model, result in _variant(level, "model", MODELS):
                        for day in (DAYS[1:] if playback else (56,)):
                            geom = _attributes(samples[MODELS[model], day, threshold])
                            leaf = f"Day{day:02d}" if playback else "Mesh"
                            _write(result, "Specimen/Current/" + leaf, geom)
        world.variantSelections.update(dict(brain=brains[0], lesion=cases[0],
                                            cutoff="low020", model="local"))
    stage.GetRootLayer().Save()


def _check_mesh(stage, name, source):
    node = UsdGeom.Mesh.Get(stage, ROOT + "/" + name)
    _require(node, f"Missing {name}")
    points = np.asarray(node.GetPointsAttr().Get())
    indices = np.asarray(node.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
    _require(np.array_equal(points, source[0]), f"Coordinates differ for {name}")
    _require(np.array_equal(indices, source[1]) or np.array_equal(indices, source[1][:, ::-1]),
             f"Faces differ for {name}")
    normals = np.asarray(node.GetNormalsAttr().Get())
    _require(normals.shape == points.shape and np.isfinite(normals).all()
             and np.allclose((normals ** 2).sum(1), 1., atol=1e-5), f"Invalid normals for {name}")
    _require((np.ptp(points, axis=0) > 0).all(), f"Flat mesh for {name}")
    role = name.split("/")[0]
    material, _ = UsdShade.MaterialBindingAPI(node).ComputeBoundMaterial()
    _require(material and material.GetPath() == "/World/Looks/" + role, f"Missing material for {name}")


def _check_layers(stage):
    world = stage.GetDefaultPrim()
    _require(world and world.GetPath() == "/World", "Missing default prim")
    _require(UsdGeom.GetStageUpAxis(stage) == "Z" and UsdGeom.GetStageMetersPerUnit(stage) == .001,
             "Unexpected unit or orientation")
    _require(len(stage.GetUsedLayers()) == 2, "Stage is not self-contained")
    product = UsdRender.Product.Get(stage, "/Render/Camera")
    _require(product and product.GetCameraRel().GetTargets() == ["/World/Camera"]
             and product.GetOrderedVarsRel().GetTargets() == ["/Render/Camera/LdrColor"]
             and tuple(product.GetResolutionAttr().Get()) == (1280, 1280),
             "Missing render product, camera or color output")
    for key, (role, default, values) in CONTROLS.items():
        variant = world.GetVariantSet(key)
        _require(variant.GetVariantSelection() == default, f"Unexpected {key} default")
        for code, opacity in values.items():
            _require(variant.SetVariantSelection(code), f"Cannot select {code}")
            obj = UsdGeom.Imageable.Get(stage, ROOT + "/" + role)
            _require((obj.ComputeVisibility() != "invisible") == bool(opacity),
                     f"Incorrect {key} visibility")
            mat = UsdShade.Shader.Get(stage, "/World/Looks/" + role + "/Surface")
            _require(np.isclose(mat.GetInput("opacity").Get(), opacity), f"Wrong {role} opacity")
            fallback = UsdGeom.PrimvarsAPI(obj).GetPrimvar("displayOpacity").Get()
            _require(np.isclose(fallback[0], opacity), f"Wrong {role} preview opacity")
        variant.SetVariantSelection(default)


def validate(path, directory, brains, cases, playback):
    """Read back every model, cutoff, placement and frame from the saved stage."""
    stage = Usd.Stage.Open(str(path))
    world = stage.GetDefaultPrim()
    variants = [world.GetVariantSet(key) for key in ("brain", "lesion", "cutoff", "model")]
    valid = UsdValidation.ValidationContext(
        keywords=["UsdCoreValidators", "UsdGeomValidators", "UsdShadeValidators", "UsdLuxValidators"]
    ) if UsdValidation else None
    _require([v.GetVariantSelection() for v in variants] == [brains[0], cases[0], "low020", "local"],
             "Wrong default selections")
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        _check_layers(stage)
        if playback:
            _require(stage.GetStartTimeCode() == 0 and stage.GetEndTimeCode() == 56,
                     "Wrong playback range")
            for day in DAYS:
                for t in (day, day + .99):
                    frames = [p.GetName() for p in stage.GetPrimAtPath(ROOT + "/Current").GetChildren()
                              if UsdGeom.Imageable(p).ComputeVisibility(t) != "invisible"]
                    _require(frames == [f"Day{day:02d}"], f"Wrong active frame on day {t}")
        else:
            _require(not stage.HasAuthoredTimeCodeRange(), "The endpoint stage must be static")
        views = 0
        for brain in brains:
            variants[0].SetVariantSelection(brain)
            shell = read_meshes(directory / f"{brain}.bin")[0, 0, 0]
            _check_mesh(stage, "Brain/Mesh", shell)
            center = (shell[0].min(0) + shell[0].max(0)) / 2
            translation = stage.GetPrimAtPath(ROOT).GetAttribute("xformOp:translate").Get()
            _require(np.allclose(translation, -center), f"Misplaced brain {brain}")
            for case in cases:
                variants[1].SetVariantSelection(case)
                refs = read_meshes(directory / f"{case}.bin")
                _check_mesh(stage, "Annotation/Mesh", refs[1, 0, 0])
                samples = read_meshes(directory / f"{brain}-{case}.bin")
                for cutoff, level in CUTOFFS.items():
                    variants[2].SetVariantSelection(cutoff)
                    _check_mesh(stage, "Initial/Mesh", refs[2, 0, level])
                    if playback:
                        _check_mesh(stage, "Current/Day00", refs[2, 0, level])
                    for model, arm in MODELS.items():
                        variants[3].SetVariantSelection(model)
                        expected = [brain, case, cutoff, model]
                        _require([v.GetVariantSelection() for v in variants] == expected
                                 and not stage.GetCompositionErrors(), "Variant selection failed")
                        for day in (DAYS[1:] if playback else (56,)):
                            leaf = f"Day{day:02d}" if playback else "Mesh"
                            _check_mesh(stage, "Current/" + leaf, samples[arm, day, level])
                        if valid:
                            errors = [e.GetMessage() for e in valid.Validate(stage)
                                      if e.GetType() == UsdValidation.ValidationErrorType.Error]
                            _require(not errors, "OpenUSD validation failed: " + ", ".join(errors))
                        views += 1
    return dict(views=views, frames=views * (len(DAYS) if playback else 1),
                usd_validation=bool(valid), size_bytes=path.stat().st_size)


def export(directory, output, brains=BRAINS, cases=CASES, playback=False):
    """Replace the target only if all layers and geometry validate."""
    directory, output = Path(directory).resolve(), Path(output).resolve()
    for chosen, options in ((brains, BRAINS), (cases, CASES)):
        _require(chosen and len(set(chosen)) == len(chosen) and set(chosen) <= set(options),
                 "Invalid brain or lesion list")
    _require(output.suffix == ".usdc", "Expected an output path ending in .usdc")
    output.parent.mkdir(exist_ok=True, parents=True, mode=0o700)
    with NamedTemporaryFile(dir=output.parent, suffix=".usdc", delete=False) as handle:
        temp = Path(handle.name)
    try:
        _author(directory, temp, brains, cases, playback)
        temp.chmod(0o600)
        report = validate(temp, directory, brains, cases, playback)
        temp.replace(output)
        return report
    finally:
        temp.unlink(missing_ok=True)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--brains", nargs="+", choices=BRAINS, default=BRAINS)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=CASES)
    parser.add_argument("--playback", action="store_true", help="Require all five saved days")
    opts = parser.parse_args()
    try:
        print(json.dumps(export(opts.directory, opts.output, opts.brains, opts.cases, opts.playback)))
    except (OSError, KeyError, ValueError) as exc:
        parser.exit(1, f"OpenUSD export failed. {exc}\n")
