"""Export registered RAS fields (arrays in ZYX order) to an OpenUSD comparison.

Run with --input run.npz --out bundle/scene.usdc. Keep scene_assets/ beside
the file. The scene and its textures inherit the input data's restrictions.
The optional randomized and regional trajectories show the same shuffled
automaton histories with rates matched globally or within eight regions.
"""
import argparse
import os
from pathlib import Path

import numpy as np
from matplotlib import get_data_path
from PIL import Image, ImageDraw, ImageFont
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdRender, UsdShade, Vt
from scipy import ndimage as ndi
from skimage.measure import marching_cubes

WIDTH, HEIGHT = 1920, 1080
LEVEL = 0.20
CENTERS = {2: (490, 1430), 3: (320, 960, 1600), 4: (240, 720, 1200, 1680)}
MINT, GOLD, LILAC = (78, 223, 201), (255, 190, 85), (196, 159, 255)
WHITE, MUTED = (233, 244, 249), (151, 181, 202)


def _material(stage, name, color, texture=None, emission=None):
    """Use Preview Surface for portability. Labels emit their own light."""
    path = "/World/Looks/" + name
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    types = Sdf.ValueTypeNames
    shader.CreateInput("diffuseColor", types.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("roughness", types.Float).Set(.68)
    if emission is not None:
        shader.CreateInput("emissiveColor", types.Color3f).Set(Gf.Vec3f(*emission))
    if texture:
        reader = UsdShade.Shader.Define(stage, path + "/UV")
        reader.CreateIdAttr("UsdPrimvarReader_float2")
        reader.CreateInput("varname", types.String).Set("st")
        image = UsdShade.Shader.Define(stage, path + "/Texture")
        image.CreateIdAttr("UsdUVTexture")
        image.CreateInput("file", types.Asset).Set(Sdf.AssetPath(texture))
        image.CreateInput("sourceColorSpace", types.Token).Set("sRGB")
        image.CreateInput("st", types.Float2).ConnectToSource(reader.CreateOutput("result", types.Float2))
        shader.CreateInput("emissiveColor", types.Color3f).ConnectToSource(
            image.CreateOutput("rgb", types.Float3))
        shader.CreateInput("ior", types.Float).Set(1.0)
    mat.CreateSurfaceOutput().ConnectToSource(shader.CreateOutput("surface", types.Token))
    return mat


def _mesh(stage, path, points, faces, mat, uv=None, normals=None):
    mesh = UsdGeom.Mesh.Define(stage, path)
    points = np.ascontiguousarray(points, dtype="f")
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points))
    mesh.CreateExtentAttr([Gf.Vec3f(*points.min(0).tolist()), Gf.Vec3f(*points.max(0).tolist())])
    indices = np.ascontiguousarray(faces, dtype="i")
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(indices.ravel()))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces), indices.shape[1], "i")))
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDoubleSidedAttr(True)
    if normals is not None:
        mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(normals, dtype="f")))
        mesh.SetNormalsInterpolation("vertex")
    if uv is not None:
        primvar = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex")
        primvar.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(uv, dtype="f")))
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
    return mesh


def _surface(field, level, origin, mm):
    if field.max() <= level:
        return
    # Close exposed faces even where a tumor meets the volume boundary.
    points, faces, normals, _ = marching_cubes(np.pad(field, 1), level, allow_degenerate=False)
    # Reversing ZYX into XYZ reverses handedness. Check against the outward normals.
    p = (points[:, ::-1] - 1 - origin) * mm
    n = normals[:, ::-1]
    a, b, c = p[faces].transpose(1, 0, 2)
    if np.sum(np.cross(b-a, c-a) * n[faces[:, 0]]) < 0:
        faces = faces[:, ::-1]
    return p, faces, n


def _cut_surface(field, z, yc, level, origin, mm):
    # The anterior cut starts at these two planes. Keep one voxel of sublevel
    # context wherever the mesh is interpolated, and zero-pad only outside it.
    cut = field[z:, yc:]
    inside = cut >= np.float32(level)
    if not inside.any():
        return
    slices = []
    for axis, length in enumerate(inside.shape):
        indices = np.flatnonzero(inside.any(axis=tuple(i for i in range(3) if i != axis)))
        slices.append(slice(max(0, indices[0]-1), min(length, indices[-1]+2)))
    offset = np.array([s.start for s in slices[::-1]]) + (0, yc, z)
    return _surface(cut[tuple(slices)], level, origin - offset, mm)


def _slice(mask, mm):
    """Make a cut surface only over occupied pixels. UVs follow RAS voxel centers."""
    h, w = mask.shape
    y, x = np.nonzero(mask)
    a = y*(w+1) + x
    corners, inverse = np.unique(np.stack((a, a+1, a+w+2, a+w+1), 1), return_inverse=True)
    y, x = np.divmod(corners, w+1)
    points = np.column_stack((x-w/2, y-h/2, np.full(len(x), .04))) * mm
    return points, inverse.reshape(-1, 4), np.column_stack((x/w, y/h))


def _texture_painter(t1, baseline, label, level):
    # The T1 and reference contours are constant across all models and times.
    factor = max(3, min(8, round(1024 / max(t1.shape))))
    def scaled(a):
        return ndi.zoom(a.astype("f", copy=False), factor, order=1, mode="nearest", grid_mode=True)
    gray = np.clip(scaled(t1), 0, 1)**1.15
    rgb = np.array([14, 26, 39]) + gray[..., None] * [191, 197, 200]
    background = rgb.astype("uint8")
    contours = []
    for region, color in [(scaled(label) >= .5, LILAC), (scaled(baseline) >= level, GOLD)]:
        edge = ndi.binary_dilation(region, iterations=max(1, factor//2)) ^ ndi.binary_erosion(region)
        contours.append((np.nonzero(edge), color))

    def paint(field):
        density = scaled(field)
        active = density >= level
        alpha = np.clip((density[active]-level)*.8 + .5, 0, .94)
        pixels = rgb[active]
        image = background.copy()
        image[active] = pixels + alpha[:, None] * (np.array(MINT) - pixels)
        for edge, color in contours:
            image[edge] = color
        return Image.fromarray(np.ascontiguousarray(image[::-1]))
    return paint


def _plate(days, index, volumes, px_per_mm, level=LEVEL, case=None, brain_code=None):
    day = days[index]
    count = len(volumes)
    centers = CENTERS[count]
    # Keep headings and scale in one camera-aligned plane outside the anatomy.
    img = Image.new("RGB", (WIDTH, HEIGHT), "#091421")
    draw = ImageDraw.Draw(img)
    fonts = Path(get_data_path()) / "fonts" / "ttf"
    def text(x, y, label, size, color=WHITE, bold=False, anchor="lm"):
        face = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
        draw.text((x, y), label, fill=color, font=ImageFont.truetype(str(fonts / face), size),
                  anchor=anchor)
    rule = "#294054"
    draw.rectangle((0, 0, WIDTH, 116), fill="#102337")
    draw.rectangle((56, 35, 63, 81), fill=MINT)
    text(84, 57, "Glioma growth", 44, bold=True)
    subtitle = "Synthetic T1   /   BraTS annotation   /   One simulation per model"
    if case:
        subtitle = f"{case}    /    Synthetic T1    /    BraTS annotation    /    Density ≥ {level:.2f}"
    if brain_code:
        subtitle = f"Synthetic brain {brain_code}    /    BraTS lesion {case}    /    Density ≥ {level:.2f}"
    text(505, 60, subtitle, 25, MUTED)
    text(1858, 57, f"Day {day:02d}", 43, MINT, True, "rm")
    for left, right in zip(centers, centers[1:]):
        x = (left+right)//2
        draw.line((x, 155, x, 798 if count == 4 else 879), fill=rule, width=2)
    titles = {
        2: ("Fisher–Kolmogorov", "FK + cellular automaton"),
        3: ("Fisher–Kolmogorov", "FK + local CA", "FK + shuffled CA"),
        4: ("Fisher–Kolmogorov", "FK + local CA", "Global rate match", "Regional rate match"),
    }[count]
    half = {2: 398, 3: 272, 4: 204}[count]
    for center, title, vol in zip(centers, titles, volumes):
        if count == 4:
            text(center, 172, title, 30, WHITE, True, "mm")
            text(center, 228, f"{vol:.1f} mL", 35, MINT, True, "mm")
        else:
            text(center-half, 174, title, 29 if count == 3 else 32, bold=True)
            text(center+half, 174, f"{vol:.1f} mL", 29, MINT, True, "rm")
        line_y = 271 if count == 4 else 214
        draw.line((center-half, line_y, center+half, line_y), fill=rule, width=2)
        text(center-half-7, 551, "L", 22, MUTED, True, "mm")
        text(center+half+7, 551, "R", 22, MUTED, True, "mm")
    if count == 4:
        text(WIDTH//2, 851, "Both controls use the same shuffled CA histories. Rates match across "
             "all tissue or within 8 regions defined by initial density and diffusivity.",
             23, MUTED, anchor="mm")
    draw.line((60, 905, 1860, 905), fill=rule, width=2)
    for x, label, color in [(84, f"Density ≥ {level:.2f}", MINT), (432, "Day 0 contour", GOLD),
                            (773, "BraTS label", LILAC)]:
        draw.rounded_rectangle((x, 943, x+29, 951), 4, color)
        text(x+45, 947, label, 23)
    delta = volumes[1] - volumes[0 if count == 2 else -1]
    label = f"{delta:+.2f}" if abs(delta) >= .005 else "0.00"
    comparison = {2: "Hybrid − FK", 3: "Local − shuffled", 4: "Local − regional"}[count]
    text(1060, 947, f"{comparison}    {label} mL", 23, MINT, True)
    span = 20 if px_per_mm < 9 else 5
    start = 1817 - span*px_per_mm
    draw.line((start, 948, 1817, 948), fill=WHITE, width=3)
    for x in (start, 1817):
        draw.line((x, 941, x, 955), fill=WHITE, width=3)
    text(start-22, 947, f"{span} mm", 21, WHITE, anchor="rm")
    draw.line((84, 1002, 1817, 1002), fill=rule, width=3)
    for d in days:
        x = 84 + 1733*d/max(1, days[-1])
        color = MINT if d == day else MUTED
        draw.ellipse((x-6, 996, x+6, 1008), fill=color)
        text(x, 1037, str(d), 21, color, True, "mm")
    return img


def _snapshot(stage, index, days):
    """Visibility is held between samples, even if topology or components change."""
    root = f"/World/Snapshots/Day{days[index]}"
    vis = UsdGeom.Xform.Define(stage, root).CreateVisibilityAttr()
    vis.Set("invisible" if index else "inherited")
    if index:
        vis.Set("invisible", 0)
    vis.Set("inherited", days[index])
    if index+1 < len(days):
        vis.Set("invisible", days[index+1])
    return root


def export_scene(source, out, *, level=LEVEL, case=None):
    if level not in (.20, .30) or (case is not None and case not in
                                    {f"C{i:02d}" for i in range(1, 11)}):
        raise ValueError("Expected cutoff 0.20 or 0.30 and optional case C01 through C10")
    _export_views(source, [(out, level)], case=case)


def _export_views(source, targets, *, case, brain_code=None):
    """Load each trajectory, smooth anatomy and triangulate the cortex once per cell."""
    with np.load(source, allow_pickle=False) as data:
        days = data["days"]
        if days.ndim != 1 or not len(days) or days[0] != 0 or not np.all(np.diff(days) > 0) or not np.all(days == days.astype(int)):
            raise ValueError("days must be strictly increasing integer offsets from day zero")
        days = days.astype(int).tolist()
        mm = float(data["spacing"].item())
        mask, brain, initial, labels = (data[key] for key in ("mask", "brain", "c0", "labels"))
        fields = {"Fisher": data["fk"], "Hybrid": data["hybrid"]}
        if "randomized" in data:
            fields["Randomized"] = data["randomized"]
        if "regional" in data:
            if "Randomized" not in fields:
                raise ValueError("A regional trajectory requires the randomized control")
            fields["Regional"] = data["regional"]
    if not np.isfinite(mm) or mm <= 0 or mask.ndim != 3 or not mask.any():
        raise ValueError("Expected a non-empty 3D mask and positive isotropic spacing")
    if any(x.shape != mask.shape for x in (brain, initial, labels)) or any(
            x.shape != (len(days), *mask.shape) for x in fields.values()):
        raise ValueError("All arrays must share the same 3D grid and time axis")
    if brain_code and (len(fields) != 4 or days != [0, 7, 14, 28, 56]):
        raise ValueError("Anatomy grid requires four models and all five snapshot days")
    # Use one plane for all models and every day, picked only from the baseline.
    z = int(np.argmax(initial.sum((1, 2))))
    yc = int(np.argmax(initial[z].sum(1)))
    _, h, w = mask.shape
    origin = np.array([(w-1)/2, (h-1)/2, z])
    cortex = mask.astype(bool).copy()
    cortex[z+1:] = False
    if not cortex[z].any():
        raise ValueError("No tissue at baseline tumor slice")
    bounds = ndi.find_objects(cortex.astype("u1"))[0]
    _, y, x = bounds
    centers = dict(zip(fields, CENTERS[len(fields)]))
    available_width, available_height = {2: (742, 623), 3: (502, 623), 4: (376, 480)}[len(fields)]
    size = min(available_width/(x.stop-x.start), available_height/(y.stop-y.start)) / mm
    cx, cy = ((x.start+x.stop-w)*mm/2, (y.start+y.stop-h)*mm/2)
    solid = ndi.gaussian_filter(cortex.astype("f"), .8)
    solid[z:] = 0
    shell = _surface(solid, .5, origin, mm)
    section = _slice(ndi.binary_fill_holes(cortex[z]), mm)
    del solid, cortex
    for target, level in targets:
        paint = _texture_painter(brain[z], initial[z], labels[z] > 0, level)
        _write_view(target, days, fields, mm, origin, z, yc, centers, size, cx, cy,
                    shell, section, paint, level, case, brain_code)


def _write_view(out, days, fields, mm, origin, z, yc, centers, size, cx, cy,
                shell, section, paint, level, case, brain_code):
    out = Path(out).resolve()
    assets = out.parent / (out.stem + "_assets")
    assets.mkdir(mode=0o700, parents=True, exist_ok=True)
    stage = Usd.Stage.CreateNew(str(out))
    UsdGeom.SetStageMetersPerUnit(stage, .001)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    if brain_code:
        world = stage.GetDefaultPrim()
        world.CreateAttribute("comparison:brain", Sdf.ValueTypeNames.Token).Set(brain_code)
        world.CreateAttribute("comparison:case", Sdf.ValueTypeNames.Token).Set(case)
        world.CreateAttribute("comparison:cutoff", Sdf.ValueTypeNames.Double).Set(level)
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(days[-1])
    stage.SetFramesPerSecond(7)
    stage.SetTimeCodesPerSecond(7)
    camera = UsdGeom.Camera.Define(stage, "/World/Camera")
    camera.CreateProjectionAttr("orthographic")
    camera.CreateHorizontalApertureAttr(WIDTH * 10 / size)
    camera.CreateVerticalApertureAttr(HEIGHT * 10 / size)
    camera.CreateClippingRangeAttr(Gf.Vec2f(.1, 3000))
    camera.AddTranslateOp().Set((0, 0, 1000))
    UsdGeom.Scope.Define(stage, "/Render")
    product = UsdRender.Product.Define(stage, "/Render/Camera")
    product.CreateCameraRel().SetTargets([camera.GetPath()])
    product.CreateResolutionAttr(Gf.Vec2i(WIDTH, HEIGHT))
    color = UsdRender.Var.Define(stage, "/Render/Camera/LdrColor")
    color.CreateSourceNameAttr("LdrColor")
    product.CreateOrderedVarsRel().SetTargets([color.GetPath()])
    for angle, intensity, name in [((-32, -40, 0), 1400, "Key"), ((21, 42, 0), 410, "Fill")]:
        light = UsdLux.DistantLight.Define(stage, "/World/" + name)
        light.CreateIntensityAttr(intensity)
        light.CreateAngleAttr(8)
        light.AddRotateXYZOp().Set(angle)
    cortex_mat = _material(stage, "Anatomy", (.23, .33, .45), emission=(.014, .027, .048))
    tumor_mat = _material(stage, "Front", (.055, .66, .52), emission=(.008, .085, .065))
    def panel(root, model):
        group = UsdGeom.Xform.Define(stage, f"{root}/{model}")
        offset = centers[model] - WIDTH/2
        group.AddTranslateOp().Set((offset/size-cx, 12/size-cy*np.cos(np.deg2rad(22)), 0))
        group.AddRotateXOp().Set(-22)
        return str(group.GetPath())
    def painted(name, image):
        file = assets / (name + ".png")
        image.save(file, compress_level=3)
        file.chmod(0o600)
        return _material(stage, name, (0, 0, 0), "./" + file.relative_to(out.parent).as_posix())
    for model in fields:
        base = panel("/World/Anatomy", model)
        if shell is not None:
            _mesh(stage, base+"/Cortex", shell[0], shell[1], cortex_mat, normals=shell[2])
    plane, quads, uv = section
    backdrop = np.array([[-960, -540], [960, -540], [960, 540], [-960, 540]]) / size
    backdrop = np.column_stack((backdrop, np.full(4, -500)))
    for i, d in enumerate(days):
        root = _snapshot(stage, i, days)
        volumes = [np.count_nonzero(a[i] >= np.float32(level))*mm**3/1000 for a in fields.values()]
        mat = painted(f"Caption{d}", _plate(days, i, volumes, size, level, case, brain_code))
        _mesh(stage, root+"/Legend", backdrop, [[0, 1, 2, 3]], mat,
              [[0, 0], [1, 0], [1, 1], [0, 1]])
        for model, series in fields.items():
            group = panel(root, model)
            field = series[i]
            mat = painted(f"{model}{d}", paint(field[z]))
            _mesh(stage, group+"/Slice", plane, quads, mat, uv)
            # Retain the anterior half above the slice so both underlying contours
            # remain visible on the posterior half. Counts always use the full field.
            tumor = _cut_surface(field, z, yc, level, origin, mm)
            if tumor is not None:
                _mesh(stage, group+"/Tumor", tumor[0], tumor[1], tumor_mat, normals=tumor[2])
    stage.GetRootLayer().Save()
    out.chmod(0o600)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--level", type=float, choices=(.20, .30), default=LEVEL)
    parser.add_argument("--case", help="Anonymous cohort code C01 through C10")
    args = parser.parse_args()
    # Keep private geometry owner-only from the moment the CLI creates it.
    os.umask(0o077)
    export_scene(args.input, args.out, level=args.level, case=args.case)
