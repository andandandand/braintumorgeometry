"""Private 160³ brain placement. All build, render and audit files stay on the host."""

import argparse
import ctypes
import errno
import json
import os
from pathlib import Path
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import zipfile
import zlib

import numpy as np

if __package__:
    from .coupled_native import KEYS, VIEWS, GROUPS, LOOK
    from .coupled_native_render import capture, SHADER
    from .native import configure_stage
else:
    from coupled_native import KEYS, VIEWS, GROUPS, LOOK
    from coupled_native_render import capture, SHADER
    from native import configure_stage

SIZE = (160,)*3
PALETTE = {**LOOK, "brain": (.0016, (.73, .83, 1.)),
           "P": (.125, (1.,.026,.03)), "I": (.037,(1.,.26,.028)),
           "N": (.14,(.52,.07,1.)), "E": (.017,(1.,.76,.008))}
VIEWS = {**VIEWS, "Core": (0,0,1)}
PRIVATE = "Private research placement on generated anatomy. Simulations are not clinical forecasts."


def isolate_network():
    """Deny Internet sockets in this Linux worker and its children, including RTX."""
    if sys.platform != "linux":
        raise RuntimeError("The private command line requires the isolated Linux runtime")
    sec = ctypes.CDLL("libseccomp.so.2")
    sec.seccomp_init.restype = ctypes.c_void_p
    ctx = ctypes.c_void_p(sec.seccomp_init(0x7fff0000))  # SCMP_ACT_ALLOW
    if not ctx:
        raise RuntimeError("Cannot create socket restrictions")

    class Comparison(ctypes.Structure):
        _fields_ = [("arg", ctypes.c_uint), ("op", ctypes.c_uint),
                    ("datum_a", ctypes.c_uint64), ("datum_b", ctypes.c_uint64)]

    try:
        nr = sec.seccomp_syscall_resolve_name(b"socket")
        if nr < 0:
            raise RuntimeError("No socket syscall for this architecture")
        for family in (socket.AF_INET, socket.AF_INET6, socket.AF_PACKET, socket.AF_VSOCK):
            cmp = Comparison(0, 4, int(family), 0)  # SCMP_CMP_EQ
            if sec.seccomp_rule_add_array(ctx, 0x50000 | errno.EPERM, nr, 1, ctypes.byref(cmp)):
                raise RuntimeError("Cannot install socket restriction")
        # Synchronize existing interpreter threads as well as future RTX workers.
        if sec.seccomp_attr_set(ctx, 4, 1) or sec.seccomp_load(ctx):
            raise RuntimeError("Cannot activate worker network restriction")
    finally:
        sec.seccomp_release(ctx)
    for family in (socket.AF_INET, socket.AF_INET6):
        try:
            sock = socket.socket(family, socket.SOCK_STREAM)
        except PermissionError:
            continue
        sock.close()
        raise RuntimeError("Network restriction verification failed")


def atlas(path, rgb):
    """16 by 10 axial tiles in normalized RGB16 with a bottom-left UV origin."""
    if (rgb.shape != (*SIZE, 3) or not np.isfinite(rgb).all()
            or rgb.min() < -1e-6 or rgb.max() > 1+1e-6):
        raise ValueError("Invalid input shape, bounds or finite values")
    packed = np.rint(np.clip(rgb,0,1)*65535).astype(">u2")
    tiles = packed[:,::-1].reshape(10,16,160,160,3)
    img = tiles.transpose(0,2,1,3,4).reshape(1600,2560,3)
    rows = b"".join(b"\0"+row.tobytes() for row in img)

    def chunk(tag, data):
        crc = zlib.crc32(data, zlib.crc32(tag))
        return struct.pack(">I",len(data))+tag+data+struct.pack(">I",crc)

    header = struct.pack(">IIBBBBB",2560,1600,16,2,0,0,0)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR",header)
                     + chunk(b"IDAT",zlib.compress(rows,2)) + chunk(b"IEND",b""))


def geometry(origin, labels):
    origin = np.asarray(origin,dtype=float)
    if (origin.shape != (3,) or not np.isfinite(origin).all() or labels.shape != SIZE
            or not np.any(labels)):
        raise ValueError("Missing origin or annotation")
    region = labels == 1
    if not region.any():
        region = labels != 0
    target = np.argwhere(region).mean(axis=0)[::-1] + origin
    center = origin+79.5
    return {"center": center.tolist(), "target": target.tolist(), "origin": origin.tolist()}


def projected_centroid(plane, width_px):
    """Map a scalar display plane's center of mass to 512² pixel coordinates."""
    signal = np.asarray(plane,dtype=float)
    if not np.isfinite(signal).all() or signal.sum() <= 0:
        raise ValueError("Missing signal for projected alignment check")
    y,x = np.indices(signal.shape)
    return np.array([(((t+.5)/signal.shape[0]-.5)*width_px+255.5)*signal
                     for t in (x,y)]).sum(axis=(1,2))/signal.sum()


def baseline_centroid(n):
    optical_depth = PALETTE["N"][0]*np.minimum(n/.8,1.).sum(axis=0,dtype=float)
    # X-right, Y-up in the authored axial camera. Images use a top-left origin.
    return projected_centroid((-np.expm1(-optical_depth))[::-1], 160*512/172)


def build(root, initial, snapshots, days):
    root.mkdir(mode=0o700,parents=True,exist_ok=False)
    images = root / "textures"
    images.mkdir(mode=0o700)
    with np.load(initial,allow_pickle=False) as data:
        geom = geometry(data["origin_xyz"],data["labels"])
        mask = data["mask"]
        if mask.shape != SIZE or mask.dtype != np.bool_:
            raise ValueError("Invalid placement mask")
        brain = np.where(mask,data["brain"],0).astype(np.float32)
        atlas(images/"brain.png",np.stack((brain,)*3,axis=-1))
    # A fluid index is not a fraction. Normalize by one common scale for all dates.
    fluid_scale = 1.
    for d in days:
        with np.load(snapshots/f"day{d:03}.npz",allow_pickle=False) as data:
            fluid_scale = max(fluid_scale, float(data["E"][mask].max()))
    geom["fluid_scale"] = fluid_scale
    for d in days:
        with np.load(snapshots/f"day{d:03}.npz",allow_pickle=False) as data:
            for group in GROUPS:
                channels = []
                for key in group:
                    field = data[key]
                    if field.shape != SIZE:
                        raise ValueError("Snapshot grid mismatch")
                    field = np.where(mask,field,0).astype(np.float32)
                    if key == "E":
                        field /= fluid_scale
                    if key == "N" and d == days[0]:
                        geom["baseline_N_xy_px"] = baseline_centroid(field).tolist()
                    channels.append(field)
                atlas(images / f"{group}{d:03}.png", np.stack(channels,-1))
        print(f"Encoded saved day {d}",flush=True)
    author(root,geom,days)
    verify(root)


def controls(days, geom):
    hi = geom["center"][2]+80
    lo = hi-160
    cut = geom["target"][2]
    return [
        ("reference",days[0],KEYS,1.,hi), ("hold",days[0],KEYS,1.,hi),
        ("empty",days[0],(),1.,hi),
        *((f"only_{k}",days[0],(k,),1.,hi) for k in KEYS),
        ("quarter_N",days[0],("N",),.25,hi),
        ("half_N",days[0],("N",),1.,cut), ("before_N",days[0],("N",),1.,lo),
        ("no_E",days[0],("brain","P","I","N"),1.,hi),
        ("no_N",days[0],("brain","P","I","E"),1.,hi),
        ("no_brain",days[0],tuple("PINE"),1.,hi),
        ("cut",days[0],KEYS,1.,cut), ("late",days[-1],KEYS,1.,hi),
        ("late_N",days[-1],("N",),1.,hi), ("replay",days[0],KEYS,1.,hi)
    ]


def author(root, geom, days):
    from pxr import Sdf, Usd, UsdGeom, UsdShade, Gf
    shader_file = Path(__file__).with_suffix(".mdl")
    shutil.copyfile(shader_file,root/shader_file.name)
    stage = configure_stage(root/"Placement.usda")
    stage.SetEndTimeCode(days[-1])
    stage.GetRootLayer().documentation = PRIVATE
    stage.GetAttributeAtPath("/Render/Camera.omni:rtx:pt:samplesPerPixel").Set(1)
    stage.GetAttributeAtPath("/World/Key.inputs:intensity").Set(0.)
    t = Sdf.ValueTypeNames
    center = Gf.Vec3d(*geom["center"])
    target = Gf.Vec3d(*geom["target"])
    box = UsdGeom.Cube.Define(stage,"/World/Domain")
    box.CreateSizeAttr(160.)
    box.CreateExtentAttr([(-80,)*3,(80,)*3])
    box.AddTranslateOp().Set(center)
    mat = UsdShade.Material.Define(stage,"/World/Transfer")
    shader = UsdShade.Shader.Define(stage,"/World/Transfer/Shader")
    shader.SetSourceAsset(Sdf.AssetPath("./"+shader_file.name),"mdl")
    shader.SetSourceAssetSubIdentifier("Placement","mdl")
    mat.CreateSurfaceOutput("mdl").ConnectToSource(shader.CreateOutput("out",t.Token))
    UsdShade.MaterialBindingAPI.Apply(box.GetPrim()).Bind(mat)
    for k,(gain,tint) in PALETTE.items():
        shader.CreateInput("gain_"+k,t.Float).Set(gain)
        shader.CreateInput("tint_"+k,t.Color3f).Set(tint)
    shader.CreateInput("center",t.Float3).Set(Gf.Vec3f(center))
    shader.CreateInput("fluid_scale",t.Float).Set(geom.get("fluid_scale",1.))
    ray = shader.CreateInput("ray",t.Float3)
    cut = shader.CreateInput("clip_z",t.Float)
    camera = UsdGeom.Camera.Get(stage,"/World/Camera")
    camera.ClearXformOpOrder()
    for prop in ("xformOp:translate","horizontalAperture","verticalAperture"):
        camera.GetPrim().RemoveProperty(prop)
    transform = camera.AddTransformOp()
    variants = stage.GetDefaultPrim().GetVariantSets().AddVariantSet("view")
    for label, direction in VIEWS.items():
        variants.AddVariant(label)
        variants.SetVariantSelection(label)
        with variants.GetVariantEditContext():
            eye = Gf.Vec3d(*direction).GetNormalized()
            up = Gf.Vec3d(0,1,0) if label in ("Axial","Core") else Gf.Vec3d(0,0,1)
            focal = target if label=="Core" else center
            aperture = {"Core": 1050., "Oblique": 2070.}.get(label,1720.)
            camera.CreateHorizontalApertureAttr().Set(aperture)
            camera.CreateVerticalApertureAttr().Set(aperture)
            transform.Set(Gf.Matrix4d().SetLookAt(focal+eye*265,focal,up).GetInverse())
            ray.Set(Gf.Vec3f(-eye))
            cut.Set(target[2] if label=="Core" else center[2]+80)
    variants.SetVariantSelection("Axial")
    for group in (*GROUPS,"anatomy"):
        attr = shader.CreateInput(group.lower(),t.Asset).GetAttr()
        attr.SetColorSpace("raw")
        if group=="anatomy":
            attr.Set(Sdf.AssetPath("textures/brain.png"))
        else:
            attr.Set(Sdf.AssetPath(f"textures/{group}{days[0]:03}.png"))
            for d in days:
                attr.Set(Sdf.AssetPath(f"textures/{group}{d:03}.png"),d)
    stage.GetRootLayer().Save()

    for view in ("Core","Oblique","Controls"):
        variant = Usd.Stage.CreateNew(str((root/f"{view}.usda").resolve()))
        variant.GetRootLayer().subLayerPaths = ["Placement.usda"]
        if view != "Controls":
            variant.GetPrimAtPath("/World").GetVariantSet("view").SetVariantSelection(view)
        else:
            tests = controls(days,geom)
            variant.SetTimeCodesPerSecond(1)
            variant.SetStartTimeCode(0)
            variant.SetEndTimeCode(len(tests)-1)
            variant.GetRootLayer().documentation = "Test ordinals only. "+PRIVATE
            for i,(_,d,shown,factor,clip) in enumerate(tests):
                for k in KEYS:
                    gain = PALETTE[k][0] or (.009 if shown == (k,) else 0.)
                    variant.GetAttributeAtPath(SHADER+"gain_"+k).Set(gain*factor if k in shown else 0.,i)
                for group in GROUPS:
                    variant.GetAttributeAtPath(SHADER+group.lower()).Set(
                        Sdf.AssetPath(f"textures/{group}{d:03}.png"),i)
                variant.GetAttributeAtPath(SHADER+"clip_z").Set(clip,i)
        variant.GetRootLayer().Save()
    (root/"manifest.json").write_text(json.dumps(dict(**geom,days=list(days),
        provenance=PRIVATE,spacing_mm=1,axis_order="ZYX",arm="M2"),indent=2)+"\n")


def verify(root):
    from pxr import Gf, Usd, UsdGeom
    info = json.loads((root/"manifest.json").read_text())
    scene = Usd.Stage.Open(str((root/"Placement.usda").resolve()))
    days = info["days"]
    if (UsdGeom.GetStageMetersPerUnit(scene) != .001 or UsdGeom.GetStageUpAxis(scene) != "Z"
            or scene.GetEndTimeCode()!=days[-1] or scene.GetTimeCodesPerSecond()!=1):
        raise ValueError("Invalid native geometry or clock")
    center = scene.GetAttributeAtPath("/World/Domain.xformOp:translate").Get()
    if not np.allclose(center,np.array(info["origin"])+79.5,atol=.001,rtol=0):
        raise ValueError("Incorrect RAS placement")
    for label in VIEWS:
        scene.GetDefaultPrim().GetVariantSet("view").SetVariantSelection(label)
        camera = UsdGeom.Camera.Get(scene,"/World/Camera")
        matrix = camera.ComputeLocalToWorldTransform(0)
        ray = scene.GetAttributeAtPath(SHADER+"ray").Get()
        if not np.allclose(matrix.TransformDir(Gf.Vec3d(0,0,-1)),ray,atol=1e-6):
            raise ValueError(f"{label} camera and shader disagree")
        target = np.array(info["target"] if label=="Core" else info["center"])
        if not np.allclose(np.array(matrix.ExtractTranslation())+265*np.array(ray),target,atol=.001):
            raise ValueError("Camera is not centered on the target")
    def check_file(asset,expected):
        file = root/expected
        if not file.is_file() or not asset or Path(asset.path)!=Path(expected) or Path(asset.resolvedPath)!=file.resolve():
            raise ValueError(f"Unresolved display asset {expected}")
    check_file(scene.GetAttributeAtPath("/World/Transfer/Shader.info:mdl:sourceAsset").Get(),"placement_native.mdl")
    check_file(scene.GetAttributeAtPath(SHADER+"anatomy").Get(),"textures/brain.png")
    for group in GROUPS:
        attr = scene.GetAttributeAtPath(SHADER+group.lower())
        if attr.GetTimeSamples()!=days:
            raise ValueError("Incorrect animation time samples")
        for d in days:
            check_file(attr.Get(d),f"textures/{group}{d:03}.png")
    return info


def bad_window(directory, schedule):
    """Bracket an implausible jump or a duplicate in a changing daily sequence."""
    from PIL import Image
    prior = None
    bad = []
    for i,(_,name) in enumerate(schedule):
        with Image.open(directory/(name+".png")) as im:
            current = np.asarray(im.convert("RGB"),np.float32)
        if prior is not None:
            delta = np.abs(current-prior).mean(dtype=np.float64)
            if delta <= 0 or delta > 15:
                bad.append(i-1)
        prior = current
    if not bad:
        return None
    lo,hi = bad[0],bad[-1]+1
    if hi-lo < 2:
        lo,hi = max(0,lo-1),min(len(schedule)-1,hi+1)
    return lo,hi


def stabilize(directory, schedule, recapture):
    """Retry from the same saved arrays. Never interpolate a failed date."""
    from PIL import Image
    bounds = bad_window(directory,schedule)
    if not bounds:
        return
    lo,hi = bounds
    window = schedule[lo:hi+1]
    scratch = Path(tempfile.mkdtemp(prefix="warmup-",dir=directory.parent.parent))
    fresh = scratch/"retry"
    recapture(fresh,window)
    if bad_window(fresh,window):
        raise ValueError("A daily texture still failed to settle after retry")
    for _,name in (window[0],window[-1]):
        with Image.open(directory/(name+".png")) as old, Image.open(fresh/(name+".png")) as new:
            if not np.array_equal(np.asarray(old),np.asarray(new)):
                raise ValueError("Retry bracket mismatch. Rerender the full sequence at high passes.")
    report = json.loads((directory/"frames.json").read_text())
    updated = json.loads((fresh/"frames.json").read_text())
    for _,name in window[1:-1]:
        (directory/(name+".png")).rename(scratch/(name+".png"))
        shutil.copy2(fresh/(name+".png"),directory/(name+".png"))
        report["frames"][name] = updated["frames"][name]
    report["warm_up_retry"] = {"dates":[d for d,_ in window[1:-1]],"retry_passes":64,
        "bracketing_images":"pixel-identical", "reason":"texture readiness check"}
    (directory/"frames.json").write_text(json.dumps(report,indent=2)+"\n")


def render(root, output, mode, passes, retry=None):
    # Capture starts a standalone renderer. Do not initialize usd-core in this process.
    info = json.loads((root/"manifest.json").read_text())
    days = info["days"]
    if mode == "Controls":
        schedule = [(i,r[0]) for i,r in enumerate(controls(days,info))]
    else:
        saved = (days[0],days[-1]) if mode == "Oblique" else days
        schedule = [(d,f"day{d:03}") for d in saved]
    if retry is not None:
        capture(root/f"{mode}.usda",output,[pair for pair in schedule if retry[0]<=pair[0]<=retry[1]],64)
        return
    capture(root/f"{mode}.usda",output/mode,schedule,passes)
    if mode in ("Placement","Core"):
        def recapture(target,selection):
            subprocess.run([sys.executable,str(Path(__file__).resolve()),"render",str(root),
                "--mode",mode,"--output",str(target),"--retry",
                str(selection[0][0]),str(selection[-1][0])],check=True)
        stabilize(output/mode,schedule,recapture)


def audit(root, proof):
    from PIL import Image
    info = verify(root)
    days = info["days"]

    def frame(name, group="Controls"):
        with Image.open(proof/group/(name+".png")) as im:
            a = np.asarray(im.convert("RGB"),np.float32)
        if a.shape != (512,512,3):
            raise ValueError("Invalid native capture size")
        return a

    def diff(a,b):
        return float(np.abs(a-b).mean(dtype=np.float64))

    first = frame("reference")
    changes = {name:diff(first,frame(name)) for name in
               ("hold","replay","no_N","no_E","no_brain","cut","late")}
    if max(changes["hold"],changes["replay"]) > .1:
        raise ValueError("Replay or held-time comparison failed")
    if min(changes[k] for k in ("no_N","no_E","no_brain","cut","late")) <= .01:
        raise ValueError("Missing channel or temporal response")
    if frame("empty").max() or frame("before_N").max():
        raise ValueError("Empty or fully clipped control is not black")
    for key in KEYS:
        if frame("only_"+key).max() < 5:
            raise ValueError(f"{key} did not render in isolation")
    n = frame("only_N")[...,2]
    error = float(np.max(np.abs(projected_centroid(n,512)-info["baseline_N_xy_px"])))
    # Display interpolation and tone mapping can shift this centroid. This is
    # a gross orientation check, not an estimate of registration uncertainty.
    if error > 5:
        raise ValueError("Rendered N centroid does not agree with the source projection")
    strength = {k:float(frame(k)[...,2].sum(dtype=np.float64)/n.sum(dtype=np.float64))
                for k in ("quarter_N","half_N","before_N")}
    if not (0 < strength["quarter_N"] < 1 and 0 < strength["half_N"] < 1):
        raise ValueError("Opacity or depth control failed")
    # The projected tissue support should overlap the visible anatomy layer.
    anatomy = frame("only_brain").max(axis=-1)
    if n[anatomy>2].sum()/n.sum() < .95:
        raise ValueError("Necrotic occupancy falls outside the rendered host")
    recorded = {}
    for mode in ("Placement","Core"):
        previous = None
        differences = []
        for d in days:
            current = frame(f"day{d:03}",mode)
            if current.max()<10:
                raise ValueError(f"Blank {mode} frame at day {d}")
            if previous is not None:
                differences.append(diff(previous,current))
            if mode=="Placement" and d in (days[0],days[-1]):
                ref = first if d==days[0] else frame("late")
                if diff(ref,current)>.1:
                    raise ValueError("Matched frames disagree")
                if diff(current,frame(f"day{d:03}","Oblique"))<.1:
                    raise ValueError("Camera change had no effect")
            previous = current
        if min(differences) <= 0 or max(differences) > 15:
            raise ValueError(f"Animation stalled or has a large jump in {mode}")
        recorded[mode] = {"dates":len(days), "min_change":min(differences), "max_change":max(differences)}
    report = {"controls_rgb_mae":changes,"relative_N_blue":strength,"dates":recorded,
              "max_axial_centroid_offset_px": error,
              "archive":"local only","interactive_desktop":"untested","worker_network":"internet sockets disabled"}
    (proof/"verification.json").write_text(json.dumps(report,indent=2)+"\n")
    print(f"Verified the seven channels, opacity, depth and paired rendering at {len(days)} saved dates.")


def movie(root, proof):
    days = json.loads((root/"manifest.json").read_text())["days"]
    if days != list(range(57)):
        raise ValueError("A daily film requires all 57 saved dates")
    if not (proof/"verification.json").is_file():
        raise ValueError("Run the matched audit before creating the film")
    def title(label,x,y,color="white",size=17):
        return f"drawtext=font='DejaVu Sans':text='{label}':x={x}:y={y}:fontsize={size}:fontcolor={color}"
    filters = ["[0:v][1:v]hstack=inputs=2", "pad=1024:614:0:55:color=0x090d14",
               title("Whole brain",18,18),title("Cut through the lesion",531,18),
               title("Day %{n}",912,18,"0xc4eafb"),
               title("Proliferating",18,582,"0xff7375",15),
               title("Infiltrating",145,582,"0xffaa52",15),
               title("Necrotic",256,582,"0xc6a0ff",15),
               title("Edema index",349,582,"0xffdf4a",15),
               title("PRIVATE    /    M2 research simulation    /    No clinical forecast",528,582,"0xb6c1d9",14),
               "tpad=stop_mode=clone:stop_duration=0.25","fps=24","format=yuv420p"]
    cmd = ["ffmpeg","-v","error","-nostdin","-n"]
    for mode in ("Placement","Core"):
        cmd += ["-framerate","4","-i",str(proof/mode/"day%03d.png")]
    cmd += ["-filter_complex",",".join(filters),"-frames:v","342","-threads","4","-c:v","libx264","-crf","15",
            "-movflags","+faststart",str(proof/"placement.mp4")]
    subprocess.run(cmd,check=True)
    subprocess.run(["ffmpeg","-v","error","-nostdin","-i",str(proof/"placement.mp4"),
                    "-f","null","-"],check=True)
    frames = subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0",
        "-show_entries","stream=nb_frames","-of","csv=p=0",str(proof/"placement.mp4")],text=True)
    if int(frames.strip())!=342:
        raise ValueError("Film must include six output frames per saved day")


def package(root, proof, archive):
    if not (proof/"verification.json").is_file():
        raise ValueError("Verification required before packaging")
    verify(root)
    readme = Path(__file__).with_suffix(".md")
    with zipfile.ZipFile(archive,"x",compression=zipfile.ZIP_STORED) as bundle:
        bundle.write(readme,"README.md")
        for path in sorted(root.rglob("*")):
            if path.is_file() and path.suffix in (".usda",".png",".json",".mdl"):
                bundle.write(path,Path("Stage")/path.relative_to(root))
        for path in sorted(proof.rglob("*")):
            if path.is_file() and path.suffix in (".png",".json",".mp4"):
                bundle.write(path,Path("Evidence")/path.relative_to(proof))
    with zipfile.ZipFile(archive) as check:
        if check.testzip() is not None:
            raise ValueError("Damaged archive")
    print("Private archive verified")


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("build","check","render","audit","movie","package"))
    parser.add_argument("root",type=Path)
    parser.add_argument("--initial",type=Path)
    parser.add_argument("--snapshots",type=Path)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--archive",type=Path)
    parser.add_argument("--mode",choices=("Placement","Controls","Core","Oblique"),default="Placement")
    parser.add_argument("--passes",type=int,default=16)
    parser.add_argument("--retry",type=int,nargs=2,help=argparse.SUPPRESS)
    parser.add_argument("--interval",type=int,choices=(1,7),default=1)
    args = parser.parse_args()
    isolate_network()
    root = args.root
    proof = args.output or root.parent/"Evidence"
    if args.step=="build":
        if not args.initial or not args.snapshots:
            parser.error("Provide the aligned initial fields and the M2 snapshots")
        build(root,args.initial,args.snapshots,tuple(range(0,57,args.interval)))
    elif args.step=="check":
        verify(root)
    elif args.step=="render":
        render(root,proof,args.mode,args.passes,args.retry)
    elif args.step=="audit":
        audit(root,proof)
    elif args.step=="movie":
        movie(root,proof)
    else:
        package(root,proof,args.archive or root.parent/"Placement.zip")


if __name__ == "__main__":
    main()
