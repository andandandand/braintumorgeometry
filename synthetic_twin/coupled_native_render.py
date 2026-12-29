"""Measure native OVRTX responses to date, opacity, visibility, cut and view changes.

Run 'author' with usd-core, then 'render' with ovrtx and ovstage in a separate
process. All diagnostic controls are generated as USD overrides of M2.usda.
"""
import argparse
import json
from pathlib import Path
from importlib.metadata import version

import numpy as np

if __package__:
    from .coupled_native import LOOK, KEYS
else:
    from coupled_native import LOOK, KEYS

SHADER = "/World/Transfer/Shader.inputs:"
# Named render, source day, visible fields, gain multiplier, upper Z cut in mm.
TESTS = [
    ("initial", 0, KEYS, 1., 32.), ("hold", 0, KEYS, 1., 32.),
    ("empty", 0, (), 1., 32.),
    *((f"only_{k}", 0, (k,), 1., 32.) for k in KEYS),
    ("quarter_N", 0, ("N",), .25, 32.), ("half_core", 0, ("N",), 1., 2.),
    ("before_core", 0, ("N",), 1., -8.), ("no_E", 0, ("P", "I", "N", "brain"), 1., 32.),
    ("without_N", 0, ("P", "I", "E", "brain"), 1., 32.),
    ("week", 7, KEYS, 1., 32.), ("last", 56, KEYS, 1., 32.),
    ("final_N", 56, ("N",), 1., 32.), ("replay", 0, KEYS, 1., 32.)
]


def author(root):
    from pxr import Sdf, Usd
    stage = Usd.Stage.CreateNew(str((root / "controls.usda").resolve()))
    stage.GetRootLayer().subLayerPaths = ["M2.usda"]
    stage.GetRootLayer().documentation = "Diagnostic controls only. Time codes here are test ordinals."
    stage.SetTimeCodesPerSecond(1)
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(len(TESTS)-1)
    for i, (_, day, enabled, scale, cut) in enumerate(TESTS):
        for k in KEYS:
            gain = LOOK[k][0]
            if enabled == (k,) and gain == 0:
                gain = .02
            stage.GetAttributeAtPath(SHADER+"gain_"+k).Set(gain * scale if k in enabled else 0., i)
        for group in ("PIN", "EOV"):
            stage.GetAttributeAtPath(SHADER+group.lower()).Set(
                Sdf.AssetPath(f"textures/{group}{day:03}.png"), i)
        stage.GetAttributeAtPath(SHADER+"clip_z").Set(cut, i)
    stage.GetRootLayer().Save()
    rotated = Usd.Stage.CreateNew(str((root / "oblique.usda").resolve()))
    rotated.GetRootLayer().subLayerPaths = ["Display.usda"]
    rotated.GetPrimAtPath("/World").GetVariantSets().SetSelection("view", "Oblique")
    rotated.GetRootLayer().Save()


def capture(scene, output, schedule, passes):
    import ovrtx
    import ovstage
    from PIL import Image

    output.mkdir(parents=True, exist_ok=True)
    stats = {"ovrtx": version("ovrtx"), "ovstage": version("ovstage"), "scene": scene.name,
             "passes": passes, "live_interaction": "not tested by headless capture", "frames": {}}
    renderer = ovrtx.Renderer(config=ovrtx.RendererConfig(
        enable_crash_reporter=False, enable_pathtracing=True, sync_mode=True,
        enable_geometry_streaming=False, texture_streaming_mode="disable"))
    stage = ovstage.Stage("synthetic.coupled")
    renderer.attach_ovstage(stage)
    product = "/Render/Camera"
    try:
        for index, (code, name) in enumerate(schedule, start=1):
            if index == 1:
                ovstage.population.open_usd(stage, str(scene.resolve()), ordinal=index, time=float(code))
            else:
                ovstage.population.update_from_usd_time(stage, ordinal=index, time=float(code))
            stage.advance_write_floor(index, ovstage.Scope.ALL).wait()
            previous = None
            delta = None
            for n in range(passes + 12):
                frames = renderer.step(render_products={product}, delta_time=1/60, ordinal=index)
                for frame in frames[product].frames:
                    buf = frame.render_vars[product + "/LdrColor"].map(device=ovrtx.Device.CPU)
                    try:
                        rgb = np.from_dlpack(buf)[:, :, :3].copy()
                    finally:
                        buf.unmap()
                    del buf, frame
                del frames
                if rgb.shape != (512, 512, 3) or rgb.dtype != np.uint8:
                    raise ValueError("Unexpected RTX frame format")
                if previous is not None:
                    delta = float(np.abs(rgb.astype(float)-previous).mean())
                previous = rgb
                if n+1 >= passes and delta is not None and delta < .1:
                    break
            Image.fromarray(rgb).save(output / f"{name}.png")
            stats["frames"][name] = dict(time=code, steps=n+1, previous_frame_mae=delta,
                                         rgb_mean=rgb.mean((0,1)).tolist(), maximum=int(rgb.max()))
            print(name, stats["frames"][name], flush=True)
    finally:
        renderer.detach_ovstage()
        stage.destroy()
        renderer.destroy()
    (output / "frames.json").write_text(json.dumps(stats, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("author", "controls", "render", "display", "oblique"))
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--passes", type=int, default=6)
    parser.add_argument("--days", type=int, nargs="+", default=[0,7,28,56])
    args = parser.parse_args()
    if args.step == "author":
        author(args.root)
        return
    if not args.output or args.passes < 2:
        parser.error("Provide output directory and two or more passes")
    if args.step == "controls":
        capture(args.root/"controls.usda", args.output,
                [(i, row[0]) for i,row in enumerate(TESTS)], args.passes)
    else:
        name = {"display": "Display.usda", "render": "M2.usda", "oblique": "oblique.usda"}[args.step]
        capture(args.root/name, args.output,
                [(day, f"day{day:03}") for day in args.days], args.passes)


if __name__ == "__main__":
    main()
