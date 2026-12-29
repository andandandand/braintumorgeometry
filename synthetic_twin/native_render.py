"""Headless Omniverse RTX probe. Run separately from the VDB and USD writers.

Frame generation alone does not establish that the renderer supports volumes.
Inspect the actual pixels, compare controls and report live interaction separately.
"""
import argparse
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
from PIL import Image


def render(scene, output, passes):
    import ovrtx
    import ovstage

    output.mkdir(parents=True, exist_ok=True)
    stats = {"ovrtx": version("ovrtx"), "ovstage": version("ovstage"), "scene": scene.name}
    print(stats, flush=True)
    renderer = ovrtx.Renderer(config=ovrtx.RendererConfig(
        enable_crash_reporter=False, enable_pathtracing=True, sync_mode=True,
        enable_geometry_streaming=False,
        texture_streaming_mode="synchronous"))
    stage = ovstage.Stage("synthetic.phantom")
    renderer.attach_ovstage(stage)
    product = "/Render/Camera"
    snapshots = []
    try:
        for index, day in enumerate((0, 7), start=1):
            # One time code per second, each code represents one synthetic day.
            if index == 1:
                ovstage.population.open_usd(stage, str(scene.resolve()), ordinal=index, time=0.)
            else:
                ovstage.population.update_from_usd_time(stage, ordinal=index, time=float(day))
            stage.advance_write_floor(index, ovstage.Scope.ALL).wait()
            pixels = None
            for _ in range(passes):
                frames = renderer.step(render_products={product}, delta_time=1 / 60, ordinal=index)
                for frame in frames[product].frames:
                    buf = frame.render_vars[product + "/LdrColor"].map(device=ovrtx.Device.CPU)
                    try:
                        pixels = np.from_dlpack(buf).copy()
                    finally:
                        buf.unmap()
                    del buf, frame
                del frames
            if pixels is None or pixels.shape[:2] != (512, 512) or pixels.dtype != np.uint8:
                raise ValueError("No compatible Omniverse frame")
            rgb = pixels[:, :, :3]
            snapshots.append(rgb)
            Image.fromarray(rgb).save(output / f"day{day}.png")
            stats[f"range_day{day}"] = [int(rgb.min()), int(rgb.max())]
            print(day, stats[f"range_day{day}"], flush=True)
    finally:
        renderer.detach_ovstage()
        stage.destroy()
        renderer.destroy()
    stats["mean_abs_change_8bit"] = float(np.abs(snapshots[0].astype(int) - snapshots[1]).mean())
    stats["live_interaction"] = "untested in headless mode"
    (output / "frames.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(stats, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--passes", type=int, default=3)
    args = parser.parse_args()
    render(args.scene, args.output, args.passes)
