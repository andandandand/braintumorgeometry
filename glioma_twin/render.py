"""Capture actual Omniverse RTX frames from the local comparison stage.

Run in a separate process from the OpenUSD exporter. OVStage takes time in
seconds, whereas the authored stage uses one USD time code per simulated day.
"""
import argparse
import os
from pathlib import Path

import numpy as np
from PIL import Image


def timeline(days, rate):
    if (not len(days) or days[0] != 0 or any(d != int(d) for d in days)
            or np.any(np.diff(days) <= 0) or not np.isfinite(rate) or rate <= 0):
        raise ValueError("Invalid snapshot days or time codes per second")
    return [(int(day), day / rate) for day in days]


def validate_frame(pixels):
    if pixels.shape not in ((1080, 1920, 4), (1080, 1920, 3)) or pixels.dtype != np.uint8:
        raise ValueError(f"Unexpected RTX output {pixels.shape} {pixels.dtype}")
    rgb = pixels[..., :3]
    if np.max(np.ptp(rgb, axis=(0, 1))) < 20:
        raise ValueError("Blank capture")
    return rgb


def capture(renderer, ordinal, passes):
    import ovrtx

    product = "/Render/Camera"
    pixels = None
    for _ in range(passes):
        frame_set = renderer.step(render_products={product}, delta_time=1 / 60, ordinal=ordinal)
        for frame in frame_set[product].frames:
            buffer = frame.render_vars[product + "/LdrColor"].map(device=ovrtx.Device.CPU)
            try:
                pixels = np.from_dlpack(buffer).copy()
            finally:
                buffer.unmap()
    if pixels is None:
        raise RuntimeError("Renderer returned no LdrColor frame")
    return validate_frame(pixels)


def render(scene, directory, schedule, passes):
    import ovrtx
    import ovstage

    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    print("Starting Omniverse RTX", flush=True)
    renderer = ovrtx.Renderer(config=ovrtx.RendererConfig(
        enable_crash_reporter=False, texture_streaming_mode="synchronous"))
    stage = ovstage.Stage("glioma.comparison")
    print("Attaching OVStage and preparing shaders", flush=True)
    renderer.attach_ovstage(stage)
    print("Loading the comparison stage", flush=True)
    try:
        for index, (day, seconds) in enumerate(schedule, start=1):
            if index == 1:
                ovstage.population.open_usd(stage, str(scene.resolve()), ordinal=index, time=seconds)
            else:
                ovstage.population.update_from_usd_time(stage, ordinal=index, time=seconds)
            stage.advance_write_floor(index, ovstage.Scope.ALL).wait()
            print(f"Rendering day {day}", flush=True)
            pixels = capture(renderer, index, passes)
            target = directory / f"day-{day:02d}.png"
            Image.fromarray(pixels).save(target)
            target.chmod(0o600)
            print(f"Saved {target.name}", flush=True)
    finally:
        renderer.detach_ovstage()
        stage.destroy()
        renderer.destroy()


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--passes", type=int, default=12)
    parser.add_argument("--days", nargs="+", type=int, default=[0, 7, 14, 28, 56])
    parser.add_argument("--rate", type=float, default=7)
    args = parser.parse_args()
    if not args.scene.is_file() or args.passes < 1:
        parser.error("Provide a local stage and at least one render pass")
    render(args.scene, args.out, timeline(args.days, args.rate), args.passes)
