"""Render selected brain × case × cutoff views with one headless RTX session.

Run in the ovrtx/ovstage environment, separately from the OpenUSD exporter.
The default is day 56 at both cutoffs for the entire grid. Use --resume to
skip intact, current frames or --fresh-renderer for one process per stage.
"""
import argparse
from itertools import product
import os
from pathlib import Path
import subprocess
import sys
import time
from tempfile import NamedTemporaryFile

import numpy as np
from PIL import Image

if __package__:
    from .render import capture, validate_frame
else:
    from render import capture, validate_frame

BRAINS = tuple(f"B{i:02d}" for i in range(1, 11))
CASES = tuple(f"C{i:02d}" for i in range(1, 11))
CUTOFFS = {"020": "comparison", "030": "threshold-030"}
DAYS = (0, 7, 14, 28, 56)


def _current(path, source):
    if not path.is_file() or path.stat().st_mtime_ns < source.stat().st_mtime_ns:
        return False
    try:
        with Image.open(path) as image:
            validate_frame(np.asarray(image))
        return True
    except (OSError, ValueError):
        return False


def _save(path, pixels):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
    try:
        Image.fromarray(pixels).save(temp, format="PNG", compress_level=3)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def _render(renderer, scene, frames, passes, tag):
    import ovstage

    stage = ovstage.Stage("glioma." + tag)
    try:
        renderer.attach_ovstage(stage)
        try:
            for ordinal, (day, target) in enumerate(frames, start=1):
                # Each fresh OVStage owns its ordinal sequence. OVStage takes
                # seconds, and all exported scenes use seven time codes per second.
                if ordinal == 1:
                    ovstage.population.open_usd(stage, str(scene), ordinal=ordinal, time=day / 7)
                else:
                    ovstage.population.update_from_usd_time(stage, ordinal=ordinal, time=day / 7)
                stage.advance_write_floor(ordinal, ovstage.Scope.ALL).wait()
                _save(target, capture(renderer, ordinal, passes))
                print(f"Saved {tag} day {day}", flush=True)
        finally:
            renderer.detach_ovstage()
    finally:
        stage.destroy()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--brains", nargs="+", choices=BRAINS, default=BRAINS)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=CASES)
    parser.add_argument("--cutoffs", nargs="+", choices=CUTOFFS, default=list(CUTOFFS))
    parser.add_argument("--days", nargs="+", type=int, choices=DAYS, default=[56])
    parser.add_argument("--passes", type=int, default=12)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--wait-for-export", action="store_true",
                        help="Wait for post_anatomy.py to complete each stage")
    parser.add_argument("--time-lapse-case", choices=CASES,
                        help="Include every saved day for this lesion on each host")
    parser.add_argument("--fresh-renderer", action="store_true")
    args = parser.parse_args(argv)
    if args.passes < 1 or args.days != sorted(set(args.days)):
        parser.error("Provide a positive pass count and strictly increasing days")
    root = args.root.resolve()
    os.environ.setdefault("NVIDIA_OMNIVERSE_PRODUCT_TELEMETRY_DISABLED", "1")
    renderer = None
    try:
        for brain, case, cutoff in product(args.brains, args.cases, args.cutoffs):
            cell = root / brain / case
            stem = CUTOFFS[cutoff]
            scene = cell / "omniverse" / (stem + ".usdc")
            if args.wait_for_export:
                for _ in range(900):
                    if (cell / "stage.ready").is_file():
                        break
                    time.sleep(2)
                else:
                    parser.error(f"Timed out waiting for {brain} {case}")
            if not scene.is_file():
                parser.error(f"Missing stage for {brain} {case} {cutoff}")
            days = DAYS if case == args.time_lapse_case else args.days
            frames = [(day, cell / ("frames-" + stem) / f"day-{day:02d}.png") for day in days]
            if args.resume:
                frames = [(d, path) for d, path in frames if not _current(path, scene)]
            if not frames:
                continue
            if args.fresh_renderer:
                subprocess.run([sys.executable, "-u", str(Path(__file__).resolve()), str(root),
                                "--brains", brain, "--cases", case, "--cutoffs", cutoff,
                                "--passes", str(args.passes), "--days", *(str(d) for d, _ in frames)],
                               check=True)
                continue
            if renderer is None:
                import ovrtx
                print("Starting Omniverse RTX", flush=True)
                renderer = ovrtx.Renderer(config=ovrtx.RendererConfig(
                    enable_crash_reporter=False, texture_streaming_mode="synchronous"))
            _render(renderer, scene, frames, args.passes, f"{brain}.{case}.{cutoff}")
    finally:
        if renderer is not None:
            renderer.destroy()


if __name__ == "__main__":
    os.umask(0o077)
    main()
