"""Verify the RGB responses of the M2 headless diagnostic renders."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


def measure(proof, daily=None):
    def frame(name, group="controls"):
        with Image.open(proof / group / f"{name}.png") as image:
            a = np.asarray(image.convert("RGB"), dtype=np.float32)
        if a.shape != (512, 512, 3):
            raise ValueError(f"{name}: expected 512 × 512 RGB")
        return a

    def change(a, b):
        return float(np.abs(a-b).mean(dtype=np.float64))

    base = frame("initial")
    # Use a held input and a return to the same date to catch stale or coarse textures.
    control = {k: change(base, frame(k)) for k in ("hold", "replay")}
    if max(control.values()) > .1:
        raise ValueError("Held inputs or replay changed visibly")
    for mode in ("empty", "before_core"):
        if frame(mode).max() > 0:
            raise ValueError(f"{mode}: expected a black background")
    isolates = {k: frame("only_"+k) for k in ("brain", *"PINEOV")}
    if any(im.max() <= 10 for im in isolates.values()):
        raise ValueError("A channel isolate is blank")
    blue = {k: float(frame(k)[..., 2].sum(dtype=np.float64))
            for k in ("only_N", "half_core", "quarter_N", "before_core")}
    if not (blue["only_N"] > blue["half_core"] > 0 and
            blue["only_N"] > blue["quarter_N"] > blue["before_core"]):
        raise ValueError("Necrotic field did not respond to depth or opacity")
    # For the 72 mm field of view, the baseline core projects to (298.17, 283.94).
    w = isolates["N"][..., 2]
    y, x = np.indices(w.shape)
    centroid = [float((t*w).sum()/w.sum(dtype=np.float64)) for t in (x,y)]
    if not np.allclose(centroid, [255.5+512*6/72, 255.5+512*4/72], atol=2, rtol=0):
        raise ValueError(f"Incorrect projected baseline N position {centroid}")
    differences = {k: change(base, frame(k)) for k in ("without_N","no_E","week","last")}
    if min(differences.values()) <= .1:
        raise ValueError("A channel removal or time change failed to affect the composite")
    comparison = {}
    for d in (0,7,28,56):
        full, light, tilted = [frame(f"day{d:03}", g) for g in ("render", "display", "oblique")]
        comparison[str(d)] = {"full_light_mae": change(full,light),
                              "axial_oblique_mae": change(full,tilted)}
        if change(full,light) > .1 or change(full,tilted) <= .1:
            raise ValueError("Stage portability or paired camera test failed")
        if d in (0,7,56) and change(full,frame({0:"initial",7:"week",56:"last"}[d])) > .1:
            raise ValueError("Diagnostic texture disagrees with the saved date")
    report = {"rgb_8bit_mae_control": control, "rgb_8bit_mae_from_day0": differences,
              "isolated_blue_integral_relative_to_N": {k:v/blue["only_N"] for k,v in blue.items()},
              "projected_N_center_xy_pixels": centroid, "stage_comparison": comparison,
              "interactive_desktop": "not tested by headless renderer"}
    if daily is not None:
        steps = []
        prior = None
        for day in range(57):
            name = f"day{day:03}"
            image = frame(name, daily.resolve())
            if day in (0,7,28,56) and change(image, frame(name,"render")) > .1:
                raise ValueError(f"{name}: mismatch with independent full stage")
            if prior is not None:
                steps.append(change(image, prior))
            prior = image
        if min(steps) <= 0 or max(steps) > 3:
            raise ValueError("Unexpected discontinuity or stuck frame in the M2 fixture")
        report["consecutive_day_mae"] = {"intervals": len(steps), "min": min(steps), "max": max(steps)}
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("proof", type=Path)
    parser.add_argument("--daily", type=Path)
    args = parser.parse_args()
    print(json.dumps(measure(args.proof, args.daily), indent=2))
