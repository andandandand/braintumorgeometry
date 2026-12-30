"""Audit the requested curvature strength, then replay both fits on MRI alone."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from shape_study import verify

STUDY = verify.Study(
    arms=("split", "combined"),
    calibration=("base", "split", "curvature", "combined"),
    sources=verify.SHAPE.sources | {"combined/train.py"},
    prior_arms=verify.ARMS,
)


def _check_fraction(cfg, expected):
    fraction = cfg.get("curvature_fraction", 1.)  # Legacy balanced runs omit this field.
    verify.require(type(fraction) in (float, int) and fraction == expected,
                   f"Expected curvature fraction {expected}")


def preflight(root, prior, *, weak, native=verify.NATIVE):
    """Check historical masks separately from label-free checkpoint inference."""
    cfg = json.loads((root / "config.json").read_text())
    _check_fraction(cfg, .25 if weak else 1.)
    if not weak:
        return STUDY

    study = replace(STUDY, prior_arms=STUDY.arms)
    verify.require((prior / "config.json").is_file(), "Mount the original balanced run at /prior")
    old = json.loads((prior / "config.json").read_text())
    _check_fraction(old, 1.)
    agreement = verify.compare_prior(root, prior, cfg, study=study)
    verify.require(agreement["masks"] == agreement["exact_matches"] == 20,
                   "Historical split predictions differ")
    for i in range(20):
        name = f"target_{i:02d}.npy"
        a, b = (np.load(folder / name, mmap_mode="r") for folder in (root, prior))
        verify.require(a.shape == b.shape == native and a.dtype == b.dtype == np.bool_
                       and np.array_equal(a, b), "Historical reference masks differ")
    print("Matched all 20 reference masks and 20 split predictions to the balanced run.", flush=True)
    return study


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--weak", action="store_true", help="Require a 0.25 curvature fraction")
    study = preflight(Path("/out"), Path("/prior"), weak=cli.parse_args().weak)
    verify.replay(study=study)
