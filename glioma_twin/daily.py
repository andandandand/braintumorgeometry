"""Replay the first paired run and export private, exact daily threshold masks.

Run `python -m glioma_twin.daily CROSS NATIVE OUT` on the original solver host.
CROSS contains B01/C01 etc. NATIVE contains C01 etc. The two inputs are read
only. OUT must be private. Its packets retain lesion geometry.

Each gzip member starts with <4s3i3I: DAY1, XYZ origin (mm), XYZ dimensions.
Each track contains 57 frames. Each frame has a uint32 little-endian voxel
count and the XOR against the preceding mask (initially zero). The x-fastest
bits are packed low bit first. Track order is model then threshold. Native
packets default to the local model. The same 1 mm halo covers all tracks.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
import os
from pathlib import Path
import struct
from tempfile import NamedTemporaryFile
import time

import numpy as np

from .growth import DAYS, simulate

MODELS = ("fk", "hybrid", "randomized", "regional")
LEVELS = (np.float32(.20), np.float32(.30))
TIMES = tuple(range(57))
PARAMS = dict(seed=42, shuffle_seed=1042, rho=.025, contrast=.5, patch_mm=4.,
              regional=True, time_refinement=1)
HEADER = struct.Struct("<4s3i3I")


def replay(folder, device):
    report = json.loads((folder / "comparison.json").read_text())
    if any(report.get(k) != v for k, v in PARAMS.items()) or report["spacing_mm"] != 1:
        raise ValueError(f"{folder.name}: incompatible archived settings")
    with np.load(folder / "case.npz", allow_pickle=False) as case:
        mask = case["mask"]
        if case["spacing"].item() != 1:
            raise ValueError("Expected 1 mm isotropic input")
        result = simulate(case["c0"], case["diffusion"], mask, 1., device=device,
                          ensemble=1, days=TIMES, tissue_only=True,
                          retain_tissue_vectors=True, **PARAMS)
    return mask, {name: result[name].reshape(len(TIMES), -1) for name in MODELS}


def verify(folder, mask, vectors):
    """Compare every voxel including exterior zeros, one full grid at a time."""
    flat = np.flatnonzero(mask)
    field = np.zeros(mask.shape, np.float32)
    with np.load(folder / "comparison.npz", allow_pickle=False) as ref:
        if not np.array_equal(ref["days"], DAYS):
            raise ValueError("Unexpected checkpoint days")
        for model in MODELS:
            saved = ref[model]
            if saved.dtype != field.dtype or saved.shape != (len(DAYS), *mask.shape):
                raise ValueError(f"Unexpected checkpoint format for {model}")
            for day, expected in zip(DAYS, saved):
                field.ravel()[flat] = vectors[model][day]
                if not np.array_equal(field, expected):
                    raise ValueError(f"{folder}: replay mismatch in {model} at day {day}")
            del saved


def encode(stream, mask, vectors, models):
    """Find a common crop from the entire trajectory, including retreating edges."""
    tissue_indices = np.flatnonzero(mask)
    used = np.zeros(len(tissue_indices), dtype=bool)
    for name in models:
        series = vectors[name]
        if series.shape != (len(TIMES), len(tissue_indices)):
            raise ValueError("Invalid daily tissue trajectory")
        peak = series.max(axis=0)
        if not (series.min() >= 0 and peak.max() <= 1.00001):
            raise ValueError("Invalid daily density")
        used |= peak >= LEVELS[0]
    active = np.flatnonzero(used)
    if not len(active):
        raise ValueError("Empty trajectory")
    coords = np.array(np.unravel_index(tissue_indices[active], mask.shape))
    origin = coords.min(axis=1) - 1
    shape = coords.max(axis=1) - origin + 2
    stream.write(HEADER.pack(b"DAY1", *origin[::-1], *shape[::-1]))
    local = np.ravel_multi_index(tuple(coords - origin[:, None]), shape)
    grid = np.zeros(shape.prod(), dtype=np.uint8)
    for name in models:
        selected = np.take(vectors[name], active, axis=1)
        for level in LEVELS:
            previous = np.zeros((len(grid) + 7) // 8, dtype=np.uint8)
            for field in selected:
                inside = field >= level
                grid[local] = inside
                packed = np.packbits(grid, bitorder="little")
                stream.write(struct.pack("<I", np.count_nonzero(inside)))
                stream.write((packed ^ previous).tobytes())
                previous = packed


def save(folder, path, mask, vectors, local_only):
    verify(folder, mask, vectors)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        temp = Path(tmp.name)
        try:
            with gzip.GzipFile(filename="", fileobj=tmp, mode="wb",
                               compresslevel=5, mtime=0) as stream:
                encode(stream, mask, vectors, ("hybrid",) if local_only else MODELS)
            tmp.flush()
            # Publish atomically and never replace an existing verified case.
            os.link(temp, path)
        finally:
            temp.unlink(missing_ok=True)
    print(path.name, "20 checkpoint fields match,", path.stat().st_size, "bytes", flush=True)


def jobs(cross, native):
    cases = [f"C{i:02d}" for i in range(1, 11)]
    for case in cases:
        yield "native-" + case, native / case, True
    yield "B03-C02", cross / "B03" / "C02", False
    for brain in (f"B{i:02d}" for i in range(1, 11)):
        for case in cases:
            if (brain, case) != ("B03", "C02"):
                yield brain + "-" + case, cross / brain / case, False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cross", "native", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--only", nargs="+", help="Case IDs, e.g. native-C01 B03-C02")
    parser.add_argument("--all-native-models", action="store_true",
                        help="Write all four models to patient-Cxx.bin for each selected native case")
    parser.add_argument("--resume", action="store_true", help="Skip completed packets in this run")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    queue = list(jobs(args.cross, args.native))
    if args.only:
        unknown = set(args.only) - {key for key, _, _ in queue}
        if unknown:
            parser.error(f"Unknown selection: {sorted(unknown)}")
        queue = [j for j in queue if j[0] in args.only]
    os.umask(0o077)
    args.out.mkdir(mode=0o700, parents=True, exist_ok=True)
    if args.out.stat().st_mode & 0o077:
        parser.error("Use a private output directory (0700)")
    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = None
        for key, folder, native in queue:
            stem = "patient-" + folder.name if native and args.all_native_models else key
            path = args.out / (stem + ".bin")
            if path.exists():
                if args.resume and path.is_file() and path.stat().st_size:
                    continue
                raise FileExistsError(path)
            mask, vectors = replay(folder, args.device)
            if pending is not None:
                pending.result()
            pending = pool.submit(save, folder, path, mask, vectors,
                                  local_only=native and not args.all_native_models)
            del mask, vectors
        if pending is not None:
            pending.result()
    print("Daily export complete in", round(time.monotonic() - start, 1), "seconds", flush=True)


if __name__ == "__main__":
    main()
