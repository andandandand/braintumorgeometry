"""Export private, uncut native and generated first-draw meshes for GliomaGL.

All coordinates include a uniform 1 mm offset so that boundaries of edge
voxels fit in the unsigned packet format. Counts precede display smoothing.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import gzip
import hashlib
import json
import os
from pathlib import Path
import struct
from tempfile import TemporaryDirectory

import numpy as np
from scipy import ndimage as ndi
from skimage.measure import marching_cubes

CASES = tuple(f"C{i:02d}" for i in range(1, 11))
DAYS = (0, 7, 14, 28, 56)
LEVELS = (20, 30)
HEADER = struct.Struct("<5I")


def _require(condition, detail):
    if not condition:
        raise ValueError(detail)


def _bounds(mask):
    box = ndi.find_objects(mask.astype("u1"), max_label=1)
    _require(box and box[0] is not None, "Empty surface")
    return box[0]


def _metadata(mask, description):
    bounds = _bounds(mask)[::-1]
    return dict(shape=list(mask.shape[::-1]), model=description, voxels=int(mask.sum()),
                offset_xyz_mm=[1, 1, 1], center=[(s.start + s.stop + 1) / 2 for s in bounds],
                size=[s.stop - s.start for s in bounds])


def _encode(model, day, percent, vertices, faces):
    """Use 1/128 mm XYZ ticks and one modular delta stream per mesh."""
    nv, nf = len(vertices), len(faces)
    _require(nv >= 4 and nf >= 4 and faces.min() >= 0 and faces.max() < nv,
             "Invalid triangulation")
    ticks = np.rint(vertices * 128)
    _require(np.isfinite(ticks).all() and ticks.min() >= 0 and ticks.max() < 65536,
             "Coordinates outside the unsigned mesh grid")
    points = ticks.astype("<u2")
    # Converting ZYX to XYZ changes handedness. Verify the signed volume after
    # quantizing, then orient all triangles consistently toward the exterior.
    a, b, c = (points[faces[:, i]].astype("f8") / 128 for i in range(3))
    signed = np.einsum("ij,ij->", a, np.cross(b, c)) / 6
    _require(np.isfinite(signed) and signed != 0, "Degenerate surface")
    if signed < 0:
        faces = faces[:, ::-1]
    # Every directed edge of a closed mesh must have a reverse partner.
    first = faces.ravel().astype("i8")
    second = faces[:, [1, 2, 0]].ravel().astype("i8")
    _require(np.array_equal(np.sort(first * nv + second), np.sort(second * nv + first)),
             "Open or inconsistently wound surface")
    index = faces.astype("<u2" if nv < 65536 else "<u4").ravel()
    index[1:] = index[1:] - index[:-1]
    packet = HEADER.pack(model, day, percent, nv, nf) + points.tobytes()
    if nv >= 65536:
        packet += bytes(-len(packet) % 4)
    packet += index.tobytes()
    return packet + bytes(-len(packet) % 4)


def _surface(model, day, percent, field, sigma=0):
    """Keep the entire thresholded volume, including detached components."""
    level = percent / 100 if percent else .5
    support = field >= np.float32(level)
    count = int(support.sum())
    # Remove only empty margins, retaining a halo for interpolation and smoothing.
    box = tuple(slice(max(0, s.start - 4), s.stop + 4) for s in _bounds(support))
    crop = field[box].astype("f")
    if sigma:
        crop = ndi.gaussian_filter(crop, sigma, mode="constant")
    _require(crop.max() > level, "No resolvable surface above the requested cutoff")
    vertices, faces, _, _ = marching_cubes(np.pad(crop, 1), level, allow_degenerate=False)
    origin = np.asarray([s.start for s in box], dtype="f")
    return _encode(model, day, percent, (vertices + origin)[:, ::-1], faces), count


def _write(path, packets):
    with path.open("xb") as stream:
        os.fchmod(stream.fileno(), 0o600)
        stream.write(gzip.compress(b"".join(packets), compresslevel=3, mtime=0))


def _brain(directory, code, image, mask):
    """Trace the outer surface of the main T1 foreground, preserving sulci."""
    intensity = ndi.gaussian_filter(image, .65)
    labels, n = ndi.label(mask & (intensity >= .43))
    _require(n > 0, "No T1 foreground for the anatomical shell")
    main = labels == 1 + np.argmax(np.bincount(labels.ravel())[1:])
    shell = ndi.binary_fill_holes(main)
    packet, count = _surface(0, 0, 0, shell, sigma=.75)
    _write(directory / f"brain-{code}.gz", [packet])
    return dict(**_metadata(shell, "T1 display shell"), counts={"0:0:0": count},
                support_voxels=int(mask.sum()))


def _cell(job):
    source, stage, case, generated, make_shell = job
    name = ("generated-" if generated else "native-") + case
    records = {}
    with np.load(source / case / "comparison.npz", allow_pickle=False) as data:
        _require(float(data["spacing"].item()) == 1 and np.array_equal(data["days"], DAYS),
                 "Unexpected time points or grid")
        image, mask, labels = (data[key] for key in ("brain", "mask", "labels"))
        _require(mask.ndim == 3 and mask.dtype == bool and mask.any()
                 and image.shape == labels.shape == mask.shape and np.isfinite(image).all()
                 and np.isin(labels, [0, 1, 2, 3]).all() and not labels[~mask].any(),
                 "Invalid anatomy or lesion support")
        brain_hash = None
        if generated:
            digest = hashlib.sha256(np.ascontiguousarray(image))
            digest.update(np.ascontiguousarray(mask))
            brain_hash = digest.digest()
        if make_shell:
            code = "B01" if generated else case
            records["brain-"+code] = _brain(stage, code, image, mask)
        source_mask = labels > 0
        cropped = labels[_bounds(source_mask)]
        identity = (cropped.shape, hashlib.sha256(cropped.tobytes()).digest())
        ref, count = _surface(1, 0, 0, source_mask, sigma=.52)
        packets, counts = [ref], {"1:0:0": count}
        fields = data["hybrid"]
        _require(fields.shape == (len(DAYS), *mask.shape) and np.array_equal(fields[0], data["c0"])
                 and 0 <= fields.min() <= fields.max() <= 1, "Invalid local CA trajectory")
        for day, field in zip(DAYS, fields):
            _require(not field[~mask].any(), "Density outside simulation mask")
            for percent in LEVELS:
                packet, n = _surface(4, day, percent, field)
                counts[f"4:{day}:{percent}"] = n
                packets.append(packet)
        if "last_day_volume_ml" in data:
            expected = data["last_day_volume_ml"][0, 1, 1:3]
            actual = [counts[f"4:56:{k}"]/1000 for k in LEVELS]
            _require(np.allclose(actual, expected, rtol=0, atol=1e-9), "Endpoint volume mismatch")
    _write(stage / f"{name}.gz", packets)
    records[name] = dict(**_metadata(source_mask, "BraTS annotation and local CA"), counts=counts)
    return case, identity, brain_hash, records


def export(native, cross, output, workers=1, cases=CASES):
    """Publish only a complete set, after checking geometry and the shared B01."""
    output = Path(output).absolute()
    _require(cases and len(set(cases)) == len(cases) and set(cases) <= set(CASES),
             "Invalid lesion list")
    _require(workers >= 1 and not output.exists() and not output.is_symlink(),
             "Use a fresh output directory and a positive worker count")
    output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    metadata, identities, brains = {}, {}, set()
    with TemporaryDirectory(prefix=".mesh-", dir=output.parent) as tmp:
        stage = Path(tmp)
        jobs = [(root, stage, case, generated, not generated or case == cases[0])
                for case in cases for root, generated in
                ((Path(native), False), (Path(cross) / "B01", True))]
        with ProcessPoolExecutor(workers) if workers > 1 else nullcontext() as pool:
            results = pool.map(_cell, jobs) if pool else map(_cell, jobs)
            for case, identity, brain, records in results:
                _require(identities.setdefault(case, identity) == identity, "Unmatched lesion")
                if brain is not None:
                    brains.add(brain)
                metadata.update(records)
        _require(len(brains) == 1, "Shared generated host differs between lesions")
        with (stage / "metadata.json").open("x") as stream:
            os.fchmod(stream.fileno(), 0o600)
            json.dump(metadata, stream, sort_keys=True, separators=(",", ":"), allow_nan=False)
        stage.rename(output)
    return dict(placements=len(jobs), packets=len(metadata))


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("native", "cross", "output"):
        cli.add_argument(key, type=Path)
    cli.add_argument("--workers", type=int, default=1)
    args = cli.parse_args()
    print(json.dumps(export(**vars(args))))
