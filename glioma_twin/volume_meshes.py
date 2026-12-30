"""Make the private, uncut RAS mesh packets consumed by volume_usd.py.

Input is the cross/ directory produced by run_anatomy.sh. Each B##/C## cell
contains a comparison.npz with the full first paired run on a 1 mm ZYX grid.
Output retains the lesion geometry. Keep it under the same access restrictions
as the original annotations. Reported counts always use the source density
field, never the smoothed or quantized surface.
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

BRAINS = tuple(f"B{i:02d}" for i in range(1, 11))
CASES = tuple(f"C{i:02d}" for i in range(1, 11))
FIELDS = ("fk", "hybrid", "randomized", "regional")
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
                center=[(s.start + s.stop - 1) / 2 for s in bounds],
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
    origin = np.asarray([s.start - 1 for s in box], dtype="f")
    return _encode(model, day, percent, (vertices + origin)[:, ::-1], faces), count


def _write(path, packets):
    with path.open("xb") as stream:
        os.fchmod(stream.fileno(), 0o600)
        stream.write(gzip.compress(b"".join(packets), compresslevel=5, mtime=0))


def _brain(directory, code, image):
    # This display shell approximates the outer T1 surface. It does not change
    # the solver domain or supply a validated segmentation of healthy tissue.
    labels, n = ndi.label(ndi.gaussian_filter(image, .65) >= .43)
    _require(n > 0, "No T1 foreground for the anatomical shell")
    main = labels == 1 + np.argmax(np.bincount(labels.ravel())[1:])
    shell = ndi.binary_fill_holes(main)
    packet, _ = _surface(0, 0, 0, shell, sigma=.75)
    _write(directory / f"{code}.bin", [packet])
    return _metadata(shell, "generated T1 surface")


def _lesion(directory, code, labels, start):
    source = labels > 0
    packet, _ = _surface(1, 0, 0, source, sigma=.52)
    refs = [packet] + [_surface(2, 0, k, start)[0] for k in LEVELS]
    _write(directory / f"{code}.bin", refs)
    return _metadata(source, "BraTS annotation and initial density")


def _fingerprint(*arrays):
    # One shared packet is safe only when the corresponding inputs are identical.
    digest = hashlib.sha256()
    for array in arrays:
        digest.update(str((array.shape, array.dtype.str)).encode("ascii"))
        digest.update(np.ascontiguousarray(array))
    return digest.digest()


def _cell(job):
    source, output, brain, case, make_brain, make_lesion, playback = job
    name = f"{brain}-{case}"
    metadata = {}
    packets = []
    with np.load(source / brain / case / "comparison.npz", allow_pickle=False) as data:
        _require(float(data["spacing"].item()) == 1 and np.array_equal(data["days"], DAYS)
                 and np.array_equal(data["cutoffs"], [.1, .2, .3, .5]),
                 f"{name}: expected the crossed study schedule, cutoffs and 1 mm grid")
        image, mask, labels, start = (data[key] for key in ("brain", "mask", "labels", "c0"))
        _require(mask.ndim == 3 and mask.dtype == bool and mask.any()
                 and all(a.shape == mask.shape and np.isfinite(a).all()
                         for a in (image, labels, start)), f"{name}: invalid spatial fields")
        _require(np.isin(labels, [0, 1, 2, 3]).all() and not labels[~mask].any()
                 and not start[~mask].any(), f"{name}: invalid lesion support")
        if make_brain:
            metadata[brain] = _brain(output, brain, image)
        if make_lesion:
            metadata[case] = _lesion(output, case, labels, start)
        fingerprints = (_fingerprint(image, mask), _fingerprint(labels, start))
        counts = {f"0:{k}": [int((start >= np.float32(k / 100)).sum())] * 4 for k in LEVELS}
        expected = np.concatenate((data["last_day_volume_ml"][0],
                                   data["regional_last_day_ml"][0, None]))
        _require(expected.shape == (4, 4), f"{name}: invalid endpoint summary")
        for arm, field in enumerate(FIELDS):
            trajectory = data[field]
            _require(trajectory.shape == (len(DAYS), *mask.shape)
                     and np.array_equal(trajectory[0], start)
                     and np.isfinite(trajectory).all() and trajectory.min() >= 0
                     and trajectory.max() <= 1.00001, f"{name}: invalid {field} trajectory")
            for index in (range(1, len(DAYS)) if playback else [len(DAYS) - 1]):
                day = DAYS[index]
                for column, k in enumerate(LEVELS, start=1):
                    packet, n = _surface(arm + 3, day, k, trajectory[index])
                    if day == DAYS[-1]:
                        _require(n == round(float(expected[arm, column]) * 1000),
                                 f"{name}: {field} cutoff {k} endpoint volume mismatch")
                    counts.setdefault(f"{day}:{k}", []).append(n)
                    packets.append(packet)
            del trajectory
    _write(output / f"{name}.bin", packets)
    metadata[name] = dict(counts=counts)
    return brain, case, fingerprints, metadata


def export(source, output, brains=BRAINS, cases=CASES, playback=False, workers=1):
    """Stage selected cells privately and publish the directory after validation."""
    source, output = Path(source).resolve(), Path(output).absolute()
    for selected, valid in ((brains, BRAINS), (cases, CASES)):
        _require(selected and len(set(selected)) == len(selected) and set(selected) <= set(valid),
                 "Invalid brain or lesion list")
    _require(workers >= 1, "Expected at least one worker")
    _require(not output.exists() and not output.is_symlink(), "Choose a new mesh directory")
    output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    metadata, references = {}, {}
    with TemporaryDirectory(prefix=".mesh-", dir=output.parent) as tmp:
        stage = Path(tmp)
        jobs = [(source, stage, b, c, c == cases[0], b == brains[0], playback or c == "C01")
                for b in brains for c in cases]
        with ProcessPoolExecutor(workers) if workers > 1 else nullcontext() as pool:
            results = pool.map(_cell, jobs) if pool else map(_cell, jobs)
            for brain, case, hashes, records in results:
                for code, digest in zip((brain, case), hashes):
                    _require(references.setdefault(code, digest) == digest,
                             f"{code}: shared input differs between placements")
                metadata.update(records)
        with (stage / "metadata.json").open("x") as stream:
            os.fchmod(stream.fileno(), 0o600)
            json.dump(metadata, stream, sort_keys=True, separators=(",", ":"))
        stage.rename(output)
    return dict(placements=len(jobs), packets=len(metadata))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Crossed study directory with B##/C## cells")
    parser.add_argument("output", type=Path, help="New private directory for mesh packets")
    parser.add_argument("--brains", nargs="+", choices=BRAINS, default=BRAINS)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=CASES)
    parser.add_argument("--playback", action="store_true",
                        help="Include days 7, 14 and 28 for every case (default C01 only)")
    parser.add_argument("--workers", type=int, default=1, help="Parallel cell extractions")
    opts = parser.parse_args()
    try:
        print(json.dumps(export(opts.source, opts.output, opts.brains, opts.cases,
                                opts.playback, opts.workers)))
    except (OSError, KeyError, ValueError) as exc:
        parser.exit(1, f"Mesh generation failed. {exc}\n")
